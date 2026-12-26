"""Unified VLA：视觉-语言-状态共享 Transformer 同时输出风险/目标框与动作块。

输入：
  video [B,12,3,128,128]
  instruction_id [B]
  action_hist [B,160,9] + hist_mask [B,160]
  state_hist [B,12,43]（含 q/qd/tau/err/gap/mode/force/phase/ee_2d）
输出（不输出安全矩阵）：
  dq [B,H,4]（标准化空间）, mode_logits [B,H,3], dgap [B,H,1]（标准化空间）,
  force [B,H,1]（N, Softplus）, bbox [B,4]（抓取框）, bbox_place [B,4],
  done_logit [B]（终止辅助头）

结构：
  - 视觉-语言-动作历史编码器初始化自双框模型 1 预训练权重；
  - state_hist 经状态 Transformer 编码；
  - 将 video tokens、state tokens、bbox_grasp/bbox_place tokens、融合上下文 token
    拼接后送入共享视觉-语言-状态 Transformer；
  - 未来动作 query 经 cross-attention 解码并输出 Δq/mode/Δgap/F_target；
  - 不再计算或输出 safety/threshold/gate 安全矩阵。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.blocks import MLP, PositionalEncoding, make_transformer_decoder, make_transformer_encoder
from model1_two_box import SafetyWorldModelTwoBox


class UnifiedVLAModel(SafetyWorldModelTwoBox):
    def __init__(
        self,
        *args,
        vla_horizon=2,
        vla_state_layers=2,
        vla_action_layers=2,
        vla_dropout=0.1,
        vla_use_phase_guard=True,
        state_dim=43,
        phase_mean=None,
        phase_std=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        D = self.d_model
        self.vla_horizon = int(vla_horizon)
        self.state_dim = int(state_dim)
        self.vla_use_phase_guard = bool(vla_use_phase_guard and self.state_dim >= 41)
        if phase_mean is None:
            phase_mean = [0.0] * 11
        if phase_std is None:
            phase_std = [1.0] * 11
        self.register_buffer("phase_mean", torch.tensor(phase_mean, dtype=torch.float32))
        self.register_buffer("phase_std", torch.tensor(phase_std, dtype=torch.float32))

        # 本体状态编码
        self.state_in = nn.Sequential(
            nn.Linear(self.state_dim, D),
            nn.LayerNorm(D),
            nn.GELU(),
        )
        self.state_pos = PositionalEncoding(self.num_frames, D)
        self.state_encoder = make_transformer_encoder(
            D, self.n_heads if hasattr(self, "n_heads") else 4,
            dim_feedforward=D * 4, num_layers=int(vla_state_layers),
            dropout=float(vla_dropout), norm_first=True,
        )

        # bbox 中间表示投影（安全矩阵不再作为模型输入/输出）
        self.bbox_g_in = nn.Sequential(nn.Linear(4, D), nn.LayerNorm(D), nn.GELU())
        self.bbox_p_in = nn.Sequential(nn.Linear(4, D), nn.LayerNorm(D), nn.GELU())

        # 共享融合 Transformer
        # tokens: 12 video + 12 state + 1 bbox_g + 1 bbox_p + 1 context = 27
        self.vla_type_emb = nn.Embedding(5, D)
        self.vla_pos = PositionalEncoding(self.num_frames * 2 + 3, D)
        n_heads = int(getattr(self, "n_heads", 4)) if hasattr(self, "n_heads") else 4
        # SafetyWorldModelTwoBox 未保存 n_heads 属性，使用模块参数推断
        try:
            n_heads = int(self.temporal_encoder.layers[0].self_attn.num_heads)
        except Exception:
            n_heads = 4
        self.vla_encoder = make_transformer_encoder(
            D, n_heads, dim_feedforward=D * 4, num_layers=int(vla_action_layers),
            dropout=float(vla_dropout), norm_first=True,
        )
        self.action_queries = nn.Parameter(torch.zeros(1, self.vla_horizon, D))
        nn.init.trunc_normal_(self.action_queries, std=0.02)
        self.action_query_pos = PositionalEncoding(self.vla_horizon, D)
        self.action_decoder = make_transformer_decoder(
            D, n_heads, dim_feedforward=D * 4, num_layers=int(vla_action_layers),
            dropout=float(vla_dropout), norm_first=True,
        )
        self.dq_head = nn.Linear(D, 4)
        self.mode_head = nn.Linear(D, 3)
        self.dgap_head = nn.Linear(D, 1)
        self.force_head = nn.Linear(D, 1)

    # ---------------- 原模型 1 编码（视觉-语言-动作历史） ----------------
    def base_forward_features(self, video, instruction_id, action_hist, hist_mask):
        B = video.size(0)
        pooled, spatial, spatial_hi = self.encode_frames(video)
        instr = self.instr_emb(instruction_id)
        video_tokens = self.temporal_pos(pooled)
        video_tokens = self.instr_film(video_tokens, instr)
        video_tokens = self.temporal_encoder(video_tokens)
        video_pool = video_tokens.mean(dim=1)

        h_hist = self.history_encoder(action_hist, hist_mask)
        z = self.fusion(torch.cat([video_pool, h_hist, instr], dim=-1))

        if self.spatial_pos is not None:
            last_spatial = self.bbox_spatial_proj(spatial_hi[:, -1]) + self.spatial_pos
        else:
            last_spatial = self.spatial_proj(spatial[:, -1])
        q_obj = self.bbox_query.expand(B, -1, -1) + self.bbox_instr_proj(instr).unsqueeze(1)
        q_obj = self.bbox_attn1(q_obj, last_spatial, last_spatial)
        q_obj = self.bbox_attn2(q_obj, last_spatial, last_spatial)
        bbox = torch.sigmoid(self.bbox_head(q_obj.squeeze(1)))
        bbox_place = self.predict_bbox_place_from_frame(video[:, -1])
        done_logit = self.done_head(z).squeeze(-1)
        return {
            "video_tokens": video_tokens,
            "z": z,
            "instr": instr,
            "bbox": bbox,
            "bbox_place": bbox_place,
            "done_logit": done_logit,
        }

    # ---------------- 共享状态/动作 Transformer ----------------
    def action_forward_features(self, feats, state_hist):
        B = state_hist.size(0)
        D = self.d_model
        state_tokens = self.state_encoder(self.state_pos(self.state_in(state_hist)))
        # 动作融合只使用状态 token + 视觉-语言 backbone 输出的抓取/放置框 token；
        # 原始视频 token / 动作历史上下文不进入动作头，避免闭环动作历史与示范分布偏移导致 OOD。
        video_tokens = torch.zeros(B, self.num_frames, D, dtype=state_hist.dtype, device=state_hist.device)
        bbox_g = self.bbox_g_in(feats["bbox"]).unsqueeze(1)
        bbox_p = self.bbox_p_in(feats["bbox_place"]).unsqueeze(1)
        if "instr" in feats:
            ctx = feats["instr"].unsqueeze(1)
        else:
            ctx = torch.zeros(B, 1, D, dtype=state_hist.dtype, device=state_hist.device)

        tokens = torch.cat([video_tokens, state_tokens, bbox_g, bbox_p, ctx], dim=1)
        type_ids = torch.cat([
            torch.zeros(12, dtype=torch.long, device=state_hist.device),
            torch.ones(12, dtype=torch.long, device=state_hist.device),
            torch.tensor([2], dtype=torch.long, device=state_hist.device),
            torch.tensor([3], dtype=torch.long, device=state_hist.device),
            torch.tensor([4], dtype=torch.long, device=state_hist.device),
        ])
        tokens = tokens + self.vla_type_emb(type_ids).unsqueeze(0)
        tokens = self.vla_pos(tokens)
        memory = self.vla_encoder(tokens)

        q = (self.action_queries + self.action_query_pos.pos[:, :self.vla_horizon, :]).expand(B, -1, -1)
        H = self.action_decoder(q, memory)
        out = {
            "dq": self.dq_head(H),
            "mode_logits": self.mode_head(H),
            "dgap": self.dgap_head(H),
            "force": F.softplus(self.force_head(H)),
        }
        if self.vla_use_phase_guard and self.state_dim >= 41:
            ph = state_hist[:, -1, 30:41] * self.phase_std + self.phase_mean
            phase_idx = ph.argmax(dim=-1)
            open_idx = (phase_idx == 0) | (phase_idx == 1) | (phase_idx == 2) |                        (phase_idx == 8) | (phase_idx == 9) | (phase_idx == 10)
            close_idx = (phase_idx == 3)
            hold_idx = (phase_idx == 4) | (phase_idx == 5) | (phase_idx == 6) | (phase_idx == 7)
            open_mask = open_idx.view(B, 1, 1)
            close_mask = close_idx.view(B, 1, 1)
            hold_mask = hold_idx.view(B, 1, 1)
            open_logits = torch.full_like(out["mode_logits"], -20.0)
            open_logits[..., 0] = 20.0
            close_logits = torch.full_like(out["mode_logits"], -20.0)
            close_logits[..., 1] = 20.0
            hold_logits = torch.full_like(out["mode_logits"], -20.0)
            hold_logits[..., 2] = 20.0
            mode = torch.where(hold_mask, hold_logits, out["mode_logits"])
            mode = torch.where(close_mask, close_logits, mode)
            mode = torch.where(open_mask, open_logits, mode)
            out["mode_logits"] = mode
            # 力控阶段保持足够夹持力下限（只作用于 phase 4-7，防止在线力反馈正反馈导致 F_target 衰减到掉物）
            force_floor = torch.where(hold_mask, torch.full_like(out["force"], 7.0), out["force"])
            out["force"] = torch.maximum(out["force"], force_floor)
        return out

    def forward(self, video, instruction_id, action_hist, hist_mask, state_hist):
        feats = self.base_forward_features(video, instruction_id, action_hist, hist_mask)
        act = self.action_forward_features(feats, state_hist)
        out = {
            "bbox": feats["bbox"],
            "bbox_place": feats["bbox_place"],
            "done_logit": feats["done_logit"],
        }
        out.update(act)
        return out


def build_vla_model(cfg):
    m = cfg["model1"]
    v = cfg.get("vla", {})
    l_max = max(1, int(m.get("l_max", cfg.get("data", {}).get("l_max", 160))))
    return UnifiedVLAModel(
        num_instructions=10,
        d_model=int(m["d_model"]),
        d_hist=int(m["d_hist"]),
        dropout=float(m["dropout"]),
        hist_dropout=float(m.get("hist_dropout", 0.15)),
        enc_channels=tuple(m["enc_channels"]),
        n_heads=int(m.get("n_heads", 4)),
        temporal_layers=int(m.get("temporal_layers", 2)),
        fusion_hidden=int(m.get("fusion_hidden", 512)),
        decoder_layers=int(m.get("decoder_layers", 2)),
        l_max=l_max,
        use_spatial_pos=bool(m.get("use_spatial_pos", True)),
        vla_horizon=int(v.get("horizon", 2)),
        vla_state_layers=int(v.get("state_layers", 2)),
        vla_action_layers=int(v.get("action_layers", 2)),
        vla_dropout=float(v.get("dropout", 0.1)),
        vla_use_phase_guard=bool(v.get("use_phase_guard", True)),
        state_dim=int(v.get("state_dim", 43)),
        phase_mean=v.get("phase_mean"),
        phase_std=v.get("phase_std"),
    )
