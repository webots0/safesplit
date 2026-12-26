"""模型 1 双框版：SafetyWorldModelTwoBox — 输入同 v8 单视角 128×128，同时输出 bbox_grasp 与 bbox_place
输入：video [B,12,3,128,128]（相机高位固定高度、绕竖直轴随机械臂底座同步旋转）、
      instruction_id [B]、action_hist [B,160,9]、hist_mask [B,160]
输出：safety [B,12,5] ∈ [-1,1]、threshold_logits [B,12,5]、gate_logit [B,1]、
      bbox [B,4]（抓取物体框）、bbox_place [B,4]（放置区目标框）、done_logit [B,1]
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.blocks import (
    CrossAttentionBlock,
    FiLM,
    FrameEncoder,
    MLP,
    PositionalEncoding,
    make_transformer_decoder,
    make_transformer_encoder,
)


class ActionHistoryEncoder(nn.Module):
    def __init__(self, action_dim=9, d_hist=128, n_heads=4, num_layers=2, dropout=0.15, l_max=96, out_dim=256):
        super().__init__()
        self.l_max = l_max
        self.d_hist = d_hist
        self.in_proj = nn.Sequential(
            nn.Linear(action_dim, d_hist),
            nn.LayerNorm(d_hist),
            nn.GELU(),
        )
        self.pos = PositionalEncoding(l_max, d_hist)
        self.encoder = make_transformer_encoder(
            d_hist, n_heads, dim_feedforward=d_hist * 4, num_layers=num_layers,
            dropout=dropout, norm_first=True,
        )
        self.length_emb = nn.Embedding(l_max + 1, d_hist * 2)
        self.out = nn.Sequential(
            nn.Linear(d_hist * 2, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, hist, mask):
        # hist: [B, L, 9], mask: [B, L] float (1=valid)
        B, L, _ = hist.shape
        x = self.in_proj(hist)
        x = self.pos(x)
        lengths = mask.sum(dim=1).long().clamp(0, L)
        zero_rows = (lengths == 0)
        attn_mask = mask > 0.5
        if zero_rows.any():
            attn_mask = attn_mask.clone()
            attn_mask[zero_rows, 0] = True  # 避免整行被 mask 掉产生 NaN
        key_padding_mask = ~attn_mask
        x = self.encoder(x, src_key_padding_mask=key_padding_mask)
        m = mask.unsqueeze(-1)
        denom = m.sum(dim=1).clamp(min=1.0)
        pooled = (x * m).sum(dim=1) / denom
        last_idx = (lengths - 1).clamp(min=0)
        last = x[torch.arange(B, device=x.device), last_idx]
        if zero_rows.any():
            z = zero_rows.float().unsqueeze(-1)
            pooled = pooled * (1.0 - z)
            last = last * (1.0 - z)
        len_feat = self.length_emb(lengths)
        h = torch.cat([pooled, last], dim=-1) + len_feat
        return self.out(h)


class SafetyWorldModelTwoBox(nn.Module):
    def __init__(
        self,
        num_instructions=10,
        d_model=256,
        d_hist=128,
        dropout=0.1,
        hist_dropout=0.15,
        enc_channels=(16, 32, 64, 128),
        n_heads=4,
        temporal_layers=2,
        fusion_hidden=512,
        decoder_layers=2,
        num_frames=12,
        horizon=12,
        l_max=160,
        action_dim=9,
        safety_dim=5,
        use_spatial_pos=True,
    ):
        super().__init__()
        self.num_frames = num_frames
        self.horizon = horizon
        self.l_max = l_max
        self.d_model = d_model

        # 1) 视觉编码器（帧级共享 CNN）
        self.frame_encoder = FrameEncoder(channels=enc_channels)
        enc_c = enc_channels[-1]
        self.frame_pool_proj = nn.Sequential(
            nn.Linear(enc_c, d_model),
            nn.LayerNorm(d_model),
        )
        self.spatial_proj = nn.Linear(enc_c, d_model)

        # 2) 指令嵌入与 FiLM
        self.instr_emb = nn.Embedding(num_instructions, d_model)
        self.instr_film = FiLM(d_model, d_model)

        # 3) 时间编码
        self.temporal_pos = PositionalEncoding(num_frames, d_model)
        self.temporal_encoder = make_transformer_encoder(
            d_model, n_heads, dim_feedforward=d_model * 4,
            num_layers=temporal_layers, dropout=dropout, norm_first=True,
        )

        # 4) 动作历史编码
        self.history_encoder = ActionHistoryEncoder(
            action_dim=action_dim, d_hist=d_hist, n_heads=n_heads,
            num_layers=2, dropout=hist_dropout, l_max=l_max, out_dim=d_model,
        )

        # 5) 多模态融合
        self.fusion = MLP(
            d_model * 3, fusion_hidden, d_model, dropout=0.15, norm=True,
        )

        # 6) 未来步解码
        self.horizon_queries = nn.Parameter(torch.zeros(1, horizon, d_model))
        nn.init.trunc_normal_(self.horizon_queries, std=0.02)
        self.horizon_pos = PositionalEncoding(horizon, d_model)
        self.horizon_decoder = make_transformer_decoder(
            d_model, n_heads, dim_feedforward=d_model * 4,
            num_layers=decoder_layers, dropout=dropout, norm_first=True,
        )

        # 7) 输出头
        self.safety_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, safety_dim),
        )
        self.threshold_head = nn.Linear(d_model, safety_dim)
        self.gate_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )
        # v5：bbox 头使用 16x16 高分辨率空间特征 + 256 网格位置编码，便于全桌面小目标定位
        if use_spatial_pos:
            self.bbox_spatial_proj = nn.Linear(enc_channels[2], d_model)
            self.spatial_pos = nn.Parameter(torch.zeros(1, 256, d_model))
            nn.init.trunc_normal_(self.spatial_pos, std=0.02)
        else:
            self.bbox_spatial_proj = None
            self.spatial_pos = None
        self.bbox_query = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.bbox_query, std=0.02)
        self.bbox_instr_proj = nn.Linear(d_model, d_model)
        self.bbox_attn1 = CrossAttentionBlock(d_model, n_heads, d_model * 4, dropout=dropout)
        self.bbox_attn2 = CrossAttentionBlock(d_model, n_heads, d_model * 4, dropout=dropout)
        self.bbox_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 4),
        )
        # 第二个 box：放置区目标框（独立小型高分辨率 CNN 从当前帧原图检测放置区环）
        # 放置区环是细线小目标，且原 frame_encoder 只为抓取物体训练，冻结特征对环不敏感，
        # 因此放置框分支使用独立 CNN 编码当前帧 (128x128 -> 32x32)，再热图 soft-argmax + 宽高回归。
        self.place_encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2, bias=False),   # 64x64
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),  # 32x32
            nn.GroupNorm(8, 64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=False),  # 32x32
            nn.GroupNorm(8, 64),
            nn.SiLU(inplace=True),
        )
        self.place_conv = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 1, kernel_size=1),
        )
        self.place_size_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 2),
        )
        self.done_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )

    def encode_frames(self, video):
        # video: [B, T, 3, H, W]
        B, T, C, H, W = video.shape
        x = video.reshape(B * T, C, H, W)
        fe = self.frame_encoder
        f = fe.stem(x)
        f = fe.block1(f)
        f = fe.block2(f)
        hi = f                                     # [B*T, C_mid, 16, 16] 高分辨率 bbox 特征
        feat = fe.block3(f)                        # [B*T, C_enc, 8, 8]
        C_enc = feat.size(1)
        flat = feat.flatten(2)                     # [B*T, C_enc, 64]
        pooled = flat.mean(dim=-1)                 # [B*T, C_enc]
        pooled = pooled.reshape(B, T, C_enc)
        pooled = self.frame_pool_proj(pooled)      # [B, T, D]
        spatial = flat.reshape(B, T, C_enc, 64).permute(0, 1, 3, 2)  # [B,T,64,C_enc]
        C_hi = hi.size(1)
        spatial_hi = hi.flatten(2).permute(0, 2, 1).reshape(B, T, 256, C_hi)  # [B,T,256,C_hi]
        return pooled, spatial, spatial_hi

    def place_forward(self, frame):
        """由当前帧原图 [B,3,128,128] 预测放置区 heatmap、中心、宽高与 bbox。"""
        B = frame.size(0)
        feat = self.place_encoder(frame)                       # [B,64,32,32]
        heat = self.place_conv(feat)                           # [B,1,32,32]
        Hb, Wb = heat.shape[-2], heat.shape[-1]
        alpha = torch.softmax(heat.reshape(B, -1), dim=1).view(B, 1, Hb, Wb)
        xs = (torch.arange(Wb, device=heat.device, dtype=heat.dtype) + 0.5) / Wb
        ys = (torch.arange(Hb, device=heat.device, dtype=heat.dtype) + 0.5) / Hb
        cx = (alpha.sum(dim=2).squeeze(1) * xs.unsqueeze(0)).sum(dim=1)
        cy = (alpha.sum(dim=3).squeeze(1) * ys.unsqueeze(0)).sum(dim=1)
        pooled_spot = (alpha * feat).sum(dim=(2, 3))           # [B,64]
        global_feat = feat.mean(dim=(2, 3))                    # [B,64]
        wh_logits = self.place_size_head(torch.cat([pooled_spot, global_feat], dim=1))
        bw = 0.01 + 0.12 * torch.sigmoid(wh_logits[:, 0])
        bh = 0.01 + 0.12 * torch.sigmoid(wh_logits[:, 1])
        bbox_place = torch.stack([
            (cx - bw / 2).clamp(0.0, 1.0), (cy - bh / 2).clamp(0.0, 1.0),
            (cx + bw / 2).clamp(0.0, 1.0), (cy + bh / 2).clamp(0.0, 1.0),
        ], dim=-1)
        return {"heat_logits": heat, "bbox_place": bbox_place, "cx": cx, "cy": cy, "bw": bw, "bh": bh}

    def predict_bbox_place_from_frame(self, frame):
        return self.place_forward(frame)["bbox_place"]

    def forward(self, video, instruction_id, action_hist, hist_mask, return_aux=False):
        B = video.size(0)
        T = video.size(1)
        pooled, spatial, spatial_hi = self.encode_frames(video)   # [B,T,D], [B,T,64,C_enc], [B,T,256,C_mid]
        instr = self.instr_emb(instruction_id)        # [B,D]
        video_tokens = self.temporal_pos(pooled)
        video_tokens = self.instr_film(video_tokens, instr)
        video_tokens = self.temporal_encoder(video_tokens)  # [B,T,D]
        video_pool = video_tokens.mean(dim=1)               # [B,D]

        h_hist = self.history_encoder(action_hist, hist_mask)
        z = self.fusion(torch.cat([video_pool, h_hist, instr], dim=-1))  # [B,D]

        queries = (self.horizon_queries + self.horizon_pos.pos[:, :self.horizon, :]).expand(B, -1, -1)
        memory = torch.cat([video_tokens, z.unsqueeze(1)], dim=1)  # [B,T+1,D]
        H = self.horizon_decoder(queries, memory)                   # [B,horizon,D]

        safety = torch.tanh(self.safety_head(H))                    # [B,12,5]
        threshold_logits = self.threshold_head(H)                   # [B,12,5]
        gate_logit = self.gate_head(H.mean(dim=1)).squeeze(-1)      # [B]

        # 2D 目标框头：使用当前帧（最后一帧）的空间 token
        if self.spatial_pos is not None:
            last_spatial = self.bbox_spatial_proj(spatial_hi[:, -1]) + self.spatial_pos  # [B,256,D]
        else:
            last_spatial = self.spatial_proj(spatial[:, -1])        # [B,64,D]
        q_obj = self.bbox_query.expand(B, -1, -1) + self.bbox_instr_proj(instr).unsqueeze(1)
        q_obj = self.bbox_attn1(q_obj, last_spatial, last_spatial)
        q_obj = self.bbox_attn2(q_obj, last_spatial, last_spatial)
        bbox = torch.sigmoid(self.bbox_head(q_obj.squeeze(1)))      # [B,4] 抓取物体框

        # 放置区框：独立高分辨率 CNN 从当前帧原图检测放置区环
        bbox_place = self.predict_bbox_place_from_frame(video[:, -1])

        done_logit = self.done_head(z).squeeze(-1)                  # [B]

        out = {
            "safety": safety,
            "threshold_logits": threshold_logits,
            "gate_logit": gate_logit,
            "bbox": bbox,
            "bbox_place": bbox_place,
            "done_logit": done_logit,
        }
        return out

    def encoder_parameters(self):
        return list(self.frame_encoder.parameters())

    def other_parameters(self):
        enc_ids = {id(p) for p in self.frame_encoder.parameters()}
        return [p for p in self.parameters() if id(p) not in enc_ids]
