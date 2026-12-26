"""模型 1 (v6 单视角 256×256)：SafetyWorldModelV6 — 32x32 高分辨率 bbox 分支 + 1024 网格空间位置编码
输入：video [B,12,3,256,256]、instruction_id [B]、action_hist [B,160,9]、hist_mask [B,160]
输出：safety [B,12,5] ∈ [-1,1]、threshold_logits [B,12,5]、gate_logit [B,1]、
      bbox [B,4] ∈ [0,1]、done_logit [B,1]
说明：FrameEncoder 对 256×256 输入在 block2 输出 32×32 特征（1024 tokens），
      block3 输出 16×16（256 tokens）全局特征；bbox 分支在 32×32 高分辨率特征上做注意力。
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


class SafetyWorldModelV6(nn.Module):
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
        input_size=256,
        action_dim=9,
        safety_dim=5,
        use_spatial_pos=True,
    ):
        super().__init__()
        self.num_frames = num_frames
        self.horizon = horizon
        self.l_max = l_max
        self.input_size = int(input_size)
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
        # v6：bbox 头使用 block2 高分辨率空间特征（256 输入 → 32×32 = 1024 tokens）+ 网格位置编码
        if use_spatial_pos:
            self.bbox_spatial_proj = nn.Linear(enc_channels[2], d_model)
            grid = max(1, self.input_size // 8)
            self.bbox_grid = grid
            self.spatial_pos = nn.Parameter(torch.zeros(1, grid * grid, d_model))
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
        self.done_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )

    def encode_frames(self, video):
        """输入 video [B,T,3,256,256]。
        为在 GTX 1650 4GB 上高效训练 256×256 输入：
          - 12 帧时序/安全上下文统一在内部双线性下采样到 128×128 后过共享 FrameEncoder（block2 16×16, block3 8×8）；
          - 当前帧（最后一帧）再以完整 256×256 分辨率过 stem→block1→block2，
            得到 32×32=1024 个高分辨率 bbox 空间 token（供 bbox 分支精确定位小目标）。
        模型对外的输入仍是完整 [B,12,3,256,256] 视频，256×256 当前帧的原始像素直接参与 bbox 特征提取。
        """
        B, T, C, H, W = video.shape
        ctx_size = 128
        if H != ctx_size or W != ctx_size:
            x = F.interpolate(video.reshape(B * T, C, H, W), size=(ctx_size, ctx_size),
                              mode="bilinear", align_corners=False)
        else:
            x = video.reshape(B * T, C, H, W)
        fe = self.frame_encoder
        f = fe.stem(x)
        f = fe.block1(f)
        f = fe.block2(f)                            # [B*T, C_mid, 16, 16]
        hi_ctx = f
        feat = fe.block3(f)                         # [B*T, C_enc, 8, 8]
        C_enc = feat.size(1)
        flat = feat.flatten(2)                      # [B*T, C_enc, 64]
        pooled = flat.mean(dim=-1)                  # [B*T, C_enc]
        pooled = pooled.reshape(B, T, C_enc)
        pooled = self.frame_pool_proj(pooled)       # [B, T, D]
        n_low = flat.size(2)
        spatial = flat.reshape(B, T, C_enc, n_low).permute(0, 1, 3, 2)  # [B,T,64,C_enc]

        if self.spatial_pos is not None and H == 256 and W == 256:
            # 高分辨率 bbox 分支：只对当前帧（最后一帧）在 256×256 上提取 block2 32×32 特征
            last = video[:, -1].reshape(B, C, H, W)
            fh = fe.block2(fe.block1(fe.stem(last)))  # [B, C_mid, 32, 32]
            C_hi = fh.size(1)
            n_hi = fh.size(2) * fh.size(3)
            spatial_hi = fh.flatten(2).permute(0, 2, 1).unsqueeze(1)  # [B,1,N_hi,C_hi]
        else:
            C_hi = hi_ctx.size(1)
            n_hi = hi_ctx.size(2) * hi_ctx.size(3)
            spatial_hi = hi_ctx.flatten(2).permute(0, 2, 1).reshape(B, T, n_hi, C_hi)
        return pooled, spatial, spatial_hi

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
            last_spatial = self.bbox_spatial_proj(spatial_hi[:, -1])
            if last_spatial.size(1) == self.spatial_pos.size(1):
                pos = self.spatial_pos
            else:
                g_old = max(1, int(round(self.spatial_pos.size(1) ** 0.5)))
                g_new = max(1, int(round(last_spatial.size(1) ** 0.5)))
                pos = self.spatial_pos.reshape(1, g_old, g_old, -1).permute(0, 3, 1, 2)
                pos = F.interpolate(pos, size=(g_new, g_new), mode="bilinear", align_corners=False)
                pos = pos.permute(0, 2, 3, 1).reshape(1, g_new * g_new, -1)
            last_spatial = last_spatial + pos  # [B,N_hi,D]
        else:
            last_spatial = self.spatial_proj(spatial[:, -1])        # [B,64,D]
        q = self.bbox_query.expand(B, -1, -1) + self.bbox_instr_proj(instr).unsqueeze(1)
        q = self.bbox_attn1(q, last_spatial, last_spatial)
        q = self.bbox_attn2(q, last_spatial, last_spatial)
        bbox = torch.sigmoid(self.bbox_head(q.squeeze(1)))          # [B,4]

        done_logit = self.done_head(z).squeeze(-1)                  # [B]

        out = {
            "safety": safety,
            "threshold_logits": threshold_logits,
            "gate_logit": gate_logit,
            "bbox": bbox,
            "done_logit": done_logit,
        }
        return out

    def encoder_parameters(self):
        return list(self.frame_encoder.parameters())

    def other_parameters(self):
        enc_ids = {id(p) for p in self.frame_encoder.parameters()}
        return [p for p in self.parameters() if id(p) not in enc_ids]
