"""模型 1（双固定相机输入版本）：SafetyWorldModelMultiView

输入：
  video [B, 12, 2, 3, 128, 128]  (2 = cam0 + cam1；也兼容 [B,12,3,128,128] 自动视为 1 视角)
  instruction_id [B], action_hist [B,96,9], hist_mask [B,96]
输出（与 v1/v2/v3 的单视角模型完全相同）：
  safety [B,12,5] ∈ [-1,1]、threshold_logits [B,12,5]、gate_logit [B,1]、
  bbox [B,4] ∈ [0,1]（含义仍为 cam0 原固定相机图像坐标系下的目标框）、
  done_logit [B,1]

结构变化只在视觉输入侧：
  1) 共享 frame_encoder 对 B×T×V 帧编码；
  2) 加可学习 view_embedding 标记 cam0 / cam1；
  3) 逐帧对 2 个视角特征做轻量 MLP 融合（拼接各视角特征 + 均值）→ 时间 Transformer；
  4) bbox 头仍只使用 cam0 最后帧的空间 token，因此单 box 坐标语义与旧模型完全一致；
  5) 时间编码器、指令 FiLM、动作历史编码器、未来解码器、各输出头结构与旧模型一致。
"""
import torch
import torch.nn as nn

from models.blocks import (
    CrossAttentionBlock,
    FiLM,
    FrameEncoder,
    MLP,
    PositionalEncoding,
    make_transformer_decoder,
    make_transformer_encoder,
)
from models.model1 import ActionHistoryEncoder


class SafetyWorldModelMultiView(nn.Module):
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
        l_max=96,
        action_dim=9,
        safety_dim=5,
        num_views=2,
        use_spatial_pos=True,
    ):
        super().__init__()
        self.num_frames = num_frames
        self.horizon = horizon
        self.l_max = l_max
        self.d_model = d_model
        self.num_views = max(1, int(num_views))

        # 1) 视觉编码器（所有视角/帧共享 CNN 权重）
        self.frame_encoder = FrameEncoder(channels=enc_channels)
        enc_c = enc_channels[-1]
        self.frame_pool_proj = nn.Sequential(
            nn.Linear(enc_c, d_model),
            nn.LayerNorm(d_model),
        )
        self.spatial_proj = nn.Linear(enc_c, d_model)

        # 视角 embedding + 逐时刻跨视角融合
        self.view_emb = nn.Embedding(self.num_views, d_model)
        if self.num_views > 1:
            self.view_fusion = nn.Sequential(
                nn.Linear((self.num_views + 1) * d_model, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model),
                nn.LayerNorm(d_model),
            )
        else:
            self.view_fusion = None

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

        # 7) 输出头（与旧模型一致）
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
        # v5：bbox 头使用 cam0 的 16x16 高分辨率特征 + 256 网格位置编码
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
        self.done_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )

    def encode_frames(self, video):
        # 兼容 [B,T,3,H,W]（自动视为 1 视角）
        if video.dim() == 5:
            video = video.unsqueeze(2)
        B, T, V, C, H, W = video.shape
        if V != self.num_views:
            raise ValueError(f"video has {V} views, model expects {self.num_views}")
        x = video.reshape(B * T * V, C, H, W)
        fe = self.frame_encoder
        f = fe.stem(x)
        f = fe.block1(f)
        f = fe.block2(f)
        hi = f                                                        # [B*T*V, C_mid, 16, 16]
        feat = fe.block3(f)                                           # [B*T*V, C_enc, 8, 8]
        C_enc = feat.size(1)
        flat = feat.flatten(2)                                        # [B*T*V, C_enc, 64]
        pooled_c = flat.mean(dim=-1).view(B, T, V, C_enc)             # [B,T,V,C_enc]
        pooled_v = self.frame_pool_proj(pooled_c.reshape(B * T * V, C_enc)).view(B, T, V, self.d_model)
        pooled_v = pooled_v + self.view_emb.weight.view(1, 1, V, self.d_model)

        if self.num_views > 1:
            # 每个时刻融合 V 个视角：拼接各视角特征 + 视角均值 → MLP
            mean_v = pooled_v.mean(dim=2)                             # [B,T,D]
            fusion_in = torch.cat([pooled_v.reshape(B, T, V * self.d_model), mean_v], dim=-1)
            pooled = self.view_fusion(fusion_in)                      # [B,T,D]
        else:
            pooled = pooled_v[:, :, 0, :]                             # [B,T,D]

        # 空间 token：bbox 头仍只用 cam0（视角 0）最后帧
        flat_v = flat.view(B, T, V, C_enc, 64).permute(0, 1, 2, 4, 3)  # [B,T,V,64,C_enc]
        spatial_cam0 = flat_v[:, :, 0]                                 # [B,T,64,C_enc]
        C_hi = hi.size(1)
        hi_v = hi.flatten(2).permute(0, 2, 1).view(B, T, V, 256, C_hi)  # [B,T,V,256,C_hi]
        spatial_hi_cam0 = hi_v[:, :, 0]                                 # [B,T,256,C_hi]
        return pooled, spatial_cam0, spatial_hi_cam0

    def forward(self, video, instruction_id, action_hist, hist_mask, return_aux=False):
        B = video.size(0)
        pooled, spatial_cam0, spatial_hi_cam0 = self.encode_frames(video)  # [B,T,D], [B,T,64,C_enc], [B,T,256,C_mid]
        instr = self.instr_emb(instruction_id)                        # [B,D]
        video_tokens = self.temporal_pos(pooled)
        video_tokens = self.instr_film(video_tokens, instr)
        video_tokens = self.temporal_encoder(video_tokens)            # [B,T,D]
        video_pool = video_tokens.mean(dim=1)                         # [B,D]

        h_hist = self.history_encoder(action_hist, hist_mask)
        z = self.fusion(torch.cat([video_pool, h_hist, instr], dim=-1))  # [B,D]

        queries = (self.horizon_queries + self.horizon_pos.pos[:, :self.horizon, :]).expand(B, -1, -1)
        memory = torch.cat([video_tokens, z.unsqueeze(1)], dim=1)     # [B,T+1,D]
        H = self.horizon_decoder(queries, memory)                     # [B,horizon,D]

        safety = torch.tanh(self.safety_head(H))                      # [B,12,5]
        threshold_logits = self.threshold_head(H)                     # [B,12,5]
        gate_logit = self.gate_head(H.mean(dim=1)).squeeze(-1)        # [B]

        # 单 box 头：仍只 attend cam0 最后帧空间 token，坐标语义与旧模型一致
        if self.spatial_pos is not None:
            last_spatial = self.bbox_spatial_proj(spatial_hi_cam0[:, -1]) + self.spatial_pos  # [B,256,D]
        else:
            last_spatial = self.spatial_proj(spatial_cam0[:, -1])     # [B,64,D]
        q = self.bbox_query.expand(B, -1, -1) + self.bbox_instr_proj(instr).unsqueeze(1)
        q = self.bbox_attn1(q, last_spatial, last_spatial)
        q = self.bbox_attn2(q, last_spatial, last_spatial)
        bbox = torch.sigmoid(self.bbox_head(q.squeeze(1)))            # [B,4] cam0 坐标系

        done_logit = self.done_head(z).squeeze(-1)                    # [B]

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
