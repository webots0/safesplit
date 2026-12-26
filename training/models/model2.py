"""模型 2：ActionChunkPolicy
输入：state_hist [B,12,43]、safety_matrix [B,12,5]、bbox [B,4]
输出：action_chunk 分量：
  dq [B,12,4]（标准化空间）、mode_logits [B,12,3]、
  dgap [B,12,1]（标准化空间）、force [B,12,1]（N，Softplus >= 0）
"""
import torch
import torch.nn as nn

from .blocks import (
    FiLM,
    MLP,
    PositionalEncoding,
    make_transformer_decoder,
    make_transformer_encoder,
)


class ActionChunkPolicy(nn.Module):
    def __init__(
        self,
        state_dim=43,
        safety_dim=5,
        bbox_dim=4,
        d_model=128,
        n_heads=4,
        dropout=0.1,
        state_layers=2,
        safety_layers=1,
        fusion_layers=2,
        decoder_layers=2,
        ffn=512,
        num_frames=12,
        horizon=12,
    ):
        super().__init__()
        self.d_model = d_model
        self.horizon = horizon
        self.num_frames = num_frames

        # 1) 状态编码器
        self.state_in = nn.Sequential(
            nn.Linear(state_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.state_pos = PositionalEncoding(num_frames, d_model)
        self.state_encoder = make_transformer_encoder(
            d_model, n_heads, dim_feedforward=ffn, num_layers=state_layers,
            dropout=dropout, norm_first=True,
        )

        # 2) 安全矩阵编码器
        self.safety_in = nn.Sequential(
            nn.Linear(safety_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.safety_pos = PositionalEncoding(num_frames, d_model)
        self.safety_conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, d_model),
            nn.GELU(),
        )
        self.safety_encoder = make_transformer_encoder(
            d_model, n_heads, dim_feedforward=ffn, num_layers=safety_layers,
            dropout=dropout, norm_first=True,
        )

        # 3) bbox 编码 + FiLM
        self.bbox_enc = MLP(bbox_dim, d_model, d_model, dropout=dropout)
        self.state_film = FiLM(d_model, d_model)

        # 4) memory 融合
        self.token_type_emb = nn.Embedding(3, d_model)  # 0 state, 1 safety, 2 bbox
        self.memory_pos = PositionalEncoding(num_frames * 2 + 1, d_model)
        self.memory_encoder = make_transformer_encoder(
            d_model, n_heads, dim_feedforward=ffn, num_layers=fusion_layers,
            dropout=dropout, norm_first=True,
        )

        # 5) 未来步解码
        self.future_queries = nn.Parameter(torch.zeros(1, horizon, d_model))
        nn.init.trunc_normal_(self.future_queries, std=0.02)
        self.horizon_pos = PositionalEncoding(horizon, d_model)
        self.decoder = make_transformer_decoder(
            d_model, n_heads, dim_feedforward=ffn, num_layers=decoder_layers,
            dropout=dropout, norm_first=True,
        )

        # 6) 输出头
        self.dq_head = nn.Linear(d_model, 4)
        self.mode_head = nn.Linear(d_model, 3)
        self.dgap_head = nn.Linear(d_model, 1)
        self.force_head = nn.Linear(d_model, 1)

    def forward(self, state_hist, safety_matrix, bbox):
        B = state_hist.size(0)
        T = state_hist.size(1)

        state_tokens = self.state_encoder(self.state_pos(self.state_in(state_hist)))  # [B,T,D]
        safety_tokens = self.safety_in(safety_matrix)
        safety_tokens = self.safety_pos(safety_tokens)
        safety_tokens = self.safety_conv(safety_tokens.transpose(1, 2)).transpose(1, 2)  # [B,T,D]
        safety_tokens = self.safety_encoder(safety_tokens)

        bbox_token = self.bbox_enc(bbox).unsqueeze(1)  # [B,1,D]
        state_tokens = self.state_film(state_tokens, bbox_token.squeeze(1))

        type_ids = torch.cat([
            torch.zeros(T, dtype=torch.long, device=state_hist.device),
            torch.ones(T, dtype=torch.long, device=state_hist.device),
            torch.full((1,), 2, dtype=torch.long, device=state_hist.device),
        ])
        type_emb = self.token_type_emb(type_ids).unsqueeze(0)  # [1,2T+1,D]
        memory = torch.cat([state_tokens, safety_tokens, bbox_token], dim=1) + type_emb
        memory = self.memory_pos(memory)
        memory = self.memory_encoder(memory)  # [B,2T+1,D]

        queries = (self.future_queries + self.horizon_pos.pos[:, :self.horizon, :]).expand(B, -1, -1)
        H = self.decoder(queries, memory)  # [B,H,D]

        return {
            "dq": self.dq_head(H),                        # [B,H,4] normalized space
            "mode_logits": self.mode_head(H),             # [B,H,3]
            "dgap": self.dgap_head(H),                    # [B,H,1] normalized space
            "force": torch.nn.functional.softplus(self.force_head(H)),  # [B,H,1] N
        }
