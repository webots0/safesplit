"""基础网络模块：MLP、Transformer 编解码器、FiLM、轻量视觉编码器。"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim=None, dropout=0.0, norm=False, activation="gelu"):
        super().__init__()
        out_dim = out_dim if out_dim is not None else hidden_dim
        layers = [nn.Linear(in_dim, hidden_dim)]
        if norm:
            layers.append(nn.LayerNorm(hidden_dim))
        layers.append(nn.GELU() if activation == "gelu" else nn.ReLU(inplace=True))
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class FiLM(nn.Module):
    """根据条件向量生成 scale/shift 调制特征。"""
    def __init__(self, cond_dim, feat_dim):
        super().__init__()
        self.feat_dim = feat_dim
        self.proj = nn.Sequential(
            nn.Linear(cond_dim, feat_dim * 2),
        )

    def forward(self, x, cond):
        # x: [B, T, D] or [B, D], cond: [B, C]
        gamma_beta = self.proj(cond)
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        if x.dim() == 3:
            gamma = gamma.unsqueeze(1)
            beta = beta.unsqueeze(1)
        return x * (1.0 + gamma) + beta


class ConvBlock(nn.Module):
    """轻量卷积下采样块（单层 3x3 Conv + GroupNorm + SiLU）。"""
    def __init__(self, in_ch, out_ch, stride=2):
        super().__init__()
        groups = 8 if out_ch >= 8 else 1
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class FrameEncoder(nn.Module):
    """共享帧级轻量 2D CNN 编码器（自包含，无需 torchvision）。
    输入 [N,3,128,128]，输出空间特征 [N,C,8,8]（默认 C=128）。
    """
    def __init__(self, channels=(16, 32, 64, 128)):
        super().__init__()
        c0, c1, c2, c3 = channels
        self.stem = nn.Sequential(
            nn.Conv2d(3, c0, kernel_size=5, stride=2, padding=2, bias=False),  # 64x64
            nn.GroupNorm(8, c0),
            nn.SiLU(inplace=True),
        )
        self.block1 = ConvBlock(c0, c1, stride=2)   # 32x32
        self.block2 = ConvBlock(c1, c2, stride=2)   # 16x16
        self.block3 = ConvBlock(c2, c3, stride=2)   # 8x8
        self.out_channels = c3

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        return x  # [N, out_channels, 8, 8]


class PositionalEncoding(nn.Module):
    def __init__(self, max_len, dim):
        super().__init__()
        self.pos = nn.Parameter(torch.zeros(1, max_len, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)

    def forward(self, x):
        # x: [B, T, D] (T <= max_len)
        return x + self.pos[:, :x.size(1), :]


def make_transformer_encoder(d_model, n_heads, dim_feedforward, num_layers, dropout=0.1, norm_first=True):
    layer = nn.TransformerEncoderLayer(
        d_model=d_model,
        nhead=n_heads,
        dim_feedforward=dim_feedforward,
        dropout=dropout,
        activation="gelu",
        batch_first=True,
        norm_first=norm_first,
    )
    return nn.TransformerEncoder(layer, num_layers=num_layers)


def make_transformer_decoder(d_model, n_heads, dim_feedforward, num_layers, dropout=0.1, norm_first=True):
    layer = nn.TransformerDecoderLayer(
        d_model=d_model,
        nhead=n_heads,
        dim_feedforward=dim_feedforward,
        dropout=dropout,
        activation="gelu",
        batch_first=True,
        norm_first=norm_first,
    )
    return nn.TransformerDecoder(layer, num_layers=num_layers)


class CrossAttentionBlock(nn.Module):
    def __init__(self, d_model, n_heads, dim_feedforward, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, query, key, value):
        q = query
        attn_out, _ = self.attn(q, key, value, need_weights=False)
        x = self.norm1(query + attn_out)
        x = self.norm2(x + self.ffn(x))
        return x
