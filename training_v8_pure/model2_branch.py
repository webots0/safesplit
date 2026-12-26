"""v8_pure 模型 2：冻结的 v8_2box 基础策略 + TRANSPORT 阶段纯视觉/状态学习分支。

外部输入输出与原始模型 2 完全一致：
  state_hist [B,12,43] + safety_matrix [B,12,5] + bbox [B,8] -> actions [B,H,9]
服务端不计算任何坐标/IK/伺服；模型 1 的 bbox_place[4] 原始归一化框直接作为输入。

内部：
  - base：ActionChunkPolicy（v8_2box best_pred，权重冻结），负责非 TRANSPORT 阶段；
  - transport_head：小型 MLP，仅在 phase==TRANSPORT(6) 时使用，输入当前帧可得特征：
        q_norm[4] + ee_2d[2] + bbox_place[4] + gap/gapVel[2] + mode[3] + force/contact[5]
    不使用任何历史帧速度/qDes；目标方向只能来自模型1预测的 bbox_place（与抓取框同样
    是图像框输入），输出 Δq / mode / Δgap / F_target。
  - phase 由状态中原本的 phase one-hot (30:41) 经归一化统计反算后 argmax 得到（不新增外部输入）。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.model2 import ActionChunkPolicy


class ActionChunkPolicyPureBranch(nn.Module):
    def __init__(
        self,
        d_model=128,
        n_heads=4,
        dropout=0.1,
        state_layers=2,
        safety_layers=1,
        fusion_layers=2,
        decoder_layers=2,
        ffn=512,
        horizon=2,
        bbox_dim=8,
        transport_hidden=256,
        phase_mean=None,
        phase_std=None,
        ee2d_mean=None,
        ee2d_std=None,
    ):
        super().__init__()
        self.horizon = int(horizon)
        self.base = ActionChunkPolicy(
            d_model=d_model, n_heads=n_heads, dropout=dropout,
            state_layers=state_layers, safety_layers=safety_layers,
            fusion_layers=fusion_layers, decoder_layers=decoder_layers,
            ffn=ffn, horizon=self.horizon, bbox_dim=bbox_dim,
        )
        if phase_mean is None:
            phase_mean = [0.0] * 11
        if phase_std is None:
            phase_std = [1.0] * 11
        if ee2d_mean is None:
            ee2d_mean = [0.0, 0.0]
        if ee2d_std is None:
            ee2d_std = [1.0, 1.0]
        self.register_buffer("phase_mean", torch.tensor(phase_mean, dtype=torch.float32))
        self.register_buffer("phase_std", torch.tensor(phase_std, dtype=torch.float32))
        self.register_buffer("ee2d_mean", torch.tensor(ee2d_mean, dtype=torch.float32))
        self.register_buffer("ee2d_std", torch.tensor(ee2d_std, dtype=torch.float32))
        in_dim = 4 + 2 + 2 + 2 + 2 + 2 + 3 + 5  # 22
        self.transport_head = nn.Sequential(
            nn.Linear(in_dim, transport_hidden),
            nn.GELU(),
            nn.LayerNorm(transport_hidden),
            nn.Linear(transport_hidden, transport_hidden),
            nn.GELU(),
            nn.Linear(transport_hidden, self.horizon * 9),
        )

    def transport_features(self, state_hist, bbox):
        s = state_hist[:, -1, :]
        ee2d = s[:, 41:43] * self.ee2d_std + self.ee2d_mean
        box = bbox[:, 4:8]
        cx = 0.5 * (box[:, 0] + box[:, 2])
        cy = 0.5 * (box[:, 1] + box[:, 3])
        bw = box[:, 2] - box[:, 0]
        bh = box[:, 3] - box[:, 1]
        dx_img = cx - ee2d[:, 0]
        dy_img = cy - ee2d[:, 1]
        return torch.cat([
            s[:, 0:4], ee2d, torch.stack([cx, cy, bw, bh, dx_img, dy_img], dim=-1),
            s[:, 20:22], s[:, 22:25], s[:, 25:30],
        ], dim=-1)

    def head_forward(self, state_hist, bbox):
        B = state_hist.size(0)
        raw = self.transport_head(self.transport_features(state_hist, bbox)).view(B, self.horizon, 9)
        return {
            "dq": raw[..., 0:4],
            "mode_logits": raw[..., 4:7],
            "dgap": raw[..., 7:8],
            "force": F.softplus(raw[..., 8:9]),
        }

    def forward(self, state_hist, safety_matrix, bbox):
        B = state_hist.size(0)
        base_out = self.base(state_hist, safety_matrix, bbox)
        ph = state_hist[:, -1, 30:41] * self.phase_std + self.phase_mean
        phase_idx = ph.argmax(dim=-1)
        mask = (phase_idx == 6).view(B, 1, 1).to(base_out["dq"].dtype)
        t_out = self.head_forward(state_hist, bbox)
        out = {}
        for k in ("dq", "mode_logits", "dgap", "force"):
            out[k] = base_out[k] * (1.0 - mask) + t_out[k] * mask
        return out
