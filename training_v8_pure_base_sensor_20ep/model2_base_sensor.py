"""v8_pure_base_sensor 模型 2：冻结 base + TRANSPORT 分支 + 抓取分支，输入 22 维真实可获取状态。

外部输入：
  state_hist[12,22] + safety_matrix[12,5] + bbox[8] -> action_chunk[2,9]
  phase_idx 由网页阶段估计 / 原始状态 phase one-hot 得到，单独作为内部路由/模式约束输入，
  不包含在 22 维传感器状态里。

22 维状态布局：
  q[4] + qd[4] + tau[4] + gap + gapVel + mode[3] + F[2] + contact + ee_2d[2]
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.model2 import ActionChunkPolicy


class ActionChunkPolicyPureBaseSensor(nn.Module):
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
        state_dim=22,
        transport_hidden=256,
        grasp_hidden=256,
        ee2d_mean=None,
        ee2d_std=None,
    ):
        super().__init__()
        self.horizon = int(horizon)
        self.state_dim = int(state_dim)
        self.base = ActionChunkPolicy(
            state_dim=self.state_dim,
            d_model=d_model, n_heads=n_heads, dropout=dropout,
            state_layers=state_layers, safety_layers=safety_layers,
            fusion_layers=fusion_layers, decoder_layers=decoder_layers,
            ffn=ffn, horizon=self.horizon, bbox_dim=bbox_dim,
        )
        if ee2d_mean is None:
            ee2d_mean = [0.0, 0.0]
        if ee2d_std is None:
            ee2d_std = [1.0, 1.0]
        self.register_buffer("ee2d_mean", torch.tensor(ee2d_mean, dtype=torch.float32))
        self.register_buffer("ee2d_std", torch.tensor(ee2d_std, dtype=torch.float32))

        def make_head(in_dim, hidden):
            return nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.GELU(),
                nn.LayerNorm(hidden),
                nn.Linear(hidden, hidden),
                nn.GELU(),
                nn.Linear(hidden, self.horizon * 9),
            )

        # 20 dims: q4 + ee2d2 + box[cx,cy,w,h,diff]6 + gap2 + mode3 + force/contact3
        self.transport_head = make_head(20, transport_hidden)
        # 31 dims: same 20 + phase one-hot 11
        self.grasp_head = make_head(31, grasp_hidden)

    def _box_features(self, state_hist, box):
        s = state_hist[:, -1, :]
        ee2d = s[:, 20:22] * self.ee2d_std + self.ee2d_mean
        cx = 0.5 * (box[:, 0] + box[:, 2])
        cy = 0.5 * (box[:, 1] + box[:, 3])
        bw = box[:, 2] - box[:, 0]
        bh = box[:, 3] - box[:, 1]
        dx_img = cx - ee2d[:, 0]
        dy_img = cy - ee2d[:, 1]
        return torch.cat([
            s[:, 0:4], ee2d,
            torch.stack([cx, cy, bw, bh, dx_img, dy_img], dim=-1),
            s[:, 12:14], s[:, 14:17], s[:, 17:20],
        ], dim=-1)

    def transport_features(self, state_hist, bbox):
        return self._box_features(state_hist, bbox[:, 4:8])

    def grasp_features(self, state_hist, bbox, phase_idx=None):
        base_feat = self._box_features(state_hist, bbox[:, 0:4])
        B = state_hist.size(0)
        if phase_idx is None:
            phase_idx = torch.zeros(B, dtype=torch.long, device=state_hist.device)
        ph = F.one_hot(phase_idx.clamp(0, 10).long(), num_classes=11).to(base_feat.dtype)
        return torch.cat([base_feat, ph], dim=-1)

    def _raw_to_action(self, raw, B):
        raw = raw.view(B, self.horizon, 9)
        return {
            "dq": raw[..., 0:4],
            "mode_logits": raw[..., 4:7],
            "dgap": raw[..., 7:8],
            "force": F.softplus(raw[..., 8:9]),
        }

    def transport_forward(self, state_hist, bbox):
        B = state_hist.size(0)
        return self._raw_to_action(self.transport_head(self.transport_features(state_hist, bbox)), B)

    def grasp_forward(self, state_hist, bbox, phase_idx=None):
        B = state_hist.size(0)
        return self._raw_to_action(self.grasp_head(self.grasp_features(state_hist, bbox, phase_idx)), B)

    def head_forward(self, state_hist, bbox, phase_idx=None):
        return self.grasp_forward(state_hist, bbox, phase_idx)

    def forward(self, state_hist, safety_matrix, bbox, phase_idx=None):
        B = state_hist.size(0)
        base_out = self.base(state_hist, safety_matrix, bbox)
        if phase_idx is None:
            phase_idx = torch.zeros(B, dtype=torch.long, device=state_hist.device)
        phase_idx = phase_idx.long()
        t_mask = (phase_idx == 6).view(B, 1, 1).to(base_out["dq"].dtype)
        g_mask = ((phase_idx == 1) | (phase_idx == 2)).view(B, 1, 1).to(base_out["dq"].dtype)
        t_out = self.transport_forward(state_hist, bbox)
        g_out = self.grasp_forward(state_hist, bbox, phase_idx)
        out = {}
        for k in ("mode_logits", "dgap", "force"):
            out[k] = base_out[k]
        open_idx = (phase_idx == 8) | (phase_idx == 9) | (phase_idx == 10)
        hold_idx = (phase_idx == 5) | (phase_idx == 6) | (phase_idx == 7)
        open_mask = open_idx.view(B, 1, 1)
        hold_mask = hold_idx.view(B, 1, 1)
        open_logits = torch.full_like(base_out["mode_logits"], -20.0)
        open_logits[..., 0] = 20.0
        hold_logits = torch.full_like(base_out["mode_logits"], -20.0)
        hold_logits[..., 2] = 20.0
        mode_out = torch.where(hold_mask, hold_logits, base_out["mode_logits"])
        mode_out = torch.where(open_mask, open_logits, mode_out)
        out["mode_logits"] = mode_out
        dq = base_out["dq"] * (1.0 - t_mask - g_mask).clamp(0.0, 1.0)
        dq = dq + t_out["dq"] * t_mask + g_out["dq"] * g_mask
        out["dq"] = dq
        return out
