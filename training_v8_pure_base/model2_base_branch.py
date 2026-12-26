"""v8_pure_base 模型 2：冻结 base + TRANSPORT 分支 + 抓取接近/下降学习分支。

外部输入输出与原始模型 2 完全一致（无新增坐标/goal/服务端 IK）：
  state_hist [B,12,43] + safety_matrix [B,12,5] + bbox [B,8] -> actions [B,H,9]

内部路由：
  - base：冻结的 v8_2box ActionChunkPolicy，负责接触/力控/释放/回收等阶段；
  - transport_head：沿用 v8_pure 的 TRANSPORT 学习分支（phase=6，使用 bbox_place）；
  - grasp_head：新增的 MOVE_ABOVE/DESCEND 学习分支（phase=1/2，使用 bbox_grasp），
    输入特征全部来自原始 state_hist / bbox：
        q_norm[4] + ee_2d[2] + bbox_grasp[cx,cy,w,h](4) + [cx-ee_x,cy-ee_y](2)
        + gap/gapVel[2] + mode[3] + force/contact[5] + phase_onehot[11]
  - phase_idx 由 state_hist 中原本的 phase one-hot (30:41) 经归一化统计反算得到。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.model2 import ActionChunkPolicy


class ActionChunkPolicyPureBaseBranch(nn.Module):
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
        grasp_hidden=256,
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

        def make_head(in_dim, hidden):
            return nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.GELU(),
                nn.LayerNorm(hidden),
                nn.Linear(hidden, hidden),
                nn.GELU(),
                nn.Linear(hidden, self.horizon * 9),
            )

        # 22 dims: q4 + ee2d2 + box[cx,cy,w,h]4 + offset2 + gap2 + mode3 + force5
        self.transport_head = make_head(22, transport_hidden)
        # 33 dims: same 22 + phase one-hot 11
        self.grasp_head = make_head(33, grasp_hidden)

    def _phase_onehot(self, state_hist):
        return state_hist[:, -1, 30:41] * self.phase_std + self.phase_mean

    def _box_features(self, state_hist, box):
        s = state_hist[:, -1, :]
        ee2d = s[:, 41:43] * self.ee2d_std + self.ee2d_mean
        cx = 0.5 * (box[:, 0] + box[:, 2])
        cy = 0.5 * (box[:, 1] + box[:, 3])
        bw = box[:, 2] - box[:, 0]
        bh = box[:, 3] - box[:, 1]
        dx_img = cx - ee2d[:, 0]
        dy_img = cy - ee2d[:, 1]
        return torch.cat([
            s[:, 0:4], ee2d,
            torch.stack([cx, cy, bw, bh, dx_img, dy_img], dim=-1),
            s[:, 20:22], s[:, 22:25], s[:, 25:30],
        ], dim=-1)

    def transport_features(self, state_hist, bbox):
        return self._box_features(state_hist, bbox[:, 4:8])

    def grasp_features(self, state_hist, bbox):
        base_feat = self._box_features(state_hist, bbox[:, 0:4])
        return torch.cat([base_feat, self._phase_onehot(state_hist)], dim=-1)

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

    def grasp_forward(self, state_hist, bbox):
        B = state_hist.size(0)
        return self._raw_to_action(self.grasp_head(self.grasp_features(state_hist, bbox)), B)

    # 训练/评估脚本的通用名称：本模块训练的是 grasp_head
    def head_forward(self, state_hist, bbox):
        return self.grasp_forward(state_hist, bbox)

    def forward(self, state_hist, safety_matrix, bbox):
        B = state_hist.size(0)
        base_out = self.base(state_hist, safety_matrix, bbox)
        ph = self._phase_onehot(state_hist)
        phase_idx = ph.argmax(dim=-1)
        t_mask = (phase_idx == 6).view(B, 1, 1).to(base_out["dq"].dtype)
        g_mask = ((phase_idx == 1) | (phase_idx == 2)).view(B, 1, 1).to(base_out["dq"].dtype)
        t_out = self.transport_forward(state_hist, bbox)
        g_out = self.grasp_forward(state_hist, bbox)
        out = {}
        # 模型 2 的 Δq 在 TRANSPORT / 抓取接近下降阶段由学习分支输出；
        # mode/gap/force 统一沿用冻结 base（演示标签训练的接触/夹爪/力控头），
        # 避免分支在搬运中途误判 open 或力控标签抖动导致掉物。
        for k in ("mode_logits", "dgap", "force"):
            out[k] = base_out[k]
        # 夹爪模式按当前 phase（模型输入 state_hist 的 phase one-hot）做一致化约束：
        # 接近/释放/回收阶段保持 open，夹持/搬运/下放阶段保持 force；闭合/加载阶段保留 base。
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
