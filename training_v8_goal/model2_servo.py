"""v8_goal 模型 2：双框基础策略 + TRANSPORT 阶段目标伺服分支（Goal-Servo）。

问题：仅把放置框/目标向量放进输入，基础模型仍会用 q/qd 历史惯性外推，忽略目标；
      而把运动学历史整体屏蔽又会破坏抓取/下降等基础控制。
方案：保留已在网页闭环中验证可完成抓取/力控/下降/释放的 v8_2box 模型 2（horizon=2）作为
      base 策略，额外增加一个仅由 (当前关节角 q, 目标相对向量 goal[3]) 驱动的小型 MLP
      servo_head；当 phase == TRANSPORT (6) 时用 servo_head 输出的 Δq 替换 base 的 Δq，
      其它阶段完全使用 base 策略。
servo_head 的训练目标由几何解析伺服（servo_goal.servo_transport_steps）生成：每步朝放置点
  水平移动 min(dist, max_step) 的关节增量，因此它等价于一个“学出来的目标伺服控制器”，
  输入包含显式 goal，部署时闭环重规划（目标每帧从模型1预测放置框重新反投影得到）。
"""
import torch
import torch.nn as nn

from models.model2 import ActionChunkPolicy
from models.blocks import MLP


class ActionChunkPolicyServo(nn.Module):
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
        goal_dim=3,
        servo_hidden=128,
    ):
        super().__init__()
        self.horizon = int(horizon)
        self.goal_dim = int(goal_dim)
        self.base = ActionChunkPolicy(
            d_model=d_model, n_heads=n_heads, dropout=dropout,
            state_layers=state_layers, safety_layers=safety_layers,
            fusion_layers=fusion_layers, decoder_layers=decoder_layers,
            ffn=ffn, horizon=self.horizon, bbox_dim=bbox_dim,
        )
        self.servo_head = nn.Sequential(
            nn.Linear(4 + self.goal_dim, servo_hidden),
            nn.GELU(),
            nn.Linear(servo_hidden, servo_hidden),
            nn.GELU(),
            nn.Linear(servo_hidden, self.horizon * 4),
        )

    def forward(self, state_hist, safety_matrix, bbox, goal=None, phase_idx=None):
        out = self.base(state_hist, safety_matrix, bbox)
        if goal is not None:
            B = state_hist.size(0)
            q_norm = state_hist[:, -1, 0:4]
            servo_dq = self.servo_head(torch.cat([q_norm, goal], dim=-1)).view(B, self.horizon, 4)
            if phase_idx is not None:
                transport_mask = (phase_idx == 6).view(B, 1, 1).to(out["dq"].dtype)
                hold_mask = ((phase_idx == 6) | (phase_idx == 7)).view(B, 1, 1).to(out["dq"].dtype)
                out["dq"] = out["dq"] * (1.0 - transport_mask) + servo_dq * transport_mask
                # TRANSPORT / LOWER 阶段必须保持夹持（演示数据中两阶段均为力控夹持 ~7-9N、gap 不变；
                # 释放只发生在 RELEASE 阶段）。base 策略偶尔在这些阶段误输出 open 导致空中掉落，
                # 这里把 mode 固定为 force、dgap 置零，force 数值沿用 base 预测。
                force_logits = torch.tensor([-10.0, -10.0, 10.0], device=out["mode_logits"].device,
                                            dtype=out["mode_logits"].dtype).view(1, 1, 3)
                out["mode_logits"] = out["mode_logits"] * (1.0 - hold_mask) + force_logits * hold_mask
                out["dgap"] = out["dgap"] * (1.0 - hold_mask)
            else:
                out["dq"] = servo_dq
            out["servo_dq"] = servo_dq
        return out
