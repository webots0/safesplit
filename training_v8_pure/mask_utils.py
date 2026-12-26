"""v8_pure 训练/部署共用的 TRANSPORT 阶段状态屏蔽（纯特征处理，不计算坐标）。"""
import numpy as np


def mask_transport_state(state_norm):
    """屏蔽 TRANSPORT 阶段轨迹历史/速度/目标信息，保留当前关节位置与视觉/传感特征。

    - 所有帧 qd(4:8)、tau(8:12)、err(12:16)、qDes(16:20) 置零；
    - 历史帧(0..10) 的 q(0:4) 与 ee_2d(41:43) 置零；
    - 保留：当前帧 q[0:4]（含相机偏航 q0 与当前工具位姿）、当前 ee_2d、
      所有帧 gap/gapVel/mode/force/forceDes/slip/contact/phase。
    这样模型在搬运阶段无法靠历史惯性外推方向，必须从 bbox_place（与当前位姿）决定动作。
    """
    s = np.array(state_norm, dtype=np.float32, copy=True)
    s[..., 4:20] = 0.0
    s[..., :-1, 0:4] = 0.0
    s[..., :-1, 41:43] = 0.0
    return s
