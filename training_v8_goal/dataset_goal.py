"""目标相对向量几何工具（与 js/capture_v8.js、js/robot.js 的相机/机械臂模型一致）。

服务端在运行双框模型 1 后，把预测的 bbox_place 中心按当前帧 q[0]（相机绕竖直轴旋转角）
反投影到桌面平面 y=0.0012m，并与末端 FK 位置相减得到基座系目标相对向量：
    goal = [(px-tx)/0.5, (pz-tz)/0.5, hypot(px-tx, pz-tz)/0.5]
训练 servo_head 时也使用同一公式（由 train_servo_head.py 调用）。
"""
import math

import numpy as np

CAM_POS = (-0.18, 2.05, 0.0)
CAM_FOV_DEG = 50.0
PLACE_Y = 0.0012
ARM_BASE = (-0.45, 0.0, 0.0)
ARM_H0 = 0.22
ARM_L1 = 0.34
ARM_L2 = 0.32
ARM_LG = 0.15
GOAL_SCALE = 0.5  # m


def unproject_place_center(bbox_place, q0):
    """bbox_place xyxy(normalized) + 相机偏航 q0 -> 桌面世界坐标 (x, z)。"""
    u = 0.5 * (float(bbox_place[0]) + float(bbox_place[2]))
    v = 0.5 * (float(bbox_place[1]) + float(bbox_place[3]))
    f = 1.0 / math.tan(math.radians(CAM_FOV_DEG) * 0.5)
    ndcx = 2.0 * u - 1.0
    ndcy = 1.0 - 2.0 * v
    a = ndcx / f
    b = ndcy / f
    c = -1.0
    dx = a * math.cos(q0) + b * math.sin(q0)
    dz = a * math.sin(q0) - b * math.cos(q0)
    t = (PLACE_Y - CAM_POS[1]) / c
    return CAM_POS[0] + dx * t, CAM_POS[2] + dz * t


def fk_tool(q):
    """与 js/robot.js Simulator.fk 一致的正运动学。"""
    q0, q1, q2, q3 = [float(v) for v in q[:4]]
    a2 = q1
    a3 = q1 + q2
    a4 = a3 + q3
    r = ARM_L1 * math.cos(a2) + ARM_L2 * math.cos(a3) + ARM_LG * math.cos(a4)
    y = ARM_H0 + ARM_L1 * math.sin(a2) + ARM_L2 * math.sin(a3) + ARM_LG * math.sin(a4)
    x = ARM_BASE[0] + r * math.cos(q0)
    z = ARM_BASE[2] + r * math.sin(q0)
    return x, y, z


def goal_feature_from_bbox_place(bbox_place, raw_state):
    """raw_state 43 维（未标准化，当前帧状态） + 预测放置框 -> goal[3]（float32）。"""
    q0 = float(raw_state[0])
    px, pz = unproject_place_center(bbox_place, q0)
    tx, _ty, tz = fk_tool(raw_state[:4])
    dx = px - tx
    dz = pz - tz
    dist = math.hypot(dx, dz)
    return np.array([dx / GOAL_SCALE, dz / GOAL_SCALE, dist / GOAL_SCALE], dtype=np.float32)
