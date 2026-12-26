"""解析式放置目标伺服参考（机器人几何与 js/robot.js 一致）。

- FK/IK 与 js/robot.js 的 Simulator.fk / solveIK 完全一致（4 轴：yaw + 2 连杆 + 腕保持竖直）；
- servo_transport_steps：在 TRANSPORT 阶段沿水平面朝放置点 (place_x, place_z) 逐步生成
  关节增量参考（每步最多 max_step 米，接近目标时自动减小）。
  既可用于服务端调试/兜底，也可作为模型 2 训练中 TRANSPORT 阶段的目标条件辅助监督。
"""
import math

ARM_BASE = (-0.45, 0.0, 0.0)
ARM_H0 = 0.22
ARM_L1 = 0.34
ARM_L2 = 0.32
ARM_LG = 0.15


def wrap_angle(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def fk_np(q):
    q0, q1, q2, q3 = [float(v) for v in q[:4]]
    a2 = q1
    a3 = q1 + q2
    a4 = a3 + q3
    r = ARM_L1 * math.cos(a2) + ARM_L2 * math.cos(a3) + ARM_LG * math.cos(a4)
    y = ARM_H0 + ARM_L1 * math.sin(a2) + ARM_L2 * math.sin(a3) + ARM_LG * math.sin(a4)
    return ARM_BASE[0] + r * math.cos(q0), y, ARM_BASE[2] + r * math.sin(q0)


def solve_ik_np(T):
    dx = float(T[0]) - ARM_BASE[0]
    dz = float(T[2]) - ARM_BASE[2]
    r = math.hypot(dx, dz)
    if r < 1e-5:
        r = 1e-5
    yaw = math.atan2(dz, dx)
    wr = r
    wy = float(T[1]) + ARM_LG - ARM_H0
    D = math.hypot(wr, wy)
    Dmin = abs(ARM_L1 - ARM_L2) + 0.02
    Dmax = ARM_L1 + ARM_L2 - 0.008
    if D < Dmin:
        D = Dmin
    if D > Dmax:
        D = Dmax
    rr = math.hypot(wr, wy)
    if rr < Dmin or rr > Dmax:
        dirR = wr / max(rr, 1e-9)
        wr = D * dirR
    cosG = max(-1.0, min(1.0, (D * D + ARM_L1 * ARM_L1 - ARM_L2 * ARM_L2) / (2.0 * ARM_L1 * D)))
    gamma = math.acos(cosG)
    a2 = math.atan2(wy, wr) + gamma
    ex = ARM_L1 * math.cos(a2)
    ey = ARM_L1 * math.sin(a2)
    a3 = math.atan2(wy - ey, wr - ex)
    return [yaw, a2, a3 - a2, -math.pi * 0.5 - a3]


def servo_transport_steps(q_cur, place_x, place_z, horizon, max_step=0.04, gain=0.6):
    """从当前关节 q_cur 出发，生成 horizon 步朝 (place_x, place_z) 的水平搬运关节增量 [H,4]。"""
    q = [float(v) for v in q_cur[:4]]
    out = []
    for _ in range(int(horizon)):
        tx, ty, tz = fk_np(q)
        dx = float(place_x) - tx
        dz = float(place_z) - tz
        dist = math.hypot(dx, dz)
        if dist < 1e-4:
            dq = [0.0, 0.0, 0.0, 0.0]
        else:
            # 接近目标时按 gain 比例减速，降低惯性/物体滞后导致的过冲
            step = min(dist, float(max_step), float(gain) * dist)
            target = [tx + dx / dist * step, ty, tz + dz / dist * step]
            qn = solve_ik_np(target)
            dq = [wrap_angle(qn[j] - q[j]) for j in range(4)]
            q = [q[j] + dq[j] for j in range(4)]
        out.append(dq)
    return out
