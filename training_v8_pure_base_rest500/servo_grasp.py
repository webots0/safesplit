"""抓取接近/下降阶段的离线几何伺服参考（与 js/robot.js 的 4 轴 FK/IK 一致）。

仅用于训练时生成 Δq 监督标签；部署时服务端/网页不调用本模块。
阶段目标与 v8 数据采集机器人保持一致：
  - MOVE_ABOVE(phase=1): 末端移到物体上方 preGraspY=0.17m；
  - DESCEND(phase=2):    末端下降到 graspY=0.05m。
"""
import math

ARM_BASE = (-0.45, 0.0, 0.0)
ARM_H0 = 0.22
ARM_L1 = 0.34
ARM_L2 = 0.32
ARM_LG = 0.15

PRE_GRASP_Y = 0.17
GRASP_Y = 0.05
LIFT_Y = 0.18


def wrap_angle(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def fk_tool(q):
    q0, q1, q2, q3 = [float(v) for v in q[:4]]
    a2 = q1
    a3 = q1 + q2
    a4 = a3 + q3
    r = ARM_L1 * math.cos(a2) + ARM_L2 * math.cos(a3) + ARM_LG * math.cos(a4)
    y = ARM_H0 + ARM_L1 * math.sin(a2) + ARM_L2 * math.sin(a3) + ARM_LG * math.sin(a4)
    x = ARM_BASE[0] + r * math.cos(q0)
    z = ARM_BASE[2] + r * math.sin(q0)
    return x, y, z


def solve_ik(target):
    dx = float(target[0]) - ARM_BASE[0]
    dz = float(target[2]) - ARM_BASE[2]
    r = math.hypot(dx, dz)
    if r < 1e-5:
        r = 1e-5
    yaw = math.atan2(dz, dx)
    wr = r
    wy = float(target[1]) + ARM_LG - ARM_H0
    D = math.hypot(wr, wy)
    dmin = abs(ARM_L1 - ARM_L2) + 0.02
    dmax = ARM_L1 + ARM_L2 - 0.008
    if D < dmin:
        D = dmin
    if D > dmax:
        D = dmax
    rr = math.hypot(wr, wy)
    if rr < dmin or rr > dmax:
        dir_r = wr / max(rr, 1e-9)
        wr = D * dir_r
    cos_g = max(-1.0, min(1.0, (D * D + ARM_L1 * ARM_L1 - ARM_L2 * ARM_L2) / (2.0 * ARM_L1 * D)))
    gamma = math.acos(cos_g)
    a2 = math.atan2(wy, wr) + gamma
    ex = ARM_L1 * math.cos(a2)
    ey = ARM_L1 * math.sin(a2)
    a3 = math.atan2(wy - ey, wr - ex)
    return [yaw, a2, a3 - a2, -math.pi * 0.5 - a3]


def servo_target_steps(q_cur, target_xyz, horizon, max_step=0.06, gain=0.75):
    """从当前关节 q 出发，生成 horizon 步朝 3D 目标点移动的关节增量 [H,4]。"""
    q = [float(v) for v in q_cur[:4]]
    target = [float(v) for v in target_xyz[:3]]
    out = []
    for _ in range(int(horizon)):
        tx, ty, tz = fk_tool(q)
        dx = target[0] - tx
        dy = target[1] - ty
        dz = target[2] - tz
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        if dist < 1e-4:
            dq = [0.0, 0.0, 0.0, 0.0]
        else:
            step = min(dist, float(max_step), float(gain) * dist)
            tp = [tx + dx / dist * step, ty + dy / dist * step, tz + dz / dist * step]
            qn = solve_ik(tp)
            dq = [wrap_angle(qn[j] - q[j]) for j in range(4)]
            q = [q[j] + dq[j] for j in range(4)]
        out.append(dq)
    return out


def servo_grasp_steps(q_cur, obj_x, obj_z, target_y, horizon, max_step=0.06, gain=0.75):
    """抓取阶段：朝 (obj_x, target_y, obj_z) 运动。target_y 由 phase 决定。"""
    return servo_target_steps(q_cur, [float(obj_x), float(target_y), float(obj_z)],
                              horizon, max_step=max_step, gain=gain)
