"""抓取阶段相机投影工具（与 js/capture_v8.js 相机/物体投影一致）。

仅用于离线训练时的合成样本增强：把世界坐标的物体/工具投影成 bbox/ee_2d。
部署时模型只接收原始图像特征 bbox[4] 与 state ee_2d，不调用本模块。
"""
import math

import numpy as np

from servo_grasp import fk_tool

CAM_POS = (-0.18, 2.05, 0.0)
CAM_FOV_DEG = 50.0
_F = 1.0 / math.tan(math.radians(CAM_FOV_DEG) * 0.5)
TABLE_X = (-0.88, 0.18)
TABLE_Z = (-0.41, 0.41)
REACH_BASE = (-0.45, 0.0)
MIN_REACH = 0.20
MAX_REACH = 0.65


def _project_point(x, y, z, q0):
    c, s = math.cos(q0), math.sin(q0)
    rx = x - CAM_POS[0]
    ry = y - CAM_POS[1]
    rz = z - CAM_POS[2]
    vx = rx * c + rz * s
    vy = rx * s - rz * c
    depth = -ry
    if depth <= 1e-5:
        return None
    ndcx = _F * vx / depth
    ndcy = _F * vy / depth
    return 0.5 + 0.5 * ndcx, 0.5 - 0.5 * ndcy


def project_tool_pixel(q, q0=None):
    """末端 FK 位置投影到归一化图像像素 (u, v)。q0 缺省取 q[0]。"""
    q = [float(v) for v in q[:4]]
    if q0 is None:
        q0 = q[0]
    tx, ty, tz = fk_tool(q)
    p = _project_point(tx, ty, tz, q0)
    if p is None:
        return None
    return p


def project_object_box(x, z, obj_def, q0):
    """把桌面上的目标物体按给定相机偏航 q0 投影为归一化 xyxy bbox [4]。"""
    kind = str(obj_def.get("kind", "box"))
    pts = []
    if kind == "cylinder":
        radius = float(obj_def.get("radius", 0.03))
        height = float(obj_def.get("height", 0.06))
        cy = height * 0.5
        for i in range(16):
            a = 2.0 * math.pi * i / 16.0
            for y in (cy - height * 0.5, cy + height * 0.5):
                pts.append((x + radius * math.cos(a), y, z + radius * math.sin(a)))
    else:
        size = obj_def.get("size", [0.06, 0.06, 0.06])
        sx, sy, sz = float(size[0]), float(size[1]), float(size[2])
        cy = sy * 0.5
        for sxn in (-1.0, 1.0):
            for syn in (-1.0, 1.0):
                for szn in (-1.0, 1.0):
                    pts.append((x + sxn * sx * 0.5, cy + syn * sy * 0.5, z + szn * sz * 0.5))
    us, vs = [], []
    for px, py, pz in pts:
        p = _project_point(px, py, pz, q0)
        if p is None:
            return None
        us.append(p[0])
        vs.append(p[1])
    return np.array([
        min(max(min(us), 0.0), 1.0), min(max(min(vs), 0.0), 1.0),
        min(max(max(us), 0.0), 1.0), min(max(max(vs), 0.0), 1.0),
    ], dtype=np.float32)


def valid_object_box(box, margin=0.015, min_size=0.015):
    if box is None:
        return False
    x1, y1, x2, y2 = [float(v) for v in box]
    return (x1 >= margin and y1 >= margin and x2 <= 1.0 - margin and y2 <= 1.0 - margin
            and (x2 - x1) > min_size and (y2 - y1) > min_size)


def reachable_xy(x, z):
    if not (TABLE_X[0] <= x <= TABLE_X[1] and TABLE_Z[0] <= z <= TABLE_Z[1]):
        return False
    r = math.hypot(x - REACH_BASE[0], z - REACH_BASE[1])
    return MIN_REACH <= r <= MAX_REACH


def project_tool_pixel_xy(x, y, z, q0):
    return _project_point(x, y, z, q0)
