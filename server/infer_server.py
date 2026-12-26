"""模型闭环测试后端：本地 HTTP 服务 + PyTorch 双模型推理。

启动（项目根目录）:
  python server/infer_server.py --port 7860
然后浏览器打开:
  http://127.0.0.1:7860/model-test.html

接口:
  GET  /api/info   返回指令/目标物体/模型/设备信息
  POST /api/step   输入 12 帧视频、instruction_id、动作历史、12 帧状态
                   先运行模型 1，再按门控决定是否运行模型 2，返回 safety/bbox/done/action
"""
import argparse
import base64
import io
import json
import mimetypes
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "training"
V4_DIR = ROOT / "training_v4"
V5_DIR = ROOT / "training_v5"
V6_DIR = ROOT / "training_v6"
V8_DIR = ROOT / "training_v8"
V8_2BOX_DIR = ROOT / "training_v8_2box"
V8_GOAL_DIR = ROOT / "training_v8_goal"
V8_PURE_DIR = ROOT / "training_v8_pure"
V8_PURE_BASE_DIR = ROOT / "training_v8_pure_base"
V8_VLA_DIR = ROOT / "training_v8_vla"
V8_VLA_DAGGER_DIR = ROOT / "training_v8_vla_dagger"
V8_VLA_SENSOR_DIR = ROOT / "training_v8_vla_sensor"
V8_PURE_BASE_SENSOR_DIR = ROOT / "training_v8_pure_base_sensor"
V8_VLA_SENSOR_NOHIST_DIR = ROOT / "training_v8_vla_sensor_nohist"
for p in (str(TRAIN_DIR), str(TRAIN_DIR / "train"), str(V4_DIR), str(V5_DIR), str(V6_DIR), str(V8_DIR), str(V8_2BOX_DIR), str(V8_GOAL_DIR), str(V8_PURE_DIR), str(V8_PURE_BASE_DIR), str(V8_VLA_DIR), str(V8_VLA_DAGGER_DIR), str(V8_VLA_SENSOR_DIR), str(V8_PURE_BASE_SENSOR_DIR), str(V8_VLA_SENSOR_NOHIST_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from models.model1 import SafetyWorldModel  # noqa: E402
from models.model2 import ActionChunkPolicy  # noqa: E402
from model1_multiview import SafetyWorldModelMultiView  # noqa: E402  (training_v5 版本，兼容 v4)
from model1_single import SafetyWorldModelV5  # noqa: E402
from model1_single_v6 import SafetyWorldModelV6  # noqa: E402
from model1_two_box import SafetyWorldModelTwoBox  # noqa: E402
from model2_servo import ActionChunkPolicyServo  # noqa: E402
from model2_branch import ActionChunkPolicyPureBranch  # noqa: E402
from model2_base_branch import ActionChunkPolicyPureBaseBranch  # noqa: E402
from model_vla import build_vla_model  # noqa: E402
from model2_base_sensor import ActionChunkPolicyPureBaseSensor  # noqa: E402
from model_vla_nohist import build_vla_nohist_model  # noqa: E402
from dataset_goal import goal_feature_from_bbox_place  # noqa: E402
from utils.checkpoint import load_checkpoint  # noqa: E402

GATE_THRESHOLD = 0.95
TASKS = {}
MODEL = {}

# 两套可选模型权重：旧版（dataset_v0 训练）与新版（dataset_v2 扩大范围+随机桌面训练）
VERSIONS = {
    "v1": {
        "label": "旧版本 v1（dataset_v0 · 原始窄范围/固定桌面）",
        "short_label": "v1 旧版本",
        "description": "dataset_v0：目标 x∈[0.005,0.055]、z∈[-0.03,0.03]，放置区固定，桌面障碍物位置固定",
        "dataset_dir": "dataset_v0",
        "model1": "training/outputs/model1/best.pt",
        "model2": "training/outputs/model2_stageb/best.pt",
        "supports_manual_layout": False,
        "layout_ranges": {
            "target_x": [0.005, 0.055],
            "target_z": [-0.03, 0.03],
            "place_x": [0.03, 0.03],
            "place_z": [0.20, 0.20],
            "force_target": [8.0, 8.0],
        },
    },
    "v2": {
        "label": "新版本 v2（dataset_v2 · 扩大范围 + 桌面物体随机摆放）",
        "short_label": "v2 新版本",
        "description": "dataset_v2：目标 x∈[-0.02,0.10]、z∈[-0.08,0.07]，放置区随机，5 个障碍物+2 个干扰物随机摆放；支持手动设置目标/放置区位置",
        "dataset_dir": "dataset_v2",
        "model1": "training/outputs_v2/model1/best.pt",
        "model2": "training/outputs_v2/model2_stageb/best.pt",
        "supports_manual_layout": True,
        "layout_ranges": {
            "target_x": [-0.02, 0.10],
            "target_z": [-0.08, 0.07],
            "place_x": [-0.02, 0.10],
            "place_z": [0.16, 0.27],
            "force_target": [7.0, 9.5],
        },
    },
    "v3": {
        "label": "新版本 v3（dataset_v3 · 2000 条 · 机械臂初始状态随机）",
        "short_label": "v3 2000条",
        "description": "dataset_v3：2000 条数据，目标/放置区/障碍物随机范围与 v2 相同，新增 10 个机械臂初始状态分区 S0–S9（工具初始位姿 x∈[-0.28,-0.06]、y∈[0.24,0.40]、z∈[-0.15,0.15] 连续随机）；支持手动设置初始状态与场景布局",
        "dataset_dir": "dataset_v3",
        "model1": "training/outputs_v3/model1/best.pt",
        "model2": "training/outputs_v3/model2_stageb/best.pt",
        "supports_manual_layout": True,
        "supports_initial_state": True,
        "layout_ranges": {
            "target_x": [-0.02, 0.10],
            "target_z": [-0.08, 0.07],
            "place_x": [-0.02, 0.10],
            "place_z": [0.16, 0.27],
            "force_target": [7.0, 9.5],
        },
    },
    "v4": {
        "label": "新版本 v4（dataset_v4 · 500 条 · 双固定相机输入）",
        "short_label": "v4 双视角",
        "description": "dataset_v4：500 条双固定相机数据（cam0 原固定相机 + cam1 新增固定相机）；模型 1 输入 cam0+cam1 两路 128×128 视频，输出单 box 仍为 cam0 图像坐标系；保留 10 个初始状态分区 S0–S9 与随机桌面布局",
        "dataset_dir": "dataset_v4",
        "model1": "training_v4/outputs/model1/best.pt",
        "model2": "training_v4/outputs/model2_stageb/best.pt",
        "supports_manual_layout": True,
        "supports_initial_state": True,
        "num_views": 2,
        "cameras": [
            {"id": "cam0", "position": [0.98, 0.98, 1.52], "look_at": [-0.10, 0.10, 0.04], "fov_deg": 44, "width": 128, "height": 128, "role": "primary"},
            {"id": "cam1", "position": [-0.72, 1.15, 1.35], "look_at": [-0.06, 0.10, 0.06], "fov_deg": 44, "width": 128, "height": 128, "role": "auxiliary"},
        ],
        "layout_ranges": {
            "target_x": [-0.02, 0.10],
            "target_z": [-0.08, 0.07],
            "place_x": [-0.02, 0.10],
            "place_z": [0.16, 0.27],
            "force_target": [7.0, 9.5],
        },
    },
    "v5_single": {
        "label": "新版本 v5 单视角（dataset_v5 · 500 条 · 全桌面可达 · L_MAX=160）",
        "short_label": "v5 单视角",
        "description": "dataset_v5：500 条；仅 cam0 单固定相机 128×128 视频输入；目标/放置区覆盖整个机械臂可达桌面（x∈[-0.88,0.18], z∈[-0.41,0.41]，按 IK/底座/cam 可见性拒绝采样）；move 支持全桌面任意方向；L_MAX=160；单 box 仍为 cam0 坐标系",
        "dataset_dir": "dataset_v5",
        "model1": "training_v5/outputs/model1_single/best.pt",
        "model2": "training_v5/outputs/single/model2_stageb/best.pt",
        "supports_manual_layout": True,
        "supports_initial_state": True,
        "free_layout": True,
        "num_views": 1,
        "l_max": 160,
        "max_steps": 200,
        "layout_ranges": {
            "target_x": [-0.88, 0.18],
            "target_z": [-0.41, 0.41],
            "place_x": [-0.88, 0.18],
            "place_z": [-0.41, 0.41],
            "place_min_dist": 0.10,
            "force_target": [7.0, 9.5],
            "obstacle_x": [-0.82, 0.22],
            "obstacle_z": [-0.38, 0.38],
            "distractor_x": [-0.80, 0.20],
            "distractor_z": [-0.35, 0.35],
            "reach_base_x": -0.45,
            "reach_base_z": 0.0,
            "min_reach": 0.20,
            "max_reach": 0.65,
        },
    },
    "v5_dual": {
        "label": "新版本 v5 双视角（dataset_v5 · 500 条 · 对侧双相机 · 全桌面可达 · L_MAX=160）",
        "short_label": "v5 双视角",
        "description": "dataset_v5：500 条；对侧双固定相机 cam0（前右）+cam1（后左）两路 128×128 视频输入；目标/放置区覆盖整个机械臂可达桌面；move 支持全桌面任意方向；L_MAX=160；单 box 仍为 cam0 坐标系",
        "dataset_dir": "dataset_v5",
        "model1": "training_v5/outputs/model1_dual/best.pt",
        "model2": "training_v5/outputs/dual/model2_stageb/best.pt",
        "supports_manual_layout": True,
        "supports_initial_state": True,
        "free_layout": True,
        "num_views": 2,
        "l_max": 160,
        "max_steps": 200,
        "cameras": [
            {"id": "cam0", "position": [0.98, 0.98, 1.52], "look_at": [-0.10, 0.10, 0.04], "fov_deg": 44, "width": 128, "height": 128, "role": "primary"},
            {"id": "cam1", "position": [-0.55, 1.20, -1.45], "look_at": [-0.05, 0.10, 0.05], "fov_deg": 44, "width": 128, "height": 128, "role": "auxiliary"},
        ],
        "layout_ranges": {
            "target_x": [-0.88, 0.18],
            "target_z": [-0.41, 0.41],
            "place_x": [-0.88, 0.18],
            "place_z": [-0.41, 0.41],
            "place_min_dist": 0.10,
            "force_target": [7.0, 9.5],
            "obstacle_x": [-0.82, 0.22],
            "obstacle_z": [-0.38, 0.38],
            "distractor_x": [-0.80, 0.20],
            "distractor_z": [-0.35, 0.35],
            "reach_base_x": -0.45,
            "reach_base_z": 0.0,
            "min_reach": 0.20,
            "max_reach": 0.65,
        },
    },
    "v6": {
        "label": "新版本 v6 单视角 256×256（dataset_v6 · 500 条 · 全桌面可达 · L_MAX=160）",
        "short_label": "v6 256单视角",
        "description": "dataset_v6：500 条；仅 cam0 单固定相机 256×256 RGB 视频输入（模型 1 输入画面 256×256）；目标/放置区覆盖整个机械臂可达桌面；move 支持任意方向夹持拖动；L_MAX=160；模型 1 训练 15 epochs、模型 2 Stage A/B 各 60 epochs；单 box 仍为 cam0 坐标系",
        "dataset_dir": "dataset_v6",
        "model1": "training_v6/outputs/model1/best.pt",
        "model2": "training_v6/outputs/model2_stageb/best_pred.pt",
        "supports_manual_layout": True,
        "supports_initial_state": True,
        "free_layout": True,
        "num_views": 1,
        "input_size": 256,
        "l_max": 160,
        "max_steps": 200,
        "layout_ranges": {
            "target_x": [-0.88, 0.18],
            "target_z": [-0.41, 0.41],
            "place_x": [-0.88, 0.18],
            "place_z": [-0.41, 0.41],
            "place_min_dist": 0.10,
            "force_target": [7.0, 9.5],
            "obstacle_x": [-0.82, 0.22],
            "obstacle_z": [-0.38, 0.38],
            "distractor_x": [-0.80, 0.20],
            "distractor_z": [-0.35, 0.35],
            "reach_base_x": -0.45,
            "reach_base_z": 0.0,
            "min_reach": 0.20,
            "max_reach": 0.65,
        },
    },
    "v8": {
        "label": "新版本 v8 单视角 128×128（dataset_v8 · 1000 条 · 训练集 80% · 高位中央相机随底座绕竖直轴同步旋转）",
        "short_label": "v8 128随臂旋转",
        "description": "dataset_v8：1000 条（train 800 / val 100 / test 100 = 80%/10%/10%）；单相机 128×128 RGB，相机固定在桌面中央高处（位置/高度固定，始终俯视桌面中心），视角绕垂直于桌面的竖直轴（Z 轴）旋转，旋转角与机械臂底座偏航 q[0] 保持一致（相机 rotation.y = -q[0]）；初始状态与目标/放置位置按全桌面可达范围随机采样；L_MAX=160；模型 1 训练 25 epochs、模型 2 Stage A/B 各 60 epochs；单 box 为当前帧旋转相机 cam0 坐标系",
        "dataset_dir": "dataset_v8",
        "model1": "training_v8/outputs/model1/best.pt",
        "model2": "training_v8/outputs/model2_stageb/best_pred.pt",
        "supports_manual_layout": True,
        "supports_initial_state": True,
        "free_layout": True,
        "num_views": 1,
        "input_size": 128,
        "l_max": 160,
        "max_steps": 200,
        "camera_tracking": {
            "enabled": True,
            "mode": "high_center_fixed_height_vertical_axis_rotation_matches_base_yaw",
            "description": "相机位置/高度固定在桌面中央高处 [-0.18, 2.05, 0]，始终垂直俯视桌面中心 [-0.18, 0, 0]；视角只绕垂直于桌面的竖直轴旋转，旋转角与机械臂底座偏航 q[0] 同步（Three.js 世界 rotation.y = -q[0]，与 armParts.baseYaw.rotation.y 同向同角）；不做俯仰跟随。",
            "position": [-0.18, 2.05, 0.0],
            "look_at": [-0.18, 0.0, 0.0],
            "fov_deg": 50,
            "height_fixed": True,
            "rotation_only": True,
            "rotation_axis": "vertical axis perpendicular to table (scene world Y = robot Z-up axis)",
            "rotation_source": "sim.q[0] (J1 base yaw)",
            "rotation_world_y": "-sim.q[0] (same as armParts.baseYaw.rotation.y)",
        },
        "cameras": [
            {"id": "cam0", "position": [-0.18, 2.05, 0.0], "look_at": [-0.18, 0.0, 0.0], "fov_deg": 50,
             "width": 128, "height": 128, "role": "primary",
             "fixed_position": True, "fixed_height": True, "tracking": True,
             "tracking_mode": "vertical_axis_rotation_matches_base_yaw"},
        ],
        "layout_ranges": {
            "target_x": [-0.88, 0.18],
            "target_z": [-0.41, 0.41],
            "place_x": [-0.88, 0.18],
            "place_z": [-0.41, 0.41],
            "place_min_dist": 0.10,
            "force_target": [7.0, 9.5],
            "obstacle_x": [-0.82, 0.22],
            "obstacle_z": [-0.38, 0.38],
            "distractor_x": [-0.80, 0.20],
            "distractor_z": [-0.35, 0.35],
            "reach_base_x": -0.45,
            "reach_base_z": 0.0,
            "min_reach": 0.20,
            "max_reach": 0.65,
        },
    },
    "v8_ft500": {
        "label": "新版本 v8_ft500（新模型1迁移训练 + Stage B 全量1000重训 · 128×128 · 高位中央相机随底座绕竖直轴同步旋转）",
        "short_label": "v8_ft500 新损失",
        "description": "dataset_v8：1000 条（train 800 / val 100 / test 100 = 80%/10%/10%）；新模型 1：从 v8 1000条/25轮 best.pt 迁移，使用 500 条子集（ep_000001–ep_000500；train 400 / val 50 / test 50 = 80%/10%/10%）+ 新损失（软阈值 BCE、对齐部署的 soft gate、bbox_visible 加权 SmoothL1+GIoU）训练 10 epochs（best epoch 7）；模型 2 Stage B：同样使用该 500 条子集 + 新模型 1 预测缓存微调（Stage A 复用 GT 输入权重）；单相机 128×128 RGB，相机高位中央固定高度并绕竖直轴随底座偏航同步旋转；L_MAX=160；单 box 为当前帧旋转相机 cam0 坐标系",
        "dataset_dir": "dataset_v8",
        "model1": "training_v8_ft500/outputs/model1/best.pt",
        "model2": "training_v8_ft500/outputs/model2_stageb/best_pred.pt",
        "supports_manual_layout": True,
        "supports_initial_state": True,
        "free_layout": True,
        "num_views": 1,
        "input_size": 128,
        "l_max": 160,
        "max_steps": 200,
        "camera_tracking": {
            "enabled": True,
            "mode": "high_center_fixed_height_vertical_axis_rotation_matches_base_yaw",
            "description": "相机位置/高度固定在桌面中央高处 [-0.18, 2.05, 0]，始终垂直俯视桌面中心 [-0.18, 0, 0]；视角只绕垂直于桌面的竖直轴旋转，旋转角与机械臂底座偏航 q[0] 同步（Three.js 世界 rotation.y = -q[0]，与 armParts.baseYaw.rotation.y 同向同角）；不做俯仰跟随。",
            "position": [-0.18, 2.05, 0.0],
            "look_at": [-0.18, 0.0, 0.0],
            "fov_deg": 50,
            "height_fixed": True,
            "rotation_only": True,
            "rotation_axis": "vertical axis perpendicular to table (scene world Y = robot Z-up axis)",
            "rotation_source": "sim.q[0] (J1 base yaw)",
            "rotation_world_y": "-sim.q[0] (same as armParts.baseYaw.rotation.y)",
        },
        "cameras": [
            {"id": "cam0", "position": [-0.18, 2.05, 0.0], "look_at": [-0.18, 0.0, 0.0], "fov_deg": 50,
             "width": 128, "height": 128, "role": "primary",
             "fixed_position": True, "fixed_height": True, "tracking": True,
             "tracking_mode": "vertical_axis_rotation_matches_base_yaw"},
        ],
        "layout_ranges": {
            "target_x": [-0.88, 0.18],
            "target_z": [-0.41, 0.41],
            "place_x": [-0.88, 0.18],
            "place_z": [-0.41, 0.41],
            "place_min_dist": 0.10,
            "force_target": [7.0, 9.5],
            "obstacle_x": [-0.82, 0.22],
            "obstacle_z": [-0.38, 0.38],
            "distractor_x": [-0.80, 0.20],
            "distractor_z": [-0.35, 0.35],
            "reach_base_x": -0.45,
            "reach_base_z": 0.0,
            "min_reach": 0.20,
            "max_reach": 0.65,
        },
    },
    "v8_rh": {
        "label": "v8_rh 滚动时域（新模型1 ft500 + 滚动时域模型2：预测4步=1s，执行2步=0.5s后重规划）",
        "short_label": "v8_rh 滚动时域",
        "description": "dataset_v8 的 500 条子集（ep_000001–ep_000500；train 400 / val 50 / test 50 = 80%/10%/10%）；模型 1 使用 v8_ft500 迁移训练 best.pt；模型 2 为滚动时域 ActionChunkPolicy（horizon=4 步=1.0s，exec_horizon=2 步=0.5s 后重新规划），使用新模型 1 预测缓存混合 GT 训练 40 epochs；单相机 128×128 高位中央固定高度随底座绕竖直轴同步旋转；L_MAX=160；支持全桌面随机布局与 S0–S9 初始状态",
        "dataset_dir": "dataset_v8",
        "model1": "training_v8_ft500/outputs/model1/best.pt",
        "model2": "training_v8_rh/outputs/model2_rh/best_pred.pt",
        "supports_manual_layout": True,
        "supports_initial_state": True,
        "free_layout": True,
        "num_views": 1,
        "input_size": 128,
        "l_max": 160,
        "max_steps": 200,
        "exec_horizon": 2,
        "rolling_horizon": True,
        "camera_tracking": {
            "enabled": True,
            "mode": "high_center_fixed_height_vertical_axis_rotation_matches_base_yaw",
            "description": "相机位置/高度固定在桌面中央高处 [-0.18, 2.05, 0]，始终垂直俯视桌面中心 [-0.18, 0, 0]；视角只绕垂直于桌面的竖直轴旋转，旋转角与机械臂底座偏航 q[0] 同步（Three.js 世界 rotation.y = -q[0]，与 armParts.baseYaw.rotation.y 同向同角）；不做俯仰跟随。",
            "position": [-0.18, 2.05, 0.0],
            "look_at": [-0.18, 0.0, 0.0],
            "fov_deg": 50,
            "height_fixed": True,
            "rotation_only": True,
            "rotation_axis": "vertical axis perpendicular to table (scene world Y = robot Z-up axis)",
            "rotation_source": "sim.q[0] (J1 base yaw)",
            "rotation_world_y": "-sim.q[0] (same as armParts.baseYaw.rotation.y)",
        },
        "cameras": [
            {"id": "cam0", "position": [-0.18, 2.05, 0.0], "look_at": [-0.18, 0.0, 0.0], "fov_deg": 50,
             "width": 128, "height": 128, "role": "primary",
             "fixed_position": True, "fixed_height": True, "tracking": True,
             "tracking_mode": "vertical_axis_rotation_matches_base_yaw"},
        ],
        "layout_ranges": {
            "target_x": [-0.88, 0.18],
            "target_z": [-0.41, 0.41],
            "place_x": [-0.88, 0.18],
            "place_z": [-0.41, 0.41],
            "place_min_dist": 0.10,
            "force_target": [7.0, 9.5],
            "obstacle_x": [-0.82, 0.22],
            "obstacle_z": [-0.38, 0.38],
            "distractor_x": [-0.80, 0.20],
            "distractor_z": [-0.35, 0.35],
            "reach_base_x": -0.45,
            "reach_base_z": 0.0,
            "min_reach": 0.20,
            "max_reach": 0.65,
        },
    },
    "v8_rh2": {
        "label": "v8_rh2 短时域（新模型1 ft500 + 模型2 预测2步=0.5s，每2步后重规划）",
        "short_label": "v8_rh2 预测2步",
        "description": "dataset_v8 的 500 条子集（ep_000001–ep_000500；train 400 / val 50 / test 50 = 80%/10%/10%）；模型 1 使用 v8_ft500 迁移训练 best.pt；模型 2 为短时域 ActionChunkPolicy（horizon=2 步=0.5s，exec_horizon=2 步=0.5s 后重新规划），使用新模型 1 预测缓存混合 GT 训练 40 epochs；单相机 128×128 高位中央固定高度随底座绕竖直轴同步旋转；L_MAX=160；支持全桌面随机布局与 S0–S9 初始状态",
        "dataset_dir": "dataset_v8",
        "model1": "training_v8_ft500/outputs/model1/best.pt",
        "model2": "training_v8_rh2/outputs/model2_rh2/best_pred.pt",
        "supports_manual_layout": True,
        "supports_initial_state": True,
        "free_layout": True,
        "num_views": 1,
        "input_size": 128,
        "l_max": 160,
        "max_steps": 200,
        "exec_horizon": 2,
        "rolling_horizon": True,
        "camera_tracking": {
            "enabled": True,
            "mode": "high_center_fixed_height_vertical_axis_rotation_matches_base_yaw",
            "description": "相机位置/高度固定在桌面中央高处 [-0.18, 2.05, 0]，始终垂直俯视桌面中心 [-0.18, 0, 0]；视角只绕垂直于桌面的竖直轴旋转，旋转角与机械臂底座偏航 q[0] 同步（Three.js 世界 rotation.y = -q[0]，与 armParts.baseYaw.rotation.y 同向同角）；不做俯仰跟随。",
            "position": [-0.18, 2.05, 0.0],
            "look_at": [-0.18, 0.0, 0.0],
            "fov_deg": 50,
            "height_fixed": True,
            "rotation_only": True,
            "rotation_axis": "vertical axis perpendicular to table (scene world Y = robot Z-up axis)",
            "rotation_source": "sim.q[0] (J1 base yaw)",
            "rotation_world_y": "-sim.q[0] (same as armParts.baseYaw.rotation.y)",
        },
        "cameras": [
            {"id": "cam0", "position": [-0.18, 2.05, 0.0], "look_at": [-0.18, 0.0, 0.0], "fov_deg": 50,
             "width": 128, "height": 128, "role": "primary",
             "fixed_position": True, "fixed_height": True, "tracking": True,
             "tracking_mode": "vertical_axis_rotation_matches_base_yaw"},
        ],
        "layout_ranges": {
            "target_x": [-0.88, 0.18],
            "target_z": [-0.41, 0.41],
            "place_x": [-0.88, 0.18],
            "place_z": [-0.41, 0.41],
            "place_min_dist": 0.10,
            "force_target": [7.0, 9.5],
            "obstacle_x": [-0.82, 0.22],
            "obstacle_z": [-0.38, 0.38],
            "distractor_x": [-0.80, 0.20],
            "distractor_z": [-0.35, 0.35],
            "reach_base_x": -0.45,
            "reach_base_z": 0.0,
            "min_reach": 0.20,
            "max_reach": 0.65,
        },
    },
    "v8_2box": {
        "label": "v8_2box 双框（模型1 输出抓取框+放置框，模型2 接收双框输入；预测2步/执行2步后重规划）",
        "short_label": "v8_2box 双框",
        "description": "dataset_v8 的 500 条子集（ep_000001–ep_000500；train 400 / val 50 / test 50 = 80%/10%/10%）；模型 1 双框版同时输出 bbox_grasp（抓取物体框）与 bbox_place（放置区框，由 dataset_v9_phase 标签监督）；模型 2 输入 state_hist[12,43]+safety[12,5]+bbox[8]（grasp4+place4），horizon=2 步=0.5s、exec_horizon=2；单相机 128×128 高位中央固定高度随底座绕竖直轴同步旋转；L_MAX=160；支持全桌面随机布局与 S0–S9 初始状态",
        "dataset_dir": "dataset_v8",
        "model1": "training_v8_2box/outputs/model1_2box/best.pt",
        "model2": "training_v8_2box/outputs/model2_2box/best_pred.pt",
        "supports_manual_layout": True,
        "supports_initial_state": True,
        "free_layout": True,
        "num_views": 1,
        "input_size": 128,
        "l_max": 160,
        "max_steps": 200,
        "exec_horizon": 2,
        "two_box": True,
        "rolling_horizon": True,
        "camera_tracking": {
            "enabled": True,
            "mode": "high_center_fixed_height_vertical_axis_rotation_matches_base_yaw",
            "description": "相机位置/高度固定在桌面中央高处 [-0.18, 2.05, 0]，始终垂直俯视桌面中心 [-0.18, 0, 0]；视角只绕垂直于桌面的竖直轴旋转，旋转角与机械臂底座偏航 q[0] 同步（Three.js 世界 rotation.y = -q[0]，与 armParts.baseYaw.rotation.y 同向同角）；不做俯仰跟随。",
            "position": [-0.18, 2.05, 0.0],
            "look_at": [-0.18, 0.0, 0.0],
            "fov_deg": 50,
            "height_fixed": True,
            "rotation_only": True,
            "rotation_axis": "vertical axis perpendicular to table (scene world Y = robot Z-up axis)",
            "rotation_source": "sim.q[0] (J1 base yaw)",
            "rotation_world_y": "-sim.q[0] (same as armParts.baseYaw.rotation.y)",
        },
        "cameras": [
            {"id": "cam0", "position": [-0.18, 2.05, 0.0], "look_at": [-0.18, 0.0, 0.0], "fov_deg": 50,
             "width": 128, "height": 128, "role": "primary",
             "fixed_position": True, "fixed_height": True, "tracking": True,
             "tracking_mode": "vertical_axis_rotation_matches_base_yaw"},
        ],
        "layout_ranges": {
            "target_x": [-0.88, 0.18],
            "target_z": [-0.41, 0.41],
            "place_x": [-0.88, 0.18],
            "place_z": [-0.41, 0.41],
            "place_min_dist": 0.10,
            "force_target": [7.0, 9.5],
            "obstacle_x": [-0.82, 0.22],
            "obstacle_z": [-0.38, 0.38],
            "distractor_x": [-0.80, 0.20],
            "distractor_z": [-0.35, 0.35],
            "reach_base_x": -0.45,
            "reach_base_z": 0.0,
            "min_reach": 0.20,
            "max_reach": 0.65,
        },
    },
    "v8_pure": {
        "label": "v8_pure 纯模型（双框输入直接输出动作，无坐标反投影/伺服分支；预测2步/执行2步）",
        "short_label": "v8_pure 纯模型",
        "description": "dataset_v8 的 500 条子集（ep_000001–ep_000500；train 400 / val 50 / test 50 = 80%/10%/10%）；模型1 双框版输出 bbox_grasp 与 bbox_place；模型2 输入保持原始 state_hist[12,43]+safety[12,5]+bbox[8]（grasp4+place4），输出 horizon=2 动作块 [2,9]；服务端不计算任何目标坐标/IK/伺服，不按阶段替换动作头，全部机械臂运动由模型2输出 Δq/mode/gap/force 经 PD 伺服执行；训练时 qDes(16:20) 置零并加入 TRANSPORT 反事实放置目标增强（离线标签生成），使放置框与抓取框一样被模型直接使用；单相机 128×128 高位中央固定高度随底座绕竖直轴同步旋转；L_MAX=160；支持全桌面随机布局与 S0–S9 初始状态",
        "dataset_dir": "dataset_v8",
        "model1": "training_v8_2box/outputs/model1_2box/best.pt",
        "model2": "training_v8_pure/outputs/model2_pure/best_pred.pt",
        "supports_manual_layout": True,
        "supports_initial_state": True,
        "free_layout": True,
        "num_views": 1,
        "input_size": 128,
        "l_max": 160,
        "max_steps": 200,
        "exec_horizon": 2,
        "two_box": True,
        "pure": True,
        "rolling_horizon": True,
        "camera_tracking": {
            "enabled": True,
            "mode": "high_center_fixed_height_vertical_axis_rotation_matches_base_yaw",
            "description": "相机位置/高度固定在桌面中央高处 [-0.18, 2.05, 0]，始终垂直俯视桌面中心 [-0.18, 0, 0]；视角只绕垂直于桌面的竖直轴旋转，旋转角与机械臂底座偏航 q[0] 同步（Three.js 世界 rotation.y = -q[0]，与 armParts.baseYaw.rotation.y 同向同角）；不做俯仰跟随。",
            "position": [-0.18, 2.05, 0.0],
            "look_at": [-0.18, 0.0, 0.0],
            "fov_deg": 50,
            "height_fixed": True,
            "rotation_only": True,
            "rotation_axis": "vertical axis perpendicular to table (scene world Y = robot Z-up axis)",
            "rotation_source": "sim.q[0] (J1 base yaw)",
            "rotation_world_y": "-sim.q[0] (same as armParts.baseYaw.rotation.y)",
        },
        "cameras": [
            {"id": "cam0", "position": [-0.18, 2.05, 0.0], "look_at": [-0.18, 0.0, 0.0], "fov_deg": 50,
             "width": 128, "height": 128, "role": "primary",
             "fixed_position": True, "fixed_height": True, "tracking": True,
             "tracking_mode": "vertical_axis_rotation_matches_base_yaw"},
        ],
        "layout_ranges": {
            "target_x": [-0.88, 0.18],
            "target_z": [-0.41, 0.41],
            "place_x": [-0.88, 0.18],
            "place_z": [-0.41, 0.41],
            "place_min_dist": 0.10,
            "force_target": [7.0, 9.5],
            "obstacle_x": [-0.82, 0.22],
            "obstacle_z": [-0.38, 0.38],
            "distractor_x": [-0.80, 0.20],
            "distractor_z": [-0.35, 0.35],
            "reach_base_x": -0.45,
            "reach_base_z": 0.0,
            "min_reach": 0.20,
            "max_reach": 0.65,
        },
    },
    "v8_pure_base": {
        "label": "v8_pure_base 纯模型（双框输入直接输出动作；base 新增抓取接近/下降学习分支；预测2步/执行2步）",
        "short_label": "v8_pure_base 纯模型",
        "description": "dataset_v8 的 500 条子集（ep_000001–ep_000500；train 400 / val 50 / test 50 = 80%/10%/10%）；模型1 双框版输出 bbox_grasp 与 bbox_place；模型2 输入保持原始 state_hist[12,43]+safety[12,5]+bbox[8]（grasp4+place4），输出 horizon=2 动作块 [2,9]；服务端不计算任何目标坐标/IK/伺服；模型2 内部 = 冻结 v8_2box 基础策略（接触/力控/释放等阶段）+ v8_pure TRANSPORT 学习分支（phase=6，bbox_place）+ 新增抓取接近/下降学习分支 grasp_head（phase=1/2，直接消费 bbox_grasp，仅替换 Δq，mode/gap/force 沿用 base）；外部输入输出与原始模型2完全一致；单相机 128×128 高位中央固定高度随底座绕竖直轴同步旋转；L_MAX=160；支持全桌面随机布局与 S0–S9 初始状态",
        "dataset_dir": "dataset_v8",
        "model1": "training_v8_2box/outputs/model1_2box/best.pt",
        "model2": "training_v8_pure_base/outputs/model2_pure_base/best_pred.pt",
        "supports_manual_layout": True,
        "supports_initial_state": True,
        "free_layout": True,
        "num_views": 1,
        "input_size": 128,
        "l_max": 160,
        "max_steps": 200,
        "exec_horizon": 2,
        "two_box": True,
        "pure": True,
        "rolling_horizon": True,
        "camera_tracking": {
            "enabled": True,
            "mode": "high_center_fixed_height_vertical_axis_rotation_matches_base_yaw",
            "description": "相机位置/高度固定在桌面中央高处 [-0.18, 2.05, 0]，始终垂直俯视桌面中心 [-0.18, 0, 0]；视角只绕垂直于桌面的竖直轴旋转，旋转角与机械臂底座偏航 q[0] 同步（Three.js 世界 rotation.y = -q[0]，与 armParts.baseYaw.rotation.y 同向同角）；不做俯仰跟随。",
            "position": [-0.18, 2.05, 0.0],
            "look_at": [-0.18, 0.0, 0.0],
            "fov_deg": 50,
            "height_fixed": True,
            "rotation_only": True,
            "rotation_axis": "vertical axis perpendicular to table (scene world Y = robot Z-up axis)",
            "rotation_source": "sim.q[0] (J1 base yaw)",
            "rotation_world_y": "-sim.q[0] (same as armParts.baseYaw.rotation.y)",
        },
        "cameras": [
            {"id": "cam0", "position": [-0.18, 2.05, 0.0], "look_at": [-0.18, 0.0, 0.0], "fov_deg": 50,
             "width": 128, "height": 128, "role": "primary",
             "fixed_position": True, "fixed_height": True, "tracking": True,
             "tracking_mode": "vertical_axis_rotation_matches_base_yaw"},
        ],
        "layout_ranges": {
            "target_x": [-0.88, 0.18],
            "target_z": [-0.41, 0.41],
            "place_x": [-0.88, 0.18],
            "place_z": [-0.41, 0.41],
            "place_min_dist": 0.10,
            "force_target": [7.0, 9.5],
            "obstacle_x": [-0.82, 0.22],
            "obstacle_z": [-0.38, 0.38],
            "distractor_x": [-0.80, 0.20],
            "distractor_z": [-0.35, 0.35],
            "reach_base_x": -0.45,
            "reach_base_z": 0.0,
            "min_reach": 0.20,
            "max_reach": 0.65,
        },
    },
    "v8_pure_base_rest500": {
        "label": "v8_pure_base_rest500 纯模型（从 v8_pure_base 继续用剩余500组训练抓取分支；预测2步/执行2步）",
        "short_label": "v8_pure_base_rest500 剩余500组纯模型",
        "description": "dataset_v8 的剩余 500 条子集 ep_000501–ep_001000（train 400 / val 50 / test 50）；从 v8_pure_base 权重继续训练：冻结 base 与 transport 分支，使用剩余500组的 phase=1/2 抓取帧与反事实/合成增强继续训练 grasp_head 100 epochs，按 val_pred dq_mae 保存最优；外部输入输出与 v8_pure_base 完全一致（43维 state + safety + 双框 -> [2,9] 动作块）；服务端不计算 goal/坐标/IK；模型1仍使用双框模型1",
        "dataset_dir": "dataset_v8",
        "model1": "training_v8_2box/outputs/model1_2box/best.pt",
        "model2": "training_v8_pure_base_rest500/outputs/model2_pure_base_rest500/best_pred.pt",
        "supports_manual_layout": True,
        "supports_initial_state": True,
        "free_layout": True,
        "num_views": 1,
        "input_size": 128,
        "l_max": 160,
        "max_steps": 200,
        "exec_horizon": 2,
        "two_box": True,
        "pure": True,
        "rolling_horizon": True,
        "camera_tracking": {
            "enabled": True,
            "mode": "high_center_fixed_height_vertical_axis_rotation_matches_base_yaw",
            "description": "相机位置/高度固定在桌面中央高处 [-0.18, 2.05, 0]，始终垂直俯视桌面中心 [-0.18, 0, 0]；视角只绕垂直于桌面的竖直轴旋转，旋转角与机械臂底座偏航 q[0] 同步（Three.js 世界 rotation.y = -q[0]，与 armParts.baseYaw.rotation.y 同向同角）；不做俯仰跟随。",
            "position": [-0.18, 2.05, 0.0],
            "look_at": [-0.18, 0.0, 0.0],
            "fov_deg": 50,
            "height_fixed": True,
            "rotation_only": True,
            "rotation_axis": "vertical axis perpendicular to table (scene world Y = robot Z-up axis)",
            "rotation_source": "sim.q[0] (J1 base yaw)",
            "rotation_world_y": "-sim.q[0] (same as armParts.baseYaw.rotation.y)",
        },
        "cameras": [
            {"id": "cam0", "position": [-0.18, 2.05, 0.0], "look_at": [-0.18, 0.0, 0.0], "fov_deg": 50,
             "width": 128, "height": 128, "role": "primary",
             "fixed_position": True, "fixed_height": True, "tracking": True,
             "tracking_mode": "vertical_axis_rotation_matches_base_yaw"},
        ],
        "layout_ranges": {
            "target_x": [-0.88, 0.18],
            "target_z": [-0.41, 0.41],
            "place_x": [-0.88, 0.18],
            "place_z": [-0.41, 0.41],
            "place_min_dist": 0.10,
            "force_target": [7.0, 9.5],
            "obstacle_x": [-0.82, 0.22],
            "obstacle_z": [-0.38, 0.38],
            "distractor_x": [-0.80, 0.20],
            "distractor_z": [-0.35, 0.35],
            "reach_base_x": -0.45,
            "reach_base_z": 0.0,
            "min_reach": 0.20,
            "max_reach": 0.65,
        },
    },
    "v8_pure_base_full1000": {
        "label": "v8_pure_base_full1000 纯模型（前500+剩余500顺序完整训练：新模型1 + 新模型2 base/transport/grasp）",
        "short_label": "v8_pure_base_full1000 全量顺序训练纯模型",
        "description": "dataset_v8 1000 组顺序完整训练：模型1双框在剩余500组 ep_000501–ep_001000 上从前500组权重继续训练；用新模型1重新生成剩余500组预测缓存；模型2 base 在剩余500组和新缓存上继续训练；transport 分支用新 base 和新缓存训练；grasp_head 从前500组 v8_pure_base 初始化并在剩余500组和新缓存上训练；外部输入输出与 v8_pure_base 完全一致（43维 state + safety + 双框 -> [2,9] 动作块）；服务端不计算 goal/坐标/IK",
        "dataset_dir": "dataset_v8",
        "model1": "training_v8_pure_base_full1000/outputs/model1_2box_rest500/best.pt",
        "model2": "training_v8_pure_base_full1000/outputs/model2_pure_base_full1000/best_pred.pt",
        "supports_manual_layout": True,
        "supports_initial_state": True,
        "free_layout": True,
        "num_views": 1,
        "input_size": 128,
        "l_max": 160,
        "max_steps": 200,
        "exec_horizon": 2,
        "two_box": True,
        "pure": True,
        "rolling_horizon": True,
        "camera_tracking": {
            "enabled": True,
            "mode": "high_center_fixed_height_vertical_axis_rotation_matches_base_yaw",
            "description": "相机位置/高度固定在桌面中央高处 [-0.18, 2.05, 0]，始终垂直俯视桌面中心 [-0.18, 0, 0]；视角只绕垂直于桌面的竖直轴旋转，旋转角与机械臂底座偏航 q[0] 同步（Three.js 世界 rotation.y = -q[0]，与 armParts.baseYaw.rotation.y 同向同角）；不做俯仰跟随。",
            "position": [-0.18, 2.05, 0.0],
            "look_at": [-0.18, 0.0, 0.0],
            "fov_deg": 50,
            "height_fixed": True,
            "rotation_only": True,
            "rotation_axis": "vertical axis perpendicular to table (scene world Y = robot Z-up axis)",
            "rotation_source": "sim.q[0] (J1 base yaw)",
            "rotation_world_y": "-sim.q[0] (same as armParts.baseYaw.rotation.y)",
        },
        "cameras": [
            {"id": "cam0", "position": [-0.18, 2.05, 0.0], "look_at": [-0.18, 0.0, 0.0], "fov_deg": 50,
             "width": 128, "height": 128, "role": "primary",
             "fixed_position": True, "fixed_height": True, "tracking": True,
             "tracking_mode": "vertical_axis_rotation_matches_base_yaw"},
        ],
        "layout_ranges": {
            "target_x": [-0.88, 0.18],
            "target_z": [-0.41, 0.41],
            "place_x": [-0.88, 0.18],
            "place_z": [-0.41, 0.41],
            "place_min_dist": 0.10,
            "force_target": [7.0, 9.5],
            "obstacle_x": [-0.82, 0.22],
            "obstacle_z": [-0.38, 0.38],
            "distractor_x": [-0.80, 0.20],
            "distractor_z": [-0.35, 0.35],
            "reach_base_x": -0.45,
            "reach_base_z": 0.0,
            "min_reach": 0.20,
            "max_reach": 0.65,
        },
    },
    "v8_pure_base_v10": {
        "label": "v8_pure_base_v10 纯模型（v10 500组：多样尺寸障碍物 + 全桌面/全高度宽范围初始姿态；在 full1000 基础继续训练）",
        "short_label": "v8_pure_base_v10 宽姿态多样障碍物纯模型",
        "description": "新数据集 dataset_v10_obstacle_pose（500 组：10 指令 × 10 高度带 × 5 条；障碍物随机形状/尺寸/位置；初始工具 x/z 覆盖可达桌面全区域、y 覆盖 0.06–0.66m；128×128 相机与 L_MAX=160 沿用 v8）。模型从 v8_pure_base_full1000 继续训练：模型1双框在 v10 上继续训练，重新生成 v10 预测缓存，模型2 base/transport 继续训练，grasp_head 从 full1000 权重继续训练并组装。外部输入输出与 v8_pure_base 完全一致（43维 state + safety + 双框 -> [2,9] 动作块）",
        "dataset_dir": "dataset_v10_obstacle_pose",
        "model1": "training_v8_pure_base_v10/outputs/model1_2box_v10/best.pt",
        "model2": "training_v8_pure_base_v10/outputs/model2_pure_base_v10/best_pred.pt",
        "supports_manual_layout": True,
        "supports_initial_state": True,
        "free_layout": True,
        "num_views": 1,
        "input_size": 128,
        "l_max": 160,
        "max_steps": 200,
        "exec_horizon": 2,
        "two_box": True,
        "pure": True,
        "rolling_horizon": True,
        "camera_tracking": {
            "enabled": True,
            "mode": "high_center_fixed_height_vertical_axis_rotation_matches_base_yaw",
            "description": "相机位置/高度固定在桌面中央高处 [-0.18, 2.05, 0]，始终垂直俯视桌面中心 [-0.18, 0, 0]；视角只绕垂直于桌面的竖直轴旋转，旋转角与机械臂底座偏航 q[0] 同步（Three.js 世界 rotation.y = -q[0]，与 armParts.baseYaw.rotation.y 同向同角）；不做俯仰跟随。",
            "position": [-0.18, 2.05, 0.0],
            "look_at": [-0.18, 0.0, 0.0],
            "fov_deg": 50,
            "height_fixed": True,
            "rotation_only": True,
            "rotation_axis": "vertical axis perpendicular to table (scene world Y = robot Z-up axis)",
            "rotation_source": "sim.q[0] (J1 base yaw)",
            "rotation_world_y": "-sim.q[0] (same as armParts.baseYaw.rotation.y)",
        },
        "cameras": [
            {"id": "cam0", "position": [-0.18, 2.05, 0.0], "look_at": [-0.18, 0.0, 0.0], "fov_deg": 50,
             "width": 128, "height": 128, "role": "primary",
             "fixed_position": True, "fixed_height": True, "tracking": True,
             "tracking_mode": "vertical_axis_rotation_matches_base_yaw"},
        ],
        "layout_ranges": {
            "target_x": [-0.88, 0.18],
            "target_z": [-0.41, 0.41],
            "place_x": [-0.88, 0.18],
            "place_z": [-0.41, 0.41],
            "place_min_dist": 0.10,
            "force_target": [7.0, 9.5],
            "obstacle_x": [-0.86, 0.16],
            "obstacle_z": [-0.40, 0.40],
            "distractor_x": [-0.80, 0.20],
            "distractor_z": [-0.35, 0.35],
            "reach_base_x": -0.45,
            "reach_base_z": 0.0,
            "min_reach": 0.20,
            "max_reach": 0.65,
        },
    },
    "v8_pure_base_sensor": {
        "label": "v8_pure_base_sensor 纯模型（22维真实可获取状态输入；冻结base+抓取/搬运分支；预测2步/执行2步）",
        "short_label": "v8_pure_base_sensor 传感器状态纯模型",
        "description": "dataset_v8 的 500 条子集；v8_pure_base 的 22 维传感器可得状态版本：模型2输入 state 仅保留 q4+qd4+tau4+gap+gapVel+mode3+F2+contact+ee2d2，去掉 qDes/err/forceDes/slip/phase；网页仍发送 43 维，服务端按 state_indices 投影为 22 维后输入模型；模型1双框/safety、模型2输出与 v8_pure_base 一致，输出 [2,9] 动作块与双框；不计算 goal/坐标/IK；phase_idx 仅用于内部阶段路由/夹爪模式一致性约束",
        "dataset_dir": "dataset_v8",
        "model1": "training_v8_2box/outputs/model1_2box/best.pt",
        "model2": "training_v8_pure_base_sensor/outputs/model2_pure_base_sensor/best_pred.pt",
        "supports_manual_layout": True,
        "supports_initial_state": True,
        "free_layout": True,
        "num_views": 1,
        "input_size": 128,
        "l_max": 160,
        "max_steps": 200,
        "exec_horizon": 2,
        "two_box": True,
        "pure": True,
        "rolling_horizon": True,
        "camera_tracking": {
            "enabled": True,
            "mode": "high_center_fixed_height_vertical_axis_rotation_matches_base_yaw",
            "description": "相机位置/高度固定在桌面中央高处 [-0.18, 2.05, 0]，始终垂直俯视桌面中心 [-0.18, 0, 0]；视角只绕垂直于桌面的竖直轴旋转，旋转角与机械臂底座偏航 q[0] 同步（Three.js 世界 rotation.y = -q[0]，与 armParts.baseYaw.rotation.y 同向同角）；不做俯仰跟随。",
            "position": [-0.18, 2.05, 0.0],
            "look_at": [-0.18, 0.0, 0.0],
            "fov_deg": 50,
            "height_fixed": True,
            "rotation_only": True,
            "rotation_axis": "vertical axis perpendicular to table (scene world Y = robot Z-up axis)",
            "rotation_source": "sim.q[0] (J1 base yaw)",
            "rotation_world_y": "-sim.q[0] (same as armParts.baseYaw.rotation.y)",
        },
        "cameras": [
            {"id": "cam0", "position": [-0.18, 2.05, 0.0], "look_at": [-0.18, 0.0, 0.0], "fov_deg": 50,
             "width": 128, "height": 128, "role": "primary",
             "fixed_position": True, "fixed_height": True, "tracking": True,
             "tracking_mode": "vertical_axis_rotation_matches_base_yaw"},
        ],
        "layout_ranges": {
            "target_x": [-0.88, 0.18],
            "target_z": [-0.41, 0.41],
            "place_x": [-0.88, 0.18],
            "place_z": [-0.41, 0.41],
            "place_min_dist": 0.10,
            "force_target": [7.0, 9.5],
            "obstacle_x": [-0.82, 0.22],
            "obstacle_z": [-0.38, 0.38],
            "distractor_x": [-0.80, 0.20],
            "distractor_z": [-0.35, 0.35],
            "reach_base_x": -0.45,
            "reach_base_z": 0.0,
            "min_reach": 0.20,
            "max_reach": 0.65,
        },
    },
    "v8_pure_base_sensor_20ep": {
        "label": "v8_pure_base_sensor_20ep 纯模型（22维真实可获取状态输入；20 epochs/分支按验证最优保存；预测2步/执行2步）",
        "short_label": "v8_pure_base_sensor_20ep 20轮传感器状态纯模型",
        "description": "dataset_v8 的 500 条子集；v8_pure_base 的 22 维传感器可得状态版本，冻结 base，抓取分支与搬运分支各训练 20 epochs，并按验证集 dq_mae 保存各自最优权重；模型2输入 state 仅保留 q4+qd4+tau4+gap+gapVel+mode3+F2+contact+ee2d2，去掉 qDes/err/forceDes/slip/phase；网页仍发送 43 维，服务端按 state_indices 投影为 22 维后输入模型；模型1双框/safety、模型2输出与 v8_pure_base 一致，输出 [2,9] 动作块与双框；不计算 goal/坐标/IK；phase_idx 仅用于内部阶段路由/夹爪模式一致性约束",
        "dataset_dir": "dataset_v8",
        "model1": "training_v8_2box/outputs/model1_2box/best.pt",
        "model2": "training_v8_pure_base_sensor_20ep/outputs/model2_pure_base_sensor_20ep/best_pred.pt",
        "supports_manual_layout": True,
        "supports_initial_state": True,
        "free_layout": True,
        "num_views": 1,
        "input_size": 128,
        "l_max": 160,
        "max_steps": 200,
        "exec_horizon": 2,
        "two_box": True,
        "pure": True,
        "rolling_horizon": True,
        "camera_tracking": {
            "enabled": True,
            "mode": "high_center_fixed_height_vertical_axis_rotation_matches_base_yaw",
            "description": "相机位置/高度固定在桌面中央高处 [-0.18, 2.05, 0]，始终垂直俯视桌面中心 [-0.18, 0, 0]；视角只绕垂直于桌面的竖直轴旋转，旋转角与机械臂底座偏航 q[0] 同步（Three.js 世界 rotation.y = -q[0]，与 armParts.baseYaw.rotation.y 同向同角）；不做俯仰跟随。",
            "position": [-0.18, 2.05, 0.0],
            "look_at": [-0.18, 0.0, 0.0],
            "fov_deg": 50,
            "height_fixed": True,
            "rotation_only": True,
            "rotation_axis": "vertical axis perpendicular to table (scene world Y = robot Z-up axis)",
            "rotation_source": "sim.q[0] (J1 base yaw)",
            "rotation_world_y": "-sim.q[0] (same as armParts.baseYaw.rotation.y)",
        },
        "cameras": [
            {"id": "cam0", "position": [-0.18, 2.05, 0.0], "look_at": [-0.18, 0.0, 0.0], "fov_deg": 50,
             "width": 128, "height": 128, "role": "primary",
             "fixed_position": True, "fixed_height": True, "tracking": True,
             "tracking_mode": "vertical_axis_rotation_matches_base_yaw"},
        ],
        "layout_ranges": {
            "target_x": [-0.88, 0.18],
            "target_z": [-0.41, 0.41],
            "place_x": [-0.88, 0.18],
            "place_z": [-0.41, 0.41],
            "place_min_dist": 0.10,
            "force_target": [7.0, 9.5],
            "obstacle_x": [-0.82, 0.22],
            "obstacle_z": [-0.38, 0.38],
            "distractor_x": [-0.80, 0.20],
            "distractor_z": [-0.35, 0.35],
            "reach_base_x": -0.45,
            "reach_base_z": 0.0,
            "min_reach": 0.20,
            "max_reach": 0.65,
        },
    },
    "v8_vla": {
        "label": "v8_vla 统一 VLA（视频+语言+状态共享 Transformer：直接输出动作与双框，无安全矩阵；预测2步/执行2步）",
        "short_label": "v8_vla 统一 VLA",
        "description": "dataset_v8 的 500 条子集（ep_000001–ep_000500；train 400 / val 50 / test 50 = 80%/10%/10%）；纯统一 VLA：输入 12 帧画面 + instruction + action_hist + 43 维状态历史，共享 Transformer 同时输出动作块 [2,9]（Δq4+mode3+Δgap+F_target）与抓取/放置双 box；视觉-语言-动作历史 backbone 来自双框模型1预训练权重（冻结），状态/动作共享融合 Transformer 在 500 子集上训练；不输出安全矩阵，服务端不计算 goal/坐标反投影/解析 IK；单相机 128×128 高位中央固定高度随底座绕竖直轴同步旋转；L_MAX=160；支持全桌面随机布局与 S0–S9 初始状态",
        "dataset_dir": "dataset_v8",
        "model1": "training_v8_vla/outputs/model_vla/best_pred.pt",
        "model2": "training_v8_vla/outputs/model_vla/best_pred.pt",
        "supports_manual_layout": True,
        "supports_initial_state": True,
        "free_layout": True,
        "num_views": 1,
        "input_size": 128,
        "l_max": 160,
        "max_steps": 200,
        "exec_horizon": 2,
        "two_box": True,
        "pure": True,
        "unified": True,
        "rolling_horizon": True,
        "camera_tracking": {
            "enabled": True,
            "mode": "high_center_fixed_height_vertical_axis_rotation_matches_base_yaw",
            "description": "相机位置/高度固定在桌面中央高处 [-0.18, 2.05, 0]，始终垂直俯视桌面中心 [-0.18, 0, 0]；视角只绕垂直于桌面的竖直轴旋转，旋转角与机械臂底座偏航 q[0] 同步（Three.js 世界 rotation.y = -q[0]，与 armParts.baseYaw.rotation.y 同向同角）；不做俯仰跟随。",
            "position": [-0.18, 2.05, 0.0],
            "look_at": [-0.18, 0.0, 0.0],
            "fov_deg": 50,
            "height_fixed": True,
            "rotation_only": True,
            "rotation_axis": "vertical axis perpendicular to table (scene world Y = robot Z-up axis)",
            "rotation_source": "sim.q[0] (J1 base yaw)",
            "rotation_world_y": "-sim.q[0] (same as armParts.baseYaw.rotation.y)",
        },
        "cameras": [
            {"id": "cam0", "position": [-0.18, 2.05, 0.0], "look_at": [-0.18, 0.0, 0.0], "fov_deg": 50,
             "width": 128, "height": 128, "role": "primary",
             "fixed_position": True, "fixed_height": True, "tracking": True,
             "tracking_mode": "vertical_axis_rotation_matches_base_yaw"},
        ],
        "layout_ranges": {
            "target_x": [-0.88, 0.18],
            "target_z": [-0.41, 0.41],
            "place_x": [-0.88, 0.18],
            "place_z": [-0.41, 0.41],
            "place_min_dist": 0.10,
            "force_target": [7.0, 9.5],
            "obstacle_x": [-0.82, 0.22],
            "obstacle_z": [-0.38, 0.38],
            "distractor_x": [-0.80, 0.20],
            "distractor_z": [-0.35, 0.35],
            "reach_base_x": -0.45,
            "reach_base_z": 0.0,
            "min_reach": 0.20,
            "max_reach": 0.65,
        },
    },
    "v8_vla_dagger": {
        "label": "v8_vla_dagger 统一 VLA + 合成扰动/反事实增强（无安全矩阵；预测2步/执行2步）",
        "short_label": "v8_vla_dagger 增强 VLA",
        "description": "dataset_v8 的 500 条子集（ep_000001–ep_000500；train 400 / val 50 / test 50 = 80%/10%/10%）；纯统一 VLA 改进版：输入 12 帧画面 + instruction + action_hist + 43 维状态历史，共享融合 Transformer 输出动作块 [2,9] 与抓取/放置双 box，不输出安全矩阵；在 v8_vla 基础上加入合成扰动状态、反事实抓取/放置目标增强（离线训练标签，部署不调用几何/IK/坐标）；视觉-语言-动作历史 backbone 来自双框模型1预训练权重；服务端不计算 goal/坐标反投影/解析 IK；单相机 128×128 高位中央固定高度；L_MAX=160；支持全桌面随机布局与 S0–S9 初始状态",
        "dataset_dir": "dataset_v8",
        "model1": "training_v8_vla_dagger/outputs/model_vla_dagger/best_pred.pt",
        "model2": "training_v8_vla_dagger/outputs/model_vla_dagger/best_pred.pt",
        "supports_manual_layout": True,
        "supports_initial_state": True,
        "free_layout": True,
        "num_views": 1,
        "input_size": 128,
        "l_max": 160,
        "max_steps": 200,
        "exec_horizon": 2,
        "two_box": True,
        "pure": True,
        "unified": True,
        "rolling_horizon": True,
        "camera_tracking": {
            "enabled": True,
            "mode": "high_center_fixed_height_vertical_axis_rotation_matches_base_yaw",
            "description": "相机位置/高度固定在桌面中央高处 [-0.18, 2.05, 0]，始终垂直俯视桌面中心 [-0.18, 0, 0]；视角只绕垂直于桌面的竖直轴旋转，旋转角与机械臂底座偏航 q[0] 同步（Three.js 世界 rotation.y = -q[0]，与 armParts.baseYaw.rotation.y 同向同角）；不做俯仰跟随。",
            "position": [-0.18, 2.05, 0.0],
            "look_at": [-0.18, 0.0, 0.0],
            "fov_deg": 50,
            "height_fixed": True,
            "rotation_only": True,
            "rotation_axis": "vertical axis perpendicular to table (scene world Y = robot Z-up axis)",
            "rotation_source": "sim.q[0] (J1 base yaw)",
            "rotation_world_y": "-sim.q[0] (same as armParts.baseYaw.rotation.y)",
        },
        "cameras": [
            {"id": "cam0", "position": [-0.18, 2.05, 0.0], "look_at": [-0.18, 0.0, 0.0], "fov_deg": 50,
             "width": 128, "height": 128, "role": "primary",
             "fixed_position": True, "fixed_height": True, "tracking": True,
             "tracking_mode": "vertical_axis_rotation_matches_base_yaw"},
        ],
        "layout_ranges": {
            "target_x": [-0.88, 0.18],
            "target_z": [-0.41, 0.41],
            "place_x": [-0.88, 0.18],
            "place_z": [-0.41, 0.41],
            "place_min_dist": 0.10,
            "force_target": [7.0, 9.5],
            "obstacle_x": [-0.82, 0.22],
            "obstacle_z": [-0.38, 0.38],
            "distractor_x": [-0.80, 0.20],
            "distractor_z": [-0.35, 0.35],
            "reach_base_x": -0.45,
            "reach_base_z": 0.0,
            "min_reach": 0.20,
            "max_reach": 0.65,
        },
    },
    "v8_vla_dagger2": {
        "label": "v8_vla_dagger2 统一 VLA + 指令上下文 + 更多搬运增强（无安全矩阵；预测2步/执行2步）",
        "short_label": "v8_vla_dagger2 增强 VLA",
        "description": "dataset_v8 的 500 条子集（ep_000001–ep_000500；train 400 / val 50 / test 50 = 80%/10%/10%）；纯统一 VLA 第二轮改进：加入 instruction 上下文 token 与更多 move/transport 合成扰动/反事实增强；输入 12 帧画面 + instruction + action_hist + 43 维状态历史，输出动作块 [2,9] 与双框，不输出安全矩阵、不计算 goal/坐标/IK；单相机 128×128 高位中央固定高度；L_MAX=160；支持全桌面随机布局与 S0–S9 初始状态",
        "dataset_dir": "dataset_v8",
        "model1": "training_v8_vla_dagger/outputs/model_vla_dagger2/best_pred.pt",
        "model2": "training_v8_vla_dagger/outputs/model_vla_dagger2/best_pred.pt",
        "supports_manual_layout": True,
        "supports_initial_state": True,
        "free_layout": True,
        "num_views": 1,
        "input_size": 128,
        "l_max": 160,
        "max_steps": 200,
        "exec_horizon": 2,
        "two_box": True,
        "pure": True,
        "unified": True,
        "rolling_horizon": True,
        "camera_tracking": {
            "enabled": True,
            "mode": "high_center_fixed_height_vertical_axis_rotation_matches_base_yaw",
            "description": "相机位置/高度固定在桌面中央高处 [-0.18, 2.05, 0]，始终垂直俯视桌面中心 [-0.18, 0, 0]；视角只绕垂直于桌面的竖直轴旋转，旋转角与机械臂底座偏航 q[0] 同步（Three.js 世界 rotation.y = -q[0]，与 armParts.baseYaw.rotation.y 同向同角）；不做俯仰跟随。",
            "position": [-0.18, 2.05, 0.0],
            "look_at": [-0.18, 0.0, 0.0],
            "fov_deg": 50,
            "height_fixed": True,
            "rotation_only": True,
            "rotation_axis": "vertical axis perpendicular to table (scene world Y = robot Z-up axis)",
            "rotation_source": "sim.q[0] (J1 base yaw)",
            "rotation_world_y": "-sim.q[0] (same as armParts.baseYaw.rotation.y)",
        },
        "cameras": [
            {"id": "cam0", "position": [-0.18, 2.05, 0.0], "look_at": [-0.18, 0.0, 0.0], "fov_deg": 50,
             "width": 128, "height": 128, "role": "primary",
             "fixed_position": True, "fixed_height": True, "tracking": True,
             "tracking_mode": "vertical_axis_rotation_matches_base_yaw"},
        ],
        "layout_ranges": {
            "target_x": [-0.88, 0.18],
            "target_z": [-0.41, 0.41],
            "place_x": [-0.88, 0.18],
            "place_z": [-0.41, 0.41],
            "place_min_dist": 0.10,
            "force_target": [7.0, 9.5],
            "obstacle_x": [-0.82, 0.22],
            "obstacle_z": [-0.38, 0.38],
            "distractor_x": [-0.80, 0.20],
            "distractor_z": [-0.35, 0.35],
            "reach_base_x": -0.45,
            "reach_base_z": 0.0,
            "min_reach": 0.20,
            "max_reach": 0.65,
        },
    },
    "v8_vla_sensor": {
        "label": "v8_vla_sensor 纯 VLA（22 维真实可获取状态输入，无安全矩阵；预测2步/执行2步）",
        "short_label": "v8_vla_sensor 传感器状态 VLA",
        "description": "dataset_v8 的 500 条子集（ep_000001–ep_000500；train 400 / val 50 / test 50 = 80%/10%/10%）；纯 VLA 传感器状态版：模型实际输入 state 仅保留真实机械臂可获取的 22 维（q4+qd4+tau4+gap+gapVel+mode3+F2+contact+ee2d2），去掉 qDes、err、forceDes、slip、phase one-hot；网页仍发送 43 维原始状态，服务端按 state_indices 投影为 22 维后输入模型；输入仍有 12 帧画面 + instruction + action_hist + 22 维状态历史，输出动作块 [2,9] 与双框；不输出安全矩阵、不计算 goal/坐标/IK；单相机 128×128 高位中央固定高度；L_MAX=160；支持全桌面随机布局与 S0–S9 初始状态",
        "dataset_dir": "dataset_v8",
        "model1": "training_v8_vla_sensor/outputs/model_vla_sensor/best_pred.pt",
        "model2": "training_v8_vla_sensor/outputs/model_vla_sensor/best_pred.pt",
        "supports_manual_layout": True,
        "supports_initial_state": True,
        "free_layout": True,
        "num_views": 1,
        "input_size": 128,
        "l_max": 160,
        "max_steps": 200,
        "exec_horizon": 2,
        "two_box": True,
        "pure": True,
        "unified": True,
        "rolling_horizon": True,
        "camera_tracking": {
            "enabled": True,
            "mode": "high_center_fixed_height_vertical_axis_rotation_matches_base_yaw",
            "description": "相机位置/高度固定在桌面中央高处 [-0.18, 2.05, 0]，始终垂直俯视桌面中心 [-0.18, 0, 0]；视角只绕垂直于桌面的竖直轴旋转，旋转角与机械臂底座偏航 q[0] 同步（Three.js 世界 rotation.y = -q[0]，与 armParts.baseYaw.rotation.y 同向同角）；不做俯仰跟随。",
            "position": [-0.18, 2.05, 0.0],
            "look_at": [-0.18, 0.0, 0.0],
            "fov_deg": 50,
            "height_fixed": True,
            "rotation_only": True,
            "rotation_axis": "vertical axis perpendicular to table (scene world Y = robot Z-up axis)",
            "rotation_source": "sim.q[0] (J1 base yaw)",
            "rotation_world_y": "-sim.q[0] (same as armParts.baseYaw.rotation.y)",
        },
        "cameras": [
            {"id": "cam0", "position": [-0.18, 2.05, 0.0], "look_at": [-0.18, 0.0, 0.0], "fov_deg": 50,
             "width": 128, "height": 128, "role": "primary",
             "fixed_position": True, "fixed_height": True, "tracking": True,
             "tracking_mode": "vertical_axis_rotation_matches_base_yaw"},
        ],
        "layout_ranges": {
            "target_x": [-0.88, 0.18],
            "target_z": [-0.41, 0.41],
            "place_x": [-0.88, 0.18],
            "place_z": [-0.41, 0.41],
            "place_min_dist": 0.10,
            "force_target": [7.0, 9.5],
            "obstacle_x": [-0.82, 0.22],
            "obstacle_z": [-0.38, 0.38],
            "distractor_x": [-0.80, 0.20],
            "distractor_z": [-0.35, 0.35],
            "reach_base_x": -0.45,
            "reach_base_z": 0.0,
            "min_reach": 0.20,
            "max_reach": 0.65,
        },
    },
    "v8_vla_sensor_nohist": {
        "label": "v8_vla_sensor_nohist 纯 VLA（22维传感器状态，无 action_hist 输入；无安全矩阵；预测2步/执行2步）",
        "short_label": "v8_vla_sensor_nohist 无动作历史 VLA",
        "description": "dataset_v8 的 500 条子集；纯 VLA 22 维传感器状态版并移除 action_hist[160,9]/hist_mask 输入：模型输入为 video[12,3,128,128] + instruction_id + state_hist[12,22]（q4+qd4+tau4+gap+gapVel+mode3+F2+contact+ee2d2），不再接收动作历史；输出 action_chunk[2,9] 与抓取/放置双框，不输出安全矩阵；网页/服务端对 no_action_hist 版本不发送也不要求 action_hist；服务端不计算 goal/坐标反投影/解析 IK；单相机 128×128 高位中央固定高度；L_MAX=160；支持全桌面随机布局与 S0–S9 初始状态",
        "dataset_dir": "dataset_v8",
        "model1": "training_v8_vla_sensor_nohist/outputs/model_vla_sensor_nohist/best_pred.pt",
        "model2": "training_v8_vla_sensor_nohist/outputs/model_vla_sensor_nohist/best_pred.pt",
        "supports_manual_layout": True,
        "supports_initial_state": True,
        "free_layout": True,
        "num_views": 1,
        "input_size": 128,
        "l_max": 160,
        "max_steps": 200,
        "exec_horizon": 2,
        "two_box": True,
        "pure": True,
        "unified": True,
        "no_action_hist": True,
        "rolling_horizon": True,
        "camera_tracking": {
            "enabled": True,
            "mode": "high_center_fixed_height_vertical_axis_rotation_matches_base_yaw",
            "description": "相机位置/高度固定在桌面中央高处 [-0.18, 2.05, 0]，始终垂直俯视桌面中心 [-0.18, 0, 0]；视角只绕垂直于桌面的竖直轴旋转，旋转角与机械臂底座偏航 q[0] 同步（Three.js 世界 rotation.y = -q[0]，与 armParts.baseYaw.rotation.y 同向同角）；不做俯仰跟随。",
            "position": [-0.18, 2.05, 0.0],
            "look_at": [-0.18, 0.0, 0.0],
            "fov_deg": 50,
            "height_fixed": True,
            "rotation_only": True,
            "rotation_axis": "vertical axis perpendicular to table (scene world Y = robot Z-up axis)",
            "rotation_source": "sim.q[0] (J1 base yaw)",
            "rotation_world_y": "-sim.q[0] (same as armParts.baseYaw.rotation.y)",
        },
        "cameras": [
            {"id": "cam0", "position": [-0.18, 2.05, 0.0], "look_at": [-0.18, 0.0, 0.0], "fov_deg": 50,
             "width": 128, "height": 128, "role": "primary",
             "fixed_position": True, "fixed_height": True, "tracking": True,
             "tracking_mode": "vertical_axis_rotation_matches_base_yaw"},
        ],
        "layout_ranges": {
            "target_x": [-0.88, 0.18],
            "target_z": [-0.41, 0.41],
            "place_x": [-0.88, 0.18],
            "place_z": [-0.41, 0.41],
            "place_min_dist": 0.10,
            "force_target": [7.0, 9.5],
            "obstacle_x": [-0.82, 0.22],
            "obstacle_z": [-0.38, 0.38],
            "distractor_x": [-0.80, 0.20],
            "distractor_z": [-0.35, 0.35],
            "reach_base_x": -0.45,
            "reach_base_z": 0.0,
            "min_reach": 0.20,
            "max_reach": 0.65,
        },
    },
    "v8_vla_sensor_nohist_20ep": {
        "label": "v8_vla_sensor_nohist_20ep 纯 VLA（22维传感器状态，无 action_hist 输入；20 epochs；无安全矩阵；预测2步/执行2步）",
        "short_label": "v8_vla_sensor_nohist_20ep 20轮无动作历史 VLA",
        "description": "dataset_v8 的 500 条子集；v8_vla_sensor_nohist 的 20 epochs 完整训练版本：模型输入为 video[12,3,128,128] + instruction_id + state_hist[12,22]（q4+qd4+tau4+gap+gapVel+mode3+F2+contact+ee2d2），不接收 action_hist[160,9]/hist_mask；输出 action_chunk[2,9] 与抓取/放置双框，不输出安全矩阵；从 v8_vla_sensor 初始化，使用同一批合成扰动/反事实抓取放置增强训练 20 epochs；服务端不计算 goal/坐标反投影/解析 IK；单相机 128×128 高位中央固定高度；L_MAX=160；支持全桌面随机布局与 S0–S9 初始状态",
        "dataset_dir": "dataset_v8",
        "model1": "training_v8_vla_sensor_nohist_20ep/outputs/model_vla_sensor_nohist_20ep/best_pred.pt",
        "model2": "training_v8_vla_sensor_nohist_20ep/outputs/model_vla_sensor_nohist_20ep/best_pred.pt",
        "supports_manual_layout": True,
        "supports_initial_state": True,
        "free_layout": True,
        "num_views": 1,
        "input_size": 128,
        "l_max": 160,
        "max_steps": 200,
        "exec_horizon": 2,
        "two_box": True,
        "pure": True,
        "unified": True,
        "no_action_hist": True,
        "rolling_horizon": True,
        "camera_tracking": {
            "enabled": True,
            "mode": "high_center_fixed_height_vertical_axis_rotation_matches_base_yaw",
            "description": "相机位置/高度固定在桌面中央高处 [-0.18, 2.05, 0]，始终垂直俯视桌面中心 [-0.18, 0, 0]；视角只绕垂直于桌面的竖直轴旋转，旋转角与机械臂底座偏航 q[0] 同步（Three.js 世界 rotation.y = -q[0]，与 armParts.baseYaw.rotation.y 同向同角）；不做俯仰跟随。",
            "position": [-0.18, 2.05, 0.0],
            "look_at": [-0.18, 0.0, 0.0],
            "fov_deg": 50,
            "height_fixed": True,
            "rotation_only": True,
            "rotation_axis": "vertical axis perpendicular to table (scene world Y = robot Z-up axis)",
            "rotation_source": "sim.q[0] (J1 base yaw)",
            "rotation_world_y": "-sim.q[0] (same as armParts.baseYaw.rotation.y)",
        },
        "cameras": [
            {"id": "cam0", "position": [-0.18, 2.05, 0.0], "look_at": [-0.18, 0.0, 0.0], "fov_deg": 50,
             "width": 128, "height": 128, "role": "primary",
             "fixed_position": True, "fixed_height": True, "tracking": True,
             "tracking_mode": "vertical_axis_rotation_matches_base_yaw"},
        ],
        "layout_ranges": {
            "target_x": [-0.88, 0.18],
            "target_z": [-0.41, 0.41],
            "place_x": [-0.88, 0.18],
            "place_z": [-0.41, 0.41],
            "place_min_dist": 0.10,
            "force_target": [7.0, 9.5],
            "obstacle_x": [-0.82, 0.22],
            "obstacle_z": [-0.38, 0.38],
            "distractor_x": [-0.80, 0.20],
            "distractor_z": [-0.35, 0.35],
            "reach_base_x": -0.45,
            "reach_base_z": 0.0,
            "min_reach": 0.20,
            "max_reach": 0.65,
        },
    },
    "v8_vla_sensor_nohist_20ep_rest500": {
        "label": "v8_vla_sensor_nohist_20ep_rest500 纯 VLA（从20轮无动作历史版继续用剩余500组训练20 epochs；无安全矩阵；预测2步/执行2步）",
        "short_label": "v8_vla_sensor_nohist_20ep_rest500 剩余500组无动作历史 VLA",
        "description": "dataset_v8 的剩余 500 条子集 ep_000501–ep_001000（train 400 / val 50 / test 50）；从 v8_vla_sensor_nohist_20ep 权重继续训练 20 epochs：模型输入为 video[12,3,128,128] + instruction_id + state_hist[12,22]，不接收 action_hist[160,9]/hist_mask；输出 action_chunk[2,9] 与抓取/放置双框，不输出安全矩阵；使用剩余500组的合成扰动/反事实抓取放置增强；服务端不计算 goal/坐标反投影/解析 IK；单相机 128×128 高位中央固定高度；L_MAX=160；支持全桌面随机布局与 S0–S9 初始状态",
        "dataset_dir": "dataset_v8",
        "model1": "training_v8_vla_sensor_nohist_20ep_rest500/outputs/model_vla_sensor_nohist_20ep_rest500/best_pred.pt",
        "model2": "training_v8_vla_sensor_nohist_20ep_rest500/outputs/model_vla_sensor_nohist_20ep_rest500/best_pred.pt",
        "supports_manual_layout": True,
        "supports_initial_state": True,
        "free_layout": True,
        "num_views": 1,
        "input_size": 128,
        "l_max": 160,
        "max_steps": 200,
        "exec_horizon": 2,
        "two_box": True,
        "pure": True,
        "unified": True,
        "no_action_hist": True,
        "rolling_horizon": True,
        "camera_tracking": {
            "enabled": True,
            "mode": "high_center_fixed_height_vertical_axis_rotation_matches_base_yaw",
            "description": "相机位置/高度固定在桌面中央高处 [-0.18, 2.05, 0]，始终垂直俯视桌面中心 [-0.18, 0, 0]；视角只绕垂直于桌面的竖直轴旋转，旋转角与机械臂底座偏航 q[0] 同步（Three.js 世界 rotation.y = -q[0]，与 armParts.baseYaw.rotation.y 同向同角）；不做俯仰跟随。",
            "position": [-0.18, 2.05, 0.0],
            "look_at": [-0.18, 0.0, 0.0],
            "fov_deg": 50,
            "height_fixed": True,
            "rotation_only": True,
            "rotation_axis": "vertical axis perpendicular to table (scene world Y = robot Z-up axis)",
            "rotation_source": "sim.q[0] (J1 base yaw)",
            "rotation_world_y": "-sim.q[0] (same as armParts.baseYaw.rotation.y)",
        },
        "cameras": [
            {"id": "cam0", "position": [-0.18, 2.05, 0.0], "look_at": [-0.18, 0.0, 0.0], "fov_deg": 50,
             "width": 128, "height": 128, "role": "primary",
             "fixed_position": True, "fixed_height": True, "tracking": True,
             "tracking_mode": "vertical_axis_rotation_matches_base_yaw"},
        ],
        "layout_ranges": {
            "target_x": [-0.88, 0.18],
            "target_z": [-0.41, 0.41],
            "place_x": [-0.88, 0.18],
            "place_z": [-0.41, 0.41],
            "place_min_dist": 0.10,
            "force_target": [7.0, 9.5],
            "obstacle_x": [-0.82, 0.22],
            "obstacle_z": [-0.38, 0.38],
            "distractor_x": [-0.80, 0.20],
            "distractor_z": [-0.35, 0.35],
            "reach_base_x": -0.45,
            "reach_base_z": 0.0,
            "min_reach": 0.20,
            "max_reach": 0.65,
        },
    },
    "v8_goal": {
        "label": "v8_goal 目标伺服（模型1 双框 + 模型2 TRANSPORT 阶段学习目标伺服分支；预测2步/执行2步）",
        "short_label": "v8_goal 目标伺服",
        "description": "dataset_v8 的 500 条子集（ep_000001–ep_000500；train 400 / val 50 / test 50 = 80%/10%/10%）；模型1 双框版同时输出 bbox_grasp 与 bbox_place；服务端把 bbox_place 中心按相机几何反投影到桌面并与末端 FK 相减得到基座系目标相对向量 goal[3]；模型2 = v8_2box 基础策略(horizon=2) + 仅在 TRANSPORT 阶段激活的目标伺服分支 servo_head（输入当前 q+goal，由解析几何伺服监督训练，训练时目标点加 6mm 噪声匹配模型1误差），保证搬运方向严格指向放置目标；单相机 128×128 高位中央固定高度随底座绕竖直轴同步旋转；L_MAX=160；支持全桌面随机布局与 S0–S9 初始状态",
        "dataset_dir": "dataset_v8",
        "model1": "training_v8_2box/outputs/model1_2box/best.pt",
        "model2": "training_v8_goal/outputs/model2_goal/best_pred.pt",
        "supports_manual_layout": True,
        "supports_initial_state": True,
        "free_layout": True,
        "num_views": 1,
        "input_size": 128,
        "l_max": 160,
        "max_steps": 200,
        "exec_horizon": 2,
        "two_box": True,
        "rolling_horizon": True,
        "camera_tracking": {
            "enabled": True,
            "mode": "high_center_fixed_height_vertical_axis_rotation_matches_base_yaw",
            "description": "相机位置/高度固定在桌面中央高处 [-0.18, 2.05, 0]，始终垂直俯视桌面中心 [-0.18, 0, 0]；视角只绕垂直于桌面的竖直轴旋转，旋转角与机械臂底座偏航 q[0] 同步（Three.js 世界 rotation.y = -q[0]，与 armParts.baseYaw.rotation.y 同向同角）；不做俯仰跟随。",
            "position": [-0.18, 2.05, 0.0],
            "look_at": [-0.18, 0.0, 0.0],
            "fov_deg": 50,
            "height_fixed": True,
            "rotation_only": True,
            "rotation_axis": "vertical axis perpendicular to table (scene world Y = robot Z-up axis)",
            "rotation_source": "sim.q[0] (J1 base yaw)",
            "rotation_world_y": "-sim.q[0] (same as armParts.baseYaw.rotation.y)",
        },
        "cameras": [
            {"id": "cam0", "position": [-0.18, 2.05, 0.0], "look_at": [-0.18, 0.0, 0.0], "fov_deg": 50,
             "width": 128, "height": 128, "role": "primary",
             "fixed_position": True, "fixed_height": True, "tracking": True,
             "tracking_mode": "vertical_axis_rotation_matches_base_yaw"},
        ],
        "layout_ranges": {
            "target_x": [-0.88, 0.18],
            "target_z": [-0.41, 0.41],
            "place_x": [-0.88, 0.18],
            "place_z": [-0.41, 0.41],
            "place_min_dist": 0.10,
            "force_target": [7.0, 9.5],
            "obstacle_x": [-0.82, 0.22],
            "obstacle_z": [-0.38, 0.38],
            "distractor_x": [-0.80, 0.20],
            "distractor_z": [-0.35, 0.35],
            "reach_base_x": -0.45,
            "reach_base_z": 0.0,
            "min_reach": 0.20,
            "max_reach": 0.65,
        },
    },
    "v9_phase": {
        "label": "v9 阶段拆分（Model1A 抓取 + Model1B 搬运放置 · 500 条子集 / 80% 训练 · 模型1/2 迁移训练）",
        "short_label": "v9 阶段拆分",
        "description": "dataset_v9_phase：从 dataset_v8 的 1000 条中选择 500 条（ep_000001–ep_000500；train 400 / val 50 / test 50 = 80%/10%/10%，其余 500 条忽略）；Model1A 抓取阶段（bbox=抓取物体框，done=抓取完成概率）与 Model1B 搬运放置阶段（bbox=放置区框，done=任务完成概率），两阶段模型均由 training_v8_ft500 模型1权重迁移训练 15 epochs；模型2 由 training_v8_ft500 模型2 部署权重迁移微调 15 epochs；单相机 128×128 高位中央固定高度相机随底座绕竖直轴同步旋转；L_MAX=160；按阶段路由 model1 并自动从抓取阶段切换到搬运放置阶段",
        "dataset_dir": "dataset_v9_phase",
        "model1": "training_v9_phase/outputs/model1_grasp/best.pt",
        "model1_grasp": "training_v9_phase/outputs/model1_grasp/best.pt",
        "model1_place": "training_v9_phase/outputs/model1_place/best.pt",
        "model2": "training_v9_phase/outputs/model2_stageb/best_pred.pt",
        "phase_split": True,
        "phase_switch": {
            "grasp_done_threshold": 0.5,
            "consecutive_steps": 2,
            "description": "初始使用 Model1A（抓取阶段）；grasp_done_prob ≥ 0.5 连续 2 步或物理抓取确认 + 概率达标时切换到 Model1B（搬运放置阶段），切换后锁定；Model1B done_prob ≥ 0.5 判定整体完成。",
        },
        "supports_manual_layout": True,
        "supports_initial_state": True,
        "free_layout": True,
        "num_views": 1,
        "input_size": 128,
        "l_max": 160,
        "max_steps": 200,
        "camera_tracking": {
            "enabled": True,
            "mode": "high_center_fixed_height_vertical_axis_rotation_matches_base_yaw",
            "description": "相机位置/高度固定在桌面中央高处 [-0.18, 2.05, 0]，始终垂直俯视桌面中心 [-0.18, 0, 0]；视角只绕垂直于桌面的竖直轴旋转，旋转角与机械臂底座偏航 q[0] 同步（Three.js 世界 rotation.y = -q[0]，与 armParts.baseYaw.rotation.y 同向同角）；不做俯仰跟随。",
            "position": [-0.18, 2.05, 0.0],
            "look_at": [-0.18, 0.0, 0.0],
            "fov_deg": 50,
            "height_fixed": True,
            "rotation_only": True,
            "rotation_axis": "vertical axis perpendicular to table (scene world Y = robot Z-up axis)",
            "rotation_source": "sim.q[0] (J1 base yaw)",
            "rotation_world_y": "-sim.q[0] (same as armParts.baseYaw.rotation.y)",
        },
        "cameras": [
            {"id": "cam0", "position": [-0.18, 2.05, 0.0], "look_at": [-0.18, 0.0, 0.0], "fov_deg": 50,
             "width": 128, "height": 128, "role": "primary",
             "fixed_position": True, "fixed_height": True, "tracking": True,
             "tracking_mode": "vertical_axis_rotation_matches_base_yaw"},
        ],
        "layout_ranges": {
            "target_x": [-0.88, 0.18],
            "target_z": [-0.41, 0.41],
            "place_x": [-0.88, 0.18],
            "place_z": [-0.41, 0.41],
            "place_min_dist": 0.10,
            "force_target": [7.0, 9.5],
            "obstacle_x": [-0.82, 0.22],
            "obstacle_z": [-0.38, 0.38],
            "distractor_x": [-0.80, 0.20],
            "distractor_z": [-0.35, 0.35],
            "reach_base_x": -0.45,
            "reach_base_z": 0.0,
            "min_reach": 0.20,
            "max_reach": 0.65,
        },
    },
    "v9_phase_noaux": {
        "label": "v9_phase_noaux 阶段拆分（去掉 threshold/gate 辅助损失 · Model1A 抓取 + Model1B 搬运放置 · 500 条子集 / 80% 训练）",
        "short_label": "v9 阶段去辅助损失",
        "description": "dataset_v9_phase：从 dataset_v8 的 1000 条中取 500 条（ep_000001–ep_000500；train 400 / val 50 / test 50 = 80%/10%/10%，其余 500 条忽略）；在 training_v9_phase 阶段权重基础上迁移训练：Model1A 抓取（bbox=抓取物体框，done=抓取完成）与 Model1B 搬运放置（bbox=放置区框，done=任务完成）各 15 epochs；损失仅保留 safety SmoothL1 + bbox_visible 加权 SmoothL1+GIoU + done BCE，去掉 threshold_loss 与 gate_aux_loss；模型 2 Stage B 由 v9_phase 阶段模型 2 部署权重迁移微调 15 epochs；单相机 128×128 高位中央固定高度相机随底座绕竖直轴同步旋转；L_MAX=160；部署门控仍由 safety 列均值 < 0.95 计算",
        "dataset_dir": "dataset_v9_phase",
        "model1": "training_v9_phase_noaux/outputs/model1_grasp/best.pt",
        "model1_grasp": "training_v9_phase_noaux/outputs/model1_grasp/best.pt",
        "model1_place": "training_v9_phase_noaux/outputs/model1_place/best.pt",
        "model2": "training_v9_phase_noaux/outputs/model2_stageb/best_pred.pt",
        "phase_split": True,
        "phase_switch": {
            "grasp_done_threshold": 0.5,
            "consecutive_steps": 2,
            "description": "初始使用 Model1A（抓取阶段）；grasp_done_prob ≥ 0.5 连续 2 步或物理抓取确认 + 概率达标时切换到 Model1B（搬运放置阶段），切换后锁定；Model1B done_prob ≥ 0.5 判定整体完成。",
        },
        "supports_manual_layout": True,
        "supports_initial_state": True,
        "free_layout": True,
        "num_views": 1,
        "input_size": 128,
        "l_max": 160,
        "max_steps": 200,
        "camera_tracking": {
            "enabled": True,
            "mode": "high_center_fixed_height_vertical_axis_rotation_matches_base_yaw",
            "description": "相机位置/高度固定在桌面中央高处 [-0.18, 2.05, 0]，始终垂直俯视桌面中心 [-0.18, 0, 0]；视角只绕垂直于桌面的竖直轴旋转，旋转角与机械臂底座偏航 q[0] 同步（Three.js 世界 rotation.y = -q[0]，与 armParts.baseYaw.rotation.y 同向同角）；不做俯仰跟随。",
            "position": [-0.18, 2.05, 0.0],
            "look_at": [-0.18, 0.0, 0.0],
            "fov_deg": 50,
            "height_fixed": True,
            "rotation_only": True,
            "rotation_axis": "vertical axis perpendicular to table (scene world Y = robot Z-up axis)",
            "rotation_source": "sim.q[0] (J1 base yaw)",
            "rotation_world_y": "-sim.q[0] (same as armParts.baseYaw.rotation.y)",
        },
        "cameras": [
            {"id": "cam0", "position": [-0.18, 2.05, 0.0], "look_at": [-0.18, 0.0, 0.0], "fov_deg": 50,
             "width": 128, "height": 128, "role": "primary",
             "fixed_position": True, "fixed_height": True, "tracking": True,
             "tracking_mode": "vertical_axis_rotation_matches_base_yaw"},
        ],
        "layout_ranges": {
            "target_x": [-0.88, 0.18],
            "target_z": [-0.41, 0.41],
            "place_x": [-0.88, 0.18],
            "place_z": [-0.41, 0.41],
            "place_min_dist": 0.10,
            "force_target": [7.0, 9.5],
            "obstacle_x": [-0.82, 0.22],
            "obstacle_z": [-0.38, 0.38],
            "distractor_x": [-0.80, 0.20],
            "distractor_z": [-0.35, 0.35],
            "reach_base_x": -0.45,
            "reach_base_z": 0.0,
            "min_reach": 0.20,
            "max_reach": 0.65,
        },
    },
}
DEFAULT_VERSION = "v9_phase_noaux"


def build_model1(cfg):
    mcfg = cfg["model1"]
    num_views = max(1, int(mcfg.get("num_views", 1)))
    kwargs = dict(
        num_instructions=10,
        d_model=int(mcfg["d_model"]),
        d_hist=int(mcfg["d_hist"]),
        dropout=float(mcfg["dropout"]),
        hist_dropout=float(mcfg.get("hist_dropout", 0.15)),
        enc_channels=tuple(mcfg["enc_channels"]),
        n_heads=int(mcfg.get("n_heads", 4)),
        temporal_layers=int(mcfg.get("temporal_layers", 2)),
        fusion_hidden=int(mcfg.get("fusion_hidden", 512)),
        decoder_layers=int(mcfg.get("decoder_layers", 2)),
        l_max=int(mcfg.get("l_max", 96)),
    )
    use_sp = bool(mcfg.get("use_spatial_pos", False))
    input_size = int(mcfg.get("input_size", cfg.get("data", {}).get("image_size", 128)))
    if bool(mcfg.get("two_box", False)):
        return SafetyWorldModelTwoBox(use_spatial_pos=use_sp, **kwargs)
    if num_views > 1:
        return SafetyWorldModelMultiView(num_views=num_views, use_spatial_pos=use_sp, **kwargs)
    if use_sp and input_size == 256:
        return SafetyWorldModelV6(use_spatial_pos=True, input_size=256, **kwargs)
    if use_sp:
        return SafetyWorldModelV5(use_spatial_pos=True, **kwargs)
    return SafetyWorldModel(**kwargs)


def build_model2(cfg):
    mcfg = cfg["model2"]
    common = dict(
        d_model=int(mcfg["d_model"]),
        n_heads=int(mcfg.get("n_heads", 4)),
        dropout=float(mcfg["dropout"]),
        state_layers=int(mcfg.get("state_layers", 2)),
        safety_layers=int(mcfg.get("safety_layers", 1)),
        fusion_layers=int(mcfg.get("fusion_layers", 2)),
        decoder_layers=int(mcfg.get("decoder_layers", 2)),
        ffn=int(mcfg.get("ffn", 512)),
        horizon=int(mcfg.get("horizon", 12)),
        bbox_dim=int(mcfg.get("bbox_dim", 4)),
    )
    goal_dim = int(mcfg.get("goal_dim", 0))
    if bool(mcfg.get("use_base_branch_sensor", False)):
        return ActionChunkPolicyPureBaseSensor(
            d_model=int(mcfg["d_model"]), n_heads=int(mcfg.get("n_heads", 4)),
            dropout=float(mcfg["dropout"]), state_layers=int(mcfg.get("state_layers", 2)),
            safety_layers=int(mcfg.get("safety_layers", 1)), fusion_layers=int(mcfg.get("fusion_layers", 2)),
            decoder_layers=int(mcfg.get("decoder_layers", 2)), ffn=int(mcfg.get("ffn", 512)),
            horizon=int(mcfg.get("horizon", 2)), bbox_dim=int(mcfg.get("bbox_dim", 8)),
            state_dim=int(mcfg.get("state_dim", 22)),
            transport_hidden=int(mcfg.get("transport_hidden", 256)),
            grasp_hidden=int(mcfg.get("grasp_hidden", 256)),
        )
    if bool(mcfg.get("use_base_branch", False)):
        return ActionChunkPolicyPureBaseBranch(
            d_model=int(mcfg["d_model"]), n_heads=int(mcfg.get("n_heads", 4)),
            dropout=float(mcfg["dropout"]), state_layers=int(mcfg.get("state_layers", 2)),
            safety_layers=int(mcfg.get("safety_layers", 1)), fusion_layers=int(mcfg.get("fusion_layers", 2)),
            decoder_layers=int(mcfg.get("decoder_layers", 2)), ffn=int(mcfg.get("ffn", 512)),
            horizon=int(mcfg.get("horizon", 2)), bbox_dim=int(mcfg.get("bbox_dim", 8)),
            transport_hidden=int(mcfg.get("transport_hidden", 256)),
            grasp_hidden=int(mcfg.get("grasp_hidden", 256)),
        )
    if bool(mcfg.get("use_branch", False)):
        return ActionChunkPolicyPureBranch(
            d_model=int(mcfg["d_model"]), n_heads=int(mcfg.get("n_heads", 4)),
            dropout=float(mcfg["dropout"]), state_layers=int(mcfg.get("state_layers", 2)),
            safety_layers=int(mcfg.get("safety_layers", 1)), fusion_layers=int(mcfg.get("fusion_layers", 2)),
            decoder_layers=int(mcfg.get("decoder_layers", 2)), ffn=int(mcfg.get("ffn", 512)),
            horizon=int(mcfg.get("horizon", 2)), bbox_dim=int(mcfg.get("bbox_dim", 8)),
            transport_hidden=int(mcfg.get("transport_hidden", 256)),
        )
    if bool(mcfg.get("use_servo", False)):
        return ActionChunkPolicyServo(
            d_model=int(mcfg["d_model"]), n_heads=int(mcfg.get("n_heads", 4)),
            dropout=float(mcfg["dropout"]), state_layers=int(mcfg.get("state_layers", 2)),
            safety_layers=int(mcfg.get("safety_layers", 1)), fusion_layers=int(mcfg.get("fusion_layers", 2)),
            decoder_layers=int(mcfg.get("decoder_layers", 2)), ffn=int(mcfg.get("ffn", 512)),
            horizon=int(mcfg.get("horizon", 2)), bbox_dim=int(mcfg.get("bbox_dim", 8)),
            goal_dim=goal_dim if goal_dim > 0 else 3,
            servo_hidden=int(mcfg.get("servo_hidden", 128)),
        )
    return ActionChunkPolicy(**common)


def _load_dataset_metadata(spec, dataset_dir):
    norm = json.loads((dataset_dir / "metadata" / "normalization.json").read_text(encoding="utf-8"))
    instructions = json.loads((dataset_dir / "metadata" / "instructions.json").read_text(encoding="utf-8"))
    objects = json.loads((dataset_dir / "metadata" / "objects.json").read_text(encoding="utf-8"))
    initial_state = None
    if spec.get("supports_initial_state"):
        is_path = dataset_dir / "metadata" / "initial_states.json"
        if is_path.exists():
            is_raw = json.loads(is_path.read_text(encoding="utf-8"))
            initial_state = {
                "version": is_raw.get("version"),
                "description": is_raw.get("description"),
                "num_states": is_raw.get("num_states"),
                "ranges": is_raw.get("ranges"),
                "partitions": [
                    {"state_id": p.get("state_id"), "x_bin": p.get("x_bin"),
                     "y_bin": p.get("y_bin"), "bounds": p.get("bounds")}
                    for p in is_raw.get("partitions", [])
                ],
            }
    num_views = max(1, int(spec.get("num_views", 1)))
    cameras_meta = None
    if num_views > 1:
        cam_path = dataset_dir / "metadata" / "camera.json"
        if cam_path.exists():
            cam_raw = json.loads(cam_path.read_text(encoding="utf-8"))
            cameras_meta = [
                {"id": c.get("id"), "position": c.get("position_world"), "look_at": c.get("look_at_world"),
                 "fov_deg": c.get("fov_deg"), "width": c.get("width"), "height": c.get("height"),
                 "role": c.get("role")}
                for c in cam_raw.get("cameras", [])
            ]
        if not cameras_meta:
            cameras_meta = spec.get("cameras")
    elif spec.get("cameras"):
        cameras_meta = spec.get("cameras")
    return norm, instructions, objects, initial_state, cameras_meta


def _load_one_version(version_id, spec, device, args):
    m1_path = Path(spec["model1"])
    m2_path = Path(spec["model2"])
    if version_id == "v1":
        if getattr(args, "model1", None):
            m1_path = Path(args.model1)
        if getattr(args, "model2", None):
            m2_path = Path(args.model2)
    m1_path = m1_path.resolve()
    m2_path = m2_path.resolve()
    dataset_dir = ROOT / spec["dataset_dir"]
    if spec.get("unified", False):
        u_path = Path(spec.get("model2") or spec["model1"]).resolve()
        if not u_path.exists():
            raise FileNotFoundError(f"missing unified VLA checkpoint for {version_id}: {u_path}")
        ck_u = load_checkpoint(u_path, map_location="cpu")
        cfg_u = ck_u.get("config") or {}
        no_hist_u = bool((cfg_u.get("vla", {}) or {}).get("no_action_hist", False))
        model_u = build_vla_nohist_model(cfg_u) if no_hist_u else build_vla_model(cfg_u)
        model_u.load_state_dict(ck_u["model_state_dict"])
        model_u.to(device).eval()
        norm, instructions, objects, initial_state, cameras_meta = _load_dataset_metadata(spec, dataset_dir)
        num_views = max(1, int(spec.get("num_views", 1)))
        input_size = int(spec.get("input_size", 128))
        l_max_spec = int(spec.get("l_max", 160))
        vla_cfg_u = cfg_u.get("vla", {}) or {}
        horizon = int(vla_cfg_u.get("horizon", 2))
        state_dim = int(vla_cfg_u.get("state_dim", 43))
        state_indices = vla_cfg_u.get("state_indices")
        exec_horizon = int(spec.get("exec_horizon", horizon))
        with torch.no_grad():
            dummy_v = torch.zeros(1, 12, 3, input_size, input_size, device=device)
            dummy_i = torch.zeros(1, dtype=torch.long, device=device)
            dummy_h = torch.zeros(1, l_max_spec, 9, device=device)
            dummy_m = torch.zeros(1, l_max_spec, device=device)
            dummy_s = torch.zeros(1, 12, state_dim, device=device)
            if no_hist_u:
                model_u(dummy_v, dummy_i, dummy_s)
            else:
                model_u(dummy_v, dummy_i, dummy_h, dummy_m, dummy_s)
        print(f"[server] version={version_id} dataset={dataset_dir.name} unified=true action_horizon={horizon} exec_horizon={exec_horizon}")
        print(f"[server]   unified_model={u_path}")
        return {
            "id": version_id, "label": spec["label"], "short_label": spec["short_label"],
            "description": spec["description"], "dataset_dir": spec["dataset_dir"],
            "supports_manual_layout": bool(spec.get("supports_manual_layout", False)),
            "supports_initial_state": bool(spec.get("supports_initial_state", False)),
            "initial_state": initial_state, "num_views": num_views, "input_size": input_size,
            "l_max": l_max_spec, "action_horizon": horizon, "exec_horizon": exec_horizon,
            "rolling_horizon": bool(spec.get("rolling_horizon", exec_horizon < horizon)),
            "two_box": bool(spec.get("two_box", False)), "goal_dim": 0, "use_servo": False,
            "pure": True, "unified": True, "max_steps": int(spec.get("max_steps", 100)),
            "free_layout": bool(spec.get("free_layout", False)), "cameras": cameras_meta,
            "camera_tracking": spec.get("camera_tracking"), "layout_ranges": spec["layout_ranges"],
            "m1": model_u, "m1_grasp": None, "m1_place": None, "phase_split": False,
            "phase_models": None, "phase_switch": None, "m2": model_u,
            "m1_path": str(u_path), "m2_path": str(u_path),
            "m1_metrics": ck_u.get("metrics", {}), "m2_metrics": ck_u.get("metrics", {}),
            "state_dim": state_dim, "state_indices": state_indices,
            "no_action_hist": no_hist_u,
            "norm": norm, "instructions": instructions, "objects": objects,
        }
    phase_split = bool(spec.get("phase_split", False))
    m1_place = None
    m1_place_path = None
    ck1_place = None
    if phase_split:
        g_path = Path(spec.get("model1_grasp", spec["model1"])).resolve()
        p_path = Path(spec.get("model1_place", spec["model1"])).resolve()
        m1_path = g_path
        m1_place_path = p_path
        if not g_path.exists():
            raise FileNotFoundError(f"missing model1_grasp checkpoint for {version_id}: {g_path}")
        if not p_path.exists():
            raise FileNotFoundError(f"missing model1_place checkpoint for {version_id}: {p_path}")
        if not m2_path.exists():
            raise FileNotFoundError(f"missing model2 checkpoint for {version_id}: {m2_path}")
        ck1 = load_checkpoint(g_path, map_location="cpu")
        ck1_place = load_checkpoint(p_path, map_location="cpu")
        ck2 = load_checkpoint(m2_path, map_location="cpu")
        m1 = build_model1(ck1["config"])
        m1.load_state_dict(ck1["model_state_dict"])
        m1.to(device).eval()
        m1_place = build_model1(ck1_place["config"])
        m1_place.load_state_dict(ck1_place["model_state_dict"])
        m1_place.to(device).eval()
    else:
        if not m1_path.exists():
            raise FileNotFoundError(f"missing model1 checkpoint for {version_id}: {m1_path}")
        if not m2_path.exists():
            raise FileNotFoundError(f"missing model2 checkpoint for {version_id}: {m2_path}")
        ck1 = load_checkpoint(m1_path, map_location="cpu")
        ck2 = load_checkpoint(m2_path, map_location="cpu")
        m1 = build_model1(ck1["config"])
        m1.load_state_dict(ck1["model_state_dict"])
        m1.to(device).eval()
    m2 = build_model2(ck2["config"])
    m2.load_state_dict(ck2["model_state_dict"])
    m2.to(device).eval()

    norm = json.loads((dataset_dir / "metadata" / "normalization.json").read_text(encoding="utf-8"))
    instructions = json.loads((dataset_dir / "metadata" / "instructions.json").read_text(encoding="utf-8"))
    objects = json.loads((dataset_dir / "metadata" / "objects.json").read_text(encoding="utf-8"))
    initial_state = None
    if spec.get("supports_initial_state"):
        is_path = dataset_dir / "metadata" / "initial_states.json"
        if is_path.exists():
            is_raw = json.loads(is_path.read_text(encoding="utf-8"))
            initial_state = {
                "version": is_raw.get("version"),
                "description": is_raw.get("description"),
                "num_states": is_raw.get("num_states"),
                "ranges": is_raw.get("ranges"),
                "partitions": [
                    {
                        "state_id": p.get("state_id"),
                        "x_bin": p.get("x_bin"),
                        "y_bin": p.get("y_bin"),
                        "bounds": p.get("bounds"),
                    }
                    for p in is_raw.get("partitions", [])
                ],
            }

    num_views = max(1, int(spec.get("num_views", 1)))
    cameras_meta = None
    if num_views > 1:
        cam_path = dataset_dir / "metadata" / "camera.json"
        if cam_path.exists():
            cam_raw = json.loads(cam_path.read_text(encoding="utf-8"))
            cameras_meta = [
                {
                    "id": c.get("id"), "position": c.get("position_world"), "look_at": c.get("look_at_world"),
                    "fov_deg": c.get("fov_deg"), "width": c.get("width"), "height": c.get("height"),
                    "role": c.get("role"),
                }
                for c in cam_raw.get("cameras", [])
            ]
        if not cameras_meta:
            cameras_meta = spec.get("cameras")
    elif spec.get("cameras"):
        cameras_meta = spec.get("cameras")

    # 预热，避免首次请求延迟过大
    input_size = int(spec.get("input_size", 128))
    l_max_spec = int(spec.get("l_max", 96))
    m2_cfg_pre = ck2.get("config", {}) if isinstance(ck2, dict) else {}
    m2_bbox_dim = int((m2_cfg_pre.get("model2", {}) or {}).get("bbox_dim", 4))
    m2_goal_dim = int((m2_cfg_pre.get("model2", {}) or {}).get("goal_dim", 0))
    m2_state_dim = int((m2_cfg_pre.get("model2", {}) or {}).get("state_dim", 43))
    with torch.no_grad():
        if num_views > 1:
            dummy_v = torch.zeros(1, 12, num_views, 3, input_size, input_size, device=device)
        else:
            dummy_v = torch.zeros(1, 12, 3, input_size, input_size, device=device)
        dummy_i = torch.zeros(1, dtype=torch.long, device=device)
        dummy_h = torch.zeros(1, l_max_spec, 9, device=device)
        dummy_m = torch.zeros(1, l_max_spec, device=device)
        m1(dummy_v, dummy_i, dummy_h, dummy_m)
        if m1_place is not None:
            m1_place(dummy_v, dummy_i, dummy_h, dummy_m)
        if m2_goal_dim > 0:
            m2(torch.zeros(1, 12, 43, device=device),
               torch.zeros(1, 12, 5, device=device),
               torch.zeros(1, m2_bbox_dim, device=device),
               torch.zeros(1, m2_goal_dim, device=device))
        else:
            m2(torch.zeros(1, 12, m2_state_dim, device=device),
               torch.zeros(1, 12, 5, device=device),
               torch.zeros(1, m2_bbox_dim, device=device))

    m2_cfg = ck2.get("config", {}) if isinstance(ck2, dict) else {}
    action_horizon = int((m2_cfg.get("model2", {}) or {}).get("horizon", 12))
    exec_horizon = int(spec.get("exec_horizon", action_horizon))
    two_box = bool(spec.get("two_box", False)) or bool(((ck1.get("config", {}) or {}).get("model1", {}) or {}).get("two_box", False))
    print(f"[server] version={version_id} dataset={dataset_dir.name} action_horizon={action_horizon} exec_horizon={exec_horizon}")
    print(f"[server]   model1={m1_path}")
    if phase_split and m1_place_path is not None:
        print(f"[server]   model1_place={m1_place_path}")
    print(f"[server]   model2={m2_path}")
    return {
        "id": version_id,
        "label": spec["label"],
        "short_label": spec["short_label"],
        "description": spec["description"],
        "dataset_dir": spec["dataset_dir"],
        "supports_manual_layout": bool(spec.get("supports_manual_layout", False)),
        "supports_initial_state": bool(spec.get("supports_initial_state", False)),
        "initial_state": initial_state,
        "num_views": num_views,
        "input_size": input_size,
        "l_max": l_max_spec,
        "action_horizon": action_horizon,
        "exec_horizon": exec_horizon,
        "rolling_horizon": bool(spec.get("rolling_horizon", exec_horizon < action_horizon)),
        "two_box": two_box,
        "goal_dim": m2_goal_dim,
        "use_servo": bool(((m2_cfg_pre.get("model2", {}) or {}).get("use_servo", False))),
        "pure": bool(spec.get("pure", False)) or bool(((m2_cfg_pre.get("model2", {}) or {}).get("use_pure", False))),
        "max_steps": int(spec.get("max_steps", 80)),
        "free_layout": bool(spec.get("free_layout", False)),
        "cameras": cameras_meta,
        "camera_tracking": spec.get("camera_tracking"),
        "layout_ranges": spec["layout_ranges"],
        "m1": m1,
        "m1_grasp": m1 if phase_split else None,
        "m1_place": m1_place,
        "phase_split": phase_split,
        "phase_models": ({"grasp": str(m1_path), "place": str(m1_place_path)} if phase_split else None),
        "phase_switch": spec.get("phase_switch"),
        "m2": m2,
        "m1_path": str(m1_path),
        "m2_path": str(m2_path),
        "m1_metrics": ({"grasp": ck1.get("metrics", {}), "place": ck1_place.get("metrics", {})} if phase_split else ck1.get("metrics", {})),
        "m2_metrics": ck2.get("metrics", {}),
        "sensor_branch": bool(((m2_cfg_pre.get("model2", {}) or {}).get("use_base_branch_sensor", False))),
        "state_indices": (m2_cfg_pre.get("model2", {}) or {}).get("state_indices"),
        "norm": norm,
        "instructions": instructions,
        "objects": objects,
    }


def load_models(args):
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    loaded = {}
    skipped = []
    for vid, spec in VERSIONS.items():
        dataset_dir = ROOT / spec["dataset_dir"]
        if not dataset_dir.exists():
            msg = f"dataset directory missing: {dataset_dir}"
            print(f"[server] SKIP version={vid}: {msg} (legacy dataset not present on disk)")
            skipped.append({"id": vid, "reason": msg})
            continue
        try:
            loaded[vid] = _load_one_version(vid, spec, device, args)
        except FileNotFoundError as e:
            print(f"[server] SKIP version={vid}: {e}")
            skipped.append({"id": vid, "reason": str(e)})
    default_ver = DEFAULT_VERSION if DEFAULT_VERSION in loaded else (next(iter(loaded)) if loaded else None)
    MODEL.update({
        "device": device,
        "versions": loaded,
        "skipped_versions": skipped,
        "default_version": default_ver,
    })
    print(f"[server] device={device} default_version={MODEL['default_version']}")
    if not loaded:
        print("[server] No model versions loaded. This is expected in a source-only checkout; "
              "see README for dataset/checkpoint placement or train a model first.")


def sigmoid(x):
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -30, 30))))


def decode_frames(frames_b64, size=128):
    arrs = []
    for s in frames_b64:
        if isinstance(s, str) and "," in s and s.strip().startswith("data:"):
            s = s.split(",", 1)[1]
        raw = base64.b64decode(s)
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        if img.size != (size, size):
            img = img.resize((size, size), Image.BILINEAR)
        a = np.asarray(img, dtype=np.float32) / 255.0
        arrs.append(a)
    if len(arrs) != 12:
        raise ValueError(f"expected 12 frames, got {len(arrs)}")
    # [12,S,S,3] -> [1,12,3,S,S], normalize (x-0.5)/0.5
    v = np.stack(arrs, axis=0)
    v = np.transpose(v, (0, 3, 1, 2))
    v = (v - 0.5) / 0.5
    return torch.from_numpy(v).float().unsqueeze(0)


def run_step(payload):
    t0 = time.time()
    device = MODEL["device"]
    version_id = str(payload.get("version") or MODEL.get("default_version", "v1"))
    vstate = MODEL["versions"].get(version_id)
    if vstate is None:
        raise ValueError(f"unknown model version: {version_id}")
    norm = vstate["norm"]
    state_mean = np.asarray(norm["state"]["mean"], dtype=np.float32)
    state_std = np.maximum(np.asarray(norm["state"]["std"], dtype=np.float32), 1e-6)
    action_mean = np.asarray(norm["action"]["mean"], dtype=np.float32)
    action_std = np.maximum(np.asarray(norm["action"]["std"], dtype=np.float32), 1e-6)
    action_abs_max = np.maximum(np.asarray(norm["action"]["abs_max"], dtype=np.float32), 1e-6)

    instr_id = int(payload.get("instruction_id", 0))
    num_views = max(1, int(vstate.get("num_views", 1)))
    input_size = int(vstate.get("input_size", 128))
    video_cam0 = decode_frames(payload["frames"], size=input_size).to(device)  # [1,12,3,S,S]
    if num_views > 1:
        frames_cam1 = payload.get("frames_cam1")
        if not frames_cam1:
            raise ValueError("missing frames_cam1 for multi-view model version")
        video_cam1 = decode_frames(frames_cam1, size=input_size).to(device)
        video = torch.stack([video_cam0, video_cam1], dim=2)           # [1,12,2,3,S,S]
    else:
        video = video_cam0
    instr = torch.tensor([instr_id], dtype=torch.long, device=device)

    # 动作历史：训练时连续维度按 abs_max 缩放，零槽位保持 0
    l_max = int(vstate.get("l_max", 96))
    no_hist_flag = bool(vstate.get("no_action_hist", False))
    if no_hist_flag:
        hist_t = None
        mask_t = None
    else:
        hist_raw = np.asarray(payload["action_hist"], dtype=np.float32)
        hist_mask = np.asarray(payload["hist_mask"], dtype=np.float32)
        if hist_raw.shape != (l_max, 9):
            raise ValueError(f"action_hist shape {hist_raw.shape} != ({l_max},9)")
        if hist_mask.shape != (l_max,):
            raise ValueError(f"hist_mask shape {hist_mask.shape} != ({l_max},)")
        hist = hist_raw.copy()
        cont = [0, 1, 2, 3, 7, 8]
        hist[:, cont] /= action_abs_max[cont]
        hist_t = torch.from_numpy(hist).float().unsqueeze(0).to(device)
        mask_t = torch.from_numpy(hist_mask).float().unsqueeze(0).to(device)

    unified_flag = bool(vstate.get("unified", False))
    phase = None
    bbox_grasp = None
    bbox_place = None
    goal_feat = None
    unified_out = None
    with torch.no_grad():
        if unified_flag:
            state_raw = np.asarray(payload["state_hist"], dtype=np.float32)
            if state_raw.shape != (12, 43):
                raise ValueError(f"state_hist shape {state_raw.shape} != (12,43)")
            state_indices_v = vstate.get("state_indices")
            if state_indices_v:
                idx = np.asarray(state_indices_v, dtype=np.int64)
                s_raw_sel = state_raw[:, idx]
                s_mean_sel = state_mean[idx]
                s_std_sel = state_std[idx]
                state_norm = np.clip((s_raw_sel - s_mean_sel) / s_std_sel, -20.0, 20.0)
            else:
                state_norm = np.clip((state_raw - state_mean) / state_std, -20.0, 20.0)
            st_t = torch.from_numpy(state_norm).float().unsqueeze(0).to(device)
            if no_hist_flag:
                unified_out = vstate["m1"](video, instr, st_t)
            else:
                unified_out = vstate["m1"](video, instr, hist_t, mask_t, st_t)
            if vstate.get("state_indices"):
                # 22 维 sensor-only 模型输入不含 phase；用网页状态里的阶段估计只做夹爪模式/力下限一致性约束，不改变模型输入
                ph_idx = int(np.argmax(state_raw[-1][30:41]))
                mode_logits = torch.full_like(unified_out["mode_logits"], -20.0)
                chosen = 0 if ph_idx in (0, 1, 2, 8, 9, 10) else (1 if ph_idx == 3 else 2)
                mode_logits[..., chosen] = 20.0
                unified_out["mode_logits"] = mode_logits
                if ph_idx in (4, 5, 6, 7):
                    unified_out["force"] = torch.clamp_min(unified_out["force"], 7.0)
            raw_g = unified_out["bbox"][0].float().cpu().numpy()
            raw_p = unified_out["bbox_place"][0].float().cpu().numpy()
            bbox_grasp = np.array([min(raw_g[0], raw_g[2]), min(raw_g[1], raw_g[3]),
                                   max(raw_g[0], raw_g[2]), max(raw_g[1], raw_g[3])], dtype=np.float32)
            bbox_place = np.array([min(raw_p[0], raw_p[2]), min(raw_p[1], raw_p[3]),
                                   max(raw_p[0], raw_p[2]), max(raw_p[1], raw_p[3])], dtype=np.float32)
            bbox = bbox_grasp.copy()
            safety = np.ones((12, 5), dtype=np.float32)  # 仅用于跳过旧门控计算，不返回
            done_prob = sigmoid(float(unified_out["done_logit"][0].float().cpu().item()))
        elif vstate.get("phase_split"):
            phase = str(payload.get("phase") or "grasp").lower()
            if phase not in ("grasp", "place"):
                phase = "grasp"
            m1_g = vstate.get("m1_grasp")
            m1_p = vstate.get("m1_place")
            if m1_g is None or m1_p is None:
                raise ValueError(f"phase model missing for version {version_id}")
            # 同时运行两个阶段模型：active 模型输出用于 safety/done/gate；
            # 两个模型的 bbox 都返回，前端同时展示 Model1A 抓取框 与 Model1B 放置框。
            out1_g = m1_g(video, instr, hist_t, mask_t)
            out1_p = m1_p(video, instr, hist_t, mask_t)
            out1 = out1_g if phase == "grasp" else out1_p

            def _norm_bbox(raw):
                raw = [float(v) for v in raw]
                return np.array([
                    min(raw[0], raw[2]), min(raw[1], raw[3]),
                    max(raw[0], raw[2]), max(raw[1], raw[3]),
                ], dtype=np.float32)

            bbox_grasp = _norm_bbox(out1_g["bbox"][0].float().cpu().numpy())
            bbox_place = _norm_bbox(out1_p["bbox"][0].float().cpu().numpy())
            safety = out1["safety"][0].float().cpu().numpy()
            bbox = bbox_grasp.copy() if phase == "grasp" else bbox_place.copy()
            done_prob = sigmoid(float(out1["done_logit"][0].float().cpu().item()))
        else:
            out1 = vstate["m1"](video, instr, hist_t, mask_t)
            safety = out1["safety"][0].float().cpu().numpy()          # [12,5]
            bbox_raw = out1["bbox"][0].float().cpu().numpy()          # [4]
            # 归一化输出可能 x1>x2 / y1>y2，统一整理成合法 xyxy
            bbox = np.array([
                min(bbox_raw[0], bbox_raw[2]), min(bbox_raw[1], bbox_raw[3]),
                max(bbox_raw[0], bbox_raw[2]), max(bbox_raw[1], bbox_raw[3]),
            ], dtype=np.float32)
            if "bbox_place" in out1:
                bp_raw = out1["bbox_place"][0].float().cpu().numpy()
                bbox_place = np.array([
                    min(bp_raw[0], bp_raw[2]), min(bp_raw[1], bp_raw[3]),
                    max(bp_raw[0], bp_raw[2]), max(bp_raw[1], bp_raw[3]),
                ], dtype=np.float32)
                if bbox_grasp is None and vstate.get("two_box", False):
                    bbox_grasp = bbox.copy()
            done_prob = sigmoid(float(out1["done_logit"][0].float().cpu().item()))

        # 门控：任一执行器列均值 < 0.95 → 调用模型 2
        col_means = safety.mean(axis=0)                           # [5]
        low_acts = [j for j in range(5) if float(col_means[j]) < GATE_THRESHOLD]
        gate_called = len(low_acts) > 0
        force_m2 = bool(payload.get("force_model2", False))
        model2_called = gate_called or force_m2
        if unified_flag:
            gate_called = True
            model2_called = True
            force_m2 = False
            low_acts = []
            col_means = np.zeros(5, dtype=np.float32)
            safety = None

        action = None
        chunk = None
        if model2_called:
            if unified_flag:
                out2 = unified_out
            else:
                state_raw = np.asarray(payload["state_hist"], dtype=np.float32)
                if state_raw.shape != (12, 43):
                    raise ValueError(f"state_hist shape {state_raw.shape} != (12,43)")
                state_indices_v = vstate.get("state_indices")
                if state_indices_v:
                    idx = np.asarray(state_indices_v, dtype=np.int64)
                    state_norm = np.clip((state_raw[:, idx] - state_mean[idx]) / state_std[idx], -20.0, 20.0)
                else:
                    state_norm = (state_raw - state_mean) / state_std
                    state_norm = np.clip(state_norm, -20.0, 20.0)
                st_t = torch.from_numpy(state_norm).float().unsqueeze(0).to(device)
                sf_t = torch.from_numpy(safety).float().unsqueeze(0).to(device)
                if vstate.get("two_box", False):
                    if bbox_place is None:
                        raise ValueError(f"two_box version {version_id} missing bbox_place")
                    bbox_in = np.concatenate([bbox.astype(np.float32), bbox_place.astype(np.float32)], axis=0)
                else:
                    bbox_in = bbox
                bb_t = torch.from_numpy(bbox_in).float().unsqueeze(0).to(device)
                goal_feat = None
                goal_dim_v = int(vstate.get("goal_dim", 0))
                use_servo = bool(vstate.get("use_servo", False))
                if (goal_dim_v > 0 or use_servo) and bbox_place is not None:
                    goal_feat = goal_feature_from_bbox_place(bbox_place, state_raw[-1])
                if use_servo:
                    if bbox_place is None:
                        raise ValueError(f"servo version {version_id} missing bbox_place")
                    phase_idx_v = int(np.argmax(state_raw[-1][30:41]))
                    goal_t = torch.from_numpy(goal_feat).float().unsqueeze(0).to(device)
                    phase_t = torch.tensor([phase_idx_v], dtype=torch.long, device=device)
                    out2 = vstate["m2"](st_t, sf_t, bb_t, goal_t, phase_t)
                elif vstate.get("sensor_branch", False):
                    phase_idx_v = int(np.argmax(state_raw[-1][30:41]))
                    phase_t = torch.tensor([phase_idx_v], dtype=torch.long, device=device)
                    out2 = vstate["m2"](st_t, sf_t, bb_t, phase_t)
                else:
                    out2 = vstate["m2"](st_t, sf_t, bb_t)
            horizon = int(out2["dq"].shape[1])
            dq_all = out2["dq"][0].float().cpu().numpy() * action_std[0:4] + action_mean[0:4]  # [H,4]
            dgap_all = out2["dgap"][0, :, 0].float().cpu().numpy() * action_std[7] + action_mean[7]  # [H]
            force_all = out2["force"][0, :, 0].float().cpu().numpy()  # [H] N
            probs_all = torch.softmax(out2["mode_logits"][0].float(), dim=-1).cpu().numpy()  # [H,3]
            chunk = []
            for k in range(horizon):
                mode_idx = int(np.argmax(probs_all[k]))
                mode_oh = [0.0, 0.0, 0.0]
                mode_oh[mode_idx] = 1.0
                chunk.append({
                    "dq": [float(v) for v in dq_all[k]],
                    "mode_idx": mode_idx,
                    "mode_probs": [float(v) for v in probs_all[k]],
                    "mode_oh": mode_oh,
                    "dgap": float(dgap_all[k]),
                    "f_target": float(force_all[k]),
                    "action9": [float(v) for v in dq_all[k]] + mode_oh + [float(dgap_all[k]), float(force_all[k])],
                })
            action = chunk[0]

    action_slot = action["action9"] if action is not None else [0.0] * 9
    return {
        "ok": True,
        "version": version_id,
        "phase_split": bool(vstate.get("phase_split", False)),
        "two_box": bool(vstate.get("two_box", False)),
        "phase": phase,
        "num_views": num_views,
        "input_size": input_size,
        "l_max": l_max,
        "instruction_id": instr_id,
        "unified": bool(unified_flag),
        **({
            "safety": [[round(float(v), 5) for v in row] for row in safety],
            "act_means": [round(float(v), 5) for v in col_means],
            "gate_threshold": GATE_THRESHOLD,
            "gate_called": bool(gate_called),
            "model2_called": bool(model2_called),
            "model2_forced": bool(force_m2 and not gate_called),
            "low_actuators": low_acts,
        } if not unified_flag else {}),
        "bbox": [round(float(v), 5) for v in bbox],
        "bbox_grasp": ([round(float(v), 5) for v in bbox_grasp] if bbox_grasp is not None else None),
        "bbox_place": ([round(float(v), 5) for v in bbox_place] if bbox_place is not None else None),
        **({"goal": [round(float(v), 5) for v in goal_feat]} if goal_feat is not None else {}),
        "done_prob": round(done_prob, 5),
        "action": action,
        "chunk": chunk,
        "action_slot": [round(float(v), 6) for v in action_slot],
        "infer_ms": round((time.time() - t0) * 1000.0, 1),
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "RobotPolicyTest/1.0"

    def log_message(self, fmt, *args):
        # 简化日志
        if self.path.startswith("/api/step"):
            return
        super().log_message(fmt, *args)

    def _send_json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()

    def do_GET(self):
        path = unquote(self.path.split("?", 1)[0])
        if path == "/api/info":
            dev = MODEL["device"]
            vers = MODEL["versions"]
            default_id = MODEL.get("default_version")
            if default_id not in vers:
                default_id = next(iter(vers), None)
            default_v = vers.get(default_id) if default_id is not None else None
            versions_payload = []
            for vid, st in vers.items():
                versions_payload.append({
                    "id": vid,
                    "label": st["label"],
                    "short_label": st["short_label"],
                    "description": st["description"],
                    "dataset_dir": st["dataset_dir"],
                    "supports_manual_layout": st["supports_manual_layout"],
                    "supports_initial_state": st.get("supports_initial_state", False),
                    "initial_state": st.get("initial_state"),
                    "num_views": st.get("num_views", 1),
                    "input_size": st.get("input_size", 128),
                    "l_max": st.get("l_max", 96),
                    "action_horizon": st.get("action_horizon", 12),
                    "exec_horizon": st.get("exec_horizon", st.get("action_horizon", 12)),
                    "rolling_horizon": st.get("rolling_horizon", False),
                    "two_box": st.get("two_box", False),
                    "goal_dim": st.get("goal_dim", 0),
                    "use_servo": st.get("use_servo", False),
                    "pure": st.get("pure", False),
                    "unified": st.get("unified", False),
                    "no_action_hist": st.get("no_action_hist", False),
                    "max_steps": st.get("max_steps", 80),
                    "free_layout": st.get("free_layout", False),
                    "cameras": st.get("cameras"),
                    "camera_tracking": st.get("camera_tracking"),
                    "phase_split": st.get("phase_split", False),
                    "phase_models": st.get("phase_models"),
                    "phase_switch": st.get("phase_switch"),
                    "layout_ranges": st["layout_ranges"],
                    "model1_checkpoint": st["m1_path"],
                    "model2_checkpoint": st["m2_path"],
                    "model1_metrics": st["m1_metrics"],
                    "model2_metrics": st["m2_metrics"],
                    "instructions": st["instructions"],
                    "target_types": st["objects"]["target_types"],
                    "obstacle_types": st["objects"]["obstacle_types"],
                })
            self._send_json(200, {
                "ok": True,
                "device": str(dev),
                "gate_threshold": GATE_THRESHOLD,
                "default_version": default_id,
                "versions": versions_payload,
                "model1_checkpoint": default_v["m1_path"] if default_v else None,
                "model2_checkpoint": default_v["m2_path"] if default_v else None,
                "model1_metrics": default_v["m1_metrics"] if default_v else None,
                "model2_metrics": default_v["m2_metrics"] if default_v else None,
                "instructions": default_v["instructions"] if default_v else [],
                "target_types": default_v["objects"]["target_types"] if default_v else [],
                "obstacle_types": default_v["objects"]["obstacle_types"] if default_v else [],
            })
            return
        if path == "/":
            path = "/model-test.html"
        rel = path.lstrip("/")
        fp = (ROOT / rel).resolve()
        if not str(fp).startswith(str(ROOT.resolve())) or not fp.exists() or fp.is_dir():
            self.send_error(404, "Not Found")
            return
        ctype = mimetypes.guess_type(str(fp))[0] or "application/octet-stream"
        if fp.suffix == ".js":
            ctype = "application/javascript; charset=utf-8"
        elif fp.suffix in (".html", ".htm"):
            ctype = "text/html; charset=utf-8"
        elif fp.suffix == ".css":
            ctype = "text/css; charset=utf-8"
        data = fp.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        if path != "/api/step":
            self._send_json(404, {"ok": False, "error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
            res = run_step(payload)
            self._send_json(200, res)
        except Exception as e:
            import traceback
            traceback.print_exc()
            self._send_json(500, {"ok": False, "error": str(e)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--model1", default=None, help="可选：覆盖 v1 的模型1权重路径")
    ap.add_argument("--model2", default=None, help="可选：覆盖 v1 的模型2权重路径")
    args = ap.parse_args()
    torch.set_num_threads(min(8, torch.get_num_threads()))
    load_models(args)
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[server] listening on http://{args.host}:{args.port}/model-test.html")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[server] stopped")


if __name__ == "__main__":
    main()
