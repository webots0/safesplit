"""v8_pure 纯模型 2 数据集：原始输入 state[12,43]+safety[12,5]+bbox[8]；无 goal/坐标特征。

关键点：
1) 训练/推理一致屏蔽 qDes (state dims 16:20 -> 0)：它是脚本控制器的 IK 目标轨迹，
   teacher-forcing 时会让模型靠历史外推而忽略 bbox_place；
2) 反事实放置目标增强：对 TRANSPORT(phase=6) 训练帧，随机换成另一个训练 episode 的放置区，
   按当前相机偏航 q0 合成对应的 bbox_place（32 点圆环投影），并把动作监督前 horizon 步 Δq
   替换为朝该放置区水平移动的几何伺服参考（max_step=0.04m）。同一状态历史配不同放置框
   和不同动作标签，迫使模型必须从 bbox_place 读取目标方向（与抓取框一样）。
   该坐标仅用于离线生成训练标签，部署推理时服务端不计算任何坐标/IK。
"""
import json
import math
from pathlib import Path

import numpy as np
import torch

from dataset_2box import Model2Dataset2Box, get_phase_labels
from dataset_v8 import get_decisions
from servo_goal import servo_transport_steps
from utils.common import resolve_path
from mask_utils import mask_transport_state

CAM_POS = (-0.18, 2.05, 0.0)
CAM_FOV_DEG = 50.0
PLACE_Y = 0.0012
PLACE_RADIUS = 0.055
PLACE_SAMPLES = 32
_GOAL_F = 1.0 / math.tan(math.radians(CAM_FOV_DEG) * 0.5)


def project_place_box(px, pz, q0, radius=PLACE_RADIUS, n_samples=PLACE_SAMPLES):
    """把世界坐标放置区圆环按当前相机偏航 q0 投影为归一化 xyxy bbox。"""
    c, s = math.cos(q0), math.sin(q0)
    us, vs = [], []
    for k in range(n_samples):
        a = 2.0 * math.pi * k / n_samples
        x = px + radius * math.cos(a)
        z = pz + radius * math.sin(a)
        rx = x - CAM_POS[0]
        ry = PLACE_Y - CAM_POS[1]
        rz = z - CAM_POS[2]
        vx = rx * c + rz * s
        vy = rx * s - rz * c
        depth = -ry
        ndcx = _GOAL_F * vx / depth
        ndcy = _GOAL_F * vy / depth
        us.append(0.5 + 0.5 * ndcx)
        vs.append(0.5 - 0.5 * ndcy)
    return np.array([min(us), min(vs), max(us), max(vs)], dtype=np.float32)


class Model2DatasetPure(Model2Dataset2Box):
    def __init__(self, aug_prob=0.6, horizon=2, max_step=0.04, qdes_dims=(16, 20), **kwargs):
        split = kwargs.get("split", "train")
        super().__init__(**kwargs)
        self.aug_prob = float(aug_prob)
        self.horizon = int(horizon)
        self.max_step = float(max_step)
        self.qdes_slice = qdes_dims
        # 候选放置区（来自 500 子集内 episode 的真实 place_zone，仅离线生成反事实标签）
        self.place_candidates = []
        subset_file = getattr(self, "subset_file", None)
        if subset_file:
            with open(subset_file, "r", encoding="utf-8") as f:
                sub = json.load(f)
            eps = list(sub.get("train", []))
        else:
            eps = list(self.episode_ids)
        for ep in eps:
            mp = self.data_dir / "episodes" / ep / "meta.json"
            if mp.exists():
                meta = json.loads(mp.read_text(encoding="utf-8"))
                pz = meta.get("place_zone")
                if pz is not None:
                    self.place_candidates.append((float(pz["x"]), float(pz["z"])))
        self._split_name = split
        print(f"[pure-ds] split={split} samples={len(self)} place_candidates={len(self.place_candidates)}", flush=True)

    def _sample_place_box(self, q0, raw_state):
        """随机选一个在画面内的候选放置区，返回 (px,pz,bbox_place[4])；失败返回 None。"""
        if not self.place_candidates:
            return None
        for _ in range(12):
            px, pz = self.place_candidates[int(self.rng.randint(0, len(self.place_candidates)))]
            box = project_place_box(px, pz, q0)
            if box[0] >= 0.02 and box[1] >= 0.02 and box[2] <= 0.98 and box[3] <= 0.98 and (box[2] - box[0]) > 0.02:
                return px, pz, box
        return None

    def __getitem__(self, idx):
        ep_id, f = self.items[idx]
        dec = get_decisions(self.data_dir, ep_id)
        arr = dec["arrays"]
        n = len(arr["times"])
        la = get_phase_labels(self.labels_dir, ep_id)["arrays"]

        raw_hist = np.stack([arr["states"][max(0, min(n - 1, i))] for i in (
            f - (self.num_frames - 1) + k for k in range(self.num_frames)
        )], axis=0).astype(np.float32)
        raw_last = raw_hist[-1]
        phase_idx = int(np.argmax(raw_last[30:41])) if np.any(raw_last[30:41] > 0.5) else -1
        state = (raw_hist - self.state_mean) / self.state_std
        state = np.clip(state, -20.0, 20.0)
        # TRANSPORT(phase=6) 屏蔽运动学历史/速度/qDes（与部署侧 mask_transport_state 一致），
        # 使搬运方向只能来自 bbox_place/当前位姿；其余阶段保持原状态以保留抓取等控制行为。
        if phase_idx == 6:
            state = mask_transport_state(state)

        safety = np.asarray(arr["safety_target"][f], dtype=np.float32).copy()
        bbox_g = np.asarray(la["bbox_grasp"][f], dtype=np.float32).copy()
        bbox_p = np.asarray(la["bbox_place"][f], dtype=np.float32).copy()
        bbox = np.concatenate([bbox_g, bbox_p], axis=0)

        if self.pred_cache and self.mix_prob > 0:
            key = f"{ep_id}:{f}"
            pred = self.pred_cache.get(key)
            if pred is not None and float(self.rng.rand()) < self.mix_prob:
                p_s = pred["safety"]
                safety = p_s.detach().cpu().numpy().astype(np.float32) if torch.is_tensor(p_s) else np.asarray(p_s, dtype=np.float32)
                if "bbox" in pred and ((torch.is_tensor(pred["bbox"]) and pred["bbox"].numel() == 8) or
                                       (not torch.is_tensor(pred["bbox"]) and len(pred["bbox"]) == 8)):
                    pb = pred["bbox"]
                    bbox = pb.detach().cpu().numpy().astype(np.float32) if torch.is_tensor(pb) else np.asarray(pb, dtype=np.float32)
                else:
                    p_g = pred["bbox_grasp"]; p_p = pred["bbox_place"]
                    p_g = p_g.detach().cpu().numpy().astype(np.float32) if torch.is_tensor(p_g) else np.asarray(p_g, dtype=np.float32)
                    p_p = p_p.detach().cpu().numpy().astype(np.float32) if torch.is_tensor(p_p) else np.asarray(p_p, dtype=np.float32)
                    bbox = np.concatenate([p_g, p_p], axis=0)

        action_target = np.asarray(arr["action_target"][f], dtype=np.float32).copy()
        action_mask = np.asarray(arr["action_target_mask"][f], dtype=np.float32).copy()

        if self.augment and phase_idx == 6 and float(self.rng.rand()) < self.aug_prob:
            q0 = float(raw_last[0])
            sampled = self._sample_place_box(q0, raw_last)
            if sampled is not None:
                px, pz, new_box = sampled
                bbox = np.concatenate([bbox[:4], new_box], axis=0)
                dq_ref = np.asarray(servo_transport_steps(raw_last[:4], px, pz, self.horizon, self.max_step),
                                    dtype=np.float32)
                h_eff = min(self.horizon, action_target.shape[0], len(dq_ref))
                action_target[:h_eff, 0:4] = dq_ref[:h_eff]

        if self.augment:
            if self.noise_state > 0:
                state = state + self.rng.normal(0.0, self.noise_state, size=state.shape).astype(np.float32)
                if phase_idx == 6:
                    state = mask_transport_state(state)
            if self.noise_safety > 0:
                safety = safety + self.rng.normal(0.0, self.noise_safety, size=safety.shape).astype(np.float32)
                safety = np.clip(safety, -1.0, 1.0)
            if self.noise_bbox > 0:
                bbox = bbox + self.rng.normal(0.0, self.noise_bbox, size=bbox.shape).astype(np.float32)
                bbox = np.clip(bbox, 0.0, 1.0)

        return {
            "state_hist": torch.from_numpy(state),
            "safety_matrix": torch.from_numpy(safety),
            "bbox": torch.from_numpy(bbox),
            "action_target": torch.from_numpy(action_target),
            "action_target_mask": torch.from_numpy(action_mask),
            "meta": {"episode_id": ep_id, "frame_index": f},
        }
