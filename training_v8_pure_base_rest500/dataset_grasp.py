"""v8_pure_base 抓取阶段（MOVE_ABOVE=1 / DESCEND=2）数据集。

真实输入保持原始格式：state_hist[12,43] + bbox[8]（抓取框4 + 放置框4）。
监督：
  - 真实演示帧：使用数据集演示动作的 mode/gap/force 标签，Δq 前 horizon 步替换为
    离线几何伺服参考（朝物体上方 preGraspY 或 graspY 运动）；
  - 反事实增强：随机替换目标物体位置并按当前相机偏航重投影 bbox_grasp；
  - 合成运动学自洽样本：扰动当前 q/ee_2d，采样近目标/其他物体位置，重投影
    bbox_grasp 与工具像素并重算几何伺服标签。
所有几何计算仅在离线训练/评估时使用；部署时模型只消费原始 state_hist 与 bbox。
"""
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from grasp_geometry import (
    project_object_box,
    project_tool_pixel,
    valid_object_box,
    reachable_xy,
)
from servo_grasp import fk_tool, servo_grasp_steps, PRE_GRASP_Y, GRASP_Y
from utils.common import resolve_path


class GraspDemoDataset(Dataset):
    def __init__(self, data_dir, subset_file, split, state_mean, state_std, action_mean, action_std,
                 labels_dir="dataset_v9_phase",
                 bbox_pred_cache=None, mix_prob=0.0, horizon=2, seed=42, noise_bbox=0.0,
                 aug_prob=0.0, synth_per_sample=0.0, max_step_above=0.06, max_step_descend=0.035,
                 gain=0.75, phases=(1, 2)):
        self.data_dir = resolve_path(data_dir)
        self.labels_dir = resolve_path(labels_dir)
        with open(resolve_path(subset_file), "r", encoding="utf-8") as f:
            sub = json.load(f)
        eps = list(sub.get(split, []))
        self.state_mean = np.asarray(state_mean, dtype=np.float32)
        self.state_std = np.maximum(np.asarray(state_std, dtype=np.float32), 1e-6)
        self.action_mean = np.asarray(action_mean, dtype=np.float32)
        self.action_std = np.maximum(np.asarray(action_std, dtype=np.float32), 1e-6)
        self.horizon = int(horizon)
        self.pred_cache = bbox_pred_cache or {}
        self.mix_prob = float(mix_prob)
        self.rng = np.random.RandomState(seed + (0 if split == "train" else 100))
        self.noise_bbox = float(noise_bbox)
        self.aug_prob = float(aug_prob)
        self.synth_per_sample = int(synth_per_sample)
        self.max_step_above = float(max_step_above)
        self.max_step_descend = float(max_step_descend)
        self.gain = float(gain)
        self.phases = tuple(int(p) for p in phases)

        # 训练集真实物体位置/类型候选（仅用于离线反事实/合成增强）
        self.object_candidates = []
        if split == "train":
            for ep in eps:
                mp = self.data_dir / "episodes" / ep / "meta.json"
                if not mp.exists():
                    continue
                meta = json.loads(mp.read_text(encoding="utf-8"))
                obj_def = meta.get("target_object") or {}
                obj_pos = (meta.get("randomization") or {}).get("object_pos") or obj_def.get("pos")
                if obj_pos is None:
                    continue
                self.object_candidates.append((float(obj_pos[0]), float(obj_pos[2]), obj_def))

        self.data = []
        n_all = 0
        for ep in eps:
            dec_path = self.data_dir / "episodes" / ep / "decisions.json"
            dec = json.loads(dec_path.read_text(encoding="utf-8"))
            arr = dec["arrays"]
            lab_path = self.labels_dir / "episodes" / ep / "labels.json"
            la = json.loads(lab_path.read_text(encoding="utf-8"))["arrays"]
            meta = json.loads((self.data_dir / "episodes" / ep / "meta.json").read_text(encoding="utf-8"))
            obj_def = meta.get("target_object") or {}
            obj_pos = (meta.get("randomization") or {}).get("object_pos") or obj_def.get("pos")
            if obj_pos is None:
                obj_pos = [0.0, 0.0, 0.0]
            obj_x0, obj_z0 = float(obj_pos[0]), float(obj_pos[2])
            ts = int(dec["timeline"]["task_start_frame"])
            n = len(arr["times"])
            n_all += n - ts
            for f in range(ts, n):
                raw = np.asarray(arr["states"][f], dtype=np.float32)
                phase = int(np.argmax(raw[30:41]))
                if phase not in self.phases:
                    continue
                mask_h = np.asarray(arr["action_target_mask"][f][:self.horizon], dtype=np.float32)
                if not any(mask_h):
                    continue
                idxs = [max(0, min(n - 1, f - 11 + k)) for k in range(12)]
                state = np.stack([arr["states"][i] for i in idxs], axis=0).astype(np.float32)
                state = np.clip((state - self.state_mean) / self.state_std, -20.0, 20.0)
                bbox = np.concatenate([
                    np.asarray(la["bbox_grasp"][f], dtype=np.float32),
                    np.asarray(la["bbox_place"][f], dtype=np.float32),
                ], axis=0)
                safety = np.asarray(arr["safety_target"][f], dtype=np.float32).copy()
                if self.pred_cache and self.mix_prob > 0:
                    pred = self.pred_cache.get(f"{ep}:{f}")
                    if pred is not None and float(self.rng.rand()) < self.mix_prob:
                        if "safety" in pred:
                            safety = _to_np(pred["safety"], np.float32)
                        if "bbox" in pred and _len_bbox(pred["bbox"]) == 8:
                            bbox = _to_np(pred["bbox"], np.float32)
                        else:
                            bbox = np.concatenate([
                                _to_np(pred["bbox_grasp"], np.float32),
                                _to_np(pred["bbox_place"], np.float32),
                            ], axis=0)
                if bbox.shape[0] != 8:
                    continue
                target_y = PRE_GRASP_Y if phase == 1 else GRASP_Y
                obj_x, obj_z = obj_x0, obj_z0

                # 反事实：把当前状态配到另一个真实物体位置，重投影抓取框
                if split == "train" and self.aug_prob > 0 and self.object_candidates and float(self.rng.rand()) < self.aug_prob:
                    for _ in range(10):
                        cx, cz, cdef = self.object_candidates[int(self.rng.randint(0, len(self.object_candidates)))]
                        nb = project_object_box(cx, cz, cdef, float(raw[0]))
                        if valid_object_box(nb):
                            bbox = bbox.copy()
                            bbox[0:4] = nb
                            obj_x, obj_z = cx, cz
                            break

                if self.noise_bbox > 0:
                    bbox = np.clip(bbox + self.rng.normal(0, self.noise_bbox, size=bbox.shape).astype(np.float32), 0.0, 1.0)

                q_raw = raw[:4]
                max_step = self.max_step_above if phase == 1 else self.max_step_descend
                dq_ref = np.asarray(servo_grasp_steps(q_raw, obj_x, obj_z, target_y, self.horizon,
                                                      max_step=max_step, gain=self.gain), dtype=np.float32)
                target = np.asarray(arr["action_target"][f][:self.horizon], dtype=np.float32).copy()
                he = min(self.horizon, target.shape[0], len(dq_ref))
                target[:he, 0:4] = dq_ref[:he]
                self.data.append((state.astype(np.float32), bbox.astype(np.float32), safety.astype(np.float32),
                                  target, mask_h.copy()))

                # 合成运动学自洽样本
                if split == "train" and self.synth_per_sample > 0:
                    for _ in range(self.synth_per_sample):
                        qd = np.asarray(q_raw, dtype=np.float32).copy()
                        qd[0] += float(self.rng.uniform(-0.35, 0.35))
                        qd[1] += float(self.rng.uniform(-0.12, 0.12))
                        qd[2] += float(self.rng.uniform(-0.12, 0.12))
                        qd[3] = -math.pi * 0.5 - (qd[1] + qd[2])
                        tx, ty, tz = fk_tool(qd)
                        if not (-0.02 <= ty <= 0.55):
                            continue
                        pix = project_tool_pixel(qd, float(qd[0]))
                        if pix is None:
                            continue
                        u, v = float(pix[0]), float(pix[1])
                        if not (0.02 <= u <= 0.98 and 0.02 <= v <= 0.98):
                            continue
                        chosen = None
                        for _try in range(8):
                            if (not self.object_candidates) or float(self.rng.rand()) < 0.6:
                                ang = float(self.rng.uniform(0.0, 2.0 * math.pi))
                                rad = float(self.rng.uniform(0.01, 0.20))
                                cx = tx + rad * math.cos(ang)
                                cz = tz + rad * math.sin(ang)
                                cdef = obj_def
                            else:
                                cx, cz, cdef = self.object_candidates[int(self.rng.randint(0, len(self.object_candidates)))]
                            if not reachable_xy(cx, cz):
                                continue
                            nb = project_object_box(cx, cz, cdef, float(qd[0]))
                            if valid_object_box(nb):
                                chosen = (cx, cz, nb)
                                break
                        if chosen is None:
                            continue
                        cx, cz, nb = chosen
                        st2 = state.copy()
                        qn = np.clip((qd - self.state_mean[:4]) / self.state_std[:4], -20.0, 20.0)
                        st2[-1, 0:4] = qn.astype(np.float32)
                        ee2 = np.array([u, v], dtype=np.float32)
                        ee2n = np.clip((ee2 - self.state_mean[41:43]) / self.state_std[41:43], -20.0, 20.0)
                        st2[-1, 41:43] = ee2n.astype(np.float32)
                        bb2 = bbox.copy()
                        bb2[0:4] = nb
                        dq2 = np.asarray(servo_grasp_steps(qd, cx, cz, target_y, self.horizon,
                                                           max_step=max_step, gain=self.gain), dtype=np.float32)
                        tg2 = target.copy()
                        he2 = min(self.horizon, target.shape[0], len(dq2))
                        tg2[:he2, 0:4] = dq2[:he2]
                        self.data.append((st2.astype(np.float32), bb2.astype(np.float32), safety.astype(np.float32),
                                          tg2, mask_h.copy()))
        print(f"[grasp-ds] split={split} all_task_frames={n_all} grasp_samples={len(self.data)}", flush=True)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        state, bbox, safety, target, mask = self.data[idx]
        return {
            "state_hist": torch.from_numpy(state),
            "safety_matrix": torch.from_numpy(safety),
            "bbox": torch.from_numpy(bbox),
            "action_target": torch.from_numpy(np.asarray(target, dtype=np.float32)),
            "action_target_mask": torch.from_numpy(np.asarray(mask, dtype=np.float32)),
        }


def _to_np(v, dtype=np.float32):
    if torch.is_tensor(v):
        return v.detach().cpu().numpy().astype(dtype)
    return np.asarray(v, dtype=dtype)


def _len_bbox(v):
    if torch.is_tensor(v):
        return int(v.numel())
    return int(np.asarray(v).size)
