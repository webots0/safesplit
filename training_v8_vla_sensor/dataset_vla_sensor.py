"""v8_vla_dagger 数据集：真实帧 + 合成扰动状态/反事实抓取放置增强（与 v8_pure_base 思路一致）。

输入字段（训练/推理一致）：
  state_hist[12,43] + 模型1视觉 backbone 预测的 bbox_grasp[4]/bbox_place[4]
输出监督：
  action_target[2,9]（Δq4+mode3+Δgap+F_target）
真实帧：mode/gap/force 来自演示；phase1/2/6 的 Δq 用离线几何伺服标签。
合成增强仅用于 train split：
  - phase1/2：扰动 q/ee_2d，采样局部/真实物体位置，按相机几何重投影 bbox_grasp，
    重算几何抓取伺服 Δq 标签；
  - phase6：扰动 q/ee_2d，采样局部/真实放置区，重投影 bbox_place，
    重算几何搬运伺服 Δq 标签。
所有几何计算只在离线训练时使用；部署模型只吃原始输入。
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "training"), str(ROOT / "training_v8"), str(ROOT / "training_v8_2box"),
           str(ROOT / "training_v8_goal"), str(ROOT / "training_v8_pure"),
           str(ROOT / "training_v8_pure_base"), str(ROOT / "training_v8_vla"),
           str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from grasp_geometry import project_object_box, project_tool_pixel, valid_object_box, reachable_xy
from servo_grasp import fk_tool, servo_grasp_steps, PRE_GRASP_Y, GRASP_Y
from servo_goal import servo_transport_steps
from dataset_pure import project_place_box
from utils.common import resolve_path

# 22 维“真实机械臂可获取”状态索引（来自原始 43 维）：
# q[0:4], qd[4:8], tau[8:12], gap[20], gapVel[21], mode[22:25], F[25:27], contact[29], ee_2d[41:43]
STATE_INDICES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 20, 21, 22, 23, 24, 25, 26, 29, 41, 42]


class VLAAugDataset(Dataset):
    def __init__(self, data_dir, subset_file, split, state_mean, state_std, action_mean, action_std,
                 labels_dir="dataset_v9_phase", feature_cache=None, horizon=2, seed=42,
                 max_step_above=0.06, max_step_descend=0.035, max_step_transport=0.04,
                 gain_grasp=0.75, synth_grasp=0, synth_transport=0, state_indices=None):
        self.data_dir = resolve_path(data_dir)
        self.labels_dir = resolve_path(labels_dir)
        with open(resolve_path(subset_file), "r", encoding="utf-8") as f:
            sub = json.load(f)
        eps = list(sub.get(split, []))
        self.sm = np.asarray(state_mean, dtype=np.float32)
        self.ss = np.maximum(np.asarray(state_std, dtype=np.float32), 1e-6)
        self.am = np.asarray(action_mean, dtype=np.float32)
        self.asd = np.maximum(np.asarray(action_std, dtype=np.float32), 1e-6)
        self.horizon = int(horizon)
        self.cache = feature_cache or {}
        self.rng = np.random.RandomState(seed + (0 if split == "train" else 100))
        self.max_step_above = float(max_step_above)
        self.max_step_descend = float(max_step_descend)
        self.max_step_transport = float(max_step_transport)
        self.gain_grasp = float(gain_grasp)
        self.synth_grasp = int(synth_grasp)
        self.synth_transport = int(synth_transport)
        self.state_indices = list(state_indices) if state_indices is not None else list(STATE_INDICES)

        obj_cands, place_cands = [], []
        if split == "train":
            for ep in eps:
                mp = self.data_dir / "episodes" / ep / "meta.json"
                if not mp.exists():
                    continue
                meta = json.loads(mp.read_text(encoding="utf-8"))
                obj_def = meta.get("target_object") or {}
                obj_pos = (meta.get("randomization") or {}).get("object_pos") or obj_def.get("pos")
                if obj_pos is not None:
                    obj_cands.append((float(obj_pos[0]), float(obj_pos[2]), obj_def))
                pz = meta.get("place_zone") or {}
                if "x" in pz and "z" in pz:
                    place_cands.append((float(pz["x"]), float(pz["z"])))
        self.obj_cands = obj_cands
        self.place_cands = place_cands

        self.data = []
        phase_counts = {}
        n_real = 0
        for ep in eps:
            dec = json.loads((self.data_dir / "episodes" / ep / "decisions.json").read_text(encoding="utf-8"))
            arr = dec["arrays"]
            meta = json.loads((self.data_dir / "episodes" / ep / "meta.json").read_text(encoding="utf-8"))
            instr_id = int(dec.get("instruction_id", 0))
            ts = int(dec["timeline"]["task_start_frame"])
            n = len(arr["times"])
            rand = meta.get("randomization") or {}
            obj_pos = rand.get("object_pos") or (meta.get("target_object") or {}).get("pos") or [0.0, 0.0, 0.0]
            obj_x, obj_z = float(obj_pos[0]), float(obj_pos[2])
            obj_def = meta.get("target_object") or {}
            pz = meta.get("place_zone") or {}
            place_x, place_z = float(pz.get("x", 0.0)), float(pz.get("z", 0.0))
            for f in range(ts, n):
                mask_h = np.asarray(arr["action_target_mask"][f][:self.horizon], dtype=np.float32)
                if not any(mask_h):
                    continue
                feat = self.cache.get(f"{ep}:{f}")
                if feat is None:
                    continue
                raw = np.asarray(arr["states"][f], dtype=np.float32)
                phase = int(np.argmax(raw[30:41]))
                phase_counts[phase] = phase_counts.get(phase, 0) + 1
                idxs = [max(0, min(n - 1, f - 11 + k)) for k in range(12)]
                state = np.stack([arr["states"][i] for i in idxs], axis=0).astype(np.float32)
                state = np.clip((state - self.sm) / self.ss, -20.0, 20.0)
                state = state[:, self.state_indices].copy()
                bbox = np.asarray(feat["bbox"], dtype=np.float32).copy()
                bbox_place = np.asarray(feat["bbox_place"], dtype=np.float32).copy()
                target = np.asarray(arr["action_target"][f][:self.horizon], dtype=np.float32).copy()
                q_raw = raw[:4]
                if phase in (1, 2):
                    ty = PRE_GRASP_Y if phase == 1 else GRASP_Y
                    ms = self.max_step_above if phase == 1 else self.max_step_descend
                    dq_ref = np.asarray(servo_grasp_steps(q_raw, obj_x, obj_z, ty, self.horizon,
                                                          max_step=ms, gain=self.gain_grasp), dtype=np.float32)
                    he = min(self.horizon, target.shape[0], len(dq_ref))
                    target[:he, 0:4] = dq_ref[:he]
                elif phase == 6:
                    dq_ref = np.asarray(servo_transport_steps(q_raw, place_x, place_z, self.horizon,
                                                              self.max_step_transport), dtype=np.float32)
                    he = min(self.horizon, target.shape[0], len(dq_ref))
                    target[:he, 0:4] = dq_ref[:he]
                self.data.append((state.astype(np.float32), bbox, bbox_place,
                                  target.astype(np.float32), mask_h.copy(), phase, instr_id))
                n_real += 1

                if split != "train":
                    continue
                if phase in (1, 2) and self.synth_grasp > 0:
                    for _ in range(self.synth_grasp):
                        qd = np.asarray(q_raw, dtype=np.float32).copy()
                        qd[0] += float(self.rng.uniform(-0.35, 0.35))
                        qd[1] += float(self.rng.uniform(-0.12, 0.12))
                        qd[2] += float(self.rng.uniform(-0.12, 0.12))
                        qd[3] = -math.pi * 0.5 - (qd[1] + qd[2])
                        tx, ty, tz = fk_tool(qd)
                        if not (-0.02 <= ty <= 0.55):
                            continue
                        pix = project_tool_pixel(qd, float(qd[0]))
                        if pix is None or not (0.02 <= pix[0] <= 0.98 and 0.02 <= pix[1] <= 0.98):
                            continue
                        chosen = None
                        for _try in range(8):
                            if (not self.obj_cands) or float(self.rng.rand()) < 0.6:
                                ang = float(self.rng.uniform(0.0, 2.0 * math.pi))
                                rad = float(self.rng.uniform(0.01, 0.20))
                                cx = tx + rad * math.cos(ang)
                                cz = tz + rad * math.sin(ang)
                                cdef = obj_def
                            else:
                                cx, cz, cdef = self.obj_cands[int(self.rng.randint(0, len(self.obj_cands)))]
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
                        qn = np.clip((qd - self.sm[:4]) / self.ss[:4], -20.0, 20.0)
                        st2[:, 0:4] = qn
                        ee2 = np.array(pix, dtype=np.float32)
                        ee2n = np.clip((ee2 - self.sm[41:43]) / self.ss[41:43], -20.0, 20.0)
                        st2[:, 20:22] = ee2n
                        ty = PRE_GRASP_Y if phase == 1 else GRASP_Y
                        ms = self.max_step_above if phase == 1 else self.max_step_descend
                        dq2 = np.asarray(servo_grasp_steps(qd, cx, cz, ty, self.horizon,
                                                           max_step=ms, gain=self.gain_grasp), dtype=np.float32)
                        tg2 = target.copy()
                        he2 = min(self.horizon, target.shape[0], len(dq2))
                        tg2[:he2, 0:4] = dq2[:he2]
                        bb2 = np.concatenate([nb, bbox_place], axis=0)
                        self.data.append((st2.astype(np.float32), bb2[:4], bb2[4:],
                                          tg2.astype(np.float32), mask_h.copy(), phase, instr_id))
                elif phase == 6 and self.synth_transport > 0:
                    for _ in range(self.synth_transport):
                        qd = np.asarray(q_raw, dtype=np.float32).copy()
                        qd[0] += float(self.rng.uniform(-0.30, 0.30))
                        qd[1] += float(self.rng.uniform(-0.08, 0.08))
                        qd[2] += float(self.rng.uniform(-0.08, 0.08))
                        qd[3] = -math.pi * 0.5 - (qd[1] + qd[2])
                        tx, ty, tz = fk_tool(qd)
                        if not (-0.02 <= ty <= 0.55):
                            continue
                        pix = project_tool_pixel(qd, float(qd[0]))
                        if pix is None or not (0.02 <= pix[0] <= 0.98 and 0.02 <= pix[1] <= 0.98):
                            continue
                        chosen = None
                        for _try in range(8):
                            if (not self.place_cands) or float(self.rng.rand()) < 0.6:
                                ang = float(self.rng.uniform(0.0, 2.0 * math.pi))
                                rad = float(self.rng.uniform(0.01, 0.20))
                                px = tx + rad * math.cos(ang)
                                pz_ = tz + rad * math.sin(ang)
                            else:
                                px, pz_ = self.place_cands[int(self.rng.randint(0, len(self.place_cands)))]
                            if not reachable_xy(px, pz_):
                                continue
                            nb = project_place_box(px, pz_, float(qd[0]))
                            if nb[0] >= 0.02 and nb[1] >= 0.02 and nb[2] <= 0.98 and nb[3] <= 0.98 and (nb[2] - nb[0]) > 0.02:
                                chosen = (px, pz_, nb)
                                break
                        if chosen is None:
                            continue
                        px, pz_, nb = chosen
                        st2 = state.copy()
                        qn = np.clip((qd - self.sm[:4]) / self.ss[:4], -20.0, 20.0)
                        st2[:, 0:4] = qn
                        ee2 = np.array(pix, dtype=np.float32)
                        ee2n = np.clip((ee2 - self.sm[41:43]) / self.ss[41:43], -20.0, 20.0)
                        st2[:, 20:22] = ee2n
                        dq2 = np.asarray(servo_transport_steps(qd, px, pz_, self.horizon,
                                                               self.max_step_transport), dtype=np.float32)
                        tg2 = target.copy()
                        he2 = min(self.horizon, target.shape[0], len(dq2))
                        tg2[:he2, 0:4] = dq2[:he2]
                        self.data.append((st2.astype(np.float32), bbox.copy(), np.asarray(nb, dtype=np.float32),
                                          tg2.astype(np.float32), mask_h.copy(), phase, instr_id))
        print(f"[vla-aug-ds] split={split} real={n_real} total={len(self.data)} state_dim={len(self.state_indices)} phases={dict(sorted(phase_counts.items()))}", flush=True)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        state, bbox, bbox_place, target, mask, phase, instr_id = self.data[idx]
        return {
            "state_hist": torch.from_numpy(state),
            "bbox": torch.from_numpy(np.asarray(bbox, dtype=np.float32)),
            "bbox_place": torch.from_numpy(np.asarray(bbox_place, dtype=np.float32)),
            "action_target": torch.from_numpy(np.asarray(target, dtype=np.float32)),
            "action_target_mask": torch.from_numpy(np.asarray(mask, dtype=np.float32)),
            "phase": torch.tensor(int(phase), dtype=torch.long),
            "instruction_id": torch.tensor(int(instr_id), dtype=torch.long),
        }
