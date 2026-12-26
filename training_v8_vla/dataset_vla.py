"""统一 VLA 数据集：真实帧状态/动作 + 冻结视觉语言 backbone 缓存特征。

与当前 v8_pure_base 使用同一数据划分（dataset_v8 500 子集 400/50/50），
动作监督：
  - phase=1/2：离线几何伺服参考（抓取接近/下降，仅训练标签）；
  - phase=6：离线几何伺服搬运参考；
  - 其余 phase：数据集真实演示动作；
  - mode/gap/force 均来自演示动作目标。
部署时模型只接收 video+instruction+action_hist+state_hist，不使用任何坐标/IK。
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "training"), str(ROOT / "training_v8"), str(ROOT / "training_v8_2box"),
           str(ROOT / "training_v8_goal"), str(ROOT / "training_v8_pure_base"),
           str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from servo_goal import servo_transport_steps
from servo_grasp import servo_grasp_steps, PRE_GRASP_Y, GRASP_Y
from utils.common import resolve_path


class VLAFrameDataset(Dataset):
    def __init__(self, data_dir, subset_file, split, state_mean, state_std, action_mean, action_std,
                 labels_dir="dataset_v9_phase", feature_cache=None, horizon=2, seed=42,
                 max_step_above=0.06, max_step_descend=0.035, max_step_transport=0.04,
                 gain_grasp=0.75, include_safety=False):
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
        self.feature_cache = feature_cache or {}
        self.max_step_above = float(max_step_above)
        self.max_step_descend = float(max_step_descend)
        self.max_step_transport = float(max_step_transport)
        self.gain_grasp = float(gain_grasp)
        self.include_safety = bool(include_safety)
        self.data = []
        n_all = 0
        phase_counts = {}
        for ep in eps:
            dec = json.loads((self.data_dir / "episodes" / ep / "decisions.json").read_text(encoding="utf-8"))
            arr = dec["arrays"]
            la = json.loads((self.labels_dir / "episodes" / ep / "labels.json").read_text(encoding="utf-8"))["arrays"]
            meta = json.loads((self.data_dir / "episodes" / ep / "meta.json").read_text(encoding="utf-8"))
            instr_id = int(dec.get("instruction_id", 0))
            ts = int(dec["timeline"]["task_start_frame"])
            n = len(arr["times"])
            n_all += n - ts
            rand = meta.get("randomization") or {}
            obj_pos = rand.get("object_pos") or (meta.get("target_object") or {}).get("pos")
            if obj_pos is None:
                obj_pos = [0.0, 0.0, 0.0]
            obj_x, obj_z = float(obj_pos[0]), float(obj_pos[2])
            pz = meta.get("place_zone") or {}
            place_x = float(pz.get("x", 0.0)); place_z = float(pz.get("z", 0.0))
            for f in range(ts, n):
                mask_h = np.asarray(arr["action_target_mask"][f][:self.horizon], dtype=np.float32)
                if not any(mask_h):
                    continue
                key = f"{ep}:{f}"
                feat = self.feature_cache.get(key)
                if feat is None:
                    continue
                raw = np.asarray(arr["states"][f], dtype=np.float32)
                phase = int(np.argmax(raw[30:41]))
                phase_counts[phase] = phase_counts.get(phase, 0) + 1
                idxs = [max(0, min(n - 1, f - 11 + k)) for k in range(12)]
                state = np.stack([arr["states"][i] for i in idxs], axis=0).astype(np.float32)
                state = np.clip((state - self.state_mean) / self.state_std, -20.0, 20.0)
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
                vt = feat["video_tokens"].float()
                z = feat["z"].float()
                bbox = feat["bbox"].float()
                bbox_place = feat["bbox_place"].float()
                done = feat["done_logit"].float().reshape(())
                row = {
                    "state_hist": state.astype(np.float32),
                    "video_tokens": vt.numpy().astype(np.float32),
                    "z": z.numpy().astype(np.float32),
                    "bbox": bbox.numpy().astype(np.float32),
                    "bbox_place": bbox_place.numpy().astype(np.float32),
                    "done_logit": np.asarray(done.item(), dtype=np.float32),
                    "action_target": target.astype(np.float32),
                    "action_target_mask": mask_h.astype(np.float32),
                    "phase": np.asarray(phase, dtype=np.int64),
                    "instruction_id": np.asarray(instr_id, dtype=np.int64),
                }
                if self.include_safety and "safety" in feat:
                    row["safety"] = feat["safety"].float().numpy().astype(np.float32)
                self.data.append(row)
        print(f"[vla-ds] split={split} all_task_frames={n_all} samples={len(self.data)} phases={dict(sorted(phase_counts.items()))}", flush=True)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        d = self.data[idx]
        out = {
            "state_hist": torch.from_numpy(d["state_hist"]),
            "video_tokens": torch.from_numpy(d["video_tokens"]),
            "z": torch.from_numpy(d["z"]),
            "bbox": torch.from_numpy(d["bbox"]),
            "bbox_place": torch.from_numpy(d["bbox_place"]),
            "done_logit": torch.tensor(float(d["done_logit"]), dtype=torch.float32),
            "action_target": torch.from_numpy(d["action_target"]),
            "action_target_mask": torch.from_numpy(d["action_target_mask"]),
            "phase": torch.tensor(int(d["phase"]), dtype=torch.long),
            "instruction_id": torch.tensor(int(d["instruction_id"]), dtype=torch.long),
        }
        if "safety" in d:
            out["safety"] = torch.from_numpy(d["safety"])
        return out
