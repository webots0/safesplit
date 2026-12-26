"""v9 阶段拆分数据集读取（dataset_v9_phase + 500 条子集 subset_500）。

- 训练数据：从 dataset_v8 的 1000 条中选择 500 条（training_v8_ft500/subset_500.json：
  train 400 / val 50 / test 50 = 80%/10%/10%），其余 500 条忽略。
- 帧图像与动作/状态/安全标签来自 dataset_v8（使用 training_v8/cache/frames_cam0_u8.npy 缓存）；
  阶段标签、bbox_place、grasp_done_now 来自 dataset_v9_phase/episodes/<ep>/labels.json。
- Model1A（phase='grasp'）：phase_a_train=1 的帧；bbox=bbox_grasp；done=grasp_done_now。
- Model1B（phase='place'）：phase_b_train=1 的帧；bbox=bbox_place；done=task_done_now。
- Model2 Phase 数据集：所有任务帧，bbox 按当前帧 phase_id 选 bbox_grasp / bbox_place，
  pred_cache 为对应阶段 Model1 预测的 safety+bbox。
"""
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from dataset_v8 import FrameStoreV8, get_decisions, make_loader
from utils.common import ROOT, resolve_path

_LABELS_CACHE = {}
_NORM_CACHE = {}


def _load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_phase_labels(phase_dir, ep_id):
    key = (str(phase_dir), ep_id)
    if key not in _LABELS_CACHE:
        _LABELS_CACHE[key] = _load_json(Path(phase_dir) / "episodes" / ep_id / "labels.json")
    return _LABELS_CACHE[key]


def load_subset_episodes(subset_file):
    sub = _load_json(resolve_path(subset_file))
    return {sp: list(sub.get(sp, [])) for sp in ("train", "val", "test")}, sub


class PhaseModel1Dataset(Dataset):
    """Model1A / Model1B 阶段样本数据集。"""

    def __init__(
        self, data_dir="dataset_v8", phase_dir="dataset_v9_phase", split="train",
        subset_file="training_v8_ft500/subset_500.json", phase="grasp",
        frame_filter="mask", phase_filter=None, num_frames=12, l_max=160,
        augment=False, seed=42, frame_stride=1, frame_cache_dir=None,
    ):
        self.data_dir = resolve_path(data_dir)
        self.phase_dir = resolve_path(phase_dir)
        self.split = split
        self.phase = phase
        self.frame_filter = frame_filter
        self.phase_filter = phase_filter
        self.num_frames = int(num_frames)
        self.l_max = int(l_max)
        self.augment = bool(augment)
        self.rng = np.random.RandomState(seed)
        self.frame_stride = max(1, int(frame_stride))
        eps, _ = load_subset_episodes(subset_file)
        self.episode_ids = list(eps.get(split, []))
        if not self.episode_ids:
            raise ValueError(f"subset split {split!r} has no episodes")
        self.subset_file = str(resolve_path(subset_file))

        norm_key = str(self.data_dir)
        if norm_key not in _NORM_CACHE:
            _NORM_CACHE[norm_key] = _load_json(self.data_dir / "metadata" / "normalization.json")
        norm = _NORM_CACHE[norm_key]
        self.state_mean = np.asarray(norm["state"]["mean"], dtype=np.float32)
        self.state_std = np.maximum(np.asarray(norm["state"]["std"], dtype=np.float32), 1e-6)
        self.action_abs_max = np.maximum(np.asarray(norm["action"]["abs_max"], dtype=np.float32), 1e-6)
        self.frame_store = FrameStoreV8(self.data_dir, cache_dir=frame_cache_dir)

        self.items = []
        for ep_id in self.episode_ids:
            dec = get_decisions(self.data_dir, ep_id)
            labels = get_phase_labels(self.phase_dir, ep_id)
            ts = int(dec["timeline"]["task_start_frame"])
            n = len(dec["arrays"]["times"])
            la = labels["arrays"]
            if frame_filter == "phase_id":
                sel = [f for f in range(ts, n, self.frame_stride) if int(la["phase_id"][f]) == int(phase_filter)]
            else:
                mask = la["phase_a_train"] if phase == "grasp" else la["phase_b_train"]
                sel = [f for f in range(ts, n, self.frame_stride) if mask[f]]
            for f in sel:
                self.items.append((ep_id, f))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        ep_id, f = self.items[idx]
        dec = get_decisions(self.data_dir, ep_id)
        arr = dec["arrays"]
        labels = get_phase_labels(self.phase_dir, ep_id)
        la = labels["arrays"]
        ts = int(dec["timeline"]["task_start_frame"])
        n = len(arr["times"])
        instr_id = int(dec["instruction_id"])

        # video window [12,3,128,128]
        idxs = [f - (self.num_frames - 1) + k for k in range(self.num_frames)]
        cam0 = np.stack([np.asarray(self.frame_store.get_view(ep_id, max(0, min(n - 1, i)), 0)) for i in idxs], axis=0)
        x = torch.from_numpy(cam0).permute(0, 3, 1, 2).float() / 255.0
        if self.augment:
            gain = 1.0 + float(self.rng.uniform(-0.10, 0.10))
            bias = float(self.rng.uniform(-0.04, 0.04))
            frame_gain = torch.from_numpy(
                self.rng.uniform(0.95, 1.05, size=(self.num_frames, 1, 1, 1)).astype(np.float32)
            )
            x = torch.clamp(x * gain + bias, 0.0, 1.0) * frame_gain
            x = torch.clamp(x, 0.0, 1.0)
        x = (x - 0.5) / 0.5

        # action history [160,9]
        hist = np.zeros((self.l_max, 9), dtype=np.float32)
        hmask = np.zeros((self.l_max,), dtype=np.float32)
        avail = f - ts
        if avail > 0:
            length = min(avail, self.l_max)
            start = f - length
            vals = np.asarray(arr["action_slot"][start:f], dtype=np.float32).copy()
            cont = [0, 1, 2, 3, 7, 8]
            vals[:, cont] /= self.action_abs_max[cont]
            hist[:length] = vals
            hmask[:length] = 1.0

        safety = np.asarray(arr["safety_target"][f], dtype=np.float32)
        smask = np.asarray(arr["safety_mask"][f], dtype=np.float32)

        # phase-specific bbox / done
        if self.phase == "grasp":
            bbox = np.asarray(la["bbox_grasp"][f], dtype=np.float32)
            bbox_valid = np.float32(la["bbox_grasp_valid"][f])
            bbox_visible = np.float32(la["bbox_grasp_visible"][f])
            done_now = np.float32(la["grasp_done_now"][f])
        else:
            bbox = np.asarray(la["bbox_place"][f], dtype=np.float32)
            bbox_valid = np.float32(la["bbox_place_valid"][f])
            bbox_visible = np.float32(la["bbox_place_visible"][f])
            done_now = np.float32(la["task_done_now"][f])

        phase_key = arr["phase_keys"][f]
        terminal = bool(arr["is_tail"][f]) or phase_key in ("DONE", "FAILED")
        gate_mask = np.float32(0.0 if terminal else 1.0)
        gate_label = np.float32(arr["model2_called"][f] if not terminal else 0.0)

        return {
            "video": x,
            "instruction_id": torch.tensor(instr_id, dtype=torch.long),
            "action_hist": torch.from_numpy(hist),
            "hist_mask": torch.from_numpy(hmask),
            "safety": torch.from_numpy(safety),
            "safety_mask": torch.from_numpy(smask),
            "bbox": torch.from_numpy(bbox),
            "bbox_valid": torch.tensor(bbox_valid, dtype=torch.float32),
            "bbox_visible": torch.tensor(bbox_visible, dtype=torch.float32),
            "done_now": torch.tensor(done_now, dtype=torch.float32),
            "gate_label": torch.tensor(gate_label, dtype=torch.float32),
            "gate_mask": torch.tensor(gate_mask, dtype=torch.float32),
            "meta": {
                "episode_id": ep_id, "frame_index": f,
                "phase_id": int(la["phase_id"][f]),
                "phase_key": phase_key,
            },
        }


class PhaseModel2Dataset(Dataset):
    """阶段感知 Model2 数据集：bbox 按当前帧 phase_id 选择 grasp/place 框。"""

    def __init__(
        self, data_dir="dataset_v8", phase_dir="dataset_v9_phase", split="train",
        subset_file="training_v8_ft500/subset_500.json", pred_cache=None,
        mix_prob=0.0, noise_state=0.0, noise_safety=0.0, noise_bbox=0.0,
        num_frames=12, l_max=160, augment=False, seed=42,
    ):
        self.data_dir = resolve_path(data_dir)
        self.phase_dir = resolve_path(phase_dir)
        self.split = split
        self.pred_cache = pred_cache or {}
        self.mix_prob = float(mix_prob)
        self.noise_state = float(noise_state)
        self.noise_safety = float(noise_safety)
        self.noise_bbox = float(noise_bbox)
        self.num_frames = int(num_frames)
        self.l_max = int(l_max)
        self.augment = bool(augment)
        self.rng = np.random.RandomState(seed)
        eps, _ = load_subset_episodes(subset_file)
        self.episode_ids = list(eps.get(split, []))
        self.subset_file = str(resolve_path(subset_file))

        norm_key = str(self.data_dir)
        if norm_key not in _NORM_CACHE:
            _NORM_CACHE[norm_key] = _load_json(self.data_dir / "metadata" / "normalization.json")
        norm = _NORM_CACHE[norm_key]
        self.state_mean = np.asarray(norm["state"]["mean"], dtype=np.float32)
        self.state_std = np.maximum(np.asarray(norm["state"]["std"], dtype=np.float32), 1e-6)
        self.action_mean = np.asarray(norm["action"]["mean"], dtype=np.float32)
        self.action_std = np.maximum(np.asarray(norm["action"]["std"], dtype=np.float32), 1e-6)
        self.action_abs_max = np.maximum(np.asarray(norm["action"]["abs_max"], dtype=np.float32), 1e-6)

        self.items = []
        for ep_id in self.episode_ids:
            dec = get_decisions(self.data_dir, ep_id)
            labels = get_phase_labels(self.phase_dir, ep_id)
            ts = int(dec["timeline"]["task_start_frame"])
            n = len(dec["arrays"]["times"])
            la = labels["arrays"]
            for f in range(ts, n):
                if any(dec["arrays"]["action_target_mask"][f]):
                    self.items.append((ep_id, f))

    def __len__(self):
        return len(self.items)

    def get_mode_counts(self):
        counts = np.zeros(3, dtype=np.int64)
        for ep_id, f in self.items:
            dec = get_decisions(self.data_dir, ep_id)
            arr = dec["arrays"]
            target = arr["action_target"][f]
            mask = arr["action_target_mask"][f]
            for k, valid in enumerate(mask):
                if not valid:
                    continue
                mode_oh = target[k][4:7]
                counts[int(np.argmax(mode_oh))] += 1
        return counts

    def __getitem__(self, idx):
        ep_id, f = self.items[idx]
        dec = get_decisions(self.data_dir, ep_id)
        labels = get_phase_labels(self.phase_dir, ep_id)
        arr = dec["arrays"]
        la = labels["arrays"]
        n = len(arr["times"])
        ts = int(dec["timeline"]["task_start_frame"])

        idxs = [f - (self.num_frames - 1) + k for k in range(self.num_frames)]
        state = np.stack([arr["states"][max(0, min(n - 1, i))] for i in idxs], axis=0).astype(np.float32)
        state = (state - self.state_mean) / self.state_std
        state = np.clip(state, -20.0, 20.0)

        phase_id = int(la["phase_id"][f])
        safety = np.asarray(arr["safety_target"][f], dtype=np.float32).copy()
        if phase_id == 0:
            bbox = np.asarray(la["bbox_grasp"][f], dtype=np.float32).copy()
        else:
            bbox = np.asarray(la["bbox_place"][f], dtype=np.float32).copy()

        if self.pred_cache and self.mix_prob > 0:
            key = f"{ep_id}:{f}"
            pred = self.pred_cache.get(key)
            if pred is not None and float(self.rng.rand()) < self.mix_prob:
                p_s = pred["safety"]
                p_b = pred["bbox"]
                safety = p_s.detach().cpu().numpy().astype(np.float32) if torch.is_tensor(p_s) else np.asarray(p_s, dtype=np.float32)
                bbox = p_b.detach().cpu().numpy().astype(np.float32) if torch.is_tensor(p_b) else np.asarray(p_b, dtype=np.float32)

        if self.augment:
            if self.noise_state > 0:
                state = state + self.rng.normal(0.0, self.noise_state, size=state.shape).astype(np.float32)
            if self.noise_safety > 0:
                safety = safety + self.rng.normal(0.0, self.noise_safety, size=safety.shape).astype(np.float32)
                safety = np.clip(safety, -1.0, 1.0)
            if self.noise_bbox > 0:
                bbox = bbox + self.rng.normal(0.0, self.noise_bbox, size=bbox.shape).astype(np.float32)
                bbox = np.clip(bbox, 0.0, 1.0)

        action_target = np.asarray(arr["action_target"][f], dtype=np.float32)
        action_mask = np.asarray(arr["action_target_mask"][f], dtype=np.float32)

        return {
            "state_hist": torch.from_numpy(state),
            "safety_matrix": torch.from_numpy(safety),
            "bbox": torch.from_numpy(bbox),
            "action_target": torch.from_numpy(action_target),
            "action_target_mask": torch.from_numpy(action_mask),
            "meta": {
                "episode_id": ep_id, "frame_index": f,
                "phase_id": phase_id, "phase_key": arr["phase_keys"][f],
            },
        }
