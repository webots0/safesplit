"""数据集读取：直接读取 dataset_v0/（200 条 Episode）并按训练规范组装样本。"""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from utils.common import ROOT, resolve_path

_DECISIONS_CACHE = {}
_FRAME_CACHE = {}


def _load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_decisions(data_dir, episode_id):
    key = (str(data_dir), episode_id)
    if key not in _DECISIONS_CACHE:
        path = Path(data_dir) / "episodes" / episode_id / "decisions.json"
        _DECISIONS_CACHE[key] = _load_json(path)
    return _DECISIONS_CACHE[key]


class FrameStore:
    """按需加载并缓存 128x128 RGB uint8 帧，避免重复解码 PNG。"""
    def __init__(self, data_dir):
        self.data_dir = Path(data_dir)
        self.cache = _FRAME_CACHE

    def get(self, episode_id, frame_idx):
        key = (str(self.data_dir), episode_id, int(frame_idx))
        arr = self.cache.get(key)
        if arr is None:
            p = self.data_dir / "episodes" / episode_id / "frames" / f"{int(frame_idx):06d}.png"
            img = Image.open(p).convert("RGB")
            arr = np.asarray(img, dtype=np.uint8)
            self.cache[key] = arr
        return arr


class BaseDataset(Dataset):
    def __init__(self, data_dir="dataset_v0", split="train", num_frames=12, l_max=96,
                 augment=False, seed=42):
        self.data_dir = resolve_path(data_dir)
        self.split = split
        self.num_frames = num_frames
        self.l_max = l_max
        self.augment = augment
        self.rng = np.random.RandomState(seed)
        splits = _load_json(self.data_dir / "metadata" / "splits.json")
        self.episode_ids = list(splits.get(split, []))
        if not self.episode_ids:
            raise ValueError(f"split {split!r} has no episodes in {self.data_dir}")
        norm = _load_json(self.data_dir / "metadata" / "normalization.json")
        self.state_mean = np.asarray(norm["state"]["mean"], dtype=np.float32)
        self.state_std = np.maximum(np.asarray(norm["state"]["std"], dtype=np.float32), 1e-6)
        self.action_mean = np.asarray(norm["action"]["mean"], dtype=np.float32)
        self.action_std = np.maximum(np.asarray(norm["action"]["std"], dtype=np.float32), 1e-6)
        self.action_abs_max = np.maximum(np.asarray(norm["action"]["abs_max"], dtype=np.float32), 1e-6)
        self.items = []
        self._episode_info = {}

    def _collect_info(self):
        for ep_id in self.episode_ids:
            if ep_id not in self._episode_info:
                dec = get_decisions(self.data_dir, ep_id)
                self._episode_info[ep_id] = dec

    def __len__(self):
        return len(self.items)


class Model1Dataset(BaseDataset):
    """模型 1 训练样本：每个任务决策帧一条（含 tail，用于 done 标签）。"""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.frame_store = FrameStore(self.data_dir)
        for ep_id in self.episode_ids:
            dec = get_decisions(self.data_dir, ep_id)
            ts = int(dec["timeline"]["task_start_frame"])
            n = len(dec["arrays"]["times"])
            for f in range(ts, n):
                self.items.append((ep_id, f))

    def __getitem__(self, idx):
        ep_id, f = self.items[idx]
        dec = get_decisions(self.data_dir, ep_id)
        arr = dec["arrays"]
        ts = int(dec["timeline"]["task_start_frame"])
        n = len(arr["times"])
        instr_id = int(dec["instruction_id"])

        # --- 视频窗口 [12,3,128,128] ---
        idxs = [f - (self.num_frames - 1) + k for k in range(self.num_frames)]
        frames = np.stack([self.frame_store.get(ep_id, max(0, min(n - 1, i))) for i in idxs], axis=0)
        x = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
        if self.augment:
            # 轻量光度增强：整段亮度/对比度 + 逐帧亮度抖动（避免逐像素噪声开销）
            gain = 1.0 + float(self.rng.uniform(-0.10, 0.10))
            bias = float(self.rng.uniform(-0.04, 0.04))
            frame_gain = torch.from_numpy(
                self.rng.uniform(0.95, 1.05, size=(self.num_frames, 1, 1, 1)).astype(np.float32)
            )
            x = torch.clamp(x * gain + bias, 0.0, 1.0) * frame_gain
            x = torch.clamp(x, 0.0, 1.0)
        x = (x - 0.5) / 0.5

        # --- 动作历史 [96,9] + mask [96] ---
        hist = np.zeros((self.l_max, 9), dtype=np.float32)
        hmask = np.zeros((self.l_max,), dtype=np.float32)
        avail = f - ts
        if avail > 0:
            length = min(avail, self.l_max)
            start = f - length
            vals = np.asarray(arr["action_slot"][start:f], dtype=np.float32).copy()
            # 连续维度按 abs_max 缩放，默认 0 槽位仍保持 0；mode one-hot 不缩放
            cont = [0, 1, 2, 3, 7, 8]
            vals[:, cont] /= self.action_abs_max[cont]
            hist[:length] = vals
            hmask[:length] = 1.0

        safety = np.asarray(arr["safety_target"][f], dtype=np.float32)
        smask = np.asarray(arr["safety_mask"][f], dtype=np.float32)
        bbox = np.asarray(arr["bbox"][f], dtype=np.float32)
        bbox_valid = np.float32(arr["bbox_valid"][f])
        done_now = np.float32(arr["done_now"][f])
        phase = arr["phase_keys"][f]
        terminal = bool(arr["is_tail"][f]) or phase in ("DONE", "FAILED")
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
            "done_now": torch.tensor(done_now, dtype=torch.float32),
            "gate_label": torch.tensor(gate_label, dtype=torch.float32),
            "gate_mask": torch.tensor(gate_mask, dtype=torch.float32),
            "meta": {"episode_id": ep_id, "frame_index": f},
        }


class Model2Dataset(BaseDataset):
    """模型 2 训练样本：仅非终态且 action_target_mask 非全 0 的决策帧。"""
    def __init__(self, pred_cache=None, mix_prob=0.0, noise_state=0.0,
                 noise_safety=0.0, noise_bbox=0.0, **kwargs):
        super().__init__(**kwargs)
        self.pred_cache = pred_cache or {}
        self.mix_prob = float(mix_prob)
        self.noise_state = float(noise_state)
        self.noise_safety = float(noise_safety)
        self.noise_bbox = float(noise_bbox)
        for ep_id in self.episode_ids:
            dec = get_decisions(self.data_dir, ep_id)
            ts = int(dec["timeline"]["task_start_frame"])
            n = len(dec["arrays"]["times"])
            for f in range(ts, n):
                mask = dec["arrays"]["action_target_mask"][f]
                if any(mask):
                    self.items.append((ep_id, f))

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
        arr = dec["arrays"]
        n = len(arr["times"])

        idxs = [f - (self.num_frames - 1) + k for k in range(self.num_frames)]
        state = np.stack([arr["states"][max(0, min(n - 1, i))] for i in idxs], axis=0).astype(np.float32)
        state = (state - self.state_mean) / self.state_std
        state = np.clip(state, -20.0, 20.0)

        safety = np.asarray(arr["safety_target"][f], dtype=np.float32).copy()
        bbox = np.asarray(arr["bbox"][f], dtype=np.float32).copy()

        # Stage B：按 mix_prob 使用模型 1 预测的 safety / bbox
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
            "meta": {"episode_id": ep_id, "frame_index": f},
        }


def make_loader(dataset, batch_size, shuffle=False, num_workers=0, pin_memory=True):
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory and torch.cuda.is_available(),
        drop_last=False,
    )


def collate_meta(batch):
    """仅用于需要 meta 的调试；DataLoader 默认 collate 会把 meta 也拼成 dict of list。"""
    return batch
