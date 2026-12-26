"""dataset_v5（500 条 · 对侧双固定相机 · 全桌面可达范围 · L_MAX=160）数据读取。

- 模型 1 单视角样本返回 video [12, 3, 128, 128]（仅 cam0）；双视角样本返回 video [12, 2, 3, 128, 128]（cam0 + cam1）；
  bbox 仍只有 1 个 [4]，定义为 cam0（原固定相机）图像坐标系下的归一化 xyxy。
- 模型 2 样本输入/输出与 v3 完全一致（state [12,43], safety [12,5], bbox [4], action [12,9]）。
- 优先读取 training_v5/cache/frames_cam0_u8.npy 与 frames_cam1_u8.npy memmap 缓存。
"""
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from utils.common import ROOT, resolve_path

_DECISIONS_CACHE = {}
_MMAP_CACHE = {}
_INDEX_CACHE = {}

VIEWS = ("cam0", "cam1")


def _load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_decisions(data_dir, episode_id):
    key = (str(data_dir), episode_id)
    if key not in _DECISIONS_CACHE:
        path = Path(data_dir) / "episodes" / episode_id / "decisions.json"
        _DECISIONS_CACHE[key] = _load_json(path)
    return _DECISIONS_CACHE[key]


class FrameStoreV5:
    """双视角 128x128 RGB uint8 帧读取：优先 memmap 缓存，否则 PNG + LRU。"""
    def __init__(self, data_dir, cache_dir=None, png_cache_size=3000):
        self.data_dir = Path(data_dir)
        self.cache_dir = Path(cache_dir) if cache_dir else (ROOT / "training_v5" / "cache")
        self.png_cache_size = int(png_cache_size)
        self.png_cache = OrderedDict()
        self.mode = "png"
        self.mmap_paths = None
        self.shape = None
        self.offsets = None
        index_path = self.cache_dir / "index.json"
        if index_path.exists():
            try:
                index = _INDEX_CACHE.get(str(index_path))
                if index is None:
                    index = _load_json(index_path)
                    _INDEX_CACHE[str(index_path)] = index
                p0 = self.cache_dir / index.get("frame_file_cam0", "frames_cam0_u8.npy")
                p1 = self.cache_dir / index.get("frame_file_cam1", "frames_cam1_u8.npy")
                if p0.exists() and p1.exists():
                    self.mmap_paths = (str(p0), str(p1))
                    self.shape = tuple(index["shape"])
                    self.offsets = index["episodes"]
                    self.mode = "memmap"
            except Exception as e:
                print(f"[dataset_v5] frame cache unavailable ({e}), fallback to PNG")
                self.mode = "png"
        if self.mode == "png":
            print(f"[dataset_v5] using PNG decode with LRU cache={self.png_cache_size} ({self.data_dir})")

    def get_view(self, episode_id, frame_idx, view_idx):
        frame_idx = int(frame_idx)
        if self.mode == "memmap":
            path = self.mmap_paths[view_idx]
            mm = _MMAP_CACHE.get(path)
            if mm is None:
                mm = np.memmap(path, dtype=np.uint8, mode="r", shape=self.shape)
                _MMAP_CACHE[path] = mm
            meta = self.offsets[episode_id]
            f = max(0, min(int(meta["n_frames"]) - 1, frame_idx))
            return mm[int(meta["offset"]) + f]
        key = (episode_id, frame_idx, view_idx)
        arr = self.png_cache.get(key)
        if arr is not None:
            self.png_cache.move_to_end(key)
            return arr
        p = self.data_dir / "episodes" / episode_id / "frames" / VIEWS[view_idx] / f"{frame_idx:06d}.png"
        img = Image.open(p).convert("RGB")
        if img.size != (128, 128):
            img = img.resize((128, 128), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.uint8)
        self.png_cache[key] = arr
        if len(self.png_cache) > self.png_cache_size:
            self.png_cache.popitem(last=False)
        return arr


class BaseDatasetV5(Dataset):
    def __init__(self, data_dir="dataset_v5", split="train", num_frames=12, l_max=160,
                 augment=False, seed=42, frame_cache_dir=None):
        self.data_dir = resolve_path(data_dir)
        self.split = split
        self.num_frames = num_frames
        self.l_max = l_max
        self.augment = augment
        self.rng = np.random.RandomState(seed)
        self.frame_cache_dir = frame_cache_dir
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

    def __len__(self):
        return len(self.items)


class Model1DatasetV5(BaseDatasetV5):
    """模型 1 训练样本：two_views=True 时 video [12,2,3,128,128]，False 时 [12,3,128,128]（仅 cam0）；bbox 仅 cam0。"""
    def __init__(self, frame_stride=1, two_views=True, **kwargs):
        super().__init__(**kwargs)
        self.frame_stride = max(1, int(frame_stride))
        self.two_views = bool(two_views)
        self.frame_store = FrameStoreV5(self.data_dir, cache_dir=self.frame_cache_dir)
        for ep_id in self.episode_ids:
            dec = get_decisions(self.data_dir, ep_id)
            ts = int(dec["timeline"]["task_start_frame"])
            n = len(dec["arrays"]["times"])
            for f in range(ts, n, self.frame_stride):
                self.items.append((ep_id, f))

    def __getitem__(self, idx):
        ep_id, f = self.items[idx]
        dec = get_decisions(self.data_dir, ep_id)
        arr = dec["arrays"]
        ts = int(dec["timeline"]["task_start_frame"])
        n = len(arr["times"])
        instr_id = int(dec["instruction_id"])

        # --- 单视角 [12,3,128,128] 或双视角 [12,2,3,128,128] 视频窗口 ---
        idxs = [f - (self.num_frames - 1) + k for k in range(self.num_frames)]
        cam0 = np.stack([np.asarray(self.frame_store.get_view(ep_id, max(0, min(n - 1, i)), 0)) for i in idxs], axis=0)
        if self.two_views:
            cam1 = np.stack([np.asarray(self.frame_store.get_view(ep_id, max(0, min(n - 1, i)), 1)) for i in idxs], axis=0)
            frames = np.stack([cam0, cam1], axis=1)  # [12, 2, 128, 128, 3]
            x = torch.from_numpy(frames).permute(0, 1, 4, 2, 3).float() / 255.0  # [12,2,3,128,128]
            gshape = (self.num_frames, 1, 1, 1, 1)
        else:
            x = torch.from_numpy(cam0).permute(0, 3, 1, 2).float() / 255.0      # [12,3,128,128]
            gshape = (self.num_frames, 1, 1, 1)
        if self.augment:
            gain = 1.0 + float(self.rng.uniform(-0.10, 0.10))
            bias = float(self.rng.uniform(-0.04, 0.04))
            frame_gain = torch.from_numpy(
                self.rng.uniform(0.95, 1.05, size=gshape).astype(np.float32)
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
            cont = [0, 1, 2, 3, 7, 8]
            vals[:, cont] /= self.action_abs_max[cont]
            hist[:length] = vals
            hmask[:length] = 1.0

        # bbox 只有 1 个，含义与 v3 完全相同：cam0 图像坐标系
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


class Model2DatasetV5(BaseDatasetV5):
    """模型 2 训练样本：与 v3 完全一致的输入/输出字段（bbox 为 cam0 单框）。"""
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
