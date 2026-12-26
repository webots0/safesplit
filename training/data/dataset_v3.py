"""dataset_v3（2000 条 Episode，10 个机械臂初始状态分区）专用数据读取。

旧 training/data/dataset.py 保持不变。本模块接口与旧 Model1Dataset / Model2Dataset 一致，
但帧读取优先使用 training/cache_v3/frames_u8.npy memmap 缓存（由
training/tools/build_frame_cache_v3.py 生成），避免反复解码 15 万张 PNG；
缓存不存在时退回磁盘 PNG + 有界 LRU 缓存（避免 4 个 DataLoader worker 占满内存）。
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


def _load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_decisions(data_dir, episode_id):
    key = (str(data_dir), episode_id)
    if key not in _DECISIONS_CACHE:
        path = Path(data_dir) / "episodes" / episode_id / "decisions.json"
        _DECISIONS_CACHE[key] = _load_json(path)
    return _DECISIONS_CACHE[key]


class FrameStoreV3:
    """读取 128x128 RGB uint8 帧；优先 memmap 缓存，否则 PNG + LRU。"""
    def __init__(self, data_dir, cache_dir=None, png_cache_size=4000):
        self.data_dir = Path(data_dir)
        self.cache_dir = Path(cache_dir) if cache_dir else (ROOT / "training" / "cache_v3")
        self.png_cache_size = int(png_cache_size)
        self.png_cache = OrderedDict()
        self.mode = "png"
        # 不把 np.memmap 作为实例属性保存：Windows DataLoader spawn 时若 pickle memmap
        # 会把整个 7.5GB 缓存复制到每个 worker。worker 在首次 get() 时自行打开 memmap。
        self.frame_path = None
        self.shape = None
        self.offsets = None
        index_path = self.cache_dir / "index.json"
        if index_path.exists():
            try:
                index = _INDEX_CACHE.get(str(index_path))
                if index is None:
                    index = _load_json(index_path)
                    _INDEX_CACHE[str(index_path)] = index
                frame_file = self.cache_dir / index.get("frame_file", "frames_u8.npy")
                if frame_file.exists():
                    self.frame_path = str(frame_file)
                    self.shape = tuple(index["shape"])
                    self.offsets = index["episodes"]
                    self.mode = "memmap"
            except Exception as e:  # 损坏/不匹配时回退 PNG
                print(f"[dataset_v3] frame cache unavailable ({e}), fallback to PNG")
                self.mode = "png"
        if self.mode == "png":
            print(f"[dataset_v3] using PNG decode with LRU cache={self.png_cache_size} ({self.data_dir})")

    def get(self, episode_id, frame_idx):
        frame_idx = int(frame_idx)
        if self.mode == "memmap":
            mm = _MMAP_CACHE.get(self.frame_path)
            if mm is None:
                mm = np.memmap(self.frame_path, dtype=np.uint8, mode="r", shape=self.shape)
                _MMAP_CACHE[self.frame_path] = mm
            meta = self.offsets[episode_id]
            f = max(0, min(int(meta["n_frames"]) - 1, frame_idx))
            return mm[int(meta["offset"]) + f]
        key = (episode_id, frame_idx)
        arr = self.png_cache.get(key)
        if arr is not None:
            self.png_cache.move_to_end(key)
            return arr
        p = self.data_dir / "episodes" / episode_id / "frames" / f"{frame_idx:06d}.png"
        img = Image.open(p).convert("RGB")
        if img.size != (128, 128):
            img = img.resize((128, 128), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.uint8)
        self.png_cache[key] = arr
        if len(self.png_cache) > self.png_cache_size:
            self.png_cache.popitem(last=False)
        return arr


class BaseDatasetV3(Dataset):
    def __init__(self, data_dir="dataset_v3", split="train", num_frames=12, l_max=96,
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
        self._episode_info = {}

    def __len__(self):
        return len(self.items)


class Model1DatasetV3(BaseDatasetV3):
    """模型 1 训练样本：任务决策帧一条（含 tail，用于 done 标签）。
    frame_stride>1 时每 N 个决策步取一帧（相邻步 12 帧窗口重叠 11/12，信息高度重复）。
    """
    def __init__(self, frame_stride=1, **kwargs):
        super().__init__(**kwargs)
        self.frame_stride = max(1, int(frame_stride))
        self.frame_store = FrameStoreV3(self.data_dir, cache_dir=self.frame_cache_dir)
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

        # --- 视频窗口 [12,3,128,128] ---
        idxs = [f - (self.num_frames - 1) + k for k in range(self.num_frames)]
        frames = np.stack(
            [np.asarray(self.frame_store.get(ep_id, max(0, min(n - 1, i)))) for i in idxs],
            axis=0,
        )
        x = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
        if self.augment:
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


class Model2DatasetV3(BaseDatasetV3):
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
