"""双框数据集读取（dataset_v8 帧/安全/动作 + dataset_v9_phase 双框标签）。

- Model1Dataset2Box: 返回 bbox_grasp（抓取物体框）与 bbox_place（放置区框）及各自 valid/visible；
- Model2Dataset2Box: 输入条件 bbox 为 8 维 [bbox_grasp(4), bbox_place(4)]；
- 数据划分使用 training_v8_ft500/subset_500.json（ep_000001–ep_000500，train 400 / val 50 / test 50 = 80%/10%/10%）。
"""
import json
from pathlib import Path

import numpy as np
import torch

from dataset_v8 import Model1DatasetV8, Model2DatasetV8, get_decisions, make_loader
from utils.common import ROOT, resolve_path

_LABELS_CACHE = {}


def get_phase_labels(labels_dir, ep_id):
    key = (str(labels_dir), ep_id)
    if key not in _LABELS_CACHE:
        with open(Path(labels_dir) / "episodes" / ep_id / "labels.json", "r", encoding="utf-8") as f:
            _LABELS_CACHE[key] = json.load(f)
    return _LABELS_CACHE[key]


def _load_subset(subset_file):
    with open(subset_file, "r", encoding="utf-8") as f:
        sub = json.load(f)
    return {sp: list(sub.get(sp, [])) for sp in ("train", "val", "test")}, sub


def _filter_model1_items(ds, subset_file, split):
    allowed = set(_load_subset(subset_file)[0].get(split, []))
    if not allowed:
        raise ValueError(f"subset {subset_file} has no episodes for split={split}")
    ds.items = [(ep, f) for (ep, f) in ds.items if ep in allowed]
    ds.episode_ids = sorted({ep for ep, _ in ds.items})
    ds.subset_file = str(subset_file)


class Model1Dataset2Box(Model1DatasetV8):
    def __init__(self, subset_file=None, labels_dir="dataset_v9_phase", **kwargs):
        split = kwargs.get("split", "train")
        super().__init__(**kwargs)
        self.labels_dir = resolve_path(labels_dir)
        if subset_file:
            _filter_model1_items(self, resolve_path(subset_file), split)

    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        ep_id = item["meta"]["episode_id"]
        f = int(item["meta"]["frame_index"])
        la = get_phase_labels(self.labels_dir, ep_id)["arrays"]
        bg = np.asarray(la["bbox_grasp"][f], dtype=np.float32)
        bp = np.asarray(la["bbox_place"][f], dtype=np.float32)
        vg = np.float32(la["bbox_grasp_valid"][f])
        vp = np.float32(la["bbox_place_valid"][f])
        visg = np.float32(la["bbox_grasp_visible"][f])
        visp = np.float32(la["bbox_place_visible"][f])
        # 抓取框同时保留旧字段 bbox/bbox_valid/bbox_visible，便于兼容
        item["bbox"] = torch.from_numpy(bg)
        item["bbox_valid"] = torch.tensor(float(vg), dtype=torch.float32)
        item["bbox_visible"] = torch.tensor(float(visg), dtype=torch.float32)
        item["bbox_grasp"] = torch.from_numpy(bg)
        item["bbox_grasp_valid"] = torch.tensor(float(vg), dtype=torch.float32)
        item["bbox_grasp_visible"] = torch.tensor(float(visg), dtype=torch.float32)
        item["bbox_place"] = torch.from_numpy(bp)
        item["bbox_place_valid"] = torch.tensor(float(vp), dtype=torch.float32)
        item["bbox_place_visible"] = torch.tensor(float(visp), dtype=torch.float32)
        return item


class Model2Dataset2Box(Model2DatasetV8):
    """模型 2 双框输入数据集：bbox = concat(bbox_grasp, bbox_place) [8]。"""

    def __init__(self, subset_file=None, labels_dir="dataset_v9_phase", pred_cache=None, mix_prob=0.0,
                 noise_state=0.0, noise_safety=0.0, noise_bbox=0.0, **kwargs):
        split = kwargs.get("split", "train")
        super().__init__(pred_cache=pred_cache, mix_prob=mix_prob,
                         noise_state=noise_state, noise_safety=noise_safety,
                         noise_bbox=noise_bbox, **kwargs)
        self.labels_dir = resolve_path(labels_dir)
        if subset_file:
            allowed = set(_load_subset(resolve_path(subset_file))[0].get(split, []))
            if not allowed:
                raise ValueError(f"subset {subset_file} has no episodes for split={split}")
            self.items = [(ep, f) for (ep, f) in self.items if ep in allowed]
        self.episode_ids = sorted({ep for ep, _ in self.items})
        self.subset_file = str(resolve_path(subset_file)) if subset_file else None

    def __getitem__(self, idx):
        ep_id, f = self.items[idx]
        dec = get_decisions(self.data_dir, ep_id)
        arr = dec["arrays"]
        n = len(arr["times"])
        la = get_phase_labels(self.labels_dir, ep_id)["arrays"]

        idxs = [f - (self.num_frames - 1) + k for k in range(self.num_frames)]
        state = np.stack([arr["states"][max(0, min(n - 1, i))] for i in idxs], axis=0).astype(np.float32)
        state = (state - self.state_mean) / self.state_std
        state = np.clip(state, -20.0, 20.0)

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
                if "bbox" in pred and (torch.is_tensor(pred["bbox"]) and pred["bbox"].numel() == 8 or
                                       (not torch.is_tensor(pred["bbox"]) and len(pred["bbox"]) == 8)):
                    pb = pred["bbox"]
                    bbox = pb.detach().cpu().numpy().astype(np.float32) if torch.is_tensor(pb) else np.asarray(pb, dtype=np.float32)
                else:
                    p_g = pred["bbox_grasp"]; p_p = pred["bbox_place"]
                    p_g = p_g.detach().cpu().numpy().astype(np.float32) if torch.is_tensor(p_g) else np.asarray(p_g, dtype=np.float32)
                    p_p = p_p.detach().cpu().numpy().astype(np.float32) if torch.is_tensor(p_p) else np.asarray(p_p, dtype=np.float32)
                    bbox = np.concatenate([p_g, p_p], axis=0)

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
