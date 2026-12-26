"""dataset_v8 子集（默认前 500 条：400 train / 50 val / 50 test = 80%/10%/10%）读取。

继承 training_v8/dataset_v8.py 的 Model1DatasetV8，不修改旧数据集/旧代码；
额外返回 bbox_visible（目标 5x5 射线采样可见比例），供新的 bbox 可见度加权损失使用。
"""
import json

import torch

from dataset_v8 import Model1DatasetV8, Model2DatasetV8, get_decisions


class Model1DatasetFT500(Model1DatasetV8):
    def __init__(self, subset_file=None, **kwargs):
        split = kwargs.get("split", "train")
        super().__init__(**kwargs)
        self.subset_file = str(subset_file) if subset_file else None
        if subset_file:
            with open(subset_file, "r", encoding="utf-8") as f:
                sub = json.load(f)
            allowed = set(sub.get(split, []))
            if not allowed:
                raise ValueError(f"subset_file {subset_file} has no episodes for split={split!r}")
            self.items = [(ep, fr) for (ep, fr) in self.items if ep in allowed]
        self.episode_ids = sorted({ep for ep, _ in self.items})

    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        ep_id = item["meta"]["episode_id"]
        f = int(item["meta"]["frame_index"])
        dec = get_decisions(self.data_dir, ep_id)
        arr = dec["arrays"]
        vis = arr.get("bbox_visible")
        vis_val = float(vis[f]) if vis is not None else 1.0
        item["bbox_visible"] = torch.tensor(vis_val, dtype=torch.float32)
        return item


class Model2DatasetFT500(Model2DatasetV8):
    """模型 2 子集数据集：先按 dataset_v8 完整 splits 构建，再过滤到 subset_file 指定 Episode。"""
    def __init__(self, subset_file=None, **kwargs):
        split = kwargs.get("split", "train")
        super().__init__(**kwargs)
        self.subset_file = str(subset_file) if subset_file else None
        if subset_file:
            with open(subset_file, "r", encoding="utf-8") as f:
                sub = json.load(f)
            allowed = set(sub.get(split, []))
            if not allowed:
                raise ValueError(f"subset_file {subset_file} has no episodes for split={split!r}")
            self.items = [(ep, fr) for (ep, fr) in self.items if ep in allowed]
        self.episode_ids = sorted({ep for ep, _ in self.items})
