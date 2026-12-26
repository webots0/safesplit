"""数据管线自检: python training/tests/test_data.py"""
import sys
from pathlib import Path

import numpy as np
import torch

TRAIN_DIR = Path(__file__).resolve().parents[1]
if str(TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TRAIN_DIR))

from data.dataset import Model1Dataset, Model2Dataset


def main():
    root = TRAIN_DIR.parent
    data_dir = root / "dataset_v0"
    ds1 = Model1Dataset(data_dir=data_dir, split="train", augment=False)
    ds1_val = Model1Dataset(data_dir=data_dir, split="val", augment=False)
    ds1_test = Model1Dataset(data_dir=data_dir, split="test", augment=False)
    ds2 = Model2Dataset(data_dir=data_dir, split="train", augment=False)
    ds2_val = Model2Dataset(data_dir=data_dir, split="val", augment=False)
    ds2_test = Model2Dataset(data_dir=data_dir, split="test", augment=False)
    print("counts M1 train/val/test:", len(ds1), len(ds1_val), len(ds1_test))
    print("counts M2 train/val/test:", len(ds2), len(ds2_val), len(ds2_test))
    assert (len(ds1), len(ds1_val), len(ds1_test)) == (8924, 1911, 1912), "模型1样本数与 samples index 不一致"

    # 检查若干模型1样本
    for idx in [0, 42, len(ds1) - 1]:
        s = ds1[idx]
        assert s["video"].shape == (12, 3, 128, 128), s["video"].shape
        assert s["video"].dtype == torch.float32
        assert s["instruction_id"].shape == ()
        assert 0 <= int(s["instruction_id"]) < 10
        assert s["action_hist"].shape == (96, 9)
        assert s["hist_mask"].shape == (96,)
        assert torch.isfinite(s["action_hist"]).all()
        assert torch.isfinite(s["video"]).all()
        assert s["safety"].shape == (12, 5)
        assert s["safety_mask"].shape == (12,)
        assert s["bbox"].shape == (4,)
        assert s["safety"].min() >= -1 and s["safety"].max() <= 1
        assert s["bbox"].min() >= 0 and s["bbox"].max() <= 1
        assert s["done_now"].dim() == 0 and s["gate_label"].dim() == 0
        assert int(s["hist_mask"].sum()) == s["meta"]["frame_index"] - 11, "历史 valid 槽位应等于已过决策步数"

    # ep_000001 frame 53：elapsed=42；未调用模型2的槽位保持全 0 且 mask=1
    idx53 = None
    for i, (ep, f) in enumerate(ds1.items):
        if ep == "ep_000001" and f == 53:
            idx53 = i
            break
    assert idx53 is not None
    s53 = ds1[idx53]
    assert int(s53["hist_mask"].sum()) == 42
    import json
    dec = json.loads((data_dir / "episodes" / "ep_000001" / "decisions.json").read_text(encoding="utf-8"))
    arr = dec["arrays"]
    ts = dec["timeline"]["task_start_frame"]
    for slot in range(42):
        fi = ts + slot
        if arr["model2_called"][fi] == 0:
            assert torch.allclose(s53["action_hist"][slot], torch.zeros(9)), f"未调用槽位 {slot} 应保持全0"

    # 模型2样本
    for idx in [0, 100, len(ds2) - 1]:
        s = ds2[idx]
        assert s["state_hist"].shape == (12, 43)
        assert s["safety_matrix"].shape == (12, 5)
        assert s["bbox"].shape == (4,)
        assert s["action_target"].shape == (12, 9)
        assert s["action_target_mask"].shape == (12,)
        assert s["action_target_mask"].sum() > 0
        for k in ["state_hist", "safety_matrix", "bbox", "action_target"]:
            assert torch.isfinite(s[k]).all(), k
    counts = ds2.get_mode_counts()
    print("M2 train mode counts (open/close/force):", counts.tolist())
    assert counts.sum() > 0
    print("ALL DATA TESTS PASSED")


if __name__ == "__main__":
    main()
