"""把剩余500组的模型1双框预测缓存转换成无动作历史 VLA 训练用特征缓存。

无动作历史 VLA 的 action_forward_features 只使用 bbox_grasp/bbox_place 与 instruction，
不使用 video_tokens/z/safety/done；这里保留同名键并用零占位，确保与旧数据格式兼容。
"""
import argparse
from pathlib import Path

import torch


def convert_split(src: Path, dst: Path, state_dim: int = 22):
    preds = torch.load(str(src), map_location="cpu")
    out = {}
    for k, v in preds.items():
        bg = v["bbox_grasp"].float().cpu()
        bp = v["bbox_place"].float().cpu()
        out[k] = {
            "video_tokens": torch.zeros(12, 256, dtype=torch.float16),
            "z": torch.zeros(256, dtype=torch.float16),
            "safety": v["safety"].float().cpu() if "safety" in v else torch.zeros(12, 5),
            "bbox": bg,
            "bbox_place": bp,
            "done_logit": torch.tensor(-10.0, dtype=torch.float32),
        }
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, str(dst))
    print(f"[rest500-vla-feats] {src.name} samples={len(out)} -> {dst}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", default="training_v8_pure_base_rest500/outputs/model1_preds_rest500")
    ap.add_argument("--out-dir", default="training_v8_vla_sensor_nohist_20ep_rest500/outputs/vla_feats_rest500")
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    src = root / args.pred_dir
    dst = root / args.out_dir
    for split in ("train", "val", "test"):
        convert_split(src / f"{split}.pt", dst / f"{split}.pt")


if __name__ == "__main__":
    main()
