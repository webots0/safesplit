"""Phase B 前置 (v5)：缓存单/双视角模型 1 对 dataset_v5 train/val/test 样本的 safety/bbox 预测结果。
用法:
  python training_v5/cache_model1_preds_v5.py \
      --model1-ckpt training_v5/outputs/model1_single/best.pt
"""
import argparse
import sys
import time
from pathlib import Path

import torch

TRAIN_DIR = Path(__file__).resolve().parents[1] / "training"
V4_DIR = Path(__file__).resolve().parent
for _p in (str(TRAIN_DIR), str(V4_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dataset_v5 import Model1DatasetV5 as Model1Dataset, make_loader
from model1_single import SafetyWorldModelV5 as SafetyWorldModel
from model1_multiview import SafetyWorldModelMultiView
from utils.checkpoint import load_checkpoint
from utils.common import load_yaml, resolve_path, set_seed
from utils.train_utils import get_device, move_batch


def build_model1_from_cfg(cfg):
    mcfg = cfg["model1"]
    num_views = max(1, int(mcfg.get("num_views", 1)))
    l_max = max(1, int(mcfg.get("l_max", cfg.get("data", {}).get("l_max", 160))))
    kwargs = dict(
        num_instructions=10,
        d_model=int(mcfg["d_model"]),
        d_hist=int(mcfg["d_hist"]),
        dropout=float(mcfg["dropout"]),
        hist_dropout=float(mcfg.get("hist_dropout", 0.15)),
        enc_channels=tuple(mcfg["enc_channels"]),
        n_heads=int(mcfg.get("n_heads", 4)),
        temporal_layers=int(mcfg.get("temporal_layers", 2)),
        fusion_hidden=int(mcfg.get("fusion_hidden", 512)),
        decoder_layers=int(mcfg.get("decoder_layers", 2)),
        l_max=l_max,
        use_spatial_pos=bool(mcfg.get("use_spatial_pos", False)),
    )
    if num_views > 1:
        return SafetyWorldModelMultiView(num_views=num_views, **kwargs)
    return SafetyWorldModel(**kwargs)


def load_model1(ckpt_path, device):
    ckpt = load_checkpoint(ckpt_path, map_location="cpu")
    cfg = ckpt.get("config") or {}
    model = build_model1_from_cfg(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model, ckpt


@torch.no_grad()
def cache_split(model, cfg, split, data_dir, out_path, device, batch_size=16, max_samples=0):
    dcfg = cfg["data"]
    num_views = max(1, int(cfg["model1"].get("num_views", 1)))
    l_max = max(1, int(cfg["model1"].get("l_max", dcfg.get("l_max", 160))))
    ds = Model1Dataset(data_dir=data_dir, split=split, augment=False, l_max=l_max, two_views=(num_views > 1))
    if max_samples > 0:
        ds.items = ds.items[:max_samples]
    loader = make_loader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    preds = {}
    t0 = time.time()
    use_amp = device.type == "cuda"
    for step, batch in enumerate(loader):
        batch = move_batch(batch, device)
        with torch.cuda.amp.autocast(enabled=use_amp):
            out = model(
                batch["video"], batch["instruction_id"],
                batch["action_hist"], batch["hist_mask"],
            )
        safety = out["safety"].detach().float().cpu()
        bbox = out["bbox"].detach().float().cpu()
        meta = batch["meta"]
        ep_ids = meta["episode_id"]
        frames = meta["frame_index"]
        if torch.is_tensor(frames):
            frames = frames.tolist()
        if isinstance(ep_ids, str):
            ep_ids = [ep_ids]
        for i in range(len(ep_ids)):
            f = int(frames[i]) if not isinstance(frames[i], str) else int(frames[i])
            preds[f"{ep_ids[i]}:{f}"] = {
                "safety": safety[i].clone(),
                "bbox": bbox[i].clone(),
            }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(preds, str(out_path))
    print(f"[cache] split={split} samples={len(preds)} time={time.time()-t0:.1f}s -> {out_path}")
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model1-ckpt", default="training_v5/outputs/model1_single/best.pt")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out-dir", default="training_v5/outputs/single/model1_preds")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-samples", type=int, default=0)
    args = ap.parse_args()
    set_seed(42)
    device = get_device()
    model, ckpt = load_model1(resolve_path(args.model1_ckpt), device)
    cfg = ckpt["config"]
    data_dir = resolve_path(args.data_dir or cfg["data"]["data_dir"])
    out_dir = resolve_path(args.out_dir)
    for split in args.splits:
        cache_split(model, cfg, split, data_dir, out_dir / f"{split}.pt", device,
                    batch_size=args.batch_size, max_samples=args.max_samples)


if __name__ == "__main__":
    main()
