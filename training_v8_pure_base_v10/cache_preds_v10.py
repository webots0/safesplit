"""缓存双框模型 1 在 500 条子集 train/val/test 上的 safety + bbox_grasp + bbox_place 预测。

输出目录：training_v8_2box/outputs/model1_preds_500/{train,val,test}.pt
每个样本 {key='ep:f': {'safety':[12,5], 'bbox':[8], 'bbox_grasp':[4], 'bbox_place':[4]}}
用法:
  python -u training_v8_2box/cache_preds_2box.py
"""
import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "training"
V8_DIR = ROOT / "training_v8"
FT_DIR = ROOT / "training_v8_ft500"
B2_DIR = ROOT / "training_v8_2box"
for _p in (str(TRAIN_DIR), str(V8_DIR), str(FT_DIR), str(B2_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dataset_2box import Model1Dataset2Box
from dataset_v8 import make_loader
from model1_two_box import SafetyWorldModelTwoBox
from utils.checkpoint import load_checkpoint
from utils.common import load_yaml, resolve_path, set_seed
from utils.train_utils import get_device, move_batch


def build_model1(cfg):
    m = cfg["model1"]; d = cfg.get("data", {})
    l_max = max(1, int(m.get("l_max", d.get("l_max", 160))))
    return SafetyWorldModelTwoBox(
        num_instructions=10,
        d_model=int(m["d_model"]),
        d_hist=int(m["d_hist"]),
        dropout=float(m["dropout"]),
        hist_dropout=float(m.get("hist_dropout", 0.15)),
        enc_channels=tuple(m["enc_channels"]),
        n_heads=int(m.get("n_heads", 4)),
        temporal_layers=int(m.get("temporal_layers", 2)),
        fusion_hidden=int(m.get("fusion_hidden", 512)),
        decoder_layers=int(m.get("decoder_layers", 2)),
        l_max=l_max,
        use_spatial_pos=bool(m.get("use_spatial_pos", True)),
    )


@torch.no_grad()
def cache_split(model, cfg, split, data_dir, labels_dir, subset_file, out_path, device, batch_size=16):
    frame_cache_dir = resolve_path(cfg.get("data", {}).get("frame_cache_dir")) if cfg.get("data", {}).get("frame_cache_dir") else None
    ds = Model1Dataset2Box(
        data_dir=data_dir, split=split, labels_dir=labels_dir, subset_file=subset_file,
        augment=False, seed=cfg.get("seed", 43), l_max=int(cfg["model1"].get("l_max", 160)),
        frame_cache_dir=frame_cache_dir,
    )
    loader = make_loader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval()
    preds = {}
    t0 = time.time()
    use_amp = device.type == "cuda"
    for batch in loader:
        batch = move_batch(batch, device)
        with torch.cuda.amp.autocast(enabled=use_amp):
            out = model(batch["video"], batch["instruction_id"], batch["action_hist"], batch["hist_mask"])
        safety = out["safety"].detach().float().cpu()
        bg = out["bbox"].detach().float().cpu()
        bp = out["bbox_place"].detach().float().cpu()
        margin = batch["meta"]
        ep_ids = margin["episode_id"]; frames = margin["frame_index"]
        if torch.is_tensor(frames):
            frames = frames.tolist()
        if isinstance(ep_ids, str):
            ep_ids = [ep_ids]
        for i in range(len(ep_ids)):
            f = int(frames[i]) if not isinstance(frames[i], str) else int(frames[i])
            g = bg[i].clone(); p = bp[i].clone()
            preds[f"{ep_ids[i]}:{f}"] = {
                "safety": safety[i].clone(),
                "bbox_grasp": g,
                "bbox_place": p,
                "bbox": torch.cat([g, p], dim=0),
            }
    out_path = Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(preds, str(out_path))
    print(f"[cache-2box] split={split} samples={len(preds)} episodes={len(ds.episode_ids)} time={time.time()-t0:.1f}s -> {out_path}", flush=True)
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="training_v8_2box/configs/model1_2box.yaml")
    ap.add_argument("--model1-ckpt", default="training_v8_2box/outputs/model1_2box/best.pt")
    ap.add_argument("--out-dir", default="training_v8_2box/outputs/model1_preds_500")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()
    set_seed(43); device = get_device()
    cfg = load_yaml(args.config); dcfg = cfg["data"]
    ck = load_checkpoint(resolve_path(args.model1_ckpt), map_location="cpu")
    model = build_model1(ck.get("config") or cfg)
    model.load_state_dict(ck["model_state_dict"])
    model.to(device).eval()
    data_dir = resolve_path(dcfg["data_dir"])
    labels_dir = resolve_path(dcfg.get("labels_dir", "dataset_v9_phase"))
    subset_file = resolve_path(dcfg.get("subset_file", "training_v8_ft500/subset_500.json"))
    out_dir = resolve_path(args.out_dir)
    for sp in args.splits:
        cache_split(model, cfg, sp, data_dir, labels_dir, subset_file, out_dir / f"{sp}.pt", device, args.batch_size)


if __name__ == "__main__":
    main()
