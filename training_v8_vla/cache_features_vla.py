"""缓存冻结视觉-语言-动作历史 backbone 在 500 子集上的中间特征，用于高效训练统一 VLA 动作/融合 Transformer。

输出目录：training_v8_vla/outputs/vla_feats_500/{train,val,test}.pt
每个样本 key='ep:f'：
  video_tokens [12,256] float16
  z [256] float16
  safety [12,5] float32
  bbox [4] float32 (抓取框)
  bbox_place [4] float32
  done_logit scalar float32
"""
import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "training"), str(ROOT / "training_v8"), str(ROOT / "training_v8_ft500"),
           str(ROOT / "training_v8_2box"), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dataset_2box import Model1Dataset2Box
from dataset_v8 import make_loader
from model_vla import build_vla_model
from utils.checkpoint import load_checkpoint
from utils.common import load_yaml, resolve_path, set_seed
from utils.train_utils import get_device, move_batch


@torch.no_grad()
def cache_split(model, cfg, split, data_dir, labels_dir, subset_file, out_path, device, batch_size=32):
    ds = Model1Dataset2Box(
        data_dir=data_dir, split=split, labels_dir=labels_dir, subset_file=subset_file,
        augment=False, seed=cfg.get("seed", 43), l_max=int(cfg["model1"].get("l_max", 160)),
    )
    loader = make_loader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval()
    preds = {}
    t0 = time.time()
    use_amp = device.type == "cuda"
    for batch in loader:
        batch = move_batch(batch, device)
        with torch.cuda.amp.autocast(enabled=use_amp):
            feats = model.base_forward_features(
                batch["video"], batch["instruction_id"], batch["action_hist"], batch["hist_mask"]
            )
        vt = feats["video_tokens"].detach().float().cpu().half()
        z = feats["z"].detach().float().cpu().half()
        safety = feats["safety"].detach().float().cpu()
        bg = feats["bbox"].detach().float().cpu()
        bp = feats["bbox_place"].detach().float().cpu()
        done = feats["done_logit"].detach().float().cpu()
        meta = batch["meta"]
        ep_ids = meta["episode_id"]
        frames = meta["frame_index"]
        if torch.is_tensor(frames):
            frames = frames.tolist()
        if isinstance(ep_ids, str):
            ep_ids = [ep_ids]
        for i in range(len(ep_ids)):
            f = int(frames[i])
            preds[f"{ep_ids[i]}:{f}"] = {
                "video_tokens": vt[i].clone(),
                "z": z[i].clone(),
                "safety": safety[i].clone(),
                "bbox": bg[i].clone(),
                "bbox_place": bp[i].clone(),
                "done_logit": done[i].clone(),
            }
    out_path = Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(preds, str(out_path))
    print(f"[vla-cache] split={split} samples={len(preds)} episodes={len(ds.episode_ids)} "
          f"time={time.time()-t0:.1f}s -> {out_path}", flush=True)
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="training_v8_vla/configs/vla.yaml")
    ap.add_argument("--model1-ckpt", default="training_v8_2box/outputs/model1_2box/best.pt")
    ap.add_argument("--out-dir", default="training_v8_vla/outputs/vla_feats_500")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()
    set_seed(43); device = get_device()
    cfg = load_yaml(args.config); dcfg = cfg["data"]
    ck = load_checkpoint(resolve_path(args.model1_ckpt), map_location="cpu")
    mcfg = ck.get("config") or cfg
    # 合并配置，保证 model1 参数完整
    cfg_use = dict(cfg)
    cfg_use["model1"] = dict(mcfg.get("model1", cfg.get("model1", {})))
    model = build_vla_model(cfg_use)
    sd = ck["model_state_dict"]
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"[vla-cache] loaded model1={resolve_path(args.model1_ckpt)} missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    model.to(device).eval()
    data_dir = resolve_path(dcfg["data_dir"])
    labels_dir = resolve_path(dcfg.get("labels_dir", "dataset_v9_phase"))
    subset_file = resolve_path(dcfg.get("subset_file", "training_v8_ft500/subset_500.json"))
    out_dir = resolve_path(args.out_dir)
    for sp in args.splits:
        cache_split(model, cfg_use, sp, data_dir, labels_dir, subset_file, out_dir / f"{sp}.pt", device, args.batch_size)


if __name__ == "__main__":
    main()
