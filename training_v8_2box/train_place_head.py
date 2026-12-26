"""双框模型 1 的放置区 bbox 头训练（快速：冻结骨干，仅训练 high-res 放置框头）。

模型 1 双框版的抓取框/安全/门控/done 沿用 training_v8_ft500/outputs/model1/best.pt；
新增的放置区框头使用 frame_encoder.block1 (32×32) 当前帧特征 + 热图 soft-argmax + 宽高回归，
在 500 条子集（train 400 / val 50 / test 50 = 80%/10%/10%）的 dataset_v9_phase bbox_place 标签上训练。
训练完成后把完整双框模型保存到 training_v8_2box/outputs/model1_2box/best.pt。

用法:
  python -u training_v8_2box/train_place_head.py \
      --config training_v8_2box/configs/model1_2box.yaml
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "training"
V8_DIR = ROOT / "training_v8"
FT_DIR = ROOT / "training_v8_ft500"
B2_DIR = Path(__file__).resolve().parent
for _p in (str(TRAIN_DIR), str(V8_DIR), str(FT_DIR), str(B2_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dataset_2box import get_phase_labels
from dataset_v8 import FrameStoreV8, get_decisions, make_loader
from losses.metrics import compute_bbox_metrics
from losses_2box import _bbox_loss
from model1_two_box import SafetyWorldModelTwoBox
from utils.checkpoint import load_checkpoint, save_checkpoint
from utils.common import append_jsonl, load_yaml, resolve_path, save_json, set_seed
from utils.train_utils import count_parameters, get_device, make_warmup_cosine_scheduler


class PlaceFrameDataset(Dataset):
    """只读取当前帧 f（不加载 12 帧视频），用于快速训练放置区 bbox 头。"""
    def __init__(self, data_dir, labels_dir, subset_file, split, augment=False, seed=43):
        self.data_dir = resolve_path(data_dir)
        self.labels_dir = resolve_path(labels_dir)
        with open(resolve_path(subset_file), "r", encoding="utf-8") as f:
            sub = __import__("json").load(f)
        self.episode_ids = list(sub.get(split, []))
        self.augment = bool(augment)
        self.rng = np.random.RandomState(seed)
        self.frame_store = FrameStoreV8(self.data_dir)
        self.items = []
        for ep_id in self.episode_ids:
            dec = get_decisions(self.data_dir, ep_id)
            ts = int(dec["timeline"]["task_start_frame"])
            n = len(dec["arrays"]["times"])
            for f in range(ts, n):
                self.items.append((ep_id, f))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        ep_id, f = self.items[idx]
        img = np.asarray(self.frame_store.get_view(ep_id, f, 0), dtype=np.uint8)  # [128,128,3]
        x = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        if self.augment:
            gain = 1.0 + float(self.rng.uniform(-0.08, 0.08))
            bias = float(self.rng.uniform(-0.03, 0.03))
            x = torch.clamp(x * gain + bias, 0.0, 1.0)
        x = (x - 0.5) / 0.5
        la = get_phase_labels(self.labels_dir, ep_id)["arrays"]
        bp = np.asarray(la["bbox_place"][f], dtype=np.float32)
        return {
            "frame": x,
            "bbox_place": torch.from_numpy(bp),
            "bbox_place_valid": torch.tensor(float(la["bbox_place_valid"][f]), dtype=torch.float32),
            "bbox_place_visible": torch.tensor(float(la["bbox_place_visible"][f]), dtype=torch.float32),
            "meta": {"episode_id": ep_id, "frame_index": f},
        }


def build_model(cfg):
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



def place_head_loss(model, frame, bbox_gt, valid, visible, beta=0.05, vis_min=0.2, vis_power=1.0, sigma=0.04):
    po = model.place_forward(frame)
    pred = po["bbox_place"]
    heat = po["heat_logits"].squeeze(1)                       # [B,H,W]
    B, H, W = heat.shape
    cx_t = (bbox_gt[:, 0] + bbox_gt[:, 2]) * 0.5
    cy_t = (bbox_gt[:, 1] + bbox_gt[:, 3]) * 0.5
    xs = (torch.arange(W, device=heat.device, dtype=heat.dtype) + 0.5) / W
    ys = (torch.arange(H, device=heat.device, dtype=heat.dtype) + 0.5) / H
    dx = xs.view(1, 1, W) - cx_t.view(B, 1, 1)
    dy = ys.view(1, H, 1) - cy_t.view(B, 1, 1)
    target = torch.exp(-(dx * dx + dy * dy) / (2.0 * sigma * sigma))
    heat_loss = F.binary_cross_entropy_with_logits(heat, target, reduction="mean")
    tw = (bbox_gt[:, 2] - bbox_gt[:, 0]).clamp(min=0.005)
    th = (bbox_gt[:, 3] - bbox_gt[:, 1]).clamp(min=0.005)
    size_loss = F.smooth_l1_loss(po["bw"], tw, reduction="mean", beta=0.02) + \
                F.smooth_l1_loss(po["bh"], th, reduction="mean", beta=0.02)
    bbox_loss = _bbox_loss(pred, bbox_gt, valid, visible, beta, vis_min, vis_power)
    total = bbox_loss + 0.5 * heat_loss + 0.5 * size_loss
    return total, {"bbox": bbox_loss.detach(), "heat": heat_loss.detach(), "size": size_loss.detach()}

def move(batch, device):
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


@torch.no_grad()
def evaluate(model, loader, device, beta=0.05, vis_min=0.2, vis_power=1.0, amp=False):
    model.eval()
    total_loss, total_n = 0.0, 0
    preds, gts, valids = [], [], []
    for batch in loader:
        batch = move(batch, device)
        frame = batch["frame"]
        with torch.cuda.amp.autocast(enabled=amp and device.type == "cuda"):
            loss, _parts = place_head_loss(model, frame, batch["bbox_place"], batch["bbox_place_valid"],
                                           batch["bbox_place_visible"], beta, vis_min, vis_power)
            pred = model.predict_bbox_place_from_frame(frame)
        B = frame.size(0)
        total_loss += float(loss.detach().item()) * B
        total_n += B
        preds.append(pred.detach().float().cpu().numpy())
        gts.append(batch["bbox_place"].detach().float().cpu().numpy())
        valids.append(batch["bbox_place_valid"].detach().float().cpu().numpy())
    preds = np.concatenate(preds, 0); gts = np.concatenate(gts, 0); valids = np.concatenate(valids, 0)
    m = compute_bbox_metrics(preds, gts, valids)
    return {
        "val_loss": total_loss / max(1, total_n),
        "place_bbox_miou": m["bbox_miou"],
        "place_bbox_mae_px": m["bbox_mae_px"],
        "place_bbox_center_err_px": m["bbox_center_err_px"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="training_v8_2box/configs/model1_2box.yaml")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--tag", default="")
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-val", type=int, default=0)
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    set_seed(cfg.get("seed", 43))
    device = get_device()
    use_amp = device.type == "cuda"
    dcfg = cfg["data"]; tcfg = cfg["train"]; mcfg = cfg["model1"]; lcfg = cfg["loss"]
    data_dir = resolve_path(dcfg["data_dir"])
    labels_dir = resolve_path(dcfg.get("labels_dir", "dataset_v9_phase"))
    subset_file = resolve_path(dcfg.get("subset_file", "training_v8_ft500/subset_500.json"))
    print(f"[place-head] device={device} amp={use_amp} epochs={args.epochs}", flush=True)

    train_ds = PlaceFrameDataset(data_dir, labels_dir, subset_file, "train", augment=True, seed=cfg.get("seed", 43))
    val_ds = PlaceFrameDataset(data_dir, labels_dir, subset_file, "val", augment=False, seed=cfg.get("seed", 43))
    if args.max_train > 0: train_ds.items = train_ds.items[:args.max_train]
    if args.max_val > 0: val_ds.items = val_ds.items[:args.max_val]
    print(f"[place-head] train={len(train_ds)} val={len(val_ds)} train_episodes={len(train_ds.episode_ids)} val_episodes={len(val_ds.episode_ids)}", flush=True)
    train_loader = make_loader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = make_loader(val_ds, batch_size=max(256, args.batch_size), shuffle=False, num_workers=0)

    model = build_model(cfg)
    init_from = tcfg.get("init_from")
    if init_from:
        ck0 = load_checkpoint(resolve_path(init_from), map_location="cpu")
        sd0 = ck0.get("model_state_dict", ck0)
        cur = model.state_dict(); matched = 0
        for k, v in sd0.items():
            if k in cur and tuple(cur[k].shape) == tuple(v.shape):
                cur[k].copy_(v); matched += 1
        print(f"[place-head] base init={resolve_path(init_from)} matched={matched}/{len(sd0)} (place head randomly initialized)", flush=True)
    model.to(device)
    # 冻结除 place_conv / place_size_head 外的全部参数
    for n, p in model.named_parameters():
        p.requires_grad = n.startswith("place_encoder.") or n.startswith("place_conv.") or n.startswith("place_size_head.")
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"[place-head] total_params={count_parameters(model):,} trainable_place_params={count_parameters(model, trainable_only=True):,}", flush=True)
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=float(tcfg.get("weight_decay", 0.02)))
    steps_per_epoch = max(1, len(train_loader))
    scheduler = make_warmup_cosine_scheduler(optimizer, steps_per_epoch * args.epochs, warmup_ratio=0.05)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    out_dir = resolve_path("training_v8_2box/outputs/model1_2box" + (("_" + args.tag) if args.tag else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(cfg, out_dir / "config_used.json")
    save_json({"init_from": str(init_from), "subset_file": str(subset_file), "labels_dir": str(labels_dir),
               "train_samples": len(train_ds), "val_samples": len(val_ds)}, out_dir / "place_meta.json")
    log_path = out_dir / "place_train_log.jsonl"
    if log_path.exists(): log_path.unlink()

    best_loss = 1e9; best_epoch = -1; best_metrics = None
    for epoch in range(args.epochs):
        t0 = time.time()
        model.eval()  # 冻结 backbone 的 eval 行为；place head 无 dropout/BN 依赖
        optimizer.zero_grad(set_to_none=True)
        loss_sum, n_sum = 0.0, 0
        for batch in train_loader:
            batch = move(batch, device)
            frame = batch["frame"]
            with torch.cuda.amp.autocast(enabled=use_amp):
                loss, _parts = place_head_loss(model, frame, batch["bbox_place"], batch["bbox_place_valid"],
                                               batch["bbox_place_visible"], float(lcfg.get("bbox_beta", 0.05)),
                                               float(lcfg.get("bbox_vis_min", 0.2)), float(lcfg.get("bbox_vis_power", 1.0)))
            B = frame.size(0)
            loss_sum += float(loss.detach().item()) * B; n_sum += B
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
            scheduler.step()
        val_metrics = evaluate(model, val_loader, device, float(lcfg.get("bbox_beta", 0.05)),
                               float(lcfg.get("bbox_vis_min", 0.2)), float(lcfg.get("bbox_vis_power", 1.0)), amp=use_amp)
        rec = {"epoch": epoch + 1, "lr": optimizer.param_groups[0]["lr"], "train_loss": loss_sum / max(1, n_sum),
               **val_metrics, "seconds": time.time() - t0}
        append_jsonl(rec, log_path)
        print(f"[place ep {epoch+1:02d}/{args.epochs}] lr={rec['lr']:.2e} train={rec['train_loss']:.4f} val={val_metrics['val_loss']:.4f} "
              f"mIoU={val_metrics['place_bbox_miou']:.4f} center={val_metrics['place_bbox_center_err_px']:.3f}px ({rec['seconds']:.1f}s)", flush=True)
        if val_metrics["val_loss"] < best_loss:
            best_loss = val_metrics["val_loss"]; best_epoch = epoch + 1; best_metrics = val_metrics
            # 保存完整双框模型（供 cache_preds / 服务端直接加载）
            save_checkpoint(out_dir / "best.pt", model, None, epoch + 1, cfg, metrics=val_metrics,
                            extra={"train_loss": rec["train_loss"], "selection": "place_val_loss",
                                   "place_head_only": True, "init_from": str(init_from)})
            save_checkpoint(out_dir / "place_head_best.pt", model, None, epoch + 1, cfg, metrics=val_metrics,
                            extra={"train_loss": rec["train_loss"], "selection": "place_val_loss"})
    # 保存最后权重（完整模型）
    save_checkpoint(out_dir / "last.pt", model, None, args.epochs, cfg, metrics=best_metrics or {},
                    extra={"best_epoch": best_epoch, "best_metrics": best_metrics})
    summary = {"best_epoch": best_epoch, "best_val_loss": best_loss, "best_metrics": best_metrics,
               "epochs": args.epochs, "output_dir": str(out_dir), "trainable_place_params": count_parameters(model, trainable_only=True)}
    save_json(summary, out_dir / "summary.json")
    print("[place-head] done:", summary, flush=True)


if __name__ == "__main__":
    main()
