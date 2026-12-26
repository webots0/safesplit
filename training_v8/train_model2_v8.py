"""Phase A2 (v8)：训练模型 2 Stage A（ActionChunkPolicy，dataset_v8 1000 条；60 epochs）
用法:
  python training_v8/train_model2_v8.py \
      --config training_v8/configs/model2_stagea.yaml
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

TRAIN_DIR = Path(__file__).resolve().parents[1] / "training"
V4_DIR = Path(__file__).resolve().parent
for _p in (str(TRAIN_DIR), str(V4_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dataset_v8 import Model2DatasetV8 as Model2Dataset, make_loader
from losses.losses import model2_loss
from models.model2 import ActionChunkPolicy
from utils.checkpoint import load_checkpoint, save_checkpoint
from utils.common import append_jsonl, load_yaml, resolve_path, save_json, set_seed
from utils.eval_utils import evaluate_model2
from utils.train_utils import (
    count_parameters,
    get_device,
    make_warmup_cosine_scheduler,
    move_batch,
)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="training_v8/configs/model2_stagea.yaml")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-val", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--resume", action="store_true", help="从输出目录 last.pt 继续训练")
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = load_yaml(args.config)
    set_seed(cfg.get("seed", 42))
    device = get_device()
    use_amp = bool(cfg["train"].get("amp", True)) and device.type == "cuda"
    print(f"[model2] device={device} amp={use_amp} torch={torch.__version__}")

    dcfg = cfg["data"]
    mcfg = cfg["model2"]
    tcfg = cfg["train"]
    lcfg = cfg.get("loss", {})
    epochs = args.epochs if args.epochs is not None else int(tcfg["epochs"])
    batch_size = args.batch_size if args.batch_size is not None else int(dcfg["batch_size"])
    data_dir = resolve_path(dcfg["data_dir"])
    augment = bool(dcfg.get("augment", True)) and not args.no_aug

    train_ds = Model2Dataset(
        data_dir=data_dir, split="train", augment=augment, seed=cfg.get("seed", 42),
        noise_state=float(dcfg.get("noise_state", 0.02)),
        noise_safety=float(dcfg.get("noise_safety", 0.01)),
        noise_bbox=float(dcfg.get("noise_bbox", 0.005)),
    )
    val_ds = Model2Dataset(data_dir=data_dir, split="val", augment=False, seed=cfg.get("seed", 42))
    if args.max_train > 0:
        train_ds.items = train_ds.items[:args.max_train]
    if args.max_val > 0:
        val_ds.items = val_ds.items[:args.max_val]
    print(f"[data] train={len(train_ds)} val={len(val_ds)} (non-terminal frames)")

    train_loader = make_loader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = make_loader(val_ds, batch_size=max(batch_size, 256), shuffle=False, num_workers=0)

    # 依据训练集夹爪模式频率计算类别权重
    mode_counts = train_ds.get_mode_counts()
    freq = mode_counts.astype(np.float64) / max(1, mode_counts.sum())
    raw_w = 1.0 / np.maximum(freq, 1e-6)
    class_w = raw_w / raw_w.mean()
    class_weights = torch.tensor(class_w, dtype=torch.float32, device=device)
    print(f"[data] mode counts={mode_counts.tolist()} class_weights={class_w.round(3).tolist()}")

    model = ActionChunkPolicy(
        d_model=int(mcfg["d_model"]),
        n_heads=int(mcfg.get("n_heads", 4)),
        dropout=float(mcfg["dropout"]),
        state_layers=int(mcfg.get("state_layers", 2)),
        safety_layers=int(mcfg.get("safety_layers", 1)),
        fusion_layers=int(mcfg.get("fusion_layers", 2)),
        decoder_layers=int(mcfg.get("decoder_layers", 2)),
        ffn=int(mcfg.get("ffn", 512)),
    ).to(device)
    print(f"[model2] params total={count_parameters(model):,}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(tcfg["lr"]),
        weight_decay=float(tcfg.get("weight_decay", 0.01)),
    )
    out_dir = resolve_path(tcfg["output_dir"] + (("_" + args.tag) if args.tag else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(cfg, out_dir / "config_used.json")
    log_path = out_dir / "train_log.jsonl"
    best_name = "stageA_best.pt" if "stageb" not in str(out_dir).lower() else "best.pt"

    start_epoch = 0
    best_loss = 1e9
    best_metrics = None
    best_epoch = -1
    if args.resume:
        last_path = out_dir / "last.pt"
        if not last_path.exists():
            raise FileNotFoundError(f"--resume but missing {last_path}")
        ck = load_checkpoint(last_path, map_location="cpu")
        model.load_state_dict(ck["model_state_dict"])
        if "optimizer_state_dict" in ck:
            optimizer.load_state_dict(ck["optimizer_state_dict"])
        start_epoch = int(ck.get("epoch", 0))
        best_path = out_dir / best_name
        if best_path.exists():
            bck = load_checkpoint(best_path, map_location="cpu")
            best_epoch = int(bck.get("epoch", -1))
            best_metrics = bck.get("metrics")
            best_loss = float((best_metrics or {}).get("val_loss", 1e9))
        else:
            best_epoch = start_epoch
            best_metrics = ck.get("metrics")
            best_loss = float((best_metrics or {}).get("val_loss", 1e9))
        print(f"[model2] resume from epoch {start_epoch} best_epoch={best_epoch} best_val_loss={best_loss:.4f}", flush=True)
    elif log_path.exists():
        log_path.unlink()

    remaining_epochs = max(1, epochs - start_epoch)
    steps_per_epoch = max(1, len(train_loader))
    total_steps = steps_per_epoch * remaining_epochs
    scheduler = make_warmup_cosine_scheduler(
        optimizer, total_steps, warmup_ratio=(0.0 if args.resume else float(tcfg.get("warmup_ratio", 0.05))),
    )
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    action_mean_t = torch.as_tensor(train_ds.action_mean, dtype=torch.float32, device=device)
    action_std_t = torch.as_tensor(train_ds.action_std, dtype=torch.float32, device=device)

    no_improve = 0
    patience = int(tcfg.get("early_stop_patience", 15))
    grad_clip = float(tcfg.get("grad_clip", 1.0))

    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_loss_sum = 0.0
        train_n = 0
        for batch in train_loader:
            batch = move_batch(batch, device)
            with torch.cuda.amp.autocast(enabled=use_amp):
                out = model(batch["state_hist"], batch["safety_matrix"], batch["bbox"])
                losses = model2_loss(
                    out, batch, action_mean_t, action_std_t,
                    weights=lcfg, class_weights=class_weights,
                )
                loss = losses["total"]
            B = batch["state_hist"].size(0)
            train_loss_sum += float(loss.item()) * B
            train_n += B
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

        val_metrics = evaluate_model2(
            model, val_loader, device, train_ds.action_mean, train_ds.action_std,
            loss_weights=lcfg, class_weights=class_weights, amp=use_amp,
        )
        train_loss = train_loss_sum / max(1, train_n)
        rec = {
            "epoch": epoch + 1,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": train_loss,
            **val_metrics,
            "seconds": time.time() - t0,
        }
        append_jsonl(rec, log_path)
        print(
            f"[ep {epoch+1:03d}/{epochs}] lr={rec['lr']:.2e} train_loss={train_loss:.4f} "
            f"val_loss={val_metrics['val_loss']:.4f} dq_mae={val_metrics.get('dq_mae_rad', 0):.4f} "
            f"mode_acc={val_metrics.get('mode_acc', 0):.3f} mode_f1={val_metrics.get('mode_macro_f1', 0):.3f} "
            f"gap_mae={val_metrics.get('dgap_mae_m', 0):.4f} F_mae={val_metrics.get('force_mae_N', 0):.3f} "
            f"({rec['seconds']:.1f}s)"
        )

        save_checkpoint(
            out_dir / "last.pt", model, optimizer, epoch + 1, cfg,
            metrics=val_metrics, extra={"train_loss": train_loss, "class_weights": class_w.tolist()},
        )
        if val_metrics["val_loss"] < best_loss:
            best_loss = val_metrics["val_loss"]
            best_epoch = epoch + 1
            best_metrics = val_metrics
            save_checkpoint(
                out_dir / best_name, model, optimizer, epoch + 1, cfg, metrics=val_metrics,
                extra={"train_loss": train_loss, "class_weights": class_w.tolist()},
            )
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"[model2] early stop at epoch {epoch+1} (best epoch {best_epoch}, val_loss={best_loss:.4f})")
                break

    summary = {
        "best_epoch": best_epoch,
        "best_val_loss": best_loss,
        "best_metrics": best_metrics,
        "mode_counts": mode_counts.tolist(),
        "class_weights": class_w.tolist(),
        "output_dir": str(out_dir),
    }
    save_json(summary, out_dir / "summary.json")
    print("[model2] done:", summary)


if __name__ == "__main__":
    main()
