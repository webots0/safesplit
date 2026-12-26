"""v9 阶段感知 Model2 Stage B 迁移微调。

- 初始化：training_v8_ft500/outputs/model2_stageb/best_pred.pt（ft500 模型2 部署权重）
- 数据：500 条子集（train 400 / val 50 / test 50 = 80%）；每个任务帧按 phase_id 选择
  bbox（phase0=bbox_grasp，phase1=bbox_place）与对应阶段 Model1 预测缓存；
- 输出：training_v9_phase/outputs/model2_stageb/{best.pt,best_pred.pt,last.pt}
  按 val_pred_loss 选择 best_pred.pt 作为部署权重。

用法：
  python -u training_v9_phase/finetune_model2_phase.py \
      --config training_v9_phase/configs/model2_stageb_phase.yaml
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "training"
V8_DIR = ROOT / "training_v8"
V9_DIR = Path(__file__).resolve().parent
for _p in (str(TRAIN_DIR), str(V8_DIR), str(V9_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dataset_phase import PhaseModel2Dataset as Model2Dataset
from dataset_v8 import make_loader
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
    ap.add_argument("--config", default="training_v9_phase/configs/model2_stageb_phase.yaml")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-val", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--resume", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = load_yaml(args.config)
    set_seed(cfg.get("seed", 42))
    device = get_device()
    use_amp = bool(cfg["train"].get("amp", True)) and device.type == "cuda"
    dcfg = cfg["data"]
    mcfg = cfg["model2"]
    tcfg = cfg["train"]
    lcfg = cfg.get("loss", {})
    epochs = args.epochs if args.epochs is not None else int(tcfg["epochs"])
    data_dir = resolve_path(dcfg["data_dir"])
    phase_dir = resolve_path(dcfg.get("phase_dir", "dataset_v9_phase"))
    subset_file = resolve_path(dcfg.get("subset_file", "training_v8_ft500/subset_500.json"))
    pred_cache_dir = resolve_path(tcfg["pred_cache_dir"])
    print(f"[phase-stageB] device={device} amp={use_amp} subset={subset_file}", flush=True)

    # 预测缓存
    cache_paths = {sp: pred_cache_dir / f"{sp}.pt" for sp in ("train", "val", "test")}
    missing = [sp for sp, p in cache_paths.items() if sp in ("train", "val") and not p.exists()]
    if missing:
        raise FileNotFoundError(f"missing phase prediction cache for splits {missing} in {pred_cache_dir}; run cache_phase_preds.py first")
    preds = {sp: torch.load(str(p), map_location="cpu") for sp, p in cache_paths.items() if p.exists()}
    print(f"[phase-stageB] pred cache entries train={len(preds['train'])} val={len(preds['val'])}", flush=True)

    # 模型2 初始化权重（ft500 部署权重）
    init_path = resolve_path(tcfg["init_from"])
    m2_ckpt = load_checkpoint(init_path, map_location="cpu")
    class_w = m2_ckpt.get("class_weights")
    class_weights = torch.tensor(class_w, dtype=torch.float32, device=device) if class_w is not None else None

    train_ds = Model2Dataset(
        data_dir=data_dir, phase_dir=phase_dir, split="train", subset_file=subset_file,
        augment=True, seed=cfg.get("seed", 42),
        pred_cache=preds["train"], mix_prob=float(dcfg.get("mix_prob", 0.5)),
        noise_state=float(dcfg.get("noise_state", 0.02)),
        noise_safety=float(dcfg.get("noise_safety", 0.02)),
        noise_bbox=float(dcfg.get("noise_bbox", 0.01)), l_max=int(dcfg.get("l_max", 160)),
    )
    val_ds = Model2Dataset(
        data_dir=data_dir, phase_dir=phase_dir, split="val", subset_file=subset_file,
        augment=False, seed=cfg.get("seed", 42), l_max=int(dcfg.get("l_max", 160)),
    )
    val_pred_ds = Model2Dataset(
        data_dir=data_dir, phase_dir=phase_dir, split="val", subset_file=subset_file,
        augment=False, seed=cfg.get("seed", 42),
        pred_cache=preds["val"], mix_prob=1.0, l_max=int(dcfg.get("l_max", 160)),
    )
    if args.max_train > 0:
        train_ds.items = train_ds.items[:args.max_train]
    if args.max_val > 0:
        val_ds.items = val_ds.items[:args.max_val]
        val_pred_ds.items = val_pred_ds.items[:args.max_val]
    if class_weights is None:
        mode_counts = train_ds.get_mode_counts()
        freq = mode_counts.astype(np.float64) / max(1, mode_counts.sum())
        raw_w = 1.0 / np.maximum(freq, 1e-6)
        cw = raw_w / raw_w.mean()
        class_weights = torch.tensor(cw, dtype=torch.float32, device=device)
    print(f"[phase-stageB] train={len(train_ds)} val={len(val_ds)} train_ep={len(train_ds.episode_ids)} val_ep={len(val_ds.episode_ids)} mix_prob={dcfg.get('mix_prob', 0.5)}", flush=True)

    train_loader = make_loader(train_ds, batch_size=int(dcfg["batch_size"]), shuffle=True, num_workers=0)
    val_loader = make_loader(val_ds, batch_size=256, shuffle=False, num_workers=0)
    val_pred_loader = make_loader(val_pred_ds, batch_size=256, shuffle=False, num_workers=0)

    model = ActionChunkPolicy(
        d_model=int(mcfg["d_model"]), n_heads=int(mcfg.get("n_heads", 4)),
        dropout=float(mcfg["dropout"]), state_layers=int(mcfg.get("state_layers", 2)),
        safety_layers=int(mcfg.get("safety_layers", 1)), fusion_layers=int(mcfg.get("fusion_layers", 2)),
        decoder_layers=int(mcfg.get("decoder_layers", 2)), ffn=int(mcfg.get("ffn", 512)),
    ).to(device)
    model.load_state_dict(m2_ckpt["model_state_dict"])
    print(f"[phase-stageB] model2 params={count_parameters(model):,} init={init_path}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(tcfg["lr"]), weight_decay=float(tcfg.get("weight_decay", 0.01)))
    out_dir = resolve_path(tcfg["output_dir"] + (("_" + args.tag) if args.tag else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(cfg, out_dir / "config_used.json")
    log_path = out_dir / "train_log.jsonl"

    start_epoch = 0
    best_loss = 1e9; best_metrics = None; best_epoch = -1
    best_pred_loss = 1e9; best_pred_metrics = None; best_pred_epoch = -1
    if args.resume:
        last_path = out_dir / "last.pt"
        if not last_path.exists():
            raise FileNotFoundError(f"--resume but missing {last_path}")
        ck = load_checkpoint(last_path, map_location="cpu")
        model.load_state_dict(ck["model_state_dict"])
        if "optimizer_state_dict" in ck:
            optimizer.load_state_dict(ck["optimizer_state_dict"])
        start_epoch = int(ck.get("epoch", 0))
        best_epoch = int(ck.get("best_epoch", -1))
        best_pred_epoch = int(ck.get("best_pred_epoch", -1))
        best_loss = 1e9; best_pred_loss = 1e9; best_metrics = None; best_pred_metrics = None
        bp = out_dir / "best.pt"
        if bp.exists():
            bck = load_checkpoint(bp, map_location="cpu")
            best_epoch = int(bck.get("epoch", best_epoch)); best_metrics = bck.get("metrics")
            best_loss = float((best_metrics or {}).get("val_loss", 1e9))
        pp = out_dir / "best_pred.pt"
        if pp.exists():
            pck = load_checkpoint(pp, map_location="cpu")
            best_pred_epoch = int(pck.get("epoch", best_pred_epoch)); best_pred_metrics = pck.get("metrics")
            best_pred_loss = float((best_pred_metrics or {}).get("val_pred_loss", (best_pred_metrics or {}).get("val_loss", 1e9)))
    total_steps = max(1, len(train_loader)) * epochs
    scheduler = make_warmup_cosine_scheduler(optimizer, total_steps, warmup_ratio=float(tcfg.get("warmup_ratio", 0.05)))
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    if args.resume:
        if "scheduler_state_dict" in ck:
            scheduler.load_state_dict(ck["scheduler_state_dict"])
        last_lrs = scheduler.get_last_lr()
        for g, lr in zip(optimizer.param_groups, last_lrs):
            g["lr"] = float(lr)
        if "scaler_state_dict" in ck:
            try:
                scaler.load_state_dict(ck["scaler_state_dict"])
            except Exception:
                pass
        print(f"[phase-stageB] resume epoch={start_epoch} best_pred_epoch={best_pred_epoch}", flush=True)

    action_mean_t = torch.as_tensor(train_ds.action_mean, dtype=torch.float32, device=device)
    action_std_t = torch.as_tensor(train_ds.action_std, dtype=torch.float32, device=device)
    if not args.resume and log_path.exists():
        log_path.unlink()
    no_improve = 0
    patience = int(tcfg.get("early_stop_patience", 6))
    grad_clip = float(tcfg.get("grad_clip", 1.0))

    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_loss_sum = 0.0; train_n = 0
        for batch in train_loader:
            batch = move_batch(batch, device)
            with torch.cuda.amp.autocast(enabled=use_amp):
                out = model(batch["state_hist"], batch["safety_matrix"], batch["bbox"])
                losses = model2_loss(out, batch, action_mean_t, action_std_t, weights=lcfg, class_weights=class_weights)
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

        val_metrics = evaluate_model2(model, val_loader, device, train_ds.action_mean, train_ds.action_std,
                                      loss_weights=lcfg, class_weights=class_weights, amp=use_amp)
        val_pred_metrics = evaluate_model2(model, val_pred_loader, device, train_ds.action_mean, train_ds.action_std,
                                           loss_weights=lcfg, class_weights=class_weights, amp=use_amp)
        val_metrics_with_pred = {**val_metrics, "val_pred_loss": val_pred_metrics["val_loss"],
                                 "val_pred_dq_mae_rad": val_pred_metrics.get("dq_mae_rad", 0.0),
                                 "val_pred_mode_acc": val_pred_metrics.get("mode_acc", 0.0),
                                 "val_pred_force_mae_N": val_pred_metrics.get("force_mae_N", 0.0)}
        train_loss = train_loss_sum / max(1, train_n)
        rec = {"epoch": epoch + 1, "lr": optimizer.param_groups[0]["lr"], "train_loss": train_loss,
               **val_metrics_with_pred, "seconds": time.time() - t0}
        append_jsonl(rec, log_path)
        print(
            f"[phase-stageB ep {epoch+1:02d}/{epochs}] train_loss={train_loss:.4f} "
            f"val_loss={val_metrics['val_loss']:.4f} dq_mae={val_metrics.get('dq_mae_rad',0):.4f} "
            f"mode_acc={val_metrics.get('mode_acc',0):.3f} F_mae={val_metrics.get('force_mae_N',0):.3f} | "
            f"val_pred_loss={val_pred_metrics['val_loss']:.4f} pred_dq={val_pred_metrics.get('dq_mae_rad',0):.4f} ({rec['seconds']:.1f}s)",
            flush=True,
        )
        improved_gt = val_metrics["val_loss"] < best_loss
        improved_pred = val_pred_metrics["val_loss"] < best_pred_loss
        if improved_gt:
            best_loss = val_metrics["val_loss"]; best_epoch = epoch + 1; best_metrics = val_metrics_with_pred
            save_checkpoint(out_dir / "best.pt", model, optimizer, epoch + 1, cfg, metrics=val_metrics_with_pred,
                            extra={"train_loss": train_loss, "selection": "gt_val_loss", "class_weights": class_w.tolist() if class_w is not None else None})
        if improved_pred:
            best_pred_loss = val_pred_metrics["val_loss"]; best_pred_epoch = epoch + 1; best_pred_metrics = val_metrics_with_pred
            save_checkpoint(out_dir / "best_pred.pt", model, optimizer, epoch + 1, cfg, metrics=val_metrics_with_pred,
                            extra={"train_loss": train_loss, "selection": "pred_val_loss", "class_weights": class_w.tolist() if class_w is not None else None,
                                   "val_pred_metrics": val_pred_metrics})
        if improved_gt or improved_pred:
            no_improve = 0
        else:
            no_improve += 1
        save_checkpoint(out_dir / "last.pt", model, optimizer, epoch + 1, cfg, metrics=val_metrics_with_pred,
                        extra={"train_loss": train_loss, "scheduler_state_dict": scheduler.state_dict(),
                               "scaler_state_dict": scaler.state_dict(), "best_epoch": best_epoch,
                               "best_loss": best_loss, "best_pred_epoch": best_pred_epoch,
                               "best_pred_val_loss": best_pred_loss})
        if no_improve >= patience:
            print(f"[phase-stageB] early stop at epoch {epoch+1} (best {best_epoch}, best_pred {best_pred_epoch})")
            break

    summary = {
        "best_epoch": best_epoch, "best_val_loss": best_loss, "best_metrics": best_metrics,
        "best_pred_epoch": best_pred_epoch, "best_pred_val_loss": best_pred_loss, "best_pred_metrics": best_pred_metrics,
        "output_dir": str(out_dir), "init_from": str(init_path), "subset_file": str(subset_file),
    }
    save_json(summary, out_dir / "summary.json")
    print("[phase-stageB] done:", summary, flush=True)


if __name__ == "__main__":
    main()
