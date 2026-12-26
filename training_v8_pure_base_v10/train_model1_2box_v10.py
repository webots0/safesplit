"""模型 1 双框训练（v8-2box）：从 training_v8_ft500/outputs/model1/best.pt 初始化，
在 dataset_v8 500 条子集（train 400 / val 50 / test 50 = 80% 训练）上训练双框模型 1：同时输出 bbox_grasp 与 bbox_place。

新损失见 losses_model1_ft500.py：
  L = w_safety * SmoothL1(safety)
    + w_threshold * BCE(threshold_logits, soft_label((0.95 - safety_gt)/tau))
    + w_gate * BCE(pred_safety_gate_logit, soft_label((0.95 - min_col_mean_gt)/tau))
    + w_bbox * visibility_weighted(SmoothL1 + GIoU)
    + w_done * BCE(done, label_smoothing)

用法（项目根目录）:
  python -u training_v8_2box/train_model1_2box.py \
      --config training_v8_2box/configs/model1_2box.yaml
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
FT_DIR = ROOT / "training_v8_ft500"
B2_DIR = ROOT / "training_v8_2box"
for _p in (str(TRAIN_DIR), str(V8_DIR), str(FT_DIR), str(B2_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dataset_2box import Model1Dataset2Box as Model1Dataset
from dataset_v8 import make_loader
from losses.metrics import (
    compute_bbox_metrics,
    compute_done_metrics,
    compute_gate_metrics,
    compute_safety_metrics,
)
from losses_2box import model1_loss_2box
from model1_two_box import SafetyWorldModelTwoBox as SafetyWorldModel
from utils.checkpoint import load_checkpoint, save_checkpoint
from utils.common import append_jsonl, load_yaml, resolve_path, save_json, set_seed
from utils.train_utils import (
    count_parameters,
    get_device,
    make_warmup_cosine_scheduler,
    move_batch,
)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="training_v8_2box/configs/model1_2box.yaml")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-val", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--subset-file", default=None, help="覆盖配置中的 500 条子集划分 JSON")
    ap.add_argument("--resume", action="store_true", help="从输出目录 last.pt 续训")
    return ap.parse_args()


def base_loss_weights(lcfg):
    return {k: float(lcfg.get(k, 1.0 if k == "bbox_place" else 0.0)) for k in ("safety", "threshold", "gate", "bbox", "bbox_place", "done")}


def loss_kwargs_from_cfg(lcfg):
    return {
        "tau_thr": float(lcfg.get("tau_thr", 0.005)),
        "tau_gate": float(lcfg.get("tau_gate", 0.005)),
        "gate_target": str(lcfg.get("gate_target", "soft")),
        "bbox_beta": float(lcfg.get("bbox_beta", 0.05)),
        "bbox_vis_min": float(lcfg.get("bbox_vis_min", 0.2)),
        "bbox_vis_power": float(lcfg.get("bbox_vis_power", 1.0)),
        "done_label_smoothing": float(lcfg.get("done_label_smoothing", 0.0)),
    }


def epoch_loss_weights(base_weights, lcfg, epoch, epochs):
    """后段对 threshold / gate 辅助项做线性衰减；safety/bbox/done 保持不变。"""
    frac = float(epoch) / max(1, int(epochs))
    start = float(lcfg.get("decay_start_frac", 0.6))
    if frac <= start:
        return dict(base_weights)
    p = min(1.0, (frac - start) / max(1e-6, 1.0 - start))
    w = dict(base_weights)
    w["threshold"] = base_weights["threshold"] * (1.0 - p) + float(lcfg.get("threshold_min_weight", 0.2)) * p
    w["gate"] = base_weights["gate"] * (1.0 - p) + float(lcfg.get("gate_min_weight", 0.03)) * p
    return w


@torch.no_grad()
def evaluate_model1_ft(model, loader, device, loss_kwargs, weights, amp=False):
    model.eval()
    total_loss_sum = 0.0
    total_n = 0
    comp_sums = {}
    preds_safety, gts_safety, masks = [], [], []
    preds_bbox, gts_bbox, bbox_valids = [], [], []
    preds_bbox_p, gts_bbox_p, bbox_valids_p = [], [], []
    done_logits, done_labels = [], []
    gate_labels, gate_masks = [], []

    for batch in loader:
        batch = move_batch(batch, device)
        B = batch["video"].size(0)
        with torch.cuda.amp.autocast(enabled=amp and device.type == "cuda"):
            out = model(
                batch["video"], batch["instruction_id"],
                batch["action_hist"], batch["hist_mask"],
            )
        losses = model1_loss_2box(out, batch, weights=weights, **loss_kwargs)
        total_loss_sum += float(losses["total"].detach().item()) * B
        total_n += B
        for k in ("safety", "threshold", "gate", "bbox", "bbox_place", "done"):
            comp_sums[k] = comp_sums.get(k, 0.0) + float(losses[k].detach().item()) * B

        preds_safety.append(out["safety"].detach().float().cpu().numpy())
        gts_safety.append(batch["safety"].detach().float().cpu().numpy())
        masks.append(batch["safety_mask"].detach().float().cpu().numpy())
        preds_bbox.append(out["bbox"].detach().float().cpu().numpy())
        gts_bbox.append(batch["bbox_grasp"].detach().float().cpu().numpy())
        bbox_valids.append(batch["bbox_grasp_valid"].detach().float().cpu().numpy())
        preds_bbox_p.append(out["bbox_place"].detach().float().cpu().numpy())
        gts_bbox_p.append(batch["bbox_place"].detach().float().cpu().numpy())
        bbox_valids_p.append(batch["bbox_place_valid"].detach().float().cpu().numpy())
        done_logits.append(out["done_logit"].detach().float().cpu().numpy())
        done_labels.append(batch["done_now"].detach().float().cpu().numpy())
        gate_labels.append(batch["gate_label"].detach().float().cpu().numpy())
        gate_masks.append(batch["gate_mask"].detach().float().cpu().numpy())

    preds_safety = np.concatenate(preds_safety, axis=0)
    gts_safety = np.concatenate(gts_safety, axis=0)
    masks = np.concatenate(masks, axis=0)
    preds_bbox = np.concatenate(preds_bbox, axis=0)
    gts_bbox = np.concatenate(gts_bbox, axis=0)
    bbox_valids = np.concatenate(bbox_valids, axis=0)
    preds_bbox_p = np.concatenate(preds_bbox_p, axis=0)
    gts_bbox_p = np.concatenate(gts_bbox_p, axis=0)
    bbox_valids_p = np.concatenate(bbox_valids_p, axis=0)
    done_logits = np.concatenate(done_logits, axis=0)
    done_labels = np.concatenate(done_labels, axis=0)
    gate_labels = np.concatenate(gate_labels, axis=0)
    gate_masks = np.concatenate(gate_masks, axis=0)

    metrics = {
        "val_loss": total_loss_sum / max(1, total_n),
        "val_safety_loss": comp_sums.get("safety", 0.0) / max(1, total_n),
        "val_threshold_loss": comp_sums.get("threshold", 0.0) / max(1, total_n),
        "val_gate_loss": comp_sums.get("gate", 0.0) / max(1, total_n),
        "val_bbox_loss": comp_sums.get("bbox", 0.0) / max(1, total_n),
        "val_bbox_place_loss": comp_sums.get("bbox_place", 0.0) / max(1, total_n),
        "val_done_loss": comp_sums.get("done", 0.0) / max(1, total_n),
    }
    metrics.update(compute_safety_metrics(preds_safety, gts_safety, masks))
    metrics.update(compute_gate_metrics(preds_safety, masks, gate_labels, gate_masks, threshold=0.95))
    metrics.update(compute_bbox_metrics(preds_bbox, gts_bbox, bbox_valids))
    pm = compute_bbox_metrics(preds_bbox_p, gts_bbox_p, bbox_valids_p)
    metrics.update({f"place_{k}": v for k, v in pm.items()})
    metrics.update(compute_done_metrics(done_logits, done_labels))
    return metrics


def main():
    args = parse_args()
    cfg = load_yaml(args.config)
    set_seed(cfg.get("seed", 43))
    device = get_device()
    use_amp = bool(cfg["train"].get("amp", True)) and device.type == "cuda"
    print(f"[2box] device={device} amp={use_amp} torch={torch.__version__}", flush=True)

    dcfg = cfg["data"]
    mcfg = cfg["model1"]
    tcfg = cfg["train"]
    lcfg = cfg["loss"]
    epochs = args.epochs if args.epochs is not None else int(tcfg["epochs"])
    batch_size = args.batch_size if args.batch_size is not None else int(dcfg["batch_size"])
    grad_accum = max(1, int(dcfg.get("grad_accum", 1)))
    num_workers = int(dcfg.get("num_workers", 0))
    data_dir = resolve_path(dcfg["data_dir"])
    subset_file = resolve_path(args.subset_file or dcfg.get("subset_file", "training_v8_ft500/subset_500.json"))
    frame_stride = max(1, int(dcfg.get("frame_stride", 1)))
    l_max = max(1, int(mcfg.get("l_max", dcfg.get("l_max", 160))))

    loss_kwargs = loss_kwargs_from_cfg(lcfg)
    base_weights = base_loss_weights(lcfg)
    print(f"[2box] loss_kwargs={loss_kwargs} base_weights={base_weights}", flush=True)

    labels_dir = resolve_path(dcfg.get("labels_dir", "dataset_v9_phase"))
    frame_cache_dir = resolve_path(dcfg["frame_cache_dir"]) if dcfg.get("frame_cache_dir") else None
    train_ds = Model1Dataset(
        data_dir=data_dir, split="train", subset_file=subset_file, labels_dir=labels_dir,
        augment=(bool(dcfg.get("augment", True)) and not args.no_aug),
        seed=cfg.get("seed", 43), frame_stride=frame_stride, l_max=l_max,
        frame_cache_dir=frame_cache_dir,
    )
    val_ds = Model1Dataset(
        data_dir=data_dir, split="val", subset_file=subset_file, labels_dir=labels_dir,
        augment=False, seed=cfg.get("seed", 43), l_max=l_max,
        frame_cache_dir=frame_cache_dir,
    )
    if args.max_train > 0:
        train_ds.items = train_ds.items[:args.max_train]
    if args.max_val > 0:
        val_ds.items = val_ds.items[:args.max_val]
    print(
        f"[data] train={len(train_ds)} val={len(val_ds)} episodes_train={len(train_ds.episode_ids)} "
        f"episodes_val={len(val_ds.episode_ids)} subset={subset_file} cache={train_ds.frame_store.mode}",
        flush=True,
    )

    train_loader = make_loader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = make_loader(val_ds, batch_size=max(batch_size, 16), shuffle=False, num_workers=num_workers)

    model = SafetyWorldModel(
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
        use_spatial_pos=bool(mcfg.get("use_spatial_pos", True)),
    ).to(device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    print(f"[model1] params total={count_parameters(model):,} encoder={count_parameters(model.frame_encoder):,}", flush=True)

    # 从已完成模型 1 继续训练
    init_from = tcfg.get("init_from")
    if init_from and not args.resume:
        init_path = resolve_path(init_from)
        ck0 = load_checkpoint(init_path, map_location="cpu")
        sd0 = ck0.get("model_state_dict", ck0)
        cur = model.state_dict()
        matched, missed = 0, []
        for k, v in sd0.items():
            if k in cur and tuple(cur[k].shape) == tuple(v.shape):
                cur[k].copy_(v.to(cur[k].device))
                matched += 1
            else:
                missed.append(k)
        # 新放置框 head/query 用抓取框分支复制初始化
        copied_place = 0
        if "bbox_query" in sd0 and "bbox_place_query" in cur:
            cur["bbox_place_query"].copy_(sd0["bbox_query"].to(cur["bbox_place_query"].device))
            copied_place += 1
        place_src_map = {
            "bbox_place_instr_proj.": "bbox_instr_proj.",
            "bbox_place_attn1.": "bbox_attn1.",
            "bbox_place_attn2.": "bbox_attn2.",
            "bbox_place_head.": "bbox_head.",
        }
        for k in list(cur.keys()):
            for pref, src_pref in place_src_map.items():
                if k.startswith(pref):
                    src = src_pref + k[len(pref):]
                    if src in sd0:
                        cur[k].copy_(sd0[src].to(cur[k].device))
                        copied_place += 1
                    break
        print(f"[2box] init_from={init_path} matched={matched}/{len(sd0)} place_init={copied_place} missed={len(missed)} {missed[:5]}", flush=True)

    encoder_params = model.encoder_parameters()
    other_params = model.other_parameters()
    optimizer = torch.optim.AdamW(
        [
            {"params": other_params, "lr": float(tcfg["lr"])},
            {"params": encoder_params, "lr": float(tcfg["lr_backbone"])},
        ],
        weight_decay=float(tcfg.get("weight_decay", 0.02)),
    )

    out_dir = resolve_path(tcfg["output_dir"] + (("_" + args.tag) if args.tag else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(cfg, out_dir / "config_used.json")
    save_json(
        {"subset_file": str(subset_file), "labels_dir": str(labels_dir), "subset_counts": {
            "train": len(train_ds.episode_ids), "val": len(val_ds.episode_ids),
            "train_samples": len(train_ds), "val_samples": len(val_ds),
        }, "loss_kwargs": loss_kwargs, "base_weights": base_weights},
        out_dir / "ft500_meta.json",
    )
    log_path = out_dir / "train_log.jsonl"

    start_epoch = 0
    best_score = -1e9
    best_metrics = None
    best_epoch = -1
    resume_ck = None
    if args.resume:
        resume_path = out_dir / "last.pt"
        if not resume_path.exists():
            raise FileNotFoundError(f"--resume but missing {resume_path}")
        resume_ck = load_checkpoint(resume_path, map_location="cpu")
        model.load_state_dict(resume_ck["model_state_dict"])
        if "optimizer_state_dict" in resume_ck:
            optimizer.load_state_dict(resume_ck["optimizer_state_dict"])
        start_epoch = int(resume_ck.get("epoch", 0))
        if start_epoch >= epochs:
            raise ValueError(f"resume epoch {start_epoch} >= target epochs {epochs}")
        best_path = out_dir / "best.pt"
        if best_path.exists():
            bck = load_checkpoint(best_path, map_location="cpu")
            b_metrics = bck.get("metrics") or {}
            best_score = float(bck.get("score", -float(b_metrics.get("val_loss", 1e9))))
            best_epoch = int(bck.get("epoch", start_epoch))
            best_metrics = b_metrics
        else:
            l_metrics = resume_ck.get("metrics") or {}
            best_score = float(resume_ck.get("best_score", -float(l_metrics.get("val_loss", 1e9))))
            best_epoch = int(resume_ck.get("best_epoch", start_epoch))
            best_metrics = l_metrics

    steps_per_epoch = max(1, (len(train_loader) + grad_accum - 1) // grad_accum)
    total_steps = steps_per_epoch * epochs
    scheduler = make_warmup_cosine_scheduler(
        optimizer, total_steps, warmup_ratio=float(tcfg.get("warmup_ratio", 0.05)),
    )
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    if args.resume and resume_ck is not None:
        if "scheduler_state_dict" in resume_ck:
            scheduler.load_state_dict(resume_ck["scheduler_state_dict"])
            print(f"[2box] restored scheduler state (last_epoch={scheduler.last_epoch})")
        else:
            global_step = start_epoch * steps_per_epoch
            for _ in range(global_step):
                scheduler.step()
            print(f"[2box] legacy resume: advanced scheduler to global_step={global_step}")
        last_lrs = scheduler.get_last_lr()
        for g, lr in zip(optimizer.param_groups, last_lrs):
            g["lr"] = float(lr)
        if "scaler_state_dict" in resume_ck:
            try:
                scaler.load_state_dict(resume_ck["scaler_state_dict"])
            except Exception as e:
                print(f"[2box] GradScaler restore skipped: {e}")
        print(f"[2box] resume epoch={start_epoch} lr={optimizer.param_groups[0]['lr']:.2e} best_epoch={best_epoch}")

    if not args.resume and log_path.exists():
        log_path.unlink()

    no_improve = 0
    patience = int(tcfg.get("early_stop_patience", 5))
    grad_clip = float(tcfg.get("grad_clip", 1.0))

    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        epoch_w = epoch_loss_weights(base_weights, lcfg, epoch + 1, epochs)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_loss_sum = 0.0
        train_n = 0
        comp_sums = {}
        for i, batch in enumerate(train_loader):
            batch = move_batch(batch, device)
            with torch.cuda.amp.autocast(enabled=use_amp):
                out = model(
                    batch["video"], batch["instruction_id"],
                    batch["action_hist"], batch["hist_mask"],
                )
                losses = model1_loss_2box(out, batch, weights=epoch_w, **loss_kwargs)
                loss = losses["total"]
            B = batch["video"].size(0)
            train_loss_sum += float(loss.detach().item()) * B
            train_n += B
            for k in ("safety", "threshold", "gate", "bbox", "bbox_place", "done"):
                comp_sums[k] = comp_sums.get(k, 0.0) + float(losses[k].detach().item()) * B

            scaler.scale(loss / grad_accum).backward()
            if (i + 1) % grad_accum == 0 or (i + 1) == len(train_loader):
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        # 验证 loss 使用固定 base_weights（不随 epoch 调度变化，保证跨 epoch 可比）
        val_metrics = evaluate_model1_ft(
            model, val_loader, device, loss_kwargs, base_weights, amp=use_amp,
        )
        train_loss = train_loss_sum / max(1, train_n)
        score = -float(val_metrics.get("val_loss", 1e9))
        lr_now = optimizer.param_groups[0]["lr"]
        rec = {
            "epoch": epoch + 1,
            "lr": lr_now,
            "epoch_weights": epoch_w,
            "train_loss": train_loss,
            "train_safety_loss": comp_sums.get("safety", 0.0) / max(1, train_n),
            "train_threshold_loss": comp_sums.get("threshold", 0.0) / max(1, train_n),
            "train_gate_loss": comp_sums.get("gate", 0.0) / max(1, train_n),
            "train_bbox_loss": comp_sums.get("bbox", 0.0) / max(1, train_n),
            "train_bbox_place_loss": comp_sums.get("bbox_place", 0.0) / max(1, train_n),
            "train_done_loss": comp_sums.get("done", 0.0) / max(1, train_n),
            **val_metrics,
            "score": score,
            "seconds": time.time() - t0,
        }
        append_jsonl(rec, log_path)
        print(
            f"[2box ep {epoch+1:02d}/{epochs}] lr={lr_now:.2e} w_thr={epoch_w['threshold']:.3f} w_gate={epoch_w['gate']:.3f} "
            f"train_loss={train_loss:.4f} val_loss={val_metrics['val_loss']:.4f} "
            f"safe_mae={val_metrics['safety_mae']:.4f} gate_f1={val_metrics['gate_f1']:.4f} "
            f"false_safe={val_metrics['false_safe_rate']:.4f} bbox_mIoU={val_metrics['bbox_miou']:.4f} "
            f"place_mIoU={val_metrics['place_bbox_miou']:.4f} place_ctr={val_metrics['place_bbox_center_err_px']:.3f}px "
            f"center={val_metrics['bbox_center_err_px']:.3f}px done_f1={val_metrics['done_f1']:.4f} ({rec['seconds']:.1f}s)",
            flush=True,
        )

        is_best = score > best_score
        if is_best:
            best_score = score
            best_epoch = epoch + 1
            best_metrics = val_metrics
            no_improve = 0
        else:
            no_improve += 1
        save_checkpoint(
            out_dir / "last.pt", model, optimizer, epoch + 1, cfg,
            metrics=val_metrics,
            extra={
                "train_loss": train_loss,
                "score": score,
                "epoch_weights": epoch_w,
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_score": best_score,
                "best_epoch": best_epoch,
                "best_metrics": best_metrics,
                "subset_file": str(subset_file),
                "loss_kwargs": loss_kwargs,
                "base_weights": base_weights,
            },
        )
        if is_best:
            save_checkpoint(
                out_dir / "best.pt", model, optimizer, epoch + 1, cfg,
                metrics=val_metrics,
                extra={
                    "train_loss": train_loss,
                    "score": score,
                    "best_epoch": best_epoch,
                    "epoch_weights": epoch_w,
                    "scheduler_state_dict": scheduler.state_dict(),
                    "scaler_state_dict": scaler.state_dict(),
                    "subset_file": str(subset_file),
                    "loss_kwargs": loss_kwargs,
                    "base_weights": base_weights,
                },
            )
        elif no_improve >= patience:
            print(f"[2box] early stop at epoch {epoch+1} (best epoch {best_epoch}, val_loss={-best_score:.4f})")
            break

    summary = {
        "best_epoch": best_epoch,
        "best_score": best_score,
        "best_metrics": best_metrics,
        "output_dir": str(out_dir),
        "init_from": str(resolve_path(tcfg.get("init_from", ""))) if tcfg.get("init_from") else None,
        "subset_file": str(subset_file),
        "loss_kwargs": loss_kwargs,
        "base_weights": base_weights,
    }
    save_json(summary, out_dir / "summary.json")
    print("[2box] done:", summary, flush=True)


if __name__ == "__main__":
    main()
