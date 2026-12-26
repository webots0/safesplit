"""v9 阶段拆分 Model1（Model1A 抓取 / Model1B 搬运放置）迁移训练。

- 初始化：training_v8_ft500/outputs/model1/best.pt（ft500 迁移训练完成的模型 1）
- 数据：dataset_v9_phase 标签 + 500 条子集（train 400 / val 50 / test 50 = 80%），其余 500 条忽略
- 阶段：
  grasp (Model1A): phase_a_train 帧；bbox=bbox_grasp；done=grasp_done_now；默认重置 done_head
  place (Model1B): phase_b_train 帧；bbox=bbox_place；done=task_done_now；默认重置 bbox_head 并提高 bbox 分支 lr
- 损失：new loss（soft threshold + aligned soft gate + bbox_visible 加权 SmoothL1+GIoU + done BCE）
- 每阶段 15 epochs（可由配置/--epochs 覆盖），保存 scheduler/scaler 支持 --resume

用法：
  python -u training_v9_phase/train_model1_phase.py \
      --phase grasp --config training_v9_phase/configs/model1_grasp.yaml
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

from dataset_phase import PhaseModel1Dataset as Model1Dataset
from dataset_v8 import make_loader
from losses.metrics import (
    compute_bbox_metrics,
    compute_done_metrics,
    compute_gate_metrics,
    compute_safety_metrics,
)
from losses_model1_phase import model1_loss_ft
from model1_single_v8 import SafetyWorldModelV8 as SafetyWorldModel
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
    ap.add_argument("--config", default="training_v9_phase/configs/model1_grasp.yaml")
    ap.add_argument("--phase", default=None, choices=["grasp", "place"], help="覆盖配置中的阶段")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-val", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--resume", action="store_true")
    return ap.parse_args()


def base_loss_weights(lcfg):
    return {k: float(lcfg[k]) for k in ("safety", "threshold", "gate", "bbox", "done")}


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
def evaluate_model1_phase(model, loader, device, loss_kwargs, weights, amp=False):
    model.eval()
    total_loss_sum = 0.0
    total_n = 0
    comp_sums = {}
    preds_safety, gts_safety, masks = [], [], []
    preds_bbox, gts_bbox, bbox_valids = [], [], []
    done_logits, done_labels = [], []
    gate_labels, gate_masks = [], []
    for batch in loader:
        batch = move_batch(batch, device)
        B = batch["video"].size(0)
        with torch.cuda.amp.autocast(enabled=amp and device.type == "cuda"):
            out = model(batch["video"], batch["instruction_id"], batch["action_hist"], batch["hist_mask"])
        losses = model1_loss_ft(out, batch, weights=weights, **loss_kwargs)
        total_loss_sum += float(losses["total"].detach().item()) * B
        total_n += B
        for k in ("safety", "threshold", "gate", "bbox", "done"):
            comp_sums[k] = comp_sums.get(k, 0.0) + float(losses[k].detach().item()) * B
        preds_safety.append(out["safety"].detach().float().cpu().numpy())
        gts_safety.append(batch["safety"].detach().float().cpu().numpy())
        masks.append(batch["safety_mask"].detach().float().cpu().numpy())
        preds_bbox.append(out["bbox"].detach().float().cpu().numpy())
        gts_bbox.append(batch["bbox"].detach().float().cpu().numpy())
        bbox_valids.append(batch["bbox_valid"].detach().float().cpu().numpy())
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
        "val_done_loss": comp_sums.get("done", 0.0) / max(1, total_n),
    }
    metrics.update(compute_safety_metrics(preds_safety, gts_safety, masks))
    metrics.update(compute_gate_metrics(preds_safety, masks, gate_labels, gate_masks, threshold=0.95))
    metrics.update(compute_bbox_metrics(preds_bbox, gts_bbox, bbox_valids))
    metrics.update(compute_done_metrics(done_logits, done_labels))
    return metrics


def is_bbox_param(name):
    return name.startswith("bbox_") or name == "spatial_pos"


def is_done_param(name):
    return name.startswith("done_head")


def main():
    args = parse_args()
    cfg = load_yaml(args.config)
    phase = args.phase or str(cfg.get("phase", "grasp"))
    if phase not in ("grasp", "place"):
        raise ValueError(f"bad phase {phase}")
    set_seed(cfg.get("seed", 42))
    device = get_device()
    use_amp = bool(cfg["train"].get("amp", True)) and device.type == "cuda"
    print(f"[v9-{phase}] device={device} amp={use_amp} torch={torch.__version__}", flush=True)

    dcfg = cfg["data"]
    mcfg = cfg["model1"]
    tcfg = cfg["train"]
    lcfg = cfg["loss"]
    epochs = args.epochs if args.epochs is not None else int(tcfg["epochs"])
    batch_size = args.batch_size if args.batch_size is not None else int(dcfg["batch_size"])
    grad_accum = max(1, int(dcfg.get("grad_accum", 1)))
    num_workers = int(dcfg.get("num_workers", 0))
    data_dir = resolve_path(dcfg["data_dir"])
    phase_dir = resolve_path(dcfg.get("phase_dir", "dataset_v9_phase"))
    subset_file = resolve_path(dcfg.get("subset_file", "training_v8_ft500/subset_500.json"))
    frame_stride = max(1, int(dcfg.get("frame_stride", 1)))
    l_max = max(1, int(mcfg.get("l_max", dcfg.get("l_max", 160))))

    loss_kwargs = loss_kwargs_from_cfg(lcfg)
    base_weights = base_loss_weights(lcfg)
    print(f"[v9-{phase}] loss_kwargs={loss_kwargs} base_weights={base_weights}", flush=True)

    train_ds = Model1Dataset(
        data_dir=data_dir, phase_dir=phase_dir, split="train", subset_file=subset_file,
        phase=phase, augment=(bool(dcfg.get("augment", True)) and not args.no_aug),
        seed=cfg.get("seed", 42), frame_stride=frame_stride, l_max=l_max,
    )
    val_ds = Model1Dataset(
        data_dir=data_dir, phase_dir=phase_dir, split="val", subset_file=subset_file,
        phase=phase, augment=False, seed=cfg.get("seed", 42), l_max=l_max,
    )
    if args.max_train > 0:
        train_ds.items = train_ds.items[:args.max_train]
    if args.max_val > 0:
        val_ds.items = val_ds.items[:args.max_val]
    print(
        f"[data] phase={phase} train={len(train_ds)} val={len(val_ds)} "
        f"episodes_train={len(train_ds.episode_ids)} episodes_val={len(val_ds.episode_ids)} "
        f"subset={subset_file} cache={train_ds.frame_store.mode}",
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

    # 迁移加载：从 ft500 模型1 权重初始化；按阶段跳过需重新初始化的头
    init_from = tcfg.get("init_from")
    reset_prefixes = tuple(tcfg.get("reset_prefixes", []))
    if init_from and not args.resume:
        init_path = resolve_path(init_from)
        ck0 = load_checkpoint(init_path, map_location="cpu")
        sd0 = ck0.get("model_state_dict", ck0)
        cur = model.state_dict()
        loaded, reset_cnt, missed = 0, 0, []
        for k, v in sd0.items():
            if reset_prefixes and any(k.startswith(pfx) for pfx in reset_prefixes):
                reset_cnt += 1
                continue
            if k in cur and tuple(cur[k].shape) == tuple(v.shape):
                cur[k].copy_(v.to(cur[k].device))
                loaded += 1
            else:
                missed.append(k)
        print(f"[v9-{phase}] init_from={init_path} loaded={loaded}/{len(sd0)} reset_reinit={reset_cnt} "
              f"reset_prefixes={list(reset_prefixes)} missed={len(missed)} {missed[:5]}", flush=True)

    # 参数分组：encoder / bbox 分支 / done 头 / 其他
    enc_ids = {id(p) for p in model.encoder_parameters()}
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if id(p) in enc_ids:
            g = "encoder"
        elif is_bbox_param(name):
            g = "bbox"
        elif is_done_param(name):
            g = "done"
        else:
            g = "other"
        groups.setdefault(g, []).append(p)
    lr_map = {
        "other": float(tcfg["lr"]),
        "encoder": float(tcfg["lr_backbone"]),
        "bbox": float(tcfg.get("lr_bbox", tcfg["lr"])),
        "done": float(tcfg.get("lr_done", tcfg["lr"])),
    }
    param_groups = []
    for g in ("other", "encoder", "bbox", "done"):
        if groups.get(g):
            param_groups.append({"params": groups[g], "lr": lr_map[g], "name": g})
            print(f"[v9-{phase}] param_group {g}: {sum(p.numel() for p in groups[g]):,} params lr={lr_map[g]:.2e}", flush=True)
    optimizer = torch.optim.AdamW(param_groups, weight_decay=float(tcfg.get("weight_decay", 0.02)))

    out_dir = resolve_path(tcfg["output_dir"] + (("_" + args.tag) if args.tag else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(cfg, out_dir / "config_used.json")
    save_json({
        "phase": phase, "subset_file": str(subset_file), "phase_dir": str(phase_dir),
        "train_samples": len(train_ds), "val_samples": len(val_ds),
        "loss_kwargs": loss_kwargs, "base_weights": base_weights,
        "reset_prefixes": list(reset_prefixes), "lr_groups": lr_map,
    }, out_dir / "phase_meta.json")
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
    scheduler = make_warmup_cosine_scheduler(optimizer, total_steps, warmup_ratio=float(tcfg.get("warmup_ratio", 0.05)))
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    if args.resume and resume_ck is not None:
        if "scheduler_state_dict" in resume_ck:
            scheduler.load_state_dict(resume_ck["scheduler_state_dict"])
            print(f"[v9-{phase}] restored scheduler state (last_epoch={scheduler.last_epoch})")
        else:
            global_step = start_epoch * steps_per_epoch
            for _ in range(global_step):
                scheduler.step()
            print(f"[v9-{phase}] legacy resume advanced scheduler to step={global_step}")
        last_lrs = scheduler.get_last_lr()
        for g, lr in zip(optimizer.param_groups, last_lrs):
            g["lr"] = float(lr)
        if "scaler_state_dict" in resume_ck:
            try:
                scaler.load_state_dict(resume_ck["scaler_state_dict"])
            except Exception as e:
                print(f"[v9-{phase}] GradScaler restore skipped: {e}")
        print(f"[v9-{phase}] resume epoch={start_epoch} best_epoch={best_epoch} lr={optimizer.param_groups[0]['lr']:.2e}")

    if not args.resume and log_path.exists():
        log_path.unlink()

    no_improve = 0
    patience = int(tcfg.get("early_stop_patience", 4))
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
                out = model(batch["video"], batch["instruction_id"], batch["action_hist"], batch["hist_mask"])
                losses = model1_loss_ft(out, batch, weights=epoch_w, **loss_kwargs)
                loss = losses["total"]
            B = batch["video"].size(0)
            train_loss_sum += float(loss.detach().item()) * B
            train_n += B
            for k in ("safety", "threshold", "gate", "bbox", "done"):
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

        val_metrics = evaluate_model1_phase(model, val_loader, device, loss_kwargs, base_weights, amp=use_amp)
        train_loss = train_loss_sum / max(1, train_n)
        score = -float(val_metrics.get("val_loss", 1e9))
        lr_now = optimizer.param_groups[0]["lr"]
        rec = {
            "epoch": epoch + 1, "lr": lr_now, "epoch_weights": epoch_w,
            "train_loss": train_loss,
            "train_safety_loss": comp_sums.get("safety", 0.0) / max(1, train_n),
            "train_threshold_loss": comp_sums.get("threshold", 0.0) / max(1, train_n),
            "train_gate_loss": comp_sums.get("gate", 0.0) / max(1, train_n),
            "train_bbox_loss": comp_sums.get("bbox", 0.0) / max(1, train_n),
            "train_done_loss": comp_sums.get("done", 0.0) / max(1, train_n),
            **val_metrics, "score": score, "seconds": time.time() - t0,
        }
        append_jsonl(rec, log_path)
        print(
            f"[v9-{phase} ep {epoch+1:02d}/{epochs}] lr={lr_now:.2e} w_thr={epoch_w['threshold']:.3f} w_gate={epoch_w['gate']:.3f} "
            f"train_loss={train_loss:.4f} val_loss={val_metrics['val_loss']:.4f} "
            f"safe_mae={val_metrics['safety_mae']:.4f} gate_f1={val_metrics['gate_f1']:.4f} "
            f"false_safe={val_metrics['false_safe_rate']:.4f} bbox_mIoU={val_metrics['bbox_miou']:.4f} "
            f"center={val_metrics['bbox_center_err_px']:.3f}px done_f1={val_metrics['done_f1']:.4f} ({rec['seconds']:.1f}s)",
            flush=True,
        )

        is_best = score > best_score
        if is_best:
            best_score = score; best_epoch = epoch + 1; best_metrics = val_metrics; no_improve = 0
        else:
            no_improve += 1
        save_checkpoint(
            out_dir / "last.pt", model, optimizer, epoch + 1, cfg, metrics=val_metrics,
            extra={
                "train_loss": train_loss, "score": score, "epoch_weights": epoch_w,
                "scheduler_state_dict": scheduler.state_dict(), "scaler_state_dict": scaler.state_dict(),
                "best_score": best_score, "best_epoch": best_epoch, "best_metrics": best_metrics,
                "phase": phase, "subset_file": str(subset_file), "loss_kwargs": loss_kwargs,
                "base_weights": base_weights, "reset_prefixes": list(reset_prefixes),
            },
        )
        if is_best:
            save_checkpoint(
                out_dir / "best.pt", model, optimizer, epoch + 1, cfg, metrics=val_metrics,
                extra={
                    "train_loss": train_loss, "score": score, "best_epoch": best_epoch,
                    "epoch_weights": epoch_w, "scheduler_state_dict": scheduler.state_dict(),
                    "scaler_state_dict": scaler.state_dict(), "phase": phase,
                    "subset_file": str(subset_file), "loss_kwargs": loss_kwargs,
                    "base_weights": base_weights, "reset_prefixes": list(reset_prefixes),
                },
            )
        elif no_improve >= patience:
            print(f"[v9-{phase}] early stop at epoch {epoch+1} (best epoch {best_epoch}, val_loss={-best_score:.4f})")
            break

    summary = {
        "phase": phase, "best_epoch": best_epoch, "best_score": best_score, "best_metrics": best_metrics,
        "output_dir": str(out_dir), "init_from": str(resolve_path(init_from)) if init_from else None,
        "subset_file": str(subset_file), "loss_kwargs": loss_kwargs, "base_weights": base_weights,
        "reset_prefixes": list(reset_prefixes),
    }
    save_json(summary, out_dir / "summary.json")
    print(f"[v9-{phase}] done:", summary, flush=True)


if __name__ == "__main__":
    main()
