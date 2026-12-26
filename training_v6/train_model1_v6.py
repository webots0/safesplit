"""Phase A1 (v6)：训练模型 1（单视角 256×256，dataset_v6 500 条 · L_MAX=160 · 15 epochs）
用法（在项目根目录运行）:
  python training_v6/train_model1_v6.py \
      --config training_v6/configs/model1.yaml
"""
import argparse
import shutil
import sys
import time
from pathlib import Path

import torch

TRAIN_DIR = Path(__file__).resolve().parents[1] / "training"
V4_DIR = Path(__file__).resolve().parent
for _p in (str(TRAIN_DIR), str(V4_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dataset_v6 import Model1DatasetV6 as Model1Dataset, make_loader
from losses.losses import model1_loss
from model1_single_v6 import SafetyWorldModelV6 as SafetyWorldModel
from utils.checkpoint import load_checkpoint, save_checkpoint
from utils.common import ROOT, append_jsonl, load_yaml, resolve_path, save_json, set_seed
from utils.eval_utils import evaluate_model1
from utils.train_utils import (
    count_parameters,
    get_device,
    make_warmup_cosine_scheduler,
    move_batch,
)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="training_v6/configs/model1.yaml")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--max-train", type=int, default=0, help="仅取前 N 条训练样本（调试）")
    ap.add_argument("--max-val", type=int, default=0, help="仅取前 N 条验证样本（调试）")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--tag", default="", help="输出目录后缀（调试用）")
    ap.add_argument("--resume", action="store_true", help="从输出目录 last.pt 继续训练（按 val_loss 选择 best）")
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = load_yaml(args.config)
    set_seed(cfg.get("seed", 42))
    device = get_device()
    use_amp = bool(cfg["train"].get("amp", True)) and device.type == "cuda"
    print(f"[model1] device={device} amp={use_amp} torch={torch.__version__}")

    dcfg = cfg["data"]
    mcfg = cfg["model1"]
    tcfg = cfg["train"]
    lcfg = cfg.get("loss", {})
    epochs = args.epochs if args.epochs is not None else int(tcfg["epochs"])
    batch_size = args.batch_size if args.batch_size is not None else int(dcfg["batch_size"])
    grad_accum = max(1, int(dcfg.get("grad_accum", 1)))
    num_workers = int(dcfg.get("num_workers", 0))

    data_dir = resolve_path(dcfg["data_dir"])
    frame_stride = max(1, int(dcfg.get("frame_stride", 1)))
    l_max = max(1, int(mcfg.get("l_max", dcfg.get("l_max", 160))))
    l_max = 160 if l_max <= 0 else l_max
    train_ds = Model1Dataset(
        data_dir=data_dir, split="train", augment=(bool(dcfg.get("augment", True)) and not args.no_aug),
        seed=cfg.get("seed", 42), frame_stride=frame_stride, l_max=l_max,
    )
    val_ds = Model1Dataset(data_dir=data_dir, split="val", augment=False, seed=cfg.get("seed", 42),
                           l_max=l_max)
    if args.max_train > 0:
        train_ds.items = train_ds.items[:args.max_train]
    if args.max_val > 0:
        val_ds.items = val_ds.items[:args.max_val]
    print(f"[data] train={len(train_ds)} val={len(val_ds)} frame_stride={frame_stride} l_max={l_max} views=1 input_size={dcfg.get('image_size', 256)} cache={train_ds.frame_store.mode}", flush=True)

    train_loader = make_loader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = make_loader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    common_kwargs = dict(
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
        input_size=int(mcfg.get("input_size", dcfg.get("image_size", 256))),
        use_spatial_pos=bool(mcfg.get("use_spatial_pos", True)),
    )
    model = SafetyWorldModel(**common_kwargs).to(device)
    arch_name = "single-view-256(SafetyWorldModelV6)"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    print(f"[model1] arch={arch_name} l_max={l_max} params total={count_parameters(model):,} "
          f"encoder={count_parameters(model.frame_encoder):,} "
          f"other={count_parameters(model) - count_parameters(model.frame_encoder):,}")

    # 可选：从已有 checkpoint 热启动（仅复制形状匹配的权重；
    # 对 l_max 变化导致的 length_emb / positional 参数按前 min(L) 长度复制）
    init_from = tcfg.get("init_from")
    if init_from and not args.resume:
        init_path = resolve_path(init_from)
        ck0 = load_checkpoint(init_path, map_location="cpu")
        sd0 = ck0.get("model_state_dict", ck0)
        cur = model.state_dict()
        loaded, adapted, missed = 0, [], []
        for k, v in sd0.items():
            if k not in cur:
                continue
            if tuple(cur[k].shape) == tuple(v.shape):
                cur[k].copy_(v.to(cur[k].device))
                loaded += 1
            elif k == "spatial_pos" and v.dim() == 3 and cur[k].dim() == 3 and v.shape[0] == cur[k].shape[0] and v.shape[-1] == cur[k].shape[-1]:
                # v5: 16x16 grid [1,256,D] -> v6: 32x32 grid [1,1024,D]：双线性插值位置编码
                g_old = int(round(v.shape[1] ** 0.5))
                g_new = int(round(cur[k].shape[1] ** 0.5))
                if g_old * g_old == v.shape[1] and g_new * g_new == cur[k].shape[1]:
                    pos = v.reshape(1, g_old, g_old, -1).permute(0, 3, 1, 2).float()
                    pos = torch.nn.functional.interpolate(pos, size=(g_new, g_new), mode="bilinear", align_corners=False)
                    pos = pos.permute(0, 2, 3, 1).reshape(1, g_new * g_new, -1)
                    cur[k].copy_(pos.to(cur[k].device).to(cur[k].dtype))
                    adapted.append(k + "(interp)")
                else:
                    missed.append(k)
            else:
                diffs = [i for i, (a, b) in enumerate(zip(cur[k].shape, v.shape)) if a != b]
                if len(diffs) == 1 and cur[k].shape[:diffs[0]] == v.shape[:diffs[0]] and cur[k].shape[diffs[0] + 1:] == v.shape[diffs[0] + 1:]:
                    ax = diffs[0]
                    n = min(cur[k].shape[ax], v.shape[ax])
                    sl = [slice(None)] * cur[k].dim()
                    sl[ax] = slice(0, n)
                    cur[k][tuple(sl)].copy_(v[tuple(sl)].to(cur[k].device))
                    adapted.append(k)
                else:
                    missed.append(k)
        print(f"[model1] init_from={init_path} loaded={loaded} adapted={len(adapted)} ({adapted}) skipped={len(missed)}")

    encoder_params = model.encoder_parameters()
    other_params = model.other_parameters()
    optimizer = torch.optim.AdamW(
        [
            {"params": other_params, "lr": float(tcfg["lr"])},
            {"params": encoder_params, "lr": float(tcfg["lr_backbone"])},
        ],
        weight_decay=float(tcfg.get("weight_decay", 0.02)),
    )
    freeze_epochs = int(tcfg.get("freeze_backbone_epochs", 0))
    for p in encoder_params:
        p.requires_grad = freeze_epochs <= 0
    if freeze_epochs > 0:
        print(f"[model1] freeze frame_encoder for first {freeze_epochs} epochs")

    out_dir = resolve_path(tcfg["output_dir"] + (("_" + args.tag) if args.tag else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(cfg, out_dir / "config_used.json")
    log_path = out_dir / "train_log.jsonl"

    start_epoch = 0
    best_score = -1e9
    best_metrics = None
    best_epoch = -1
    if args.resume:
        resume_path = out_dir / "last.pt"
        if not resume_path.exists():
            raise FileNotFoundError(f"--resume but missing {resume_path}")
        ck = load_checkpoint(resume_path, map_location="cpu")
        model.load_state_dict(ck["model_state_dict"])
        if "optimizer_state_dict" in ck:
            optimizer.load_state_dict(ck["optimizer_state_dict"])
        start_epoch = int(ck.get("epoch", 0))
        if start_epoch >= epochs:
            raise ValueError(f"resume epoch {start_epoch} >= target epochs {epochs}")
        resume_lr = float(tcfg.get("resume_lr", 0.0002))
        for g in optimizer.param_groups:
            g["lr"] = resume_lr
        # 之前 last.pt 是已有 epoch 中 val_loss 最优（epoch3），先同步为 best 起点
        shutil.copy2(resume_path, out_dir / "best.pt")
        best_score = -float(ck.get("metrics", {}).get("val_loss", 1e9))
        best_epoch = start_epoch
        best_metrics = ck.get("metrics", {})
        print(f"[model1] resume from epoch {start_epoch} lr={resume_lr:.2e} -> target epochs={epochs}")

    steps_per_epoch = max(1, (len(train_loader) + grad_accum - 1) // grad_accum)
    remaining_epochs = max(1, epochs - start_epoch)
    total_steps = steps_per_epoch * remaining_epochs
    scheduler = make_warmup_cosine_scheduler(
        optimizer, total_steps,
        warmup_ratio=(0.0 if args.resume else float(tcfg.get("warmup_ratio", 0.05))),
    )
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    if not args.resume and log_path.exists():
        log_path.unlink()

    no_improve = 0
    patience = int(tcfg.get("early_stop_patience", 8))
    grad_clip = float(tcfg.get("grad_clip", 1.0))

    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        if freeze_epochs > 0 and epoch == freeze_epochs:
            for p in encoder_params:
                p.requires_grad = True
            print(f"[model1] epoch {epoch+1}: unfreeze frame_encoder")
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
                losses = model1_loss(out, batch, weights=lcfg)
                loss = losses["total"]
            B = batch["video"].size(0)
            train_loss_sum += float(loss.item()) * B
            train_n += B
            for k, v in losses.items():
                if k == "total":
                    continue
                comp_sums[k] = comp_sums.get(k, 0.0) + float(v.item()) * B

            scaler.scale(loss / grad_accum).backward()
            if (i + 1) % grad_accum == 0 or (i + 1) == len(train_loader):
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        val_metrics = evaluate_model1(model, val_loader, device, loss_weights=lcfg, amp=use_amp)
        if int(mcfg.get("input_size", 128)) == 256:
            # 通用 metrics 按 128px 换算；v6 输入画面 256×256，像素误差按同一归一化误差换算为 256px
            val_metrics["bbox_center_err_px"] = float(val_metrics.get("bbox_center_err_px", 0.0)) * 2.0
            val_metrics["bbox_mae_px"] = float(val_metrics.get("bbox_mae_px", 0.0)) * 2.0
        train_loss = train_loss_sum / max(1, train_n)
        # v4：以验证集总损失为准选择最佳 checkpoint（综合 safety/gate/bbox/done 各项）
        score = -float(val_metrics.get("val_loss", 1e9))
        lr_now = optimizer.param_groups[0]["lr"]
        rec = {
            "epoch": epoch + 1,
            "lr": lr_now,
            "train_loss": train_loss,
            "train_safety_loss": comp_sums.get("safety", 0.0) / max(1, train_n),
            "train_bbox_loss": comp_sums.get("bbox", 0.0) / max(1, train_n),
            "train_done_loss": comp_sums.get("done", 0.0) / max(1, train_n),
            **val_metrics,
            "score": score,
            "seconds": time.time() - t0,
        }
        append_jsonl(rec, log_path)
        print(
            f"[ep {epoch+1:02d}/{epochs}] lr={lr_now:.2e} train_loss={train_loss:.4f} "
            f"val_loss={val_metrics['val_loss']:.4f} safety_mae={val_metrics['safety_mae']:.4f} "
            f"gate_f1={val_metrics['gate_f1']:.3f} false_safe={val_metrics['false_safe_rate']:.3f} "
            f"bbox_mIoU={val_metrics['bbox_miou']:.3f} done_f1={val_metrics['done_f1']:.3f} "
            f"score={score:.3f} ({rec['seconds']:.1f}s)"
        )

        save_checkpoint(
            out_dir / "last.pt", model, optimizer, epoch + 1, cfg,
            metrics=val_metrics, extra={"train_loss": train_loss},
        )
        if score > best_score:
            best_score = score
            best_epoch = epoch + 1
            best_metrics = val_metrics
            save_checkpoint(
                out_dir / "best.pt", model, optimizer, epoch + 1, cfg,
                metrics=val_metrics, extra={"train_loss": train_loss, "score": score},
            )
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"[model1] early stop at epoch {epoch+1} (best epoch {best_epoch}, score={best_score:.3f})")
                break

    summary = {
        "best_epoch": best_epoch,
        "best_score": best_score,
        "best_metrics": best_metrics,
        "output_dir": str(out_dir),
    }
    save_json(summary, out_dir / "summary.json")
    print("[model1] done:", summary)


if __name__ == "__main__":
    main()
