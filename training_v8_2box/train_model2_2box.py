"""v8-rolling-horizon 模型 2 训练脚本（ActionChunkPolicy，预测 H=4 步 / 1.0s，执行 K=2 步后重规划）。

- 数据：dataset_v8 的 500 条子集（ep_000001–ep_000500）：train 400 / val 50 / test 50 = 80%/10%/10%；
- 输入：最近 3 秒状态 [12,43] + 模型 1 safety [12,5] + bbox [8]（bbox_grasp 4 + bbox_place 4）；
- 输出：未来 4 步动作块 [4,9]（Δq4 + gripper mode 3 + Δgap + F_target）；
- 预测输入混合 GT/新模型 1 缓存（mix_prob=0.5），与 Stage B 一致；
- 初始化：从 training_v8_ft500/outputs/model2_stageb/best_pred.pt 部分加载（horizon 相关张量取前 H 步）；
- 产物：training_v8_rh/outputs/model2_rh/{best.pt,best_pred.pt,last.pt,train_log.jsonl,summary.json}。

用法:
  python -u training_v8_rh/train_model2_rh.py \
      --config training_v8_rh/configs/model2_rh.yaml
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
RH_DIR = Path(__file__).resolve().parent
for _p in (str(TRAIN_DIR), str(V8_DIR), str(FT_DIR), str(RH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dataset_2box import Model2Dataset2Box as Model2Dataset
from dataset_v8 import make_loader
from losses.losses import model2_loss
from losses.metrics import compute_model2_metrics
from models.model2 import ActionChunkPolicy
from utils.checkpoint import load_checkpoint, save_checkpoint
from utils.common import append_jsonl, load_yaml, resolve_path, save_json, set_seed
from utils.train_utils import count_parameters, get_device, make_warmup_cosine_scheduler, move_batch


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="training_v8_2box/configs/model2_2box.yaml")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-val", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--subset-file", default=None)
    ap.add_argument("--tag", default="")
    return ap.parse_args()


def build_model2(cfg):
    m = cfg["model2"]
    return ActionChunkPolicy(
        d_model=int(m["d_model"]),
        n_heads=int(m.get("n_heads", 4)),
        dropout=float(m["dropout"]),
        state_layers=int(m.get("state_layers", 2)),
        safety_layers=int(m.get("safety_layers", 1)),
        fusion_layers=int(m.get("fusion_layers", 2)),
        decoder_layers=int(m.get("decoder_layers", 2)),
        ffn=int(m.get("ffn", 512)),
        horizon=int(m.get("horizon", 2)),
        bbox_dim=int(m.get("bbox_dim", 8)),
    )


def slice_batch(batch, horizon):
    """只保留前 horizon 步的动作目标与 mask。"""
    out = dict(batch)
    out["action_target"] = batch["action_target"][:, :horizon]
    out["action_target_mask"] = batch["action_target_mask"][:, :horizon]
    return out


@torch.no_grad()
def evaluate_model2_rh(model, loader, device, action_mean, action_std, horizon,
                       loss_weights=None, class_weights=None, amp=False):
    model.eval()
    am = torch.as_tensor(action_mean, dtype=torch.float32, device=device)
    asd = torch.as_tensor(action_std, dtype=torch.float32, device=device)
    total_loss_sum = 0.0
    total_n = 0
    comp_sums = {}
    dq_preds, dgap_preds, mode_logits, force_preds = [], [], [], []
    targets, masks = [], []

    for batch in loader:
        batch = move_batch(batch, device)
        B = batch["state_hist"].size(0)
        with torch.cuda.amp.autocast(enabled=amp and device.type == "cuda"):
            out = model(batch["state_hist"], batch["safety_matrix"], batch["bbox"])
        bh = slice_batch(batch, horizon)
        losses = model2_loss(
            out, bh, am, asd,
            weights=loss_weights, class_weights=class_weights,
        )
        total_loss_sum += float(losses["total"].detach().item()) * B
        total_n += B
        for k, v in losses.items():
            if k == "total":
                continue
            comp_sums[k] = comp_sums.get(k, 0.0) + float(v.detach().item()) * B

        dq_preds.append(out["dq"].detach().float().cpu().numpy())
        dgap_preds.append(out["dgap"].detach().float().cpu().numpy())
        mode_logits.append(out["mode_logits"].detach().float().cpu().numpy())
        force_preds.append(out["force"].detach().float().cpu().numpy())
        targets.append(bh["action_target"].detach().cpu().numpy())
        masks.append(bh["action_target_mask"].detach().cpu().numpy())

    dq_preds = np.concatenate(dq_preds, axis=0)
    dgap_preds = np.concatenate(dgap_preds, axis=0)
    mode_logits = np.concatenate(mode_logits, axis=0)
    force_preds = np.concatenate(force_preds, axis=0)
    targets = np.concatenate(targets, axis=0)
    masks = np.concatenate(masks, axis=0)

    metrics = {
        "val_loss": total_loss_sum / max(1, total_n),
        "val_dq_loss": comp_sums.get("dq", 0.0) / max(1, total_n),
        "val_mode_loss": comp_sums.get("mode", 0.0) / max(1, total_n),
        "val_gap_loss": comp_sums.get("gap", 0.0) / max(1, total_n),
        "val_force_loss": comp_sums.get("force", 0.0) / max(1, total_n),
    }
    metrics.update(compute_model2_metrics(
        dq_preds, dgap_preds, mode_logits, force_preds,
        targets, masks, action_mean, action_std,
    ))
    return metrics


def main():
    args = parse_args()
    cfg = load_yaml(args.config)
    set_seed(cfg.get("seed", 42))
    device = get_device()
    use_amp = bool(cfg["train"].get("amp", True)) and device.type == "cuda"
    dcfg = cfg["data"]
    mcfg = cfg["model2"]
    tcfg = cfg["train"]
    lcfg = cfg["loss"]
    horizon = int(mcfg.get("horizon", 2))
    epochs = args.epochs if args.epochs is not None else int(tcfg["epochs"])
    batch_size = args.batch_size if args.batch_size is not None else int(dcfg["batch_size"])
    data_dir = resolve_path(dcfg["data_dir"])
    subset_file = resolve_path(args.subset_file or dcfg.get("subset_file", "training_v8_ft500/subset_500.json"))
    pred_dir = resolve_path(tcfg["pred_cache_dir"])
    labels_dir = resolve_path(dcfg.get("labels_dir", "dataset_v9_phase"))

    print(f"[2box-m2] device={device} amp={use_amp} horizon={horizon} epochs={epochs}", flush=True)

    # 1) 预测缓存（新模型 1 对全量缓存按 500 子集过滤）
    train_preds = torch.load(str(pred_dir / "train.pt"), map_location="cpu")
    val_preds = torch.load(str(pred_dir / "val.pt"), map_location="cpu")
    print(f"[2box-m2] pred cache train={len(train_preds)} val={len(val_preds)} subset={subset_file}", flush=True)

    train_ds = Model2Dataset(
        data_dir=data_dir, split="train", subset_file=subset_file, labels_dir=labels_dir, augment=True, seed=cfg.get("seed", 42),
        pred_cache=train_preds, mix_prob=float(dcfg.get("mix_prob", 0.5)),
        noise_state=float(dcfg.get("noise_state", 0.02)),
        noise_safety=float(dcfg.get("noise_safety", 0.02)),
        noise_bbox=float(dcfg.get("noise_bbox", 0.01)),
    )
    val_ds = Model2Dataset(data_dir=data_dir, split="val", subset_file=subset_file, labels_dir=labels_dir, augment=False, seed=cfg.get("seed", 42))
    val_pred_ds = Model2Dataset(
        data_dir=data_dir, split="val", subset_file=subset_file, labels_dir=labels_dir, augment=False, seed=cfg.get("seed", 42),
        pred_cache=val_preds, mix_prob=1.0,
    )
    if args.max_train > 0:
        train_ds.items = train_ds.items[:args.max_train]
    if args.max_val > 0:
        val_ds.items = val_ds.items[:args.max_val]
        val_pred_ds.items = val_pred_ds.items[:args.max_val]
    print(
        f"[2box-m2] train={len(train_ds)} val={len(val_ds)} train_episodes={len(train_ds.episode_ids)} "
        f"val_episodes={len(val_ds.episode_ids)}",
        flush=True,
    )

    train_loader = make_loader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = make_loader(val_ds, batch_size=max(batch_size, 256), shuffle=False, num_workers=0)
    val_pred_loader = make_loader(val_pred_ds, batch_size=max(batch_size, 256), shuffle=False, num_workers=0)

    # 2) 模型
    model = build_model2(cfg).to(device)
    print(f"[2box-m2] model2 params={count_parameters(model):,} horizon={horizon}", flush=True)
    init_from = tcfg.get("init_from")
    if init_from:
        ck0 = load_checkpoint(resolve_path(init_from), map_location="cpu")
        sd0 = ck0.get("model_state_dict", ck0)
        cur = model.state_dict()
        loaded, adapted, missed = 0, [], []
        for k, v in sd0.items():
            if k not in cur:
                missed.append(k); continue
            if tuple(cur[k].shape) == tuple(v.shape):
                cur[k].copy_(v.to(cur[k].device)); loaded += 1
            elif cur[k].dim() == 2 and v.dim() == 2 and cur[k].shape[0] == v.shape[0] and cur[k].shape[1] > v.shape[1]:
                # bbox_enc.net.0.weight: 4 -> 8 维，旧列复制到前 4 列，新列零初始化
                cur[k].zero_()
                cur[k][:, :v.shape[1]].copy_(v.to(cur[k].device))
                adapted.append(f"{k}[:, :{v.shape[1]}]")
            elif cur[k].dim() == 3 and v.dim() == 3 and cur[k].shape[0] == v.shape[0] and cur[k].shape[2] == v.shape[2]:
                # future_queries / horizon_pos.pos: 取前 horizon 步
                h = min(cur[k].shape[1], v.shape[1])
                cur[k][:, :h, :].copy_(v[:, :h, :].to(cur[k].device))
                adapted.append(f"{k}[:{h}]")
            else:
                missed.append(k)
        print(f"[2box-m2] init_from={resolve_path(init_from)} loaded={loaded} adapted={len(adapted)} ({adapted}) missed={len(missed)}", flush=True)

    # 3) 类别权重（来自 StageA checkpoint）
    class_w = None
    try:
        sa = load_checkpoint(resolve_path("training_v8/outputs/model2/stageA_best.pt"), map_location="cpu")
        class_w = sa.get("class_weights")
    except Exception:
        pass
    if class_w is None:
        mode_counts = train_ds.get_mode_counts()
        freq = mode_counts.astype(np.float64) / max(1, mode_counts.sum())
        raw_w = 1.0 / np.maximum(freq, 1e-6)
        class_w = (raw_w / raw_w.mean()).tolist()
    class_weights = torch.tensor(class_w, dtype=torch.float32, device=device)
    print(f"[2box-m2] class_weights={[round(x,3) for x in class_w]}", flush=True)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(tcfg["lr"]), weight_decay=float(tcfg.get("weight_decay", 0.01)),
    )
    steps_per_epoch = max(1, len(train_loader))
    total_steps = steps_per_epoch * epochs
    scheduler = make_warmup_cosine_scheduler(optimizer, total_steps, warmup_ratio=float(tcfg.get("warmup_ratio", 0.05)))
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    am_t = torch.as_tensor(train_ds.action_mean, dtype=torch.float32, device=device)
    as_t = torch.as_tensor(train_ds.action_std, dtype=torch.float32, device=device)

    out_dir = resolve_path(tcfg["output_dir"] + (("_" + args.tag) if args.tag else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(cfg, out_dir / "config_used.json")
    log_path = out_dir / "train_log.jsonl"
    if log_path.exists():
        log_path.unlink()

    best_loss, best_metrics, best_epoch = 1e9, None, -1
    best_pred_loss, best_pred_metrics, best_pred_epoch = 1e9, None, -1
    grad_clip = float(tcfg.get("grad_clip", 1.0))
    patience = int(tcfg.get("early_stop_patience", 60))
    no_improve = 0

    for epoch in range(epochs):
        t0 = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_loss_sum, train_n = 0.0, 0
        for batch in train_loader:
            batch = move_batch(batch, device)
            bh = slice_batch(batch, horizon)
            with torch.cuda.amp.autocast(enabled=use_amp):
                out = model(batch["state_hist"], batch["safety_matrix"], batch["bbox"])
                losses = model2_loss(out, bh, am_t, as_t, weights=lcfg, class_weights=class_weights)
                loss = losses["total"]
            B = batch["state_hist"].size(0)
            train_loss_sum += float(loss.detach().item()) * B
            train_n += B
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

        val_metrics = evaluate_model2_rh(
            model, val_loader, device, train_ds.action_mean, train_ds.action_std, horizon,
            loss_weights=lcfg, class_weights=class_weights, amp=use_amp,
        )
        val_pred_metrics = evaluate_model2_rh(
            model, val_pred_loader, device, train_ds.action_mean, train_ds.action_std, horizon,
            loss_weights=lcfg, class_weights=class_weights, amp=use_amp,
        )
        rec = {
            "epoch": epoch + 1,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": train_loss_sum / max(1, train_n),
            **val_metrics,
            "val_pred_loss": val_pred_metrics["val_loss"],
            "val_pred_dq_mae_rad": val_pred_metrics.get("dq_mae_rad", 0.0),
            "val_pred_mode_acc": val_pred_metrics.get("mode_acc", 0.0),
            "val_pred_force_mae_N": val_pred_metrics.get("force_mae_N", 0.0),
            "val_pred_chunk_ade_rad": val_pred_metrics.get("chunk_ade_rad", 0.0),
            "seconds": time.time() - t0,
        }
        append_jsonl(rec, log_path)
        print(
            f"[rh ep {epoch+1:02d}/{epochs}] train={rec['train_loss']:.4f} val_gt={val_metrics['val_loss']:.4f} "
            f"val_pred={rec['val_pred_loss']:.4f} dq={val_metrics.get('dq_mae_rad',0):.4f} "
            f"pred_dq={rec['val_pred_dq_mae_rad']:.4f} mode={val_metrics.get('mode_acc',0):.4f} "
            f"pred_mode={rec['val_pred_mode_acc']:.4f} force={val_metrics.get('force_mae_N',0):.3f} "
            f"pred_force={rec['val_pred_force_mae_N']:.3f} ({rec['seconds']:.1f}s)",
            flush=True,
        )

        save_checkpoint(out_dir / "last.pt", model, optimizer, epoch + 1, cfg,
                        metrics=val_metrics, extra={"train_loss": rec["train_loss"], "class_weights": class_w,
                                                     "horizon": horizon})
        improved = False
        if val_metrics["val_loss"] < best_loss:
            best_loss, best_epoch, best_metrics = val_metrics["val_loss"], epoch + 1, val_metrics
            save_checkpoint(out_dir / "best.pt", model, optimizer, epoch + 1, cfg,
                            metrics=val_metrics, extra={"train_loss": rec["train_loss"], "class_weights": class_w,
                                                         "selection": "gt_val_loss", "horizon": horizon})
            improved = True
        if val_pred_metrics["val_loss"] < best_pred_loss:
            best_pred_loss = val_pred_metrics["val_loss"]
            best_pred_epoch, best_pred_metrics = epoch + 1, val_pred_metrics
            save_checkpoint(out_dir / "best_pred.pt", model, optimizer, epoch + 1, cfg,
                            metrics={**val_metrics, "val_pred_loss": val_pred_metrics["val_loss"],
                                     "val_pred_dq_mae_rad": val_pred_metrics.get("dq_mae_rad", 0.0),
                                     "val_pred_mode_acc": val_pred_metrics.get("mode_acc", 0.0),
                                     "val_pred_force_mae_N": val_pred_metrics.get("force_mae_N", 0.0)},
                            extra={"train_loss": rec["train_loss"], "class_weights": class_w,
                                   "selection": "pred_val_loss", "val_pred_metrics": val_pred_metrics,
                                   "horizon": horizon})
            improved = True
        if improved:
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"[2box-m2] early stop at epoch {epoch+1} (best_gt={best_epoch}, best_pred={best_pred_epoch})", flush=True)
                break

    summary = {
        "best_epoch": best_epoch, "best_val_loss": best_loss, "best_metrics": best_metrics,
        "best_pred_epoch": best_pred_epoch, "best_pred_val_loss": best_pred_loss,
        "best_pred_metrics": best_pred_metrics,
        "horizon": horizon,
        "output_dir": str(out_dir),
    }
    save_json(summary, out_dir / "summary.json")
    print("[2box-m2] done:", summary, flush=True)


if __name__ == "__main__":
    main()
