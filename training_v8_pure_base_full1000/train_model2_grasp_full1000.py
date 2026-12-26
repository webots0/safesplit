"""v8_pure_base 模型 2 训练：冻结 base + 冻结 TRANSPORT 分支 + 训练抓取接近/下降分支。

用法:
  python -u training_v8_pure_base/train_model2_base.py \
      --config training_v8_pure_base/configs/model2_base.yaml
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "training"), str(ROOT / "training_v8"), str(ROOT / "training_v8_ft500"),
           str(ROOT / "training_v8_2box"), str(ROOT / "training_v8_goal"),
           str(ROOT / "training_v8_pure"), str(ROOT / "training_v8_pure_base"),
           str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dataset_grasp import GraspDemoDataset
from dataset_v8 import make_loader
from losses.losses import model2_loss
from losses.metrics import compute_model2_metrics
from model2_base_branch import ActionChunkPolicyPureBaseBranch
from utils.checkpoint import load_checkpoint, save_checkpoint
from utils.common import append_jsonl, load_yaml, resolve_path, save_json, set_seed
from utils.train_utils import count_parameters, get_device, make_warmup_cosine_scheduler, move_batch


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="training_v8_pure_base/configs/model2_base.yaml")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--tag", default="")
    return ap.parse_args()


def build_wrapper(base_cfg, phase_mean, phase_std, ee2d_mean, ee2d_std, transport_hidden, grasp_hidden):
    m = base_cfg["model2"]
    return ActionChunkPolicyPureBaseBranch(
        d_model=int(m["d_model"]), n_heads=int(m.get("n_heads", 4)),
        dropout=float(m["dropout"]), state_layers=int(m.get("state_layers", 2)),
        safety_layers=int(m.get("safety_layers", 1)), fusion_layers=int(m.get("fusion_layers", 2)),
        decoder_layers=int(m.get("decoder_layers", 2)), ffn=int(m.get("ffn", 512)),
        horizon=int(m.get("horizon", 2)), bbox_dim=int(m.get("bbox_dim", 8)),
        transport_hidden=int(transport_hidden), grasp_hidden=int(grasp_hidden),
        phase_mean=phase_mean, phase_std=phase_std,
        ee2d_mean=ee2d_mean, ee2d_std=ee2d_std,
    )


def main():
    args = parse_args()
    cfg = load_yaml(args.config)
    set_seed(cfg.get("seed", 42))
    device = get_device()
    dcfg = cfg["data"]; bcfg = cfg["model2"]; tcfg = cfg["train"]; lcfg = cfg["loss"]
    horizon = int(bcfg.get("horizon", 2))
    epochs = args.epochs if args.epochs is not None else int(tcfg["epochs"])
    transport_hidden = int(bcfg.get("transport_hidden", 256))
    grasp_hidden = int(bcfg.get("grasp_hidden", 256))
    data_dir = resolve_path(dcfg["data_dir"])
    subset_file = resolve_path(dcfg.get("subset_file", "training_v8_ft500/subset_500.json"))
    labels_dir = resolve_path(dcfg.get("labels_dir", "dataset_v9_phase"))
    pred_dir = resolve_path(tcfg["pred_cache_dir"])
    norm = json.loads((data_dir / "metadata" / "normalization.json").read_text(encoding="utf-8"))
    state_mean = np.asarray(norm["state"]["mean"], dtype=np.float32)
    state_std = np.asarray(norm["state"]["std"], dtype=np.float32)
    action_mean = np.asarray(norm["action"]["mean"], dtype=np.float32)
    action_std = np.asarray(norm["action"]["std"], dtype=np.float32)
    phase_mean = state_mean[30:41].tolist()
    phase_std = state_std[30:41].tolist()

    base_ckpt = load_checkpoint(resolve_path(tcfg["base_ckpt"]), map_location="cpu")
    pure_ckpt = load_checkpoint(resolve_path(tcfg["transport_ckpt"]), map_location="cpu")
    base_cfg = copy.deepcopy(base_ckpt.get("config") or {})
    base_cfg["model2"] = dict(base_cfg.get("model2", {}))
    base_cfg["model2"].update({
        "horizon": horizon, "bbox_dim": 8,
        "use_base_branch": True, "use_branch": False, "use_servo": False,
        "transport_hidden": transport_hidden, "grasp_hidden": grasp_hidden,
    })
    model = build_wrapper(base_cfg, phase_mean, phase_std, state_mean[41:43].tolist(),
                          state_std[41:43].tolist(), transport_hidden, grasp_hidden)
    model.base.load_state_dict(base_ckpt["model_state_dict"])
    # 冻结沿用 v8_pure 的 TRANSPORT 分支权重（只加载 transport_head.*）
    pure_sd = pure_ckpt["model_state_dict"]
    transport_sd = {k[len("transport_head."):]: v for k, v in pure_sd.items() if k.startswith("transport_head.")}
    missing = model.transport_head.load_state_dict(transport_sd, strict=True)
    print(f"[base-branch] loaded transport_head from {resolve_path(tcfg['transport_ckpt'])} missing={missing}", flush=True)
    init_grasp = tcfg.get("init_grasp_from")
    if init_grasp:
        g_ck = load_checkpoint(resolve_path(init_grasp), map_location="cpu")
        g_sd = {k[len("grasp_head."):]: v for k, v in g_ck["model_state_dict"].items() if k.startswith("grasp_head.")}
        gm = model.grasp_head.load_state_dict(g_sd, strict=True)
        print(f"[base-branch] loaded grasp_head from {resolve_path(init_grasp)} missing={gm}", flush=True)
    model.base.eval(); model.transport_head.eval()
    for p in model.base.parameters():
        p.requires_grad = False
    for p in model.transport_head.parameters():
        p.requires_grad = False
    model.to(device)
    print(f"[base-branch] base_ckpt={resolve_path(tcfg['base_ckpt'])} trainable={count_parameters(model, trainable_only=True):,}", flush=True)

    train_preds = torch.load(str(pred_dir / "train.pt"), map_location="cpu")
    val_preds = torch.load(str(pred_dir / "val.pt"), map_location="cpu")
    common = dict(data_dir=data_dir, subset_file=subset_file, state_mean=state_mean, state_std=state_std,
                  action_mean=action_mean, action_std=action_std, labels_dir=labels_dir,
                  horizon=horizon, seed=cfg.get("seed", 42),
                  max_step_above=float(dcfg.get("max_step_above", 0.06)),
                  max_step_descend=float(dcfg.get("max_step_descend", 0.035)),
                  gain=float(dcfg.get("gain", 0.75)),
                  phases=tuple(dcfg.get("phases", [1, 2])))
    train_ds = GraspDemoDataset(split="train", bbox_pred_cache=train_preds,
                                mix_prob=float(dcfg.get("mix_prob", 0.5)),
                                noise_bbox=float(dcfg.get("noise_bbox", 0.0)),
                                aug_prob=float(dcfg.get("aug_prob", 0.5)),
                                synth_per_sample=int(dcfg.get("synth_per_sample", 0)), **common)
    val_ds = GraspDemoDataset(split="val", bbox_pred_cache=None, mix_prob=0.0,
                              noise_bbox=0.0, aug_prob=0.0, synth_per_sample=0, **common)
    val_pred_ds = GraspDemoDataset(split="val", bbox_pred_cache=val_preds, mix_prob=1.0,
                                   noise_bbox=0.0, aug_prob=0.0, synth_per_sample=0, **common)
    print(f"[base-branch] train={len(train_ds)} val={len(val_ds)} val_pred={len(val_pred_ds)}", flush=True)
    batch_size = int(dcfg.get("batch_size", 256))
    train_loader = make_loader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = make_loader(val_ds, batch_size=1024, shuffle=False, num_workers=0)
    val_pred_loader = make_loader(val_pred_ds, batch_size=1024, shuffle=False, num_workers=0)

    class_w = None
    try:
        sa = load_checkpoint(resolve_path("training_v8/outputs/model2/stageA_best.pt"), map_location="cpu")
        class_w = sa.get("class_weights")
    except Exception:
        pass
    if class_w is None:
        class_w = [0.274, 2.413, 0.313]
    class_weights = torch.tensor(class_w, dtype=torch.float32, device=device)
    am_t = torch.as_tensor(action_mean, dtype=torch.float32, device=device)
    as_t = torch.as_tensor(action_std, dtype=torch.float32, device=device)

    optimizer = torch.optim.AdamW(model.grasp_head.parameters(), lr=float(tcfg["lr"]),
                                  weight_decay=float(tcfg.get("weight_decay", 1e-4)))
    steps_per_epoch = max(1, len(train_loader))
    scheduler = make_warmup_cosine_scheduler(optimizer, steps_per_epoch * epochs,
                                             warmup_ratio=float(tcfg.get("warmup_ratio", 0.05)))
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    out_dir = resolve_path(tcfg["output_dir"] + (("_" + args.tag) if args.tag else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(base_cfg, out_dir / "config_used.json")
    log_path = out_dir / "train_log.jsonl"
    if log_path.exists():
        log_path.unlink()

    def evaluate(loader):
        model.eval()
        tot, n = 0.0, 0
        preds = {"dq": [], "dgap": [], "mode": [], "force": []}
        tgts, masks = [], []
        with torch.no_grad():
            for b in loader:
                b = move_batch(b, device)
                out = model.grasp_forward(b["state_hist"], b["bbox"])
                losses = model2_loss(out, b, am_t, as_t, weights=lcfg, class_weights=class_weights)
                B = b["state_hist"].size(0)
                tot += float(losses["total"].item()) * B; n += B
                preds["dq"].append(out["dq"].float().cpu().numpy())
                preds["dgap"].append(out["dgap"].float().cpu().numpy())
                preds["mode"].append(out["mode_logits"].float().cpu().numpy())
                preds["force"].append(out["force"].float().cpu().numpy())
                tgts.append(b["action_target"].cpu().numpy()); masks.append(b["action_target_mask"].cpu().numpy())
        dq = np.concatenate(preds["dq"]); dgap = np.concatenate(preds["dgap"])
        mode = np.concatenate(preds["mode"]); force = np.concatenate(preds["force"])
        tgt = np.concatenate(tgts); mask = np.concatenate(masks)
        m = {"loss": tot / max(1, n)}
        m.update(compute_model2_metrics(dq, dgap, mode, force, tgt, mask, action_mean, action_std))
        return m

    best_loss, best_epoch, best_metrics = 1e9, -1, None
    for ep in range(epochs):
        t0 = time.time()
        model.train(); model.base.eval(); model.transport_head.eval()
        loss_sum, n_sum = 0.0, 0
        for b in train_loader:
            b = move_batch(b, device)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                out = model.grasp_forward(b["state_hist"], b["bbox"])
                losses = model2_loss(out, b, am_t, as_t, weights=lcfg, class_weights=class_weights)
                loss = losses["total"]
            B = b["state_hist"].size(0)
            loss_sum += float(loss.item()) * B; n_sum += B
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.grasp_head.parameters(), 1.0)
            scaler.step(optimizer); scaler.update()
            scheduler.step()
        vm = evaluate(val_loader)
        vp = evaluate(val_pred_loader)
        rec = {"epoch": ep + 1, "lr": optimizer.param_groups[0]["lr"],
               "train_loss": loss_sum / max(1, n_sum),
               "val_gt_loss": vm["loss"], "val_gt_dq_mae_rad": vm["dq_mae_rad"],
               "val_pred_loss": vp["loss"], "val_pred_dq_mae_rad": vp["dq_mae_rad"],
               "val_pred_mode_acc": vp["mode_acc"], "val_pred_force_mae_N": vp["force_mae_N"],
               "seconds": time.time() - t0}
        append_jsonl(rec, log_path)
        if ep < 3 or (ep + 1) % 10 == 0:
            print(f"[base-branch ep {ep+1:03d}/{epochs}] train={rec['train_loss']:.4f} val_gt_dq={vm['dq_mae_rad']:.4f} "
                  f"val_pred_dq={vp['dq_mae_rad']:.4f} mode={vp['mode_acc']:.4f} force={vp['force_mae_N']:.3f} "
                  f"({rec['seconds']:.1f}s)", flush=True)
        if vp["dq_mae_rad"] < best_loss:
            best_loss, best_epoch, best_metrics = vp["dq_mae_rad"], ep + 1, {"val_pred": vp, "val_gt": vm}
            extra = {"selection": "val_pred_dq_mae_rad", "epoch": ep + 1, "class_weights": class_w,
                     "horizon": horizon, "base_ckpt": str(resolve_path(tcfg["base_ckpt"])),
                     "transport_ckpt": str(resolve_path(tcfg["transport_ckpt"])),
                     "grasp_head_only": True}
            save_checkpoint(out_dir / "best_pred.pt", model, None, ep + 1, base_cfg,
                            metrics={"val_pred_dq_mae_rad": vp["dq_mae_rad"],
                                     "val_pred_mode_acc": vp["mode_acc"], "val_pred_force_mae_N": vp["force_mae_N"]},
                            extra=extra)
            save_checkpoint(out_dir / "best.pt", model, None, ep + 1, base_cfg,
                            metrics={"val_pred_dq_mae_rad": best_loss}, extra=extra)
    summary = {"best_epoch": best_epoch, "best_val_pred_dq_mae_rad": best_loss, "best_metrics": best_metrics,
               "epochs": epochs, "output_dir": str(out_dir)}
    save_json(summary, out_dir / "summary.json")
    print("[base-branch] done:", summary, flush=True)


if __name__ == "__main__":
    main()
