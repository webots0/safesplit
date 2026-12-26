"""统一 VLA 训练：冻结预训练模型 1 视觉-语言-动作历史 backbone，训练状态/动作共享融合 Transformer。

用法:
  python -u training_v8_vla/train_vla.py \
      --config training_v8_vla/configs/vla.yaml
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
           str(ROOT / "training_v8_pure_base"), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dataset_vla import VLAFrameDataset
from dataset_v8 import make_loader
from losses.losses import model2_loss
from losses.metrics import compute_model2_metrics
from model_vla import build_vla_model
from utils.checkpoint import load_checkpoint, save_checkpoint
from utils.common import append_jsonl, load_yaml, resolve_path, save_json, set_seed
from utils.train_utils import count_parameters, get_device, make_warmup_cosine_scheduler, move_batch

VLA_PREFIXES = (
    "state_in", "state_pos", "state_encoder",
    "bbox_g_in", "bbox_p_in", "vla_type_emb", "vla_pos", "vla_encoder",
    "action_queries", "action_query_pos", "action_decoder",
    "dq_head", "mode_head", "dgap_head", "force_head",
)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="training_v8_vla/configs/vla.yaml")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--tag", default="")
    return ap.parse_args()


def eval_loader(model, loader, device, am_t, as_t, action_mean, action_std, lcfg, class_weights):
    model.eval()
    tot, n = 0.0, 0
    preds = {"dq": [], "dgap": [], "mode": [], "force": []}
    tgts, masks, phases = [], [], []
    with torch.no_grad():
        for b in loader:
            b = move_batch(b, device)
            out = model.action_forward_features(b, b["state_hist"])
            losses = model2_loss(out, b, am_t, as_t, weights=lcfg, class_weights=class_weights)
            B = b["state_hist"].size(0)
            tot += float(losses["total"].item()) * B; n += B
            preds["dq"].append(out["dq"].float().cpu().numpy())
            preds["dgap"].append(out["dgap"].float().cpu().numpy())
            preds["mode"].append(out["mode_logits"].float().cpu().numpy())
            preds["force"].append(out["force"].float().cpu().numpy())
            tgts.append(b["action_target"].cpu().numpy())
            masks.append(b["action_target_mask"].cpu().numpy())
            phases.append(b["phase"].cpu().numpy())
    dq = np.concatenate(preds["dq"]); dgap = np.concatenate(preds["dgap"])
    mode = np.concatenate(preds["mode"]); force = np.concatenate(preds["force"])
    tgt = np.concatenate(tgts); mask = np.concatenate(masks); ph = np.concatenate(phases)
    m = {"loss": tot / max(1, n)}
    m.update(compute_model2_metrics(dq, dgap, mode, force, tgt, mask, action_mean, action_std))
    per_phase = {}
    for p in sorted(set(int(x) for x in ph)):
        idx = ph == p
        mm = compute_model2_metrics(dq[idx], dgap[idx], mode[idx], force[idx], tgt[idx], mask[idx], action_mean, action_std)
        per_phase[str(p)] = {"samples": int(idx.sum()), **mm}
    return m, per_phase


def main():
    args = parse_args()
    cfg = load_yaml(args.config)
    set_seed(cfg.get("seed", 43))
    device = get_device()
    dcfg = cfg["data"]; tcfg = cfg["train"]; lcfg = cfg["loss"]
    epochs = args.epochs if args.epochs is not None else int(tcfg["epochs"])
    horizon = int(cfg["vla"].get("horizon", 2))
    data_dir = resolve_path(dcfg["data_dir"])
    subset_file = resolve_path(dcfg.get("subset_file", "training_v8_ft500/subset_500.json"))
    labels_dir = resolve_path(dcfg.get("labels_dir", "dataset_v9_phase"))
    cache_dir = resolve_path(dcfg["feature_cache_dir"])
    norm = json.loads((data_dir / "metadata" / "normalization.json").read_text(encoding="utf-8"))
    sm = np.asarray(norm["state"]["mean"], dtype=np.float32)
    ss = np.asarray(norm["state"]["std"], dtype=np.float32)
    am = np.asarray(norm["action"]["mean"], dtype=np.float32)
    asd = np.asarray(norm["action"]["std"], dtype=np.float32)
    cfg = copy.deepcopy(cfg)
    cfg["vla"]["phase_mean"] = sm[30:41].tolist()
    cfg["vla"]["phase_std"] = ss[30:41].tolist()

    model = build_vla_model(cfg).to(device)
    init_from = tcfg.get("init_from")
    if init_from:
        ck0 = load_checkpoint(resolve_path(init_from), map_location="cpu")
        missing, unexpected = model.load_state_dict(ck0["model_state_dict"], strict=False)
        print(f"[vla] fine-tune init={resolve_path(init_from)} missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    else:
        m1_ck = load_checkpoint(resolve_path(tcfg["model1_ckpt"]), map_location="cpu")
        missing, unexpected = model.load_state_dict(m1_ck["model_state_dict"], strict=False)
        print(f"[vla] init model1={resolve_path(tcfg['model1_ckpt'])} missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    n_trainable = 0
    for n, p in model.named_parameters():
        keep = n.startswith(VLA_PREFIXES)
        p.requires_grad = keep
        if keep:
            n_trainable += p.numel()
    print(f"[vla] total_params={count_parameters(model):,} trainable={n_trainable:,} horizon={horizon} epochs={epochs}", flush=True)

    train_feats = torch.load(str(cache_dir / "train.pt"), map_location="cpu")
    val_feats = torch.load(str(cache_dir / "val.pt"), map_location="cpu")
    common = dict(data_dir=data_dir, subset_file=subset_file, labels_dir=labels_dir,
                  state_mean=sm, state_std=ss, action_mean=am, action_std=asd, horizon=horizon,
                  max_step_above=float(dcfg.get("max_step_above", 0.06)),
                  max_step_descend=float(dcfg.get("max_step_descend", 0.035)),
                  max_step_transport=float(dcfg.get("max_step_transport", 0.04)),
                  gain_grasp=float(dcfg.get("gain_grasp", 0.75)))
    train_ds = VLAFrameDataset(split="train", feature_cache=train_feats, **common)
    val_ds = VLAFrameDataset(split="val", feature_cache=val_feats, **common)
    if bool(dcfg.get("use_synthetic", False)):
        from torch.utils.data import ConcatDataset
        from dataset_synth import SyntheticToVLA
        from dataset_grasp import GraspDemoDataset
        from train_model2_pure import TransportDemoDataset
        pred_dir = resolve_path(cfg["train"].get("pred_cache_dir", "training_v8_2box/outputs/model1_preds_500"))
        train_preds = torch.load(str(pred_dir / "train.pt"), map_location="cpu")
        synth_per = int(dcfg.get("synth_per_sample", 1))
        g_ds = GraspDemoDataset(
            data_dir=data_dir, subset_file=subset_file, split="train",
            state_mean=sm, state_std=ss, action_mean=am, action_std=asd,
            labels_dir=labels_dir, bbox_pred_cache=train_preds,
            mix_prob=float(dcfg.get("mix_prob", 0.5)), horizon=horizon,
            seed=cfg.get("seed", 42), noise_bbox=float(dcfg.get("noise_bbox", 0.005)),
            aug_prob=float(dcfg.get("aug_prob", 0.5)), synth_per_sample=synth_per,
            max_step_above=float(dcfg.get("max_step_above", 0.06)),
            max_step_descend=float(dcfg.get("max_step_descend", 0.035)),
            gain=float(dcfg.get("gain_grasp", 0.75)),
        )
        t_ds = TransportDemoDataset(
            data_dir=data_dir, subset_file=subset_file, split="train",
            state_mean=sm, state_std=ss, action_mean=am, action_std=asd,
            labels_dir=labels_dir, bbox_pred_cache=train_preds,
            mix_prob=float(dcfg.get("mix_prob", 0.5)), horizon=horizon,
            seed=cfg.get("seed", 42), noise_bbox=float(dcfg.get("noise_bbox", 0.005)),
            aug_prob=float(dcfg.get("aug_prob", 0.5)), max_step=float(dcfg.get("max_step_transport", 0.04)),
            synth_per_sample=synth_per,
        )
        dm = int(cfg["model1"]["d_model"])
        train_ds = ConcatDataset([
            train_ds,
            SyntheticToVLA(g_ds, sm, ss, d_model=dm),
            SyntheticToVLA(t_ds, sm, ss, d_model=dm),
        ])
    print(f"[vla] train={len(train_ds)} val={len(val_ds)}", flush=True)
    bs = int(dcfg.get("batch_size", 256))
    train_loader = make_loader(train_ds, batch_size=bs, shuffle=True, num_workers=0)
    val_loader = make_loader(val_ds, batch_size=1024, shuffle=False, num_workers=0)

    class_w = None
    try:
        sa = load_checkpoint(resolve_path("training_v8/outputs/model2/stageA_best.pt"), map_location="cpu")
        class_w = sa.get("class_weights")
    except Exception:
        pass
    if class_w is None:
        class_w = [0.274, 2.413, 0.313]
    class_weights = torch.tensor(class_w, dtype=torch.float32, device=device)
    am_t = torch.as_tensor(am, dtype=torch.float32, device=device)
    as_t = torch.as_tensor(asd, dtype=torch.float32, device=device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=float(tcfg["lr"]), weight_decay=float(tcfg.get("weight_decay", 0.01)))
    scheduler = make_warmup_cosine_scheduler(optimizer, max(1, len(train_loader)) * epochs,
                                             warmup_ratio=float(tcfg.get("warmup_ratio", 0.05)))
    use_amp = bool(tcfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    out_dir = resolve_path(tcfg["output_dir"] + (("_" + args.tag) if args.tag else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(cfg, out_dir / "config_used.json")
    log_path = out_dir / "train_log.jsonl"
    if log_path.exists():
        log_path.unlink()

    best_score, best_epoch, best_metrics = 1e9, -1, None
    for ep in range(epochs):
        t0 = time.time()
        model.train()
        # 冻结的视觉-语言 backbone 不参与 forward，保持 eval
        loss_sum, n_sum = 0.0, 0
        for b in train_loader:
            b = move_batch(b, device)
            with torch.cuda.amp.autocast(enabled=use_amp):
                out = model.action_forward_features(b, b["state_hist"])
                losses = model2_loss(out, b, am_t, as_t, weights=lcfg, class_weights=class_weights)
                loss = losses["total"]
            B = b["state_hist"].size(0)
            loss_sum += float(loss.item()) * B; n_sum += B
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, float(tcfg.get("grad_clip", 1.0)))
            scaler.step(optimizer); scaler.update()
            scheduler.step()
        vm, vph = eval_loader(model, val_loader, device, am_t, as_t, am, asd, lcfg, class_weights)
        p_dq = [vph[p]["dq_mae_rad"] for p in ("1", "2", "6") if p in vph]
        p126 = float(np.mean(p_dq)) if p_dq else 0.0
        score = float(vm["dq_mae_rad"] + 0.5 * p126)
        rec = {"epoch": ep + 1, "lr": optimizer.param_groups[0]["lr"],
               "train_loss": loss_sum / max(1, n_sum), "val_dq_mae_rad": vm["dq_mae_rad"],
               "val_mode_acc": vm["mode_acc"], "val_force_mae_N": vm["force_mae_N"],
               "val_phase126_dq_mae_rad": p126, "val_score": score, "seconds": time.time() - t0,
               "val_per_phase": {k: {"samples": v["samples"], "dq_mae_rad": v["dq_mae_rad"],
                                      "chunk_ade_rad": v["chunk_ade_rad"]} for k, v in vph.items()}}
        append_jsonl(rec, log_path)
        if ep < 3 or (ep + 1) % 5 == 0:
            print(f"[vla ep {ep+1:03d}/{epochs}] train={rec['train_loss']:.4f} val_dq={vm['dq_mae_rad']:.5f} "
                  f"p126_dq={p126:.5f} mode={vm['mode_acc']:.4f} force={vm['force_mae_N']:.3f} "
                  f"({rec['seconds']:.1f}s)", flush=True)
        if score < best_score:
            best_score, best_epoch, best_metrics = score, ep + 1, {"val": vm, "val_per_phase": vph}
            extra = {"selection": "val_dq_plus_half_phase126_dq", "epoch": ep + 1,
                     "class_weights": class_w, "horizon": horizon,
                     "model1_backbone": str(resolve_path(tcfg["model1_ckpt"])),
                     "note": "visual-language backbone frozen from model1_2box; unified state/action transformer trained"}
            save_checkpoint(out_dir / "best_pred.pt", model, None, ep + 1, cfg,
                            metrics={"val_dq_mae_rad": vm["dq_mae_rad"], "val_mode_acc": vm["mode_acc"],
                                     "val_force_mae_N": vm["force_mae_N"]}, extra=extra)
            save_checkpoint(out_dir / "best.pt", model, None, ep + 1, cfg,
                            metrics={"val_dq_mae_rad": vm["dq_mae_rad"]}, extra=extra)
    summary = {"best_epoch": best_epoch, "best_score": best_score, "best_metrics": best_metrics,
               "epochs": epochs, "output_dir": str(out_dir)}
    save_json(summary, out_dir / "summary.json")
    print("[vla] done:", {"best_epoch": best_epoch, "best_score": best_score}, flush=True)


if __name__ == "__main__":
    main()
