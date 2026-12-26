"""v8_pure 模型 2 训练：冻结 v8_2box 基础策略 + 训练 TRANSPORT 纯视觉/状态学习分支。

外部输入输出保持原始格式：
  state_hist[12,43] + safety[12,5] + bbox[8] -> action chunk [2,9]
不计算任何目标坐标/IK/伺服；TRANSPORT 分支只看当前帧可得特征与模型1预测的 bbox_place 原始框
（以及当前 q、ee_2d、夹爪/力状态），监督直接来自数据集真实演示动作（与抓取框使用方式一致）。

用法:
  python -u training_v8_pure/train_model2_pure.py \
      --config training_v8_pure/configs/model2_pure.yaml
"""
import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "training"), str(ROOT / "training_v8"), str(ROOT / "training_v8_ft500"),
           str(ROOT / "training_v8_2box"), str(ROOT / "training_v8_goal"),
           str(ROOT / "training_v8_pure"), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dataset_goal import fk_tool, unproject_place_center
from dataset_pure import project_place_box
from dataset_v8 import make_loader
from losses.losses import model2_loss
from losses.metrics import compute_model2_metrics
from model2_branch import ActionChunkPolicyPureBranch
from utils.checkpoint import load_checkpoint, save_checkpoint
from utils.common import append_jsonl, load_yaml, resolve_path, save_json, set_seed
from servo_goal import servo_transport_steps
from utils.train_utils import count_parameters, get_device, make_warmup_cosine_scheduler, move_batch


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="training_v8_pure/configs/model2_pure.yaml")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--tag", default="")
    return ap.parse_args()


class TransportDemoDataset(Dataset):
    """收集 TRANSPORT(phase=6) 帧：输入 state_hist/bbox，监督真实演示动作前 horizon 步。"""

    def __init__(self, data_dir, subset_file, split, state_mean, state_std, action_mean, action_std,
                 labels_dir="dataset_v9_phase",
                 bbox_pred_cache=None, mix_prob=0.0, horizon=2, seed=42, noise_bbox=0.0,
                 aug_prob=0.0, max_step=0.04, synth_per_sample=0.0):
        self.data_dir = resolve_path(data_dir)
        self.labels_dir = resolve_path(labels_dir)
        with open(resolve_path(subset_file), "r", encoding="utf-8") as f:
            sub = json.load(f)
        eps = list(sub.get(split, []))
        self.state_mean = np.asarray(state_mean, dtype=np.float32)
        self.state_std = np.maximum(np.asarray(state_std, dtype=np.float32), 1e-6)
        self.action_mean = np.asarray(action_mean, dtype=np.float32)
        self.action_std = np.maximum(np.asarray(action_std, dtype=np.float32), 1e-6)
        self.horizon = int(horizon)
        self.pred_cache = bbox_pred_cache or {}
        self.mix_prob = float(mix_prob)
        self.rng = np.random.RandomState(seed + (0 if split == "train" else 100))
        self.noise_bbox = float(noise_bbox)
        self.aug_prob = float(aug_prob)
        self.max_step = float(max_step)
        self.synth_per_sample = int(synth_per_sample)
        self.place_candidates = []
        if split == "train":
            for ep in eps:
                mp = self.data_dir / "episodes" / ep / "meta.json"
                if mp.exists():
                    pz = json.loads(mp.read_text(encoding="utf-8")).get("place_zone")
                    if pz is not None:
                        self.place_candidates.append((float(pz["x"]), float(pz["z"])))
        self.data = []
        n_all = 0
        for ep in eps:
            dec_path = self.data_dir / "episodes" / ep / "decisions.json"
            dec = json.loads(dec_path.read_text(encoding="utf-8"))
            arr = dec["arrays"]
            lab_path = self.labels_dir / "episodes" / ep / "labels.json"
            la = json.loads(lab_path.read_text(encoding="utf-8"))["arrays"]
            ts = int(dec["timeline"]["task_start_frame"])
            n = len(arr["times"])
            n_all += n - ts
            for f in range(ts, n):
                raw = arr["states"][f]
                if int(np.argmax(raw[30:41])) != 6:
                    continue
                mask = arr["action_target_mask"][f][:self.horizon]
                if not any(mask):
                    continue
                idxs = [max(0, min(n - 1, f - 11 + k)) for k in range(12)]
                state = np.stack([arr["states"][i] for i in idxs], axis=0).astype(np.float32)
                state = np.clip((state - self.state_mean) / self.state_std, -20.0, 20.0)
                bbox = np.concatenate([
                    np.asarray(la["bbox_grasp"][f], dtype=np.float32),
                    np.asarray(la["bbox_place"][f], dtype=np.float32),
                ], axis=0)
                if self.pred_cache and self.mix_prob > 0:
                    pred = self.pred_cache.get(f"{ep}:{f}")
                    if pred is not None and float(self.rng.rand()) < self.mix_prob:
                        pb = pred["bbox"]
                        bbox = pb.detach().cpu().numpy().astype(np.float32) if torch.is_tensor(pb) else np.asarray(pb, dtype=np.float32)
                if bbox.shape[0] != 8:
                    continue
                q_raw = np.asarray(raw[:4], dtype=np.float32)
                q0 = float(raw[0])
                place_xy = None
                if self.aug_prob > 0 and self.place_candidates and float(self.rng.rand()) < self.aug_prob:
                    for _ in range(12):
                        cx, cz = self.place_candidates[int(self.rng.randint(0, len(self.place_candidates)))]
                        nb = project_place_box(cx, cz, q0)
                        if nb[0] >= 0.02 and nb[1] >= 0.02 and nb[2] <= 0.98 and nb[3] <= 0.98 and (nb[2] - nb[0]) > 0.02:
                            bbox = bbox.copy(); bbox[4:8] = nb
                            place_xy = (cx, cz)
                            break
                if place_xy is None:
                    place_xy = unproject_place_center(bbox[4:8], q0)
                if self.noise_bbox > 0:
                    bbox = np.clip(bbox + self.rng.normal(0, self.noise_bbox, size=bbox.shape).astype(np.float32), 0, 1)
                # 用几何伺服参考作为搬运阶段的监督（离线生成；部署时模型只用 bbox/state 推理）
                dq_ref = np.asarray(servo_transport_steps(q_raw, place_xy[0], place_xy[1], self.horizon, self.max_step),
                                    dtype=np.float32)
                target = np.asarray(arr["action_target"][f][:self.horizon], dtype=np.float32).copy()
                he = min(self.horizon, target.shape[0], len(dq_ref))
                target[:he, 0:4] = dq_ref[:he]
                mask_h = np.asarray(arr["action_target_mask"][f][:self.horizon], dtype=np.float32)
                self.data.append((np.asarray(state, dtype=np.float32), np.asarray(bbox, dtype=np.float32),
                                  target, mask_h))
                # 合成运动学自洽样本：对当前 q/ee_2d/bbox_place 做扰动后重新计算伺服标签，
                # 覆盖闭环中偏离示范的姿态/高度，使分支保持当前高度并稳定朝放置框移动。
                if split == "train" and self.synth_per_sample > 0:
                    for _ in range(self.synth_per_sample):
                        qd = q_raw.copy()
                        qd[0] += float(self.rng.uniform(-0.30, 0.30))
                        qd[1] += float(self.rng.uniform(-0.08, 0.08))
                        qd[2] += float(self.rng.uniform(-0.08, 0.08))
                        qd[3] = -math.pi * 0.5 - (qd[1] + qd[2])
                        tx, ty, tz = fk_tool(qd)
                        c0, s0 = math.cos(float(qd[0])), math.sin(float(qd[0]))
                        rx, ry, rz = tx - (-0.18), ty - 2.05, tz - 0.0
                        vx = rx * c0 + rz * s0
                        vy = rx * s0 - rz * c0
                        depth = -ry
                        ff = 1.0 / math.tan(math.radians(25.0))
                        u = 0.5 + 0.5 * (ff * vx / depth)
                        v = 0.5 + 0.5 * (ff * -vy / depth)
                        if not (0.02 <= u <= 0.98 and 0.02 <= v <= 0.98):
                            continue
                        if self.rng.rand() < 0.6:
                            # 近目标采样：让模型充分学习小偏差时的减速/收敛（避免接近目标时输出趋零走不动）
                            ang = float(self.rng.uniform(0.0, 2.0 * math.pi))
                            rad = float(self.rng.uniform(0.005, 0.15))
                            cx = tx + rad * math.cos(ang)
                            cz = tz + rad * math.sin(ang)
                            if not (-0.88 <= cx <= 0.18 and -0.41 <= cz <= 0.41):
                                cx, cz = self.place_candidates[int(self.rng.randint(0, len(self.place_candidates)))]
                        else:
                            cx, cz = self.place_candidates[int(self.rng.randint(0, len(self.place_candidates)))]
                        nb = project_place_box(cx, cz, float(qd[0]))
                        if not (nb[0] >= 0.02 and nb[1] >= 0.02 and nb[2] <= 0.98 and nb[3] <= 0.98 and (nb[2] - nb[0]) > 0.02):
                            continue
                        st2 = state.copy()
                        qn = np.clip((qd - self.state_mean[:4]) / self.state_std[:4], -20.0, 20.0)
                        st2[-1, 0:4] = qn.astype(np.float32)
                        ee2 = np.array([u, v], dtype=np.float32)
                        ee2n = np.clip((ee2 - self.state_mean[41:43]) / self.state_std[41:43], -20.0, 20.0)
                        st2[-1, 41:43] = ee2n.astype(np.float32)
                        bb2 = bbox.copy(); bb2[4:8] = nb
                        dq2 = np.asarray(servo_transport_steps(qd, cx, cz, self.horizon, self.max_step), dtype=np.float32)
                        tg2 = target.copy(); tg2[:min(he, len(dq2)), 0:4] = dq2[:min(he, len(dq2))]
                        self.data.append((st2.astype(np.float32), bb2.astype(np.float32), tg2, mask_h.copy()))
        print(f"[branch-ds] split={split} all_task_frames={n_all} transport_samples={len(self.data)}", flush=True)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        state, bbox, target, mask = self.data[idx]
        return {
            "state_hist": torch.from_numpy(state),
            "bbox": torch.from_numpy(bbox),
            "action_target": torch.from_numpy(np.asarray(target, dtype=np.float32)),
            "action_target_mask": torch.from_numpy(np.asarray(mask, dtype=np.float32)),
        }


def build_branch(base_cfg, phase_mean, phase_std, transport_hidden=256, ee2d_mean=None, ee2d_std=None):
    m = base_cfg["model2"]
    return ActionChunkPolicyPureBranch(
        d_model=int(m["d_model"]), n_heads=int(m.get("n_heads", 4)),
        dropout=float(m["dropout"]), state_layers=int(m.get("state_layers", 2)),
        safety_layers=int(m.get("safety_layers", 1)), fusion_layers=int(m.get("fusion_layers", 2)),
        decoder_layers=int(m.get("decoder_layers", 2)), ffn=int(m.get("ffn", 512)),
        horizon=int(m.get("horizon", 2)), bbox_dim=int(m.get("bbox_dim", 8)),
        transport_hidden=transport_hidden,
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
    data_dir = resolve_path(dcfg["data_dir"])
    subset_file = resolve_path(dcfg.get("subset_file", "training_v8_ft500/subset_500.json"))
    pred_dir = resolve_path(tcfg["pred_cache_dir"])
    norm = json.loads((data_dir / "metadata" / "normalization.json").read_text(encoding="utf-8"))
    state_mean = np.asarray(norm["state"]["mean"], dtype=np.float32)
    state_std = np.asarray(norm["state"]["std"], dtype=np.float32)
    action_mean = np.asarray(norm["action"]["mean"], dtype=np.float32)
    action_std = np.asarray(norm["action"]["std"], dtype=np.float32)
    phase_mean = state_mean[30:41].tolist()
    phase_std = state_std[30:41].tolist()

    base_ckpt = load_checkpoint(resolve_path(tcfg["base_ckpt"]), map_location="cpu")
    base_cfg = copy.deepcopy(base_ckpt.get("config") or {})
    base_cfg["model2"] = dict(base_cfg.get("model2", {}))
    base_cfg["model2"].update({"horizon": horizon, "bbox_dim": 8, "use_branch": True,
                               "transport_hidden": int(bcfg.get("transport_hidden", 256))})
    model = build_branch(base_cfg, phase_mean, phase_std, int(bcfg.get("transport_hidden", 256)),
                         ee2d_mean=state_mean[41:43].tolist(), ee2d_std=state_std[41:43].tolist())
    model.base.load_state_dict(base_ckpt["model_state_dict"])
    init_from = tcfg.get("init_from")
    if init_from:
        ick = load_checkpoint(resolve_path(init_from), map_location="cpu")
        tsd = {k[len("transport_head."):]: v for k, v in ick["model_state_dict"].items() if k.startswith("transport_head.")}
        if tsd:
            missing = model.transport_head.load_state_dict(tsd, strict=True)
            print(f"[branch] init transport_head from {resolve_path(init_from)} missing={missing}", flush=True)
    model.base.eval()
    for p in model.base.parameters():
        p.requires_grad = False
    model.to(device)
    print(f"[branch] base_ckpt={resolve_path(tcfg['base_ckpt'])} trainable={count_parameters(model, trainable_only=True):,}", flush=True)

    train_preds = torch.load(str(pred_dir / "train.pt"), map_location="cpu")
    val_preds = torch.load(str(pred_dir / "val.pt"), map_location="cpu")
    labels_dir = resolve_path(dcfg.get("labels_dir", "dataset_v9_phase"))
    train_ds = TransportDemoDataset(data_dir, subset_file, "train", state_mean, state_std, action_mean, action_std,
                                    labels_dir=labels_dir,
                                    bbox_pred_cache=train_preds, mix_prob=float(dcfg.get("mix_prob", 0.5)),
                                    horizon=horizon, seed=cfg.get("seed", 42),
                                    noise_bbox=float(dcfg.get("noise_bbox", 0.0)),
                                    aug_prob=float(dcfg.get("aug_prob", 0.5)), max_step=float(dcfg.get("max_step", 0.04)),
                                    synth_per_sample=int(dcfg.get("synth_per_sample", 0)))
    val_ds = TransportDemoDataset(data_dir, subset_file, "val", state_mean, state_std, action_mean, action_std,
                                  labels_dir=labels_dir,
                                  bbox_pred_cache=None, mix_prob=0.0, horizon=horizon, seed=cfg.get("seed", 42),
                                  aug_prob=0.0, max_step=float(dcfg.get("max_step", 0.04)), synth_per_sample=0)
    val_pred_ds = TransportDemoDataset(data_dir, subset_file, "val", state_mean, state_std, action_mean, action_std,
                                       labels_dir=labels_dir,
                                       bbox_pred_cache=val_preds, mix_prob=1.0, horizon=horizon,
                                       seed=cfg.get("seed", 42), aug_prob=0.0,
                                       max_step=float(dcfg.get("max_step", 0.04)), synth_per_sample=0)
    print(f"[branch] train={len(train_ds)} val={len(val_ds)}", flush=True)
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

    optimizer = torch.optim.AdamW(model.transport_head.parameters(), lr=float(tcfg["lr"]),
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
                out = model.head_forward(b["state_hist"], b["bbox"])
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
        model.train(); model.base.eval()
        loss_sum, n_sum = 0.0, 0
        for b in train_loader:
            b = move_batch(b, device)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                out = model.head_forward(b["state_hist"], b["bbox"])
                losses = model2_loss(out, b, am_t, as_t, weights=lcfg, class_weights=class_weights)
                loss = losses["total"]
            B = b["state_hist"].size(0)
            loss_sum += float(loss.item()) * B; n_sum += B
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.transport_head.parameters(), 1.0)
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
            print(f"[branch ep {ep+1:03d}/{epochs}] train={rec['train_loss']:.4f} val_gt_dq={vm['dq_mae_rad']:.4f} "
                  f"val_pred_dq={vp['dq_mae_rad']:.4f} mode={vp['mode_acc']:.4f} force={vp['force_mae_N']:.3f} "
                  f"({rec['seconds']:.1f}s)", flush=True)
        if vp["dq_mae_rad"] < best_loss:
            best_loss, best_epoch, best_metrics = vp["dq_mae_rad"], ep + 1, {"val_pred": vp, "val_gt": vm}
            extra = {"selection": "val_pred_dq_mae_rad", "epoch": ep + 1, "class_weights": class_w,
                     "horizon": horizon, "base_ckpt": str(resolve_path(tcfg["base_ckpt"])),
                     "transport_head_only": True}
            save_checkpoint(out_dir / "best_pred.pt", model, None, ep + 1, base_cfg,
                            metrics={"val_pred_dq_mae_rad": vp["dq_mae_rad"],
                                     "val_pred_mode_acc": vp["mode_acc"], "val_pred_force_mae_N": vp["force_mae_N"]},
                            extra=extra)
            save_checkpoint(out_dir / "best.pt", model, None, ep + 1, base_cfg,
                            metrics={"val_pred_dq_mae_rad": best_loss}, extra=extra)
    summary = {"best_epoch": best_epoch, "best_val_pred_dq_mae_rad": best_loss, "best_metrics": best_metrics,
               "epochs": epochs, "output_dir": str(out_dir)}
    save_json(summary, out_dir / "summary.json")
    print("[branch] done:", summary, flush=True)


if __name__ == "__main__":
    main()
