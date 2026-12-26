"""v8_pure_base_sensor 训练：从 v8_pure_base 权重适配到 22 维真实可获取状态，并微调 grasp/transport 分支。

用法:
  python -u training_v8_pure_base_sensor/train_pure_base_sensor.py \
      --config training_v8_pure_base_sensor/configs/model2_sensor.yaml
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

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
from model2_base_sensor import ActionChunkPolicyPureBaseSensor
from train_model2_pure import TransportDemoDataset
from utils.checkpoint import load_checkpoint, save_checkpoint
from utils.common import append_jsonl, load_yaml, resolve_path, save_json, set_seed
from utils.train_utils import get_device, move_batch

STATE_INDICES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
                 20, 21, 22, 23, 24, 25, 26, 29, 41, 42]


class SensorWrap(Dataset):
    def __init__(self, base_ds, sm, ss):
        self.base = base_ds
        self.sm = torch.tensor(np.asarray(sm, dtype=np.float32)[30:41])
        self.ss = torch.tensor(np.asarray(ss, dtype=np.float32)[30:41])

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        d = self.base[idx]
        st = d["state_hist"]
        st22 = st[:, STATE_INDICES].contiguous()
        phase = int(torch.argmax(st[-1, 30:41] * self.ss + self.sm).item())
        return {
            "state_hist": st22,
            "bbox": d["bbox"],
            "action_target": d["action_target"],
            "action_target_mask": d["action_target_mask"],
            "phase_idx": torch.tensor(phase, dtype=torch.long),
        }


def build_sensor_model(cfg, sm, ss):
    m = cfg["model2"]
    return ActionChunkPolicyPureBaseSensor(
        d_model=int(m["d_model"]), n_heads=int(m.get("n_heads", 4)),
        dropout=float(m["dropout"]), state_layers=int(m.get("state_layers", 2)),
        safety_layers=int(m.get("safety_layers", 1)), fusion_layers=int(m.get("fusion_layers", 2)),
        decoder_layers=int(m.get("decoder_layers", 2)), ffn=int(m.get("ffn", 512)),
        horizon=int(m.get("horizon", 2)), bbox_dim=int(m.get("bbox_dim", 8)),
        state_dim=int(m.get("state_dim", 22)),
        transport_hidden=int(m.get("transport_hidden", 256)),
        grasp_hidden=int(m.get("grasp_hidden", 256)),
        ee2d_mean=sm[41:43].tolist(), ee2d_std=ss[41:43].tolist(),
    )


def adapt_from_base(model, base_ckpt_path):
    ck = load_checkpoint(resolve_path(base_ckpt_path), map_location="cpu")
    sd0 = ck["model_state_dict"]
    cur = model.state_dict()
    loaded, adapted, missed = 0, [], []
    for k, v in sd0.items():
        if k not in cur:
            missed.append(k); continue
        c = cur[k]
        if tuple(c.shape) == tuple(v.shape):
            c.copy_(v.to(c.device)); loaded += 1
        elif k == "base.state_in.0.weight" and c.dim() == 2 and v.dim() == 2:
            c.copy_(v[:, STATE_INDICES].to(c.device)); adapted.append(k); loaded += 1
        elif k in ("transport_head.0.weight", "grasp_head.0.weight") and c.dim() == 2 and v.dim() == 2:
            # old feature layout: q4, ee2, box6, gap2, mode3, force5(F0,F1,forceDes,slip,contact) [, phase11]
            old_cols = list(range(0, 17)) + [17, 18, 21]
            if k == "grasp_head.0.weight":
                old_cols = old_cols + list(range(22, 33))
            c.copy_(v[:, old_cols].to(c.device)); adapted.append(k); loaded += 1
        else:
            missed.append(k)
    model.load_state_dict(cur)
    print(f"[sensor-pure] adapted from {resolve_path(base_ckpt_path)} loaded={loaded} adapted={adapted} missed={len(missed)}", flush=True)


def eval_ds(model, loader, device, am_t, as_t, am, asd, lcfg, class_weights, mode):
    model.eval()
    preds = {"dq": [], "dgap": [], "mode": [], "force": []}
    tgts, masks = [], []
    with torch.no_grad():
        for b in loader:
            b = move_batch(b, device)
            if mode == "transport":
                out = model.transport_forward(b["state_hist"], b["bbox"])
            else:
                out = model.grasp_forward(b["state_hist"], b["bbox"], b["phase_idx"])
            preds["dq"].append(out["dq"].float().cpu().numpy())
            preds["dgap"].append(out["dgap"].float().cpu().numpy())
            preds["mode"].append(out["mode_logits"].float().cpu().numpy())
            preds["force"].append(out["force"].float().cpu().numpy())
            tgts.append(b["action_target"].cpu().numpy()); masks.append(b["action_target_mask"].cpu().numpy())
    dq = np.concatenate(preds["dq"]); dgap = np.concatenate(preds["dgap"])
    mode_l = np.concatenate(preds["mode"]); force = np.concatenate(preds["force"])
    tgt = np.concatenate(tgts); mask = np.concatenate(masks)
    return compute_model2_metrics(dq, dgap, mode_l, force, tgt, mask, am, asd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="training_v8_pure_base_sensor/configs/model2_sensor.yaml")
    args = ap.parse_args()
    cfg = load_yaml(args.config); set_seed(cfg.get("seed", 42)); device = get_device()
    dcfg = cfg["data"]; tcfg = cfg["train"]; lcfg = cfg["loss"]
    data_dir = resolve_path(dcfg["data_dir"])
    subset_file = resolve_path(dcfg.get("subset_file", "training_v8_ft500/subset_500.json"))
    labels_dir = resolve_path(dcfg.get("labels_dir", "dataset_v9_phase"))
    pred_dir = resolve_path(tcfg["pred_cache_dir"])
    norm = json.loads((data_dir / "metadata" / "normalization.json").read_text(encoding="utf-8"))
    sm = np.asarray(norm["state"]["mean"], dtype=np.float32)
    ss = np.asarray(norm["state"]["std"], dtype=np.float32)
    am = np.asarray(norm["action"]["mean"], dtype=np.float32)
    asd = np.asarray(norm["action"]["std"], dtype=np.float32)
    cfg = copy.deepcopy(cfg)
    cfg["model2"].update({"use_base_branch_sensor": True, "state_dim": 22, "state_indices": STATE_INDICES})

    model = build_sensor_model(cfg, sm, ss)
    adapt_from_base(model, tcfg["base_ckpt"])
    for n, p in model.named_parameters():
        p.requires_grad = n.startswith(("grasp_head", "transport_head"))
    model.to(device)
    print(f"[sensor-pure] trainable={sum(p.numel() for p in model.parameters() if p.requires_grad):,}", flush=True)

    train_preds = torch.load(str(pred_dir / "train.pt"), map_location="cpu")
    val_preds = torch.load(str(pred_dir / "val.pt"), map_location="cpu")
    common_grasp = dict(data_dir=data_dir, subset_file=subset_file, state_mean=sm, state_std=ss,
                        action_mean=am, action_std=asd, labels_dir=labels_dir, horizon=2, seed=42,
                        max_step_above=float(dcfg.get("max_step_above", 0.06)),
                        max_step_descend=float(dcfg.get("max_step_descend", 0.035)),
                        gain=float(dcfg.get("gain", 0.75)))
    common_transport = dict(data_dir=data_dir, subset_file=subset_file, state_mean=sm, state_std=ss,
                            action_mean=am, action_std=asd, labels_dir=labels_dir, horizon=2, seed=42)
    grasp_train = SensorWrap(GraspDemoDataset(split="train", bbox_pred_cache=train_preds,
                                              mix_prob=float(dcfg.get("mix_prob", 0.5)),
                                              noise_bbox=float(dcfg.get("noise_bbox", 0.0)),
                                              aug_prob=float(dcfg.get("aug_prob", 0.5)),
                                              synth_per_sample=int(dcfg.get("synth_per_sample", 0)), **common_grasp), sm, ss)
    grasp_val = SensorWrap(GraspDemoDataset(split="val", bbox_pred_cache=val_preds, mix_prob=1.0,
                                            noise_bbox=0.0, aug_prob=0.0, synth_per_sample=0, **common_grasp), sm, ss)
    transport_train = SensorWrap(TransportDemoDataset(split="train", bbox_pred_cache=train_preds,
                                                      mix_prob=float(dcfg.get("mix_prob", 0.5)),
                                                      noise_bbox=float(dcfg.get("noise_bbox", 0.0)),
                                                      aug_prob=float(dcfg.get("aug_prob", 0.5)),
                                                      max_step=0.04, synth_per_sample=0, **common_transport), sm, ss)
    transport_val = SensorWrap(TransportDemoDataset(split="val", bbox_pred_cache=val_preds, mix_prob=1.0,
                                                    noise_bbox=0.0, aug_prob=0.0,
                                                    max_step=0.04, synth_per_sample=0, **common_transport), sm, ss)
    print(f"[sensor-pure] grasp_train={len(grasp_train)} grasp_val={len(grasp_val)} "
          f"transport_train={len(transport_train)} transport_val={len(transport_val)}", flush=True)

    am_t = torch.as_tensor(am, dtype=torch.float32, device=device)
    as_t = torch.as_tensor(asd, dtype=torch.float32, device=device)
    class_w = [0.274, 2.413, 0.313]
    class_weights = torch.tensor(class_w, dtype=torch.float32, device=device)
    bs = int(dcfg.get("batch_size", 256))

    out_dir = resolve_path(tcfg["output_dir"]); out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"
    if log_path.exists():
        log_path.unlink()

    def train_head(ds_train, ds_val, head_name, epochs, mode):
        loader = make_loader(ds_train, batch_size=bs, shuffle=True, num_workers=0)
        vloader = make_loader(ds_val, batch_size=1024, shuffle=False, num_workers=0)
        params = list(getattr(model, head_name).parameters())
        opt = torch.optim.AdamW(params, lr=float(tcfg["lr"]), weight_decay=float(tcfg.get("weight_decay", 1e-4)))
        scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
        best_score, best_ep, best_vm, best_state = 1e9, -1, None, None
        for ep in range(epochs):
            model.train(); model.base.eval()
            t0 = time.time(); ls, n = 0.0, 0
            for b in loader:
                b = move_batch(b, device)
                with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                    if mode == "transport":
                        out = model.transport_forward(b["state_hist"], b["bbox"])
                    else:
                        out = model.grasp_forward(b["state_hist"], b["bbox"], b["phase_idx"])
                    loss = model2_loss(out, b, am_t, as_t, weights=lcfg, class_weights=class_weights)["total"]
                B = b["state_hist"].size(0); ls += float(loss.item()) * B; n += B
                opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt); scaler.update()
            vm = eval_ds(model, vloader, device, am_t, as_t, am, asd, lcfg, class_weights, mode)
            score = float(vm.get("dq_mae_rad", 1e9))
            rec = {"branch": mode, "epoch": ep + 1, "train_loss": ls / max(1, n),
                   "val_dq_mae_rad": score, "val_mode_acc": vm.get("mode_acc"),
                   "val_force_mae_N": vm.get("force_mae_N"), "seconds": time.time() - t0}
            append_jsonl(rec, log_path)
            print(f"[sensor-pure {mode} ep {ep+1:02d}/{epochs}] loss={rec['train_loss']:.4f} "
                  f"val_dq={rec['val_dq_mae_rad']:.5f} mode={vm.get('mode_acc',0):.4f} "
                  f"force={vm.get('force_mae_N',0):.3f} ({rec['seconds']:.1f}s)", flush=True)
            if score < best_score:
                best_score, best_ep, best_vm = score, ep + 1, vm
                best_state = {k: v.detach().cpu().clone() for k, v in getattr(model, head_name).state_dict().items()}
        if best_state is not None:
            getattr(model, head_name).load_state_dict(best_state)
        print(f"[sensor-pure] {mode} best_epoch={best_ep} val_dq={best_score:.5f}", flush=True)
        return best_vm, best_ep

    eval_g, ep_g = train_head(grasp_train, grasp_val, "grasp_head", int(tcfg.get("epochs_grasp", 20)), "grasp")
    eval_t, ep_t = train_head(transport_train, transport_val, "transport_head", int(tcfg.get("epochs_transport", 20)), "transport")

    save_json(cfg, out_dir / "config_used.json")
    extra = {"state_dim": 22, "state_indices": STATE_INDICES, "base_ckpt": str(resolve_path(tcfg["base_ckpt"])),
             "grasp_best_epoch": ep_g, "transport_best_epoch": ep_t,
             "selection": "val_dq_mae_rad", "grasp_val": eval_g, "transport_val": eval_t}
    save_checkpoint(out_dir / "best_pred.pt", model, None, 1, cfg,
                    metrics={"grasp_val_dq": eval_g.get("dq_mae_rad"), "transport_val_dq": eval_t.get("dq_mae_rad")},
                    extra=extra)
    save_checkpoint(out_dir / "best.pt", model, None, 1, cfg, metrics=extra, extra=extra)
    print("[sensor-pure] saved", out_dir / "best_pred.pt", flush=True)


if __name__ == "__main__":
    main()
