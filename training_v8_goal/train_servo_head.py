"""训练 v8_goal 模型 2 的 TRANSPORT 目标伺服分支 servo_head（冻结 base 策略）。

- base：training_v8_2box/outputs/model2_2box/best_pred.pt（已能完成抓取/力控/下降/释放）
- servo_head 输入：当前帧标准化关节角 q_norm[4] + goal[3]（放置目标相对向量）
- servo_head 目标：几何解析伺服 servo_goal.servo_transport_steps 的关节增量（2 步，标准化到
  action 空间），目标点加入 ~6mm 噪声以匹配模型1放置框反投影误差
- 输出：完整 wrapper checkpoint（base + servo_head）到 training_v8_goal/outputs/model2_goal/

用法:
  python -u training_v8_goal/train_servo_head.py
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
           str(ROOT / "training_v8_2box"), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dataset_v8 import get_decisions, make_loader
from model2_servo import ActionChunkPolicyServo
from servo_goal import fk_np, servo_transport_steps
from utils.checkpoint import load_checkpoint, save_checkpoint
from utils.common import load_yaml, resolve_path, save_json, set_seed
from utils.train_utils import get_device

GOAL_SCALE = 0.5


class ServoHeadDataset(Dataset):
    def __init__(self, data_dir, subset_file, split, state_mean, state_std, action_mean, action_std,
                 horizon=2, max_step=0.04, noise_m=0.006, seed=42):
        self.data_dir = resolve_path(data_dir)
        with open(resolve_path(subset_file), "r", encoding="utf-8") as f:
            sub = json.load(f)
        eps = list(sub.get(split, []))
        rng = np.random.RandomState(seed + (0 if split == "train" else 100))
        q_list, g_list, t_list = [], [], []
        sm = np.asarray(state_mean[:4], dtype=np.float32)
        ss = np.asarray(state_std[:4], dtype=np.float32)
        am = np.asarray(action_mean[:4], dtype=np.float32)
        asd = np.asarray(action_std[:4], dtype=np.float32)
        for ep in eps:
            meta = json.loads((self.data_dir / "episodes" / ep / "meta.json").read_text(encoding="utf-8"))
            pz = meta["place_zone"]
            dec = get_decisions(self.data_dir, ep)
            arr = dec["arrays"]
            ts = int(dec["timeline"]["task_start_frame"])
            n = len(arr["times"])
            for f in range(ts, n):
                q = np.asarray(arr["states"][f][:4], dtype=np.float32)
                tx, _ty, tz = fk_np(q)
                px = float(pz["x"]) + (float(rng.normal(0, noise_m)) if noise_m > 0 else 0.0)
                pzz = float(pz["z"]) + (float(rng.normal(0, noise_m)) if noise_m > 0 else 0.0)
                dx = px - tx
                dz = pzz - tz
                dist = math.hypot(dx, dz)
                goal = np.array([dx / GOAL_SCALE, dz / GOAL_SCALE, dist / GOAL_SCALE], dtype=np.float32)
                dq = np.asarray(servo_transport_steps(q, px, pzz, horizon, max_step), dtype=np.float32)  # [H,4] raw
                dq_n = (dq - am[None, :]) / asd[None, :]
                qn = np.clip((q - sm) / np.maximum(ss, 1e-6), -20.0, 20.0)
                q_list.append(qn); g_list.append(goal); t_list.append(dq_n)
        self.q = np.asarray(q_list, dtype=np.float32)
        self.goal = np.asarray(g_list, dtype=np.float32)
        self.target = np.asarray(t_list, dtype=np.float32)
        self.action_mean = np.asarray(action_mean[:4], dtype=np.float32)
        self.action_std = np.asarray(action_std[:4], dtype=np.float32)

    def __len__(self):
        return len(self.q)

    def __getitem__(self, idx):
        return {
            "q": torch.from_numpy(self.q[idx]),
            "goal": torch.from_numpy(self.goal[idx]),
            "target": torch.from_numpy(self.target[idx]),
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="training_v8_goal/configs/servo_head.yaml")
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    set_seed(cfg.get("seed", 42))
    device = get_device()
    dcfg = cfg["data"]; tcfg = cfg["train"]
    horizon = int(cfg.get("horizon", 2))
    goal_dim = int(cfg.get("goal_dim", 3))
    max_step = float(cfg.get("max_step", 0.04))
    noise_m = float(dcfg.get("goal_noise_m", 0.006))
    epochs = args.epochs if args.epochs is not None else int(tcfg["epochs"])
    data_dir = resolve_path(dcfg["data_dir"])
    subset_file = resolve_path(dcfg["subset_file"])
    norm = json.loads((data_dir / "metadata" / "normalization.json").read_text(encoding="utf-8"))
    state_mean = np.asarray(norm["state"]["mean"], dtype=np.float32)
    state_std = np.asarray(norm["state"]["std"], dtype=np.float32)
    action_mean = np.asarray(norm["action"]["mean"], dtype=np.float32)
    action_std = np.asarray(norm["action"]["std"], dtype=np.float32)

    base_ckpt = load_checkpoint(resolve_path(tcfg["base_ckpt"]), map_location="cpu")
    base_cfg = copy.deepcopy(base_ckpt.get("config") or {})
    mcfg = base_cfg.get("model2", {})
    mcfg.update({"horizon": horizon, "bbox_dim": int(mcfg.get("bbox_dim", 8)),
                 "goal_dim": goal_dim, "use_servo": True})
    base_cfg["model2"] = mcfg
    base_cfg["model2"]["servo_hidden"] = int(cfg.get("servo_hidden", 128))
    model = ActionChunkPolicyServo(
        d_model=int(mcfg["d_model"]), n_heads=int(mcfg.get("n_heads", 4)),
        dropout=float(mcfg["dropout"]), state_layers=int(mcfg.get("state_layers", 2)),
        safety_layers=int(mcfg.get("safety_layers", 1)), fusion_layers=int(mcfg.get("fusion_layers", 2)),
        decoder_layers=int(mcfg.get("decoder_layers", 2)), ffn=int(mcfg.get("ffn", 512)),
        horizon=horizon, bbox_dim=int(mcfg["bbox_dim"]), goal_dim=goal_dim,
        servo_hidden=int(cfg.get("servo_hidden", 128)),
    )
    model.base.load_state_dict(base_ckpt["model_state_dict"])
    for p in model.base.parameters():
        p.requires_grad = False
    model.to(device)

    train_ds = ServoHeadDataset(data_dir, subset_file, "train", state_mean, state_std, action_mean, action_std,
                                horizon, max_step, noise_m, seed=cfg.get("seed", 42))
    val_ds = ServoHeadDataset(data_dir, subset_file, "val", state_mean, state_std, action_mean, action_std,
                              horizon, max_step, noise_m, seed=cfg.get("seed", 42))
    test_ds = ServoHeadDataset(data_dir, subset_file, "test", state_mean, state_std, action_mean, action_std,
                               horizon, max_step, noise_m, seed=cfg.get("seed", 42))
    print(f"[servo] train={len(train_ds)} val={len(val_ds)} test={len(test_ds)} horizon={horizon}", flush=True)
    bs = int(tcfg.get("batch_size", 512))
    train_loader = make_loader(train_ds, batch_size=bs, shuffle=True, num_workers=0)
    val_loader = make_loader(val_ds, batch_size=1024, shuffle=False, num_workers=0)
    test_loader = make_loader(test_ds, batch_size=1024, shuffle=False, num_workers=0)
    opt = torch.optim.AdamW(model.servo_head.parameters(), lr=float(tcfg.get("lr", 1e-3)),
                            weight_decay=float(tcfg.get("weight_decay", 1e-4)))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    am_t = torch.as_tensor(action_mean[:4], dtype=torch.float32, device=device)
    as_t = torch.as_tensor(action_std[:4], dtype=torch.float32, device=device)

    out_dir = resolve_path(tcfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(base_cfg, out_dir / "config_used.json")

    def evaluate(loader):
        model.eval()
        se, n = 0.0, 0
        with torch.no_grad():
            for b in loader:
                q = b["q"].to(device); g = b["goal"].to(device); tgt = b["target"].to(device)
                pred = model.servo_head(torch.cat([q, g], dim=-1)).view(-1, horizon, 4)
                diff_rad = (pred - tgt) * as_t[None, None, :]
                se += float(diff_rad.abs().sum().item()); n += diff_rad.numel()
        return se / max(1, n)

    best = 1e9; best_epoch = -1
    for ep in range(epochs):
        t0 = time.time(); model.train(); model.base.eval()
        loss_sum, n_sum = 0.0, 0
        for b in train_loader:
            q = b["q"].to(device); g = b["goal"].to(device); tgt = b["target"].to(device)
            pred = model.servo_head(torch.cat([q, g], dim=-1)).view(-1, horizon, 4)
            loss = torch.nn.functional.smooth_l1_loss(pred, tgt, beta=1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += float(loss.item()) * q.size(0); n_sum += q.size(0)
        sched.step()
        val_mae_rad = evaluate(val_loader)
        print(f"[servo ep {ep+1:02d}/{epochs}] train_loss={loss_sum/max(1,n_sum):.5f} val_dq_mae_rad={val_mae_rad:.5f} ({time.time()-t0:.1f}s)", flush=True)
        if val_mae_rad < best:
            best = val_mae_rad; best_epoch = ep + 1
            extra = {"selection": "val_servo_dq_mae_rad", "val_servo_dq_mae_rad": best,
                     "base_ckpt": str(resolve_path(tcfg["base_ckpt"])), "horizon": horizon,
                     "goal_dim": goal_dim, "max_step": max_step}
            save_checkpoint(out_dir / "best_pred.pt", model, None, ep + 1, base_cfg,
                            metrics={"val_servo_dq_mae_rad": best}, extra=extra)
            save_checkpoint(out_dir / "best.pt", model, None, ep + 1, base_cfg,
                            metrics={"val_servo_dq_mae_rad": best}, extra=extra)
    test_mae_rad = evaluate(test_loader)
    summary = {"best_epoch": best_epoch, "best_val_servo_dq_mae_rad": best,
               "test_servo_dq_mae_rad": test_mae_rad, "horizon": horizon, "goal_dim": goal_dim,
               "max_step": max_step, "output_dir": str(out_dir)}
    save_json(summary, out_dir / "summary.json")
    print("[servo] done:", summary, flush=True)


if __name__ == "__main__":
    main()
