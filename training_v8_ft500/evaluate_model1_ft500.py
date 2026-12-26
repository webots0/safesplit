"""在 500 条子集的 test split（50 条 Episode）上评估新损失迁移训练的模型 1。

用法:
  python -u training_v8_ft500/evaluate_model1_ft500.py \
      --ckpt training_v8_ft500/outputs/model1/best.pt \
      --baseline training_v8/outputs/model1/best.pt
"""
import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "training"
V8_DIR = ROOT / "training_v8"
FT_DIR = Path(__file__).resolve().parent
for _p in (str(TRAIN_DIR), str(V8_DIR), str(FT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dataset_ft500 import Model1DatasetFT500 as Model1Dataset
from dataset_v8 import make_loader
from model1_single_v8 import SafetyWorldModelV8 as SafetyWorldModel
from train_model1_ft500 import evaluate_model1_ft, base_loss_weights, loss_kwargs_from_cfg
from utils.checkpoint import load_checkpoint
from utils.common import load_yaml, resolve_path, save_json, set_seed
from utils.train_utils import get_device


def build_model(cfg):
    mcfg = cfg["model1"]
    dcfg = cfg.get("data", {})
    l_max = max(1, int(mcfg.get("l_max", dcfg.get("l_max", 160))))
    return SafetyWorldModel(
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
    )


def eval_one(ckpt_path, cfg, loss_kwargs, weights, device, ds, loader, use_amp):
    ck = load_checkpoint(ckpt_path, map_location="cpu")
    cfg_ck = ck.get("config") or cfg
    model = build_model(cfg_ck).to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    t0 = time.time()
    metrics = evaluate_model1_ft(model, loader, device, loss_kwargs, weights, amp=use_amp)
    dt = time.time() - t0
    print(f"[eval] {ckpt_path} epoch={ck.get('epoch')} samples={len(ds)} time={dt:.1f}s")
    print("[eval] metrics:", {k: (round(v, 5) if isinstance(v, float) else v) for k, v in metrics.items()})
    return {"checkpoint": str(ckpt_path), "epoch": ck.get("epoch"), "metrics": metrics, "samples": len(ds), "time_s": dt}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="training_v8_ft500/configs/model1_ft500.yaml")
    ap.add_argument("--ckpt", default="training_v8_ft500/outputs/model1/best.pt")
    ap.add_argument("--baseline", default="training_v8/outputs/model1/best.pt")
    ap.add_argument("--subset-file", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out-dir", default="training_v8_ft500/outputs/eval")
    args = ap.parse_args()
    set_seed(43)
    device = get_device()
    cfg = load_yaml(args.config)
    dcfg = cfg["data"]; lcfg = cfg["loss"]
    data_dir = resolve_path(dcfg["data_dir"])
    subset_file = resolve_path(args.subset_file or dcfg.get("subset_file", "training_v8_ft500/subset_500.json"))
    l_max = max(1, int(cfg["model1"].get("l_max", 160)))
    ds = Model1Dataset(
        data_dir=data_dir, split=args.split, subset_file=subset_file,
        augment=False, seed=cfg.get("seed", 43), l_max=l_max,
    )
    loader = make_loader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    loss_kwargs = loss_kwargs_from_cfg(lcfg)
    weights = base_loss_weights(lcfg)
    use_amp = bool(cfg["train"].get("amp", True)) and device.type == "cuda"
    out_dir = resolve_path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "split": args.split,
        "subset_file": str(subset_file),
        "episodes": len(ds.episode_ids),
        "samples": len(ds),
        "base_weights": weights,
        "loss_kwargs": loss_kwargs,
        "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "models": [],
    }
    for p in [args.ckpt, args.baseline]:
        p = resolve_path(p)
        if p.exists():
            report["models"].append(eval_one(p, cfg, loss_kwargs, weights, device, ds, loader, use_amp))
        else:
            print(f"[eval] skip missing {p}")
    save_json(report, out_dir / f"report_{args.split}_ft500.json")

    md = [
        f"# v8-ft500 模型 1 评估（split={args.split}）",
        "",
        f"- 时间：{report['evaluated_at']}",
        f"- 子集：`{subset_file}`（episodes={report['episodes']}, samples={report['samples']}）",
        f"- 新损失权重（固定参考）：{weights}",
        f"- 新损失参数：{loss_kwargs}",
        "",
        "| checkpoint | epoch | val_loss | safety_mae | gate_f1 | false_safe | bbox_mIoU | center_err_px | done_f1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in report["models"]:
        m = item["metrics"]
        md.append(
            f"| `{item['checkpoint']}` | {item['epoch']} | {m['val_loss']:.5f} | {m['safety_mae']:.5f} | "
            f"{m['gate_f1']:.5f} | {m['false_safe_rate']:.5f} | {m['bbox_miou']:.5f} | "
            f"{m['bbox_center_err_px']:.4f} | {m['done_f1']:.5f} |"
        )
    md.append("")
    md.append("注：`val_loss` 为 test split 上按新损失固定参考权重计算的数值；baseline 是旧模型（用新损失公式评估，用于同口径对比）。")
    (out_dir / f"report_{args.split}_ft500.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[eval] written {out_dir / ('report_' + args.split + '_ft500.json')}")


if __name__ == "__main__":
    main()
