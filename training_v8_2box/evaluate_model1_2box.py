"""在 500 子集 test split 上评估双框模型 1（抓取框 + 放置框）。"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "training"
V8_DIR = ROOT / "training_v8"
FT_DIR = ROOT / "training_v8_ft500"
B2_DIR = Path(__file__).resolve().parent
for _p in (str(TRAIN_DIR), str(V8_DIR), str(FT_DIR), str(B2_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dataset_2box import Model1Dataset2Box
from dataset_v8 import make_loader
from model1_two_box import SafetyWorldModelTwoBox
from train_model1_2box import evaluate_model1_ft, base_loss_weights, loss_kwargs_from_cfg
from utils.checkpoint import load_checkpoint
from utils.common import load_yaml, resolve_path, save_json, set_seed
from utils.train_utils import get_device


def build_model(cfg):
    m = cfg["model1"]; d = cfg.get("data", {})
    return SafetyWorldModelTwoBox(
        num_instructions=10,
        d_model=int(m["d_model"]),
        d_hist=int(m["d_hist"]),
        dropout=float(m["dropout"]),
        hist_dropout=float(m.get("hist_dropout", 0.15)),
        enc_channels=tuple(m["enc_channels"]),
        n_heads=int(m.get("n_heads", 4)),
        temporal_layers=int(m.get("temporal_layers", 2)),
        fusion_hidden=int(m.get("fusion_hidden", 512)),
        decoder_layers=int(m.get("decoder_layers", 2)),
        l_max=int(m.get("l_max", 160)),
        use_spatial_pos=bool(m.get("use_spatial_pos", True)),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="training_v8_2box/configs/model1_2box.yaml")
    ap.add_argument("--ckpt", default="training_v8_2box/outputs/model1_2box/best.pt")
    ap.add_argument("--out-dir", default="training_v8_2box/outputs/eval")
    args = ap.parse_args()
    set_seed(43); device = get_device()
    cfg = load_yaml(args.config); dcfg = cfg["data"]; lcfg = cfg["loss"]
    data_dir = resolve_path(dcfg["data_dir"])
    labels_dir = resolve_path(dcfg.get("labels_dir", "dataset_v9_phase"))
    subset_file = resolve_path(dcfg.get("subset_file", "training_v8_ft500/subset_500.json"))
    ds = Model1Dataset2Box(data_dir=data_dir, split="test", subset_file=subset_file,
                           labels_dir=labels_dir, augment=False, seed=cfg.get("seed", 43),
                           l_max=int(cfg["model1"].get("l_max", 160)))
    loader = make_loader(ds, batch_size=16, shuffle=False, num_workers=0)
    ck = load_checkpoint(resolve_path(args.ckpt), map_location="cpu")
    model = build_model(ck.get("config") or cfg).to(device)
    model.load_state_dict(ck["model_state_dict"]); model.eval()
    t0 = time.time()
    m = evaluate_model1_ft(model, loader, device, loss_kwargs_from_cfg(lcfg), base_loss_weights(lcfg), amp=device.type == "cuda")
    print(f"[2box-eval] ckpt={resolve_path(args.ckpt)} epoch={ck.get('epoch')} samples={len(ds)} time={time.time()-t0:.1f}s")
    print("[2box-eval] metrics:", {k: (round(v, 5) if isinstance(v, float) else v) for k, v in m.items()})
    out_dir = resolve_path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    report = {"created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "ckpt": str(resolve_path(args.ckpt)),
              "split": "test", "samples": len(ds), "episodes": len(ds.episode_ids), "metrics": m}
    save_json(report, out_dir / "report_test_model1_2box.json")
    md = [
        "# v8_2box 模型 1 双框评估（test split = 500 子集 50 条 Episode）", "",
        f"- 权重：`{report['ckpt']}`（epoch {ck.get('epoch')}）",
        f"- 样本数：{len(ds)}", "",
        "| 指标 | 数值 |", "|---|---:|",
    ]
    for k, v in m.items():
        md.append(f"| {k} | {v:.5f} |" if isinstance(v, float) else f"| {k} | {v} |")
    (out_dir / "report_test_model1_2box.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[2box-eval] written {out_dir / 'report_test_model1_2box.json'}")


if __name__ == "__main__":
    main()
