"""评估滚动时域模型 2（horizon=2，exec_horizon=2）在 500 子集 test split 上的表现。

- 使用已有 test 预测缓存 training_v8_ft500/outputs/model1_preds_1000/test.pt（500 子集 50 条 Episode）
- 输出：training_v8_rh2/outputs/eval/report_test_2box.json / .md
用法:
  python -u training_v8_rh2/evaluate_model2_rh2.py
"""
import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "training"
V8_DIR = ROOT / "training_v8"
FT_DIR = ROOT / "training_v8_ft500"
RH_DIR = Path(__file__).resolve().parent
for _p in (str(TRAIN_DIR), str(V8_DIR), str(FT_DIR), str(RH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dataset_2box import Model2Dataset2Box as Model2DatasetFT500
from dataset_v8 import make_loader
from models.model2 import ActionChunkPolicy
from train_model2_2box import build_model2, evaluate_model2_rh
from utils.checkpoint import load_checkpoint
from utils.common import load_yaml, resolve_path, save_json, set_seed
from utils.train_utils import get_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="training_v8_2box/configs/model2_2box.yaml")
    ap.add_argument("--ckpt", default="training_v8_2box/outputs/model2_2box/best_pred.pt")
    ap.add_argument("--pred-cache-dir", default="training_v8_2box/outputs/model1_preds_500")
    ap.add_argument("--out-dir", default="training_v8_2box/outputs/eval")
    args = ap.parse_args()
    set_seed(42)
    device = get_device()
    cfg = load_yaml(args.config)
    dcfg = cfg["data"]; lcfg = cfg["loss"]
    data_dir = resolve_path(dcfg["data_dir"])
    subset_file = resolve_path(dcfg.get("subset_file", "training_v8_ft500/subset_500.json"))
    labels_dir = resolve_path(dcfg.get("labels_dir", "dataset_v9_phase"))
    horizon = int(cfg["model2"].get("horizon", 2))
    pred_path = resolve_path(args.pred_cache_dir) / "test.pt"
    preds = torch.load(str(pred_path), map_location="cpu")
    print(f"[rh-eval] test pred cache samples={len(preds)} path={pred_path}")

    ck = load_checkpoint(resolve_path(args.ckpt), map_location="cpu")
    cfg_ck = ck.get("config") or cfg
    model = build_model2(cfg_ck).to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    cw = ck.get("class_weights")
    if cw is None:
        try:
            sa = load_checkpoint(resolve_path("training_v8/outputs/model2/stageA_best.pt"), map_location="cpu")
            cw = sa.get("class_weights")
        except Exception:
            cw = None
    class_weights = torch.tensor(cw, dtype=torch.float32, device=device) if cw is not None else None

    ds_gt = Model2DatasetFT500(data_dir=data_dir, split="test", subset_file=subset_file, labels_dir=labels_dir, augment=False)
    loader_gt = make_loader(ds_gt, batch_size=256, shuffle=False, num_workers=0)
    t0 = time.time()
    m_gt = evaluate_model2_rh(
        model, loader_gt, device, ds_gt.action_mean, ds_gt.action_std, horizon,
        loss_weights=lcfg, class_weights=class_weights, amp=device.type == "cuda",
    )
    print(f"[rh-eval] GT input samples={len(ds_gt)} time={time.time()-t0:.1f}s")
    print("[rh-eval] GT:", {k: (round(v, 5) if isinstance(v, float) else v) for k, v in m_gt.items()})

    ds_pred = Model2DatasetFT500(
        data_dir=data_dir, split="test", subset_file=subset_file, labels_dir=labels_dir, augment=False,
        pred_cache=preds, mix_prob=1.0,
    )
    loader_pred = make_loader(ds_pred, batch_size=256, shuffle=False, num_workers=0)
    t0 = time.time()
    m_pred = evaluate_model2_rh(
        model, loader_pred, device, ds_pred.action_mean, ds_pred.action_std, horizon,
        loss_weights=lcfg, class_weights=class_weights, amp=device.type == "cuda",
    )
    print(f"[rh-eval] pred input samples={len(ds_pred)} time={time.time()-t0:.1f}s")
    print("[rh-eval] pred:", {k: (round(v, 5) if isinstance(v, float) else v) for k, v in m_pred.items()})

    out_dir = resolve_path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "split": "test", "subset_file": str(subset_file),
        "ckpt": str(resolve_path(args.ckpt)), "epoch": ck.get("epoch"),
        "horizon": horizon, "exec_horizon": 2,
        "test_episodes": len(ds_gt.episode_ids), "samples": len(ds_gt),
        "model2_gt_input": {"samples": len(ds_gt), "metrics": m_gt},
        "model2_pred_input": {"samples": len(ds_pred), "metrics": m_pred},
    }
    save_json(report, out_dir / "report_test_2box.json")
    md = [
        "# v8_2box 双框输入模型 2 评估（test split = 500 子集 50 条 Episode，horizon=2 / exec=2 / bbox=8）",
        "",
        f"- 时间：{report['created_at']}",
        f"- 权重：`{report['ckpt']}`（epoch {report['epoch']}）",
        f"- 测试集：episodes={report['test_episodes']}, samples={report['samples']}",
        "",
        "| 输入 | loss | dq_mae_rad | mode_acc | dgap_mae_m | force_mae_N | chunk_ade_rad | chunk_fde_rad |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in [("GT 输入", m_gt), ("新模型 1 预测输入（部署）", m_pred)]:
        md.append(
            f"| {name} | {m['val_loss']:.5f} | {m['dq_mae_rad']:.5f} | {m['mode_acc']:.5f} | "
            f"{m['dgap_mae_m']:.5f} | {m['force_mae_N']:.5f} | {m['chunk_ade_rad']:.5f} | {m['chunk_fde_rad']:.5f} |"
        )
    md.append("")
    (out_dir / "report_test_2box.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[rh-eval] written {out_dir / 'report_test_2box.json'}")


if __name__ == "__main__":
    main()
