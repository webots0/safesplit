"""离线评估 (v6)：在 dataset_v6 test split 上评估 256×256 单视角模型 1 与模型 2，输出 JSON / Markdown 报告。
用法:
  python training_v6/evaluate_v6.py \
      --model1-ckpt training_v6/outputs/model1/best.pt \
      --model2-ckpt training_v6/outputs/model2_stageb/best.pt
"""
import argparse
import sys
import time
from pathlib import Path

import torch

TRAIN_DIR = Path(__file__).resolve().parents[1] / "training"
V4_DIR = Path(__file__).resolve().parent
for _p in (str(TRAIN_DIR), str(V4_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cache_model1_preds_v6 import build_model1_from_cfg, cache_split, load_model1
from dataset_v6 import Model1DatasetV6 as Model1Dataset, Model2DatasetV6 as Model2Dataset, make_loader
from models.model2 import ActionChunkPolicy
from utils.checkpoint import load_checkpoint
from utils.common import load_yaml, resolve_path, save_json, set_seed
from utils.eval_utils import evaluate_model1, evaluate_model2
from utils.train_utils import count_parameters, get_device


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model1-ckpt", default="training_v6/outputs/model1/best.pt")
    ap.add_argument("--model2-ckpt", default="training_v6/outputs/model2_stageb/best_pred.pt")
    ap.add_argument("--data-dir", default="dataset_v6")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--pred-cache-dir", default="training_v6/outputs/model1_preds")
    ap.add_argument("--out-dir", default="training_v6/outputs/eval")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-samples", type=int, default=0)
    return ap.parse_args()


def load_model2(ckpt_path, device):
    ckpt = load_checkpoint(ckpt_path, map_location="cpu")
    cfg = ckpt["config"]
    mcfg = cfg["model2"]
    model = ActionChunkPolicy(
        d_model=int(mcfg["d_model"]),
        n_heads=int(mcfg.get("n_heads", 4)),
        dropout=float(mcfg["dropout"]),
        state_layers=int(mcfg.get("state_layers", 2)),
        safety_layers=int(mcfg.get("safety_layers", 1)),
        fusion_layers=int(mcfg.get("fusion_layers", 2)),
        decoder_layers=int(mcfg.get("decoder_layers", 2)),
        ffn=int(mcfg.get("ffn", 512)),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model, ckpt


def fmt_metrics_md(title, m):
    lines = [f"### {title}", "", "| 指标 | 数值 |", "|---|---|"]
    for k, v in m.items():
        if isinstance(v, float):
            lines.append(f"| {k} | {v:.5f} |")
        else:
            lines.append(f"| {k} | {v} |")
    lines.append("")
    return lines


def main():
    args = parse_args()
    set_seed(42)
    device = get_device()
    data_dir = resolve_path(args.data_dir)
    out_dir = resolve_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "split": args.split,
        "device": str(device),
        "model1_ckpt": str(resolve_path(args.model1_ckpt)),
        "model2_ckpt": str(resolve_path(args.model2_ckpt)),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    # ---------- 模型 1 ----------
    model1, m1_ckpt = load_model1(resolve_path(args.model1_ckpt), device)
    m1_cfg = m1_ckpt["config"]
    lcfg1 = m1_cfg.get("loss", {})
    m1_cfg_data = m1_cfg.get("data", {})
    m1_lmax = max(1, int(m1_cfg.get("model1", {}).get("l_max", m1_cfg_data.get("l_max", 160))))
    ds1 = Model1Dataset(data_dir=data_dir, split=args.split, augment=False, l_max=m1_lmax)
    if args.max_samples > 0:
        ds1.items = ds1.items[:args.max_samples]
    loader1 = make_loader(ds1, batch_size=args.batch_size, shuffle=False, num_workers=0)
    t0 = time.time()
    m1_metrics = evaluate_model1(model1, loader1, device, loss_weights=lcfg1, amp=device.type == "cuda")
    if int(m1_cfg.get("model1", {}).get("input_size", 128)) == 256:
        m1_metrics["bbox_center_err_px"] = float(m1_metrics.get("bbox_center_err_px", 0.0)) * 2.0
        m1_metrics["bbox_mae_px"] = float(m1_metrics.get("bbox_mae_px", 0.0)) * 2.0
    report["model1"] = {"params": count_parameters(model1), "metrics": m1_metrics, "samples": len(ds1)}
    print(f"[eval] model1 samples={len(ds1)} time={time.time()-t0:.1f}s")
    print("[eval] model1:", {k: (round(v, 5) if isinstance(v, float) else v) for k, v in m1_metrics.items()})

    # ---------- 模型 2 ----------
    model2, m2_ckpt = load_model2(resolve_path(args.model2_ckpt), device)
    m2_cfg = m2_ckpt["config"]
    lcfg2 = m2_cfg.get("loss", {})
    class_w = m2_ckpt.get("class_weights")
    class_weights = torch.tensor(class_w, dtype=torch.float32, device=device) if class_w is not None else None
    action_mean = ds1.action_mean
    action_std = ds1.action_std

    # 2a) GT 输入
    ds2_gt = Model2Dataset(data_dir=data_dir, split=args.split, augment=False)
    if args.max_samples > 0:
        ds2_gt.items = ds2_gt.items[:args.max_samples]
    loader2 = make_loader(ds2_gt, batch_size=256, shuffle=False, num_workers=0)
    t0 = time.time()
    m2_gt = evaluate_model2(
        model2, loader2, device, action_mean, action_std,
        loss_weights=lcfg2, class_weights=class_weights, amp=device.type == "cuda",
    )
    report["model2_gt_input"] = {"samples": len(ds2_gt), "metrics": m2_gt}
    print(f"[eval] model2 (GT inputs) samples={len(ds2_gt)} time={time.time()-t0:.1f}s")
    print("[eval] model2 GT:", {k: (round(v, 5) if isinstance(v, float) else v) for k, v in m2_gt.items()})

    # 2b) 模型 1 预测输入（部署分布）
    pred_dir = resolve_path(args.pred_cache_dir)
    pred_path = pred_dir / f"{args.split}.pt"
    if not pred_path.exists():
        print(f"[eval] missing pred cache {pred_path}, generating...")
        cache_split(model1, m1_cfg, args.split, data_dir, pred_path, device,
                    batch_size=args.batch_size, max_samples=args.max_samples)
    preds = torch.load(str(pred_path), map_location="cpu")
    ds2_pred = Model2Dataset(
        data_dir=data_dir, split=args.split, augment=False,
        pred_cache=preds, mix_prob=1.0,
    )
    if args.max_samples > 0:
        ds2_pred.items = ds2_pred.items[:args.max_samples]
    loader2p = make_loader(ds2_pred, batch_size=256, shuffle=False, num_workers=0)
    t0 = time.time()
    m2_pred = evaluate_model2(
        model2, loader2p, device, action_mean, action_std,
        loss_weights=lcfg2, class_weights=class_weights, amp=device.type == "cuda",
    )
    report["model2_pred_input"] = {"samples": len(ds2_pred), "metrics": m2_pred}
    print(f"[eval] model2 (M1-pred inputs) samples={len(ds2_pred)} time={time.time()-t0:.1f}s")
    print("[eval] model2 pred:", {k: (round(v, 5) if isinstance(v, float) else v) for k, v in m2_pred.items()})

    save_json(report, out_dir / f"report_{args.split}.json")

    md = [
        f"# 离线评估报告（split = {args.split}）",
        "",
        f"- 时间：{report['created_at']}",
        f"- 设备：{report['device']}",
        f"- 模型 1 checkpoint：`{report['model1_ckpt']}`（{count_parameters(model1):,} 参数）",
        f"- 模型 2 checkpoint：`{report['model2_ckpt']}`（{count_parameters(model2):,} 参数）",
        f"- 样本数：模型1 {len(ds1)} / 模型2 {len(ds2_gt)}",
        "",
    ]
    md += fmt_metrics_md("模型 1（safety / bbox / done / gate）", m1_metrics)
    md += fmt_metrics_md("模型 2（真值 safety/bbox 输入）", m2_gt)
    md += fmt_metrics_md("模型 2（模型 1 预测 safety/bbox 输入）", m2_pred)
    (out_dir / f"report_{args.split}.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[eval] report written: {out_dir / ('report_' + args.split + '.json')}")


if __name__ == "__main__":
    main()
