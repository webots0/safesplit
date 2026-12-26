"""评估 v8_pure 模型 2 的 TRANSPORT 学习分支（test split）+ bbox_place 输入消融。

用法:
  python -u training_v8_pure/evaluate_model2_pure.py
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
           str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dataset_v8 import make_loader
from losses.metrics import compute_model2_metrics
from losses.losses import model2_loss
from model2_branch import ActionChunkPolicyPureBranch
from train_model2_pure import TransportDemoDataset, build_branch
from utils.checkpoint import load_checkpoint
from utils.common import load_yaml, resolve_path, save_json, set_seed
from utils.train_utils import get_device, move_batch


@torch.no_grad()
def eval_loader(model, loader, device, action_mean, action_std, lcfg, class_weights):
    model.eval()
    am = torch.as_tensor(action_mean, dtype=torch.float32, device=device)
    asd = torch.as_tensor(action_std, dtype=torch.float32, device=device)
    tot, n = 0.0, 0
    preds = {"dq": [], "dgap": [], "mode": [], "force": []}
    tgts, masks = [], []
    for b in loader:
        b = move_batch(b, device)
        out = model.head_forward(b["state_hist"], b["bbox"])
        losses = model2_loss(out, b, am, asd, weights=lcfg, class_weights=class_weights)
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


@torch.no_grad()
def sensitivity(model, loader, device):
    res = {}
    for mode in ("zero_place", "shuffle_place"):
        diffs = []
        for b in loader:
            b = move_batch(b, device)
            base = model.head_forward(b["state_hist"], b["bbox"])["dq"]
            bb = b["bbox"].clone()
            if mode == "zero_place":
                bb[:, 4:8] = 0.0
            else:
                perm = torch.randperm(bb.size(0), device=device)
                bb[:, 4:8] = bb[perm, 4:8]
            out = model.head_forward(b["state_hist"], bb)["dq"]
            diffs.append((out - base).abs().detach().float().cpu())
        d = torch.cat(diffs, dim=0)
        res[mode] = {"mean_abs_dq_diff": float(d.mean().item()), "max_abs_dq_diff": float(d.max().item())}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="training_v8_pure/configs/model2_pure.yaml")
    ap.add_argument("--ckpt", default="training_v8_pure/outputs/model2_pure/best_pred.pt")
    ap.add_argument("--pred-cache-dir", default="training_v8_2box/outputs/model1_preds_500")
    ap.add_argument("--out-dir", default="training_v8_pure/outputs/eval")
    args = ap.parse_args()
    set_seed(42); device = get_device()
    cfg = load_yaml(args.config); dcfg = cfg["data"]; lcfg = cfg["loss"]
    data_dir = resolve_path(dcfg["data_dir"])
    subset_file = resolve_path(dcfg.get("subset_file", "training_v8_ft500/subset_500.json"))
    labels_dir = resolve_path(dcfg.get("labels_dir", "dataset_v9_phase"))
    pred_dir = resolve_path(cfg["train"]["pred_cache_dir"])
    horizon = int(cfg["model2"].get("horizon", 2))
    norm = json.loads((data_dir / "metadata" / "normalization.json").read_text(encoding="utf-8"))
    sm = np.asarray(norm["state"]["mean"], dtype=np.float32)
    ss = np.asarray(norm["state"]["std"], dtype=np.float32)
    am = np.asarray(norm["action"]["mean"], dtype=np.float32)
    asd = np.asarray(norm["action"]["std"], dtype=np.float32)

    ck = load_checkpoint(resolve_path(args.ckpt), map_location="cpu")
    cfg_ck = ck.get("config") or cfg
    mcfg = cfg_ck["model2"]
    model = ActionChunkPolicyPureBranch(
        d_model=int(mcfg["d_model"]), n_heads=int(mcfg.get("n_heads", 4)),
        dropout=float(mcfg["dropout"]), state_layers=int(mcfg.get("state_layers", 2)),
        safety_layers=int(mcfg.get("safety_layers", 1)), fusion_layers=int(mcfg.get("fusion_layers", 2)),
        decoder_layers=int(mcfg.get("decoder_layers", 2)), ffn=int(mcfg.get("ffn", 512)),
        horizon=int(mcfg.get("horizon", 2)), bbox_dim=int(mcfg.get("bbox_dim", 8)),
        transport_hidden=int(mcfg.get("transport_hidden", 256)),
        phase_mean=sm[30:41].tolist(), phase_std=ss[30:41].tolist(),
        ee2d_mean=sm[41:43].tolist(), ee2d_std=ss[41:43].tolist(),
    ).to(device)
    model.load_state_dict(ck["model_state_dict"]); model.eval()
    cw = ck.get("class_weights") or [0.274, 2.413, 0.313]
    class_weights = torch.tensor(cw, dtype=torch.float32, device=device)

    test_preds = torch.load(str(pred_dir / "test.pt"), map_location="cpu")
    ds_gt = TransportDemoDataset(data_dir, subset_file, "test", sm, ss, am, asd,
                                 labels_dir=labels_dir, bbox_pred_cache=None, mix_prob=0.0,
                                 horizon=horizon, seed=42, aug_prob=0.0,
                                 max_step=float(dcfg.get("max_step", 0.04)))
    ds_pred = TransportDemoDataset(data_dir, subset_file, "test", sm, ss, am, asd,
                                   labels_dir=labels_dir, bbox_pred_cache=test_preds, mix_prob=1.0,
                                   horizon=horizon, seed=42, aug_prob=0.0,
                                   max_step=float(dcfg.get("max_step", 0.04)))
    res = {}
    l_gt = make_loader(ds_gt, batch_size=1024, shuffle=False, num_workers=0)
    l_pred = make_loader(ds_pred, batch_size=1024, shuffle=False, num_workers=0)
    res["gt"] = {"samples": len(ds_gt), "metrics": eval_loader(model, l_gt, device, am, asd, lcfg, class_weights)}
    res["pred"] = {"samples": len(ds_pred), "metrics": eval_loader(model, l_pred, device, am, asd, lcfg, class_weights)}
    print("[pure-eval] GT   ", {k: round(v, 5) if isinstance(v, float) else v for k, v in res["gt"]["metrics"].items()})
    print("[pure-eval] PRED ", {k: round(v, 5) if isinstance(v, float) else v for k, v in res["pred"]["metrics"].items()})
    sens = sensitivity(model, l_pred, device)
    print("[pure-eval] sensitivity", {k: {kk: round(vv, 5) for kk, vv in v.items()} for k, v in sens.items()})

    out_dir = resolve_path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    report = {"created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "split": "test_transport_frames",
              "ckpt": str(resolve_path(args.ckpt)), "epoch": ck.get("epoch"), "horizon": horizon,
              "samples_gt": len(ds_gt), "samples_pred": len(ds_pred),
              "gt_input": res["gt"], "pred_input": res["pred"], "bbox_place_sensitivity": sens}
    save_json(report, out_dir / "report_test_pure.json")
    md = ["# v8_pure 模型 2 TRANSPORT 分支评估（500 子集 test 的 TRANSPORT 帧）", "",
          f"- 权重：`{report['ckpt']}`（epoch {report['epoch']}）",
          f"- 样本数：GT {len(ds_gt)} / pred {len(ds_pred)}（phase=TRANSPORT）", "",
          "| 输入 | dq_mae_rad | mode_acc | dgap_mae_m | force_mae_N | chunk_ade_rad | chunk_fde_rad |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for name, label in [("gt", "GT 输入"), ("pred", "双框模型1预测输入")]:
        m = res[name]["metrics"]
        md.append(f"| {label} | {m['dq_mae_rad']:.5f} | {m['mode_acc']:.5f} | {m['dgap_mae_m']:.5f} | "
                  f"{m['force_mae_N']:.5f} | {m['chunk_ade_rad']:.5f} | {m['chunk_fde_rad']:.5f} |")
    md += ["", "## bbox_place 输入消融（pred 输入，Δq 标准化空间）", "",
           "| 扰动 | mean_abs_dq_diff | max_abs_dq_diff |", "|---|---:|---:|"]
    for k, v in sens.items():
        md.append(f"| {k} | {v['mean_abs_dq_diff']:.5f} | {v['max_abs_dq_diff']:.5f} |")
    md.append("")
    (out_dir / "report_test_pure.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[pure-eval] written {out_dir / 'report_test_pure.json'}")


if __name__ == "__main__":
    main()
