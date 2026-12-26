"""评估 v8_pure_base 的抓取接近/下降学习分支（test split）+ bbox_grasp 输入消融。

用法:
  python -u training_v8_pure_base/evaluate_model2_base.py
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "training"), str(ROOT / "training_v8"), str(ROOT / "training_v8_ft500"),
           str(ROOT / "training_v8_2box"), str(ROOT / "training_v8_goal"),
           str(ROOT / "training_v8_pure"), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dataset_grasp import GraspDemoDataset
from dataset_v8 import make_loader
from losses.metrics import compute_model2_metrics
from losses.losses import model2_loss
from model2_base_branch import ActionChunkPolicyPureBaseBranch
from utils.checkpoint import load_checkpoint
from utils.common import load_yaml, resolve_path, save_json, set_seed
from utils.train_utils import get_device, move_batch


@torch.no_grad()
def collect(model, loader, device, action_mean, action_std, lcfg, class_weights, state_mean, state_std, which):
    model.eval()
    sm = torch.as_tensor(state_mean, dtype=torch.float32, device=device)
    ss = torch.as_tensor(state_std, dtype=torch.float32, device=device)
    am_t = torch.as_tensor(action_mean, dtype=torch.float32, device=device)
    as_t = torch.as_tensor(action_std, dtype=torch.float32, device=device)
    data = {k: [] for k in ("dq", "dgap", "mode", "force", "target", "mask", "phase")}
    tot, n = 0.0, 0
    for b in loader:
        b = move_batch(b, device)
        st = b["state_hist"]
        if which == "base":
            out = model.base(st, b["safety_matrix"], b["bbox"])
        elif which == "full":
            out = model(st, b["safety_matrix"], b["bbox"])
        else:
            out = model.grasp_forward(st, b["bbox"])
        losses = model2_loss(out, b, am_t, as_t, weights=lcfg, class_weights=class_weights)
        B = st.size(0)
        tot += float(losses["total"].item()) * B; n += B
        data["dq"].append(out["dq"].float().cpu().numpy())
        data["dgap"].append(out["dgap"].float().cpu().numpy())
        data["mode"].append(out["mode_logits"].float().cpu().numpy())
        data["force"].append(out["force"].float().cpu().numpy())
        data["target"].append(b["action_target"].cpu().numpy())
        data["mask"].append(b["action_target_mask"].cpu().numpy())
        ph = (st[:, -1, 30:41] * ss[30:41] + sm[30:41]).argmax(dim=-1)
        data["phase"].append(ph.cpu().numpy())
    arr = {k: np.concatenate(v) for k, v in data.items()}
    res = {"loss": tot / max(1, n), "loss_model2": tot / max(1, n)}
    res.update(compute_model2_metrics(arr["dq"], arr["dgap"], arr["mode"], arr["force"],
                                      arr["target"], arr["mask"], action_mean, action_std))
    per_phase = {}
    for p in sorted(set(int(x) for x in arr["phase"])):
        idx = arr["phase"] == p
        m = compute_model2_metrics(arr["dq"][idx], arr["dgap"][idx], arr["mode"][idx], arr["force"][idx],
                                   arr["target"][idx], arr["mask"][idx], action_mean, action_std)
        per_phase[str(p)] = {"samples": int(idx.sum()), **m}
    return res, per_phase


@torch.no_grad()
def sensitivity(model, loader, device):
    res = {}
    specs = [
        ("zero_grasp", 0, "zero"), ("shuffle_grasp", 0, "shuffle"),
        ("zero_place", 4, "zero"), ("shuffle_place", 4, "shuffle"),
    ]
    for name, start, mode in specs:
        diffs = []
        for b in loader:
            b = move_batch(b, device)
            base = model.grasp_forward(b["state_hist"], b["bbox"])["dq"]
            bb = b["bbox"].clone()
            if mode == "zero":
                bb[:, start:start + 4] = 0.0
            else:
                perm = torch.randperm(bb.size(0), device=device)
                bb[:, start:start + 4] = bb[perm, start:start + 4]
            out = model.grasp_forward(b["state_hist"], bb)["dq"]
            diffs.append((out - base).abs().detach().float().cpu())
        d = torch.cat(diffs, dim=0)
        res[name] = {"mean_abs_dq_diff": float(d.mean().item()), "max_abs_dq_diff": float(d.max().item())}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="training_v8_pure_base/configs/model2_base.yaml")
    ap.add_argument("--ckpt", default="training_v8_pure_base/outputs/model2_pure_base/best_pred.pt")
    ap.add_argument("--pred-cache-dir", default="training_v8_2box/outputs/model1_preds_500")
    ap.add_argument("--out-dir", default="training_v8_pure_base/outputs/eval")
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
    model = ActionChunkPolicyPureBaseBranch(
        d_model=int(mcfg["d_model"]), n_heads=int(mcfg.get("n_heads", 4)),
        dropout=float(mcfg["dropout"]), state_layers=int(mcfg.get("state_layers", 2)),
        safety_layers=int(mcfg.get("safety_layers", 1)), fusion_layers=int(mcfg.get("fusion_layers", 2)),
        decoder_layers=int(mcfg.get("decoder_layers", 2)), ffn=int(mcfg.get("ffn", 512)),
        horizon=int(mcfg.get("horizon", 2)), bbox_dim=int(mcfg.get("bbox_dim", 8)),
        transport_hidden=int(mcfg.get("transport_hidden", 256)),
        grasp_hidden=int(mcfg.get("grasp_hidden", 256)),
        phase_mean=sm[30:41].tolist(), phase_std=ss[30:41].tolist(),
        ee2d_mean=sm[41:43].tolist(), ee2d_std=ss[41:43].tolist(),
    ).to(device)
    model.load_state_dict(ck["model_state_dict"]); model.eval()
    cw = ck.get("class_weights") or [0.274, 2.413, 0.313]
    class_weights = torch.tensor(cw, dtype=torch.float32, device=device)

    test_preds = torch.load(str(pred_dir / "test.pt"), map_location="cpu")
    common = dict(data_dir=data_dir, subset_file=subset_file, labels_dir=labels_dir,
                  state_mean=sm, state_std=ss, action_mean=am, action_std=asd,
                  horizon=horizon, seed=42, noise_bbox=0.0, aug_prob=0.0, synth_per_sample=0,
                  max_step_above=float(dcfg.get("max_step_above", 0.06)),
                  max_step_descend=float(dcfg.get("max_step_descend", 0.035)),
                  gain=float(dcfg.get("gain", 0.75)),
                  phases=tuple(dcfg.get("phases", [1, 2])))
    ds_gt = GraspDemoDataset(split="test", bbox_pred_cache=None, mix_prob=0.0, **common)
    ds_pred = GraspDemoDataset(split="test", bbox_pred_cache=test_preds, mix_prob=1.0, **common)
    l_gt = make_loader(ds_gt, batch_size=1024, shuffle=False, num_workers=0)
    l_pred = make_loader(ds_pred, batch_size=1024, shuffle=False, num_workers=0)

    res = {}
    for name, loader, ds in [("gt", l_gt, ds_gt), ("pred", l_pred, ds_pred)]:
        new_m, new_ph = collect(model, loader, device, am, asd, lcfg, class_weights, sm, ss, "grasp")
        full_m, full_ph = collect(model, loader, device, am, asd, lcfg, class_weights, sm, ss, "full")
        base_m, base_ph = collect(model, loader, device, am, asd, lcfg, class_weights, sm, ss, "base")
        res[name] = {"samples": len(ds), "new_head": new_m, "full_wrapper": full_m, "frozen_base": base_m,
                     "new_head_per_phase": new_ph, "full_wrapper_per_phase": full_ph,
                     "frozen_base_per_phase": base_ph}
        print(f"[base-eval] {name.upper()} samples={len(ds)}")
        print("  new_head   ", {k: round(v, 5) if isinstance(v, float) else v for k, v in new_m.items()})
        print("  full_wrap  ", {k: round(v, 5) if isinstance(v, float) else v for k, v in full_m.items()})
        print("  frozen_base", {k: round(v, 5) if isinstance(v, float) else v for k, v in base_m.items()})
    sens = sensitivity(model, l_pred, device)
    print("[base-eval] sensitivity", {k: {kk: round(vv, 5) for kk, vv in v.items()} for k, v in sens.items()})

    out_dir = resolve_path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    report = {"created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "split": "test_grasp_phase1_2_frames",
              "ckpt": str(resolve_path(args.ckpt)), "epoch": ck.get("epoch"), "horizon": horizon,
              "samples_gt": len(ds_gt), "samples_pred": len(ds_pred),
              "gt_input": res["gt"], "pred_input": res["pred"],
              "bbox_sensitivity": sens}
    save_json(report, out_dir / "report_test_base.json")
    md = ["# v8_pure_base 抓取分支评估（500 子集 test 的 MOVE_ABOVE/DESCEND 帧）", "",
          f"- 权重：`{report['ckpt']}`（epoch {report['epoch']}）",
          f"- 样本数：GT {len(ds_gt)} / pred {len(ds_pred)}（phase=1/2）",
          "- 监督说明：Δq 前 2 步为离线几何伺服参考标签；部署时模型只接收原始 state+bbox 输出动作，不调用几何/IK。", "",
          "| 输入 | 模型 | dq_mae_rad | mode_acc | dgap_mae_m | force_mae_N | chunk_ade_rad |",
          "|---|---|---:|---:|---:|---:|---:|"]
    for name, label in [("gt", "GT 输入"), ("pred", "双框模型1预测输入")]:
        for key, mlabel in [("new_head", "新增 grasp_head"), ("full_wrapper", "完整模型2 wrapper"), ("frozen_base", "冻结原 base")]:
            m = res[name][key]
            md.append(f"| {label} | {mlabel} | {m['dq_mae_rad']:.5f} | {m['mode_acc']:.5f} | "
                      f"{m['dgap_mae_m']:.5f} | {m['force_mae_N']:.5f} | {m['chunk_ade_rad']:.5f} |")
    md += ["", "## 分阶段（pred 输入）", "",
           "| phase | 模型 | samples | dq_mae_rad | mode_acc | chunk_ade_rad |",
           "|---|---|---:|---:|---:|---:|"]
    for p in ("1", "2"):
        for key, mlabel in [("new_head_per_phase", "新增 grasp_head"), ("full_wrapper_per_phase", "完整模型2 wrapper"), ("frozen_base_per_phase", "冻结原 base")]:
            m = res["pred"][key].get(p)
            if m:
                md.append(f"| {p} | {mlabel} | {m['samples']} | {m['dq_mae_rad']:.5f} | "
                          f"{m['mode_acc']:.5f} | {m['chunk_ade_rad']:.5f} |")
    md += ["", "## bbox 输入消融（pred 输入，grasp_head Δq 标准化空间）", "",
           "| 扰动 | mean_abs_dq_diff | max_abs_dq_diff |", "|---|---:|---:|"]
    for k, v in sens.items():
        md.append(f"| {k} | {v['mean_abs_dq_diff']:.5f} | {v['max_abs_dq_diff']:.5f} |")
    md.append("")
    (out_dir / "report_test_base.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[base-eval] written {out_dir / 'report_test_base.json'}")


if __name__ == "__main__":
    main()
