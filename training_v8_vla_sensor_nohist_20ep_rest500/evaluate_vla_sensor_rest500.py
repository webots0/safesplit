"""评估统一 VLA（test split）并与当前 v8_pure_base 在同一批测试帧/同一监督目标上对比。

用法:
  python -u training_v8_vla/evaluate_vla.py
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(Path(__file__).resolve().parent), str(ROOT / "training"), str(ROOT / "training_v8"), str(ROOT / "training_v8_ft500"),
           str(ROOT / "training_v8_2box"), str(ROOT / "training_v8_goal"),
           str(ROOT / "training_v8_pure"), str(ROOT / "training_v8_pure_base"),
           str(ROOT / "training_v8_vla"), str(ROOT / "training_v8_vla_sensor"),
           str(ROOT / "training_v8_vla_sensor_nohist_20ep"), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dataset_vla import VLAFrameDataset
from dataset_vla_sensor import STATE_INDICES
from dataset_v8 import make_loader
from losses.metrics import compute_model2_metrics
from model_vla import build_vla_model
from model2_base_branch import ActionChunkPolicyPureBaseBranch
from utils.checkpoint import load_checkpoint
from utils.common import load_yaml, resolve_path, save_json, set_seed
from utils.train_utils import get_device, move_batch


@torch.no_grad()
def collect_vla(model, loader, device, am, asd):
    model.eval()
    preds = {k: [] for k in ("dq", "dgap", "mode", "force", "tgt", "mask", "phase")}
    for b in loader:
        b = move_batch(b, device)
        feats = {"bbox": b["bbox"], "bbox_place": b["bbox_place"],
                 "instr": model.instr_emb(b["instruction_id"])}
        st = b["state_hist"][:, :, STATE_INDICES]
        out = model.action_forward_features(feats, st)
        preds["dq"].append(out["dq"].float().cpu().numpy())
        preds["dgap"].append(out["dgap"].float().cpu().numpy())
        preds["mode"].append(out["mode_logits"].float().cpu().numpy())
        preds["force"].append(out["force"].float().cpu().numpy())
        preds["tgt"].append(b["action_target"].cpu().numpy())
        preds["mask"].append(b["action_target_mask"].cpu().numpy())
        preds["phase"].append(b["phase"].cpu().numpy())
    return summarize({k: np.concatenate(v) for k, v in preds.items()}, am, asd)


@torch.no_grad()
def collect_pure_base(model, loader, device, am, asd):
    model.eval()
    preds = {k: [] for k in ("dq", "dgap", "mode", "force", "tgt", "mask", "phase")}
    for b in loader:
        b = move_batch(b, device)
        bbox8 = torch.cat([b["bbox"], b["bbox_place"]], dim=-1)
        out = model(b["state_hist"], b["safety"], bbox8)
        preds["dq"].append(out["dq"].float().cpu().numpy())
        preds["dgap"].append(out["dgap"].float().cpu().numpy())
        preds["mode"].append(out["mode_logits"].float().cpu().numpy())
        preds["force"].append(out["force"].float().cpu().numpy())
        preds["tgt"].append(b["action_target"].cpu().numpy())
        preds["mask"].append(b["action_target_mask"].cpu().numpy())
        preds["phase"].append(b["phase"].cpu().numpy())
    return summarize({k: np.concatenate(v) for k, v in preds.items()}, am, asd)


def summarize(arr, am, asd):
    m = compute_model2_metrics(arr["dq"], arr["dgap"], arr["mode"], arr["force"],
                               arr["tgt"], arr["mask"], am, asd)
    per_phase = {}
    for p in sorted(set(int(x) for x in arr["phase"])):
        idx = arr["phase"] == p
        mm = compute_model2_metrics(arr["dq"][idx], arr["dgap"][idx], arr["mode"][idx], arr["force"][idx],
                                    arr["tgt"][idx], arr["mask"][idx], am, asd)
        per_phase[str(p)] = {"samples": int(idx.sum()), **mm}
    return {"overall": m, "per_phase": per_phase}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="training_v8_vla/configs/vla.yaml")
    ap.add_argument("--ckpt", default="training_v8_vla/outputs/model_vla/best_pred.pt")
    ap.add_argument("--baseline-ckpt", default="training_v8_pure_base/outputs/model2_pure_base/best_pred.pt")
    ap.add_argument("--out-dir", default="training_v8_vla/outputs/eval")
    args = ap.parse_args()
    set_seed(43); device = get_device()
    cfg = load_yaml(args.config); dcfg = cfg["data"]
    data_dir = resolve_path(dcfg["data_dir"])
    subset_file = resolve_path(dcfg.get("subset_file", "training_v8_ft500/subset_500.json"))
    labels_dir = resolve_path(dcfg.get("labels_dir", "dataset_v9_phase"))
    cache_dir = resolve_path(dcfg["feature_cache_dir"])
    norm = json.loads((data_dir / "metadata" / "normalization.json").read_text(encoding="utf-8"))
    sm = np.asarray(norm["state"]["mean"], dtype=np.float32)
    ss = np.asarray(norm["state"]["std"], dtype=np.float32)
    am = np.asarray(norm["action"]["mean"], dtype=np.float32)
    asd = np.asarray(norm["action"]["std"], dtype=np.float32)

    ck = load_checkpoint(resolve_path(args.ckpt), map_location="cpu")
    cfg_ck = ck.get("config") or cfg
    vla = build_vla_model(cfg_ck).to(device)
    vla.load_state_dict(ck["model_state_dict"]); vla.eval()

    base_ck = load_checkpoint(resolve_path(args.baseline_ckpt), map_location="cpu")
    bm = base_ck["config"]["model2"]
    base_model = ActionChunkPolicyPureBaseBranch(
        d_model=int(bm["d_model"]), n_heads=int(bm.get("n_heads", 4)), dropout=float(bm["dropout"]),
        state_layers=int(bm.get("state_layers", 2)), safety_layers=int(bm.get("safety_layers", 1)),
        fusion_layers=int(bm.get("fusion_layers", 2)), decoder_layers=int(bm.get("decoder_layers", 2)),
        ffn=int(bm.get("ffn", 512)), horizon=int(bm.get("horizon", 2)), bbox_dim=int(bm.get("bbox_dim", 8)),
        transport_hidden=int(bm.get("transport_hidden", 256)), grasp_hidden=int(bm.get("grasp_hidden", 256)),
        phase_mean=sm[30:41].tolist(), phase_std=ss[30:41].tolist(),
        ee2d_mean=sm[41:43].tolist(), ee2d_std=ss[41:43].tolist(),
    ).to(device)
    base_model.load_state_dict(base_ck["model_state_dict"]); base_model.eval()

    test_feats = torch.load(str(cache_dir / "test.pt"), map_location="cpu")
    ds = VLAFrameDataset(
        data_dir=data_dir, subset_file=subset_file, split="test", labels_dir=labels_dir,
        state_mean=sm, state_std=ss, action_mean=am, action_std=asd, feature_cache=test_feats,
        horizon=int(cfg["vla"].get("horizon", 2)),
        max_step_above=float(dcfg.get("max_step_above", 0.06)),
        max_step_descend=float(dcfg.get("max_step_descend", 0.035)),
        max_step_transport=float(dcfg.get("max_step_transport", 0.04)),
        gain_grasp=float(dcfg.get("gain_grasp", 0.75)), include_safety=True,
    )
    loader = make_loader(ds, batch_size=512, shuffle=False, num_workers=0)
    res_vla = collect_vla(vla, loader, device, am, asd)
    res_base = collect_pure_base(base_model, loader, device, am, asd)
    print(f"[vla-eval] samples={len(ds)}")
    print("[vla-eval] VLA   overall:", {k: round(v, 5) if isinstance(v, float) else v for k, v in res_vla["overall"].items()})
    print("[vla-eval] PUREB overall:", {k: round(v, 5) if isinstance(v, float) else v for k, v in res_base["overall"].items()})
    for p in sorted(res_vla["per_phase"], key=lambda x: int(x)):
        a = res_vla["per_phase"][p]; b = res_base["per_phase"][p]
        print(f"[vla-eval] phase {p:>2} n={a['samples']:>4} | VLA dq={a['dq_mae_rad']:.5f} ade={a['chunk_ade_rad']:.5f} mode={a['mode_acc']:.4f} force={a['force_mae_N']:.3f} "
              f"| pure_base dq={b['dq_mae_rad']:.5f} ade={b['chunk_ade_rad']:.5f}")

    out_dir = resolve_path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    report = {"created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "ckpt": str(resolve_path(args.ckpt)),
              "baseline_ckpt": str(resolve_path(args.baseline_ckpt)), "epoch": ck.get("epoch"),
              "samples": len(ds), "vla": res_vla, "pure_base": res_base}
    save_json(report, out_dir / "report_test_vla.json")
    md = ["# v8_vla 统一 VLA 评估（500 子集 test）", "",
          f"- 权重：`{report['ckpt']}`（epoch {report['epoch']}）",
          f"- 对比基线：`{report['baseline_ckpt']}`",
          f"- 样本：{len(ds)} 条任务帧（同一批模型1预测特征/同一监督目标）", "",
          "| 模型 | dq_mae_rad | mode_acc | dgap_mae_m | force_mae_N | chunk_ade_rad |",
          "|---|---:|---:|---:|---:|---:|"]
    for name, r in [("v8_vla", res_vla), ("v8_pure_base (基线)", res_base)]:
        m = r["overall"]
        md.append(f"| {name} | {m['dq_mae_rad']:.5f} | {m['mode_acc']:.5f} | {m['dgap_mae_m']:.5f} | {m['force_mae_N']:.5f} | {m['chunk_ade_rad']:.5f} |")
    md += ["", "## 分阶段", "",
           "| phase | samples | VLA dq_mae | pure_base dq_mae | VLA chunk_ade | pure_base chunk_ade |",
           "|---:|---:|---:|---:|---:|---:|"]
    for p in sorted(res_vla["per_phase"], key=lambda x: int(x)):
        a = res_vla["per_phase"][p]; b = res_base["per_phase"][p]
        md.append(f"| {p} | {a['samples']} | {a['dq_mae_rad']:.5f} | {b['dq_mae_rad']:.5f} | {a['chunk_ade_rad']:.5f} | {b['chunk_ade_rad']:.5f} |")
    md.append("")
    (out_dir / "report_test_vla.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[vla-eval] written {out_dir / 'report_test_vla.json'}")


if __name__ == "__main__":
    main()
