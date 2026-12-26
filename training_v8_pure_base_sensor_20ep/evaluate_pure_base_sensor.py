"""评估 v8_pure_base_sensor（22 维状态）并与 v8_pure_base（43 维状态）对比。

用法:
  python -u training_v8_pure_base_sensor/evaluate_pure_base_sensor.py
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "training"), str(ROOT / "training_v8"), str(ROOT / "training_v8_ft500"),
           str(ROOT / "training_v8_2box"), str(ROOT / "training_v8_goal"),
           str(ROOT / "training_v8_pure"), str(ROOT / "training_v8_pure_base"),
           str(ROOT / "training_v8_vla"), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dataset_vla import VLAFrameDataset
from dataset_v8 import make_loader
from losses.metrics import compute_model2_metrics
from model2_base_sensor import ActionChunkPolicyPureBaseSensor
from model2_base_branch import ActionChunkPolicyPureBaseBranch
from utils.checkpoint import load_checkpoint
from utils.common import load_yaml, resolve_path, save_json, set_seed
from utils.train_utils import get_device, move_batch

STATE_INDICES = [0,1,2,3,4,5,6,7,8,9,10,11,20,21,22,23,24,25,26,29,41,42]


def summarize(out, b, am, asd):
    dq = out["dq"].float().cpu().numpy(); dgap = out["dgap"].float().cpu().numpy()
    mode = out["mode_logits"].float().cpu().numpy(); force = out["force"].float().cpu().numpy()
    tgt = b["action_target"].cpu().numpy(); mask = b["action_target_mask"].cpu().numpy()
    return dq, dgap, mode, force, tgt, mask, b["phase"].cpu().numpy()


@torch.no_grad()
def collect_sensor(model, loader, device):
    model.eval()
    chunks = {k: [] for k in ("dq","dgap","mode","force","tgt","mask","phase")}
    for b in loader:
        b = move_batch(b, device)
        state = b["state_hist"][:, :, STATE_INDICES]
        bbox8 = torch.cat([b["bbox"], b["bbox_place"]], dim=-1)
        out = model(state, b["safety"], bbox8, b["phase"])
        vals = summarize(out, b, None, None)
        for k, v in zip(("dq","dgap","mode","force","tgt","mask","phase"), vals):
            chunks[k].append(v)
    return {k: np.concatenate(v) for k, v in chunks.items()}


@torch.no_grad()
def collect_base(model, loader, device):
    model.eval()
    chunks = {k: [] for k in ("dq","dgap","mode","force","tgt","mask","phase")}
    for b in loader:
        b = move_batch(b, device)
        bbox8 = torch.cat([b["bbox"], b["bbox_place"]], dim=-1)
        out = model(b["state_hist"], b["safety"], bbox8)
        vals = summarize(out, b, None, None)
        for k, v in zip(("dq","dgap","mode","force","tgt","mask","phase"), vals):
            chunks[k].append(v)
    return {k: np.concatenate(v) for k, v in chunks.items()}


def metrics(arr, am, asd):
    m = compute_model2_metrics(arr["dq"], arr["dgap"], arr["mode"], arr["force"], arr["tgt"], arr["mask"], am, asd)
    per = {}
    for p in sorted(set(int(x) for x in arr["phase"])):
        idx = arr["phase"] == p
        per[str(p)] = {"samples": int(idx.sum()),
                       **compute_model2_metrics(arr["dq"][idx], arr["dgap"][idx], arr["mode"][idx],
                                                arr["force"][idx], arr["tgt"][idx], arr["mask"][idx], am, asd)}
    return {"overall": m, "per_phase": per}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sensor-ckpt", default="training_v8_pure_base_sensor/outputs/model2_pure_base_sensor/best_pred.pt")
    ap.add_argument("--base-ckpt", default="training_v8_pure_base/outputs/model2_pure_base/best_pred.pt")
    ap.add_argument("--out-dir", default="training_v8_pure_base_sensor/outputs/eval")
    args = ap.parse_args()
    set_seed(42); device = get_device()
    data_dir = resolve_path("dataset_v8"); norm = json.loads((data_dir / "metadata/normalization.json").read_text(encoding="utf-8"))
    sm = np.asarray(norm["state"]["mean"], dtype=np.float32); ss = np.asarray(norm["state"]["std"], dtype=np.float32)
    am = np.asarray(norm["action"]["mean"], dtype=np.float32); asd = np.asarray(norm["action"]["std"], dtype=np.float32)
    ck = load_checkpoint(resolve_path(args.sensor_ckpt), map_location="cpu")
    ck_base = load_checkpoint(resolve_path(args.base_ckpt), map_location="cpu")
    mcfg = ck["config"]["model2"]
    sensor = ActionChunkPolicyPureBaseSensor(
        d_model=int(mcfg["d_model"]), n_heads=int(mcfg.get("n_heads", 4)), dropout=float(mcfg["dropout"]),
        state_layers=int(mcfg.get("state_layers", 2)), safety_layers=int(mcfg.get("safety_layers", 1)),
        fusion_layers=int(mcfg.get("fusion_layers", 2)), decoder_layers=int(mcfg.get("decoder_layers", 2)),
        ffn=int(mcfg.get("ffn", 512)), horizon=int(mcfg.get("horizon", 2)), bbox_dim=int(mcfg.get("bbox_dim", 8)),
        state_dim=int(mcfg.get("state_dim", 22)), transport_hidden=int(mcfg.get("transport_hidden", 256)),
        grasp_hidden=int(mcfg.get("grasp_hidden", 256)),
        ee2d_mean=sm[41:43].tolist(), ee2d_std=ss[41:43].tolist(),
    ).to(device)
    sensor.load_state_dict(ck["model_state_dict"]); sensor.eval()
    bm = ck_base["config"]["model2"]
    base = ActionChunkPolicyPureBaseBranch(
        d_model=int(bm["d_model"]), n_heads=int(bm.get("n_heads", 4)), dropout=float(bm["dropout"]),
        state_layers=int(bm.get("state_layers", 2)), safety_layers=int(bm.get("safety_layers", 1)),
        fusion_layers=int(bm.get("fusion_layers", 2)), decoder_layers=int(bm.get("decoder_layers", 2)),
        ffn=int(bm.get("ffn", 512)), horizon=int(bm.get("horizon", 2)), bbox_dim=int(bm.get("bbox_dim", 8)),
        transport_hidden=int(bm.get("transport_hidden", 256)), grasp_hidden=int(bm.get("grasp_hidden", 256)),
        phase_mean=sm[30:41].tolist(), phase_std=ss[30:41].tolist(),
        ee2d_mean=sm[41:43].tolist(), ee2d_std=ss[41:43].tolist(),
    ).to(device)
    base.load_state_dict(ck_base["model_state_dict"]); base.eval()
    feats = torch.load("training_v8_vla/outputs/vla_feats_500/test.pt", map_location="cpu")
    ds = VLAFrameDataset(data_dir=data_dir, subset_file="training_v8_ft500/subset_500.json", split="test",
                         state_mean=sm, state_std=ss, action_mean=am, action_std=asd,
                         labels_dir="dataset_v9_phase", feature_cache=feats, horizon=2, include_safety=True)
    loader = make_loader(ds, batch_size=512, shuffle=False, num_workers=0)
    a_sensor = metrics(collect_sensor(sensor, loader, device), am, asd)
    a_base = metrics(collect_base(base, loader, device), am, asd)
    print("[sensor-pure-eval] sensor:", {k: round(v, 5) for k, v in a_sensor["overall"].items() if k in ("dq_mae_rad", "mode_acc", "dgap_mae_m", "force_mae_N", "chunk_ade_rad")})
    print("[sensor-pure-eval] base  :", {k: round(v, 5) for k, v in a_base["overall"].items() if k in ("dq_mae_rad", "mode_acc", "dgap_mae_m", "force_mae_N", "chunk_ade_rad")})
    for p in sorted(a_sensor["per_phase"], key=lambda x: int(x)):
        a = a_sensor["per_phase"][p]; b = a_base["per_phase"][p]
        print(f"[sensor-pure-eval] phase {p:>2} n={a['samples']:>4} sensor dq={a['dq_mae_rad']:.5f} base dq={b['dq_mae_rad']:.5f}")
    out_dir = resolve_path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    report = {"created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "samples": len(ds),
              "sensor_ckpt": str(resolve_path(args.sensor_ckpt)), "base_ckpt": str(resolve_path(args.base_ckpt)),
              "sensor": a_sensor, "base": a_base}
    save_json(report, out_dir / "report_test_pure_base_sensor.json")
    print("[sensor-pure-eval] written", out_dir / "report_test_pure_base_sensor.json")


if __name__ == "__main__":
    main()
