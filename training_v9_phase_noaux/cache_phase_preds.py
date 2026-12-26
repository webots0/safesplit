"""为阶段感知 Model2 缓存 Model1A (phase_id=0 帧) / Model1B (phase_id=1 帧) 的 safety+bbox 预测。

只处理 500 条子集（subset_500）对应 split；输出 training_v9_phase_noaux/outputs/phase_preds/{split}.pt。
用法：
  python -u training_v9_phase/cache_phase_preds.py
"""
import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "training"
V8_DIR = ROOT / "training_v8"
V9_DIR = Path(__file__).resolve().parent
for _p in (str(TRAIN_DIR), str(V8_DIR), str(V9_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dataset_phase import PhaseModel1Dataset
from dataset_v8 import make_loader
from model1_single_v8 import SafetyWorldModelV8 as SafetyWorldModel
from utils.checkpoint import load_checkpoint
from utils.common import resolve_path, set_seed
from utils.train_utils import get_device, move_batch


def build_model_from_cfg(cfg):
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


def load_model(ckpt_path, device):
    ckpt = load_checkpoint(ckpt_path, map_location="cpu")
    cfg = ckpt.get("config") or {}
    model = build_model_from_cfg(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model, cfg


@torch.no_grad()
def run_split(model, ds_cfg, split, phase, phase_filter, data_dir, phase_dir, subset_file, out_preds, device, batch_size=16):
    l_max = int(ds_cfg.get("model1", {}).get("l_max", 160))
    ds = PhaseModel1Dataset(
        data_dir=data_dir, phase_dir=phase_dir, split=split, subset_file=subset_file,
        phase=phase, frame_filter="phase_id", phase_filter=phase_filter,
        augment=False, seed=42, l_max=l_max,
    )
    loader = make_loader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    t0 = time.time()
    use_amp = device.type == "cuda"
    for batch in loader:
        batch = move_batch(batch, device)
        with torch.cuda.amp.autocast(enabled=use_amp):
            out = model(batch["video"], batch["instruction_id"], batch["action_hist"], batch["hist_mask"])
        safety = out["safety"].detach().float().cpu()
        bbox = out["bbox"].detach().float().cpu()
        ep_ids = batch["meta"]["episode_id"]
        frames = batch["meta"]["frame_index"]
        if torch.is_tensor(frames):
            frames = frames.tolist()
        if isinstance(ep_ids, str):
            ep_ids = [ep_ids]
        for i in range(len(ep_ids)):
            f = int(frames[i])
            out_preds[f"{ep_ids[i]}:{f}"] = {"safety": safety[i].clone(), "bbox": bbox[i].clone()}
    print(f"[cache-phase] split={split} phase={phase} phase_id={phase_filter} samples={len(ds)} time={time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="dataset_v8")
    ap.add_argument("--phase-dir", default="dataset_v9_phase")
    ap.add_argument("--subset-file", default="training_v8_ft500/subset_500.json")
    ap.add_argument("--grasp-ckpt", default="training_v9_phase_noaux/outputs/model1_grasp/best.pt")
    ap.add_argument("--place-ckpt", default="training_v9_phase_noaux/outputs/model1_place/best.pt")
    ap.add_argument("--out-dir", default="training_v9_phase_noaux/outputs/phase_preds")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()
    set_seed(42)
    device = get_device()
    data_dir = resolve_path(args.data_dir)
    phase_dir = resolve_path(args.phase_dir)
    subset_file = resolve_path(args.subset_file)
    out_dir = resolve_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    m_grasp, cfg_g = load_model(resolve_path(args.grasp_ckpt), device)
    m_place, cfg_p = load_model(resolve_path(args.place_ckpt), device)
    for split in args.splits:
        preds = {}
        run_split(m_grasp, cfg_g, split, "grasp", 0, data_dir, phase_dir, subset_file, preds, device, args.batch_size)
        run_split(m_place, cfg_p, split, "place", 1, data_dir, phase_dir, subset_file, preds, device, args.batch_size)
        p = out_dir / f"{split}.pt"
        torch.save(preds, str(p))
        print(f"[cache-phase] saved {p} entries={len(preds)}", flush=True)


if __name__ == "__main__":
    main()
