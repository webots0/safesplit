"""在 500 条子集的 test split（50 条 Episode）上评估新的模型 2 Stage B（pred 输入部署权重）。

- 用新模型 1（training_v8_ft500/outputs/model1/best.pt）为本子集 test 生成预测缓存（若不存在）；
- 评估 model2_stageb/best_pred.pt：GT 输入与 新模型 1 预测输入（部署分布）；
用法:
  python -u training_v8_ft500/evaluate_model2_ft500.py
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

from cache_model1_preds_v8 import load_model1
from dataset_ft500 import Model1DatasetFT500, Model2DatasetFT500
from dataset_v8 import make_loader
from models.model2 import ActionChunkPolicy
from utils.checkpoint import load_checkpoint
from utils.common import load_yaml, resolve_path, save_json, set_seed
from utils.eval_utils import evaluate_model2
from utils.train_utils import get_device, move_batch


def build_model2(cfg):
    m = cfg["model2"]
    return ActionChunkPolicy(
        d_model=int(m["d_model"]),
        n_heads=int(m.get("n_heads", 4)),
        dropout=float(m["dropout"]),
        state_layers=int(m.get("state_layers", 2)),
        safety_layers=int(m.get("safety_layers", 1)),
        fusion_layers=int(m.get("fusion_layers", 2)),
        decoder_layers=int(m.get("decoder_layers", 2)),
        ffn=int(m.get("ffn", 512)),
    )


@torch.no_grad()
def cache_test_preds(model1, cfg, data_dir, subset_file, out_path, device, batch_size=16):
    ds = Model1DatasetFT500(
        data_dir=data_dir, split="test", subset_file=subset_file,
        augment=False, seed=cfg.get("seed", 42), l_max=int(cfg["model1"].get("l_max", 160)),
    )
    loader = make_loader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    model1.eval()
    preds = {}
    t0 = time.time()
    use_amp = device.type == "cuda"
    for batch in loader:
        batch = move_batch(batch, device)
        with torch.cuda.amp.autocast(enabled=use_amp):
            out = model1(batch["video"], batch["instruction_id"], batch["action_hist"], batch["hist_mask"])
        safety = out["safety"].detach().float().cpu()
        bbox = out["bbox"].detach().float().cpu()
        meta = batch["meta"]
        ep_ids = meta["episode_id"]
        frames = meta["frame_index"]
        if torch.is_tensor(frames):
            frames = frames.tolist()
        if isinstance(ep_ids, str):
            ep_ids = [ep_ids]
        for i in range(len(ep_ids)):
            f = int(frames[i]) if not isinstance(frames[i], str) else int(frames[i])
            preds[f"{ep_ids[i]}:{f}"] = {"safety": safety[i].clone(), "bbox": bbox[i].clone()}
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(preds, str(out_path))
    print(f"[eval] cached test preds samples={len(preds)} episodes={len(ds.episode_ids)} time={time.time()-t0:.1f}s -> {out_path}")
    return ds, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="training_v8_ft500/configs/model2_stageb_500.yaml")
    ap.add_argument("--model1-ckpt", default="training_v8_ft500/outputs/model1/best.pt")
    ap.add_argument("--model2-ckpt", default="training_v8_ft500/outputs/model2_stageb/best_pred.pt")
    ap.add_argument("--subset-file", default=None)
    ap.add_argument("--out-dir", default="training_v8_ft500/outputs/eval")
    ap.add_argument("--recache-test", action="store_true")
    args = ap.parse_args()
    set_seed(42)
    device = get_device()
    cfg = load_yaml(args.config)
    dcfg = cfg["data"]
    lcfg = cfg["loss"]
    data_dir = resolve_path("dataset_v8")
    subset_file = resolve_path(args.subset_file or dcfg.get("subset_file", "training_v8_ft500/subset_500.json"))
    out_dir = resolve_path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    # 1) test 预测缓存（新模型 1）
    model1, m1_ckpt = load_model1(resolve_path(args.model1_ckpt), device)
    m1_cfg = m1_ckpt["config"]
    pred_path = resolve_path("training_v8_ft500/outputs/model1_preds_1000/test.pt")
    if args.recache_test or not pred_path.exists():
        ds_test, preds = cache_test_preds(model1, m1_cfg, data_dir, subset_file, pred_path, device)
    else:
        preds = torch.load(str(pred_path), map_location="cpu")
        ds_test = Model2DatasetFT500(data_dir=data_dir, split="test", subset_file=subset_file, augment=False, pred_cache=None)
        print(f"[eval] using existing test cache {pred_path} samples={len(preds)} test_episodes={len(ds_test.episode_ids)}")
    del model1
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2) 加载模型 2 Stage B best_pred
    m2_ckpt = load_checkpoint(resolve_path(args.model2_ckpt), map_location="cpu")
    m2_cfg = m2_ckpt["config"]
    m2 = build_model2(m2_cfg).to(device)
    m2.load_state_dict(m2_ckpt["model_state_dict"])
    m2.eval()
    # 复用 Stage A checkpoint 的类别权重
    try:
        sa = load_checkpoint(resolve_path("training_v8/outputs/model2/stageA_best.pt"), map_location="cpu")
        cw = sa.get("class_weights")
    except Exception:
        cw = None
    class_weights = torch.tensor(cw, dtype=torch.float32, device=device) if cw is not None else None
    action_mean = ds_test.action_mean
    action_std = ds_test.action_std

    # GT 输入
    ds_gt = Model2DatasetFT500(data_dir=data_dir, split="test", subset_file=subset_file, augment=False)
    loader_gt = make_loader(ds_gt, batch_size=256, shuffle=False, num_workers=0)
    t0 = time.time()
    m_gt = evaluate_model2(m2, loader_gt, device, action_mean, action_std,
                           loss_weights=lcfg, class_weights=class_weights, amp=device.type == "cuda")
    print(f"[eval] model2 GT input samples={len(ds_gt)} time={time.time()-t0:.1f}s")
    print("[eval] GT:", {k: (round(v, 5) if isinstance(v, float) else v) for k, v in m_gt.items()})

    # 新模型 1 预测输入（部署分布）
    ds_pred = Model2DatasetFT500(
        data_dir=data_dir, split="test", subset_file=subset_file, augment=False,
        pred_cache=preds, mix_prob=1.0,
    )
    loader_pred = make_loader(ds_pred, batch_size=256, shuffle=False, num_workers=0)
    t0 = time.time()
    m_pred = evaluate_model2(m2, loader_pred, device, action_mean, action_std,
                             loss_weights=lcfg, class_weights=class_weights, amp=device.type == "cuda")
    print(f"[eval] model2 pred input samples={len(ds_pred)} time={time.time()-t0:.1f}s")
    print("[eval] pred:", {k: (round(v, 5) if isinstance(v, float) else v) for k, v in m_pred.items()})

    report = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "split": "test",
        "subset_file": str(subset_file),
        "model1_ckpt": str(resolve_path(args.model1_ckpt)),
        "model2_ckpt": str(resolve_path(args.model2_ckpt)),
        "test_episodes": len(ds_gt.episode_ids),
        "samples": len(ds_gt),
        "model2_gt_input": {"samples": len(ds_gt), "metrics": m_gt},
        "model2_pred_input": {"samples": len(ds_pred), "metrics": m_pred},
    }
    save_json(report, out_dir / "report_test_model2_ft500.json")
    md = [
        "# v8-ft500 模型 2 Stage B 评估（test split = 500 子集的 50 条 Episode）",
        "",
        f"- 时间：{report['created_at']}",
        f"- 子集：`{subset_file}`（episodes={report['test_episodes']}, samples={report['samples']}）",
        f"- 模型 1：`{report['model1_ckpt']}`",
        f"- 模型 2：`{report['model2_ckpt']}`",
        "",
        "| 输入 | dq_mae_rad | mode_acc | dgap_mae_m | force_mae_N | chunk_ade_rad | chunk_fde_rad |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in [("GT 输入", m_gt), ("新模型 1 预测输入（部署）", m_pred)]:
        md.append(f"| {name} | {m['dq_mae_rad']:.5f} | {m['mode_acc']:.5f} | {m['dgap_mae_m']:.5f} | {m['force_mae_N']:.5f} | {m['chunk_ade_rad']:.5f} | {m['chunk_fde_rad']:.5f} |")
    md.append("")
    (out_dir / "report_test_model2_ft500.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[eval] written {out_dir / 'report_test_model2_ft500.json'}")


if __name__ == "__main__":
    main()
