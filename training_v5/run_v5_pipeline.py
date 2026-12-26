"""v5 数据集（dataset_v5：500 条 · 对侧双固定相机 · 全桌面可达范围 · L_MAX=160）训练流水线。
同时训练：
  - 单视角模型 1（仅 cam0）  -> training_v5/outputs/model1_single/best.pt
  - 双视角模型 1（cam0+cam1） -> training_v5/outputs/model1_dual/best.pt
  - 共享模型 2 Stage A（真值输入）-> training_v5/outputs/model2/stageA_best.pt
  - 单/双视角模型 2 Stage B（各自模型 1 预测缓存混合微调）
用法:
  python training_v5/run_v5_pipeline.py
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V5 = ROOT / "training_v5"
PY = sys.executable
CONFIGS = V5 / "configs"
OUT = V5 / "outputs"
CACHE = V5 / "cache"
LOGDIR = V5 / "logs"
LOG = LOGDIR / "pipeline.log"

STAGES = [
    ("framecache", [PY, str(V5 / "build_frame_cache_v5.py"), "--data-dir", str(ROOT / "dataset_v5"), "--cache-dir", str(CACHE)]),
    ("model1_single", [PY, str(V5 / "train_model1_v5.py"), "--config", str(CONFIGS / "model1_single.yaml")]),
    ("model1_dual", [PY, str(V5 / "train_model1_v5.py"), "--config", str(CONFIGS / "model1_dual.yaml")]),
    ("model2", [PY, str(V5 / "train_model2_v5.py"), "--config", str(CONFIGS / "model2.yaml")]),
    ("cache_single", [PY, str(V5 / "cache_model1_preds_v5.py"),
                      "--model1-ckpt", str(OUT / "model1_single/best.pt"), "--data-dir", str(ROOT / "dataset_v5"),
                      "--out-dir", str(OUT / "single/model1_preds"), "--splits", "train", "val", "test"]),
    ("cache_dual", [PY, str(V5 / "cache_model1_preds_v5.py"),
                    "--model1-ckpt", str(OUT / "model1_dual/best.pt"), "--data-dir", str(ROOT / "dataset_v5"),
                    "--out-dir", str(OUT / "dual/model1_preds"), "--splits", "train", "val", "test"]),
    ("stageb_single", [PY, str(V5 / "finetune_model2_v5.py"), "--config", str(CONFIGS / "model2_stageb_single.yaml")]),
    ("stageb_dual", [PY, str(V5 / "finetune_model2_v5.py"), "--config", str(CONFIGS / "model2_stageb_dual.yaml")]),
    ("eval_single", [PY, str(V5 / "evaluate_v5.py"),
                     "--model1-ckpt", str(OUT / "model1_single/best.pt"), "--model2-ckpt", str(OUT / "single/model2_stageb/best.pt"),
                     "--data-dir", str(ROOT / "dataset_v5"), "--pred-cache-dir", str(OUT / "single/model1_preds"),
                     "--out-dir", str(OUT / "single/eval"), "--split", "test"]),
    ("eval_dual", [PY, str(V5 / "evaluate_v5.py"),
                   "--model1-ckpt", str(OUT / "model1_dual/best.pt"), "--model2-ckpt", str(OUT / "dual/model2_stageb/best.pt"),
                   "--data-dir", str(ROOT / "dataset_v5"), "--pred-cache-dir", str(OUT / "dual/model1_preds"),
                   "--out-dir", str(OUT / "dual/eval"), "--split", "test"]),
    ("plot", [PY, str(V5 / "plot_curves_v5.py")]),
]


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    LOGDIR.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="+", default=[s[0] for s in STAGES], choices=[s[0] for s in STAGES])
    args = ap.parse_args()
    log(f"v5 pipeline start stages={args.stages} python={PY}")
    for name, cmd in STAGES:
        if name not in args.stages:
            continue
        if name == "framecache" and (CACHE / "index.json").exists() and (CACHE / "frames_cam0_u8.npy").exists() and (CACHE / "frames_cam1_u8.npy").exists():
            log("===== STAGE framecache SKIP =====")
            continue
        log(f"===== STAGE {name} =====")
        log("CMD: " + " ".join(cmd))
        t0 = time.time()
        env = dict(os.environ); env["PYTHONUNBUFFERED"] = "1"
        proc = subprocess.run(cmd, cwd=str(ROOT), env=env)
        dt = time.time() - t0
        if proc.returncode != 0:
            log(f"STAGE {name} FAILED returncode={proc.returncode} ({dt:.1f}s)")
            sys.exit(proc.returncode)
        log(f"STAGE {name} DONE ({dt:.1f}s)")
    log("v5 pipeline finished")


if __name__ == "__main__":
    main()
