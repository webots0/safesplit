"""v4 数据集（dataset_v4：500 条 · 双固定相机 cam0+cam1 · 10 个机械臂初始状态分区）训练流水线。

不修改旧训练脚本、旧数据集和旧输出目录（training/outputs*/）；
所有新产物写入 training_v4/outputs/，帧缓存写入 training_v4/cache/。
复用已有模型 2 结构、损失、评估工具；模型 1 使用 training_v4/model1_multiview.py。

用法（在项目根目录运行）:
  python training_v4/run_v4_pipeline.py
  python training_v4/run_v4_pipeline.py --stages model1 model2
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V4 = ROOT / "training_v4"
PY = sys.executable
CONFIGS = V4 / "configs"
OUT = V4 / "outputs"
CACHE = V4 / "cache"
LOGDIR = V4 / "logs"
LOG = LOGDIR / "pipeline.log"

STAGES = [
    ("framecache", [
        PY, str(V4 / "build_frame_cache_v4.py"),
        "--data-dir", str(ROOT / "dataset_v4"),
        "--cache-dir", str(CACHE),
    ]),
    ("model1", [
        PY, str(V4 / "train_model1_v4.py"),
        "--config", str(CONFIGS / "model1.yaml"),
    ]),
    ("model2", [
        PY, str(V4 / "train_model2_v4.py"),
        "--config", str(CONFIGS / "model2.yaml"),
    ]),
    ("cache", [
        PY, str(V4 / "cache_model1_preds_v4.py"),
        "--model1-ckpt", str(OUT / "model1/best.pt"),
        "--data-dir", str(ROOT / "dataset_v4"),
        "--out-dir", str(OUT / "model1_preds"),
        "--splits", "train", "val", "test",
    ]),
    ("stageb", [
        PY, str(V4 / "finetune_model2_v4.py"),
        "--config", str(CONFIGS / "model2_stageb.yaml"),
    ]),
    ("eval", [
        PY, str(V4 / "evaluate_v4.py"),
        "--model1-ckpt", str(OUT / "model1/best.pt"),
        "--model2-ckpt", str(OUT / "model2_stageb/best.pt"),
        "--data-dir", str(ROOT / "dataset_v4"),
        "--pred-cache-dir", str(OUT / "model1_preds"),
        "--out-dir", str(OUT / "eval"),
        "--split", "test",
    ]),
    ("plot", [
        PY, str(V4 / "plot_curves_v4.py"),
    ]),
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
    ap.add_argument("--stages", nargs="+",
                    default=["framecache", "model1", "model2", "cache", "stageb", "eval", "plot"],
                    choices=[s[0] for s in STAGES])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    LOGDIR.mkdir(parents=True, exist_ok=True)
    log(f"v4 pipeline start stages={args.stages} python={PY}")
    for name, cmd in STAGES:
        if name not in args.stages:
            continue
        if name == "framecache" and (CACHE / "index.json").exists() and (CACHE / "frames_cam0_u8.npy").exists() and (CACHE / "frames_cam1_u8.npy").exists():
            log("===== STAGE framecache SKIP (cache already exists) =====")
            continue
        log(f"===== STAGE {name} =====")
        log("CMD: " + " ".join(cmd))
        t0 = time.time()
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        proc = subprocess.run(cmd, cwd=str(ROOT), env=env)
        dt = time.time() - t0
        if proc.returncode != 0:
            log(f"STAGE {name} FAILED returncode={proc.returncode} ({dt:.1f}s)")
            sys.exit(proc.returncode)
        log(f"STAGE {name} DONE ({dt:.1f}s)")
    log("v4 pipeline finished")


if __name__ == "__main__":
    main()
