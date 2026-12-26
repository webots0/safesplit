"""v3 数据集（dataset_v3：2000 条 · 10 个机械臂初始状态分区）训练流水线。

不修改旧训练脚本和旧输出目录（training/outputs/、training/outputs_v2/），
所有新产物写入 training/outputs_v3/，帧缓存写入 training/cache_v3/。
复用现有模型结构：
  train_model1_v3.py / train_model2_v3.py / cache_model1_preds_v3.py /
  finetune_model2_v3.py / evaluate_v3.py

用法（在项目根目录运行）:
  python training/train/run_v3_pipeline.py
  python training/train/run_v3_pipeline.py --stages model1 model2
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
CONFIGS = ROOT / "training" / "configs_v3"
OUT = ROOT / "training" / "outputs_v3"
CACHE = ROOT / "training" / "cache_v3"
LOG = OUT / "pipeline.log"

STAGES = [
    ("framecache", [
        PY, str(ROOT / "training/tools/build_frame_cache_v3.py"),
        "--data-dir", str(ROOT / "dataset_v3"),
        "--cache-dir", str(CACHE),
    ]),
    ("model1", [
        PY, str(ROOT / "training/train/train_model1_v3.py"),
        "--config", str(CONFIGS / "model1.yaml"),
    ]),
    ("model2", [
        PY, str(ROOT / "training/train/train_model2_v3.py"),
        "--config", str(CONFIGS / "model2.yaml"),
    ]),
    ("cache", [
        PY, str(ROOT / "training/train/cache_model1_preds_v3.py"),
        "--model1-ckpt", str(OUT / "model1/best.pt"),
        "--data-dir", str(ROOT / "dataset_v3"),
        "--out-dir", str(OUT / "model1_preds"),
        "--splits", "train", "val", "test",
    ]),
    ("stageb", [
        PY, str(ROOT / "training/train/finetune_model2_v3.py"),
        "--config", str(CONFIGS / "model2_stageb.yaml"),
    ]),
    ("eval", [
        PY, str(ROOT / "training/train/evaluate_v3.py"),
        "--model1-ckpt", str(OUT / "model1/best.pt"),
        "--model2-ckpt", str(OUT / "model2_stageb/best.pt"),
        "--data-dir", str(ROOT / "dataset_v3"),
        "--pred-cache-dir", str(OUT / "model1_preds"),
        "--out-dir", str(OUT / "eval"),
        "--split", "test",
    ]),
    ("plot", [
        PY, str(ROOT / "training/tools/plot_curves_v3.py"),
    ]),
]


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="+",
                    default=["framecache", "model1", "model2", "cache", "stageb", "eval", "plot"],
                    choices=[s[0] for s in STAGES])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    log(f"v3 pipeline start stages={args.stages} python={PY}")
    for name, cmd in STAGES:
        if name not in args.stages:
            continue
        if name == "framecache" and (CACHE / "index.json").exists() and (CACHE / "frames_u8.npy").exists():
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
    log("v3 pipeline finished")


if __name__ == "__main__":
    main()
