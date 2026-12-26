"""v2 数据集（dataset_v2：扩大工作范围 + 桌面物体随机摆放）训练流水线。

不修改旧训练脚本和旧输出目录（training/outputs/），所有新产物写入 training/outputs_v2/。
复用现有实现：
  train_model1.py / train_model2.py / cache_model1_preds.py / finetune_model2.py / evaluate.py

用法（在项目根目录运行）:
  python training/train/run_v2_pipeline.py
  python training/train/run_v2_pipeline.py --stages model1 model2
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
CONFIGS = ROOT / "training" / "configs_v2"
OUT = ROOT / "training" / "outputs_v2"
LOG = OUT / "pipeline.log"

STAGES = [
    ("model1", [
        PY, str(ROOT / "training/train/train_model1.py"),
        "--config", str(CONFIGS / "model1.yaml"),
    ]),
    ("model2", [
        PY, str(ROOT / "training/train/train_model2.py"),
        "--config", str(CONFIGS / "model2.yaml"),
    ]),
    ("cache", [
        PY, str(ROOT / "training/train/cache_model1_preds.py"),
        "--model1-ckpt", str(OUT / "model1/best.pt"),
        "--data-dir", str(ROOT / "dataset_v2"),
        "--out-dir", str(OUT / "model1_preds"),
        "--splits", "train", "val", "test",
    ]),
    ("stageb", [
        PY, str(ROOT / "training/train/finetune_model2.py"),
        "--config", str(CONFIGS / "model2_stageb.yaml"),
    ]),
    ("eval", [
        PY, str(ROOT / "training/train/evaluate.py"),
        "--model1-ckpt", str(OUT / "model1/best.pt"),
        "--model2-ckpt", str(OUT / "model2_stageb/best.pt"),
        "--data-dir", str(ROOT / "dataset_v2"),
        "--pred-cache-dir", str(OUT / "model1_preds"),
        "--out-dir", str(OUT / "eval"),
        "--split", "test",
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
    ap.add_argument("--stages", nargs="+", default=["model1", "model2", "cache", "stageb", "eval"],
                    choices=[s[0] for s in STAGES])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    log(f"v2 pipeline start stages={args.stages} python={PY}")
    for name, cmd in STAGES:
        if name not in args.stages:
            continue
        log(f"===== STAGE {name} =====")
        log("CMD: " + " ".join(cmd))
        t0 = time.time()
        proc = subprocess.run(cmd, cwd=str(ROOT))
        dt = time.time() - t0
        if proc.returncode != 0:
            log(f"STAGE {name} FAILED returncode={proc.returncode} ({dt:.1f}s)")
            sys.exit(proc.returncode)
        log(f"STAGE {name} DONE ({dt:.1f}s)")
    log("v2 pipeline finished")


if __name__ == "__main__":
    main()
