"""v8 数据集（dataset_v8：1000 条 · 单固定相机 128×128 · L_MAX=160）训练流水线（严格串行：一个模型训练完成后才启动下一个）。
  - 模型 1 单视角 128×128（25 epochs） -> training_v8/outputs/model1/best.pt
  - 模型 2 Stage A（60 epochs）        -> training_v8/outputs/model2/stageA_best.pt
  - 模型 2 Stage B（60 epochs）        -> training_v8/outputs/model2_stageb/best_pred.pt（预测输入最优）
  - 模型 1 预测缓存                    -> training_v8/outputs/model1_preds/
用法:
  python training_v8/run_v8_pipeline.py
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V6 = ROOT / "training_v8"
PY = sys.executable
CONFIGS = V6 / "configs"
OUT = V6 / "outputs"
CACHE = V6 / "cache"
LOGDIR = V6 / "logs"
LOG = LOGDIR / "pipeline.log"

STAGES = [
    ("framecache", [PY, str(V6 / "build_frame_cache_v8.py"), "--data-dir", str(ROOT / "dataset_v8"), "--cache-dir", str(CACHE)]),
    ("model1", [PY, str(V6 / "train_model1_v8.py"), "--config", str(CONFIGS / "model1.yaml")]),
    ("model2", [PY, str(V6 / "train_model2_v8.py"), "--config", str(CONFIGS / "model2_stagea.yaml")]),
    ("cache_preds", [PY, str(V6 / "cache_model1_preds_v8.py"),
                     "--model1-ckpt", str(OUT / "model1/best.pt"), "--data-dir", str(ROOT / "dataset_v8"),
                     "--out-dir", str(OUT / "model1_preds"), "--splits", "train", "val", "test"]),
    ("stageb", [PY, str(V6 / "finetune_model2_v8.py"), "--config", str(CONFIGS / "model2_stageb.yaml")]),
    ("eval", [PY, str(V6 / "evaluate_v8.py"),
              "--model1-ckpt", str(OUT / "model1/best.pt"), "--model2-ckpt", str(OUT / "model2_stageb/best_pred.pt"),
              "--data-dir", str(ROOT / "dataset_v8"), "--pred-cache-dir", str(OUT / "model1_preds"),
              "--out-dir", str(OUT / "eval"), "--split", "test"]),
    ("plot", [PY, str(V6 / "plot_curves_v8.py")]),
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
    log(f"v8 pipeline start stages={args.stages} python={PY}")
    for name, cmd in STAGES:
        if name not in args.stages:
            continue
        if name == "framecache" and (CACHE / "index.json").exists() and (CACHE / "frames_cam0_u8.npy").exists():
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
    log("v8 pipeline finished")


if __name__ == "__main__":
    main()
