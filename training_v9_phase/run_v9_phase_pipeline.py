"""v9 阶段拆分迁移训练串行流水线。

依次执行：
  1) Model1A 抓取阶段（15 epochs）
  2) Model1B 搬运放置阶段（15 epochs）
  3) 缓存 Model1A/B 阶段预测（train/val/test）
  4) 阶段感知 Model2 Stage B 迁移微调（15 epochs）
严格串行，避免 4GB GPU 同时训练多个模型。
用法：
  python -u training_v9_phase/run_v9_phase_pipeline.py
"""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V9 = ROOT / "training_v9_phase"
PY = sys.executable
CONFIGS = V9 / "configs"
LOGDIR = V9 / "logs"
LOGDIR.mkdir(parents=True, exist_ok=True)
PIPE_LOG = LOGDIR / "pipeline_v9_phase.log"

STAGES = [
    ("model1_grasp", [PY, str(V9 / "train_model1_phase.py"), "--phase", "grasp", "--config", str(CONFIGS / "model1_grasp.yaml")]),
    ("model1_place", [PY, str(V9 / "train_model1_phase.py"), "--phase", "place", "--config", str(CONFIGS / "model1_place.yaml")]),
    ("cache_preds", [PY, str(V9 / "cache_phase_preds.py"),
                     "--grasp-ckpt", str(V9 / "outputs/model1_grasp/best.pt"),
                     "--place-ckpt", str(V9 / "outputs/model1_place/best.pt"),
                     "--out-dir", str(V9 / "outputs/phase_preds")]),
    ("model2_stageb", [PY, str(V9 / "finetune_model2_phase.py"), "--config", str(CONFIGS / "model2_stageb_phase.yaml")]),
]


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(PIPE_LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main():
    log("v9 phase pipeline start")
    for name, cmd in STAGES:
        log(f"===== STAGE {name} =====")
        log("CMD: " + " ".join(cmd))
        t0 = time.time()
        env = dict(os.environ); env["PYTHONUNBUFFERED"] = "1"
        rc = subprocess.run(cmd, cwd=str(ROOT), env=env).returncode
        dt = time.time() - t0
        if rc != 0:
            log(f"STAGE {name} FAILED rc={rc} ({dt:.1f}s)")
            sys.exit(rc)
        log(f"STAGE {name} DONE ({dt:.1f}s)")
    log("v9 phase pipeline finished")


if __name__ == "__main__":
    main()
