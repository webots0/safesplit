"""汇总 training_v6 各阶段 best epoch / 指标与 test 评估结果（用于文档与核对）。"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "training_v6" / "outputs"


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def main():
    for name, path in [
        ("model1", OUT / "model1" / "summary.json"),
        ("model2_stageA", OUT / "model2" / "summary.json"),
        ("model2_stageB", OUT / "model2_stageb" / "summary.json"),
    ]:
        if path.exists():
            s = load(path)
            print(f"== {name} ==")
            print("  best_epoch:", s.get("best_epoch"), "best_val_loss:", s.get("best_val_loss", s.get("best_score")))
            m = s.get("best_metrics") or {}
            if m:
                print("  best_metrics:", {k: (round(v, 5) if isinstance(v, float) else v) for k, v in m.items()})
        else:
            print(f"== {name}: missing {path}")
    for rep in [OUT / "eval" / "report_test.json"]:
        if rep.exists():
            r = load(rep)
            print("== test report ==")
            print("  model1:", {k: (round(v, 5) if isinstance(v, float) else v) for k, v in r["model1"]["metrics"].items()})
            print("  model2_gt:", {k: (round(v, 5) if isinstance(v, float) else v) for k, v in r["model2_gt_input"]["metrics"].items()})
            print("  model2_pred:", {k: (round(v, 5) if isinstance(v, float) else v) for k, v in r["model2_pred_input"]["metrics"].items()})
        else:
            print("missing", rep)


if __name__ == "__main__":
    main()
