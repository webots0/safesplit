"""绘制模型 1 / 模型 2 的训练 loss 与验证指标曲线。
用法: python training/tools/plot_curves_v3.py
输出:
  training/outputs_v3/model1/model1_*.png
  training/outputs_v3/model2/model2_stageA_*.png
  training/outputs_v3/model2_stageb/model2_stageB_*.png
"""
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "training" / "outputs_v3"

# 中文字体
for fp in ["C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf"]:
    if Path(fp).exists():
        font_manager.fontManager.addfont(fp)
        break
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def cols(rows, key):
    return [r["epoch"] for r in rows], [r.get(key, float("nan")) for r in rows]


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


def plot_total_loss(rows, out_dir, prefix, title, best_epoch=None, best_label=""):
    ep, tr = cols(rows, "train_loss")
    _, va = cols(rows, "val_loss")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(ep, tr, "-o", ms=3, lw=1.8, color="#2563eb", label="Train loss（训练集总损失）")
    ax.plot(ep, va, "-o", ms=3, lw=1.8, color="#ea580c", label="Val loss（验证集总损失）")
    if best_epoch:
        ax.axvline(best_epoch, color="#16a34a", ls="--", lw=1.3, alpha=0.9,
                   label=f"Best checkpoint epoch={best_epoch}{best_label}")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Epoch（训练轮次）")
    ax.set_ylabel("Loss（损失值，越低表示监督误差越小）")
    ax.legend(fontsize=9)
    save(fig, out_dir / f"{prefix}_loss_total.png")


def plot_components(rows, out_dir, prefix, specs, suptitle, filename):
    """specs: [(key, subplot_title, color)]"""
    n = len(specs)
    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.0 * ncols, 3.6 * nrows))
    axes = [axes] if n == 1 else list(axes.ravel())
    ep = [r["epoch"] for r in rows]
    for i, (key, sub_title, color) in enumerate(specs):
        ax = axes[i]
        ax.plot(ep, [r.get(key, float("nan")) for r in rows], "-o", ms=2.5, lw=1.7, color=color)
        ax.set_title(sub_title, fontsize=10)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
    for j in range(n, len(axes)):
        axes[j].axis("off")
    fig.suptitle(suptitle, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save(fig, out_dir / filename)


def plot_metric_panel(rows, out_dir, prefix, panels, suptitle, filename):
    """panels: [(title, [(key, label, color, ylabel)])]"""
    n = len(panels)
    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.0 * ncols, 3.6 * nrows))
    if n == 1:
        axes = [axes]
    else:
        axes = list(axes.ravel())
    ep = [r["epoch"] for r in rows]
    for i, (sub_title, series) in enumerate(panels):
        ax = axes[i]
        for key, label, color, ylabel in series:
            ax.plot(ep, [r.get(key, float("nan")) for r in rows], "-o", ms=2.5, lw=1.7, color=color, label=label)
        ax.set_title(sub_title, fontsize=10)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(series[0][3] if len(series) == 1 else "指标值")
        ax.legend(fontsize=8)
    for j in range(n, len(axes)):
        axes[j].axis("off")
    fig.suptitle(suptitle, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save(fig, out_dir / filename)


def plot_lr(rows, out_dir, prefix, title):
    ep = [r["epoch"] for r in rows]
    lr = [r.get("lr", 0.0) for r in rows]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(ep, lr, "-o", ms=2.5, lw=1.8, color="#7c3aed")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Epoch（训练轮次）")
    ax.set_ylabel("Learning Rate（学习率）")
    save(fig, out_dir / f"{prefix}_lr_schedule.png")


# ============================================================
# 模型 1
# ============================================================
def plot_model1():
    out_dir = OUT / "model1"
    rows = load_jsonl(out_dir / "train_log.jsonl")
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    best_ep = summary.get("best_epoch")

    plot_total_loss(
        rows, out_dir, "model1",
        "模型 1 总损失曲线（Train vs Val）— 综合监督误差：安全系数回归 + 0.95阈值/门控辅助分类 + 2D框回归 + 完成标签",
        best_epoch=best_ep, best_label="（门控分数最优）",
    )
    plot_components(
        rows, out_dir, "model1",
        [
            ("val_safety_loss", "Val · 安全系数回归损失\n（预测 safety 与标签 [12,5] 的 SmoothL1 误差，越小越准）", "#2563eb"),
            ("val_threshold_loss", "Val · 0.95 阈值辅助损失\n（逐格预测 S<0.95 的 BCE，帮助学准门控边界）", "#0891b2"),
            ("val_gate_aux_loss", "Val · 门控辅助损失\n（预测任一执行器列均值<0.95 的 BCE，越小门控判断越准）", "#7c3aed"),
            ("val_bbox_loss", "Val · 2D 目标框损失\n（L1 + (1-GIoU)，越小目标框定位越准）", "#ea580c"),
            ("val_done_loss", "Val · 完成概率损失\n（done_now 的 BCE，越小完成判断越准）", "#16a34a"),
        ],
        "模型 1 各分量验证损失曲线（验证集）— 每条曲线对应一个监督头，标题说明其含义",
        "model1_loss_components_val.png",
    )
    plot_components(
        rows, out_dir, "model1",
        [
            ("train_safety_loss", "Train · 安全系数回归损失\n（预测 safety 与标签 [12,5] 的 SmoothL1）", "#2563eb"),
            ("train_bbox_loss", "Train · 2D 目标框损失\n（L1 + (1-GIoU)）", "#ea580c"),
            ("train_done_loss", "Train · 完成概率损失\n（done_now 的 BCE）", "#16a34a"),
        ],
        "模型 1 各分量训练损失曲线（训练集）— 记录到的三个监督头损失随 epoch 变化（threshold/gate_aux 仅记录验证集）",
        "model1_loss_components_train.png",
    )
    plot_metric_panel(
        rows, out_dir, "model1",
        [
            ("安全系数误差（越小越好）", [
                ("safety_mae", "safety MAE", "#2563eb", "误差"),
                ("safety_rmse", "safety RMSE", "#0891b2", "误差"),
            ]),
            ("门控精确率 / 召回率 / F1（越高越好）", [
                ("gate_precision", "Precision（预测调用中真需调用比例）", "#2563eb", "比例"),
                ("gate_recall", "Recall（真需调用中被识别比例）", "#16a34a", "比例"),
                ("gate_f1", "F1", "#7c3aed", "比例"),
            ]),
            ("门控错误率（越低越好）", [
                ("false_safe_rate", "假安全率（应调用却预测保持）", "#dc2626", "比例"),
                ("false_call_rate", "误调用率（不需调用却预测调用）", "#f59e0b", "比例"),
            ]),
            ("2D 目标框（mIoU 越高越好 / 中心误差越低越好）", [
                ("bbox_miou", "bbox mIoU", "#ea580c", "指标值"),
                ("bbox_center_err_px", "中心误差 (px)", "#64748b", "像素"),
            ]),
            ("任务完成概率头（越高越好）", [
                ("done_f1", "done F1", "#16a34a", "指标值"),
                ("done_auc", "done AUC", "#0891b2", "指标值"),
                ("done_precision", "done Precision", "#7c3aed", "指标值"),
                ("done_recall", "done Recall", "#2563eb", "指标值"),
            ]),
            ("安全系数/门控 训练目标分数", [
                ("score", "score = gate_F1 − false_safe_rate", "#7c3aed", "分数"),
            ]),
        ],
        "模型 1 验证指标曲线 — 安全系数误差、门控指标、假安全率、2D框、完成标签与选模分数",
        "model1_metrics.png",
    )
    plot_lr(rows, out_dir, "model1", "模型 1 学习率调度曲线 — Warmup + Cosine 衰减（随训练 epoch 变化）")


# ============================================================
# 模型 2（Stage A / Stage B）
# ============================================================
def plot_model2_stage(out_dir, prefix, stage_title, best_epoch=None):
    rows = load_jsonl(out_dir / "train_log.jsonl")
    plot_total_loss(
        rows, out_dir, prefix,
        f"{stage_title} 总损失曲线（Train vs Val）— 动作块综合监督误差：Δq回归 + 夹爪模式CE + Δgap回归 + F_target回归",
        best_epoch=best_epoch, best_label="（val_loss 最优）",
    )
    plot_components(
        rows, out_dir, prefix,
        [
            ("val_dq_loss", "Val · Δq 回归损失\n（4 关节增量标准化空间 SmoothL1，越小关节动作越准）", "#2563eb"),
            ("val_mode_loss", "Val · 夹爪模式分类损失\n（open/close/force 三分类交叉熵，越小模式切换越准）", "#7c3aed"),
            ("val_gap_loss", "Val · Δgap 回归损失\n（夹爪开口增量平滑 L1，越小开口控制越准）", "#0891b2"),
            ("val_force_loss", "Val · F_target 回归损失\n（目标夹持力回归误差，越小力控目标越准）", "#ea580c"),
        ],
        f"{stage_title} 各分量验证损失曲线 — 每条曲线对应一个动作输出头，标题说明其含义",
        f"{prefix}_loss_components.png",
    )
    plot_metric_panel(
        rows, out_dir, prefix,
        [
            ("关节增量 Δq 误差（rad，越低越好）", [
                ("dq_mae_j1", "J1", "#2563eb", "MAE (rad)"),
                ("dq_mae_j2", "J2", "#16a34a", "MAE (rad)"),
                ("dq_mae_j3", "J3", "#ea580c", "MAE (rad)"),
                ("dq_mae_j4", "J4", "#7c3aed", "MAE (rad)"),
                ("dq_mae_rad", "整体平均", "#0f172a", "MAE (rad)"),
            ]),
            ("夹爪模式分类指标（越高越好）", [
                ("mode_acc", "mode Accuracy", "#2563eb", "准确率"),
                ("mode_macro_f1", "mode macro-F1", "#7c3aed", "F1"),
            ]),
            ("夹爪开口 Δgap 误差（m，越低越好）", [
                ("dgap_mae_m", "Δgap MAE", "#0891b2", "MAE (m)"),
            ]),
            ("目标夹持力 F_target 误差（N，越低越好）", [
                ("force_mae_N", "F_target MAE", "#ea580c", "MAE (N)"),
            ]),
            ("未来 12 步动作块误差（rad，越低越好）", [
                ("chunk_ade_rad", "Chunk ADE（平均位移误差）", "#2563eb", "ADE (rad)"),
                ("chunk_fde_rad", "Chunk FDE（末步位移误差）", "#dc2626", "FDE (rad)"),
            ]),
            ("关节增量 Δq 整体误差（rad，越低越好）", [
                ("dq_mae_rad", "Δq 总体 MAE", "#0f172a", "MAE (rad)"),
            ]),
        ],
        f"{stage_title} 验证指标曲线 — 各关节 Δq 误差、夹爪模式准确率/F1、Δgap 与 F_target 误差、动作块 ADE/FDE",
        f"{prefix}_metrics.png",
    )
    plot_lr(rows, out_dir, prefix, f"{stage_title} 学习率调度曲线 — Warmup + Cosine 衰减（随训练 epoch 变化）")


def main():
    plot_model1()
    sA = json.loads((OUT / "model2" / "summary.json").read_text(encoding="utf-8"))
    plot_model2_stage(OUT / "model2", "model2_stageA", "模型 2 Stage A（真值 safety/bbox 输入）", sA.get("best_epoch"))
    sB_path = OUT / "model2_stageb" / "summary.json"
    if sB_path.exists():
        sB = json.loads(sB_path.read_text(encoding="utf-8"))
        plot_model2_stage(OUT / "model2_stageb", "model2_stageB", "模型 2 Stage B（模型 1 预测输入混合微调）", sB.get("best_epoch"))
        # 同步一份 Stage B 曲线到模型 2 对应文件夹，方便集中查看
        stageb_dir = OUT / "model2_stageb"
        for p in stageb_dir.glob("model2_stageB_*.png"):
            shutil.copy2(p, OUT / "model2" / p.name)
        # Stage A vs Stage B 验证损失对比（同一验证集 GT 输入）
        rowsA = load_jsonl(OUT / "model2" / "train_log.jsonl")
        rowsB = load_jsonl(stageb_dir / "train_log.jsonl")
        fig, ax = plt.subplots(figsize=(9, 4.6))
        ax.plot([r["epoch"] for r in rowsA], [r["val_loss"] for r in rowsA], "-o", ms=2.5, lw=1.7, color="#2563eb",
                label="Stage A Val loss（真值 safety/bbox 训练，验证用 GT 输入）")
        ax.plot([r["epoch"] for r in rowsB], [r["val_loss"] for r in rowsB], "-o", ms=3, lw=1.8, color="#16a34a",
                label="Stage B Val loss（Stage A 初始化 + 模型1预测混合微调）")
        ax.set_title("模型 2 Stage A vs Stage B 总体验证损失对比 — 验证集均为 GT safety/bbox 输入，越小表示动作块监督误差越低",
                     fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Epoch（各自训练轮次，Stage B 从 Stage A 权重继续）")
        ax.set_ylabel("Val loss（验证集总损失）")
        ax.legend(fontsize=9)
        save(fig, OUT / "model2" / "model2_stageA_vs_stageB_val_loss.png")
    print("ALL CURVES DONE")


if __name__ == "__main__":
    main()
