"""模型 1 新损失（v8-ft500 推荐设计）。

组成（权重详见 configs/model1_ft500.yaml）：
  1) safety : mask 后 SmoothL1(beta=1) 回归未来 12 步 × 5 执行器安全序列
  2) threshold : 软阈值标签 BCE，标签 sigmoid((0.95 - safety_gt) / tau_thr)，正类=不安全(<0.95)
  3) gate : 与部署门控规则对齐的软门控 BCE；预测与真值都从 safety 的列均值 min 构造 margin
  4) bbox : bbox_visible 软加权 SmoothL1(beta) + GIoU
  5) done : BCE（可选 label smoothing）

与旧 losses.model1_loss 的区别：
  - threshold 不再使用硬 0/1 标签，避免 0.95 边界跳变导致后期 BCE 反弹；
  - gate 不再依赖独立 gate_head 的硬标签 BCE，而是直接由预测 safety 的最小列均值构造可微门控 logit；
  - bbox 用 bbox_visible 软加权 + SmoothL1，降低低可见度/遮挡框噪声主导；
  - 总权重可按轮次调度（由训练脚本传入 weights）。
"""
import torch
import torch.nn.functional as F

from losses.losses import giou_loss

GATE_THRESHOLD = 0.95


def _masked_mean(values, mask):
    denom = mask.sum().clamp(min=1.0)
    return (values * mask).sum() / denom


def model1_loss_ft(
    out,
    batch,
    weights,
    tau_thr=0.005,
    tau_gate=0.005,
    gate_target="soft",
    bbox_beta=0.05,
    bbox_vis_min=0.2,
    bbox_vis_power=1.0,
    done_label_smoothing=0.0,
):
    # ---------- 1) safety regression ----------
    safety_gt = batch["safety"].float()                      # [B,12,5]
    safety_mask = batch["safety_mask"].float()               # [B,12]
    m_s = safety_mask.unsqueeze(-1).expand_as(safety_gt)     # [B,12,5]
    err_s = F.smooth_l1_loss(out["safety"].float(), safety_gt, reduction="none", beta=1.0)
    l_safety = _masked_mean(err_s, m_s)

    # ---------- 2) threshold soft-label BCE ----------
    # 正类 = safety < 0.95（不安全）；s=0.95 时软标签=0.5，越低于 0.95 越接近 1
    thr_soft = torch.sigmoid((GATE_THRESHOLD - safety_gt) / max(float(tau_thr), 1e-6))
    err_t = F.binary_cross_entropy_with_logits(
        out["threshold_logits"].float(), thr_soft, reduction="none"
    )
    l_threshold = _masked_mean(err_t, m_s)

    # ---------- 3) gate loss aligned with deployment rule ----------
    valid = batch["safety_mask"].float()                     # [B,12]
    cnt = valid.sum(dim=1).clamp(min=1.0)                    # [B]
    valid3 = valid.unsqueeze(-1)                             # [B,12,1]
    # GT: 每个执行器未来 12 步有效均值的最小值
    gt_col_mean = (safety_gt * valid3).sum(dim=1) / cnt.unsqueeze(-1)   # [B,5]
    gt_min_mean = gt_col_mean.min(dim=1).values                          # [B]
    if str(gate_target).lower() == "hard":
        gate_t = batch["gate_label"].float()
    else:
        gate_t = torch.sigmoid(
            (GATE_THRESHOLD - gt_min_mean) / max(float(tau_gate), 1e-6)
        ).detach()
    # Pred: 直接从预测 safety 的列均值 min 构造门控 logit
    pred_s = out["safety"].float()
    pred_col_mean = (pred_s * valid3).sum(dim=1) / cnt.unsqueeze(-1)    # [B,5]
    pred_min_mean = pred_col_mean.min(dim=1).values                      # [B]
    pred_gate_logit = (GATE_THRESHOLD - pred_min_mean) / max(float(tau_gate), 1e-6)
    gate_mask = batch["gate_mask"].float() * (valid.sum(dim=1) > 0).float()
    err_g = F.binary_cross_entropy_with_logits(pred_gate_logit, gate_t, reduction="none")
    l_gate = _masked_mean(err_g, gate_mask)

    # ---------- 4) bbox visibility-weighted SmoothL1 + GIoU ----------
    bbox_gt = batch["bbox"].float()
    bbox_valid = batch["bbox_valid"].float()
    vis = batch.get("bbox_visible")
    if vis is None:
        vis = torch.ones_like(bbox_valid)
    vis = vis.float().clamp(min=float(bbox_vis_min), max=1.0)
    w_b = bbox_valid * (vis ** float(bbox_vis_power))
    l_smooth = F.smooth_l1_loss(
        out["bbox"].float(), bbox_gt, reduction="none", beta=float(bbox_beta)
    ).mean(dim=-1)
    l_giou = giou_loss(out["bbox"].float(), bbox_gt)
    l_bbox = (w_b * (l_smooth + l_giou)).sum() / w_b.sum().clamp(min=1.0)

    # ---------- 5) done BCE ----------
    done_gt = batch["done_now"].float()
    eps = float(done_label_smoothing)
    if eps > 0:
        done_gt = done_gt * (1.0 - eps) + 0.5 * eps
    l_done = F.binary_cross_entropy_with_logits(
        out["done_logit"].float(), done_gt, reduction="none"
    ).mean()

    total = (
        float(weights["safety"]) * l_safety
        + float(weights["threshold"]) * l_threshold
        + float(weights["gate"]) * l_gate
        + float(weights["bbox"]) * l_bbox
        + float(weights["done"]) * l_done
    )
    return {
        "total": total,
        "safety": l_safety,
        "threshold": l_threshold,
        "gate": l_gate,
        "bbox": l_bbox,
        "done": l_done,
    }
