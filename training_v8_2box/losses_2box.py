"""模型 1 双框损失（v8-2box）。

L = safety(SmoothL1)
  + 0.4 * threshold(soft BCE)
  + 0.15 * gate(soft gate BCE from predicted safety)
  + 1.0 * bbox_grasp(visibility-weighted SmoothL1 + GIoU)
  + 1.0 * bbox_place(visibility-weighted SmoothL1 + GIoU)
  + 0.5 * done(BCE)
"""
import torch
import torch.nn.functional as F

from losses.losses import giou_loss

GATE_THRESHOLD = 0.95


def _masked_mean(values, mask):
    denom = mask.sum().clamp(min=1.0)
    return (values * mask).sum() / denom


def _bbox_loss(pred, gt, valid, visible, beta=0.05, vis_min=0.2, vis_power=1.0):
    pred = pred.float(); gt = gt.float()
    valid = valid.float()
    if visible is None:
        visible = torch.ones_like(valid)
    visible = visible.float()
    vis = torch.clamp(visible, min=float(vis_min), max=1.0)
    w = valid * (vis ** float(vis_power))
    smooth = F.smooth_l1_loss(pred, gt, reduction="none", beta=float(beta)).mean(dim=-1)
    giou = giou_loss(pred, gt)
    return (w * (smooth + giou)).sum() / w.sum().clamp(min=1.0)


def model1_loss_2box(
    out, batch, weights,
    tau_thr=0.005, tau_gate=0.005, gate_target="soft",
    bbox_beta=0.05, bbox_vis_min=0.2, bbox_vis_power=1.0,
    done_label_smoothing=0.0,
):
    # 1) safety
    safety_gt = batch["safety"].float()
    safety_mask = batch["safety_mask"].float()
    m_s = safety_mask.unsqueeze(-1).expand_as(safety_gt)
    err_s = F.smooth_l1_loss(out["safety"].float(), safety_gt, reduction="none", beta=1.0)
    l_safety = _masked_mean(err_s, m_s)

    # 2) threshold soft BCE
    thr_soft = torch.sigmoid((GATE_THRESHOLD - safety_gt) / max(float(tau_thr), 1e-6))
    err_t = F.binary_cross_entropy_with_logits(out["threshold_logits"].float(), thr_soft, reduction="none")
    l_threshold = _masked_mean(err_t, m_s)

    # 3) gate soft BCE (aligned with deployment: predicted safety column means)
    valid = safety_mask
    cnt = valid.sum(dim=1).clamp(min=1.0)
    valid3 = valid.unsqueeze(-1)
    gt_col = (safety_gt * valid3).sum(dim=1) / cnt.unsqueeze(-1)
    gt_min = gt_col.min(dim=1).values
    if str(gate_target).lower() == "hard":
        gate_t = batch["gate_label"].float()
    else:
        gate_t = torch.sigmoid((GATE_THRESHOLD - gt_min) / max(float(tau_gate), 1e-6)).detach()
    pred_s = out["safety"].float()
    pred_col = (pred_s * valid3).sum(dim=1) / cnt.unsqueeze(-1)
    pred_min = pred_col.min(dim=1).values
    pred_gate_logit = (GATE_THRESHOLD - pred_min) / max(float(tau_gate), 1e-6)
    gate_mask = batch["gate_mask"].float() * (valid.sum(dim=1) > 0).float()
    err_g = F.binary_cross_entropy_with_logits(pred_gate_logit, gate_t, reduction="none")
    l_gate = _masked_mean(err_g, gate_mask)

    # 4) two bboxes
    l_bbox_grasp = _bbox_loss(out["bbox"], batch["bbox_grasp"], batch["bbox_grasp_valid"],
                              batch.get("bbox_grasp_visible"), bbox_beta, bbox_vis_min, bbox_vis_power)
    l_bbox_place = _bbox_loss(out["bbox_place"], batch["bbox_place"], batch["bbox_place_valid"],
                              batch.get("bbox_place_visible"), bbox_beta, bbox_vis_min, bbox_vis_power)

    # 5) done BCE
    done_gt = batch["done_now"].float()
    eps = float(done_label_smoothing)
    if eps > 0:
        done_gt = done_gt * (1.0 - eps) + 0.5 * eps
    l_done = F.binary_cross_entropy_with_logits(out["done_logit"].float(), done_gt, reduction="none").mean()

    total = (
        float(weights["safety"]) * l_safety
        + float(weights["threshold"]) * l_threshold
        + float(weights["gate"]) * l_gate
        + float(weights["bbox"]) * l_bbox_grasp
        + float(weights.get("bbox_place", weights["bbox"])) * l_bbox_place
        + float(weights["done"]) * l_done
    )
    return {
        "total": total,
        "safety": l_safety,
        "threshold": l_threshold,
        "gate": l_gate,
        "bbox": l_bbox_grasp,
        "bbox_place": l_bbox_place,
        "done": l_done,
    }
