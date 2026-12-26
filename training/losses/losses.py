"""掩码监督损失：模型 1 / 模型 2。"""
import torch
import torch.nn.functional as F


def _masked_mean(values, mask):
    denom = mask.sum().clamp(min=1.0)
    return (values * mask).sum() / denom


def giou_loss(pred, target):
    """pred / target: [B,4] xyxy 归一化坐标；返回每样本 1 - GIoU。"""
    p_x1, p_y1, p_x2, p_y2 = pred.unbind(-1)
    t_x1, t_y1, t_x2, t_y2 = target.unbind(-1)
    # 保证 x2>x1 / y2>y1
    p_x1, p_x2 = torch.min(p_x1, p_x2), torch.max(p_x1, p_x2)
    p_y1, p_y2 = torch.min(p_y1, p_y2), torch.max(p_y1, p_y2)
    t_x1, t_x2 = torch.min(t_x1, t_x2), torch.max(t_x1, t_x2)
    t_y1, t_y2 = torch.min(t_y1, t_y2), torch.max(t_y1, t_y2)

    inter_x1 = torch.max(p_x1, t_x1)
    inter_y1 = torch.max(p_y1, t_y1)
    inter_x2 = torch.min(p_x2, t_x2)
    inter_y2 = torch.min(p_y2, t_y2)
    inter = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)

    area_p = (p_x2 - p_x1).clamp(min=0) * (p_y2 - p_y1).clamp(min=0)
    area_t = (t_x2 - t_x1).clamp(min=0) * (t_y2 - t_y1).clamp(min=0)
    union = area_p + area_t - inter + 1e-7
    iou = inter / union

    c_x1 = torch.min(p_x1, t_x1)
    c_y1 = torch.min(p_y1, t_y1)
    c_x2 = torch.max(p_x2, t_x2)
    c_y2 = torch.max(p_y2, t_y2)
    area_c = (c_x2 - c_x1).clamp(min=0) * (c_y2 - c_y1).clamp(min=0) + 1e-7
    giou = iou - (area_c - union) / area_c
    return 1.0 - giou


def model1_loss(out, batch, weights=None):
    w = {
        "safety": 1.0, "threshold": 0.5, "gate_aux": 0.3,
        "bbox": 1.0, "done": 0.5,
    }
    if weights:
        w.update(weights)

    safety_gt = batch["safety"]
    safety_mask = batch["safety_mask"].unsqueeze(-1)  # [B,12,1]
    err_s = F.smooth_l1_loss(out["safety"], safety_gt, reduction="none", beta=1.0)
    m_s = safety_mask.expand_as(err_s)
    l_safety = _masked_mean(err_s, m_s)

    thr_target = (safety_gt < 0.95).float()
    err_t = F.binary_cross_entropy_with_logits(
        out["threshold_logits"], thr_target, reduction="none"
    )
    l_threshold = _masked_mean(err_t, m_s)

    gate_mask = batch["gate_mask"]
    err_g = F.binary_cross_entropy_with_logits(
        out["gate_logit"], batch["gate_label"], reduction="none"
    )
    l_gate = _masked_mean(err_g, gate_mask)

    bbox_gt = batch["bbox"]
    bbox_valid = batch["bbox_valid"]
    l1 = F.l1_loss(out["bbox"], bbox_gt, reduction="none").mean(dim=-1)
    giou = giou_loss(out["bbox"], bbox_gt)
    l_bbox = _masked_mean(l1 + giou, bbox_valid)

    l_done = F.binary_cross_entropy_with_logits(out["done_logit"], batch["done_now"]).mean()

    total = (
        w["safety"] * l_safety + w["threshold"] * l_threshold +
        w["gate_aux"] * l_gate + w["bbox"] * l_bbox + w["done"] * l_done
    )
    return {
        "total": total,
        "safety": l_safety.detach(),
        "threshold": l_threshold.detach(),
        "gate_aux": l_gate.detach(),
        "bbox": l_bbox.detach(),
        "done": l_done.detach(),
    }


def model2_loss(out, batch, action_mean, action_std, weights=None, class_weights=None):
    w = {
        "dq": 1.0, "mode": 1.0, "gap": 0.8, "force": 0.5,
        "label_smoothing": 0.02, "force_scale": 4.0, "force_weight_nonforce": 0.2,
    }
    if weights:
        w.update(weights)

    device = out["dq"].device
    mean = action_mean.to(device)
    std = action_std.to(device)
    target = batch["action_target"]       # [B,12,9] raw
    mask = batch["action_target_mask"]    # [B,12]
    mask_el = mask.unsqueeze(-1)          # [B,12,1]

    # Δq 标准化空间
    dq_gt = (target[..., 0:4] - mean[0:4]) / std[0:4]
    err_dq = F.smooth_l1_loss(out["dq"], dq_gt, reduction="none", beta=1.0)
    err_dq = err_dq.mean(dim=-1)  # [B,12]
    l_dq = _masked_mean(err_dq, mask)

    # gripper mode CE
    mode_gt = target[..., 4:7].argmax(dim=-1)  # [B,12]
    cw = class_weights.to(device=device, dtype=out["mode_logits"].dtype) if class_weights is not None else None
    ce = F.cross_entropy(
        out["mode_logits"].reshape(-1, 3),
        mode_gt.reshape(-1),
        weight=cw,
        reduction="none",
        label_smoothing=float(w["label_smoothing"]),
    ).reshape_as(mask)
    l_mode = _masked_mean(ce, mask)

    # Δgap 标准化空间
    gap_gt = (target[..., 7:8] - mean[7]) / std[7]
    err_gap = F.smooth_l1_loss(out["dgap"], gap_gt, reduction="none", beta=1.0).squeeze(-1)
    l_gap = _masked_mean(err_gap, mask)

    # F_target：Softplus 输出 N，与原始目标力比较（按 force_scale 缩放）
    f_gt = target[..., 8:9]
    f_scale = float(w["force_scale"])
    err_f = F.smooth_l1_loss(out["force"] / f_scale, f_gt / f_scale, reduction="none", beta=1.0).squeeze(-1)
    w_force = torch.where(mode_gt == 2, torch.ones_like(mask), torch.full_like(mask, float(w["force_weight_nonforce"])))
    l_force = _masked_mean(err_f, mask * w_force)

    total = w["dq"] * l_dq + w["mode"] * l_mode + w["gap"] * l_gap + w["force"] * l_force
    return {
        "total": total,
        "dq": l_dq.detach(),
        "mode": l_mode.detach(),
        "gap": l_gap.detach(),
        "force": l_force.detach(),
    }
