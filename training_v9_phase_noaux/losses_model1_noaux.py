"""模型 1（v9 阶段拆分 · 无 threshold / gate 辅助损失）新损失。

只保留三项：
  1) safety : mask 后 SmoothL1(beta=1) 回归未来 12 步 × 5 执行器安全序列
  2) bbox : bbox_visible 软加权 SmoothL1(beta) + GIoU（A=抓取物体框 / B=放置区框）
  3) done : BCE（A=grasp_done_now / B=task_done_now）

注意：去掉的是训练期的 threshold_loss 与 gate_aux_loss 两项辅助损失；
模型 1 的 safety 输出仍然保留，部署/前端门控规则仍按 safety 列均值 < 0.95 判断。
"""
import torch
import torch.nn.functional as F

from losses.losses import giou_loss


def _masked_mean(values, mask):
    denom = mask.sum().clamp(min=1.0)
    return (values * mask).sum() / denom


def model1_loss_noaux(
    out,
    batch,
    weights,
    bbox_beta=0.05,
    bbox_vis_min=0.2,
    bbox_vis_power=1.0,
    done_label_smoothing=0.0,
):
    # 1) safety regression
    safety_gt = batch["safety"].float()
    safety_mask = batch["safety_mask"].float()
    m_s = safety_mask.unsqueeze(-1).expand_as(safety_gt)
    err_s = F.smooth_l1_loss(out["safety"].float(), safety_gt, reduction="none", beta=1.0)
    l_safety = _masked_mean(err_s, m_s)

    # 2) bbox visibility-weighted SmoothL1 + GIoU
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

    # 3) done BCE
    done_gt = batch["done_now"].float()
    eps = float(done_label_smoothing)
    if eps > 0:
        done_gt = done_gt * (1.0 - eps) + 0.5 * eps
    l_done = F.binary_cross_entropy_with_logits(
        out["done_logit"].float(), done_gt, reduction="none"
    ).mean()

    total = (
        float(weights["safety"]) * l_safety
        + float(weights["bbox"]) * l_bbox
        + float(weights["done"]) * l_done
    )
    return {
        "total": total,
        "safety": l_safety,
        "bbox": l_bbox,
        "done": l_done,
    }
