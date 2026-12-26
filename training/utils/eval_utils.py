"""模型 1 / 模型 2 验证与测试评估函数。"""
import numpy as np
import torch

from losses.losses import model1_loss, model2_loss
from losses.metrics import (
    compute_bbox_metrics,
    compute_done_metrics,
    compute_gate_metrics,
    compute_model2_metrics,
    compute_safety_metrics,
)
from utils.train_utils import move_batch


@torch.no_grad()
def evaluate_model1(model, loader, device, loss_weights=None, amp=False):
    model.eval()
    total_loss_sum = 0.0
    total_n = 0
    comp_sums = {}
    preds_safety, gts_safety, masks = [], [], []
    preds_bbox, gts_bbox, bbox_valids = [], [], []
    done_logits, done_labels = [], []
    gate_labels, gate_masks = [], []

    for batch in loader:
        batch = move_batch(batch, device)
        B = batch["video"].size(0)
        with torch.cuda.amp.autocast(enabled=amp and device.type == "cuda"):
            out = model(
                batch["video"], batch["instruction_id"],
                batch["action_hist"], batch["hist_mask"],
            )
        losses = model1_loss(out, batch, weights=loss_weights)
        total_loss_sum += float(losses["total"].item()) * B
        total_n += B
        for k, v in losses.items():
            if k == "total":
                continue
            comp_sums[k] = comp_sums.get(k, 0.0) + float(v.item()) * B

        preds_safety.append(out["safety"].detach().float().cpu().numpy())
        gts_safety.append(batch["safety"].detach().cpu().numpy())
        masks.append(batch["safety_mask"].detach().cpu().numpy())
        preds_bbox.append(out["bbox"].detach().float().cpu().numpy())
        gts_bbox.append(batch["bbox"].detach().cpu().numpy())
        bbox_valids.append(batch["bbox_valid"].detach().cpu().numpy())
        done_logits.append(out["done_logit"].detach().float().cpu().numpy())
        done_labels.append(batch["done_now"].detach().cpu().numpy())
        gate_labels.append(batch["gate_label"].detach().cpu().numpy())
        gate_masks.append(batch["gate_mask"].detach().cpu().numpy())

    preds_safety = np.concatenate(preds_safety, axis=0)
    gts_safety = np.concatenate(gts_safety, axis=0)
    masks = np.concatenate(masks, axis=0)
    preds_bbox = np.concatenate(preds_bbox, axis=0)
    gts_bbox = np.concatenate(gts_bbox, axis=0)
    bbox_valids = np.concatenate(bbox_valids, axis=0)
    done_logits = np.concatenate(done_logits, axis=0)
    done_labels = np.concatenate(done_labels, axis=0)
    gate_labels = np.concatenate(gate_labels, axis=0)
    gate_masks = np.concatenate(gate_masks, axis=0)

    metrics = {
        "val_loss": total_loss_sum / max(1, total_n),
        "val_safety_loss": comp_sums.get("safety", 0.0) / max(1, total_n),
        "val_threshold_loss": comp_sums.get("threshold", 0.0) / max(1, total_n),
        "val_gate_aux_loss": comp_sums.get("gate_aux", 0.0) / max(1, total_n),
        "val_bbox_loss": comp_sums.get("bbox", 0.0) / max(1, total_n),
        "val_done_loss": comp_sums.get("done", 0.0) / max(1, total_n),
    }
    metrics.update(compute_safety_metrics(preds_safety, gts_safety, masks))
    metrics.update(compute_gate_metrics(preds_safety, masks, gate_labels, gate_masks, threshold=0.95))
    metrics.update(compute_bbox_metrics(preds_bbox, gts_bbox, bbox_valids))
    metrics.update(compute_done_metrics(done_logits, done_labels))
    return metrics


@torch.no_grad()
def evaluate_model2(model, loader, device, action_mean, action_std,
                    loss_weights=None, class_weights=None, amp=False):
    model.eval()
    total_loss_sum = 0.0
    total_n = 0
    comp_sums = {}
    dq_preds, dgap_preds, mode_logits, force_preds = [], [], [], []
    targets, masks = [], []

    am = torch.as_tensor(action_mean, dtype=torch.float32, device=device)
    asd = torch.as_tensor(action_std, dtype=torch.float32, device=device)

    for batch in loader:
        batch = move_batch(batch, device)
        B = batch["state_hist"].size(0)
        with torch.cuda.amp.autocast(enabled=amp and device.type == "cuda"):
            out = model(batch["state_hist"], batch["safety_matrix"], batch["bbox"])
        losses = model2_loss(out, batch, am, asd, weights=loss_weights, class_weights=class_weights)
        total_loss_sum += float(losses["total"].item()) * B
        total_n += B
        for k, v in losses.items():
            if k == "total":
                continue
            comp_sums[k] = comp_sums.get(k, 0.0) + float(v.item()) * B

        dq_preds.append(out["dq"].detach().float().cpu().numpy())
        dgap_preds.append(out["dgap"].detach().float().cpu().numpy())
        mode_logits.append(out["mode_logits"].detach().float().cpu().numpy())
        force_preds.append(out["force"].detach().float().cpu().numpy())
        targets.append(batch["action_target"].detach().cpu().numpy())
        masks.append(batch["action_target_mask"].detach().cpu().numpy())

    dq_preds = np.concatenate(dq_preds, axis=0)
    dgap_preds = np.concatenate(dgap_preds, axis=0)
    mode_logits = np.concatenate(mode_logits, axis=0)
    force_preds = np.concatenate(force_preds, axis=0)
    targets = np.concatenate(targets, axis=0)
    masks = np.concatenate(masks, axis=0)

    metrics = {
        "val_loss": total_loss_sum / max(1, total_n),
        "val_dq_loss": comp_sums.get("dq", 0.0) / max(1, total_n),
        "val_mode_loss": comp_sums.get("mode", 0.0) / max(1, total_n),
        "val_gap_loss": comp_sums.get("gap", 0.0) / max(1, total_n),
        "val_force_loss": comp_sums.get("force", 0.0) / max(1, total_n),
    }
    metrics.update(compute_model2_metrics(
        dq_preds, dgap_preds, mode_logits, force_preds,
        targets, masks, action_mean, action_std,
    ))
    return metrics
