"""验证/测试指标计算（numpy）。"""
import numpy as np


def _safe_div(a, b, default=0.0):
    return float(a) / float(b) if b else default


def compute_safety_metrics(pred_safety, gt_safety, mask):
    # pred/gt: [N,12,5], mask: [N,12]
    m = mask[..., None].astype(bool)
    m = np.repeat(m, 5, axis=2)
    diff = (pred_safety - gt_safety)[m]
    if diff.size == 0:
        return {"safety_mae": 0.0, "safety_rmse": 0.0}
    return {
        "safety_mae": float(np.mean(np.abs(diff))),
        "safety_rmse": float(np.sqrt(np.mean(diff * diff))),
    }


def compute_gate_metrics(pred_safety, mask, gate_label, gate_mask, threshold=0.95):
    # pred_safety: [N,12,5], mask [N,12], gate_label [N], gate_mask [N]
    N = pred_safety.shape[0]
    call_pred = np.zeros(N, dtype=np.int64)
    for i in range(N):
        valid = mask[i] > 0.5
        if not valid.any():
            # 无有效未来步：保守地视为不调用；这些样本通常 gate_mask=0
            call_pred[i] = 0
            continue
        col_means = pred_safety[i][valid].mean(axis=0)  # [5]
        call_pred[i] = 1 if np.any(col_means < threshold) else 0
    gm = gate_mask > 0.5
    if not gm.any():
        return {"gate_acc": 0.0, "gate_precision": 0.0, "gate_recall": 0.0,
                "gate_f1": 0.0, "false_safe_rate": 0.0, "false_call_rate": 0.0}
    y = gate_label[gm].astype(np.int64)
    p = call_pred[gm]
    tp = int(((y == 1) & (p == 1)).sum())
    fp = int(((y == 0) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum())
    tn = int(((y == 0) & (p == 0)).sum())
    prec = _safe_div(tp, tp + fp)
    rec = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * prec * rec, prec + rec)
    return {
        "gate_acc": _safe_div(tp + tn, len(y)),
        "gate_precision": prec,
        "gate_recall": rec,
        "gate_f1": f1,
        "false_safe_rate": _safe_div(fn, tp + fn),   # GT 应调用但预测保持（危险）
        "false_call_rate": _safe_div(fp, fp + tn),
        "gate_tp": tp, "gate_fp": fp, "gate_fn": fn, "gate_tn": tn,
    }


def compute_bbox_metrics(pred_bbox, gt_bbox, valid):
    v = valid > 0.5
    if not v.any():
        return {"bbox_miou": 0.0, "bbox_mae_px": 0.0, "bbox_center_err_px": 0.0}
    p = pred_bbox[v]
    t = gt_bbox[v]
    px1 = np.minimum(p[:, 0], p[:, 2]); px2 = np.maximum(p[:, 0], p[:, 2])
    py1 = np.minimum(p[:, 1], p[:, 3]); py2 = np.maximum(p[:, 1], p[:, 3])
    tx1 = np.minimum(t[:, 0], t[:, 2]); tx2 = np.maximum(t[:, 0], t[:, 2])
    ty1 = np.minimum(t[:, 1], t[:, 3]); ty2 = np.maximum(t[:, 1], t[:, 3])
    ix1 = np.maximum(px1, tx1); iy1 = np.maximum(py1, ty1)
    ix2 = np.minimum(px2, tx2); iy2 = np.minimum(py2, ty2)
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_p = np.clip(px2 - px1, 0, None) * np.clip(py2 - py1, 0, None)
    area_t = np.clip(tx2 - tx1, 0, None) * np.clip(ty2 - ty1, 0, None)
    iou = inter / np.maximum(area_p + area_t - inter, 1e-7)
    p_cx = (px1 + px2) / 2; p_cy = (py1 + py2) / 2
    t_cx = (tx1 + tx2) / 2; t_cy = (ty1 + ty2) / 2
    center_err = np.sqrt((p_cx - t_cx) ** 2 + (p_cy - t_cy) ** 2) * 128.0
    return {
        "bbox_miou": float(iou.mean()),
        "bbox_mae_px": float(np.abs(p - t).mean() * 128.0),
        "bbox_center_err_px": float(center_err.mean()),
    }


def compute_done_metrics(logits, labels):
    prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
    pred = (prob >= 0.5).astype(np.int64)
    y = labels.astype(np.int64)
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    prec = _safe_div(tp, tp + fp)
    rec = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * prec * rec, prec + rec)
    out = {
        "done_acc": _safe_div(tp + tn, len(y)),
        "done_precision": prec,
        "done_recall": rec,
        "done_f1": f1,
    }
    try:
        from sklearn.metrics import roc_auc_score
        out["done_auc"] = float(roc_auc_score(y, prob)) if len(np.unique(y)) > 1 else 0.0
    except Exception:
        out["done_auc"] = 0.0
    return out


def compute_model2_metrics(dq_pred_norm, dgap_pred_norm, mode_logits, force_pred,
                           action_target, mask, action_mean, action_std):
    # dq_pred_norm [N,12,4], dgap_pred_norm [N,12,1], mode_logits [N,12,3], force_pred [N,12,1]
    # action_target [N,12,9] raw, mask [N,12]
    m = mask > 0.5
    if not m.any():
        return {}
    mean = np.asarray(action_mean, dtype=np.float32)
    std = np.asarray(action_std, dtype=np.float32)

    dq_pred = dq_pred_norm * std[0:4] + mean[0:4]
    dq_gt = action_target[..., 0:4]
    dq_abs = np.abs(dq_pred - dq_gt)
    per_joint = []
    for j in range(4):
        per_joint.append(float(dq_abs[..., j][m].mean()))
    dq_mae = float(dq_abs[m].mean())

    dgap_pred = dgap_pred_norm[..., 0] * std[7] + mean[7]
    dgap_gt = action_target[..., 7]
    dgap_mae = float(np.abs(dgap_pred - dgap_gt)[m].mean())

    force_gt = action_target[..., 8]
    force_mae = float(np.abs(force_pred[..., 0] - force_gt)[m].mean())

    mode_pred = mode_logits.argmax(axis=-1)
    mode_gt = action_target[..., 4:7].argmax(axis=-1)
    mp = mode_pred[m]
    mg = mode_gt[m]
    mode_acc = float((mp == mg).mean())
    f1s = []
    for c in range(3):
        tp = int(((mg == c) & (mp == c)).sum())
        fp = int(((mg != c) & (mp == c)).sum())
        fn = int(((mg == c) & (mp != c)).sum())
        p = _safe_div(tp, tp + fp)
        r = _safe_div(tp, tp + fn)
        f1s.append(_safe_div(2 * p * r, p + r))
    mode_macro_f1 = float(np.mean(f1s))

    # chunk ADE/FDE：Δq 向量 L2 误差（rad）
    step_err = np.sqrt((dq_abs ** 2).sum(axis=-1))  # [N,12]
    valid_counts = m.sum(axis=1)
    ade = float(step_err[m].mean())
    fde_vals = []
    for i in range(step_err.shape[0]):
        if valid_counts[i] <= 0:
            continue
        last = int(np.where(m[i])[0][-1])
        fde_vals.append(step_err[i, last])
    fde = float(np.mean(fde_vals)) if fde_vals else 0.0

    return {
        "dq_mae_rad": dq_mae,
        "dq_mae_j1": per_joint[0], "dq_mae_j2": per_joint[1],
        "dq_mae_j3": per_joint[2], "dq_mae_j4": per_joint[3],
        "dgap_mae_m": dgap_mae,
        "force_mae_N": force_mae,
        "mode_acc": mode_acc,
        "mode_macro_f1": mode_macro_f1,
        "chunk_ade_rad": ade,
        "chunk_fde_rad": fde,
    }
