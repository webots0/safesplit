"""训练辅助：设备迁移、warmup+cosine 调度、参数量统计。"""
import math

import torch


def move_batch(batch, device):
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


def make_warmup_cosine_scheduler(optimizer, total_steps, warmup_ratio=0.05, min_lr_ratio=0.05):
    """按 step 更新的线性 warmup + cosine 调度。"""
    warmup_steps = max(1, int(total_steps * warmup_ratio))
    min_factor = float(min_lr_ratio)

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_factor + (1.0 - min_factor) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def count_parameters(model, trainable_only=False):
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
