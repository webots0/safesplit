"""Checkpoint 保存/加载。"""
import torch
from pathlib import Path


def save_checkpoint(path, model, optimizer=None, epoch=None, config=None, metrics=None, extra=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "model_state_dict": model.state_dict(),
        "epoch": epoch,
        "config": config,
        "metrics": metrics or {},
    }
    if optimizer is not None:
        state["optimizer_state_dict"] = optimizer.state_dict()
    if extra:
        state.update(extra)
    torch.save(state, str(path))


def load_checkpoint(path, map_location="cpu"):
    return torch.load(str(path), map_location=map_location)
