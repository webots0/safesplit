"""模型前向/损失/参数量/单 batch 过拟合自检: python training/tests/test_models.py"""
import sys
from pathlib import Path

import torch

TRAIN_DIR = Path(__file__).resolve().parents[1]
if str(TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TRAIN_DIR))

from losses.losses import model1_loss, model2_loss
from models.model1 import SafetyWorldModel
from models.model2 import ActionChunkPolicy
from utils.train_utils import count_parameters


def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    # ---------- 模型 1 ----------
    m1 = SafetyWorldModel().to(device)
    B = 2
    video = torch.randn(B, 12, 3, 128, 128, device=device)
    instr = torch.randint(0, 10, (B,), device=device)
    hist = torch.zeros(B, 96, 9, device=device)
    hist[:, :10] = torch.randn(B, 10, 9, device=device) * 0.1
    hmask = torch.zeros(B, 96, device=device)
    hmask[:, :10] = 1
    m1.eval()
    with torch.no_grad():
        out1 = m1(video, instr, hist, hmask)
    assert out1["safety"].shape == (B, 12, 5)
    assert out1["threshold_logits"].shape == (B, 12, 5)
    assert out1["gate_logit"].shape == (B,)
    assert out1["bbox"].shape == (B, 4)
    assert out1["done_logit"].shape == (B,)
    assert out1["safety"].abs().max() <= 1.0
    assert out1["bbox"].min() >= 0 and out1["bbox"].max() <= 1
    print(f"Model1 params total={count_parameters(m1):,} encoder={count_parameters(m1.frame_encoder):,}")

    batch1 = {
        "safety": torch.rand(B, 12, 5, device=device) * 2 - 1,
        "safety_mask": torch.ones(B, 12, device=device),
        "bbox": torch.rand(B, 4, device=device),
        "bbox_valid": torch.ones(B, device=device),
        "done_now": torch.tensor([0.0, 1.0], device=device),
        "gate_label": torch.tensor([1.0, 0.0], device=device),
        "gate_mask": torch.ones(B, device=device),
    }
    m1.train()
    losses1 = model1_loss(m1(video, instr, hist, hmask), batch1)
    losses1["total"].backward()
    assert torch.isfinite(losses1["total"])
    print("Model1 loss:", {k: round(float(v), 4) for k, v in losses1.items()})

    # 单 batch 过拟合（模型1，小步数）
    opt = torch.optim.AdamW(m1.parameters(), lr=1e-3)
    m1.train()
    first = None
    for step in range(8):
        opt.zero_grad()
        loss = model1_loss(m1(video, instr, hist, hmask), batch1)["total"]
        loss.backward()
        opt.step()
        if first is None:
            first = float(loss.item())
    print(f"Model1 overfit 8 steps: {first:.4f} -> {float(loss.item()):.4f}")

    # ---------- 模型 2 ----------
    m2 = ActionChunkPolicy().to(device)
    state = torch.randn(B, 12, 43, device=device)
    safety = torch.rand(B, 12, 5, device=device) * 0.1 + 0.9
    bbox = torch.rand(B, 4, device=device)
    m2.eval()
    with torch.no_grad():
        out2 = m2(state, safety, bbox)
    assert out2["dq"].shape == (B, 12, 4)
    assert out2["mode_logits"].shape == (B, 12, 3)
    assert out2["dgap"].shape == (B, 12, 1)
    assert out2["force"].shape == (B, 12, 1)
    assert (out2["force"] >= 0).all()
    print(f"Model2 params total={count_parameters(m2):,}")

    batch2 = {
        "action_target": torch.zeros(B, 12, 9, device=device),
        "action_target_mask": torch.ones(B, 12, device=device),
    }
    batch2["action_target"][..., 4] = 1.0  # open
    batch2["action_target"][:, 6:, 4] = 0.0
    batch2["action_target"][:, 6:, 5] = 1.0  # close
    mean = torch.zeros(9, device=device)
    std = torch.ones(9, device=device)
    m2.train()
    losses2 = model2_loss(m2(state, safety, bbox), batch2, mean, std)
    losses2["total"].backward()
    assert torch.isfinite(losses2["total"])
    print("Model2 loss:", {k: round(float(v), 4) for k, v in losses2.items()})
    print("ALL MODEL TESTS PASSED")


if __name__ == "__main__":
    main()
