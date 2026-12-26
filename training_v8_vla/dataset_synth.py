"""将 v8_pure_base 风格的抓取/搬运合成增强样本适配为统一 VLA 样本（动作头使用 state+bbox token）。"""
import numpy as np
import torch
from torch.utils.data import Dataset


class SyntheticToVLA(Dataset):
    def __init__(self, base_ds, state_mean, state_std, d_model=256):
        self.base = base_ds
        self.sm = np.asarray(state_mean, dtype=np.float32)
        self.ss = np.asarray(state_std, dtype=np.float32)
        self.d_model = int(d_model)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        d = self.base[idx]
        state = d["state_hist"].float()
        s_raw_last = state[-1].numpy() * self.ss + self.sm
        phase = int(np.argmax(s_raw_last[30:41]))
        bbox8 = d["bbox"].float()
        return {
            "state_hist": state,
            "video_tokens": torch.zeros(12, self.d_model, dtype=torch.float32),
            "z": torch.zeros(self.d_model, dtype=torch.float32),
            "bbox": bbox8[:4],
            "bbox_place": bbox8[4:8],
            "done_logit": torch.tensor(0.0, dtype=torch.float32),
            "action_target": d["action_target"].float(),
            "action_target_mask": d["action_target_mask"].float(),
            "phase": torch.tensor(phase, dtype=torch.long),
        }
