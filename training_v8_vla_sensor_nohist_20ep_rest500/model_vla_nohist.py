"""统一 VLA（22 维传感器状态、无 action_hist 输入）。

输入：
  video[12,3,128,128] + instruction_id + state_hist[12,22]
  （不再接收 action_hist[160,9] / hist_mask）
输出：
  action_chunk[2,9] + bbox_grasp[4] + bbox_place[4] + done_logit
仍然不输出 safety 安全矩阵。

视觉-语言-动作历史 backbone 复用已预训练权重并冻结；由于模型不再接收 action_hist，
视觉-语言编码后 history_encoder 分支以零向量占位（仅用于 done 融合），动作头只消费
state tokens + bbox tokens + instruction token。
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "training_v8_vla"), str(ROOT / "training"), str(ROOT / "training_v8_2box")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from model_vla import UnifiedVLAModel


class UnifiedVLASensorNoHist(UnifiedVLAModel):
    def base_forward_features_nohist(self, video, instruction_id):
        B = video.size(0)
        pooled, spatial, spatial_hi = self.encode_frames(video)
        instr = self.instr_emb(instruction_id)
        video_tokens = self.temporal_pos(pooled)
        video_tokens = self.instr_film(video_tokens, instr)
        video_tokens = self.temporal_encoder(video_tokens)
        video_pool = video_tokens.mean(dim=1)
        zero_hist = torch.zeros_like(video_pool)
        z = self.fusion(torch.cat([video_pool, zero_hist, instr], dim=-1))

        if self.spatial_pos is not None:
            last_spatial = self.bbox_spatial_proj(spatial_hi[:, -1]) + self.spatial_pos
        else:
            last_spatial = self.spatial_proj(spatial[:, -1])
        q_obj = self.bbox_query.expand(B, -1, -1) + self.bbox_instr_proj(instr).unsqueeze(1)
        q_obj = self.bbox_attn1(q_obj, last_spatial, last_spatial)
        q_obj = self.bbox_attn2(q_obj, last_spatial, last_spatial)
        bbox = torch.sigmoid(self.bbox_head(q_obj.squeeze(1)))
        bbox_place = self.predict_bbox_place_from_frame(video[:, -1])
        # 无 action_hist 输入时 done_head(z) 失去动作历史特征，容易误触发 completed；
        # 这里禁用 model-done 输出（done_prob≈0），任务结束由网页物理成功判据/最大步数决定。
        done_logit = torch.full((B,), -10.0, device=video.device, dtype=torch.float32)
        return {
            "video_tokens": video_tokens,
            "z": z,
            "instr": instr,
            "bbox": bbox,
            "bbox_place": bbox_place,
            "done_logit": done_logit,
        }

    def forward(self, video, instruction_id, state_hist):
        feats = self.base_forward_features_nohist(video, instruction_id)
        act = self.action_forward_features(feats, state_hist)
        out = {
            "bbox": feats["bbox"],
            "bbox_place": feats["bbox_place"],
            "done_logit": feats["done_logit"],
        }
        out.update(act)
        return out


def build_vla_nohist_model(cfg):
    m = cfg["model1"]
    v = cfg.get("vla", {})
    l_max = max(1, int(m.get("l_max", cfg.get("data", {}).get("l_max", 160))))
    return UnifiedVLASensorNoHist(
        num_instructions=10,
        d_model=int(m["d_model"]),
        d_hist=int(m["d_hist"]),
        dropout=float(m["dropout"]),
        hist_dropout=float(m.get("hist_dropout", 0.15)),
        enc_channels=tuple(m["enc_channels"]),
        n_heads=int(m.get("n_heads", 4)),
        temporal_layers=int(m.get("temporal_layers", 2)),
        fusion_hidden=int(m.get("fusion_hidden", 512)),
        decoder_layers=int(m.get("decoder_layers", 2)),
        l_max=l_max,
        use_spatial_pos=bool(m.get("use_spatial_pos", True)),
        vla_horizon=int(v.get("horizon", 2)),
        vla_state_layers=int(v.get("state_layers", 2)),
        vla_action_layers=int(v.get("action_layers", 2)),
        vla_dropout=float(v.get("dropout", 0.1)),
        vla_use_phase_guard=bool(v.get("use_phase_guard", True)),
        state_dim=int(v.get("state_dim", 22)),
        phase_mean=v.get("phase_mean"),
        phase_std=v.get("phase_std"),
    )
