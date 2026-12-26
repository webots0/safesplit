# 训练代码（PyTorch）

基于 `dataset_v0/`（10 条指令 × 20 条完整轨迹 = 200 Episode，128×128 RGB @4Hz，3 秒 = 12 决策步）训练模型 1 与模型 2。

## 环境

本地 Miniconda base 环境已包含 `torch 2.2.0+cu121`、`numpy`、`Pillow`、`PyYAML`、`scikit-learn`、`tqdm`：

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

> 当前环境没有 `torchvision`，因此模型 1 的视觉编码器采用自包含的轻量 CNN（`models/blocks.py: FrameEncoder`），无需联网下载预训练权重。

## 目录

```text
training/
├─ configs/                 # model1 / model2 / model2_stageb YAML 配置
├─ data/dataset.py          # dataset_v0 读取：Model1Dataset / Model2Dataset / FrameStore
├─ models/
│  ├─ blocks.py             # MLP、Transformer、FiLM、FrameEncoder
│  ├─ model1.py             # SafetyWorldModel
│  └─ model2.py             # ActionChunkPolicy
├─ losses/
│  ├─ losses.py             # 掩码损失 + GIoU + 门控辅助损失
│  └─ metrics.py            # safety / gate / bbox / done / action 指标
├─ train/
│  ├─ train_model1.py       # Phase A1：训练模型 1
│  ├─ train_model2.py       # Phase A2：真值输入训练模型 2
│  ├─ cache_model1_preds.py # 缓存模型 1 对 train/val/test 的预测
│  ├─ finetune_model2.py    # Phase B：模型 1 预测混合微调模型 2
│  └─ evaluate.py           # test split 离线评估报告
├─ utils/                   # 配置、seed、checkpoint、调度、评估函数
├─ tests/
│  ├─ test_data.py          # 数据管线自检
│  └─ test_models.py        # 前向/损失/过拟合自检
└─ outputs/                 # checkpoint / 训练日志 / 评估报告
```

## 运行步骤（项目根目录）

```bash
PY=python
cd "."

# 0) 自检
$PY training/tests/test_data.py
$PY training/tests/test_models.py

# 1) Phase A1：训练模型 1
$PY training/train/train_model1.py --config training/configs/model1.yaml

# 2) Phase A2：训练模型 2（真值 safety / bbox 输入）
$PY training/train/train_model2.py --config training/configs/model2.yaml

# 3) 缓存模型 1 对 train/val/test 的预测
$PY training/train/cache_model1_preds.py \
    --model1-ckpt training/outputs/model1/best.pt

# 4) Phase B：模型 1 预测混合微调模型 2
$PY training/train/finetune_model2.py --config training/configs/model2_stageb.yaml

# 5) test split 离线评估
$PY training/train/evaluate.py \
    --model1-ckpt training/outputs/model1/best.pt \
    --model2-ckpt training/outputs/model2_stageb/best.pt

# 6) 重新绘制训练 loss / 指标曲线
$PY training/tools/plot_curves.py
```

## 训练曲线输出

- 模型 1：`training/outputs/model1/model1_*.png`
  - `model1_loss_total.png`（总损失 Train/Val）
  - `model1_loss_components_train.png` / `model1_loss_components_val.png`（安全系数、阈值/门控辅助、2D框、完成标签各分量损失）
  - `model1_metrics.png`（safety 误差、门控 P/R/F1、假安全率、bbox、done、score）
  - `model1_lr_schedule.png`（学习率 warmup+cosine）
- 模型 2：`training/outputs/model2/model2_stageA_*.png`、`model2_stageB_*.png`（Stage B 同时镜像到该目录）以及 `model2_stageA_vs_stageB_val_loss.png`
  - 总损失 Train/Val、各动作输出头分量损失（Δq / 夹爪模式 / Δgap / F_target）、各关节 Δq MAE、模式 Accuracy/F1、Δgap/F_target MAE、动作块 ADE/FDE、学习率曲线
- Stage B 原始输出目录：`training/outputs/model2_stageb/model2_stageB_*.png`

调试时可使用 `--max-train 512 --max-val 256 --epochs 2 --tag smoke` 快速验证流程。

## 关键训练约定

- **数据划分**：严格按 `metadata/splits.json` 的 Episode 划分（140/30/30），不按帧随机划分。
- **模型 1 样本**：全部任务决策帧 8,924 / 1,911 / 1,912（train/val/test）；动作历史 `[96,9]` + mask，连续维度按 `abs_max` 缩放，未调用模型 2 的槽位保持全 0。
- **模型 2 样本**：仅非终态帧 7,104 / 1,521 / 1,522；输入 `state_hist [12,43]` 标准化、真值/预测 `safety_matrix [12,5]`、`bbox [4]`；输出 `[12,9]` 动作块。
- **门控辅助监督**：模型 1 增加 `threshold_head`（逐格 `safety < 0.95`）与 `gate_head`（任一执行器列均值 < 0.95），同时评估 `false_safe_rate`。
- **损失掩码**：`safety_mask [B,12]`、`action_target_mask [B,12]`、`gate_mask [B]`、`bbox_valid [B]` 均参与掩码加权。

## v3 数据集（dataset_v3 · 2000 条 · 10 个初始状态分区）

见 [`training/README_v3.md`](README_v3.md) 与 [`docs/v3_dataset_training.md`](../docs/v3_dataset_training.md)。新训练代码、配置和产物全部独立放在 `training/configs_v3/`、`training/train/*_v3.py`、`training/outputs_v3/`，旧文件未修改。
