# training_v4 — 双固定相机 v4 数据集训练文件夹

独立于旧 `training/` 目录的 v4 训练代码文件夹。旧 `dataset_v0/v2/v3`、旧 `training/` 脚本、旧配置与旧模型权重全部未改动。

## 数据与模型改动

- 数据集：`dataset_v4/` — **500 条 Episode** = 10 条固定指令 × 10 个机械臂初始状态分区 S0–S9 × 每个组合 5 条；每个组合 3 train / 1 val / 1 test（共 300 / 100 / 100）。
- 每帧同时保存两台固定相机的 128×128 RGB 图：
  - `cam0`：原固定相机（与 v2/v3 位姿相同，`[0.98, 0.98, 1.52]` lookAt `[-0.10, 0.10, 0.04]`，FOV 44°）；
  - `cam1`：新增固定相机（左前上方 `[-0.72, 1.15, 1.35]` lookAt `[-0.06, 0.10, 0.06]`，FOV 44°）。
- 只改模型 1 的视觉输入从 1 个固定视角改为 2 个固定视角；**模型 1 输出仍只有一个 bbox `[4]`**，含义固定为 `cam0`（原固定相机）128×128 图像坐标系下的归一化 xyxy 目标框。`cam1` 只作为模型 1 的额外视觉输入。
- 模型 2 结构、输入 `state_hist [12,43]` + `safety [12,5]` + `bbox [4]`、输出动作块 `[12,9]`、门控规则、动作历史规则、安全矩阵形状全部与 v3 一致。

## 文件

| 文件 | 作用 |
|---|---|
| `dataset_v4.py` | v4 数据读取：模型 1 返回 `video [12,2,3,128,128]`；bbox 只来自 cam0；支持 memmap 帧缓存 |
| `model1_multiview.py` | 模型 1 `SafetyWorldModelMultiView`：共享 CNN + view embedding + 逐时刻跨视角融合；bbox 头只使用 cam0 空间 token |
| `build_frame_cache_v4.py` | 打包 `frames_cam0_u8.npy` / `frames_cam1_u8.npy` 到 `training_v4/cache/` |
| `configs/{data,model1,model2,model2_stageb}.yaml` | v4 配置（模型 1 `num_views: 2`） |
| `train_model1_v4.py` | 双视角模型 1 训练 |
| `train_model2_v4.py` | 模型 2 Stage A 训练（结构同 v3） |
| `cache_model1_preds_v4.py` | 双视角模型 1 对 train/val/test 预测缓存 |
| `finetune_model2_v4.py` | 模型 2 Stage B 微调（混合模型 1 预测输入） |
| `evaluate_v4.py` | test split 离线评估 |
| `run_v4_pipeline.py` | 全流程入口 |
| `plot_curves_v4.py` | 训练曲线绘制 |
| `outputs/` | 训练产物：模型 1、模型 2、预测缓存、评估报告、曲线 |
| `cache/` | 双视角帧缓存 |
| `logs/` | 采集与训练日志 |

## 运行

```bash
# 1) 采集 dataset_v4（500 条双固定相机）；已采集完成可跳过
node tools/capture_v4_dataset.js
node tools/finalize_dataset_v4.js

# 2) 构建帧缓存 + 训练模型 1 -> 模型 2 StageA -> 预测缓存 -> StageB -> 评估 -> 曲线
python training_v4/run_v4_pipeline.py

# 仅重绘曲线
python training_v4/plot_curves_v4.py
```

产物路径：

- 模型 1：`training_v4/outputs/model1/best.pt`
- 模型 2 Stage A：`training_v4/outputs/model2/stageA_best.pt`
- 模型 2 Stage B：`training_v4/outputs/model2_stageb/best.pt`
- 预测缓存：`training_v4/outputs/model1_preds/{train,val,test}.pt`
- 评估报告：`training_v4/outputs/eval/report_test.{json,md}`
- 曲线：`training_v4/outputs/model1/*.png`、`training_v4/outputs/model2/*.png`、`training_v4/outputs/model2_stageb/*.png`

## 训练结果（v4 test split）

- 模型 1（best epoch 6，7,066,400 参数，6,567 条 test 样本）：`safety_mae=0.02100`、`gate_f1=0.90773`、`false_safe_rate=0.15694`、`bbox_mIoU=0.82065`、`bbox_center_err_px=0.51436`、`done_f1=0.99900`；
- 模型 2 Stage A（best epoch 25，真值输入，5,267 条）：`dq_mae=0.00349 rad`、`mode_acc=0.99797`、`dgap_mae=0.00019 m`、`force_mae=0.11043 N`；
- 模型 2 Stage B（best epoch 10，模型 1 预测输入）：`dq_mae=0.00475 rad`、`mode_acc=0.99498`、`dgap_mae=0.00022 m`、`force_mae=0.12516 N`；
- 说明：模型 1 首轮按 gate 指标早停在 epoch 3；之后改为按 `val_loss` 选 best，并用 `--resume` 从 epoch 3 `last.pt` 继续训练到 epoch 6。
- 评估报告：`training_v4/outputs/eval/report_test.md`；完整说明见 `docs/v4_dataset_training.md`。

## 说明

- 模型 1 两路视角共享 CNN 权重，逐帧拼接 `[cam0, cam1, mean(cam0,cam1)]` 经 MLP 融合后进入原时间 Transformer；bbox 头仍只 attend `cam0` 最后一帧空间 token，因此输出单 box 坐标语义与 v1/v2/v3 完全一致。
- 训练集仍覆盖全部 10 条指令与 10 个初始状态分区 S0–S9；验证/评估使用全部帧。
- 详细结果与测试网页接入说明见 [`docs/v4_dataset_training.md`](../docs/v4_dataset_training.md)。
