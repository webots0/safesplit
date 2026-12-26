# training_v8 — 高位中央固定高度相机随底座绕竖直轴同步旋转 · 128×128 · 训练集 80%

独立于旧 `training/`、`training_v4/`、`training_v5/`、`training_v6/` 的新训练文件夹；旧数据集 `dataset_v0`–`dataset_v7`、旧训练脚本与旧权重均未改动。

## 数据集 `dataset_v8`（1000 条 = 原有 500 条 + 追加 500 条）

- **1000 条 Episode** = 10 条固定指令 × 10 个机械臂初始状态分区 S0–S9 × 每组 10 条（`ep_000001`–`ep_000500` 原有 + `ep_000501`–`ep_001000` 追加）；
- **划分（训练集 80%）**：`train 800 / val 100 / test 100`（80% / 10% / 10%）；
  - val 单元：`state_id == instruction_id`（10 个组合 × 10 条 = 100）；
  - test 单元：`state_id == (instruction_id + 5) % 10`（10 个组合 × 10 条 = 100）；
  - 其余 80 个组合 × 10 条 = 800 为 train；每指令 80 train / 10 val / 10 test，每初始状态 80 train / 10 val / 10 test；
- **画面**：单相机 cam0，**128×128 RGB**，4Hz，12 帧 = 3 秒；
- **视角**：相机位置/高度固定在桌面中央高处 `[-0.18, 2.05, 0.00]`，始终垂直俯视桌面中心 `[-0.18, 0, 0]`，FOV 50°；只绕垂直于桌面的竖直轴（Z 轴）旋转，旋转角与机械臂底座偏航 `q[0]` 逐帧同步（相机世界 `rotation.y = -q[0]`，与 `armParts.baseYaw.rotation.y` 同向同角）；不做俯仰跟随；
- **随机分布**：初始状态在 S0–S9 分区内连续随机；目标/放置区在全桌面机械臂可达区域随机采样（不强制 v7 验证集的 ≥100° 角度差约束）；
- 87,875 帧 / 76,875 个样本；1000/1000 成功；`dataset_v8/stats/validation_report.json` **18 项校验 PASS**；
- 采集：`capture_v8.html` + `js/capture_v8.js`，驱动 `tools/capture_v8_dataset.js`（原 500 条）与 `tools/capture_v8_extra_dataset.js`（追加 ep_000501–001000），`tools/reassign_splits_v8.js`（重划分 800/100/100），汇总 `tools/finalize_dataset_v8.js`。

## 训练配置与代码

| 文件 | 说明 |
|---|---|
| `dataset_v8.py` | 128×128 单视角数据读取；memmap 缓存 `training_v8/cache/frames_cam0_u8.npy`（1000 条约 4.32GB） |
| `model1_single_v8.py` | `SafetyWorldModelV8`（6,908,960 参数）：输入 `[B,12,3,128,128]`；16×16 空间 token + 256 网格位置编码；bbox 输出当前帧 cam0 归一化单框 `[4]`；与 v5 单视角结构一致，从 v5 权重热启动 |
| `train_model1_v8.py` | 模型 1 训练 **25 epochs**，按 val_loss 选 best，支持 `--resume`（保存/恢复 scheduler+scaler 状态，保持全局 cosine 曲线，不覆盖已有 best.pt） |
| `train_model2_v8.py` | 模型 2 Stage A，**60 epochs**（结构/输入输出不变） |
| `cache_model1_preds_v8.py` | 缓存模型 1 对 train/val/test 的 safety/bbox 预测 |
| `finetune_model2_v8.py` | 模型 2 Stage B，**60 epochs**；每轮同时评估 GT val 与 M1 预测 val，保存 `best.pt`（GT val 最优）与 `best_pred.pt`（预测输入 val 最优，部署用） |
| `evaluate_v8.py` | test split 离线评估 |
| `build_frame_cache_v8.py` | 构建 128×128 帧缓存 |
| `run_v8_pipeline.py`、`plot_curves_v8.py` | 流水线与曲线 |
| `configs/` | `data.yaml`、`model1.yaml`、`model2_stagea.yaml`、`model2_stageb.yaml` |

训练配置：
- 模型 1：`batch_size=16, grad_accum=1, lr=4e-4, epochs=25, l_max=160, early_stop_patience=99`，`init_from=training_v5/outputs/model1_single/best.pt`，`num_workers=0`（Windows 共享内存映射限制）；
- 严格串行训练：模型 1 完成后再启动模型 2 Stage A，随后预测缓存、Stage B、评估；`run_v8_pipeline.py` 按顺序 `subprocess.run` 单个阶段，不并行占用 GPU；
- 模型 2 Stage A：`batch_size=128, lr=1e-3, epochs=60`；
- 模型 2 Stage B：`batch_size=128, lr=2e-4, epochs=60, mix_prob=0.5`。

## 产物

- 模型 1：`training_v8/outputs/model1/best.pt`
- 模型 2 Stage A：`training_v8/outputs/model2/stageA_best.pt`
- 模型 2 Stage B：`training_v8/outputs/model2_stageb/best.pt`（GT val）、`best_pred.pt`（部署，预测输入 val 最优）
- 预测缓存：`training_v8/outputs/model1_preds/`
- 评估报告：`training_v8/outputs/eval/report_test.{json,md}`
- 曲线：`training_v8/outputs/` 下各模型文件夹

## 训练结果摘要（test split，1000 条数据集：模型 1 7,770 样本 / 模型 2 6,470 样本）

- 模型 1（best epoch 22 / 25）：val_loss=0.33614、safety_mae=0.02436、safety_rmse=0.08171、gate_f1=0.97066、false_safe=0.04086、bbox_mIoU=0.81000、bbox_center_err=0.423 px（128×128）、done_f1=0.99963；
- 模型 2 Stage A（best epoch 55 / 60，val）：val_loss=0.08702、dq_mae=0.00317 rad、mode_acc=0.99574、dgap_mae=0.00012 m、force_mae=0.12198 N；
- 模型 2 Stage B `best.pt`（GT val，epoch 1 / 60）：val_loss=0.08963；test GT 输入 dq_mae=0.00443、mode_acc=0.99375、dgap=0.00017、force_mae=0.14625；
- 模型 2 Stage B 部署权重 `best_pred.pt`（M1 预测输入 val 最优，epoch 23 / 60）：模型 1 预测输入 test dq_mae=0.01137、mode_acc=0.97683、dgap_mae=0.00053 m、force_mae=0.25400 N、chunk_ade=0.02816、chunk_fde=0.03775。
- 严格串行训练耗时：模型 1 约 6.66h（25 轮）→ Stage A 53.7min → 预测缓存 9.9min → Stage B 56.4min → 评估 1.4min → 曲线，总约 8.7h。
- 测试：`test/model_test_v8_test.js` 通过（服务加载 v1 与 v8，缺失数据集的旧版本自动跳过）；旧版 v3–v6 回归因 `dataset_v3`–`dataset_v6` 不在磁盘上未运行。
- 详细文档：[`docs/v8_training_test.md`](../docs/v8_training_test.md)。

## 运行命令

```bash
# 追加 500 条（ep_000501–ep_001000）→ 重划分 800/100/100 → 汇总校验
node tools/capture_v8_extra_dataset.js
node tools/reassign_splits_v8.js
node tools/finalize_dataset_v8.js

# 构建 1000 条帧缓存
python training_v8/build_frame_cache_v8.py --workers 4

# 严格串行：模型1(25轮) → 模型2 StageA(60轮) → 预测缓存 → StageB(60轮) → 评估 → 曲线
python training_v8/run_v8_pipeline.py --stages model1 model2 cache_preds stageb eval plot

# 重建 1000 条数据集查看器数据
node tools/build_viewer_data_v8.js

# 启动测试网页后端（缺失 dataset_vX 的旧版本会自动跳过）
python server/infer_server.py --port 7860
```
