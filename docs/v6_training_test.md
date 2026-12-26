# v6 单视角 256×256 数据集、训练与测试说明

本次任务新建 `dataset_v6/`、`training_v6/` 和 `v6` 测试网页版本；旧 `dataset_v0/v2/v3/v4/v5`、旧 `training/`、`training_v4/`、`training_v5/` 代码与权重全部保留未改动。

## 1. 数据集 `dataset_v6`（500 条 · 单固定相机 256×256 · L_MAX=160）

### 1.1 规模与划分

- **500 条 Episode** = 10 条固定指令 × 10 个机械臂初始状态分区 S0–S9 × 每个组合 5 条；
- 每个 `(instruction_id, initial_state_id)` 组合为 **3 train / 1 val / 1 test**，共 **train 300 / val 100 / test 100**；
- **41,890 帧**，每帧仅保存 **cam0 单固定相机 256×256 RGB PNG**（`episodes/ep_XXXXXX/frames/cam0/<idx>.png`）；
- **36,390 个决策样本**（train 21,853 / val 7,263 / test 7,274）；
- 500/500 Episode 全部成功；`dataset_v6/stats/validation_report.json` **15 项检查全部 PASS**；
- 最大任务决策步数 **102**（+ tail 12 帧，最大总帧数 113），全部 ≤ **L_MAX=160**，完整动作历史不截断；
- 轨迹分布与 v5 相同（相同 seed/采样逻辑）：目标/放置区覆盖全桌面机械臂可达区域，move 为夹持-水平拖动-释放。

### 1.2 单固定相机 256×256

| 相机 | 位置 | look_at | FOV | 输出 |
|---|---|---|---|---|
| cam0 | `[0.98, 0.98, 1.52]` | `[-0.10, 0.10, 0.04]` | 44° | **256×256 RGB**，4Hz，模型 1 单视角输入 + bbox/state 2D 投影坐标系 |

- 目标/放置区覆盖：目标实测 `x∈[-0.7601, 0.1757]`, `z∈[-0.4033, 0.4086]`；放置区实测 `x∈[-0.7758, 0.1790]`, `z∈[-0.4095, 0.4096]`；
- 初始状态分区 S0–S9：工具初始位姿 `x∈[-0.28,-0.06], y∈[0.24,0.40], z∈[-0.15,0.15]` 连续随机；
- bbox 仍为 cam0 图像坐标系归一化 xyxy `[4]`（与分辨率无关，256×256 下 1 px = 1/256 归一化单位）；
- 状态/动作/安全矩阵/门控定义与 v3/v5 完全一致：安全 `[12,5]`、状态 `[12,43]`、动作 `[12,9]`、任一行执行器列均值 <0.95 调用模型 2。

### 1.3 采集与汇总文件

- `capture_v6.html`、`js/capture_v6.js`：单固定相机 256×256 场景与 Episode 生成；
- `tools/capture_v6_dataset.js`：500 条采集（4 分片约 15 分钟）；
- `tools/finalize_dataset_v6.js`：汇总 metadata / samples / stats / dataset_card，15 项校验全部 PASS。

## 2. 训练代码 `training_v6/`

| 文件 | 说明 |
|---|---|
| `dataset_v6.py` | 256×256 单视角数据读取；`video [12,3,256,256]`；memmap 缓存 `training_v6/cache/frames_cam0_u8.npy`（[41890,256,256,3] uint8，约 8.2GB） |
| `model1_single_v6.py` | `SafetyWorldModelV6`（7,105,568 参数）：输入 `[B,12,3,256,256]`；12 帧时序/安全上下文内部下采样到 128×128 过共享 FrameEncoder，**当前帧完整 256×256 过 stem→block1→block2 得到 32×32=1024 个高分辨率 bbox token**（1024 网格位置编码）；bbox 仍只输出 cam0 单框 `[4]` |
| `train_model1_v6.py` | 训练模型 1，**15 epochs**，按 val_loss 选 best；支持 `--resume`；`init_from` 从 v5 单视角 best 热启动（171 个张量匹配，`spatial_pos` 16×16→32×32 双线性插值） |
| `train_model2_v6.py` | 模型 2 Stage A（结构/输入输出不变），**60 epochs** |
| `cache_model1_preds_v6.py` | 缓存 v6 模型 1 对 train/val/test 的 safety/bbox 预测 |
| `finetune_model2_v6.py` | 模型 2 Stage B（模型 1 预测输入混合微调），**60 epochs** |
| `evaluate_v6.py` | test split 离线评估 |
| `build_frame_cache_v6.py` | 构建 256×256 uint8 帧缓存 |
| `run_v6_pipeline.py` | 全流程流水线 |
| `plot_curves_v6.py` | 训练曲线 |
| `configs/` | `data.yaml`、`model1.yaml`、`model2_stagea.yaml`、`model2_stageb.yaml` |

### 训练配置

- 模型 1：`batch_size=8, grad_accum=2, lr=4e-4, lr_backbone=4e-4, weight_decay=0.02, epochs=15, l_max=160, early_stop_patience=99`；`init_from=training_v5/outputs/model1_single/best.pt`；`amp=true`；GTX 1650 4GB；
- 模型 2 Stage A：`batch_size=128, lr=1e-3, epochs=60, early_stop_patience=80`；
- 模型 2 Stage B：`batch_size=128, lr=2e-4, epochs=60, mix_prob=0.5, early_stop_patience=80`；
- 数据集统计归一化来自 `dataset_v6/metadata/normalization.json`（train split）。

## 3. 产物路径

- `training_v6/outputs/model1/best.pt`、`last.pt`、`train_log.jsonl`、`summary.json`
- `training_v6/outputs/model2/stageA_best.pt`、`last.pt`、`train_log.jsonl`、`summary.json`
- `training_v6/outputs/model2_stageb/best.pt`、`last.pt`、`train_log.jsonl`、`summary.json`
- `training_v6/outputs/model1_preds/{train,val,test}.pt`
- `training_v6/outputs/eval/report_test.{json,md}`
- `training_v6/outputs/` 下模型 1、模型 2 Stage A、Stage B、Stage A vs B 曲线

## 4. test split 结果

### 4.1 模型 1（test split：7,274 条样本）

| 指标 | v6 单视角 256×256（15 epochs，best epoch 11） | v5 单视角参考（128×128，4 epochs） |
|---|---|---|
| 参数量 | 7,105,568 | 6,908,960 |
| val_loss | **0.38591** | 0.8109 |
| safety_mae | **0.03034** | 0.03488 |
| safety_rmse | **0.08977** | 0.09745 |
| gate_f1 | 0.96735 | 0.96797 |
| false_safe_rate | 0.04606 | 0.04469 |
| bbox_mIoU | **0.82291** | 0.44240 |
| bbox_center_err (256px) | **0.872 px**（归一化误差约 0.0034） | 3.170 px@128（约 6.34 px@256） |
| bbox_mae (256px) | 7.535 px | - |
| done_f1 | **0.99900** | 0.99819 |

- 15 轮训练曲线：best epoch = 11（val_loss 0.3859），之后 val_loss 在 0.389–0.413 之间平台/轻微回升；第 15 轮结束（训练 15 轮完整完成）。
- 与 v5 单视角相比：bbox mIoU 从 0.442 → **0.823**，bbox 中心误差（按 256×256 像素计）约 6.34 → **0.872 px**，安全系数 MAE 0.0349 → 0.0303，门控 F1 基本持平（0.9674）。
- 说明：bbox_center_err/bbox_mae 由通用评估按归一化误差换算，本报告已按 v6 输入分辨率 256 px 缩放（通用评估默认 128 px 基准）。

### 4.2 模型 2（test split：5,974 条样本）

| 指标 | Stage A（真值输入，best epoch 54） | Stage B best.pt（epoch 1，真值输入） | Stage B best_pred.pt（epoch 60，真值输入） | Stage B best_pred.pt（**模型 1 预测输入，部署**） |
|---|---|---|---|---|
| val_loss | 0.10932 | 0.11431 | 0.17962 | 0.42662 |
| dq_mae_rad | **0.00452** | 0.00522 | 0.00503 | 0.01376 |
| mode_acc | **0.98932** | 0.98929 | 0.98857 | 0.96176 |
| dgap_mae_m | 0.00024 | 0.00025 | 0.00025 | 0.00075 |
| force_mae_N | **0.18559** | 0.17852 | 0.19408 | 0.37090 |
| chunk_ade_rad | 0.01260 | 0.01503 | 0.01365 | 0.03344 |
| chunk_fde_rad | 0.01632 | 0.01766 | 0.01856 | 0.04447 |

- 模型 2 Stage A 训练 60 轮完成，best epoch 54（val_loss 0.10932）；
- 模型 2 Stage B 训练 60 轮完成；`best.pt` 按 Stage B 验证集（真值 safety/bbox 输入）val_loss 选为 epoch 1；但在部署分布（模型 1 预测输入）上 epoch 60 明显更优（见上表 best_pred vs best），因此保存 `training_v6/outputs/model2_stageb/best_pred.pt`（= last.pt, epoch 60）作为测试网页与评估报告的部署权重；
- 与 v5 单视角 Stage B（模型 1 预测输入）参考：dq_mae 0.0137、mode_acc 0.9658、dgap 0.0007、force_mae 0.3253；v6 部署权重 dq_mae=0.01376、mode_acc=0.96176、dgap=0.00075、force_mae=0.37090，动作精度相近，force 略低。
- 训练异常说明：首次同时启动模型 1 与模型 2 Stage A 时在 4GB 显存上发生 CUDA OOM；模型 2 已保存的 epoch 22 检查点通过 `--resume` 续训到 60 轮，模型 1 在无并发任务下重新完整训练 15 轮。最终产物均已完成。

## 5. 测试网页接入

`server/infer_server.py` 新增版本 `v6`（默认版本）：

- `v6`：dataset_v6，单固定相机输入 **256×256**，`num_views=1, input_size=256, l_max=160, max_steps=200, free_layout=true`；
- 模型 1 权重 `training_v6/outputs/model1/best.pt`，模型 2 权重 `training_v6/outputs/model2_stageb/best_pred.pt`；
- `/api/info` 与 `/api/step` 返回 `input_size`；`decode_frames(frames, size=input_size)` 支持 256×256；`build_model1` 按 config `input_size=256` 构建 `SafetyWorldModelV6`；
- v6 单步推理前向：`[1,12,3,256,256]` 输入 → safety `[12,5]`、bbox `[4]`、done、按门控调用模型 2 输出 `[12,9]` 动作块；
- 旧版本 v1–v4、v5_single、v5_dual 保留并可切换（各自 l_max=96/160、128 输入）。

前端 `model-test.html` / `js/model_test_app.js`：

- 版本选择新增 `v6 256单视角`，默认选中 v6；
- 按版本 `input_size` 动态设置固定相机渲染画布尺寸：v6 渲染 256×256 帧并发送后端，旧版本仍渲染 128×128；
- v6 隐藏 cam1 单视角画面、保留全桌面布局面板（`x∈[-0.88,0.18], z∈[-0.41,0.41]`，目标/放置最小距离 0.10m）与 S0–S9 初始状态面板；
- 相机标签/按钮/提示动态显示当前分辨率（v6 为 256×256，旧版本 128×128）。

### 验证

- `test/model_test_v6_test.js` **全部通过**：
  - 后端 `/api/info`：versions 含 v1–v4、v5_single/v5_dual、v6；默认版本 `v6`；v6 `dataset_dir=dataset_v6`、`num_views=1`、`input_size=256`、`l_max=160`、`max_steps=200`、`free_layout=true`、权重路径正确、S0–S9 初始状态、全桌面布局范围正确；
  - `/api/step` v6：`[12,3,256,256]` 输入推理正常，返回 safety `[12,5]`、单 bbox `[4]`、action chunk `[12,9]`、数值有效；旧 v5_dual 仍按 128 双视角、l_max=160 推理；
  - 测试网页：默认选中 v6；v6 隐藏 cam1；固定相机画布实际渲染并发送 **256×256**；相机标签/按钮/模型信息显示 256×256 与 dataset_v6；手动布局扩展范围保持；随机布局在 `x∈[-0.88,0.18], z∈[-0.41,0.41]` 且目标-放置距离 ≥0.10m；v6 单步闭环（`kpiStep=1 / 200`）成功；切回 v5_dual 时画布恢复 128×128 且显示 cam1；无 JS/控制台错误。
- 回归：`test/model_test_v5_test.js`、`test/model_test_v4_test.js`、`test/model_test_v3_test.js` **全部通过**（按 v6 为默认版本更新了默认版本断言与版本数量断言）。
- 测试服务：`server/infer_server.py --port 7860` 加载全部 7 个版本，默认 `v6`，`/api/info` 返回 `input_size=256`。

## 6. 说明与限制

- `dataset_v6` 与 `dataset_v5` 使用相同 500 条轨迹/布局（相同 seed），区别在于帧画面改为 **单相机 256×256**；这样 v6 与 v5 的 bbox/safety 指标可直接按分辨率对比。
- 为在 4GB GTX 1650 上完成 15 轮 256×256 训练，模型 1 对 256×256 的 12 帧时序上下文在内部下采样到 128×128，而 **bbox 分支的当前帧保持完整 256×256 分辨率**（32×32 token）；模型对外输入仍为完整 `[12,3,256,256]`。
- 旧数据集、旧训练脚本、旧权重未改动；新文件全部位于 `dataset_v6/`、`training_v6/`、`capture_v6.html`、`js/capture_v6.js`、`tools/capture_v6_dataset.js`、`tools/finalize_dataset_v6.js`、`test/model_test_v6_test.js` 和 `docs/v6_training_test.md`。
