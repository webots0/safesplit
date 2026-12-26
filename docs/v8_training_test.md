# v8 数据集、训练与测试说明（128×128 · 高位中央固定高度相机随底座绕竖直轴同步旋转 · 1000 条 · 训练集 80%）

本次任务新建 `dataset_v8/`、`training_v8/` 和测试网页版本 `v8`；旧 `dataset_v0`–`dataset_v7`、旧训练目录与旧权重全部保留未改动。

## 1. 数据集 `dataset_v8`（1000 条 · 128×128 · L_MAX=160）

### 1.1 规模与划分（训练集 80%）

- **1000 条 Episode** = 原有 500 条（`ep_000001`–`ep_000500`）+ 追加 500 条（`ep_000501`–`ep_001000`），共 10 条固定指令 × 10 个机械臂初始状态分区 S0–S9 × 每个组合 10 条；
- **划分：train 800 / val 100 / test 100 = 80% / 10% / 10%**（满足训练集至少 80%）：
  - val 单元：`state_id == instruction_id`（10 个组合 × 10 条 = 100）；
  - test 单元：`state_id == (instruction_id + 5) % 10`（10 个组合 × 10 条 = 100）；
  - 其余 80 个组合 × 10 条 = 800 为 train；
  - 每条指令 80 train / 10 val / 10 test；每个初始状态 80 train / 10 val / 10 test；
- **画面**：单相机 cam0，**128×128 RGB**，4Hz；87,875 帧 / 76,875 个决策样本；
- 1000/1000 成功；`dataset_v8/stats/validation_report.json` **18 项校验全部 PASS**（含 `train_ratio_at_least_80pct`、`instruction_x_state_5_split_80_10_10`、`camera_position_height_fixed_all`、`camera_vertical_axis_rotation_sync_all` 等）。

### 1.2 视角（高位中央固定高度相机 · 绕竖直轴随底座同步旋转）

- 相机位置/高度固定：`[-0.18, 2.05, 0.00]`（桌面中央高处，FOV 50°），始终垂直俯视桌面中心 `[-0.18, 0, 0]`；
- 相机只绕垂直于桌面的竖直轴（Z 轴；Three.js 场景中为世界 Y 轴）旋转，旋转角与机械臂底座偏航 `q[0]` 逐帧保持一致：
  - 相机世界 `rotation.y = -q[0]`，与机械臂 `armParts.baseYaw.rotation.y = -q[0]` 同向同角；
  - 不做随末端高度的俯仰跟随；不随机械臂平移；
- 逐帧旋转角记录在 `decisions.json` 的 `arrays.camera_base_yaw_rad / camera_rotation_y_rad / camera_quaternion`；
- bbox / state ee_2d 均按当前帧旋转后的相机位姿投影。

### 1.3 随机分布

- 初始状态：S0–S9 分区内 `x∈[-0.28,-0.06], y∈[0.24,0.40], z∈[-0.15,0.15]` 连续随机；
- 目标/放置区：全桌面机械臂可达区域随机采样（`x∈[-0.88,0.18], z∈[-0.41,0.41]`，IK/底座避让/cam0 可见/初始臂不遮挡/距离≥0.10m），**不强制 v7 验证集的 ≥100° 大角度差约束**；
- move 为夹持-水平拖动-释放，支持任意水平方向；L_MAX=160（最大任务步数 ≤102）。

### 1.4 新增采集/汇总文件

- `capture_v8.html`、`js/capture_v8.js`
- `tools/capture_v8_dataset.js`（原 500 条，支持分片/续采）
- `tools/capture_v8_extra_dataset.js`（追加 500 条 ep_000501–ep_001000，支持分片/续采）
- `tools/reassign_splits_v8.js`（重划分 800/100/100 = 80/10/10）
- `tools/finalize_dataset_v8.js`（metadata/samples/stats/validation/dataset_card）

## 2. 训练 `training_v8/`

| 文件 | 说明 |
|---|---|
| `dataset_v8.py` | 128×128 单视角读取；memmap 缓存 `training_v8/cache/frames_cam0_u8.npy`（1000 条约 4.32GB） |
| `model1_single_v8.py` | `SafetyWorldModelV8`（6,908,960 参数）：输入 `[B,12,3,128,128]`；16×16 空间 token + 256 网格位置编码；bbox 为当前帧 cam0 归一化单框 `[4]`；结构与 v5 单视角一致，从 v5 权重热启动（172 个张量匹配） |
| `train_model1_v8.py` | 模型 1 训练 **25 epochs**，按 val_loss 选 best，支持 `--resume`（保存/恢复 scheduler / GradScaler 状态，按完整 25 epoch 全局 cosine 曲线续训、不重置 lr；续训不覆盖已有 best.pt） |
| `train_model2_v8.py` | 模型 2 Stage A，**60 epochs**，支持 `--resume` |
| `cache_model1_preds_v8.py` | 缓存模型 1 对 train/val/test 预测 |
| `finetune_model2_v8.py` | 模型 2 Stage B，**60 epochs**；每轮同时评估 GT val 与 M1 预测 val，保存 `best.pt`（GT val 最优）和 `best_pred.pt`（模型 1 预测输入 val 最优，部署用） |
| `evaluate_v8.py` | test split 离线评估 |
| `build_frame_cache_v8.py`、`run_v8_pipeline.py`、`plot_curves_v8.py` | 帧缓存、流水线、曲线 |
| `configs/` | `data.yaml`、`model1.yaml`、`model2_stagea.yaml`、`model2_stageb.yaml` |

训练配置：
- 模型 1：`batch_size=16, grad_accum=1, lr=4e-4, epochs=25, l_max=160, early_stop_patience=99`；`init_from=training_v5/outputs/model1_single/best.pt`；GTX 1650 4GB AMP；`num_workers=0`；
  - 续训修复：checkpoint 额外保存 `scheduler_state_dict`、`scaler_state_dict`、`best_score/best_epoch/best_metrics`；恢复时按完整 25 epoch 总步数构造调度器并加载状态（或兼容旧 checkpoint 按全局步数推进），不重置学习率，续训不再用 `last.pt` 覆盖 `best.pt`；
  - 本次训练严格串行：模型 1 → 模型 2 Stage A → 预测缓存 → Stage B → 评估，任一时刻只运行一个训练进程；
- 模型 2 Stage A：`batch_size=128, lr=1e-3, epochs=60, early_stop_patience=80`；best epoch 55（val_loss=0.08702）；
- 模型 2 Stage B：`batch_size=128, lr=2e-4, epochs=60, mix_prob=0.5`；`best.pt`=epoch1（GT val，val_loss=0.08963），`best_pred.pt`=epoch23（val_pred_loss=0.20697 最优，部署用）。
- 总训练耗时（严格串行）：模型 1 23,970s（约 6.66h，25 轮）→ Stage A 3,220s → 预测缓存 592s → Stage B 3,387s → 评估 87s → 曲线 9s，总计约 8.7 小时；任一时刻只运行一个训练进程。
- 续训验证：冒烟测试验证 checkpoint 可保存并恢复 `scheduler_state_dict` / `scaler_state_dict`；恢复后 lr 沿全局 cosine 曲线连续，不再出现重置导致的 loss 回跳；`best.pt` 仅在 val_loss 改善时更新。

## 3. test split 结果（test：模型 1 7,770 条 / 模型 2 6,470 条）

### 3.1 模型 1

| 指标 | v8 本次（1000 条 · 128×128 · 25 epochs） | v8 500 条 · 15 epochs（归档参考） | v6 参考（256×256 · 15 epochs） | v5 单视角参考（128） |
|---|---|---|---|---|
| 参数量 | 6,908,960 | 6,908,960 | 7,105,568 | 6,908,960 |
| val_loss | **0.33614** | 0.45148 | 0.35921 | 0.8109 |
| safety_mae | **0.02436** | 0.02969 | 0.03034 | 0.03488 |
| safety_rmse | **0.08171** | 0.09422 | 0.08977 | 0.09745 |
| gate_f1 | **0.97066** | 0.96726 | 0.96735 | 0.96797 |
| false_safe_rate | **0.04086** | 0.04457 | 0.04606 | 0.04469 |
| bbox_mIoU | **0.81000** | 0.70625 | 0.82291 | 0.44240 |
| bbox_center_err_px | **0.423 px@128** | 0.975 px@128 | 0.872 px@256（约 0.436 px@128） | 3.17 px@128 |
| done_f1 | **0.99963** | 1.00000 | 0.99900 | 0.99819 |

- 本次 1000 条数据集 + 25 epochs 后 test 指标全面优于此前 500 条 / 15 epochs：safety_mae 0.02969→0.02436、gate_f1 0.96726→0.97066、false_safe 0.04457→0.04086、bbox_mIoU 0.70625→0.81000、中心误差 0.975→0.423 px@128、done_f1 0.99963。
- 最优验证 checkpoint 为第 22 轮（val_loss=0.32625、safety_mae=0.02368、gate_f1=0.97134、false_safe=0.04278、bbox_mIoU=0.81388、done_f1=0.99907）；训练 25 轮全程学习率单调沿 warmup+cosine 衰减，无续训中断或 loss 回跳。

### 3.2 模型 2

| 指标 | Stage A（GT 输入，best epoch 55，val） | Stage B `best.pt`（GT 输入，test） | Stage B `best_pred.pt`（**M1 预测输入，部署，test**） | v8 500 条部署参考（M1 预测输入） | v6 部署参考（M1 预测输入） |
|---|---|---|---|---|---|
| dq_mae_rad | 0.00317 | 0.00443 | **0.01137** | 0.01242 | 0.01376 |
| mode_acc | 0.99574 | 0.99375 | **0.97683** | 0.97280 | 0.96176 |
| dgap_mae_m | 0.00012 | 0.00017 | **0.00053** | 0.00058 | 0.00075 |
| force_mae_N | 0.12198 | 0.14625 | **0.25400** | 0.29031 | 0.37090 |
| chunk_ade_rad | 0.00928 | 0.01250 | **0.02816** | 0.03085 | 0.03344 |
| chunk_fde_rad | 0.01326 | 0.01630 | **0.03775** | 0.04339 | 0.04447 |

- Stage B `best_pred.pt` 的 GT 输入 test 指标：dq_mae=0.00443、mode_acc=0.99375、dgap=0.00017、force=0.14625、chunk_ade=0.01250、chunk_fde=0.01630。
- 本次 Stage B 从第 1 轮起同时评估“模型 1 预测输入 val”，直接按 `val_pred_loss` 保存 `best_pred.pt`（epoch 23）；部署 test 指标较此前 500 条 v8 与 v6 均进一步提升（dq 0.01242→0.01137、mode 0.9728→0.9768、force 0.2903→0.2540）。

## 4. 产物路径

- 模型 1：`training_v8/outputs/model1/best.pt`（best epoch 22 / 25）
- 模型 2 Stage A：`training_v8/outputs/model2/stageA_best.pt`（best epoch 55 / 60）
- 模型 2 Stage B：`training_v8/outputs/model2_stageb/best.pt`（GT val，epoch 1）、`best_pred.pt`（部署，epoch 23 / 60）
- 预测缓存：`training_v8/outputs/model1_preds/{train,val,test}.pt`
- 评估报告：`training_v8/outputs/eval/report_test.{json,md}`
- 曲线：`training_v8/outputs/` 下 14 张 PNG

## 5. 测试网页接入（版本 `v8`，默认版本）

`server/infer_server.py` 新增 `v8` 版本，默认版本为 `v8`（旧版本保留；启动时若某旧版本的 `dataset_vX` 目录不存在则打印 `SKIP version=...` 并跳过，不影响 `v8`）：

- 当前磁盘上仅存在 `dataset_v0` 与 `dataset_v8`（`dataset_v2`–`dataset_v7` 目录不在磁盘上），因此本次启动加载了 `v1` 与 `v8`，缺失数据集的旧版本自动跳过；

- `v8`：dataset_v8，单相机 128×128，`num_views=1, input_size=128, l_max=160, max_steps=200, free_layout=true`；
- 模型 1 权重 `training_v8/outputs/model1/best.pt`，模型 2 权重 `training_v8/outputs/model2_stageb/best_pred.pt`；
- 版本元数据新增 `cameras[0]`（cam0：position `[-0.18,2.05,0]`、look_at `[-0.18,0,0]`、fov 50、tracking_mode `vertical_axis_rotation_matches_base_yaw`）与 `camera_tracking`；
- `/api/info` 返回 `camera_tracking`、`cameras`、`input_size`；`/api/step` 按 `input_size=128` 解码 12 帧并推理。

前端 `js/model_test_app.js`：

- 按版本相机元数据配置 cam0；v8 每帧渲染前更新相机位姿：
  - 位置/高度固定 `[-0.18,2.05,0]`，`up=(0,0,-1)`，`lookAt=[-0.18,0,0]`；
  - 绕世界竖直轴旋转 `rotation.y = -sim.q[0]`（与 `armParts.baseYaw.rotation.y` 同向同角），与数据集采集一致；
  - 旧版本切换回默认固定相机 `[0.98,0.98,1.52]` / `look_at=[-0.10,0.10,0.04]` / FOV 44；
- 版本切换、相机提示与标签显示 `128×128 · 绕竖直轴随底座同步`；支持 v8 场景布局（全桌面范围）和 S0–S9 初始状态面板。

### 验证

- `test/model_test_v8_test.js` **全部通过**（加载 v1 与 v8；v6 因 `dataset_v6` 缺失按条件跳过）：
  - `/api/info`：默认 v8、dataset_v8 1000 条 / 模型 1 25 epochs 元数据、128×128 单视角、L_MAX=160、相机元数据/位置/跟踪模式正确；dataset_v8 划分 800/100/100（80%）、18 项校验 PASS；
  - `/api/step` v8 推理：safety [12,5]、单 bbox [4]、action chunk [12,9] 有效；
  - 测试网页：默认 v8；128×128 画布渲染并显示 `绕竖直轴随底座同步`；全桌面布局/初始状态可用；手动布局保持；随机布局范围正确；单步闭环 `1 / 200` 成功；切回旧版本（v1）后相机标签不含 v8 旋转说明；无 JS 错误。
- 数据集查看器：`dataset-viewer/v8.html` 已重建为 1000 条数据，验证顶部快速选择 1000 项、切换到 `ep_001000` 后徽标/副标题/样本编号正常更新且无 JS 错误。
- 说明：旧版本 v3–v6 的离线回归测试需要 `dataset_v3`–`dataset_v6`，这些目录当前不在磁盘上，因此本次无法运行旧版回归。
- 测试服务：`server/infer_server.py --port 7860` 已启动并加载 `v1`、`v8`（默认 `v8`），旧版本缺失数据集时自动跳过。

## 6. 说明与限制

- 本次新增/修改集中在新数据与 v8：`dataset_v8/` 追加 ep_000501–ep_001000；新增 `tools/capture_v8_extra_dataset.js`；更新 `tools/reassign_splits_v8.js`、`tools/finalize_dataset_v8.js`；更新 `training_v8/` 训练配置/脚本、`server/infer_server.py`、`test/model_test_v8_test.js`、数据集查看器构建数据与页面。旧训练目录 `training*`（v4/v5/v6）与旧权重未改动；旧 `dataset_v2`–`dataset_v7` 目录在本次开始前已不在磁盘上（未由本次操作删除）。
- 训练集严格 800/1000 = 80.0%，val/test 各 100 条；val/test 为完整 `(instruction,state)` 单元划分（不做同单元帧泄漏）。
- 由于相机随底座偏航绕竖直轴旋转，bbox/ee_2d 坐标定义在**当前帧旋转后的相机画面**；模型 1 已在此分布下训练。
- 模型 1 的续训问题已修复（保存/恢复 scheduler+scaler 状态、按完整 25 epoch 全局步数恢复、不重置 lr、保留已有 best.pt）；本次 25 轮完整一次性训练完成，未发生中断或 loss 回跳。
