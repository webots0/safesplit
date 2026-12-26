# v5 数据集与单视角 / 双视角模型训练、测试对比文档

本次任务新建 `dataset_v5/` 与 `training_v5/`，旧 `dataset_v0/v2/v3/v4`、旧 `training/` 训练脚本与旧权重全部保留未改动。

## 1. 数据集 `dataset_v5`（500 条 · L_MAX=160 · 全桌面可达范围）

### 1.1 规模与划分

- **500 条 Episode** = 10 条固定指令 × 10 个机械臂初始状态分区 S0–S9 × 每个组合 5 条；
- 每个 `(instruction_id, initial_state_id)` 组合为 **3 train / 1 val / 1 test**，共 **train 300 / val 100 / test 100**；
- 41,890 帧索引（每帧对侧双相机 2 张 128×128 PNG，合计 83,780 张图像）；
- 36,390 个决策样本（train 21,853 / val 7,263 / test 7,274）；
- 500/500 Episode 全部成功；`dataset_v5/stats/validation_report.json` **14 项检查全部 PASS**；
- 最大任务决策步数 **102**（+ tail 12 帧，最大总帧数 113），全部 ≤ **L_MAX=160**，完整动作历史不截断。

### 1.2 两台对侧固定相机

| 相机 | 位置 | look_at | FOV | 说明 |
|---|---|---|---|---|
| cam0 | `[0.98, 0.98, 1.52]` | `[-0.10, 0.10, 0.04]` | 44° | 原固定相机（前右上方）；单 box 输出与 state 2D 投影坐标系 |
| cam1 | `[-0.55, 1.20, -1.45]` | `[-0.05, 0.10, 0.05]` | 44° | 新增固定相机（后左上方，与 cam0 分处工作区对侧）；仅作为模型 1 额外视觉输入 |

### 1.3 全桌面机械臂可达范围

目标位置与放置位置不再限制在原来的 `x∈[-0.02,0.10], z∈[-0.08,0.07]` / `place z∈[0.16,0.27]`，改为在桌面机械臂可达区域内拒绝采样：

- 边界框：`target_x / place_x ∈ [-0.88, 0.18]`，`target_z / place_z ∈ [-0.41, 0.41]`；
- 约束：`solveIK` 在抓取高度 `y=0.05` 与抬升高度 `y=0.18` 的 IK 误差 ≤ 0.002 m；距底座中心 `r≥0.20` 且 `r≤0.65`；目标/放置区 cam0、cam1 画面内可见；初始机械臂姿态不遮挡目标（cam0 可见率 ≥0.72、cam1 可见率 ≥0.08）；目标与放置区距离 ≥0.10 m；target→place 线段避开底座与障碍物/干扰物；
- 实测目标覆盖 `x∈[-0.760, 0.176]`、`z∈[-0.403, 0.409]`；放置区覆盖 `x∈[-0.776, 0.179]`、`z∈[-0.410, 0.410]`；500 个初始工具位姿全部唯一、IK 误差 0；
- `move` 任务由原来的固定 `+z` 推物改为 **夹持-水平拖动-释放**（`js/robot_v5.js`），因此目标与放置位置可在整个可达桌面任意配对（不要求同一 x / +z 方向）；`pick` 任务仍为抓起-搬运-下放。

`L_MAX` 从 96 改为 **160**（40 秒动作历史）；模型 1 动作历史编码器、数据集加载、测试页动作历史数组和后端 `/api/step` 校验均已同步为 160；旧 v1–v4 版本仍使用各自 l_max=96。

## 2. 训练代码 `training_v5/`

| 文件 | 说明 |
|---|---|
| `dataset_v5.py` | v5 数据读取；模型 1 单视角返回 `video [12,3,128,128]`，双视角返回 `[12,2,3,128,128]`；bbox 仍只有 cam0 单框 |
| `model1_single.py` | `SafetyWorldModelV5`：单视角模型 1；新增 16×16 高分辨率 bbox 分支 + 256 网格空间位置编码 |
| `model1_multiview.py` | `SafetyWorldModelMultiView`：双视角模型 1（共享 CNN + view embedding + 逐时刻跨视角融合），同样使用 16×16 cam0 bbox 分支 |
| `configs/` | `data.yaml`、`model1_single.yaml`、`model1_dual.yaml`、`model2.yaml`、`model2_stageb_single.yaml`、`model2_stageb_dual.yaml` |
| `train_model1_v5.py` | 按配置 `num_views=1/2` 训练单/双视角模型 1；支持 `--resume`、按 `val_loss` 选 best、支持 `init_from` 热启动 |
| `train_model2_v5.py` | 模型 2 Stage A（结构/输入输出不变，L_MAX 不影响模型 2 输入） |
| `cache_model1_preds_v5.py` | 缓存单/双视角模型 1 的 safety/bbox 预测 |
| `finetune_model2_v5.py` | 模型 2 Stage B（分别混合单/双视角模型 1 预测输入微调） |
| `evaluate_v5.py` | test split 离线评估 |
| `build_frame_cache_v5.py` | 双视角帧缓存（cam0/cam1 各 2.06GB） |
| `run_v5_pipeline.py` | 全流程流水线 |
| `plot_curves_v5.py` | 训练曲线绘制（单/双模型 1、Stage A、Stage B、对比曲线） |
| `outputs/` | 全部模型权重、预测缓存、评估报告、22 张曲线 |

### 训练配置

- 模型 1 单视角与双视角分别训练：
  - 参数：单视角 6,908,960；双视角 7,173,152；
  - `batch_size=16, grad_accum=1, lr=4e-4, epochs=4, l_max=160, frame_stride=1`；
  - 热启动：单视角从 v3 单视角 `training/outputs_v3/model1/best.pt`（167 个张量匹配，2 个因 L_MAX 改变按前 96 项适配，新 16×16 bbox 分支随机初始化）；双视角从 v4 双视角 `training_v4/outputs/model1/best.pt` 以相同方式热启动；
  - 选模：按验证集总损失 `val_loss` 选择 best（best epoch 均为 4）。
- 模型 2 Stage A（单/双共享）：`batch_size=128, lr=1e-3, epochs=40`，best epoch 39；
- 模型 2 Stage B：单视角 14 轮（best epoch 13）、双视角 14 轮（best epoch 14），`lr=2e-4, mix_prob=0.5`；
- 硬件/耗时（GTX 1650 4GB）：4 分片采集约 17 分钟；帧缓存 184s；模型 1 单视角 1558s、双视角 2356s；Stage A 859s；单/双预测缓存 290s / 499s；两路 Stage B 各约 314s；两路评估约 90s / 120s。

## 3. 产物路径

- 单视角模型 1：`training_v5/outputs/model1_single/best.pt`（best epoch 4）
- 双视角模型 1：`training_v5/outputs/model1_dual/best.pt`（best epoch 4）
- 共享模型 2 Stage A：`training_v5/outputs/model2/stageA_best.pt`（best epoch 39）
- 单视角模型 2 Stage B：`training_v5/outputs/single/model2_stageb/best.pt`（best epoch 13）
- 双视角模型 2 Stage B：`training_v5/outputs/dual/model2_stageb/best.pt`（best epoch 14）
- 预测缓存：`training_v5/outputs/single/model1_preds/`、`training_v5/outputs/dual/model1_preds/`
- 评估报告：`training_v5/outputs/single/eval/report_test.{json,md}`、`training_v5/outputs/dual/eval/report_test.{json,md}`
- 曲线：`training_v5/outputs/model1_single/model1_*.png`、`model1_dual/model1_*.png`、`model2/model2_stageA_*.png`、`single/model2_stageb/*.png`、`dual/model2_stageb/*.png`、`single/dual/model2_stageA_vs_stageB_val_loss.png`

## 4. test split 结果对比（dataset_v5 test：模型 1 7,274 条 / 模型 2 5,974 条）

### 4.1 模型 1

| 指标 | v5 单视角 | v5 双视角 | v3 参考（2000 条单视角） | v4 参考（500 条双视角） |
|---|---|---|---|---|
| 参数量 | 6,908,960 | 7,173,152 | 6,802,208 | 7,066,400 |
| safety_mae | **0.03488** | 0.03799 | 0.01865 | 0.02100 |
| safety_rmse | **0.09745** | 0.10612 | 0.05512 | 0.05959 |
| gate_f1 | 0.96797 | **0.97008** | 0.92911 | 0.90773 |
| false_safe_rate | 0.04469 | **0.03806** | 0.11481 | 0.15694 |
| bbox_miou | **0.44240** | 0.41127 | 0.90943 | 0.82065 |
| bbox_center_err_px | **3.17** | 3.93 | 0.245 | 0.514 |
| done_f1 | 0.99819 | **0.99839** | 0.99707 | 0.99900 |

结论：在全桌面可达范围 + 500 条数据下，两套模型的门控指标很好（gate_f1≈0.97、false_safe<0.045），但 **bbox 定位显著变难**（目标仅约 4~8 px、位置覆盖整个桌面且经常被机械臂/物体遮挡），单视角 bbox_mIoU 0.442 高于双视角 0.411；双视角 safety/gate 略优，单视角 safety/bbox 略优，没有出现双视角全面领先（对侧 cam1 与当前 bbox/训练轮数下，第二视角收益被数据量与训练预算抵消）。

### 4.2 模型 2

| 指标 | 单视角 Stage A（GT 输入） | 双视角 Stage A（GT 输入） | 单视角 Stage B（M1 预测输入） | 双视角 Stage B（M1 预测输入） |
|---|---|---|---|---|
| dq_mae_rad | **0.0064** | 0.0067 | 0.0137 | **0.0127** |
| mode_acc | 0.9888 | **0.9891** | 0.9658 | **0.9684** |
| dgap_mae_m | 0.0003 | 0.0003 | 0.0007 | 0.0007 |
| force_mae_N | 0.1886 | 0.1872 | 0.3253 | **0.3025** |

结论：Stage A 两者接近（单视角 dq 略好）；Stage B 在模型 1 预测输入下，双视角版本的 dq/mode/force 都略优于单视角。整体模型 2 指标弱于 v3/v4（v4 Stage B dq=0.00475），原因是：dataset_v5 的目标/放置范围扩大到全桌面、move 改为夹持拖动、轨迹更长；模型 2 无视觉输入，只有 500 条数据和固定容量，任务难度显著提高。

## 5. 测试网页接入与验证

`server/infer_server.py` 的 `VERSIONS` 新增：

- `v5_single`：单视角模型（cam0），权重 `training_v5/outputs/model1_single/best.pt` + `training_v5/outputs/single/model2_stageb/best.pt`；
- `v5_dual`：双视角模型（cam0+cam1 对侧），权重 `training_v5/outputs/model1_dual/best.pt` + `training_v5/outputs/dual/model2_stageb/best.pt`；
- 默认版本 `v5_dual`；v1/v2/v3/v4 仍可选择。

前端 `model-test.html` / `js/model_test_app.js`：

- v5 版本支持「初始状态 S0–S9 / 手动工具位姿」面板；
- v5 场景布局范围更新为全桌面可达范围 `x∈[-0.88,0.18], z∈[-0.41,0.41]`，前端拒绝采样与后端配置一致；move 任务不再强制 x 对齐/`+z` 方向；手动输入按可达圆/底座避让钳制；
- 动作历史数组长度按版本 `l_max` 动态（v5 = 160；v1–v4 = 96），后端 `/api/step` 按版本校验 `action_hist [l_max,9]`；测试页 `MAX_STEPS` 对 v5 为 200；
- `cam1` 位姿从后端版本 `cameras` 元数据读取：v4 使用前左视角、v5 使用后左对侧视角；v5_single 只显示 cam0，v5_dual 同时显示 cam0+cam1；
- 单 box 仍固定为 cam0 坐标系，cam1 只作模型 1 输入；
- 修复了手动布局输入框逐字段 `change` 触发重复钳制的问题（改为回车或点击应用才应用）。

### 验证结果

- `test/model_test_v5_test.js` 全部通过：v1–v4 与 v5_single/v5_dual 版本列表、v5 `l_max=160`/`num_views`/全桌面范围、`/api/step` 双视角与单视角 hist_len=160、旧 v4 按 l_max=96 推理、网页默认 v5_dual、cam1 对侧位姿、单/双视角切换、手动扩展范围布局、随机布局范围、单步闭环、无 JS 错误；
- `test/model_test_v4_test.js`、`test/model_test_v3_test.js` 回归通过（旧版本仍可切换使用）；
- **闭环成功率限制（如实记录）**：使用 v5 两套模型在测试页 `速度=连续`、默认中心布局（目标 (0.03,0)、放置区 (0.03,0.20)）对 10 条指令各跑一次，单视角与双视角最新一轮均 **0/10 成功**；此前随机布局/模型 2 加训前的一轮单/双视角各 1/10 成功。失败主要原因是模型 1 在 500 条全桌面数据下 bbox 中心误差 3~4 px（约 4~5 cm），模型 2 在模型 1 预测输入下 dq_mae≈0.013 rad 累积后夹爪偏离目标/放置区，任务无法满足物理判据。模型 1 安全/门控与 done 判定准确（done_f1≈0.998），但闭环控制精度仍需更多数据/训练轮次或更强视觉/动作模型才能提升。
- 旧 `dataset_v0/v2/v3/v4`、旧 `training/outputs*` 与旧模型权重未改动。

## 6. 后续改进建议（基于本次对比）

1. 全桌面范围下 bbox 目标只有 4~8 px，建议提高模型 1 视觉分辨率/引入更强的局部检测头或增加训练数据到 1500~2000 条；
2. 模型 1 目前仅训练 4 轮（warm start），val_loss 仍在下降；增加轮数可进一步提升 bbox 到可用精度；
3. 模型 2 对长距离/全桌面动作回归能力受限，可增大 d_model / 训练轮数，并增加按任务与区域分层的评估；
4. 双视角在当前 cam1 对侧视角下对 safety/gate 有收益，但 bbox 仍以 cam0 为主，可尝试跨视角 bbox 融合或让 cam1 提供更高分辨率目标特征。
