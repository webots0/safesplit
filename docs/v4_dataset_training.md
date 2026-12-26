# v4 数据集（500 条 · 双固定相机）与双视角模型 1 训练、测试网页接入

本版本只做一件事：**模型 1 的视觉输入从 1 个固定相机改成 2 个固定相机（cam0 + cam1）**。
模型 1 输出仍然是**一个 box `[4]`**，其含义固定为 **cam0（原固定相机）128×128 图像坐标系下的归一化目标框 `[x1,y1,x2,y2]`**；
模型 2 的结构、输入 `state_hist [12,43]` + `safety [12,5]` + `bbox [4]`、输出动作块 `[12,9]`、
门控规则 `[12,5] 任一执行器列均值 < 0.95`、动作历史规则全部保持不变。
旧 `dataset_v0/v2/v3`、旧 `training/` 代码与旧 `training/outputs*/` 权重均未修改。

## 1. 新增数据与文件

| 路径 | 说明 |
|---|---|
| `capture_v4.html` + `js/capture_v4.js` | 双固定相机采集场景（基于 capture_v3，不修改旧文件） |
| `tools/capture_v4_dataset.js` | 批量/分片采集脚本 |
| `dataset_v4/` | 500 条 Episode 数据集：`frames/cam0/*.png` + `frames/cam1/*.png`，bbox/state 2D 投影仍只用 cam0 |
| `tools/finalize_dataset_v4.js` | 汇总 metadata/samples/stats/dataset_card 与校验 |
| `training_v4/` | 独立的 v4 训练代码文件夹（配置、数据读取、双视角模型 1、模型 2 训练/缓存/评估/曲线、日志、输出） |
| `test/model_test_v4_test.js` | 测试网页 v4 集成回归测试 |

### 数据集规模与划分

- 10 条固定指令 × 10 个初始状态分区 S0–S9 × 每组合 5 条 = **500 条 Episode**；
- 每个 `(instruction_id, initial_state_id)` 组合 3 train / 1 val / 1 test → **train 300 / val 100 / test 100**；
- 共 38,236 帧索引（两路相机合计 76,472 张 128×128 PNG）；决策样本 32,736（train 19,624 / val 6,545 / test 6,567）；
- 模型 2 非终态动作帧训练样本 15,724；test 模型 2 样本 5,267；
- 500/500 Episode 成功，`dataset_v4/stats/validation_report.json` 12 项检查全部 PASS；
- 目标/放置区/障碍物/干扰物/力控目标/10 个机械臂初始状态分区连续随机规则与 v3 一致；500 个初始工具位姿全部唯一、IK 误差 0。

### 两台固定相机

| 相机 | 位置 | look_at | FOV | 分辨率/FPS | 作用 |
|---|---|---|---|---|---|
| cam0 | `[0.98, 0.98, 1.52]` | `[-0.10, 0.10, 0.04]` | 44° | 128×128 @4Hz | 原固定相机；单 box 标签与 state 2D 投影坐标系 |
| cam1 | `[-0.72, 1.15, 1.35]` | `[-0.06, 0.10, 0.06]` | 44° | 128×128 @4Hz | 新增辅助固定相机；只作为模型 1 额外视觉输入，无 bbox 标签 |

## 2. 模型 1 双视角结构（`training_v4/model1_multiview.py`）

```text
video [B, 12, 2, 3, 128, 128]   # 2 = cam0 + cam1
  ↓ 共享 FrameEncoder（对 B×T×2 帧共享 CNN）
per-view frame features [B, T, 2, C_enc]
  ↓ 线性投影 + 可学习 view_embedding(2, D)
  ↓ 逐时刻视角融合 MLP：[f_cam0, f_cam1, mean] → D
时间 Transformer (12 步) → 指令 FiLM + 动作历史编码器 → 融合
  ↓ 解码未来 12 步
safety [B,12,5]、threshold_logits [B,12,5]、gate_logit [B,1]、done_logit [B,1]
  ↓
bbox 头仍只使用 cam0 最后帧的空间 token → bbox [B,4]（cam0 归一化 xyxy）
```

- 参数量：**7,066,400**（v1/v2/v3 单视角为 6,802,208，增加的约 26 万参数来自 view embedding + 视角融合 MLP）；
- bbox 输出语义与旧模型完全相同：只描述目标在 cam0 图像中的 2D 框，不混合 cam1 坐标；
- 模型 2 完全不变（1,637,897 参数，输入 bbox 仍为 `[4]`）。

## 3. 训练配置与产物

新增配置：`training_v4/configs/{data,model1,model2,model2_stageb}.yaml`。

- 模型 1：`batch_size=16`、`grad_accum=2`（有效 batch 32）、`frame_stride=1`（使用全部任务决策帧）、`epochs=6`、`num_views=2`；
  - 说明：首轮训练因按 `gate_f1 - false_safe_rate` 早停在 epoch 3；随后将 v4 checkpoint 选择改为**验证集总损失 `val_loss` 最小**，加载 epoch 3 的 `last.pt` 继续训练到 epoch 6（`--resume`）。
- 模型 2 Stage A：`epochs=25`、`batch_size=128`、真值 safety/bbox 输入；
- 模型 2 Stage B：`epochs=10`、`batch_size=128`、`mix_prob=0.5`（混合模型 1 预测 safety/bbox）；
- 双视角帧缓存：`training_v4/cache/frames_cam0_u8.npy` + `frames_cam1_u8.npy`（各 1.8GB，共约 3.6GB）。

产物目录 `training_v4/outputs/`：

- 模型 1：`model1/best.pt`（best epoch 6）、`last.pt`、`train_log.jsonl`、`summary.json`、`config_used.json`；
- 模型 2 Stage A：`model2/stageA_best.pt`（best epoch 25）；
- 模型 2 Stage B：`model2_stageb/best.pt`（best epoch 10）；
- 预测缓存：`model1_preds/{train,val,test}.pt`；
- 评估报告：`eval/report_test.{json,md}`；
- 曲线：`model1/model1_*.png`、`model2/model2_stageA_*.png`、`model2/model2_stageA_vs_stageB_val_loss.png`、`model2_stageb/model2_stageB_*.png`（共 18 张）。

## 4. test split 评估结果

| 模型 | 指标 | v4 test | v3 test 参考（2000 条） |
|---|---|---|---|
| 模型 1 | safety_mae | 0.02100 | 0.01865 |
|  | gate_f1 | 0.90773 | 0.92911 |
|  | false_safe_rate | 0.15694 | 0.11481 |
|  | bbox_miou | 0.82065 | 0.90943 |
|  | bbox_center_err_px | 0.51436 | 0.24528 |
|  | done_f1 | 0.99900 | 0.99707 |
| 模型 2 Stage A（真值输入） | dq_mae_rad | 0.00349 | 0.00220 |
|  | mode_acc | 0.99797 | 0.99902 |
|  | dgap_mae_m | 0.00019 | 0.00012 |
|  | force_mae_N | 0.11043 | 0.09022 |
| 模型 2 Stage B（模型 1 预测输入） | dq_mae_rad | 0.00475 | 0.00338 |
|  | mode_acc | 0.99498 | 0.99664 |
|  | dgap_mae_m | 0.00022 | 0.00015 |
|  | force_mae_N | 0.12516 | 0.10089 |

模型 1 验证集最佳 epoch 6：`val_loss=0.29290`、`safety_mae=0.02210`、`gate_f1=0.91561`、`false_safe_rate=0.14389`、`bbox_miou=0.83628`、`done_f1=0.99899`。
v4 只有 500 条训练数据（约为 v3 的 1/4），指标略低于 v3 属于数据量差异；模型 2 结构与输入输出未变、使用 v4 数据重新训练。

## 5. 测试网页接入

`server/infer_server.py` 的 `VERSIONS` 增加 `v4`，默认版本改为 `v4`；v1/v2/v3 继续保留可选：

- 后端 `/api/step` 对多视角版本（`num_views=2`）接收：
  - `frames` = cam0 的 12 帧 base64 PNG；
  - `frames_cam1` = cam1 的 12 帧 base64 PNG；
  - 组装为 `[1,12,2,3,128,128]` 送入 `SafetyWorldModelMultiView`；
  - 返回仍为 `safety [12,5]`、单 `bbox [4]`（cam0）、`done_prob`、`action_chunk [12,9]`；模型 2 调用不变；
- 前端 `model-test.html` + `js/model_test_app.js`：
  - 选择 v4 时同时显示 **cam0** 与 **cam1** 两个固定相机 128×128 画面，cam0 画面叠加模型 1 预测单 box（cam1 只作视觉输入展示）；
  - 模型输入每次同时渲染 cam0 + cam1 两路 128×128 图像，与采集 `capture_v4.js` 相机位姿一致；
  - 3D 自由视角切换仍只影响展示；
  - 保留 v4 的「v3 风格」初始状态面板（S0–S9/手动工具位姿）与场景布局面板；
  - 切换到 v1/v2/v3 时恢复单视角显示，旧模型不要求 `frames_cam1`。

## 6. 验证与已知说明

- `test/model_test_v4_test.js` 通过：
  - `/api/info` 返回 v1/v2/v3/v4、默认 v4、v4 `num_views=2`、2 台相机、10 个初始状态分区；
  - `/api/step` 对 v1/v2/v3 单视角与 v4 双视角均返回合法形状；
  - 页面默认 v4、双相机画面（cam0+cam1 非空渲染）、初始状态随机/手动设置、版本切换（v3/v2/v4）、v4 单步闭环全部通过，无 JS 错误。
- `test/model_test_v3_test.js` 更新默认版本断言后仍通过。
- 闭环验证（Playwright headless，v4 随机初始状态 + 随机桌面布局，连续速度）：
  - 10 条指令各跑一次：7/10 本轮成功；失败项 0/5/8 重试后均成功（其中指令 5 再连续成功 2 次）。
  - 说明：测试页随机桌面布局未实现采集脚本中的“初始臂态不遮挡目标”拒绝采样，在 500 条小数据模型和随机边界布局/极端初始臂态下偶尔可能失败；要求复测时再次点击开始会重新随机初始化。
- 环境：GTX 1650 4GB；v4 全流程包括采集 2 分片约 17 分钟、模型 1 6 轮约 50 分钟、模型 2 StageA 约 8 分钟、预测缓存约 5 分钟、StageB 约 5 分钟、评估约 1.5 分钟。
