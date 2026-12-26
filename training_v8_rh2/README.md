# training_v8_rh2 — 预测 horizon=2 的短时域模型 2（每 2 步重规划）

本目录不修改旧目录；从 `training_v8_rh/outputs/model2_rh/best_pred.pt`（horizon=4）迁移到 `horizon=2`，训练完成后网页新增版本 `v8_rh2`。

## 1. 设计

- 模型 2 预测 horizon = **2 步 = 0.5 秒**；
- 每次执行 **exec_horizon = 2 步 = 0.5 秒**后强制重新规划；
- 每一步仍运行模型 1（12 步 safety/bbox/done），安全均值 <0.95 可提前触发重规划；
- 数据：`dataset_v8` 的 500 条子集（`training_v8_ft500/subset_500.json`：train 400 / val 50 / test 50 = 80%/10%/10%）；
- 输入不变：`state_hist[12,43]` + 模型 1 `safety[12,5]` + `bbox[4]`；
- 输出：`[B, 2, 9]`（Δq4 + 夹爪模式 3 + Δgap + F_target）；
- 初始化：从 `training_v8_rh/outputs/model2_rh/best_pred.pt` 部分加载：125 个张量直接加载，`future_queries[:2]` / `horizon_pos[:2]` 适配，missed=0；
- 训练：40 epochs，500 子集，`mix_prob=0.5`（GT + 新模型 1 预测缓存），4 项损失同模型 2。

## 2. 产物

- 脚本：`train_model2_rh2.py`、配置：`configs/model2_rh2.yaml`
- 训练日志：`logs/train_model2_rh2.log`
- 权重：`outputs/model2_rh2/best_pred.pt`（best_pred epoch **23**，val_pred_loss=0.10103）
- GT val 最优：`outputs/model2_rh2/best.pt`（best epoch 7，val_loss=0.08398）
- 评估：`outputs/eval/report_test_rh2.{json,md}`

## 3. test split 评估（50 条 Episode / 3,241 样本，horizon=2）

| 输入 | loss | dq_mae_rad | mode_acc | dgap_mae_m | force_mae_N | chunk_ade_rad | chunk_fde_rad |
|---|---:|---:|---:|---:|---:|---:|---:|
| GT 输入 | 0.08436 | 0.00238 | 0.99580 | 0.00013 | 0.08207 | 0.00587 | 0.00593 |
| 新模型 1 预测输入（部署） | 0.10256 | 0.00452 | 0.99176 | 0.00021 | 0.09781 | 0.01108 | 0.01258 |

对比 `training_v8_rh` 的 horizon=4（预测输入）：dq 0.00683、mode_acc 0.99029、force 0.11251、chunk_ade 0.01660、chunk_fde 0.02193。注意两者 horizon 不同，chunk 指标不能完全横比；但在 2 步可执行范围内误差更低。

## 4. 网页接入

- `server/infer_server.py` 新增版本 **`v8_rh2`**：
  - 模型 1：`training_v8_ft500/outputs/model1/best.pt`
  - 模型 2：`training_v8_rh2/outputs/model2_rh2/best_pred.pt`
  - `action_horizon=2`、`exec_horizon=2`、`rolling_horizon=true`
  - 其余同 v8：`dataset_v8`、128×128、L_MAX=160、max_steps=200、相机与布局一致
- 前端按 `exec_horizon` 截取动作块，`v8_rh2` 执行 2 步后触发重规划；
- 服务启动后打开 `http://127.0.0.1:7860/model-test.html`，版本下拉选择 **`v8_rh2 预测2步`**。

## 5. 验证

`test/model_test_v8_rh2_test.js` 全部通过：`/api/info` 中 `action_horizon=2 / exec_horizon=2`、`/api/step` 返回 2 步 chunk、网页切换、128×128 相机、单步执行、动作块表 2 行、无 JS 错误。
