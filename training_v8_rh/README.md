# training_v8_rh — 滚动时域（Receding Horizon）模型 2 训练与网页接入

本目录不修改旧 `training_v8/`、`training_v8_ft500/` 的权重与脚本；训练一个预测更短动作块的模型 2，并在测试网页新增版本 `v8_rh`。

## 1. 滚动时域设计

- 模型 2 输出动作块 horizon = **4 步 = 1.0 秒**（4Hz，每步 0.25s）；
- 网页执行时只执行前 **exec_horizon = 2 步 = 0.5 秒**，随后强制重新调用模型 2（`chunkExhausted`）重新规划；
- 每一步仍运行模型 1，若门控判断任一执行器安全均值 < 0.95 可提前触发模型 2 重规划；
- 相比原来预测 12 步并顺序执行 12 步的开环方式，缩短了开环执行长度，降低误差累计。

## 2. 数据与输入输出

- 数据：`dataset_v8` 的 500 条子集 `training_v8_ft500/subset_500.json`
  - `ep_000001–ep_000500`：train 400 / val 50 / test 50 = 80% / 10% / 10%；
- 输入（不变）：
  - `state_hist [B,12,43]`
  - 模型 1 预测 `safety [B,12,5]`
  - 模型 1 预测 `bbox [B,4]`
- 输出：
  - `dq [B,4,4]`（标准化 Δq1..4）
  - `mode_logits [B,4,3]`
  - `dgap [B,4,1]`
  - `force [B,4,1]`（Softplus 非负）
- 训练输入仍混合 GT 与模型 1 预测缓存（`mix_prob=0.5`），缓存目录 `training_v8_ft500/outputs/model1_preds_1000/` 按 500 子集过滤使用；
- 初始化：从 `training_v8_ft500/outputs/model2_stageb/best_pred.pt`（horizon=12）部分加载：125 个张量直接加载，`future_queries` 和 `horizon_pos.pos` 取前 4 步适配（`loaded=125 adapted=2 missed=0`）。

## 3. 配置与训练

- 脚本：`train_model2_rh.py`
- 配置：`configs/model2_rh.yaml`
- 训练：40 epochs，batch 128，`lr=2e-4`，warmup+cosine，`label_smoothing=0.02`，同原模型 2 四项损失（dq + mode + gap + force）；
- 产物：`outputs/model2_rh/`
  - `best.pt`：GT val loss 最优（best epoch **15**）
  - `best_pred.pt`：模型 1 预测输入 val loss 最优（best_pred epoch **23**，部署权重）
  - `summary.json`、`train_log.jsonl`、`config_used.json`

## 4. test split 评估（500 子集 test 50 条 / 3,241 有效样本，预测 4 步）

报告：`outputs/eval/report_test_rh.{json,md}`

| 输入 | loss | dq_mae_rad | mode_acc | dgap_mae_m | force_mae_N | chunk_ade_rad | chunk_fde_rad |
|---|---:|---:|---:|---:|---:|---:|---:|
| GT 输入 | 0.08641 | 0.00284 | 0.99597 | 0.00013 | 0.08148 | 0.00716 | 0.00825 |
| 新模型 1 预测输入（部署） | 0.12326 | 0.00683 | 0.99029 | 0.00026 | 0.11251 | 0.01660 | 0.02193 |

注：这是 4 步 horizon 的指标，与旧 12 步 horizon 的 chunk 指标不是同一 horizon，不能直接横比。

## 5. 测试网页接入

- `server/infer_server.py` 新增版本 **`v8_rh`**（保留旧 `v8`、`v8_ft500` 以及已有 v9 版本；默认版本未改动，仍为当前服务默认）：
  - 模型 1：`training_v8_ft500/outputs/model1/best.pt`
  - 模型 2：`training_v8_rh/outputs/model2_rh/best_pred.pt`
  - `action_horizon=4`、`exec_horizon=2`、`rolling_horizon=true`
  - 单相机 128×128、L_MAX=160、max_steps=200，相机/布局/初始状态与 v8 相同
- 服务端 `/api/step` 支持模型 2 动态输出长度（从模型输出读取 horizon），不再写死 12；
- 前端 `js/model_test_app.js` 支持按 `exec_horizon` 截取动作块；`v8_rh` 每次只执行前 2 步，之后触发重规划；
- 启动服务后打开 `http://127.0.0.1:7860/model-test.html`，在版本下拉选择 **`v8_rh 滚动时域`** 测试。

## 6. 运行命令

```bash
# 训练（已完成）
python -u training_v8_rh/train_model2_rh.py \
    --config training_v8_rh/configs/model2_rh.yaml

# 评估
python -u training_v8_rh/evaluate_model2_rh.py

# 网页回归测试（需服务已启动）
node test/model_test_v8_rh_test.js
```

测试结果：`test/model_test_v8_rh_test.js` 全部通过（包含 `/api/step` 返回 chunk 长度 4、网页选择 v8_rh、渲染 128×128 相机、单步执行、动作块表 4 行、无 JS 错误）。
