# training_v8_pure_base_rest500 — 用剩余 500 组数据继续训练 v8_pure_base

数据集共 1000 组（`ep_000001–ep_001000`）。此前 `v8_pure_base` 使用前 500 组
（`ep_000001–ep_000500`）。本目录使用剩余 500 组（`ep_000501–ep_001000`），
在新目录保留全部旧文件不动。

## 1. 剩余 500 组划分

`subset_rest500.json` 沿用 first_500 的 `instruction_id × initial_state_id` 单元划分：

- 总剩余：500 组（`ep_000501–ep_001000`）
- train：400 组（80 个组合 × 5 条）
- val：50 组（10 个组合 × 5 条，`state_id == instruction_id`）
- test：50 组（10 个组合 × 5 条，`state_id == (instruction_id + 5) % 10`）

模型 1 仍使用现有 `training_v8_2box/outputs/model1_2box/best.pt`（不重新训练模型 1），
本目录仅为其对剩余 500 组生成双框/safety 预测缓存：
`outputs/model1_preds_rest500/{train,val,test}.pt`。

## 2. 继续训练方式

- 初始化：`training_v8_pure_base/outputs/model2_pure_base/best_pred.pt`
- 保持 `v8_pure_base` 结构：base / transport 分支冻结，训练 grasp_head
- 数据：剩余 500 组的 phase=1/2 抓取帧 + 同配置反事实/合成增强
- 训练：100 epochs，lr=1e-3，warmup 5%，cosine 衰减，按 val_pred `dq_mae` 保存最优
- 可训练参数：79,634
- 输出：`outputs/model2_pure_base_rest500/best_pred.pt`

训练日志：`logs/train_model2_base_rest500.log`

### 训练结果

- 训练样本：41,441（剩余 400 组中的 phase=1/2 帧 + 5× 合成/反事实增强）
- 验证样本：850
- 最优 epoch：**80**
- 最优 `val_pred dq_mae`：**0.00876 rad**（原 `v8_pure_base` 为 0.00877 rad）
- 最优 `val_pred mode_acc`：0.9700
- 训练 loss 直至第 100 轮仍缓慢下降（0.2364 → 0.2200），验证指标在 70–100 轮间在
  0.00876–0.00893 附近波动，属于基本平台化。

## 3. 离线评估（剩余500组 test，882 个抓取帧）

报告：`outputs/eval/report_test_base.json`

| 输入 | 模型 | dq_mae_rad | mode_acc | chunk_ade_rad |
|---|---|---:|---:|---:|
| 模型1预测 bbox | 完整 `v8_pure_base_rest500` | 0.00916 | 0.96995 | 0.02273 |
| 模型1预测 bbox | 冻结 base | 0.01969 | 0.99603 | 0.05001 |
| GT bbox | 完整 `v8_pure_base_rest500` | 0.00486 | 0.99603 | 0.01300 |

作为参照，原 `v8_pure_base` 在前500组 test（897 个抓取帧）上模型1预测输入的
`dq_mae=0.00907`、`mode_acc=0.96154`，两者离线误差基本相当。

## 4. 20 组随机初始状态闭环测试

脚本：`test/model_test_random_init_20_compare.js`  
报告：`test/random_init_20_pure_base_rest500_report.json`  
日志：`logs/random_init_20_compare.log`

| 模型 | 通过/20 | 通过率 | pick_standard | pick_interior | move_standard | 平均落点误差(全部/通过) |
|---|---:|---:|---:|---:|---:|---:|
| `v8_pure_base_rest500` | 16/20 | 80.0% | 5/8 (62.5%) | 5/6 (83.3%) | 6/6 (100%) | 0.0406 / 0.0228 m |
| `v8_pure_base`（前500组） | **17/20** | **85.0%** | **7/8 (87.5%)** | 4/6 (66.7%) | 6/6 (100%) | **0.0262 m** |

通过用例：3、5、6、7、8、9、10、12、13、14、15、16、17、18、19、20  
失败用例：1、2、4、11

与之前 20 组完全相同的初始状态/布局对比：
- 相比原 `v8_pure_base`，`pick_interior` 从 4/6 提升到 5/6（case 13 由失败转通过）；
- 但 `pick_standard` 从 7/8 降到 5/8（case 1、2 由通过转失败），总体 17/20 → 16/20；
- `move_standard` 保持 6/6；
- 4 个失败用例均由模型 1 `done_prob≥0.5` 提前结束。

