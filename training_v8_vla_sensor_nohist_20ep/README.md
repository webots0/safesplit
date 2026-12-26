# training_v8_vla_sensor_nohist_20ep — 无 action_hist 的 22 维传感器状态纯 VLA（20 epochs）

在 `training_v8_vla_sensor_nohist`（2 epochs）基础上，用同一份 500 条子集、
同一套合成扰动/反事实抓取放置增强，从 `v8_vla_sensor` 权重重新初始化并完整训练
20 epochs。原有目录和 2 epoch 权重保留不动。

## 1. 模型输入 / 输出

输入：

```text
video[12,3,128,128]
+ instruction_id
+ state_hist[12,22]      # q4+qd4+tau4+gap+gapVel+mode3+F2+contact+ee2d2
```

不接收：

```text
action_hist[160,9]
hist_mask[160]
```

输出：

```text
action_chunk[2,9]        # Δq4 + mode3 + Δgap + F_target
+ bbox_grasp[4] + bbox_place[4]
+ done_logit             # 保留键，但无 action_hist 时固定禁用
```

不输出安全矩阵、threshold、gate、goal 或解析 IK 结果。

## 2. 训练设置

- 训练脚本：`train_vla_nohist.py`
- 配置：`configs/vla_sensor_nohist_20ep.yaml`
- 初始化：`training_v8_vla_sensor/outputs/model_vla_sensor/best_pred.pt`
- 数据：`dataset_v8` 的 500 条子集（train 400 / val 50 / test 50）
- 训练样本：61,651（25,559 原始 + 合成扰动/反事实增强）
- 验证样本：3,220
- 可训练参数：5,290,505（视觉-语言 backbone 冻结，训练动作/融合部分）
- 优化器：AdamW，lr=5e-5，warmup 5%，cosine 衰减，20 epochs，batch 256
- 最优选择：按 `val_dq_mae_rad + 0.5 * val_phase126_dq_mae_rad` 选择 best checkpoint
- 最优轮次：第 19 轮
- 权重：`outputs/model_vla_sensor_nohist_20ep/best_pred.pt`

## 3. 训练曲线

| epoch | train_loss | val_dq_mae_rad | val_phase126_dq | val_mode_acc | val_force_mae_N |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.1269 | 0.00964 | 0.00970 | 0.9804 | 0.186 |
| 5 | 0.1194 | 0.00807 | 0.00819 | 0.9789 | 0.146 |
| 10 | 0.1098 | 0.00667 | 0.00698 | 0.9878 | 0.140 |
| 15 | 0.1043 | 0.00624 | 0.00664 | 0.9872 | 0.129 |
| 19 | 0.1023 | **0.00609** | **0.00650** | 0.9878 | 0.125 |
| 20 | 0.1021 | 0.00614 | 0.00654 | 0.9869 | 0.124 |

与 2 epoch 版（val_dq=0.00880）相比，20 epochs 验证误差明显下降；
第 16 轮后基本进入平台，第 19 轮最优。

## 4. 离线 test 评估（3,241 帧）

报告：`outputs/eval/report_test_vla.md`

| 模型 | dq_mae_rad | mode_acc | dgap_mae_m | force_mae_N | chunk_ade_rad |
|---|---:|---:|---:|---:|---:|
| `v8_vla_sensor_nohist_20ep` | 0.00583 | **0.98974** | 0.00026 | 0.10981 | 0.01391 |
| `v8_vla_sensor_nohist`（2 epochs） | 0.00839 | 0.98088 | 0.00030 | 0.14046 | 0.02001 |
| `v8_pure_base`（基线） | **0.00566** | 0.97310 | **0.00023** | **0.09940** | **0.01354** |

## 5. 测试网页接入

服务端新增版本 **`v8_vla_sensor_nohist_20ep`**（保留旧版本 `v8_vla_sensor_nohist`）：

- 服务端：`server/infer_server.py`
- 打开测试网页：`http://127.0.0.1:7860/model-test.html`
- 版本下拉选择 **`v8_vla_sensor_nohist_20ep 20轮无动作历史 VLA`**
- `/api/info`：`unified=true`、`no_action_hist=true`
- 网页端不发送 `action_hist` / `hist_mask`
- 响应不包含 `safety` / `act_means` / `gate_called` / `goal`

## 6. 20 组随机初始状态闭环测试

测试脚本：`test/model_test_random_init_20_compare.js`  
与之前 20 组对比使用完全相同的 20 个随机初始状态和同一任务分布：

- 8 组 `pick_standard`
- 6 组 `pick_interior`
- 6 组 `move_standard`

结果报告：`test/random_init_20_nohist_20ep_report.json`  
日志：`logs/random_init_20_compare.log`

| 模型 | 通过/20 | 通过率 | pick_standard | pick_interior | move_standard | 平均落点误差(m) |
|---|---:|---:|---:|---:|---:|---:|
| `v8_vla_sensor_nohist_20ep`（20 epochs） | **13/20** | **65.0%** | 6/8 (75.0%) | 5/6 (83.3%) | 2/6 (33.3%) | 0.0655 |
| `v8_vla_sensor_nohist`（2 epochs） | 8/20 | 40.0% | 2/8 (25.0%) | 3/6 (50.0%) | 3/6 (50.0%) | 0.1135 |
| `v8_pure_base`（旧两模型基线） | 17/20 | 85.0% | 7/8 (87.5%) | 4/6 (66.7%) | 6/6 (100%) | 0.0262 |

通过用例：1、2、5、6、7、8、9、10、12、13、14、17、19；  
失败用例：3、4、11、15、16、18、20。

验证确认新模型与旧 2 epoch 版使用的是完全相同的 20 组随机初始状态和布局。
20 epochs 相比 2 epochs 提升 +25 个百分点（8/20 → 13/20），其中抓取类提升明显
（pick_standard 2/8 → 6/8，pick_interior 3/6 → 5/6），但 move_standard 从 3/6
变为 2/6，说明 20 epochs 主要改善了抓取阶段，搬运阶段仍有较大改进空间。

