# training_v8_pure_base_sensor_20ep — 22 维传感器状态纯模型（20 epochs/分支）

在 `training_v8_pure_base_sensor` 基础上，保持 22 维真实可获取状态和冻结 base 的结构，
抓取分支与搬运分支各训练 20 epochs，并改为分别按验证集 `dq_mae_rad` 保存最优权重。
旧的 20 epochs 固定保存末轮版本保留不动。

## 1. 输入 / 输出

- 输入：`state_hist[12,22]` + `safety[12,5]` + `bbox[8]`
- 22 维状态：q4 + qd4 + tau4 + gap + gapVel + mode3 + F0/F1 + contact + ee2d2
- 去掉：err、qDes、forceDes、slip、phase one-hot
- `phase_idx` 仅用于内部抓取/搬运分支路由与夹爪模式约束，不属于模型状态输入
- 输出：`action_chunk[2,9]` 与抓取/放置双框；不输出 goal，不计算解析 IK

## 2. 训练

- 脚本：`train_pure_base_sensor.py`
- 配置：`configs/model2_sensor_20ep.yaml`
- 初始化：`training_v8_pure_base/outputs/model2_pure_base/best_pred.pt`（43→22 维权重适配）
- 数据：`dataset_v8` 的 500 条子集（train 400 / val 50 / test 50）
- 冻结 base，只训练：
  - `grasp_head`：41,560 train / 875 val 样本，20 epochs
  - `transport_head`：5,560 train / 701 val 样本，20 epochs
- 可训练参数：155,428
- 分支选择：按验证集 `dq_mae_rad` 保存各自最优权重

### 训练结果

| 分支 | 最优 epoch | 最优 val_dq_mae |
|---|---:|---:|
| grasp_head | 10 | 0.00952 |
| transport_head | 5 | 0.00379 |

旧版本固定保存末轮（grasp ep20 val=0.01030，transport ep20 val=0.00470），
新版本恢复为训练过程中验证集最优的权重。

## 3. 离线 test 评估（3,241 帧）

报告：`outputs/eval/report_test_pure_base_sensor.json`

| 模型 | dq_mae_rad | mode_acc | dgap_mae_m | force_mae_N | chunk_ade_rad |
|---|---:|---:|---:|---:|---:|
| `v8_pure_base_sensor_20ep` | 0.01126 | 0.95227 | 0.00082 | 0.35982 | 0.02690 |
| `v8_pure_base_sensor`（末轮保存） | 0.01153 | 0.95227 | 0.00082 | 0.35982 | 0.02747 |
| `v8_pure_base`（43维基线） | **0.00566** | **0.97310** | **0.00023** | **0.09940** | **0.01354** |

## 4. 测试网页接入

服务端新增版本 **`v8_pure_base_sensor_20ep`**（保留旧版本 `v8_pure_base_sensor`）：

- 打开测试网页：`http://127.0.0.1:7860/model-test.html`
- 下拉选择：`v8_pure_base_sensor_20ep 20轮传感器状态纯模型`
- 模型 1 仍为 `v8_2box` 双框模型；模型 2 为 22 维传感器状态自适应分支模型
- 网页仍上传 43 维状态，服务端投影为 22 维
- 响应包含 safety、bbox_grasp、bbox_place、动作块，不包含 goal

## 5. 20 组随机初始状态闭环测试

脚本：`test/model_test_random_init_20_compare.js`  
与之前完全相同：

- 8 组 pick_standard
- 6 组 pick_interior
- 6 组 move_standard

结果报告：`test/random_init_20_pure_base_sensor_20ep_report.json`  
日志：`logs/random_init_20_compare.log`

| 模型 | 通过/20 | 通过率 | pick_standard | pick_interior | move_standard | 平均落点误差(全部/通过) |
|---|---:|---:|---:|---:|---:|---:|
| **`v8_pure_base_sensor_20ep`** | **11/20** | **55.0%** | 4/8 (50.0%) | 2/6 (33.3%) | **5/6 (83.3%)** | 0.0837 / 0.0261 m |
| `v8_pure_base_sensor`（旧末轮保存） | 9/20 | 45.0% | 3/8 (37.5%) | 2/6 (33.3%) | 4/6 (66.7%) | 0.0707 / 0.0297 m |
| `v8_vla_sensor_nohist_20ep` | 13/20 | 65.0% | 6/8 (75.0%) | 5/6 (83.3%) | 2/6 (33.3%) | 0.0655 m |
| `v8_pure_base`（43维基线） | 17/20 | 85.0% | 7/8 (87.5%) | 4/6 (66.7%) | 6/6 (100%) | 0.0262 m |

通过用例：2、4、6、8、9、10、15、17、18、19、20；  
失败用例：1、3、5、7、11、12、13、14、16。

与旧 `v8_pure_base_sensor` 相比，20 epochs 最优保存版通过率 9/20 → 11/20，
主要提升在搬运阶段（4/6 → 5/6），但抓取内部物体仍只有 2/6。
9 个失败用例均由模型 1 的 `done_prob≥0.5` 提前结束，其中 8 个未释放物体、
物体仍在初始位置附近，说明失败不仅是模型 2 动作误差，模型 1 过早判完成也有明显影响。

