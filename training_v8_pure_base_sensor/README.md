# training_v8_pure_base_sensor — v8_pure_base 的 22 维真实可获取状态版本

基于 `v8_pure_base` 两模型架构，只把模型 2 的 `state_hist` 从 43 维裁成 **22 维真实机械臂可获取状态**；
模型 1 双框/安全矩阵、模型 2 输入输出动作接口和网页执行链路保持不变。

## 1. 22 维状态定义

保留（来自编码器、驱动器、夹爪控制器、力传感器、相机+FK）：

| 新索引 | 原 43 维索引 | 含义 |
|---|---|---|
| 0:4 | 0:4 | `q[4]` 关节角 |
| 4:8 | 4:8 | `qd[4]` 关节速度 |
| 8:12 | 8:12 | `tau[4]` 关节力矩/电流估计 |
| 12 | 20 | 夹爪 gap |
| 13 | 21 | gapVel |
| 14:17 | 22:25 | mode one-hot open/close/force |
| 17:19 | 25:27 | F0, F1 力传感器 |
| 19 | 29 | contact（由 F0/F1 计算） |
| 20:22 | 41:43 | ee_2d 相机+FK 投影 |

去掉：

```text
err[4]       原 12:16   依赖 qDes 的控制器跟踪误差
qDes[4]      原 16:20   脚本/控制器内部期望关节角
forceDes     原 27      控制器内部力目标
slip         原 28      仿真内部滑移量
phase[11]    原 30:41   脚本状态机阶段 one-hot
```

`state_indices = [0..11, 20..26, 29, 41, 42]`，共 22 维。

说明：模型 2 的 `state_hist` 不再包含 phase one-hot；服务端从网页上传的原始 43 维状态中取
当前 `phase_idx`（原 30:41）仅用于内部阶段路由（grasp/transport/base）、抓取分支 phase 条件特征和
夹爪模式一致性约束，不作为 22 维状态输入模型。

## 2. 模型结构

`model2_base_sensor.py`：`ActionChunkPolicyPureBaseSensor`

- `base`：`ActionChunkPolicy(state_dim=22)`，冻结；
- `transport_head`：20 维特征 → Δq/mode/gap/force；
  - 特征：q4 + ee2d2 + bbox_place(cx,cy,w,h,offset)6 + gap/gapVel2 + mode3 + (F0,F1,contact)3；
- `grasp_head`：31 维特征（20 + phase one-hot 11）→ Δq/mode/gap/force；
- 路由：
  - phase 6 → transport_head Δq；
  - phase 1/2 → grasp_head Δq；
  - 其余 → frozen base；
  - mode/gap/force 与 phase 模式约束沿用 base 和 phase 规则。

## 3. 训练

脚本：[train_pure_base_sensor.py](/training_v8_pure_base_sensor/train_pure_base_sensor.py)  
配置：[model2_sensor.yaml](/training_v8_pure_base_sensor/configs/model2_sensor.yaml)  
权重：[best_pred.pt](/training_v8_pure_base_sensor/outputs/model2_pure_base_sensor/best_pred.pt)

流程：

1. 从 `training_v8_pure_base/outputs/model2_pure_base/best_pred.pt` 初始化：
   - `base.state_in.0.weight` [D,43] 按 `state_indices` 切片为 [D,22]；
   - `transport_head.0.weight` / `grasp_head.0.weight` 从旧特征列按对应索引切片，去掉 forceDes/slip 等列；
   - 其他权重直接复制；
2. 冻结 base，仅训练 `grasp_head` / `transport_head`（155,428 参数）；
3. 使用与 `v8_pure_base` 相同 500 子集的数据：
   - `GraspDemoDataset`：train 41,560 / val 875，20 epochs；
   - `TransportDemoDataset`：train 5,560 / val 701，20 epochs；
4. 输出完整 wrapper 权重 `outputs/model2_pure_base_sensor/best_pred.pt`。

训练日志：`logs/train_pure_base_sensor.log`

## 4. 离线评估（test 3,241 帧）

脚本：[evaluate_pure_base_sensor.py](/training_v8_pure_base_sensor/evaluate_pure_base_sensor.py)  
报告：`outputs/eval/report_test_pure_base_sensor.json`

| 模型 | dq_mae_rad | mode_acc | dgap_mae_m | force_mae_N | chunk_ade_rad |
|---|---:|---:|---:|---:|---:|
| `v8_pure_base_sensor` | 0.01153 | 0.95227 | 0.00082 | 0.35982 | 0.02747 |
| `v8_pure_base` | **0.00566** | **0.97310** | **0.00023** | **0.09940** | **0.01354** |

分阶段 Δq MAE：

| phase | v8_pure_base_sensor | v8_pure_base |
|---:|---:|---:|
| 1 MOVE_ABOVE | 0.01307 | 0.01160 |
| 2 DESCEND | 0.00690 | 0.00509 |
| 5 LIFT | 0.01943 | 0.00227 |
| 6 TRANSPORT | 0.00727 | 0.00655 |
| 10 HOME | 0.02133 | 0.00588 |

去掉 qDes/err/forceDes/slip/phase 后离线 dq 误差上升，其中 frozen base 的非分支阶段受影响较大；
抓取/搬运分支仍接近基线。

## 5. 测试网页接入

服务端新增版本 **`v8_pure_base_sensor`**：

- 仍保持 `v8_pure_base` 的两模型行为：模型 1 输出 safety/双框/门控，模型 2 输出动作块；
- 网页上传 43 维 state；服务端按 `state_indices` 投影为 22 维后输入模型 2；
- `/api/step` 响应仍包含 safety/bbox/动作，与 v8_pure_base 一致；
- 网页版本下拉选择 **`v8_pure_base_sensor 传感器状态纯模型`**；
- 回归测试：`test/model_test_v8_pure_base_sensor_test.js` **全部通过**。

## 6. 固定布局闭环验证

日志：`logs/closed_loop_fixed_vla_sensor.log`

| 测试 | v8_pure_base | v8_pure_base_sensor |
|---|---:|---:|
| pick (0.03,0) → (0.03,0.20) | 通过 0.0051m | **通过 0.0222m** |
| pick (0.05,0.10) → (0.03,0.20) | 通过 0.0257m | **通过 0.0510m** |
| move (0.03,0) → (0.03,0.20) | 通过 0.0220m | **通过 0.0516m** |

结论：`v8_pure_base_sensor` 使用 22 维可获取本体状态后，固定布局闭环测试 **3/3 通过**，
但最终落点误差比原 43 维 `v8_pure_base` 更大；离线 Δq 误差也更高。
说明去掉 qDes/err/forceDes/slip/phase 确实损失了部分精度，但保留了基本可执行能力。
