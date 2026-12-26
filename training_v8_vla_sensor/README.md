# training_v8_vla_sensor — 仅使用真实机械臂可获取状态的统一 VLA

在 `v8_vla_dagger2` 基础上，把模型输入 state 从原始 43 维裁剪为 **22 维真实机械臂可获取状态**，重新训练并接入测试网页版本 `v8_vla_sensor`。

## 1. 22 维状态定义

保留（来自关节编码器、驱动器、夹爪编码器、力传感器、相机+FK）：

```text
索引    原始 43 维索引    含义
0:4     0:4              q[4] 关节角
4:8     4:8              qd[4] 关节速度
8:12    8:12             tau[4] 关节力矩/电流估计
12      20               gap 夹爪开口
13      21               gapVel 夹爪速度
14:17   22:25            mode one-hot open/close/force
17:19   25:27            F0, F1 两指力传感器
19      29               contact（由 F 计算）
20:22   41:43            ee_2d 末端 2D 投影（相机+FK）
```

去掉（不可直接由真实传感器获取 / 仿真内部量 / 控制器泄漏量）：

```text
12:16   原始 err[4]      依赖 qDes 的控制器跟踪误差
16:20   原始 qDes[4]     脚本或控制器内部期望关节角
27      原始 forceDes    控制器内部力目标
28      原始 slip        仿真物体相对夹爪滑移量
30:41   原始 phase[11]   数据采集脚本状态机阶段 one-hot
```

共 `4+4+4+1+1+3+2+1+2 = 22` 维。

网页仍上传原始 43 维 state_hist[12,43]；服务端对 `v8_vla_sensor` 按
`state_indices=[0..11,20..26,29,41,42]` 投影为 `[12,22]` 再输入模型，
模型实际输入不包含 qDes/err/forceDes/slip/phase。

> 说明：`v8_vla_sensor` 模型输入不含 phase one-hot；网页服务端仍使用网页阶段跟踪器给出的当前阶段对输出
> `mode/force` 做阶段一致性约束（phase 0/1/2/8/9/10 open，phase 3 close，phase 4-7 force 且力下限 7N）。
> 该阶段量不作为模型输入，只作为执行侧夹爪模式安全约束。

## 2. 模型结构与训练

- 单模型 `UnifiedVLAModel`：state_dim=22；视觉-语言-动作历史 backbone 来自双框模型1（冻结）；
- 动作融合 token:
  `state tokens[12,22→256] + bbox_grasp token + bbox_place token + instruction token`
  （video tokens 零化，避免在线分布漂移）；
- 输出：`action_chunk[2,9] + bbox_grasp[4] + bbox_place[4] + done_logit`；
- 不输出 safety / threshold / gate，不计算 goal/坐标/IK；
- 训练数据：与 `v8_vla_dagger2` 相同的 500 子集：
  - 真实 train 25,559 帧；
  - phase 1/2 合成扰动抓取增强 2/帧；
  - phase 6 合成扰动/反事实搬运增强 4/帧；
  - 总训练样本 61,651；
- 初始化：`training_v8_vla_dagger/outputs/model_vla_dagger2/best_pred.pt`；
  `state_in.0.weight` 的 22 列按 state_indices 从 43 列中切片初始化，其余动作/融合参数直接继承；
- 训练 3 epochs，lr=1e-4，仅动作/融合参数 5.29M 可训练，视觉骨干冻结；
- 最终权重：`outputs/model_vla_sensor/best_pred.pt`。

训练命令：

```bash
python -u training_v8_vla_sensor/train_vla_sensor.py \
    --config training_v8_vla_sensor/configs/vla_sensor.yaml
```

## 3. 离线评估（test 3,241 帧）

报告：`outputs/eval/report_test_vla.md` / `.json`

| 模型 | dq_mae_rad | mode_acc | dgap_mae_m | force_mae_N | chunk_ade_rad |
|---|---:|---:|---:|---:|---:|
| `v8_vla_sensor` | 0.00928 | 0.97854 | 0.00032 | 0.15208 | 0.02221 |
| `v8_pure_base` | **0.00566** | 0.97310 | **0.00023** | **0.09940** | **0.01354** |

分阶段 Δq MAE：

- phase 1 MOVE_ABOVE：0.01114 vs 基线 0.01160
- phase 2 DESCEND：0.00623 vs 基线 0.00509
- phase 6 TRANSPORT：0.01145 vs 基线 0.00655

去掉了 qDes/err/forceDes/slip/phase 后离线 Δq 误差上升，符合“信息确实减少了”的预期；
但 mode_acc 提高到 0.9785，且闭环测试仍能完成部分任务。

## 4. 测试网页接入

服务端新增版本 **`v8_vla_sensor`**：

- `/api/info`：`unified=true`、`pure=true`、`two_box=true`；
- `/api/step`：响应不含 `safety`、`act_means`、`gate_called`、`goal`；
- 网页版本下拉选择 **`v8_vla_sensor 传感器状态 VLA`**；
- 回归测试：`test/model_test_v8_vla_sensor_test.js` **全部通过**。

## 5. 固定布局闭环测试

日志：`logs/closed_loop_fixed_vla_sensor.log`

| 测试 | v8_pure_base | v8_vla_dagger2 | v8_vla_sensor |
|---|---:|---:|---:|
| pick (0.03,0) → (0.03,0.20) | 通过 0.0051m | 通过 0.0256m | 失败 0.0810m（过冲） |
| pick (0.05,0.10) → (0.03,0.20) | 通过 0.0257m | 失败 0.139m | **通过 0.0080m** |
| move (0.03,0) → (0.03,0.20) | 通过 0.0220m | 通过 0.0364m | **通过 0.0300m** |

结果：去掉不可获取状态后，内部物体 pick 和 move 通过，标准 pick 出现过冲；整体效果仍弱于 `v8_pure_base`，
但模型实际输入已经限定为真实机械臂可获取的 22 维状态。
