# training_v8_vla_sensor_nohist — 去掉 action_hist 输入的纯 VLA

在 `v8_vla_sensor`（22 维真实可获取状态、无安全矩阵）基础上，进一步移除
`action_hist[160,9]` / `hist_mask[160]` 输入，重新训练并接入测试网页版本
`v8_vla_sensor_nohist`。

## 1. 输入 / 输出

输入：

```text
video[12,3,128,128]
+ instruction_id
+ state_hist[12,22]      # q4+qd4+tau4+gap+gapVel+mode3+F2+contact+ee2d2
```

明确去掉：

```text
action_hist[160,9]
hist_mask[160]
```

输出：

```text
action_chunk[2,9]        # Δq4 + mode3 + Δgap + F_target
+ bbox_grasp[4] + bbox_place[4]
+ done_logit             # 保留输出键，但无 action_hist 时固定禁用（见下）
```

- 不输出 `safety[12,5]` / threshold / gate；
- 不计算 goal / 坐标反投影 / 解析 IK；
- 网页端 `no_action_hist` 版本不再发送 `action_hist` / `hist_mask`；
- 服务端对 nohist 版本也不读取/校验这两个字段。

## 2. 模型（`model_vla_nohist.py`）

- `UnifiedVLASensorNoHist` 继承 `UnifiedVLAModel`，从
  `training_v8_vla_sensor/outputs/model_vla_sensor/best_pred.pt` 初始化；
- `base_forward_features_nohist(video, instruction_id)`：
  - 视觉-语言编码器仍复用预训练权重（冻结）；
  - 不再调用 `history_encoder(action_hist, hist_mask)`；
  - 历史分支用零向量占位，仅用于旧 `fusion/done` 计算；
- 动作融合仍为：
  - state tokens[12,22→256]
  - bbox_grasp / bbox_place tokens
  - instruction token
  - 原始 video tokens 在动作融合中置零（避免分布漂移）；
- **done 处理**：无 action_hist 时 `done_head(z)` 的输入失去动作历史，在线容易误判完成；
  因此模型 forward 将 `done_logit` 固定为 -10（`done_prob ≈ 0`），
  任务结束由网页物理成功判据或最大决策步数决定。

## 3. 训练

脚本：[train_vla_nohist.py](/training_v8_vla_sensor_nohist/train_vla_nohist.py)  
配置：[vla_sensor_nohist.yaml](/training_v8_vla_sensor_nohist/configs/vla_sensor_nohist.yaml)  
权重：[best_pred.pt](/training_v8_vla_sensor_nohist/outputs/model_vla_sensor_nohist/best_pred.pt)

- 数据：同一 500 子集 + 合成扰动/反事实抓取放置增强，共 61,651 训练样本；
- 从 `v8_vla_sensor` 权重初始化；
- 2 epochs，lr=5e-5，仅训练动作/融合参数（5.29M），视觉-语言 backbone 冻结；
- 训练日志：`logs/train_vla_nohist.log`。

## 4. 离线评估（test 3,241 帧）

报告：`outputs/eval/report_test_vla.md`

| 模型 | dq_mae_rad | mode_acc | dgap_mae_m | force_mae_N | chunk_ade_rad |
|---|---:|---:|---:|---:|---:|
| `v8_vla_sensor_nohist` | 0.00839 | **0.98088** | 0.00030 | 0.14046 | 0.02001 |
| `v8_pure_base` | **0.00566** | 0.97310 | **0.00023** | **0.09940** | **0.01354** |

分阶段 Δq MAE：

- phase 1 MOVE_ABOVE：0.01018 vs 基线 0.01160
- phase 2 DESCEND：0.00596 vs 基线 0.00509
- phase 6 TRANSPORT：0.01061 vs 基线 0.00655

相比带 `action_hist` 的 `v8_vla_sensor`（整体 0.00928），去掉 action_hist 后离线 dq 略好、
mode 更高，但仍弱于 43 维 `v8_pure_base`。

## 5. 测试网页接入

服务端新增版本 **`v8_vla_sensor_nohist`**，当前运行在 7860 端口：

[打开测试网页](http://127.0.0.1:7860/model-test.html)

版本下拉选择 **`v8_vla_sensor_nohist 无动作历史 VLA`**。

- `/api/info`：`unified=true`、`no_action_hist=true`；
- 网页 `model_test_app.js` 对该版本不发送 `action_hist` / `hist_mask`；
- 回归测试：`test/model_test_v8_vla_sensor_nohist_test.js` **全部通过**；
- 响应仍不含 `safety` / `act_means` / `gate_called` / `goal`。

## 6. 固定布局闭环测试

日志：`logs/closed_loop_fixed_vla_sensor_nohist.log`

| 测试 | v8_vla_sensor（含 action_hist） | v8_vla_sensor_nohist（无 action_hist） |
|---|---:|---:|
| pick (0.03,0) → (0.03,0.20) | 失败 0.0810m | 失败 0.0668m（200 步） |
| pick (0.05,0.10) → (0.03,0.20) | **通过 0.0080m** | 失败 0.1157m |
| move (0.03,0) → (0.03,0.20) | **通过 0.0300m** | **通过 0.0128m** |

结果：去掉 action_hist 后，固定布局闭环只有 move 通过，两个 pick 未通过；
这符合“动作历史对抓取阶段稳定性有影响”的预期。由于 done 被禁用，失败用例会跑满 200 步；
成功用例仍可由物理成功判据正常结束。
