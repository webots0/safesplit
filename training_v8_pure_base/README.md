# training_v8_pure_base — 纯模型 2（冻结 base + TRANSPORT 分支 + 抓取接近/下降学习分支）

不修改旧 `training_v8/`、`training_v8_2box/`、`training_v8_goal/`、`training_v8_pure/` 等文件夹；
本文件夹提供新的 `v8_pure_base` 版本，在保持外部输入输出完全不变的前提下提升 base 的抓取接近/下降精度。

## 1. 与 `v8_pure` 的区别

`v8_pure` 模型 2 = 冻结 base + TRANSPORT 学习分支（phase=6）。
本版本模型 2 = 冻结 base + 原 TRANSPORT 分支（权重沿用 v8_pure，不变）+ 新增抓取接近/下降学习分支 `grasp_head`（phase=1/2）。

- 外部输入输出与原始模型 2 完全一致：
  - 输入：`state_hist[12,43] + safety_matrix[12,5] + bbox[8]`（`bbox_grasp[4] + bbox_place[4]`）
  - 输出：`action_chunk[2,9]`（Δq4 + mode3 + Δgap1 + F_target1）
- 服务端仍然**不计算任何目标坐标 / goal[3] / IK / 解析伺服**；`/api/step` 响应不含 `goal` 字段。
- 所有机械臂关节运动仍由模型 2 输出的 Δq 经网页 PD 伺服执行。
- 抓取阶段直接消费模型 1 预测的 `bbox_grasp`（与放置框同源的原始归一化图像框），不是额外传感器或坐标。

## 2. 模型 2 结构与 phase 路由

`model2_base_branch.py`：`ActionChunkPolicyPureBaseBranch`

- `base`：冻结的 `v8_2box` 模型 2（`training_v8_2box/outputs/model2_2box/best_pred.pt`），负责闭合、力控加载、释放、回收等阶段；
- `transport_head`：沿用 `training_v8_pure/outputs/model2_pure/best_pred.pt` 的 TRANSPORT 分支权重（冻结），phase=6 时输出 Δq；
- `grasp_head`：新增 MLP（79,634 可训练参数），phase=1(MOVE_ABOVE)/2(DESCEND) 时输出 Δq；
  - 特征全部来自原始输入：`q_norm[4] + ee_2d[2] + bbox_grasp[cx,cy,w,h](4) + [cx-ee_x,cy-ee_y](2) + gap/gapVel[2] + mode[3] + force/contact[5] + phase_onehot[11]`，共 33 维；
  - 不含历史速度 / qDes，抓取方向只能来自 `bbox_grasp` 与当前位姿；
  - phase 由 `state_hist` 中原本的 phase one-hot (30:41) 经归一化统计反算得到，不新增外部输入。
- 内部输出选择：
  - `dq`：phase=6 用 `transport_head`，phase=1/2 用 `grasp_head`，其余用冻结 base；
  - `mode_logits/dgap/force`：沿用冻结 base 的演示标签头；同时按 phase 做夹持/释放一致化约束：
    - phase=5/6/7（LIFT/TRANSPORT/LOWER）强制 force 夹持，避免搬运中提前松爪掉物；
    - phase=8/9/10（RELEASE/RETRACT/HOME）强制 open，确保释放后不会在回收阶段重新夹紧；
    - phase=0–4 保留 base 输出（闭合/力控加载由 base 学习头处理）。

## 3. 训练

训练脚本 `train_model2_base.py`，配置 `configs/model2_base.yaml`：

- 数据：`dataset_v8` 500 子集（ep_000001–ep_000500；train 400 / val 50 / test 50）；
- 训练样本：train split 的 phase=1/2 帧 6,935 条 + 反事实/合成增强，共 **41,560** 条；
- 监督：
  - Δq：离线几何伺服参考 `servo_grasp.py`（phase=1 朝物体上方 `preGraspY=0.17m`，`max_step=0.06`；phase=2 朝 `graspY=0.05m`，`max_step=0.035`；`gain=0.75`）；
    该标签仅在训练/离线评估时计算，部署推理不调用几何/IK。
  - mode/gap/force：来自演示动作目标；
  - 增强：
    - bbox 混合 GT 与模型 1 双框预测缓存（`mix_prob=0.5`）+ 5mm 噪声；
    - 反事实替换目标物体位置并按当前相机偏航重投影 `bbox_grasp`；
    - 合成运动学自洽样本：扰动当前 q/ee_2d，局部近目标/真实物体位置采样并重投影
      `bbox_grasp` 与工具像素，重算几何伺服标签（每个演示帧 5 条合成样本）。
- 冻结 base + transport_head，仅训练 `grasp_head` 100 epochs；
- 最优 epoch 92：val_pred `dq_mae=0.00877 rad`；输出 `outputs/model2_pure_base/best_pred.pt`。

## 4. 离线评估（test 的 phase=1/2 共 897 帧）

报告见 `outputs/eval/report_test_base.md` / `.json`：

| 输入 | 模型 | dq_mae_rad | mode_acc | dgap_mae_m | force_mae_N | chunk_ade_rad |
|---|---|---:|---:|---:|---:|---:|
| GT 输入 | 冻结原 base | 0.01985 | 0.99721 | 0.00007 | 0.02061 | 0.04906 |
| GT 输入 | 完整模型 2 wrapper | **0.00432** | 0.99721 | 0.00007 | 0.02061 | **0.01055** |
| 双框模型 1 预测输入 | 冻结原 base | 0.01998 | 0.99721 | 0.00007 | 0.01979 | 0.04953 |
| 双框模型 1 预测输入 | 完整模型 2 wrapper | **0.00907** | 0.99721 | 0.00007 | 0.01979 | **0.02161** |

分阶段（pred 输入）：

| phase | 模型 | samples | dq_mae_rad | chunk_ade_rad |
|---|---|---:|---:|---:|
| 1 MOVE_ABOVE | 冻结原 base | 549 | 0.02701 | 0.06663 |
| 1 MOVE_ABOVE | 完整模型 2 | 549 | **0.01160** | **0.02780** |
| 2 DESCEND | 冻结原 base | 348 | 0.00889 | 0.02255 |
| 2 DESCEND | 完整模型 2 | 348 | **0.00509** | **0.01184** |

`bbox_grasp` 输入消融（pred 输入，grasp_head Δq 标准化空间）：
- 置零 `bbox_grasp`：`mean_abs_dq_diff = 1.46773`
- 打乱 `bbox_grasp`：`mean_abs_dq_diff = 1.45315`
- 置零/打乱 `bbox_place`：`0.00000`（抓取分支不依赖放置框）

## 5. 测试网页接入（`v8_pure_base`）

- 服务端 `server/infer_server.py` 新增版本 **`v8_pure_base`**：
  - 模型 1：`training_v8_2box/outputs/model1_2box/best.pt`
  - 模型 2：`training_v8_pure_base/outputs/model2_pure_base/best_pred.pt`
  - `two_box=true`、`action_horizon=2`、`exec_horizon=2`、`rolling_horizon=true`、`pure=true`
  - 服务端不计算 goal/坐标、不按 phase 替换动作头；`/api/step` 响应不含 `goal` 字段。
- 网页访问 `http://127.0.0.1:7860/model-test.html`，版本下拉选择 **`v8_pure_base 纯模型`**。
- 回归测试：`test/model_test_v8_pure_base_test.js` 全部通过。

## 6. 闭环验证（多组随机初始状态）

`test/model_test_v8_pure_base_random_init.js` 每组测试都会重新 reset，随机采样 S0–S9 分区及分区内连续 x/y/z 初始工具位姿，运行完整任务（`outputs/eval/closed_loop_random_init.json`）：

| 测试组 | 随机初始状态次数 | 成功 | 成功率 | 平均最终落点误差 |
|---|---:|---:|---:|---:|
| pick 标准布局（随机初始状态） | 8 | 8 | 100.0% | 0.0178 m |
| pick 内部物体布局（随机初始状态） | 6 | 4 | 66.7% | 0.0339 m |
| move 标准布局（随机初始状态） | 6 | 6 | 100.0% | 0.0164 m |
| pick 随机布局（随机初始状态） | 5 | 4 | 80.0% | 0.0342 m |
| **合计** | **25** | **22** | **88.0%** | — |

说明：
- 固定初始位姿回归脚本 `test/model_test_v8_pure_base_closed_loop.js` 覆盖标准 pick、内部物体 pick、标准 move 三组布局；
- 少量失败主要出现在远离标准区的放置框：模型 1 预测的 `bbox_place` 在部分动态画面存在几厘米偏差，纯模型 2 只能按预测框搬运，因此落点误差可能略超 `0.055m` 成功阈值；
  同样的远距离布局在旧 `v8_pure` 上也出现过失败，属于模型 1 双框预测的上游误差，而非坐标/伺服注入；
- 后续如需继续降低该类失败率，可在不改接口的前提下增加更多真实/合成 move 与极端角落布局数据，或单独提升模型 1 的 `bbox_place` 精度。

## 7. 运行命令

```bash
# 训练抓取接近/下降分支（约 4 分钟）
python -u training_v8_pure_base/train_model2_base.py \
    --config training_v8_pure_base/configs/model2_base.yaml

# 评估（phase=1/2 指标 + bbox_grasp 消融）
python -u training_v8_pure_base/evaluate_model2_base.py

# 网页回归测试（需先启动 server/infer_server.py --port 7860）
node test/model_test_v8_pure_base_test.js

# 固定布局闭环回归
node test/model_test_v8_pure_base_closed_loop.js

# 多组随机初始状态闭环验证
node test/model_test_v8_pure_base_random_init.js
```
