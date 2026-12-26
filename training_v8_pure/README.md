# training_v8_pure — 纯模型版本（无目标坐标计算 / 无解析伺服分支）

不修改旧 `training_v8/`、`training_v8_2box/`、`training_v8_goal/` 等文件夹；本文件夹提供 `v8_pure` 版本。

与 `v8_goal` 的关键区别：

- **推理时服务端不计算任何 `(place_x, place_z)` / `goal[3]` / IK / 伺服**；
- `/api/step` 响应无 `goal` 字段；
- 模型 2 外部输入输出与原始版本完全一致：
  - 输入：`state_hist[12,43] + safety_matrix[12,5] + bbox[8]`（抓取框4 + 放置框4）
  - 输出：`action_chunk [2,9]`（Δq4 + mode3 + Δgap + F_target）
- 所有机械臂关节运动仍由模型 2 输出的 Δq 经网页 PD 伺服执行；
- 放置方向由模型直接消费模型 1 预测的 `bbox_place[4]`（原始归一化图像框），与抓取框同源。

## 1. 模型 2 结构（`model2_branch.py`）

`ActionChunkPolicyPureBranch`：

- `base`：冻结的 `v8_2box` 模型 2（`training_v8_2box/outputs/model2_2box/best_pred.pt`），
  负责非 TRANSPORT 阶段（抓取接近、下降、闭合、力控、提升、下放、释放等）；
- `transport_head`：新增的小型 MLP，仅在状态 phase=TRANSPORT(6) 时使用，输出
  `Δq[2,4] + mode_logits[2,3] + Δgap[2,1] + F_target[2,1]`；
  - 输入完全来自原始模型输入（无外部新增输入）：
    - 当前 q_norm[4]
    - 当前 ee_2d[2]
    - 模型 1 预测 bbox_place 的中心/宽高[4] 及 `bbox_place_center - ee_2d` 图像偏移[2]
    - gap/gapVel[2]、mode[3]、力/接触状态[5]
  - 共 22 维；不含历史速度/qDes，目标方向只能来自 `bbox_place`；
  - phase 由状态中原本的 phase one-hot (30:41) 经归一化统计反算 argmax 得到，不增加外部输入。

## 2. 训练（`train_model2_pure.py`）

- 数据：`dataset_v8` 500 子集（ep_000001–ep_000500；train 400 / val 50 / test 50 = 80%/10%/10%）；
- 训练样本：train split 的 TRANSPORT 帧 5,560 条；
- 监督：
  - Δq：`servo_goal.servo_transport_steps` 生成的几何伺服参考（离线标签生成，
    `max_step=0.04m`，接近目标时按 `gain=0.6` 减速）；
  - mode/gap/force：来自演示动作目标（搬运阶段主要保持力控夹持）；
  - 增强：
    - bbox 混合 GT 与模型 1 预测缓存（`mix_prob=0.5`）并加 5 mm 噪声；
    - 随机替换为其他 episode 放置区并重新投影 `bbox_place` + 重算标签；
    - 合成运动学自洽样本：对当前 q/ee_2d/bbox_place 做扰动（含近目标局部采样），
      重新投影工具像素与放置框并重算伺服标签（每个演示帧 5 个合成样本），
      使分支在闭环偏离示范时仍能保持高度/朝放置框收敛。
- 训练 100 epochs（仅 transport_head 76k 参数可训练，base 冻结）；
- 最优 epoch 89：val_pred `dq_mae=0.00314 rad`；test（TRANSPORT 帧 703 条）：
  - GT 输入：`dq_mae=0.00330 rad`，`force_mae=0.387 N`，`chunk_ade=0.00777 rad`
  - 模型1双框预测输入：`dq_mae=0.00328 rad`，`force_mae=0.387 N`，`chunk_ade=0.00769 rad`
  - **bbox_place 输入消融**（预测输入、Δq 标准化空间）：
    - 置零 `bbox_place`：`mean_abs_dq_diff=0.905`
    - 打乱 `bbox_place`：`mean_abs_dq_diff=0.971`
    （旧设备双框模型 2 中该值仅 `0.00027`，现在放置框与抓取框同样被模型直接使用）
- 输出权重：`outputs/model2_pure/best_pred.pt`（完整 wrapper：冻结 base + transport_head）。

## 3. 测试网页接入（`v8_pure`）

- `server/infer_server.py` 新增版本 **`v8_pure`**：
  - 模型 1：`training_v8_2box/outputs/model1_2box/best.pt`
  - 模型 2：`training_v8_pure/outputs/model2_pure/best_pred.pt`
  - `two_box=true`、`action_horizon=2`、`exec_horizon=2`、`rolling_horizon=true`、`pure=true`
  - 服务端不计算 goal/坐标、不按 phase 替换动作头；`/api/step` 响应不含 `goal` 字段。
- 访问 `http://127.0.0.1:7860/model-test.html`，版本下拉选择 **`v8_pure 纯模型`**。
- 回归测试 `test/model_test_v8_pure_test.js` 全部通过。

### 闭环验证（测试网页手动布局）

| 指令 / 布局（obj → place） | 结果 | 物体最终位置 | 距放置区中心 |
|---|---:|---:|---:|
| pick (0.03,0) → (0.03,0.20) | 成功 | (0.017, 0.030, 0.184) | 0.0206 m |
| pick (0.03,0) → (0.03,0.20)（重复） | 成功 | (0.031, 0.030, 0.198) | 0.0022 m |
| pick (0.05,0.10) → (-0.35,-0.20) | 成功 | (-0.359, 0.030, -0.182) | 0.0201 m |
| move (0.03,0) → (0.03,0.20) | 成功 | (0.033, 0.030, 0.179) | 0.0212 m |

> 说明：更极端的角落/远距离布局在随机物理种子下仍可能出现偏差或失败（测试中同样配置曾 1 次失败、重跑成功）；
> 这是纯端到端动作分支的泛化边界，后续可通过增加真实/合成演示（尤其极端角落与不同物体）继续提升稳定性。

## 4. 运行命令

```bash
# 训练 TRANSPORT 学习分支（约 3–4 分钟）
python -u training_v8_pure/train_model2_pure.py \
    --config training_v8_pure/configs/model2_pure.yaml

# 评估（TRANSPORT 帧指标 + bbox_place 消融）
python -u training_v8_pure/evaluate_model2_pure.py

# 网页回归测试
node test/model_test_v8_pure_test.js
```
