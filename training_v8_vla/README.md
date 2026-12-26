# training_v8_vla — 纯统一 VLA（无安全矩阵、单模型输出动作 + 双框）

不修改旧模型/旧数据文件夹；本文件夹是新的统一 VLA 实验版本，已接入测试网页版本 `v8_vla`。

## 1. 输入 / 输出（按需求：纯 VLA，不输出安全矩阵）

输入：

```text
video [12,3,128,128]        # 128×128 固定旋转相机 12 帧
instruction_id [B]          # 指令
action_hist [160,9] + mask  # 动作历史
state_hist [12,43]          # 43 维机械臂状态历史（q/qd/tau/err/gap/mode/force/phase/ee_2d）
```

输出：

```text
action_chunk [H,9]          # H=2：Δq4 + mode3 + Δgap1 + F_target1
bbox [4]                    # bbox_grasp（抓取框）
bbox_place [4]              # 放置框
done_logit [B]              # 终止辅助头
```

明确不输出：

- 不输出 `safety[12,5]` 安全矩阵；
- 不输出 `threshold_logits` / `gate_logit` / `act_means` / `gate_called`；
- 服务端不计算 `goal[3]`、目标坐标反投影或解析 IK。

## 2. 模型架构（`model_vla.py`）

`UnifiedVLAModel`：

- 视觉-语言-动作历史 backbone：继承预训练双框模型 1（`training_v8_2box/outputs/model1_2box/best.pt`）的
  视觉/语言/动作历史编码器权重（训练阶段冻结）；
- 新增 43 维状态 Transformer 编码器；
- 预测的 `bbox_grasp`、`bbox_place` 投影为 bbox token；
- 共享融合 Transformer 输入 token：
  `video tokens[12] + state tokens[12] + bbox_grasp token + bbox_place token + 视觉上下文 token`；
- 未来动作 query 经 cross-attention 解码输出 `dq / mode_logits / dgap / force`；
- 模型内部保留 phase-based 一致性约束（由 state_hist 中 phase one-hot 计算）：
  - phase 0/1/2 open，phase 3 close，phase 4/5/6/7 force，phase 8/9/10 open；
  - phase 4–7 施加强制夹持力下限 7N，避免在线力反馈正反馈导致 F_target 坍塌；
  - 这些约束只使用模型输入已有 phase one-hot，不引入外部坐标/IK。

说明：第一版训练时 action head 的上下文 token 取 `z`（融合动作历史），在线闭环发现策略动作历史与示范历史
分布差异会影响动作；随后把上下文 token 改为 `video_tokens` 均值并做了 6 epoch 微调，得到最终权重。
状态历史 `state_hist` 仍作为动作控制主要输入。

## 3. 训练数据与流程（与 `v8_pure_base` 相同 500 子集）

- 数据：`dataset_v8` 500 子集（ep_000001–ep_000500；train 400 / val 50 / test 50）；
- 任务帧（有 action mask）：train 25,559 / val 3,220 / test 3,241；
- 监督：
  - phase=1/2：离线几何伺服标签（`preGraspY=0.17m` / `graspY=0.05m`，仅训练标签）；
  - phase=6：离线水平伺服搬运标签（`max_step=0.04m`）；
  - 其余 phase：数据集真实演示动作；
  - mode/gap/force 均来自演示目标；
- 为加速训练，先用冻结视觉-语言 backbone 对 train/val/test 缓存中间特征
  （`outputs/vla_feats_500/{train,val,test}.pt`，约 300MB），再训练状态/动作共享融合 Transformer；
- 阶段 1：35 epoch 计划，训练至 epoch 14（按 val 选择最优 epoch 13）保存 `outputs/model_vla_ft/` 的前身；
- 阶段 2：以视觉均值上下文 token 微调 6 epoch，最终权重复制到
  `outputs/model_vla/best_pred.pt`（epoch 6，finetune）。

训练命令：

```bash
python -u training_v8_vla/cache_features_vla.py \
    --config training_v8_vla/configs/vla.yaml
python -u training_v8_vla/train_vla.py \
    --config training_v8_vla/configs/vla.yaml
python -u training_v8_vla/train_vla.py \
    --config training_v8_vla/configs/vla_ft.yaml
```

## 4. 离线评估（test 3,241 帧，同批次模型 1 预测特征/同一监督目标）

报告：`outputs/eval/report_test_vla.md` / `.json`

| 模型 | dq_mae_rad | mode_acc | dgap_mae_m | force_mae_N | chunk_ade_rad |
|---|---:|---:|---:|---:|---:|
| v8_vla（统一 VLA） | **0.00540** | 0.94652 | 0.00026 | 0.23106 | **0.01307** |
| v8_pure_base（对比基线） | 0.00566 | 0.97310 | 0.00023 | 0.09940 | 0.01354 |

分阶段（dq_mae_rad）：

| phase | samples | v8_vla | v8_pure_base |
|---:|---:|---:|---:|
| 0 OPEN | 50 | 0.01128 | 0.00498 |
| 1 MOVE_ABOVE | 549 | **0.00689** | 0.01160 |
| 2 DESCEND | 348 | **0.00292** | 0.00509 |
| 3 CLOSE | 141 | 0.00226 | 0.00078 |
| 4 FORCE_RAMP | 194 | 0.00273 | 0.00226 |
| 5 LIFT | 203 | 0.00325 | 0.00227 |
| 6 TRANSPORT | 703 | 0.00845 | 0.00655 |
| 7 LOWER | 203 | 0.00358 | 0.00181 |
| 8 RELEASE | 111 | 0.00273 | 0.00226 |
| 9 RETRACT | 205 | 0.00403 | 0.00288 |
| 10 HOME | 534 | **0.00529** | 0.00588 |

解读：

- 离线整体 `dq_mae` 略优于 `v8_pure_base`（0.00540 vs 0.00566），抓取接近/下降 phase 1/2 更优；
- phase 6 搬运、force 和 mode 指标弱于 `v8_pure_base`；
- phase 2/3 的 mode_acc 偏低部分来自 phase-based mode 一致性约束与演示末帧标签切换差异。

## 5. 测试网页接入（`v8_vla`）

`server/infer_server.py` 新增版本 **`v8_vla`**：

- 单模型 `UnifiedVLAModel`，一次前向同时输出 action chunk + bbox_grasp/bbox_place + done；
- 响应不包含 `safety` / `act_means` / `gate_called` / `goal`；
- 网页 `model-test.html` 版本下拉选择 **`v8_vla 统一 VLA`**；
- 页面在 unified 版本隐藏安全矩阵显示并给出“统一 VLA 不输出安全矩阵”提示，仍显示双框和动作表；
- 回归测试：
  - `test/model_test_v8_vla_test.js`：**全部通过**（/api/info、/api/step、无 safety 字段、双框、动作块、网页单步执行、无 JS 错误）；
  - `test/model_test_v8_pure_base_test.js`：旧版本回归仍全部通过。

## 6. 闭环验证结果（诚实记录）

固定布局闭环测试（`TEST_VERSION=v8_vla node test/model_test_v8_pure_base_closed_loop.js`，日志见
`logs/closed_loop_fixed_vla.log`）**目前失败**：

| 测试 | 结果 | 最终误差 |
|---|---:|---:|
| pick (0.03,0) → (0.03,0.20) | 失败 | 0.200 m |
| pick (0.05,0.10) → (0.03,0.20) | 失败 | 0.102 m |
| move (0.03,0) → (0.03,0.20) | 失败 | 0.200 m |

原因分析：

1. 训练样本只覆盖数据集示范帧，缺少 `v8_pure_base` 分支训练中使用的
   “扰动状态 + 合成运动学自洽 + 反事实目标”增强，在线策略一旦偏离示范状态，动作头容易过早收敛/停顿；
2. 离线指标是在模型 1 预测缓存与示范状态上评估的；闭环部署时状态由策略自己产生，存在模仿学习分布偏移；
3. 统一模型虽然加入 phase 一致性模式/力下限，但 phase 1 接近阶段在线未完全对齐目标，后续阶段跟踪器按超时推进，
   导致抓取和搬运失败。

结论：**统一 VLA 目前完成了模型训练、离线对比和网页接入/单步推理验证，但闭环效果还没有达到 `v8_pure_base` 的水平。**
若继续迭代，建议下一步把 `v8_pure_base` 的合成/反事实扰动状态也加入 VLA 训练（或采用 DAgger/在线回放），
并对抓取接近和搬运的闭环分布做专门增强后再做同样的闭环对比。

## 7. 主要文件

- `model_vla.py`：统一 VLA 模型
- `dataset_vla.py`：统一数据集
- `cache_features_vla.py`：冻结视觉-语言特征缓存
- `train_vla.py` / `configs/vla.yaml`：阶段 1 训练
- `configs/vla_ft.yaml`：阶段 2 微调
- `evaluate_vla.py`：与 `v8_pure_base` 的离线对比评估
- `outputs/model_vla/best_pred.pt`：最终权重
- `outputs/eval/report_test_vla.{json,md}`：离线报告
