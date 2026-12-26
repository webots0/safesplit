# training_v8_vla_dagger — 统一 VLA + 合成扰动/反事实增强

在 `training_v8_vla` 的统一纯 VLA 基础上，加入与 `v8_pure_base` 相同思路的离线增强：

- 合成扰动状态（扰动 q / ee_2d）；
- 反事实抓取/放置目标（重新采样物体位置和放置区）；
- 按相机几何重新投影 `bbox_grasp` / `bbox_place`；
- 用离线几何伺服重新生成抓取/搬运 Δq 标签。

**模型输入输出不变**：

```text
输入：video[12,3,128,128] + instruction_id + action_hist[160,9] + state_hist[12,43]
输出：action_chunk[2,9] + bbox_grasp[4] + bbox_place[4] + done_logit
```

- 不输出 safety 安全矩阵；
- 不输出 threshold / gate 字段；
- 服务端不计算 goal / 坐标反投影 / 解析 IK；
- 所有增强只在离线训练时使用，部署仍是纯模型单次前向。

## 1. 实现内容

### 数据增强（`dataset_vla_aug.py`）

同一份 `dataset_v8` 500 子集（train 400 / val 50 / test 50）：

- 真实帧：train 25,559；phase 1/2 使用几何抓取伺服标签，phase 6 使用几何搬运伺服标签，其余 phase 使用演示动作；
- 合成增强（仅 train）：
  - phase 1/2：每个真实帧 2 个扰动 q/ee_2d 样本，局部/真实物体位置采样，重投影 bbox_grasp，重算抓取伺服标签；
  - phase 6：每个真实帧 2 个扰动 q/ee_2d 样本，局部/真实放置区采样，重投影 bbox_place，重算搬运伺服标签；
- 增强后训练样本：**50,532**；
- val/test 只使用真实帧，不增强，保证与基线对比公平。

### 动作融合

最终版本为避免闭环时动作历史/视觉 token 分布漂移，动作融合 Transformer 的视觉 token 与动作历史上下文字段置零，
只使用：

```text
state tokens[12] + bbox_grasp token + bbox_place token
```

视觉-语言-动作历史 backbone 仍用于预测双框与终止概率；整体仍是一个统一模型、单次前向、无安全矩阵。
该设置是在 v8_vla 闭环失败后做的鲁棒性调整，模型输入输出接口不变。

### 训练

- 初始化：`training_v8_vla/outputs/model_vla/best_pred.pt`；
- 阶段 1：4 epochs，lr=2e-4，合成增强数据 50,532；
- 阶段 2：4 epochs，lr=1.5e-4；
- 最终权重：`outputs/model_vla_dagger/best_pred.pt`。

命令：

```bash
# 生成基础 VLA 特征缓存（若尚未生成）
python -u training_v8_vla/cache_features_vla.py \
    --config training_v8_vla/configs/vla.yaml

# 合成扰动/反事实增强训练
python -u training_v8_vla_dagger/train_vla_dagger.py \
    --config training_v8_vla_dagger/configs/vla_dagger.yaml

# 第二阶段微调
python -u training_v8_vla_dagger/train_vla_dagger.py \
    --config training_v8_vla_dagger/configs/vla_dagger_ft.yaml
```

## 2. 离线对比（test 3,241 帧，同一批模型 1 预测框/同一监督目标）

报告：`outputs/eval/report_test_vla.md` / `.json`

| 模型 | dq_mae_rad | mode_acc | dgap_mae_m | force_mae_N | chunk_ade_rad |
|---|---:|---:|---:|---:|---:|
| `v8_vla_dagger` | 0.00589 | 0.94652 | 0.00030 | 0.24306 | 0.01424 |
| `v8_pure_base` | **0.00566** | **0.97310** | **0.00023** | **0.09940** | **0.01354** |

分阶段 Δq MAE：

| phase | samples | v8_vla_dagger | v8_pure_base |
|---:|---:|---:|---:|
| 0 OPEN | 50 | 0.00856 | 0.00498 |
| 1 MOVE_ABOVE | 549 | **0.00796** | 0.01160 |
| 2 DESCEND | 348 | **0.00473** | 0.00509 |
| 3 CLOSE | 141 | 0.00212 | 0.00078 |
| 4 FORCE_RAMP | 194 | 0.00302 | 0.00226 |
| 5 LIFT | 203 | 0.00368 | 0.00227 |
| 6 TRANSPORT | 703 | 0.00881 | 0.00655 |
| 7 LOWER | 203 | 0.00381 | 0.00181 |
| 8 RELEASE | 111 | 0.00307 | 0.00226 |
| 9 RETRACT | 205 | 0.00381 | 0.00288 |
| 10 HOME | 534 | **0.00548** | 0.00588 |

整体 Δq 已接近基线，抓取接近/下降 phase 1/2 优于基线；搬运 phase 6、force/mode 仍弱于基线。

## 3. 测试网页接入（`v8_vla_dagger`）

服务端新增版本 **`v8_vla_dagger`**：

- 单模型 `UnifiedVLAModel`，一次前向输出动作块 + 双框 + done；
- `/api/step` 响应不含 `safety` / `act_means` / `gate_called` / `goal`；
- 网页版本下拉选择 **`v8_vla_dagger 增强 VLA`**（安全矩阵区域显示“统一 VLA：不输出安全矩阵”）；
- 回归测试：`test/model_test_v8_vla_dagger_test.js` **全部通过**。

## 4. 闭环验证对比

固定布局闭环测试（`TEST_VERSION=v8_vla_dagger node test/model_test_v8_pure_base_closed_loop.js`，
日志 `logs/closed_loop_fixed_vla_dagger.log`）：

| 测试 | v8_pure_base | v8_vla（无增强） | v8_vla_dagger（增强） |
|---|---:|---:|---:|
| pick (0.03,0) → (0.03,0.20) | 通过 0.0051m | 失败 0.200m | **通过 0.0333m** |
| pick (0.05,0.10) → (0.03,0.20) | 通过 0.0257m | 失败 0.102m | 失败 0.102m |
| move (0.03,0) → (0.03,0.20) | 通过 0.0220m | 失败 0.200m | 失败 0.350m |

结论：

- 合成扰动/反事实增强把标准 pick 从失败变为通过，说明离线增强对抓取接近分布有效；
- 但统一 VLA 在内部物体 pick 和 move 任务上仍未达到 `v8_pure_base`；
- 主要差距仍在抓取后段/搬运阶段的状态分布与 mode/force 稳定性；后续可继续加入 DAgger 在线回放、
  更多 move/pick 封装的合成样本，或把动作头改为更稳的分技能专家。


---

## 5. 第二轮改进：指令上下文 + 更多搬运/交通合成覆盖（`v8_vla_dagger2`）

针对第一轮 `v8_vla_dagger` 闭环中 move 失败、内部物体 pick 失败的问题，第二轮做了两项训练侧改进（输入输出仍不变）：

1. **动作融合加入 instruction 上下文 token**：
   - 视觉-语言 backbone 输出 `instr` 嵌入；
   - 动作融合 Transformer 的 context token 使用 instruction 嵌入（而非零向量/动作历史），
     让 pick 与 move 等任务指令重新进入动作头，同时继续屏蔽易漂移的视频/动作历史 token。
2. **更多搬运/交通阶段合成覆盖**：
   - `synth_transport`: 2 → 4，每个 phase=6 真实帧生成 4 个扰动 q/ee_2d + 反事实放置区样本；
   - 训练样本从 50,532 增加到 61,651；
   - 阶段训练 3 epochs，lr=1.5e-4，初始化自第一轮 `outputs/model_vla_dagger/best_pred.pt`；
   - 最终权重：`outputs/model_vla_dagger2/best_pred.pt`。

### 离线对比（test 3,241 帧）

报告：`outputs/eval_dagger2/report_test_vla.md`

| 模型 | dq_mae_rad | mode_acc | force_mae_N | chunk_ade_rad |
|---|---:|---:|---:|---:|
| `v8_vla_dagger2` | **0.00564** | 0.94652 | 0.23149 | 0.01358 |
| `v8_pure_base` | 0.00566 | 0.97310 | 0.09940 | 0.01354 |

分阶段 Δq MAE：

- `MOVE_ABOVE`：0.00712 vs 基线 0.01160
- `DESCEND`：0.00372 vs 基线 0.00509
- `TRANSPORT`：0.00881 vs 基线 0.00655

### 网页接入与回归

服务端新增版本 **`v8_vla_dagger2`**，当前运行中：

- 页面选择 `v8_vla_dagger2 增强 VLA`；
- `/api/info` / `/api/step` 回归测试 `test/model_test_v8_vla_dagger2_test.js` 全部通过；
- 响应仍不含 safety / act_means / gate_called / goal，仍为纯 VLA 动作+双框输出。

### 固定布局闭环对比

日志：`logs/closed_loop_fixed_vla_dagger2.log`

| 测试 | v8_pure_base | v8_vla | v8_vla_dagger | v8_vla_dagger2 |
|---|---:|---:|---:|---:|
| pick (0.03,0) → (0.03,0.20) | 通过 0.0051m | 失败 0.200m | 通过 0.0333m | **通过 0.0256m** |
| pick (0.05,0.10) → (0.03,0.20) | 通过 0.0257m | 失败 0.102m | 失败 0.102m | 失败 0.139m |
| move (0.03,0) → (0.03,0.20) | 通过 0.0220m | 失败 0.200m | 失败 0.350m | **通过 0.0364m** |

第二轮把 move 任务从失败变为成功，标准 pick 也通过；目前只剩内部物体 pick 尚未通过（失败发生在 30 步时模型1判定完成/抓取保持不足）。
后续若继续完善，建议针对内部物体位置做更多 DAgger 在线回放或专门的反事实物体位置覆盖。
