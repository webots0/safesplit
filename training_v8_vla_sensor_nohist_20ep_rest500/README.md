# training_v8_vla_sensor_nohist_20ep_rest500 — 用剩余 500 组继续训练无 action_hist 纯 VLA

数据集共 1000 组（`ep_000001–ep_001000`）。`v8_vla_sensor_nohist_20ep` 使用前 500 组；
本目录使用剩余 500 组（`ep_000501–ep_001000`），保留旧版本目录、权重和脚本不动。

## 1. 剩余 500 组划分

`subset_rest500.json` 与 `v8_pure_base_rest500` 使用同一剩余数据划分：

- 总剩余：500 组（`ep_000501–ep_001000`）
- train：400 组
- val：50 组
- test：50 组
- 沿用 `instruction_id × initial_state_id` 单元划分规则，80 个 train 组合 / 10 个 val 组合 / 10 个 test 组合，每个组合 5 条

## 2. 特征缓存

无 action_hist VLA 的 `action_forward_features` 只使用 bbox_grasp / bbox_place /
instruction，不使用 video_tokens、z、safety 或 done。剩余 500 组的模型 1 双框预测
缓存直接复用 `training_v8_pure_base_rest500/outputs/model1_preds_rest500`（同一
双框模型 1），并转换为本目录的 `outputs/vla_feats_rest500/{train,val,test}.pt`：

- train：30,671 帧
- val：3,805 帧
- test：3,879 帧

转换脚本：`make_vla_feats_from_preds.py`

## 3. 训练设置

- 初始化：`training_v8_vla_sensor_nohist_20ep/outputs/model_vla_sensor_nohist_20ep/best_pred.pt`
- 输入：`video[12,3,128,128] + instruction_id + state_hist[12,22]`
- 不接收 `action_hist[160,9]` / `hist_mask`
- 输出：`action_chunk[2,9] + bbox_grasp[4] + bbox_place[4]`，不输出 safety
- 数据：剩余 500 组，`synth_grasp=2`、`synth_transport=4`，增强后训练 60,935 条、验证 3,155 条
- 训练：20 epochs，lr=5e-5，warmup 5%，cosine 衰减，冻结视觉-语言 backbone，
  训练动作/融合参数 5,290,505，按验证集 `val_dq + 0.5 * val_phase126_dq` 保存最优
- 输出：`outputs/model_vla_sensor_nohist_20ep_rest500/best_pred.pt`

训练日志：`logs/train_vla_nohist_rest500.log`

### 训练结果

- 最优 epoch：**20**
- 最优验证 `val_dq_mae`：**0.00516 rad**
- 最优验证 `val_phase126_dq`：0.00559
- 最优验证 `val_mode_acc`：0.9909
- 训练 loss：0.1160（ep1）→ 0.0978（ep20），最后几轮验证误差仍在缓慢下降

## 4. 离线 test 评估（剩余500组 test，3,229 帧）

报告：`outputs/eval/report_test_vla.json`

| 模型 | dq_mae_rad | mode_acc | dgap_mae_m | force_mae_N | chunk_ade_rad |
|---|---:|---:|---:|---:|---:|
| `v8_vla_sensor_nohist_20ep_rest500` | **0.00499** | **0.98986** | 0.00022 | 0.10566 | **0.01238** |
| 原 `v8_vla_sensor_nohist_20ep`（前500组 test） | 0.00583 | 0.98974 | 0.00026 | 0.10981 | 0.01391 |

## 5. 测试网页接入

服务端新增版本 **`v8_vla_sensor_nohist_20ep_rest500`**（保留旧版本）：

- 测试网页：`http://127.0.0.1:7860/model-test.html`
- 下拉选择：`v8_vla_sensor_nohist_20ep_rest500 剩余500组无动作历史 VLA`
- `/api/info`：`unified=true`、`no_action_hist=true`
- 响应不包含 `safety` / `goal`

## 6. 20 组随机初始状态闭环测试

脚本：`test/model_test_random_init_20_compare.js`  
报告：`test/random_init_20_vla_sensor_nohist_20ep_rest500_report.json`  
日志：`logs/random_init_20_compare.log`

| 模型 | 通过/20 | 通过率 | pick_standard | pick_interior | move_standard | 平均落点误差(全部/通过) |
|---|---:|---:|---:|---:|---:|---:|
| **`v8_vla_sensor_nohist_20ep_rest500`** | **17/20** | **85.0%** | **8/8 (100%)** | **4/6 (66.7%)** | **5/6 (83.3%)** | 0.0466 / 0.0290 m |
| `v8_vla_sensor_nohist_20ep`（前500组） | 13/20 | 65.0% | 6/8 (75.0%) | 5/6 (83.3%) | 2/6 (33.3%) | 0.0655 m |
| `v8_pure_base`（前500组） | **17/20** | **85.0%** | 7/8 (87.5%) | 4/6 (66.7%) | 6/6 (100%) | **0.0262 m** |
| `v8_pure_base_rest500` | 16/20 | 80.0% | 5/8 (62.5%) | 5/6 (83.3%) | 6/6 (100%) | 0.0406 m |

通过用例：1、2、3、4、5、6、7、8、10、11、12、13、15、16、17、19、20  
失败用例：9、14、18

与之前 20 组完全相同初始状态/布局对比：
- 相比原 `v8_vla_sensor_nohist_20ep`：13/20 → **17/20**，提升 +4 个用例；
- `pick_standard`：6/8 → **8/8**（case 3、4 由失败转通过）；
- `pick_interior`：5/6 → 4/6（case 11 通过，但 case 9、14 回退）；
- `move_standard`：2/6 → **5/6**（case 15、16、20 通过，case 18 仍失败）；
- 失败用例均为跑满 200 步达到最大决策步数，不是模型 1 提前 done；
- 平均通过落点误差 0.0290 m（原 20 轮版为 0.0425 m）。

## 7. 50 组随机初始状态补充测试（同一模型，与 full1000 相同 50 组）

脚本：`test/model_test_random_init_50_compare.js`  
报告：`test/random_init_50_vla_sensor_nohist_20ep_rest500_report.json`  
日志：`logs/random_init_50_compare.log`

- 与 `v8_pure_base_full1000` 的 50 组测试使用完全相同的 50 个随机初始状态、布局和任务顺序
- 任务分布：20 pick_standard / 15 pick_interior / 15 move_standard

| 模型 | 通过/50 | 通过率 | pick_standard | pick_interior | move_standard | 平均通过落点误差 |
|---|---:|---:|---:|---:|---:|---:|
| `v8_pure_base_full1000` | **43/50** | **86.0%** | **17/20** | **11/15** | 15/15 | **0.0240 m** |
| `v8_vla_sensor_nohist_20ep_rest500` | 35/50 | 70.0% | 11/20 | 9/15 | 15/15 | 0.0293 m |

- `v8_vla_sensor_nohist_20ep_rest500` 通过用例：1、2、4、5、6、7、9、10、12、13、14、15、17、18、19、20、21、26、29、30、31、32、33、34、35、37、38、39、40、41、42、45、46、48、49
- 失败用例：3、8、11、16、22、23、24、25、27、28、36、43、44、47、50
- 15 个失败用例全部跑满 200 步达到最大决策步数；均非模型 1 提前 done
- 同一模型 20 组测试为 17/20（85.0%），50 组扩大样本后为 35/50（70.0%）
