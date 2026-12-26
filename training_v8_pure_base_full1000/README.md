# training_v8_pure_base_full1000 — 前500组 + 剩余500组顺序完整训练

数据集共 1000 组（`ep_000001–ep_001000`）。此前 `v8_pure_base` / `v8_pure_base_rest500` 的模型 1 和
base / transport 仍主要来自前 500 组，只对 grasp_head 在剩余 500 组上继续训练。
本目录在全部新文件、新输出目录中补齐完整训练流程，旧目录、旧权重、旧服务版本全部保留不动。

## 1. 数据

剩余 500 组子集：`subset_rest500.json`

- 总剩余：500 组（`ep_000501–ep_001000`）
- train：400 组
- val：50 组
- test：50 组
- 沿用 `instruction_id × initial_state_id` 分组，无跨 split 泄漏

## 2. 完整训练流程

1. **模型 1 双框**
   - 初始化：`training_v8_2box/outputs/model1_2box/best.pt`（前 500 组权重）
   - 数据：剩余 500 组 train 400（30,671 帧）/ val 50（3,805 帧）
   - 训练全部模型 1 参数（bbox_grasp / bbox_place / safety / gate / done）5 epochs
   - 输出：`outputs/model1_2box_rest500/best.pt`

2. **重新缓存模型 1 预测**
   - 用新模型 1 对剩余 500 组生成预测缓存
   - 输出：`outputs/model1_preds_rest500/{train,val,test}.pt`

3. **模型 2 base**
   - 初始化：`training_v8_2box/outputs/model2_2box/best_pred.pt`
   - 数据：剩余 500 组 + 新模型 1 预测缓存
   - 输出：`outputs/model2_base_rest500/best_pred.pt`

4. **模型 2 TRANSPORT 分支**
   - base：新训练的 `model2_base_rest500`
   - 数据：剩余 500 组 phase=6 + 合成增强 + 新预测缓存
   - 输出：`outputs/model2_pure_rest500/best_pred.pt`

5. **模型 2 抓取分支与完整 wrapper**
   - base：新 `model2_base_rest500`
   - transport：新 `model2_pure_rest500`
   - grasp_head 初始化：前 500 组 `v8_pure_base` 权重
   - 数据：剩余 500 组 phase=1/2 + 反事实/合成增强 + 新预测缓存
   - 输出：`outputs/model2_pure_base_full1000/best_pred.pt`

6. **服务端版本**
   - 版本名：`v8_pure_base_full1000`
   - 模型 1：新模型 1 权重
   - 模型 2：新完整 wrapper 权重
   - 用相同 20 组随机初始状态做闭环测试

## 3. 训练结果

### 模型 1 双框（5 epochs）

- 最优 epoch：5
- `val_loss`: 0.3993 → **0.3709**
- `safety_mae`: 0.0264
- `gate_f1`: 0.9797
- `bbox_mIoU`: 0.8157
- `place_bbox_mIoU`: 0.9249
- `done_f1`: 0.9989
- 权重：`outputs/model1_2box_rest500/best.pt`

### 预测缓存

- 用新模型 1 生成剩余 500 组缓存：train 30,671 / val 3,805 / test 3,879
- 输出：`outputs/model1_preds_rest500/{train,val,test}.pt`

### 模型 2 base（20 epochs）

- 最优 epoch：6
- `val_pred dq_mae`: 0.00478
- `val_pred mode_acc`: 0.9936
- 权重：`outputs/model2_base_rest500/best_pred.pt`

### 模型 2 transport 分支（100 epochs）

- 最优 epoch：99
- `val_pred dq_mae`: 0.00355
- 权重：`outputs/model2_pure_rest500/best_pred.pt`

### 模型 2 grasp 分支 / 完整 wrapper（100 epochs）

- 最优 epoch：80
- `val_pred dq_mae`: 0.00861
- `val_pred mode_acc`: 0.9706
- 权重：`outputs/model2_pure_base_full1000/best_pred.pt`

### 离线评估（剩余 500 组 test，882 个抓取帧）

报告：`outputs/eval/report_test_base.json`

| 输入 | 模型 | dq_mae_rad | mode_acc |
|---|---|---:|---:|
| 新模型1预测 bbox | 完整 `v8_pure_base_full1000` | 0.00929 | 0.9983 |
| 新模型1预测 bbox | 新 base | 0.01988 | 0.9983 |
| GT bbox | 完整 `v8_pure_base_full1000` | 0.00487 | 0.9983 |

## 4. 服务端版本

服务端新增版本 **`v8_pure_base_full1000`**：

- 模型 1：`training_v8_pure_base_full1000/outputs/model1_2box_rest500/best.pt`
- 模型 2：`training_v8_pure_base_full1000/outputs/model2_pure_base_full1000/best_pred.pt`
- 旧版本 `v8_pure_base`、`v8_pure_base_rest500` 等全部保留

## 5. 20 组随机初始状态闭环测试

脚本：`test/model_test_random_init_20_compare.js`  
报告：`test/random_init_20_pure_base_full1000_report.json`  
日志：`logs/random_init_20_compare.log`

| 模型 | 通过/20 | 通过率 | pick_standard | pick_interior | move_standard | 平均通过落点误差 |
|---|---:|---:|---:|---:|---:|---:|
| **`v8_pure_base_full1000`** | **19/20** | **95.0%** | **8/8 (100%)** | **5/6 (83.3%)** | **6/6 (100%)** | **0.0205 m** |
| `v8_pure_base`（前500组） | 17/20 | 85.0% | 7/8 | 4/6 | 6/6 | 0.0262 m |
| `v8_pure_base_rest500`（旧模型1 + 新 grasp） | 16/20 | 80.0% | 5/8 | 5/6 | 6/6 | 0.0228 m |
| `v8_vla_sensor_nohist_20ep_rest500` | 17/20 | 85.0% | 8/8 | 4/6 | 5/6 | 0.0290 m |

- 通过用例：1、2、3、4、5、6、7、8、10、11、12、13、14、15、16、17、18、19、20
- 失败用例：9（pick_interior，dist=0.0614 m）
- 与之前版本使用完全相同的 20 组初始状态和布局
- 相比原 `v8_pure_base`：17/20 → **19/20**；case 4、11、13 由失败转通过，仅 case 9 回退
- 相比 `v8_pure_base_rest500`：16/20 → **19/20**

## 6. 50 组随机初始状态补充测试（同一模型）

脚本：`test/model_test_random_init_50_compare.js`  
报告：`test/random_init_50_pure_base_full1000_report.json`  
日志：`logs/random_init_50_compare.log`

- 50 个初始工具位姿独立随机采样（新种子 2026122101），50 个初始状态互不相同
- 任务分布：20 组 pick_standard / 15 组 pick_interior / 15 组 move_standard，任务顺序使用固定种子打乱
- 仅测试 `v8_pure_base_full1000`

| 任务组 | 通过/组数 | 通过率 |
|---|---:|---:|
| pick_standard | 17/20 | 85.0% |
| pick_interior | 11/15 | 73.3% |
| move_standard | 15/15 | 100.0% |
| **合计** | **43/50** | **86.0%** |

- 通过用例平均落点误差：0.0240 m
- 失败用例：19、27、39、44、45、46、47
- 7 个失败用例均以模型 1 `done_prob≥0.5` 提前结束；其中 6 个未释放物体
- 同一模型 20 组测试为 19/20（95.0%），50 组扩大样本后为 43/50（86.0%），更接近稳定估计

## 7. 路径阻挡障碍物测试（测试网页新增自定义障碍物功能）

测试网页新增「路径阻挡障碍物」面板（`model-test.html` / `js/model_test_app.js`）：

- 可启用/关闭自定义障碍物
- 可设置中心 `x/z` 与尺寸 `宽×长×高`（米）
- 支持「放置路径阻挡障碍」：自动放在当前目标物体→放置区连线中点，默认 `0.16×0.05×0.18 m`
- 页面用 AABB 近似统计末端夹爪/物体与自定义障碍物的碰撞步数和最小净空（仅评估，不改变当前物理动力学；当前物理引擎不含机械臂-障碍物刚体碰撞）

测试脚本：`test/model_test_obstacle_block_full1000.js`  
报告：`test/obstacle_block_pure_base_full1000_report.json`  
日志：`logs/obstacle_block_compare.log`

测试设置：目标 `(0.03, 0.0)` → 放置区 `(0.03, 0.20)`，障碍物中心 `(0.03, 0.10)`、尺寸 `0.16×0.05×0.18 m`，20 组随机初始状态（10 组 pick_standard + 10 组 move_standard）。

| 任务组 | 通过/组数 | 通过率 | 发生障碍物相交的组数 |
|---|---:|---:|---:|
| pick_standard | 1/10 | 10.0% | 10/10 |
| move_standard | 2/10 | 20.0% | 10/10 |
| **合计** | **3/20** | **15.0%** | **20/20** |

- 3 个成功用例全部也检测到障碍物相交（穿过障碍物），没有“无碰撞且完成任务”的用例
- 失败用例主要是模型 1 提前 `done_prob≥0.5` 结束，物体多数仍在初始位置或中途位置
- 平均落点误差：0.1587 m
- 结论：模型没有避障能力；障碍物放在路径上时任务成功率从正常 20 组的 95% 降到 15%，且全部轨迹与障碍物相交
