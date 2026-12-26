# training_v8_pure_base_v10 — v10 新数据集（多样尺寸障碍物 + 全桌面/全高度初始姿态）继续训练

在 `v8_pure_base_full1000` 基础上，用新采集的 500 组 `dataset_v10_obstacle_pose` 继续训练完整两模型
（模型1双框 + 模型2 base/transport/grasp），并接入测试网页验证。旧数据集、旧目录、旧权重与旧版本全部保留。

## 1. dataset_v10_obstacle_pose（500 组）

- 10 条固定指令 × 10 个初始高度带 × 每组合 5 条 = 500 组
- train 400 / val 50 / test 50（按 instruction_id × initial_state_id 分层，无跨 split 泄漏）
- 障碍物：每 Episode 随机 5 个，形状随机 box/cylinder，位置随机，尺寸随机：
  - box：宽/深 0.03–0.14 m，高 0.025–0.18 m
  - cylinder：半径 0.012–0.05 m，高 0.03–0.18 m
- 初始末端工具位姿：x∈[-0.88, 0.18] m、z∈[-0.41, 0.41] m 覆盖可达桌面全区域，
  y∈[0.06, 0.66] m 覆盖桌面到最大可达高度的 10 个高度带（每带 0.06m）；
  solveIK 求 q_init，夹爪竖直向下，qd=0；拒绝与目标/障碍物重叠的低位初始位姿
- 相机、状态/动作定义、安全矩阵、bbox、L_MAX=160 与 dataset_v8 一致

## 2. 继续训练流程

1. 模型1双框：从 `training_v8_pure_base_full1000/outputs/model1_2box_rest500/best.pt` 初始化，
   在 `dataset_v10_obstacle_pose` train 400 上训练 5 epochs
2. 用新模型1生成 v10 预测缓存
3. 模型2 base：从 full1000 base 初始化，用 v10 新缓存训练 20 epochs
4. 模型2 transport：从 full1000 transport 初始化，用新 base + v10 新缓存训练 100 epochs
5. 模型2 grasp：从 full1000 wrapper 初始化 grasp_head，用新 base/transport + v10 新缓存训练 100 epochs
6. 组装 `model2_pure_base_v10`，服务端版本 `v8_pure_base_v10`

结果待训练/测试完成后补充。


## 3. 训练结果

- 模型1双框（20 epochs）：最优 epoch 18，val_loss=0.5919，bbox_mIoU=0.6901，place_mIoU=0.9179，bbox_center_err=2.98px，done_F1=0.9993
- 模型2 base（20 epochs）：最优 epoch 18，val_pred dq_mae=0.00477，mode_acc=0.9947
- 模型2 transport（100 epochs）：最优 epoch 88，val_pred dq_mae=0.00306
- 模型2 grasp（100 epochs）：最优 epoch 92，val_pred dq_mae=0.02668（因模型1在宽姿态+大障碍物下抓取框误差增大，pred 分支误差偏高；GT 输入 dq_mae=0.00452）

## 4. 测试网页接入与验证

服务端版本：`v8_pure_base_v10`，测试网页：`http://127.0.0.1:7860/model-test.html`

- 相同旧范围 20 组随机初始状态：17/20（85.0%）
  - pick_standard 8/8，pick_interior 5/6，move_standard 4/6
- 全高度带 30 组宽姿态测试（10 个高度带 × 3，x/z 覆盖可达桌面全区域）：20/30（66.7%）
  - pick_standard 11/12，pick_interior 5/9，move_standard 4/9
- 自定义路径阻挡障碍物 20 组（10 pick + 10 move，障碍物 0.16×0.05×0.18m 位于路径中点）：10/20（50.0%）
  - pick_standard 6/10，move_standard 4/10
  - **20/20 轨迹检测到与障碍物相交，0 个“无相交且成功”用例** → 模型任务完成率有提升，但仍无真正避障能力

说明：当前物理引擎不包含机械臂-障碍物刚体碰撞，障碍物碰撞统计为页面 AABB 近似评估；页面随机障碍物仍使用旧固定尺寸，v10 的随机尺寸障碍物分布主要体现在训练数据集中。
