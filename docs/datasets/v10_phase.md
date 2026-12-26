# 数据集卡片：robo_phase_split_dataset_v10（阶段拆分 · 500 条 · 80% 训练）

- **版本**：v10-phase-split-from-v10-broad-pose-varied-obstacles-128-lmax160；由 `dataset_v10_obstacle_pose` 的 500 条 Episode 派生（帧图像仍引用 `dataset_v10_obstacle_pose/episodes/ep_XXXXXX/frames/cam0`，不复制图像，不修改旧数据集）。
- **用途**：把 Model1 拆成两个阶段模型：`Model1A`（抓取阶段，bbox=目标物体框，done=抓取完成概率）与 `Model1B`（搬运放置阶段，bbox=目标放置区框，done=整体任务完成概率）。
- **划分**：沿用 按 `instruction_id × initial_state_id` 单元分层：train 400 / val 50 / test 50 = 80%/10%/10%；每个 `(instruction, state)` 组合 5 条，无跨 split 泄漏。
- **阶段切分**：`f_grasp_done` = `FORCE_RAMP` 后第一次进入 `LIFT`(pick) / `TRANSPORT`(move) 的帧（已找到 500/500 条）；阶段边界相位分布：{"TRANSPORT":250,"LIFT":250}。
- **帧标签**：`labels.json` 逐帧给出 `phase_id`（-1 pre-roll / 0 grasp / 1 place）、`phase_a_train`、`phase_b_train`、`grasp_done_now`、`task_done_now`、`bbox_grasp*`、`bbox_place*`、`place_center_2d`。
- **Model1A 样本**：`phase_a_train=1` 的帧 = `task_start_frame .. f_grasp_done-1` 主段 + `f_grasp_done .. f_grasp_done+12` 完成尾段（约 12 帧，用于 grasp done 正样本）；bbox 使用原目标物体框；done 标签为 `grasp_done_now`；safety 沿用原 `safety_target` / `safety_mask`。
- **Model1B 样本**：`phase_b_train=1` 的帧 = `f_grasp_done .. N-1`（含 LIFT/TRANSPORT/LOWER/RELEASE/RETRACT/HOME/DONE tail）；bbox 使用新增 `bbox_place`（放置区半径 0.055m 圆在桌面 y=0.0012m 上按每帧 `camera_quaternion` 投影 32 点得到的外接框，归一化 xyxy）；done 标签沿用 `done_now`。
- **动作历史**：两个阶段都从任务开始累计到当前帧之前（不因阶段切换重置），未调用模型2的步填 0 且 mask=1，L_MAX=160。
- **放置区 bbox 校验**：按每帧相机四元数投影，与采集相机位姿一致；valid 率 100.00%；DONE 帧目标物体中心落在 place_bbox（±0.02）比例 100.00%。
- **统计**：总帧 45402，任务帧 39902；阶段 A 主段 13989 帧 + A 尾段 6500 帧（A 训练样本 20489）；阶段 B 25913 帧；grasp done 正样本 25913，task done 正样本 13587。
- **文件结构**：`episodes/ep_XXXXXX/labels.json`、`metadata/`、`samples/{train,val,test}_phase_index.jsonl`、`stats/`、`dataset_card.md`。
- **说明**：`bbox_place_visible` 为 32 个圆周采样点落在图像 [0,1] 内的比例（离线无遮挡射线，代表画面内可见比例）；`bbox_grasp_visible` 沿用 dataset_v8 的 5×5 射线可见度。