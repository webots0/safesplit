# 数据集卡片：pick_place_force_dataset_v10_500ep（宽范围初始位姿 + 多样尺寸障碍物）

- **版本**：v10-500ep-broad-pose-varied-obstacles-128-lmax160（10 条指令 × 10 个初始高度带 × 每组合 5 条 = 500 条 Episode；每条单路 128×128 RGB；L_MAX=160）
- **与旧数据集关系**：独立输出到 `dataset_v10_obstacle_pose/`；旧 `dataset_v0/`–`dataset_v9_phase`、旧模型/训练产物和原有代码均未修改。
- **任务/指令**：10 条固定指令（5 类目标物体 × move / pick），每条指令 50 条 Episode（10 个高度带 × 5 条）。
- **初始状态**：x/z 覆盖可达桌面全区域（x∈[-0.88,0.18]，z∈[-0.41,0.41]），y 覆盖桌面到最大可达高度的全区间（[0.06,0.66]），按 10 个高度带分层随机；solveIK 求 q_init，夹爪竖直向下，qd=0；拒绝与目标/障碍物重叠的低位初始位姿。
- **障碍物**：每 Episode 随机 5 个障碍物，形状随机 box/cylinder，尺寸随机（box 宽/深 0.03–0.14m、高 0.025–0.18m；cylinder 半径 0.012–0.05m、高 0.03–0.18m），位置随机；5 个随机障碍物 + 2 个干扰物。
- **相机**：与 v8 一致，单相机 cam0 固定在桌面中央高处 [-0.18,2.05,0]，垂直俯视桌面中心，绕竖直轴随底座偏航 q[0] 同步旋转，128×128 RGB @4Hz。
- **Episode 划分**：按 instruction_id × initial_state_id 分层，每组合 5 条；val state==instruction（50），test state==(instruction+5)%10（50），train 400；train/val/test = 400/50/50（80%/10%/10%），无跨 split 泄漏。
- **动作历史 / 状态 / 动作 / 安全矩阵 / 目标框 / 完成标签**：格式与 v8 一致（L_MAX=160，43 维状态，9 维动作，safety [12,5]，bbox [4]，done 标签）。
- **故障/限制**：障碍物仍为静态视觉物体，物理引擎未建模机械臂-障碍物碰撞；全为成功示范；成功标签为仿真规则 bootstrap。
- **文件结构**：metadata/、episodes/ep_XXXXXX/{frames/cam0/, meta.json, decisions.json, samples.jsonl}、samples/{train,val,test}_index.jsonl、stats/{dataset_stats.json, validation_report.json, layouts.json, episode_summaries.json}、dataset_card.md。