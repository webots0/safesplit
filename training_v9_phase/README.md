# training_v9_phase — 阶段拆分 Model1A/Model1B + 阶段感知 Model2 迁移训练

本目录不改动 `training_v8`、`training_v8_ft500` 和旧数据集；从已经训练完成的
`training_v8_ft500` 模型 1 与模型 2 权重出发做迁移训练。

## 数据选择（500 条 · 80% 训练）

- 从 `dataset_v8` 的 1000 条中只取前 500 条：`training_v8_ft500/subset_500.json`（ep_000001–ep_000500）；
  **train 400 / val 50 / test 50 = 80% / 10% / 10%**，其余 500 条忽略；
- 阶段标签来自 `dataset_v9_phase/episodes/ep_XXXXXX/labels.json`：
  - **Model1A（grasp）**：`phase_a_train=1` 帧（主段 + 12 步尾段）；bbox=`bbox_grasp`（目标物体框）；done=`grasp_done_now`；
  - **Model1B（place）**：`phase_b_train=1` 帧（`f_grasp_done..N-1`）；bbox=`bbox_place`（放置区框）；done=`task_done_now`；
- 500 条子集样本数：
  - train：Model1A 15,173 / Model1B 20,786；
  - val：Model1A 1,899 / Model1B 2,621；
  - test：Model1A 1,932 / Model1B 2,609。

## 迁移训练配置

| 模型 | 初始化权重 | 重置/特化 | 数据 | 轮数 |
|---|---|---|---|---:|
| Model1A（抓取） | `training_v8_ft500/outputs/model1/best.pt` | 跳过 `done_head.*` 重新初始化（done 标签改为抓取完成）；其余权重加载 | 500 子集 phase_a_train | 15 |
| Model1B（搬运放置） | `training_v8_ft500/outputs/model1/best.pt` | 仅重新初始化 `bbox_head.2.*`，bbox 分支 lr=2e-4 适配放置区框；其余权重加载 | 500 子集 phase_b_train | 15 |
| Model2 Stage B | `training_v8_ft500/outputs/model2_stageb/best_pred.pt` | 阶段感知 bbox（A 物体框 / B 放置区框）+ 对应阶段 Model1 预测缓存混合训练 | 500 子集全部任务帧 | 15 |

损失（`losses_model1_phase.py`，与 ft500 新损失一致）：

```text
L = 1.0 * SmoothL1(safety)
  + w_thr(t) * BCE(threshold_logits, sigmoid((0.95 - safety_gt)/0.005))
  + w_gate(t) * BCE(gate_logit_from_pred_safety, soft gate target)
  + 1.0 * bbox_visible-weighted(SmoothL1(beta=0.05) + GIoU)
  + 0.5 * BCE(done)
```

后 40% 轮次将 threshold / gate 权重线性衰减到 0.2 / 0.03。

## 文件

- `dataset_phase.py`：阶段 Model1 / 阶段感知 Model2 数据集（只读 subset_500）
- `losses_model1_phase.py`：模型 1 新损失（复制自 ft500 实现）
- `train_model1_phase.py`：Model1A / Model1B 训练（`--phase grasp|place`）
- `cache_phase_preds.py`：缓存 Model1A（phase0 帧）/ Model1B（phase1 帧）预测
- `finetune_model2_phase.py`：Model2 Stage B 迁移微调
- `run_v9_phase_pipeline.py`：严格串行流水线（A → B → cache → Model2）
- `configs/`：`model1_grasp.yaml`、`model1_place.yaml`、`model2_stageb_phase.yaml`
- 输出：
  - `outputs/model1_grasp/best.pt`
  - `outputs/model1_place/best.pt`
  - `outputs/phase_preds/{train,val,test}.pt`
  - `outputs/model2_stageb/best_pred.pt`
- 日志：`logs/pipeline_v9_phase.log`、`logs/pipeline_v9_phase_stdout.log`

## 运行

```bash
python -u training_v9_phase/run_v9_phase_pipeline.py
```

## 测试网页接入

`server/infer_server.py` 新增版本 `v9_phase`（默认版本）：

- 加载 Model1A（grasp）+ Model1B（place）+ 阶段感知 Model2；
- `/api/info` 返回 `phase_split`、`phase_models`、`phase_switch`；
- `/api/step` 接收 `phase`（`grasp`/`place`）并路由到对应 Model1；
- 前端 `js/model_test_app.js`：初始 `grasp` 阶段使用 Model1A（物品框 + 抓取完成概率），
  `grasp` 阶段 done_prob ≥ 0.5 连续 2 步或物理抓取确认时切换到 `place` 阶段 Model1B
  （放置区框 + 任务完成概率），切换后锁定；模型 2 接收当前阶段 bbox 与 safety；
- 测试：`test/model_test_v9_phase_test.js`。

## 训练结果（已完成）

严格串行流水线已完成（`logs/pipeline_v9_phase.log` + 断点续训 `logs/resume_fix_v9.log`）：

- Model1A（grasp）：15 epochs 完成（第 8 轮为 best；随后早停到 12 轮后已从 last.pt 续训到第 15 轮）；
  - val（best epoch 8）：safety_mae=0.0373、gate_f1=0.9846、false_safe=0.0154、bbox_mIoU=0.8209、center_err=0.442 px、done_f1=0.9923；
  - test（50 条子集）：safety_mae=0.0385、gate_f1=0.9761、false_safe=0.0114、bbox_mIoU=0.8135、center_err=0.493 px、done_f1=0.9946；
- Model1B（place）：15 epochs 完成（best epoch 14）；
  - val：safety_mae=0.0212、gate_f1=0.9745、false_safe=0.0301、bbox_mIoU=0.7978、center_err=0.932 px、done_f1=0.9989；
  - test：safety_mae=0.0217、gate_f1=0.9772、false_safe=0.0184、bbox_mIoU=0.7837、center_err=1.420 px、done_f1=0.9996；
- 阶段预测缓存：`outputs/phase_preds/{train,val,test}.pt` 已生成；
- 阶段感知 Model2 Stage B：修复早停判断后完成 15 epochs；部署权重 `best_pred.pt`（best_pred epoch 6）：
  - val_pred_loss=0.23333、pred_dq_mae=0.01263 rad；
  - GT val：val_loss=0.09624、dq_mae=0.00390 rad、mode_acc=0.9934、force_mae=0.137 N；
- 测试网页接入：服务端默认版本 `v9_phase`，`test/model_test_v9_phase_test.js` 全部通过；
  - `/api/step` 的 `phase=grasp/place` 分别路由 Model1A/Model1B，bbox 输出符合阶段语义；
  - 浏览器多步测试中已观察到 `阶段切换 Model1A(抓取) → Model1B(搬运放置)` 且无 JS 错误。
