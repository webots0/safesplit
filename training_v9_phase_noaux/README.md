# training_v9_phase_noaux — 阶段拆分 Model1 去掉 threshold / gate 辅助损失后的迁移训练

本目录不改动 `training_v9_phase` 及旧权重；从刚才训练完成的阶段模型权重继续迁移训练。

## 改动点

模型 1 两部分（Model1A 抓取 / Model1B 搬运放置）损失函数去掉两项辅助损失：

- 去掉 `threshold_loss`（软阈值 BCE）；
- 去掉 `gate_aux_loss`（软门控 BCE）。

保留：

```text
L = 1.0 * SmoothL1(safety, mask)
  + 1.0 * bbox_visible加权(SmoothL1(beta=0.05) + GIoU)
  + 0.5 * BCE(done)
```

注意：只是训练期去掉这两项辅助损失；`safety` 输出保留，部署/网页门控仍然按 `safety` 列均值 `< 0.95` 计算。`threshold_logits` / `gate_logit` 头保留在模型里但不再参与损失。

## 数据

- 仍然只使用 500 条子集：`training_v8_ft500/subset_500.json`（ep_000001–ep_000500，train 400 / val 50 / test 50 = 80%/10%/10%），其余 500 条忽略；
- 阶段标签来自 `dataset_v9_phase`：
  - Model1A（grasp）：`phase_a_train` 帧，bbox=抓取物体框，done=grasp_done_now；
  - Model1B（place）：`phase_b_train` 帧，bbox=放置区框，done=task_done_now。

## 迁移初始化与轮数

| 模型 | 初始化权重 | 轮数 |
|---|---|---:|
| Model1A | `training_v9_phase/outputs/model1_grasp/best.pt`（全部 172 张量加载） | 15 |
| Model1B | `training_v9_phase/outputs/model1_place/best.pt`（全部 172 张量加载） | 15 |
| Model2 Stage B | `training_v9_phase/outputs/model2_stageb/best_pred.pt`（阶段感知模型2） | 15 |

- lr：主干 `5e-5`，encoder `2.5e-5`，Model1B bbox 分支 `1e-4`；warmup+cosine，`num_workers=0`；
- Model1A/B 串行训练；完成后缓存新阶段预测并迁移微调 Model2 Stage B；
- 输出：`outputs/model1_grasp/best.pt`、`outputs/model1_place/best.pt`、`outputs/model2_stageb/best_pred.pt`、`outputs/phase_preds/`。

## 文件

- `losses_model1_noaux.py`：三项损失（safety + bbox + done）
- `train_model1_phase.py`：`--phase grasp|place` 训练（15 epochs）
- `dataset_phase.py`：复用 500 条子集与 dataset_v9_phase 阶段标签
- `cache_phase_preds.py`：缓存 Model1A/Model1B 阶段预测
- `finetune_model2_phase.py`：阶段感知 Model2 Stage B 迁移微调
- `run_noaux_pipeline.py`：严格串行流水线
- `configs/model1_grasp.yaml`、`configs/model1_place.yaml`、`configs/model2_stageb_phase.yaml`
- 日志：`logs/pipeline_noaux.log`、`logs/pipeline_noaux_stdout.log`

## 运行

```bash
python -u training_v9_phase_noaux/run_noaux_pipeline.py
```

## 测试网页接入

`server/infer_server.py` 新增版本 `v9_phase_noaux`（默认版本）：

- 加载 `training_v9_phase_noaux` 的 Model1A/Model1B/Model2；
- 其他接口、阶段状态机、`model_test_app.js` 阶段切换逻辑与 `v9_phase` 完全一致（通用 `phase_split` 机制）；
- 测试：`test/model_test_v9_phase_noaux_test.js`。

## 训练结果（已完成）

- Model1A（grasp）：15 epochs 完成，best epoch 13；
  - val：safety_mae=0.0354、gate_f1=0.9743、false_safe=0.0371、bbox_mIoU=0.8288、center_err=0.423 px、done_f1=0.9992；
- Model1B（place）：15 epochs 完成，best epoch 14；
  - val：safety_mae=0.0191、gate_f1=0.9611、false_safe=0.0546、bbox_mIoU=0.8237、center_err=0.823 px、done_f1=0.9989；
- 阶段预测缓存已生成：`outputs/phase_preds/{train,val,test}.pt`；
- 阶段感知 Model2 Stage B：15 epochs 完成（best_pred epoch 6）：
  - best_pred_val_loss=0.24159、pred_dq_mae=0.01275 rad、pred_mode_acc=0.9729、pred_force_mae=0.2897 N；
  - GT val：val_loss=0.09763、dq_mae=0.00338 rad、mode_acc=0.9925、force_mae=0.1487 N；
- 测试网页接入：服务端默认版本 `v9_phase_noaux`，`test/model_test_v9_phase_noaux_test.js` 全部通过；
  多步浏览器测试观察到 `Model1A(抓取) → Model1B(搬运放置)` 阶段切换且无 JS 错误。
- 对比 `training_v9_phase`（含 threshold/gate 辅助损失）：去掉两项后 bbox 定位/safety MAE 略有提升，但 safety 阈值门控 f1 略降（false_safe 上升约 2 个百分点）；部署时门控仍使用 safety 列均值 <0.95。
