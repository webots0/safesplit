# training_v8_ft500 — 从已完成模型 1 继续训练（新损失 · 500 条 · 80% 训练）

本目录不修改 `training_v8/` 的旧权重、日志和代码；只从
`training_v8/outputs/model1/best.pt`（1000 条 / 25 轮训练完成的最优模型）继续训练新的模型 1。

## 1. 数据选择（500 条 · 训练集 80%）

- 使用 `dataset_v8` 的 `ep_000001`–`ep_000500`（原有 500 条），生成 `subset_500.json`；
- 按原有 `instruction_id × initial_state_id` 单元划分：
  - **train 400 / val 50 / test 50 = 80% / 10% / 10%**；
  - 100 个 `(instruction, state)` 组合，每组合 5 条；无同单元泄漏。
- 逐帧数据与 `dataset_v8` 共用 `training_v8/cache/frames_cam0_u8.npy`（128×128 memmap），不重复拷贝。

## 2. 新损失设计（`losses_model1_ft500.py`）

```text
L_total = w_safety * L_safety
        + w_threshold * L_threshold
        + w_gate * L_gate
        + w_bbox * L_bbox
        + w_done * L_done
```

- `L_safety`：mask 后 SmoothL1(beta=1) 回归未来 12 步 × 5 执行器安全系数；
- `L_threshold`：软阈值标签 `sigmoid((0.95 - safety_gt)/tau_thr)` 的 BCE（正类=不安全 `<0.95`；`0.95→0.5`），避免硬 0/1 在阈值边界跳变；
- `L_gate`：与部署门控规则对齐的软门控 BCE：
  - 真值软标签由真值 safety 列均值最小值构造：`sigmoid((0.95 - min_j mean_k(safety_gt))/tau_gate)`；
  - 预测 logit 直接由预测 safety 同样构造：`(0.95 - min_j mean_k(safety_pred))/tau_gate`；
  - 不再依赖与部署路径不一致的独立 `gate_head` 硬标签 BCE；
- `L_bbox`：`bbox_visible` 软加权（`clamp(vis, 0.2, 1.0)^power`）+ SmoothL1(beta=0.05) + GIoU；
- `L_done`：BCE（默认 label smoothing=0，避免对极自信 logit 产生额外惩罚）。

基础权重（也是验证 loss 的固定参考权重，保证跨 epoch 可比）：

| 项 | 权重 |
|---|---:|
| safety | 1.0 |
| threshold | 0.4 |
| gate | 0.15 |
| bbox | 1.0 |
| done | 0.5 |

后段调度：从 60% 训练进度开始，`threshold` 权重线性衰减到 0.2、`gate` 线性衰减到 0.03，避免后期辅助分类项反弹拖累验证 loss。

## 3. 训练配置

- 初始化：`training_v8/outputs/model1/best.pt`（权重完整匹配加载）；
- 默认 **10 epochs**（`--epochs` 可覆盖），`lr=1e-4`，`lr_backbone=5e-5`，warmup+cosine，`num_workers=0`；
- `early_stop_patience=5`；按固定参考权重的 val_loss 选 `best.pt`；
- checkpoint 保存 scheduler / GradScaler / best 状态，`--resume` 连续续训不重置学习率；
- 输出目录：`training_v8_ft500/outputs/model1/`（`best.pt`、`last.pt`、`train_log.jsonl`、`summary.json`、`config_used.json`、`ft500_meta.json`）。

## 4. 运行

```bash
python -u training_v8_ft500/train_model1_ft500.py \
    --config training_v8_ft500/configs/model1_ft500.yaml
```

## 5. 模型 2 是否需要重新训练

- 只评估新模型 1 的离线指标（safety / gate / bbox / done）时：**模型 2 不需要动**；
- 若要把新模型 1 用于双模型闭环测试/部署：**需要重新训练模型 2 的 Stage B（部署权重）并向 Stage A 兼容**（本次采用与模型 1 相同的 500 条子集 ep_000001–ep_000500，train 400 / val 50 / test 50，不从全量 1000 训练）：
  1. 用新模型 1 对所选数据重新生成 `safety/bbox` 预测缓存；
  2. 以现有 `training_v8/outputs/model2/stageA_best.pt`（GT 输入训练，与模型 1 输出无关）初始化；
  3. 用新缓存重新微调 Stage B，按 `val_pred_loss` 选最优部署权重；
  4. 重新做 test 评估和闭环验证。
- Stage A 使用 GT `safety/bbox`，不依赖模型 1，因此可以保留复用；Stage B 的输入分布依赖模型 1 预测，必须匹配重训。


## 6. 本次迁移训练结果（已完成 · 10 epochs）

- 初始化：`training_v8/outputs/model1/best.pt`（matched=172/172）
- 训练集：400 条 / 30,759 样本；验证集：50 条 / 3,870 样本；test：50 条 / 3,891 样本
- 最佳 checkpoint：`outputs/model1/best.pt`（**epoch 7**）
- 训练日志：`logs/train_model1_ft500.log`、`outputs/model1/train_log.jsonl`
- 评估报告：`outputs/eval/report_test_ft500.{json,md}`

### test split（50 条 Episode / 3,891 样本）对比

| 模型 | epoch | 新损失 val_loss | safety_mae | gate_f1 | false_safe | false_call | bbox_mIoU | center_err_px | done_f1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 新模型（ft500 新损失） | 7 | **0.2886** | 0.02691 | **0.97691** | **0.02594** | 0.10913 | **0.81833** | **0.40744** | 0.99926 |
| 旧模型（v8 1000条/25轮 baseline，同口径新损失评估） | 22 | 0.29641 | **0.02555** | 0.97208 | 0.03946 | **0.08532** | 0.81523 | 0.42080 | **0.99963** |

- 新模型 gate_f1 提升约 +0.0048、false_safe 降低约 0.0135（更少“该调用却保持”），bbox_mIoU +0.0031、中心误差降低约 0.013 px；
- safety_mae 略升 0.0014、false_call 略升约 0.0238、done_f1 略降 0.0004（仍 >0.999）；总体在门控边界与定位上更稳，但代价是更保守地多调用少量模型 2。


## 7. Stage B 重训（500 条子集）与网页接入

- 数据：与模型 1 相同的 **500 条子集** `subset_500.json`（train 400 / val 50 / test 50 = 80%/10%/10%）；
  - 训练样本：25,559；验证样本：3,220（非终止帧过滤后）
  - 注意：预测缓存文件 `outputs/model1_preds_1000/` 是全量 1000 条的新模型 1 预测，但 `Model2DatasetFT500` 按 `subset_500.json` 过滤，Stage B 实际只使用前 500 条中的 train 400 / val 50，不使用其余数据。
- 脚本：`finetune_model2_ft500.py`、配置：`configs/model2_stageb_500.yaml`
- 初始化：`training_v8/outputs/model2/stageA_best.pt`（Stage A 保留复用）
- 训练：60 epochs，`mix_prob=0.5`（GT 输入 / 新模型 1 预测输入混合）
- 产物：`outputs/model2_stageb/best_pred.pt`（**best_pred_epoch = 17**，`val_pred_loss = 0.22464`）
- 日志：`logs/train_model2_stageb_500.log`

### test split（500 子集 test 50 条 / 3,241 个有效样本）评估

| 输入 | dq_mae_rad | mode_acc | dgap_mae_m | force_mae_N | chunk_ade_rad | chunk_fde_rad |
|---|---:|---:|---:|---:|---:|---:|
| GT 输入 | 0.00495 | 0.99323 | 0.00017 | 0.12957 | 0.01387 | 0.01988 |
| 新模型 1 预测输入（部署） | 0.01363 | 0.97123 | 0.00061 | 0.28052 | 0.03362 | 0.04328 |

报告：`outputs/eval/report_test_model2_ft500.{json,md}`

### 测试网页接入

- `server/infer_server.py` 新增版本 **`v8_ft500`**（保留旧 `v8`，默认版本仍为 `v8`）：
  - 模型 1：`training_v8_ft500/outputs/model1/best.pt`
  - 模型 2：`training_v8_ft500/outputs/model2_stageb/best_pred.pt`
  - 数据集元数据：`dataset_v8`，单相机 128×128、L_MAX=160、max_steps=200、同样高位中央随底座旋转相机
- 打开 `http://127.0.0.1:7860/model-test.html`，在左上角版本下拉选择 **`v8_ft500 新损失`** 即可测试。
- `test/model_test_v8_test.js` 已扩展覆盖 `v8_ft500` 的元数据、`/api/step` 推理与网页切换显示，全部通过。
