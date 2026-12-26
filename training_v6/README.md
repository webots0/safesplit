# training_v6 — 单视角 256×256 · L_MAX=160 · 15 轮模型 1 + 60 轮模型 2

独立于旧 `training/`、`training_v4/`、`training_v5/` 的新训练文件夹；旧数据集 `dataset_v0/v2/v3/v4/v5`、旧训练脚本与旧权重均未改动。

## 数据集 `dataset_v6`（500 条）

- 10 条固定指令 × 10 个初始状态分区 S0–S9 × 每组合 5 条 = 500 条；3 train / 1 val / 1 test → 300 / 100 / 100；
- **单固定相机 cam0，256×256 RGB**，4Hz，每帧一张 256×256 PNG（`frames/cam0/`）；12 帧 = 3 秒输入窗口；
- 目标位置与放置区覆盖全桌面机械臂可达区域（边界框 `x∈[-0.88,0.18]`, `z∈[-0.41,0.41]`，按 IK/底座避让/cam0 可见/初始臂不遮挡/距离≥0.10m 拒绝采样）；
- `move` 任务为夹持-水平拖动-释放，可在全桌面任意方向配对；
- `L_MAX=160`（最大任务决策步数 102，完整历史不截断）；
- 41,890 帧、36,390 样本（train 21,853 / val 7,263 / test 7,274）；
- 500/500 成功，`dataset_v6/stats/validation_report.json` 15 项检查全部 PASS；
- 实测目标覆盖 `x∈[-0.7601,0.1757]`, `z∈[-0.4033,0.4086]`；放置区覆盖 `x∈[-0.7758,0.179]`, `z∈[-0.4095,0.4096]`；
- 采集：`capture_v6.html` + `js/capture_v6.js`，驱动 `tools/capture_v6_dataset.js`，汇总 `tools/finalize_dataset_v6.js`。

## 训练代码

- `dataset_v6.py`：256×256 单视角数据读取（`FrameStoreV6`，优先 memmap 缓存 `training_v6/cache/frames_cam0_u8.npy`）
- `model1_single_v6.py`：`SafetyWorldModelV6`，输入 `[B,12,3,256,256]`；12 帧时序/安全上下文在内部下采样到 128×128 过共享 FrameEncoder，当前帧（最后一帧）完整 256×256 过 `stem→block1→block2` 得 32×32=1024 个高分辨率 bbox token（1024 网格位置编码），bbox 仍输出 cam0 单框 `[4]`
- `train_model1_v6.py`：训练模型 1，15 epochs，按 val_loss 选 best，支持 `--resume` 与 `init_from` 热启动（从 v5 单视角权重复制匹配参数，`spatial_pos` 16×16→32×32 双线性插值）
- `train_model2_v6.py`：模型 2 Stage A，60 epochs（结构/输入输出不变）
- `cache_model1_preds_v6.py`：缓存模型 1 对 train/val/test 的 safety/bbox 预测
- `finetune_model2_v6.py`：模型 2 Stage B，60 epochs（模型 1 预测输入混合微调）
- `evaluate_v6.py`：test split 离线评估
- `build_frame_cache_v6.py`：构建 256×256 uint8 帧缓存（约 8.2GB）
- `run_v6_pipeline.py`、`plot_curves_v6.py`
- `configs/`：`data.yaml`、`model1.yaml`、`model2_stagea.yaml`、`model2_stageb.yaml`

## 训练配置

- 模型 1：`batch_size=8, grad_accum=2, lr=4e-4, epochs=15, l_max=160, early_stop_patience=99`；`init_from=training_v5/outputs/model1_single/best.pt`；GTX 1650 4GB，AMP 混合精度。
- 模型 2 Stage A：`batch_size=128, lr=1e-3, epochs=60, early_stop_patience=80`。
- 模型 2 Stage B：`batch_size=128, lr=2e-4, epochs=60, mix_prob=0.5, early_stop_patience=80`。

## 运行

```bash
# 采集 + 汇总 dataset_v6（本次已完成）
node tools/capture_v6_dataset.js
node tools/finalize_dataset_v6.js

# 全流程：帧缓存 → 模型1(15轮) → 模型2 StageA(60轮) → 预测缓存 → StageB(60轮) → 评估 → 曲线
python training_v6/run_v6_pipeline.py

# 仅重绘曲线
python training_v6/plot_curves_v6.py
```

## 产物（训练完成后更新）

- 模型 1：`training_v6/outputs/model1/best.pt`
- 模型 2 Stage A：`training_v6/outputs/model2/stageA_best.pt`
- 模型 2 Stage B：`training_v6/outputs/model2_stageb/best.pt`（GT val 最优 epoch 1）、`training_v6/outputs/model2_stageb/best_pred.pt`（部署用，epoch 60 = last.pt，模型 1 预测输入下更优）
- 预测缓存：`training_v6/outputs/model1_preds/`
- 评估报告：`training_v6/outputs/eval/report_test.{json,md}`

## 训练结果摘要（test split）

- 模型 1（best epoch 11 / 15）：safety_mae=0.03034、gate_f1=0.96735、false_safe=0.04606、bbox_mIoU=0.82291、bbox_center_err=0.872 px（256×256）、done_f1=0.99900；
- 模型 2 Stage A（best epoch 54 / 60）：dq_mae=0.00452 rad、mode_acc=0.98932、dgap_mae=0.00024 m、force_mae=0.18559 N；
- 模型 2 Stage B 部署权重 `best_pred.pt`（epoch 60 / 60）：GT 输入 dq_mae=0.00503、mode_acc=0.98857、force_mae=0.19408 N；模型 1 预测输入 dq_mae=0.01376、mode_acc=0.96176、dgap_mae=0.00075 m、force_mae=0.37090 N。
- 曲线：`training_v6/outputs/` 下各模型文件夹（模型 1、Stage A、Stage B、StageA vs StageB）。
- 测试：`test/model_test_v6_test.js` 通过；`test/model_test_v3/v4/v5_test.js` 回归通过。
