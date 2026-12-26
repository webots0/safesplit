# training_v5 — 全桌面可达范围 · L_MAX=160 · 单视角 / 双视角两套模型

独立于旧 `training/` 的 v5 训练代码文件夹；旧数据集 `dataset_v0/v2/v3/v4`、旧训练脚本和旧权重未改动。

## 数据集 `dataset_v5`（500 条）

- 10 条固定指令 × 10 个初始状态分区 S0–S9 × 每组合 5 条 = 500 条；3 train / 1 val / 1 test → 300 / 100 / 100；
- 每帧保存对侧双固定相机 128×128 RGB：cam0 `[0.98,0.98,1.52]`（前右，bbox/state 投影坐标系）与 cam1 `[-0.55,1.20,-1.45]`（后左，对侧辅助视角）；
- 目标位置与放置区覆盖全桌面机械臂可达区域（边界框 `x∈[-0.88,0.18]`, `z∈[-0.41,0.41]`，按 IK/底座避让/cam0+cam1 可见/初始臂不遮挡/距离≥0.10m 拒绝采样）；
- `move` 任务改为 `robot_v5.js` 的夹持-水平拖动-释放，可在全桌面任意方向配对；
- `L_MAX=160`（最大任务决策步数 102，完整历史不截断）；
- 500/500 成功，`dataset_v5/stats/validation_report.json` 14 项 PASS。

## 代码文件

- `dataset_v5.py`：单/双视角数据读取（`two_views`、`l_max=160`）
- `model1_single.py`：`SafetyWorldModelV5`（单视角，16×16 高分辨率 bbox 分支 + 256 网格位置编码）
- `model1_multiview.py`：`SafetyWorldModelMultiView`（双视角，共享 CNN + view embedding + 跨视角融合，cam0 16×16 bbox 分支）
- `configs/`：`data.yaml`、`model1_single.yaml`、`model1_dual.yaml`、`model2.yaml`、`model2_stageb_single.yaml`、`model2_stageb_dual.yaml`
- `train_model1_v5.py`：按 `num_views=1/2` 训练模型 1（支持 `--resume`、`init_from` 热启动、按 val_loss 选 best）
- `train_model2_v5.py`、`cache_model1_preds_v5.py`、`finetune_model2_v5.py`、`evaluate_v5.py`
- `build_frame_cache_v5.py`、`run_v5_pipeline.py`、`plot_curves_v5.py`
- `outputs/`：模型权重、预测缓存、评估报告、22 张曲线；`cache/`：双视角帧缓存（4.1GB）；`logs/`：采集/训练/服务日志

## 运行

```bash
# 采集 + 汇总 dataset_v5（本次已完成）
node tools/capture_v5_dataset.js
node tools/finalize_dataset_v5.js

# 全流程：帧缓存 → 模型1单/双 → 模型2 StageA → 双路预测缓存 → 双路 StageB → 双路评估 → 曲线
python training_v5/run_v5_pipeline.py

# 仅重绘曲线
python training_v5/plot_curves_v5.py
```

## 产物

- 模型 1 单视角：`training_v5/outputs/model1_single/best.pt`（best epoch 4）
- 模型 1 双视角：`training_v5/outputs/model1_dual/best.pt`（best epoch 4）
- 模型 2 Stage A：`training_v5/outputs/model2/stageA_best.pt`（best epoch 39）
- 模型 2 Stage B 单视角：`training_v5/outputs/single/model2_stageb/best.pt`（best epoch 13）
- 模型 2 Stage B 双视角：`training_v5/outputs/dual/model2_stageb/best.pt`（best epoch 14）
- 评估报告：`training_v5/outputs/{single,dual}/eval/report_test.{json,md}`

详细对比数据、测试网页接入与闭环限制见 [`docs/v5_training_comparison.md`](../docs/v5_training_comparison.md)。
