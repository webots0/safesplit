# v3 数据集训练（2000 条 · 10 个机械臂初始状态分区）

旧 `dataset_v0/`、`dataset_v2/`、`training/configs/`、`training/configs_v2/`、
`training/outputs/`、`training/outputs_v2/` 以及旧训练脚本均未修改；
v3 使用 `dataset_v3/`、`training/configs_v3/`、`training/outputs_v3/`。

## 快速运行

```bash
# 0) 可选：预先构建 dataset_v3 帧缓存（流水线会自动构建；约 7.5GB，写入 training/cache_v3/）
python training/tools/build_frame_cache_v3.py --workers 8

# 1) 一次跑完：帧缓存 → 模型1 → 模型2 StageA → 预测缓存 → StageB → test 评估 → 曲线
python training/train/run_v3_pipeline.py

# 2) 仅重绘 v3 loss/metric 曲线
python training/tools/plot_curves_v3.py
```

分阶段运行示例：

```bash
python training/train/run_v3_pipeline.py --stages model1 model2
python training/train/run_v3_pipeline.py --stages cache stageb eval plot
```

## 新增训练代码文件（不覆盖旧文件）

| 文件 | 作用 |
|---|---|
| `training/data/dataset_v3.py` | v3 数据读取（优先读取 `training/cache_v3/frames_u8.npy` memmap 帧缓存，缺失时回退 PNG+LRU；支持 `frame_stride`） |
| `training/tools/build_frame_cache_v3.py` | 将 152,894 张 128×128 帧打包为 uint8 memmap 缓存（只读 `dataset_v3/`） |
| `training/configs_v3/{data,model1,model2,model2_stageb}.yaml` | v3 训练配置（模型结构与 v0/v2 完全一致） |
| `training/train/train_model1_v3.py` | 模型 1 训练脚本（`dataset_v3` + memmap 帧缓存） |
| `training/train/train_model2_v3.py` | 模型 2 Stage A 训练脚本 |
| `training/train/cache_model1_preds_v3.py` | 模型 1 预测缓存脚本 |
| `training/train/finetune_model2_v3.py` | 模型 2 Stage B 微调脚本 |
| `training/train/evaluate_v3.py` | test 离线评估脚本 |
| `training/train/run_v3_pipeline.py` | v3 全流程流水线入口 |
| `training/tools/plot_curves_v3.py` | v3 曲线绘图脚本 |

## 配置与输出

- 配置：`training/configs_v3/{data,model1,model2,model2_stageb}.yaml`
- 帧缓存：`training/cache_v3/frames_u8.npy`、`training/cache_v3/index.json`
- 模型 1：`training/outputs_v3/model1/best.pt`
- 模型 2 Stage A：`training/outputs_v3/model2/stageA_best.pt`
- 模型 2 Stage B：`training/outputs_v3/model2_stageb/best.pt`
- 预测缓存：`training/outputs_v3/model1_preds/{train,val,test}.pt`
- 评估报告：`training/outputs_v3/eval/report_test.{json,md}`
- 曲线：`training/outputs_v3/model1/*.png`、`training/outputs_v3/model2/*.png`、`training/outputs_v3/model2_stageb/*.png`
- 流水线日志：`training/outputs_v3/pipeline.log`、`training/outputs_v3/pipeline_stdout.log`

数据规模：10 条指令 × 10 个初始状态分区 × 20 条 = 2000 条 Episode
（train 1400 / val 300 / test 300）；模型 1 训练集样本（任务决策帧）91,705，
模型 2 训练样本（非终态动作帧）73,505。

> 模型 1 训练配置使用 `frame_stride: 2`：相邻决策步的 12 帧视频窗口重叠 11/12，
> 训练时每 2 个决策步取 1 帧（仍覆盖全部 1400 条训练 Episode、10 条指令与 10 个初始状态分区），
> 验证/预测缓存/评估仍使用全部帧。

## 训练结果（v3 test split）

- 模型 1（best epoch 4，19,529 样本）：`safety_mae=0.01865`、`gate_f1=0.92911`、`false_safe_rate=0.11481`、`bbox_mIoU=0.90943`、`done_f1=0.99707`；
- 模型 2 Stage A（best epoch 15，真值输入）：`dq_mae=0.00220 rad`、`mode_acc=0.99902`、`force_mae=0.09022 N`；
- 模型 2 Stage B（best epoch 6，模型 1 预测输入）：`dq_mae=0.00338 rad`、`mode_acc=0.99664`、`dgap_mae=0.00015 m`、`force_mae=0.10089 N`；
- 全部产物位于 `training/outputs_v3/`；曲线由 `plot_curves_v3.py` 生成；评估报告见 `training/outputs_v3/eval/report_test.md`。

完整说明与指标对比见 `docs/v3_dataset_training.md`。
