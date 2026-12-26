# v2 数据集训练（扩大范围 + 桌面物体随机摆放）

旧 `dataset_v0/`、`training/configs/`、`training/outputs/` 以及旧训练脚本均未修改；v2 使用 `dataset_v2/` 和 `training/outputs_v2/`。

## 快速运行

```bash
# 1) 生成 v2 数据集（200 条）
node tools/capture_dataset_v2.js

# 2) 一次跑完：模型1 → 模型2 StageA → 预测缓存 → StageB → test 评估
python training/train/run_v2_pipeline.py

# 3) 绘制 v2 loss/metric 曲线
python training/tools/plot_curves_v2.py
```

分阶段运行示例：

```bash
python training/train/run_v2_pipeline.py --stages model1 model2
python training/train/run_v2_pipeline.py --stages cache stageb eval
```

## 配置与输出

- 配置：`training/configs_v2/{data,model1,model2,model2_stageb}.yaml`
- 模型 1：`training/outputs_v2/model1/best.pt`（6,802,208 参数，最佳 epoch 9）
- 模型 2 Stage A：`training/outputs_v2/model2/stageA_best.pt`（1,637,897 参数，最佳 epoch 91）
- 模型 2 Stage B：`training/outputs_v2/model2_stageb/best.pt`（最佳 epoch 28）
- 预测缓存：`training/outputs_v2/model1_preds/{train,val,test}.pt`
- 评估报告：`training/outputs_v2/eval/report_test.{json,md}`
- 曲线：`training/outputs_v2/model1/*.png`、`training/outputs_v2/model2/*.png`、`training/outputs_v2/model2_stageb/*.png`
- 流水线日志：`training/outputs_v2/pipeline.log`、`pipeline_stdout.log`

完整数据分布与指标对比见 `docs/v2_dataset_training.md`。
