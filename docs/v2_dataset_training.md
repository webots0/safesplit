# v2 数据集与训练说明（扩大范围 + 桌面物体随机摆放）

本目录新增一套 **200 条** 的扩大范围数据集与独立训练流程。**旧 `dataset_v0/`、旧展示页 `dataset-viewer/`、旧模型权重 `training/outputs/`、旧训练配置 `training/configs/` 以及原有 JS/训练代码全部保持不动。**

## 1. 新增文件

| 文件 / 目录 | 作用 |
|---|---|
| `capture_v2.html` | v2 固定视角采集页面（独立于旧 `capture.html`） |
| `js/capture_v2.js` | v2 采集场景：扩大目标/放置区范围，桌面 5 个障碍物 + 2 个干扰物逐 Episode 随机摆放，采样时校验 IK 可达与固定相机 128×128 目标 bbox 完整可见 |
| `tools/capture_dataset_v2.js` | 批量采集 200 条 Episode 到 `dataset_v2/`（不写旧 viewer/旧数据） |
| `dataset_v2/` | v2 可训练数据集（10 指令 × 20 条 = 200 条，粒度为 14 train / 3 val / 3 test 每指令） |
| `training/configs_v2/` | v2 专用训练配置：`data.yaml`、`model1.yaml`、`model2.yaml`、`model2_stageb.yaml` |
| `training/train/run_v2_pipeline.py` | v2 训练流水线入口：依次调用原有训练脚本（不改旧脚本），产物全部写入 `training/outputs_v2/` |
| `training/tools/plot_curves_v2.py` | v2 训练曲线绘图脚本，读取 `training/outputs_v2/` |
| `training/outputs_v2/` | v2 训练产物（模型 1、模型 2 Stage A、Stage B、模型 1 预测缓存、评估报告、曲线） |
| `training/README_v2.md` | v2 训练快速命令与结果摘要 |

## 2. 相对 v0 的数据分布变化

| 维度 | v0（旧数据集） | v2（本数据集） |
|---|---|---|
| 目标初始 x | `[0.005, 0.055]` | `[-0.02, 0.10]`（宽度约 2.4×） |
| 目标初始 z | `[-0.03, 0.03]` | `[-0.08, 0.07]`（宽度约 2.5×） |
| 放置区 | 固定 `(0.03, 0.20)` | 每条随机 `x∈[-0.02, 0.10]`、`z∈[0.16, 0.27]`（且 `place.z ≥ target.z + 0.10`；move 任务放置区 x 跟随目标 x ±1.5 cm） |
| 力控目标 | `[7.5, 9.0] N` | `[7.0, 9.5] N` |
| 5 个障碍物 | 固定 5 个位置 | 每条 Episode 在桌面 `x∈[-0.20, 0.26]`、`z∈[-0.28, 0.28]` 独立随机摆放，不与目标/放置区/干扰物/通道重叠 |
| 2 个干扰物 | 固定 2 个位置 | 每条 Episode 在 `x∈[-0.16, 0.24]`、`z∈[-0.22, 0.24]` 独立随机摆放；目标与干扰物重名时仍隐藏重复干扰物 |
| 固定相机 | 128×128 @4Hz，单目固定 | 保持不变（要求目标 bbox 距边缘 ≥1.5%、初始可见率 ≥0.72，不满足则拒绝采样重采布局） |
| 首条固定样本 | ep_000001 固定 | v2 无固定首条，全部 200 条使用同一随机分布 |
| 数据划分 | 每指令 14/3/3 | 相同（共 140/30/30） |

每条 Episode 的完整随机布局记录在 `dataset_v2/episodes/ep_XXXXXX/meta.json` 的 `randomization` 字段及 `dataset_v2/stats/layouts.json`。

### v2 采集结果（已完成）

- 200/200 Episode 采集成功，`stats/validation_report.json` 全部 11 项检查 PASS；
- 总帧数 15,282，决策样本 13,082（train 9,188 / val 1,958 / test 1,936），每指令 20 条（14/3/3）；
- 目标位置实测范围 `x∈[-0.0186, 0.0997]`（std 0.0356 m）、`z∈[-0.0795, 0.0695]`（std 0.0441 m），相比 v0 的 std 0.0147 / 0.0178 m 明显扩大；
- 放置区实测 `x∈[-0.0200, 0.1000]`、`z∈[0.1602, 0.2700]`；力控目标 `7.01–9.494 N`；
- 1,000 个障碍物位置、400 个干扰物位置全部独立随机（无重复布局）；
- 每指令内最长 Episode 决策步 80（≤ `L_MAX=96`，完整动作历史不截断），最长总帧数 91；
- 门控调用 7,125 步 / 默认 0 动作 5,957 步（调用比例 54.5%），门控规则一致率 100%；
- 安全系数均值 0.962 ± 0.0416（v0：0.967 ± 0.0307，分布也更宽）；
- 固定相机下初始目标框可见率均值 0.721，采集时拒绝采样保证初始 bbox 距边缘 ≥1.5%、可见率 ≥0.72。

## 3. 生成数据集

```bash
# 在项目根目录执行
node tools/capture_dataset_v2.js
```

调试可限制条数（会清空 `dataset_v2/` 后只写入前 N 条）：

```bash
CAPTURE_LIMIT=10 node tools/capture_dataset_v2.js
```

## 4. 训练 v2 模型（不覆盖旧模型）

```bash
python training/train/run_v2_pipeline.py
# 也可以分阶段运行:
python training/train/run_v2_pipeline.py --stages model1 model2
python training/train/run_v2_pipeline.py --stages cache stageb eval
```

阶段与原有训练流程一致：
1. **模型 1**：`SafetyWorldModel`，读 `dataset_v2`，写入 `training/outputs_v2/model1/best.pt`；
2. **模型 2 Stage A**：`ActionChunkPolicy`，读真值 safety/bbox，写入 `training/outputs_v2/model2/stageA_best.pt`；
3. **预测缓存**：模型 1 对 `dataset_v2` train/val/test 预测，写入 `training/outputs_v2/model1_preds/`；
4. **模型 2 Stage B**：模型 1 预测输入混合微调，写入 `training/outputs_v2/model2_stageb/best.pt`；
5. **离线评估**：test split 报告写入 `training/outputs_v2/eval/report_test.{json,md}`。

训练曲线：

```bash
python training/tools/plot_curves_v2.py
```

### v2 训练与 test 评估结果（已完成）

| 模型 | 指标 | v2 test 结果 | v0 test 参考 |
|---|---|---|---|
| 模型 1（best epoch 9） | safety_mae | 0.01907 | 0.01515 |
|  | safety_rmse | 0.04916 | — |
|  | gate_f1 | 0.8984 | 0.8985 |
|  | gate_precision / recall | 0.9840 / 0.8265 | 0.9813 / 0.8286 |
|  | false_safe_rate | 0.1735 | 0.1714 |
|  | bbox_miou | 0.8075 | 0.8860 |
|  | bbox_center_err_px | 0.6254 | 0.24 |
|  | done_f1 / done_auc | 1.0000 / 1.0000 | 0.998 / 1.000 |
| 模型 2 Stage A（best epoch 91） | 真值输入 dq_mae_rad | 0.00277 | 0.00184 |
|  | mode_acc | 0.9962 | 0.9977 |
|  | dgap_mae_m | 0.00016 | 0.00014 |
|  | force_mae_N | 0.0940 | 0.0728 |
| 模型 2 Stage B（best epoch 28） | M1 预测输入 dq_mae_rad | 0.00399 | 0.00236 |
|  | M1 预测输入 mode_acc | 0.9934 | 0.9947 |
|  | M1 预测输入 force_mae_N | 0.1142 | 0.0853 |

说明：v2 测试集分布在更大的工作区且桌面物体布局逐条随机，目标框定位与动作回归难度高于 v0，因此 `bbox_mIoU`、`safety_mae`、`dq_mae` 相比 v0 变差属预期；门控 `gate_f1` 与 `false_safe_rate` 基本保持同一水平。所有 v2 产物均独立保存在 `training/outputs_v2/`，不会覆盖或影响旧 `training/outputs/`。

v2 训练曲线已生成：
- `training/outputs_v2/model1/model1_*.png`（5 张）；
- `training/outputs_v2/model2/model2_stageA_*.png`（4 张）及 Stage A vs B 对比图；
- `training/outputs_v2/model2_stageb/model2_stageB_*.png`（4 张，并同步一份到 `model2/`）。

## 5. 测试网页中的版本切换

- `model-test.html` / `server/infer_server.py` 已支持模型版本选择：`v2 新版本` 使用 `dataset_v2` 与 `training/outputs_v2/` 下的模型权重/归一化参数；`v1 旧版本` 使用 `dataset_v0` 与 `training/outputs/` 下的旧权重和旧归一化参数；
- 选择新版本后可手动设置目标物体与放置区位置（x/z），或点击“随机布局”；障碍物与干扰物每次重置在桌面自动随机摆放；
- 旧 `dataset_v0/`、旧权重文件与旧训练配置均未修改。
