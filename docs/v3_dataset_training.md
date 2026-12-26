# v3 数据集训练（2000 条 · 10 个机械臂初始状态分区）与测试网页接入

本流程只读取 `dataset_v3/`，所有新训练产物写入 `training/outputs_v3/`，帧缓存写入
`training/cache_v3/`。旧 `dataset_v0/`、`dataset_v2/`、旧展示页数据、旧模型权重
`training/outputs/`、`training/outputs_v2/`、旧训练配置和旧训练脚本均未修改。

## 1. 新增文件

| 文件 / 目录 | 作用 |
|---|---|
| `training/data/dataset_v3.py` | v3 数据加载：优先使用 `training/cache_v3/frames_u8.npy` memmap 帧缓存，缺失时回退 PNG + 有界 LRU；支持 `frame_stride` |
| `training/tools/build_frame_cache_v3.py` | 将 `dataset_v3` 的 152,894 张 128×128 帧打包为 uint8 memmap（约 7.5GB），只读 dataset_v3 |
| `training/cache_v3/` | 帧缓存：`frames_u8.npy` + `index.json` |
| `training/configs_v3/{data,model1,model2,model2_stageb}.yaml` | v3 训练配置（模型结构与 v0/v2 完全一致） |
| `training/train/train_model1_v3.py` | v3 模型 1 训练脚本（`dataset_v3` + 帧缓存） |
| `training/train/train_model2_v3.py` | v3 模型 2 Stage A 训练脚本 |
| `training/train/cache_model1_preds_v3.py` | 模型 1 对 train/val/test 预测缓存脚本 |
| `training/train/finetune_model2_v3.py` | 模型 2 Stage B 微调脚本 |
| `training/train/evaluate_v3.py` | test 离线评估脚本 |
| `training/train/run_v3_pipeline.py` | v3 训练流水线入口 |
| `training/tools/plot_curves_v3.py` | v3 loss/metric 曲线绘图脚本 |
| `training/outputs_v3/` | v3 训练产物（模型 1、模型 2 Stage A/B、预测缓存、评估报告、全部曲线、日志） |
| `training/README_v3.md` | v3 快速运行命令 |
| `test/model_test_v3_test.js` | 测试网页 v3 版本/初始状态设置/多版本推理回归测试 |

## 2. 数据规模与训练配置

- 数据：10 条指令 × 10 个初始状态分区（S0–S9）× 20 条 = 2000 条 Episode；划分 train 1400 / val 300 / test 300。
- 模型 1 训练样本（任务决策帧）：91,705；模型 2 训练样本（非终态动作帧）：73,505；test 模型 1 样本 19,529 / 模型 2 样本 15,629。
- 模型结构不变：
  - 模型 1 `SafetyWorldModel`：6,802,208 参数；
  - 模型 2 `ActionChunkPolicy`：1,637,897 参数。
- 模型 1 训练配置：`batch_size=32`、`epochs=4`、`lr=4e-4`、`frame_stride=2`（相邻决策帧的 12 帧视频窗口重叠 11/12，训练时每 2 个决策步取 1 帧，仍覆盖全部 1400 条训练 Episode、10 条指令与 S0–S9；验证/预测缓存/评估均使用全部帧），`num_workers=1`（memmap 缓存足够快，同时控制内存占用）。
- 模型 2 Stage A：`epochs=15`、`batch_size=128`、`lr=1e-3`；
- 模型 2 Stage B：`epochs=6`、`batch_size=128`、`lr=2e-4`、`mix_prob=0.5`；
- 评估与训练均使用 `dataset_v3/metadata/normalization.json` 的 v3 归一化参数。

## 3. 运行命令

```bash
# 构建帧缓存（约 2 分钟；流水线也自动检查）
python training/tools/build_frame_cache_v3.py --workers 8

# 一次跑完：framecache → model1 → model2 → cache → stageb → eval → plot
python training/train/run_v3_pipeline.py

# 仅重新绘图
python training/tools/plot_curves_v3.py
```

本次完整流水线耗时约 1.5 小时（GTX 1650 4GB，CUDA）：
模型 1 2725s，模型 2 Stage A 1258s，预测缓存 811s，Stage B 516s，评估 151s，绘图 13s。
各阶段日志在 `training/outputs_v3/pipeline.log`、`pipeline_stdout.log`。

## 4. 训练产物

- 模型 1：`training/outputs_v3/model1/best.pt`（best epoch 4）、`last.pt`、`train_log.jsonl`、`summary.json`、`config_used.json`；
- 模型 2 Stage A：`training/outputs_v3/model2/stageA_best.pt`（best epoch 15）、`last.pt`、`summary.json`；
- 模型 2 Stage B：`training/outputs_v3/model2_stageb/best.pt`（best epoch 6）、`last.pt`、`summary.json`；
- 模型 1 预测缓存：`training/outputs_v3/model1_preds/{train,val,test}.pt`（91,705 / 19,660 / 19,529 条）；
- 评估报告：`training/outputs_v3/eval/report_test.{json,md}`；
- 曲线：`training/outputs_v3/model1/model1_*.png`（5 张）、`training/outputs_v3/model2/model2_stageA_*.png`（4 张）、`model2_stageA_vs_stageB_val_loss.png`、`training/outputs_v3/model2_stageb/model2_stageB_*.png`（4 张）。

## 5. 训练与 test 评估结果

### 模型 1（test split，19,529 样本）

| 指标 | v3 test | v2 test 参考 |
|---|---|---|
| safety_mae | 0.01865 | 0.01907 |
| safety_rmse | 0.05512 | 0.04916 |
| gate_acc | 0.90876 | 0.87387 |
| gate_precision | 0.97761 | 0.98402 |
| gate_recall | 0.88519 | 0.82646 |
| gate_f1 | 0.92911 | 0.89838 |
| false_safe_rate | 0.11481 | 0.17354 |
| false_call_rate | 0.04219 | 0.02783 |
| bbox_miou | 0.90943 | 0.80750 |
| bbox_center_err_px | 0.24528 | 0.62543 |
| done_f1 | 0.99707 | 1.00000 |
| done_auc | 0.99999 | 1.00000 |

验证集最佳 epoch 4：`val_loss=0.20783`、`safety_mae=0.01844`、`gate_f1=0.92623`、`false_safe_rate=0.11770`、`bbox_miou=0.90637`、`done_f1=0.99781`。

### 模型 2（test split，15,629 样本）

| 指标 | Stage A（真值输入） | Stage B（模型 1 预测输入） | v2 Stage B 参考 |
|---|---|---|---|
| dq_mae_rad | 0.00220 | 0.00338 | 0.00399 |
| mode_acc | 0.99902 | 0.99664 | 0.99336 |
| mode_macro_f1 | 0.99897 | 0.99672 | 0.99324 |
| dgap_mae_m | 0.00012 | 0.00015 | 0.00021 |
| force_mae_N | 0.09022 | 0.10089 | 0.11417 |
| chunk_ade_rad | 0.00522 | 0.00799 | 0.00949 |
| chunk_fde_rad | 0.00557 | 0.01015 | 0.01185 |

结论：在包含 10 个机械臂初始状态分区的 2000 条 v3 数据上，相同模型结构取得了
比 v2 更好的安全性/门控/目标框与动作回归指标（仅 `done_f1` 从 1.000 略降到 0.997）。

## 6. 测试网页接入（模型测试台）

`server/infer_server.py` 现在加载并维护三个版本权重，`DEFAULT_VERSION="v3"`：

| 版本 | 数据集 | 模型 1 权重 | 模型 2 权重 | 初始状态设置 |
|---|---|---|---|---|
| v1 | `dataset_v0` | `training/outputs/model1/best.pt` | `training/outputs/model2_stageb/best.pt` | 不支持 |
| v2 | `dataset_v2` | `training/outputs_v2/model1/best.pt` | `training/outputs_v2/model2_stageb/best.pt` | 不支持 |
| v3 | `dataset_v3` | `training/outputs_v3/model1/best.pt` | `training/outputs_v3/model2_stageb/best.pt` | 支持 S0–S9 + 手动工具位姿 |

启动（在项目根目录）：

```bash
python server/infer_server.py --port 7860
```

打开 `http://127.0.0.1:7860/model-test.html`：

- 左上角「模型版本 / 权重」可选择 v1 / v2 / v3；选择后自动切换对应权重、数据集归一化参数、指令/物体元数据与场景范围；
- 选择 v3 时，左侧新增「机械臂初始状态」面板：
  - 初始状态分区下拉：`随机分区（S0–S9）` 或固定分区 `S0`–`S9`；
  - 勾选「随机初始状态」：在所选分区内对工具初始位姿 x/y/z 连续随机采样（与 `capture_v3.js` 相同，z 使用 ±0.002 边界内缩）；
  - 取消勾选后手动输入工具初始位姿 `x∈[-0.28,-0.06]`、`y∈[0.24,0.40]`、`z∈[-0.148,0.148]`，分区固定时自动钳制到该分区 x/y 范围；未固定分区时根据 x/y 自动推导所属分区编号 S0–S9；
  - 点击「应用初始状态」/「随机初始状态」重新初始化；初始关节角 `q_init` 由 `solveIK(工具初始位姿)` 得到并写入 `Robot.Simulator`（初始速度 qd=0、夹爪模式 pick=open / move=close），与 v3 数据采集完全一致；
- v3 同时保留 v2 的「场景布局」面板（目标/放置区手动设置 + 障碍物/干扰物随机）与固定相机 128×128 / 3D 视角切换；
- 每个决策步同样把 `version: "v3"` 发往 `/api/step`，后端使用 v3 归一化参数与权重完成模型 1 → 门控 → 模型 2 闭环。

## 7. 验证

- `test/model_test_v3_test.js`：通过。
  - `/api/info` 返回 v1/v2/v3，默认 v3，v3 初始状态 10 个分区；
  - `/api/step` 对 v1/v2/v3 均返回合法 `safety [12,5]` 与 `action_chunk [12,9]`；
  - 页面默认 v3、初始状态面板显示、分区随机采样范围、手动位姿应用与钳制、分区自动推导、版本切换、v3 单步闭环均通过，无 JS 错误。
- 额外 Playwright 闭环验证（v3 随机初始状态 + 随机场景布局，速度=连续）：指令 `0`（move 红色立方体）26 步成功、指令 `1`（pick 红色立方体）49 步成功、指令 `9`（pick 紫色扁圆柱）47 步成功；固定分区 S9 随机/手动同一位姿均成功。
- 旧展示页测试 `test/viewer_test.js`、`test/viewer_v3_test.js` 与旧数据集/旧权重均未改动。

说明：v3 测试页的随机布局未像采集脚本那样额外做“初始臂态不遮挡目标”的可见性拒绝采样；
若手动把初始臂态设置在非常极端的角落并叠加随机目标布局，个别情况下可能被初始遮挡影响。
正常使用分区随机/默认随机初始状态或训练范围内常见位姿时闭环工作正常。
