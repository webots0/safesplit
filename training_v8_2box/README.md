# training_v8_2box — 双框模型 1（抓取框 + 放置框）与双框输入模型 2 训练/网页接入

不修改旧 `training_v8/`、`training_v8_ft500/`、`training_v8_rh*/` 权重；模型 1 在保留 ft500 抓取框/安全/门控/done 权重的基础上，新增放置区 bbox 头和独立高分辨率 CNN；模型 2 输入 bbox 从 4 维扩展为 8 维（抓取框 4 + 放置框 4）。

## 1. 数据

- 帧/状态/安全/动作标签：`dataset_v8` 的 500 条子集 `training_v8_ft500/subset_500.json`（ep_000001–ep_000500；train 400 / val 50 / test 50 = 80%/10%/10%）；
- 双框标签：`dataset_v9_phase/episodes/<ep>/labels.json`
  - `bbox_grasp`：目标物体框（沿用原 grasp 标签）；
  - `bbox_place`：放置区环框（按每帧 camera_quaternion 投影 place_zone 圆周），500 子集中 valid=100%、visible=1.0；
  - 放置区框平均约 7.3×7.3 px（128×128）。

## 2. 模型 1 双框设计与训练

- `model1_two_box.py`：`SafetyWorldModelTwoBox`
  - 抓取框/安全/threshold/gate/done 分支沿用 `training_v8_ft500/outputs/model1/best.pt`；
  - **放置框分支**：独立小型高分辨率 CNN 处理当前帧原图（128×128）：
    - Conv5×5 s2 → 64×64 (32ch) → Conv3×3 s2 → 32×32 (64ch) → Conv3×3 → 32×32 (64ch)
    - 1×1/3×3 conv 输出 32×32 heatmap → softmax + soft-argmax 得到中心 `(cx,cy)`
    - 注意力池化特征 + 全局特征 → 预测宽高 (0.01~0.13)
    - bbox_place = [cx-w/2, cy-h/2, cx+w/2, cy+h/2]
  - 独立 CNN 原因：16×16 共享特征的 token 8×8px 比放置环（~7px）还粗，且原 backbone 为抓取物体训练，对细线圆环不敏感；独立高分辨率分支实测能从 ~17px 中心误差降到亚像素级。
- 损失（`losses_2box.py`）：safety SmoothL1 + 0.4 threshold soft BCE + 0.15 gate soft BCE + 1.0 bbox_grasp + 1.0 bbox_place + 0.5 done BCE；
- 放置框头训练脚本 `train_place_head.py`：冻结其余参数，只训练 place_encoder/place_conv/place_size_head（103,459 参数）；
  - 损失 = bbox SmoothL1+GIoU + 0.5 热图 Gaussian BCE（σ=0.04）+ 0.5 宽高 SmoothL1；
  - 500 子集 train 30,759 / val 3,870，20 epochs，lr=2e-3，cosine warmup；
  - 验证集最佳 epoch 20：val_loss=0.10009、place_bbox_miou=0.91995、center_err=0.388 px；
  - 完整双框权重：`outputs/model1_2box/best.pt`（`place_head_best.pt` 同步保存）。

### test split（500 子集 50 条 Episode / 3,891 样本）模型 1 指标

报告：`outputs/eval/report_test_model1_2box.{json,md}`

| 指标 | 数值 |
|---|---:|
| safety_mae | 0.02691 |
| gate_f1 | 0.97691 |
| false_safe_rate | 0.02594 |
| bbox_miou（抓取框） | 0.81833 |
| bbox_center_err_px（抓取框） | 0.40744 |
| **place_bbox_miou（放置框）** | **0.91845** |
| **place_bbox_center_err_px** | **0.32216** |
| done_f1 | 0.99926 |

## 3. 模型 2 双框输入设计

- 输入：`state_hist [12,43]` + 模型1 `safety [12,5]` + `bbox [8]`（`bbox_grasp[4]` + `bbox_place[4]`）；
- 输出：`horizon=2` 步动作块 `[2,9]`（Δq4 + mode3 + Δgap + F_target），与 v8_rh2 相同的滚动时域（执行 2 步后重规划）；
- 初始化：`training_v8_rh2/outputs/model2_rh2/best_pred.pt` 部分加载：126 张量匹配，`bbox_enc.net.0.weight` 从 4 列扩展到 8 列，新增 4 列零初始化；
- 预测缓存：`outputs/model1_preds_500/{train,val,test}.pt`（由双框模型 1 对 500 子集生成；train 30,759 / val 3,870 / test 3,891）；
- 训练脚本：`train_model2_2box.py`；配置：`configs/model2_2box.yaml`；
- 训练 40 epochs（mix_prob=0.5，batch 128，lr=2e-4）：
  - GT val 最优 epoch 20（val_loss=0.08480）；
  - 预测输入 val 最优 `best_pred.pt` epoch 6（val_pred_loss=0.10180）。

### test split 模型 2 指标（50 条 Episode / 3,241 有效样本，horizon=2）

报告：`outputs/eval/report_test_2box.{json,md}`

| 输入 | dq_mae_rad | mode_acc | dgap_mae_m | force_mae_N | chunk_ade_rad | chunk_fde_rad |
|---|---:|---:|---:|---:|---:|---:|
| GT 输入 | 0.00299 | 0.99518 | 0.00016 | 0.08264 | 0.00756 | 0.00778 |
| 双框模型 1 预测输入（部署） | **0.00491** | **0.99145** | 0.00023 | **0.09924** | **0.01208** | **0.01353** |

对比未加入放置框的 v8_rh2 预测输入（同 500 子集 test）：dq 0.00683→0.00491、force 0.11251→0.09924、mode 0.99029→0.99145、chunk_ade 0.01660→0.01208，加入放置框后模型 2 预测指标明显改善（注意两者输入不同，非严格消融，仅作参考）。

## 4. 测试网页接入

- `server/infer_server.py` 新增版本 **`v8_2box`**：
  - 模型 1：`training_v8_2box/outputs/model1_2box/best.pt`
  - 模型 2：`training_v8_2box/outputs/model2_2box/best_pred.pt`
  - `two_box=true`、`action_horizon=2`、`exec_horizon=2`、`rolling_horizon=true`
  - 服务端运行模型 1 后同时返回 `bbox_grasp` 和 `bbox_place`，并把 `[bbox_grasp, bbox_place]` 拼成 8 维输入模型 2；
  - 前端在固定相机画面上同时绘制抓取框（蓝）与放置框（橙），bbox 面板显示双框；
  - 模型 2 动态输出长度与滚动时域执行逻辑沿用 v8_rh2。
- 访问 `http://127.0.0.1:7860/model-test.html`，版本下拉选择 **`v8_2box 双框`** 即可测试；旧版本全部保留。
- 回归测试 `test/model_test_v8_2box_test.js` 全部通过。

## 5. 运行命令（已完成本次训练）

```bash
# 模型1 放置框头训练（20轮）
python -u training_v8_2box/train_place_head.py \
    --config training_v8_2box/configs/model1_2box.yaml --epochs 20 --lr 0.002 --batch-size 128

# 生成双框模型1预测缓存
python -u training_v8_2box/cache_preds_2box.py \
    --model1-ckpt training_v8_2box/outputs/model1_2box/best.pt

# 模型2 双框输入训练（40轮）
python -u training_v8_2box/train_model2_2box.py \
    --config training_v8_2box/configs/model2_2box.yaml

# 评估
python -u training_v8_2box/evaluate_model1_2box.py
python -u training_v8_2box/evaluate_model2_2box.py

# 网页回归测试（服务已启动）
node test/model_test_v8_2box_test.js
```
