# training_v8_goal — 目标相对向量 + TRANSPORT 目标伺服分支（修复放置偏差大）

不修改旧 `training_v8/`、`training_v8_2box/`、`training_v8_rh*/` 等文件夹；本文件夹只新增
`v8_goal` 版本所需的模型 2 权重、训练代码与评估说明。模型 1 继续使用
`training_v8_2box/outputs/model1_2box/best.pt`（双框：抓取框 + 放置框）。

## 1. 为什么双框后放置仍偏差大（定位过程）

1. **模型 1 放置框是准确的**
   - 500 子集 test split：`place_bbox_miou=0.91845`、`place_bbox_center_err_px=0.322px`
     （约 5 mm，放置区半径 55 mm）；
   - 网页实际画面上预测放置框中心与橙色放置环中心一致（抽帧验证误差约 1–2 px）。
2. **旧双框模型 2 几乎没有使用放置框**
   - `bbox_enc` 第一层输入权重范数：抓取框 4 列 ≈ 3.18–3.49，放置框 4 列 ≈ 0.025–0.056；
   - 输入放置框置零/打乱，Δq 归一化输出平均仅变化 0.00027；抓取框置零变化 0.208（相差约 770 倍）；
   - 固定抓取布局 (0.03,0)→(0.03,0.20) 闭环：抓取成功，但 TRANSPORT 朝错误方向移动，
     物体最后在 (-0.380, 0.030, 0.420)，距放置区约 **0.47 m**（判失败）。
3. **原因**
   - 旧训练 horizon=2（0.5s）监督的是脚本控制器 `qDes` 的下一小步增量；状态历史中
     `q/qd/qDes` 历史与 phase one-hot 已经泄露轨迹方向/惯性，模型靠外推自身历史就能拟合
     2 步损失，放置框对损失几乎没有边际贡献；
   - 部署时 `qDes` 变成模型上一动作产生的结果，不再泄露目标方向；一旦搬运起始方向猜错，
     后续状态历史继续沿错误方向外推，越走越远；
   - 我们也试过把 goal 直接加入输入并重训（horizon=8 / 屏蔽 qDes 等），但 teacher-forcing
     仍可被剩余历史惯性绕过；把运动学历史整体屏蔽虽然迫使目标生效，却破坏了抓取/下降控制。
4. **网页阶段估计与 v8 数据不一致**
   - 旧 `advancePhaseTracker` 用固定步数（`MOVE_ABOVE=6`、`TRANSPORT=7`），而 v8 全桌面随机
     布局下数据实际 `MOVE_ABOVE` 3–20 步（均值约 10）、`TRANSPORT` 4–33 步（均值约 14）；
     旧 move 分支还缺少 `CLOSE/FORCE_RAMP/RELEASE`（v8 采集用 `robot_v5.js` 力控夹持拖动）。
     已在 `js/model_test_app.js` 改为按几何/接触/夹爪状态推进，与 v8 采集状态机一致。

## 2. 最终方案

- `servo_goal.py`：解析式放置目标伺服参考（FK/IK 与 `js/robot.js` 完全一致）：
  给定当前关节 q 与放置点 (x,z)，每步沿水平面朝目标移动 `min(dist, 0.04m)`，
  生成关节增量参考 `Δq_ref [H,4]`，接近目标时自动减速。
- `dataset_goal.py`：目标相对向量几何公式
  - 用当前帧 `q[0]`（相机偏航）把 `bbox_place` 中心反投影到桌面 `y=0.0012 m` 得 `(px,pz)`；
  - 用关节角 q 做 FK 得末端 `(tx,ty,tz)`；
  - `goal = [(px-tx)/0.5, (pz-tz)/0.5, hypot(px-tx,pz-tz)/0.5]`。
- `model2_servo.py`（`ActionChunkPolicyServo`）：
  - `base`：已接入网页并验证抓取/力控/下降/释放可用的 `v8_2box` 模型 2（horizon=2，冻结）；
  - `servo_head`：小型 MLP（输入当前标准化关节角 q[4] + goal[3] → 2 步 Δq），
    **仅在 phase == TRANSPORT(6) 时替换 base 的 Δq**，其它阶段完全使用 base 策略；
  - TRANSPORT / LOWER 阶段把夹持 mode 固定为 force、Δgap 置零（演示中这两阶段都保持力控夹持，
    释放只发生在 RELEASE；避免 base 在长距离搬运中偶发输出 open 导致空中掉落）。
- `train_servo_head.py` + `configs/servo_head.yaml`：
  - 数据：`dataset_v8` 的 500 子集 (train 400 / val 50 / test 50 = 80%/10%/10%)；
  - 标签：对每帧由当前 q 与放置区世界坐标计算解析伺服参考 Δq_ref；目标点加 6 mm 高斯噪声，
    匹配模型 1 放置框反投影误差；
  - 训练 60 epochs；最优 epoch 56：val `servo_dq_mae=0.00738 rad`，
    test `servo_dq_mae=0.00846 rad`（2 步合计，max_step=0.04 m）。
- 输出权重：`outputs/model2_goal/best_pred.pt`（= base + servo_head 完整 checkpoint）。

## 3. 闭环验证（测试网页，放置成功判定半径 55 mm）

| 版本 / 布局 | 结果 | 物体最终位置 (x,y,z) | 距放置区中心 |
|---|---|---:|---:|
| `v8_2box`（旧双框）pick (0.03,0)→(0.03,0.20) | 失败 | (-0.380, 0.030, 0.420) | ~0.471 m |
| `v8_goal` pick (0.03,0)→(0.03,0.20) | **成功** | (0.062, 0.030, 0.210) | 0.0335 m |
| `v8_goal` pick (0.05,0.10)→(-0.35,-0.20) | **成功** | (-0.328, 0.030, -0.209) | 0.0234 m |
| `v8_goal` move (0.03,0)→(0.03,0.20) | **成功** | (0.051, 0.030, 0.193) | 0.0222 m |

另外修复了测试页模型 1 `done_prob` 提前误判导致的失败：
- 物体仍在空中被夹持、或已在放置区但夹爪未释放时，模型 1 判完成最多宽限 20 个决策步，
  等待策略完成下放/释放；避免“物体已在区内但 released=false”的假失败。

## 4. 测试网页接入

- `server/infer_server.py` 新增版本 **`v8_goal`**：
  - 模型 1：`training_v8_2box/outputs/model1_2box/best.pt`
  - 模型 2：`training_v8_goal/outputs/model2_goal/best_pred.pt`
  - `two_box=true`、`goal_dim=3`、`use_servo=true`、`action_horizon=2`、`exec_horizon=2`
  - 服务端每步由模型 1 预测 `bbox_place` → 反投影得到 `goal[3]` 并返回在 `/api/step` 的 `goal` 字段；
    模型 2 在 phase=TRANSPORT 时使用 servo_head 输出，在 `LOWER` 保持夹持，RELEASE 释放。
- 访问 `http://127.0.0.1:7860/model-test.html`，版本下拉选择 **`v8_goal 目标伺服`**；旧版本全部保留。
- 回归测试 `test/model_test_v8_goal_test.js` 全部通过。

## 5. 运行命令

```bash
# 训练 TRANSPORT 目标伺服分支（约 40 秒）
python -u training_v8_goal/train_servo_head.py \
    --config training_v8_goal/configs/servo_head.yaml --epochs 60

# 网页回归测试（需先启动 server/infer_server.py --port 7860）
node test/model_test_v8_goal_test.js
```
