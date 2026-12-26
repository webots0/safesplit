# SafeSplit

> **Safety-Gated Modular Embodied Policy** — a browser-based robot manipulation testbench + a
> compact two-model policy stack for a 4-DOF arm with a parallel gripper, positioned as a safer,
> more interpretable alternative to monolithic end-to-end VLA. Built with Three.js, a lightweight
> custom physics engine, PyTorch, and Playwright-based dataset capture / closed-loop evaluation.
>
> **先守后动，分体执行**：用显式安全矩阵与门控先判断“能不能动”，再由阶段化动作模型决定
> “怎么动”。

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C)](https://pytorch.org/)
[![Three.js](https://img.shields.io/badge/Three.js-r150%2B-000000)](https://threejs.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## 中文简介

**SafeSplit** 是一个面向**桌面机械臂抓取 / 搬运任务**的 3D 仿真与策略学习项目，定位为相对
单体端到端 VLA 更安全、更可解释的“安全门控 + 分体执行”具身策略：

- 浏览器端 3D 桌面、机械臂、平行夹爪、目标物体、障碍物与 128×128 相机画面；
- 自定义轻量刚体物理（桌面接触、夹爪摩擦、力控、滑移）；
- 可复现的数据采集工具：自动生成 3D 场景、机械臂演示轨迹、状态/动作/安全矩阵/2D 框标签；
- 两套策略路线：
  1. **两模型模块化策略**：模型 1 负责视觉感知与安全/双框/完成预测，模型 2 负责输出动作块；
  2. **统一 VLA 实验**：视频 + 指令 + 本体状态直接输出动作块与双框；
- 网页测试台（`model-test.html`）支持手动态布局、初始状态、自定义路径阻挡障碍物、闭环执行与指标评估；
- 训练/评估/测试脚本和实验结果模板均已整理，方便复现与二次开发。

> **开源与上传状态**
>
> - **源码**：已以 MIT 协议开源并上传到公开 GitHub 仓库
>   [webots0/safesplit](https://github.com/webots0/safesplit)。
> - **模型权重**：**已开源并上传**到公开 Release
>   [v0.1.0](https://github.com/webots0/safesplit/releases/tag/v0.1.0)（MIT，7 个核心权重约
>   246 MiB），可用 `python scripts/download_weights.py --set v10` 下载并校验 SHA256；
>   详细清单见 `weights/README.md` 和 `weights/manifest.json`。
> - **数据集**：**已开源并上传**到同一公开 Release（MIT），按模型路线提供两组数据包：
>   `safesplit_dataset_v8.zip`（v8 系列模型：`dataset_v8` + `dataset_v9_phase`，1000 episodes，
>   1637.8 MiB）和 `safesplit_dataset_v10.zip`（v10 模型：`dataset_v10_obstacle_pose` +
>   `dataset_v10_phase`，500 episodes，851.3 MiB）。可用
>   `python scripts/download_datasets.py --set v8|v10|all` 下载并校验 SHA256；
>   生成流程与字段说明见 `datasets/README.md` 和 `docs/datasets.md`。

### 与普通 VLA 的效果对比（本项目实测）

这里的“本模型”指**两模型模块化策略**：模型 1 显式预测 `safety[12,5]`、抓取/放置双 2D 框和
`done`，模型 2 在安全矩阵与双框条件下输出动作块。“普通 VLA”指本项目的**统一端到端 VLA**：
视频 + 指令 + 22 维传感器状态直接输出动作块与双框，不经过安全矩阵。

| 对比项 | 本模型：两模型模块化 | 普通 VLA：统一端到端 |
|---|---|---|
| 相同 20 组随机初始位姿（前 500 组训练阶段） | **17/20（85.0%）** | 13/20（65.0%） |
| 相同 20 组随机初始位姿（累计 1000 组阶段） | **19/20（95.0%）** | 17/20（85.0%） |
| 相同 50 组随机初始位姿（累计 1000 组阶段） | **43/50（86.0%）** | 35/50（70.0%） |
| 系统总参数量 | **8.80M**（模型 1 7.01M + 模型 2 1.79M） | 12.30M（含冻结视觉-语言 backbone 7.01M） |
| 安全矩阵输出 | **显式 `safety[12,5]` + gate 触发** | 无安全矩阵 |
| 双 2D 框输出 | **抓取框 + 放置框** | 抓取框 + 放置框 |
| 完成判定 | **独立 `done` 头** | 该 nohist 版本关闭 `done` 头以避免提前结束 |
| 动作生成 | 模型 2 按 phase 路由到 base / grasp / transport 分支 | 单一 Transformer 直接回归动作块 |

**实测结论**：在相同的闭环仿真协议和相同训练阶段下，本模型在 20 组对比中领先 **20 个百分点**
（前 500 组阶段：85.0% vs 65.0%，17/20 vs 13/20；累计 1000 组阶段：95.0% vs 85.0%，19/20 vs
17/20），在 50 组对比中领先 **16 个百分点**（86.0% vs 70.0%，43/50 vs 35/50）。同时系统总参数量更少，
并提供普通 VLA 没有的显式安全矩阵、双框中间监督和独立完成判定。原因在于本模型把
“安全/位置/是否完成”和“如何动作”解耦：模型 1 提供可检查的中间量，模型 2 只在安全门控允许时
执行，并按任务阶段使用专门分支；普通 VLA 虽然结构更简洁、端到端，但缺少这些显式约束，在
小样本仿真中更容易出现提前 done 或动作偏差。

> 评测边界：以上是本地仿真器的小样本闭环结果（20 组 / 50 组），两条路线均为顺序累计训练产物，
> 但各阶段的训练轮数和数据增强配比并非严格等预算；普通 VLA 尚未在 v10 宽高度姿态与路径阻挡
> 障碍物协议下评测。结论只代表当前仿真、数据规模和实现版本，不代表真实机器人上的绝对优劣；
> 普通 VLA 在更大规模数据、更强 backbone 或真实场景中仍可能缩小差距或反超。详见
> [`docs/benchmarks.md`](docs/benchmarks.md)。

### 本模型架构图

```mermaid
flowchart TD
    subgraph IN["输入"]
        V["cam0 视频<br/>12×3×128×128"]
        I["指令 instruction_id"]
        AH["动作历史<br/>action_hist[160,9] + hist_mask[160]"]
        SH["状态历史<br/>state_hist[12,43]"]
    end

    subgraph M1["模型 1 · SafetyWorldModelTwoBox · 7,012,419 参数"]
        F["视觉编码器 + Transformer 时序融合"]
        SAFE["safety[12,5] 安全矩阵"]
        BOX["bbox_grasp[4] + bbox_place[4] 双 2D 框"]
        GATE["gate_logit 安全门控"]
        DONE["done_logit 完成判定"]
    end

    subgraph M2["模型 2 · ActionChunkPolicy + 阶段分支 · 1,792,301 参数"]
        ROUTE{"phase 阶段路由"}
        GRASP["grasp_head<br/>phase 1/2 · 79,634 参数"]
        TRANS["transport_head<br/>phase 6 · 76,818 参数"]
        BASE["frozen base<br/>其他 phase · 1,635,849 参数"]
        ACT["action_chunk[H,9]<br/>Δq[4] + mode[3] + Δgap + F_target"]
    end

    V --> F
    I --> F
    AH --> F
    F --> SAFE
    F --> BOX
    F --> GATE
    F --> DONE
    SH --> ROUTE
    SAFE --> ROUTE
    BOX --> ROUTE
    GATE -->|"安全 / 允许"| ROUTE
    GATE -->|"不安全 / 不允许"| HOLD["保持当前动作，不调用模型 2"]
    ROUTE --> GRASP
    ROUTE --> TRANS
    ROUTE --> BASE
    GRASP --> ACT
    TRANS --> ACT
    BASE --> ACT
```

**架构说明**：模型 1 负责“看、判断安全、定位、判断是否完成”，模型 2 负责“怎么动”。

- 模型 1（7,012,419 参数）：输入 `cam0` 视频、指令和动作历史，输出 `safety[12,5]`、
  `bbox_grasp[4]`、`bbox_place[4]`、`gate_logit` 和 `done_logit`；
- 安全门控：门控允许时才调用模型 2；不允许时保持当前动作，避免在不安全状态继续执行；
- 模型 2（1,792,301 参数）：输入 `state_hist[12,43]`、安全矩阵和双框，按 `phase` 路由：
  - `phase 1/2`（移动/下降）→ `grasp_head`（79,634 参数）；
  - `phase 6`（搬运）→ `transport_head`（76,818 参数）；
  - 其他阶段 → 冻结的 `base`（1,635,849 参数）；
- 动作输出：`action_chunk[H,9] = Δq[4] + mode[3] + Δgap + F_target`；
- 系统总参数量：**8,804,720**（7,012,419 + 1,792,301）。

> 对比普通 VLA：普通 VLA 把 `video + instruction + state_hist[12,22]` 直接送入单个
> Transformer，端到端输出 `action_chunk + bbox_grasp + bbox_place`，没有独立安全矩阵、
> 显式 done 头和阶段分支。

### 本模型训练流程

```mermaid
flowchart TD
    subgraph D["① 数据采集与标签"]
        SIM["3D 仿真 + 脚本演示<br/>capture_v8 / capture_v10"]
        DS["数据集 dataset_v*<br/>cam0 12 帧 + state[43] + action[9]<br/>safety[12,5] + bbox_grasp/place + done"]
        PH["阶段标签<br/>phase_id / phase_a/b / done_now / bbox_place"]
        SP["分层划分 80/10/10<br/>train / val / test"]
        FC["帧 memmap 缓存<br/>128×128 uint8"]
        SIM --> DS --> PH --> SP --> FC
    end

    subgraph M1["② 模型 1 训练 · SafetyWorldModelTwoBox（7,012,419 参数）"]
        I1["初始化：上一版本模型 1 权重<br/>v10 从 full1000 rest500 权重继续"]
        L1["联合损失<br/>safety SmoothL1 + threshold/gate BCE<br/>+ bbox/place SmoothL1+GIoU + done BCE"]
        B1["按 val_loss 保存 best.pt"]
        I1 --> L1 --> B1
    end

    subgraph PCG["③ 模型 1 预测缓存"]
        PC["模型 1 遍历 train / val / test<br/>缓存 safety[12,5] + bbox_grasp[4] + bbox_place[4]"]
    end

    subgraph M2["④ 模型 2 分阶段训练（先训练 base，再冻结 base 训练分支）"]
        B2["base · ActionChunkPolicy<br/>state + safety + 双框 → action_chunk[H,9]<br/>按 val dq_mae / mode_acc 选优"]
        T2["transport_head · phase=6<br/>搬运帧 + 反事实放置目标 + 合成增强<br/>按 val_pred dq_mae 选优"]
        G2["grasp_head · phase=1/2<br/>抓取接近/下降帧 + 反事实/合成增强<br/>按 val_pred dq_mae 选优"]
        ASM["组装完整 wrapper<br/>frozen base + transport_head + grasp_head"]
        B2 --> T2 --> G2 --> ASM
    end

    FC --> I1
    B1 --> PC --> B2
    B1 --> T2
    B1 --> G2
    ASM --> CK["模型 2 权重 best_pred.pt"]
    B1 --> EV["离线验证 + 闭环网页测试"]
    CK --> EV
```

**训练流程说明（以 v10 为例）**：

1. **数据与标签**：Playwright 驱动 3D 仿真采集 400 train / 50 val / 50 test，生成 128×128 帧、
   43 维状态、9 维动作、12×5 安全矩阵、抓取/放置双框、done 标签和阶段标签；构建帧 memmap 缓存。
2. **模型 1**：从 full1000 的 `model1_2box_rest500/best.pt` 初始化，在 v10 train 上训练 20 epochs，
   按验证集 loss 选 `best.pt`。
3. **预测缓存**：用训练好的模型 1 遍历 v10 的 train/val/test，生成 `safety + 双框` 预测缓存，
   让模型 2 训练与部署时看到的输入分布一致。
4. **模型 2 分阶段训练**：
   - `base`：从 full1000 base 初始化，用 v10 缓存训练 20 epochs；
   - `transport_head`：从 full1000 transport_head 初始化，使用新 base + 新缓存，仅用 phase=6
     搬运帧、反事实放置目标与合成增强训练 100 epochs；
   - `grasp_head`：从 full1000 wrapper 的 grasp_head 初始化，使用新 base/transport + 新缓存，
     仅用 phase=1/2 抓取帧与反事实/合成增强训练 100 epochs；
   - 冻结 base 和 transport_head，把三个部分组装为 `ActionChunkPolicyPureBaseBranch` wrapper。
5. **验证与部署**：离线验证集评估后，用网页闭环测试；通过 `server/infer_server.py` 注册版本后
   接入测试台。

### 本模型部署结构

```mermaid
flowchart LR
    subgraph WEB["浏览器测试台 · model-test.html"]
        CAM["3D 场景 + 实时 128×128 cam0"]
        STATE["状态历史 12×43 + 动作历史 160×9"]
        STEP["每 0.25 s 决策一步"]
        CTL["PD 伺服 + 重力前馈 + 夹爪力控<br/>网页物理引擎 240 Hz"]
        CAM --> STEP
        STATE --> STEP
        STEP --> CTL
    end

    subgraph SRV["本地推理服务 · server/infer_server.py"]
        API["POST /api/step<br/>帧 + 指令 + state_hist + action_hist"]
        PRE["预处理 + 归一化<br/>读取版本 metadata normalization"]
        IM1["模型 1 推理<br/>safety + bbox_grasp + bbox_place + done"]
        GATE{"安全门控<br/>任一 safety 列均值 < 0.95 ?"}
        IM2["模型 2 推理<br/>phase 路由 → grasp / transport / base"]
        POST["动作反归一化 + 夹爪 mode/force 约束"]
        OUT["返回 JSON<br/>action / chunk / safety / 双框 / done_prob / gate"]
        API --> PRE --> IM1 --> GATE
        GATE -->|"触发模型 2"| IM2 --> POST --> OUT
        GATE -->|"安全 / 不调用"| OUT
    end

    STEP --> API
    OUT --> EXEC["浏览器执行动作块<br/>门控触发时替换动作块并执行第 1 步<br/>门控保持时继续执行已有动作块下一步"]
    EXEC --> CTL
```

**部署流程说明**：

- **启动加载**：`server/infer_server.py` 扫描版本表，加载对应 dataset metadata（指令集、布局范围、
  normalization）与模型 1 / 模型 2 权重；缺少资产的版本自动跳过。
- **网页侧**：`model-test.html` 通过 `/api/info` 获取版本与指令，按 4 Hz（0.25 s/步）把 12 帧
  `cam0` 画面、`instruction_id`、`state_hist[12,43]` 和动作历史发到 `/api/step`；仿真物理以
  240 Hz（每决策步 60 个子步）运行。
- **服务端**：
  1. 图像/状态/动作按版本 normalization 归一化；
  2. 模型 1 输出安全矩阵、双 2D 框、gate 和 done；
  3. 若 `safety` 任一执行器列均值 `< 0.95`（或动作块耗尽）则安全门控触发，调用模型 2；
     否则不调用模型 2，网页继续执行当前动作块下一步；
  4. 模型 2 按 phase 路由到 `grasp_head` / `transport_head` / `base`，输出动作块，服务端做
     反归一化和 mode/force 一致性约束后返回。
- **执行与闭环**：网页执行模型返回的 `action_chunk`（默认 H=2 步，执行完或动作块耗尽后重新规划），
  将 Δq 交给 PD + 重力前馈伺服、夹爪力控执行，完成后收集成功判据与 KPI，进入下一决策步。
- **部署约束**：服务端不计算目标坐标、IK 或解析伺服；当前部署面向
  浏览器仿真测试，真实机械臂接入还需自行补齐驱动、限位、E-stop 与碰撞检测。

## English Overview

**SafeSplit** is a 3D simulation and policy-learning project for **tabletop robotic picking and
placing** with a 4-DOF arm and a parallel gripper, positioned as a safer and more interpretable
"safety-gated, split-execution" embodied policy alternative to monolithic end-to-end VLA:

- Browser-based 3D tabletop, robot arm, parallel gripper, target objects, obstacles, and a
  128×128 camera view;
- Lightweight custom rigid-body physics (table contact, gripper friction, force control, slip);
- Reproducible dataset capture tools: automatic 3D scenes, scripted demonstrations, and
  state / action / safety-matrix / 2D-box labels;
- Two policy routes:
  1. **Two-model modular policy**: Model 1 performs visual perception and predicts safety, dual
     2D boxes and completion; Model 2 outputs action chunks;
  2. **Unified VLA experiments**: video + instruction + proprioceptive state directly produce
     action chunks and dual boxes;
- Web testbench (`model-test.html`) with manual layout and initial-pose controls, a custom
  path-blocking obstacle, closed-loop execution and KPI evaluation;
- Training, evaluation and test scripts plus result templates for reproduction and further
  development.

> **Open-source & upload status**
>
> - **Source code**: open-sourced under MIT and published publicly at
>   [webots0/safesplit](https://github.com/webots0/safesplit).
> - **Model weights**: **open-sourced and uploaded** as public assets of Release
>   [v0.1.0](https://github.com/webots0/safesplit/releases/tag/v0.1.0) (MIT; 7 core checkpoints,
>   ~246 MiB). Download and verify with `python scripts/download_weights.py --set v10`; see
>   `weights/README.md` and `weights/manifest.json`.
> - **Datasets**: **open-sourced and uploaded** to the same public Release (MIT), one bundle per
>   model family: `safesplit_dataset_v8.zip` (v8 model family: `dataset_v8` + `dataset_v9_phase`,
>   1000 episodes, 1637.8 MiB) and `safesplit_dataset_v10.zip` (v10 model:
>   `dataset_v10_obstacle_pose` + `dataset_v10_phase`, 500 episodes, 851.3 MiB). Download and
>   verify with `python scripts/download_datasets.py --set v8|v10|all`; generation details are in
>   `datasets/README.md` and `docs/datasets.md`.

### Comparison with a Standard VLA (Measured in This Project)

In this project, **our model** refers to the **two-model modular policy**: Model 1 explicitly
predicts `safety[12,5]`, grasp/place 2D boxes and `done`; Model 2 outputs action chunks conditioned
on the safety matrix and dual boxes. **Standard VLA** refers to the **unified end-to-end VLA**
variant here: video + instruction + 22-D proprioceptive state directly produce action chunks and
dual boxes, without a safety matrix.

| Comparison | Our model: two-model modular | Standard VLA: unified end-to-end |
|---|---|---|
| Same 20 random initial poses (first-500 training stage) | **17/20 (85.0%)** | 13/20 (65.0%) |
| Same 20 random initial poses (cumulative-1000 stage) | **19/20 (95.0%)** | 17/20 (85.0%) |
| Same 50 random initial poses (cumulative-1000 stage) | **43/50 (86.0%)** | 35/50 (70.0%) |
| Total system parameters | **8.80M** (Model 1 7.01M + Model 2 1.79M) | 12.30M (incl. frozen vision-language backbone 7.01M) |
| Safety output | **Explicit `safety[12,5]` + gate trigger** | No safety matrix |
| Dual 2D boxes | **Grasp box + place box** | Grasp box + place box |
| Completion decision | **Dedicated `done` head** | Disabled in this no-hist variant to avoid premature completion |
| Action generation | Model 2 phase-routes to base / grasp / transport branches | Single Transformer directly regresses action chunks |

**Takeaway**: Under the same closed-loop simulator protocol and the same training stage, our model
leads by **20 percentage points** on the 20-case comparison (first-500 stage: 85.0% vs 65.0%,
17/20 vs 13/20; cumulative-1000 stage: 95.0% vs 85.0%, 19/20 vs 17/20) and by **16 percentage
points** on the 50-case comparison (86.0% vs 70.0%, 43/50 vs 35/50). It also uses fewer total
parameters and provides explicit safety-matrix output, dual-box intermediate supervision and an
independent completion head that the standard VLA lacks. The reason is that our model separates
"is it safe / where is the target / is it done" from "how to move": Model 1 supplies inspectable
intermediate signals, and Model 2 executes only when the safety gate allows it, using specialized
branches per task phase. The standard VLA is simpler and fully end-to-end, but without these
explicit constraints it is more prone to premature `done` predictions or action drift in this
small-sample simulator setting.

> Evaluation scope: these are small-sample closed-loop results (20 / 50 cases) in the local
> simulator. Both routes are products of sequential cumulative training, but epochs and synthetic
> augmentation ratios are not strictly budget-matched across stages. The standard VLA has not yet
> been evaluated on the v10 broad-height-pose or path-blocking-obstacle protocols. The comparison
> reflects the current simulator, data scale and implementation only; it is not an absolute claim
> about real robots. A standard VLA may close or reverse the gap with larger data, a stronger
> backbone or real-world scenes. See [`docs/benchmarks.md`](docs/benchmarks.md) for details.

### Our Model Architecture

```mermaid
flowchart TD
    subgraph IN["Inputs"]
        V["cam0 video<br/>12×3×128×128"]
        I["instruction_id"]
        AH["action history<br/>action_hist[160,9] + hist_mask[160]"]
        SH["state history<br/>state_hist[12,43]"]
    end

    subgraph M1["Model 1 · SafetyWorldModelTwoBox · 7,012,419 params"]
        F["Vision encoder + Transformer temporal fusion"]
        SAFE["safety[12,5] safety matrix"]
        BOX["bbox_grasp[4] + bbox_place[4] dual 2D boxes"]
        GATE["gate_logit safety gate"]
        DONE["done_logit completion"]
    end

    subgraph M2["Model 2 · ActionChunkPolicy + phase branches · 1,792,301 params"]
        ROUTE{"phase routing"}
        GRASP["grasp_head<br/>phase 1/2 · 79,634 params"]
        TRANS["transport_head<br/>phase 6 · 76,818 params"]
        BASE["frozen base<br/>other phases · 1,635,849 params"]
        ACT["action_chunk[H,9]<br/>Δq[4] + mode[3] + Δgap + F_target"]
    end

    V --> F
    I --> F
    AH --> F
    F --> SAFE
    F --> BOX
    F --> GATE
    F --> DONE
    SH --> ROUTE
    SAFE --> ROUTE
    BOX --> ROUTE
    GATE -->|"safe / allowed"| ROUTE
    GATE -->|"unsafe / blocked"| HOLD["Hold current action; skip Model 2"]
    ROUTE --> GRASP
    ROUTE --> TRANS
    ROUTE --> BASE
    GRASP --> ACT
    TRANS --> ACT
    BASE --> ACT
```

**Architecture summary**: Model 1 handles perception, safety, localization and completion; Model 2
handles motion generation.

- Model 1 (7,012,419 params): takes `cam0` video, instruction and action history, and outputs
  `safety[12,5]`, `bbox_grasp[4]`, `bbox_place[4]`, `gate_logit` and `done_logit`.
- Safety gate: Model 2 is invoked only when the gate allows it; otherwise the current action is
  held so execution does not continue in an unsafe state.
- Model 2 (1,792,301 params): takes `state_hist[12,43]`, safety matrix and dual boxes, and routes
  by `phase`:
  - `phase 1/2` (move/descend) → `grasp_head` (79,634 params);
  - `phase 6` (transport) → `transport_head` (76,818 params);
  - other phases → frozen `base` (1,635,849 params).
- Action output: `action_chunk[H,9] = Δq[4] + mode[3] + Δgap + F_target`.
- Total system parameters: **8,804,720** (7,012,419 + 1,792,301).

> Contrast with a standard VLA: a unified VLA feeds `video + instruction + state_hist[12,22]`
> into a single Transformer and directly outputs `action_chunk + bbox_grasp + bbox_place`, without
> an explicit safety matrix, dedicated `done` head or phase-routed branches.

### Training Pipeline of Our Model

```mermaid
flowchart TD
    subgraph D["1. Data capture and labels"]
        SIM["3D simulation + scripted demos<br/>capture_v8 / capture_v10"]
        DS["Dataset dataset_v*<br/>cam0 12 frames + state[43] + action[9]<br/>safety[12,5] + bbox_grasp/place + done"]
        PH["Phase labels<br/>phase_id / phase_a/b / done_now / bbox_place"]
        SP["Stratified split 80/10/10<br/>train / val / test"]
        FC["Frame memmap cache<br/>128×128 uint8"]
        SIM --> DS --> PH --> SP --> FC
    end

    subgraph M1["2. Model 1 training · SafetyWorldModelTwoBox (7,012,419 params)"]
        I1["Init from previous Model 1 weights<br/>v10 continues from full1000 rest500"]
        L1["Joint loss<br/>safety SmoothL1 + threshold/gate BCE<br/>+ bbox/place SmoothL1+GIoU + done BCE"]
        B1["Save best.pt by val_loss"]
        I1 --> L1 --> B1
    end

    subgraph PCG["3. Model 1 prediction cache"]
        PC["Run Model 1 over train / val / test<br/>cache safety[12,5] + bbox_grasp[4] + bbox_place[4]"]
    end

    subgraph M2["4. Model 2 staged training (train base, then freeze base to train branches)"]
        B2["base · ActionChunkPolicy<br/>state + safety + dual boxes -> action_chunk[H,9]<br/>select by val dq_mae / mode_acc"]
        T2["transport_head · phase=6<br/>transport frames + counterfactual place targets + synth aug<br/>select by val_pred dq_mae"]
        G2["grasp_head · phase=1/2<br/>grasp approach/descend frames + counterfactual/synth aug<br/>select by val_pred dq_mae"]
        ASM["Assemble wrapper<br/>frozen base + transport_head + grasp_head"]
        B2 --> T2 --> G2 --> ASM
    end

    FC --> I1
    B1 --> PC --> B2
    B1 --> T2
    B1 --> G2
    ASM --> CK["Model 2 checkpoint best_pred.pt"]
    B1 --> EV["Offline validation + closed-loop web tests"]
    CK --> EV
```

**Training steps (v10 example)**:

1. **Data and labels**: Playwright drives the 3D simulator to capture 400 train / 50 val / 50 test
   episodes, producing 128×128 frames, 43-D states, 9-D actions, 12×5 safety labels, grasp/place
   boxes, done labels and phase labels; build the frame memmap cache.
2. **Model 1**: initialize from full1000 `model1_2box_rest500/best.pt`, train 20 epochs on the v10
   train split, and save `best.pt` by validation loss.
3. **Prediction cache**: run the trained Model 1 over v10 train/val/test to cache `safety + dual
   boxes`, aligning the input distribution seen by Model 2 during training and deployment.
4. **Model 2 staged training**:
   - `base`: init from full1000 base, train 20 epochs with the v10 cache;
   - `transport_head`: init from full1000 transport_head, use the new base + new cache, and train
     100 epochs on phase=6 transport frames with counterfactual place targets and synthetic
     augmentation;
   - `grasp_head`: init from the full1000 wrapper's grasp_head, use the new base/transport + new
     cache, and train 100 epochs on phase=1/2 grasp frames with counterfactual/synthetic
     augmentation;
   - freeze base and transport_head, then assemble the three parts into the
     `ActionChunkPolicyPureBaseBranch` wrapper.
5. **Validation and deployment**: evaluate on the offline validation set, run closed-loop web
   tests, register the version in `server/infer_server.py`, and load it in the testbench.

### Deployment Structure of Our Model

```mermaid
flowchart LR
    subgraph WEB["Browser testbench · model-test.html"]
        CAM["3D scene + live 128×128 cam0"]
        STATE["state_hist[12,43] + action_hist[160,9]"]
        STEP["Decision step every 0.25 s"]
        CTL["PD servo + gravity feedforward + gripper force control<br/>browser physics at 240 Hz"]
        CAM --> STEP
        STATE --> STEP
        STEP --> CTL
    end

    subgraph SRV["Local inference server · server/infer_server.py"]
        API["POST /api/step<br/>frames + instruction + state_hist + action_hist"]
        PRE["Preprocess + normalize<br/>version metadata normalization"]
        IM1["Model 1 inference<br/>safety + bbox_grasp + bbox_place + done"]
        GATE{"Safety gate<br/>any safety column mean < 0.95 ?"}
        IM2["Model 2 inference<br/>phase routing -> grasp / transport / base"]
        POST["Action denormalization + gripper mode/force guards"]
        OUT["JSON response<br/>action / chunk / safety / dual boxes / done_prob / gate"]
        API --> PRE --> IM1 --> GATE
        GATE -->|"trigger Model 2"| IM2 --> POST --> OUT
        GATE -->|"safe / skip"| OUT
    end

    STEP --> API
    OUT --> EXEC["Browser executes action chunk<br/>gate triggered: replace chunk and run its 1st step<br/>gate held: continue next step of existing chunk"]
    EXEC --> CTL
```

**Deployment flow**:

- **Startup**: `server/infer_server.py` scans the version registry, loads the matching dataset
  metadata (instructions, layout ranges, normalization) and Model 1 / Model 2 checkpoints; versions
  with missing assets are skipped automatically.
- **Browser side**: `model-test.html` fetches versions and instructions via `/api/info`, sends 12
  `cam0` frames, `instruction_id`, `state_hist[12,43]` and action history to `/api/step` at 4 Hz
  (0.25 s/step); physics runs at 240 Hz (60 substeps per decision step).
- **Server side**:
  1. Normalize images/state/action with version normalization metadata;
  2. Model 1 outputs safety matrix, dual 2D boxes, gate and done;
  3. If any actuator column mean of `safety` is `< 0.95` (or the action chunk is exhausted), the
     safety gate fires and Model 2 runs; otherwise Model 2 is skipped and the browser continues the
     next step of the current action chunk;
  4. Model 2 phase-routes to `grasp_head` / `transport_head` / `base`, produces the action chunk,
     and the server applies denormalization and mode/force consistency guards before responding.
- **Execution and loop**: the browser executes the returned `action_chunk` (default H=2 steps;
  replan after execution or when the chunk is exhausted), feeds Δq to the PD + gravity feedforward
  servo and gripper force control, evaluates success criteria and KPIs, then proceeds to the next
  decision step.
- **Deployment scope**: the server does not compute target coordinates, IK or analytic servo
  commands; the current deployment targets the browser simulator. Real hardware integration still
  requires drivers, joint limits, E-stop and collision checking.

## Features

- **3D simulation in the browser** — Three.js scene, procedural table/objects, 4-DOF arm forward
  and inverse kinematics, parallel gripper, force/position control, tabletop contact and friction.
- **Dataset capture pipeline** — deterministic Playwright browser runner generates episodes with
  128×128 `cam0` frames, 43-D state windows, 9-D action chunks, 12×5 safety labels, 2D grasp/place
  boxes, done labels, and JSONL manifests.
- **Two-model modular policy** — Model 1 predicts safety / dual 2D boxes / done; Model 2 combines
  state, safety and boxes and outputs action chunks. Specialized grasp / transport / base branches
  are supported.
- **Unified VLA experiments** — video tokens + instruction embedding + 22-D sensor state history
  (no action history variant included) → action chunk + dual boxes, without a safety matrix.
- **Synthetic perturbation / counterfactual augmentation** — perturbed initial states, candidate
  object/place positions, reprojected 2D boxes, and geometry-servo action labels for training.
- **Testbench UI** — manual layout controls, initial-pose controls, custom path-blocking obstacle
  with AABB collision assessment, live animation, chunk preview, logs and KPI panels.
- **Evaluation harness** — offline held-out metrics, random-initial-state closed-loop tests,
  broad-pose tests, and obstacle-blocking tests using headless Chromium.
- **Reproducible experiment records** — selected JSON reports and summaries under `benchmarks/`.

## Repository layout

```text
.
├── model-test.html                 # Closed-loop policy testbench UI
├── index.html / style.css          # Standalone robot demo entry
├── capture_v*.html                 # Dataset capture scenes (v2 ... v10)
├── js/                             # Simulation, physics, IK, UI and capture scripts
│   └── vendor/three.min.js         # Bundled Three.js (MIT)
├── css/model-test.css
├── server/infer_server.py          # Local static + PyTorch inference server
├── dataset-viewer/                 # Dataset viewer source (data generated separately)
├── tools/                          # Capture, finalize, phase-label and viewer tools
├── training/                       # Shared models, losses, metrics, utils and early pipelines
├── training_v4 ... training_v9_*   # Versioned training/config code (source only)
├── training_v8_pure_base_v10/      # Latest obstacle/wide-pose experiment source + configs
├── test/                           # Playwright regression and benchmark scripts
├── docs/                           # Architecture, dataset, checkpoint, benchmark docs
├── benchmarks/reports/             # Selected experiment output JSONs
├── requirements.txt
├── package.json
├── LICENSE                         # MIT
└── .gitignore                      # Excludes datasets/weights/caches/logs/screenshots
```

## Quick start

### 1. Requirements

- Python 3.10+ (developed on Python 3.12)
- Node.js 18+ (developed on Node.js 24)
- Optional: CUDA GPU for inference/training. CPU works for UI and small-model inference.
- Python packages: see `requirements.txt`.
- Node packages: `playwright` (dev/test/capture dependency).

### 2. Install

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
npm install
npx playwright install chromium
```

### 3. Start the local server

```bash
python server/infer_server.py --port 7860
```

Open <http://127.0.0.1:7860/model-test.html>.

> **Quick asset setup:** datasets and weights are large, so they are distributed as public
> [GitHub Release v0.1.0](https://github.com/webots0/safesplit/releases/tag/v0.1.0) assets rather
> than committed to Git. Download weights with `python scripts/download_weights.py --set v10` (or
> `full1000`, `vla`, `all`) and datasets with `python scripts/download_datasets.py --set v10`
> (or `v8`, `all`). The server enables a version only when both its checkpoint and dataset
> directory exist under the project root; otherwise it skips that version. See `weights/README.md`,
> `datasets/README.md`, `docs/datasets.md` and `docs/checkpoints.md`.

### 4. Run a quick test (after assets are installed)

In a second terminal, while the server is running:

```bash
# Same 20 random initial states used in the project comparison
VERSIONS=v8_pure_base_v10 \
OUT_FILE=benchmarks/reports/local_20.json \
node test/model_test_random_init_20_compare.js

# 30 broad-height initial poses
VERSION=v8_pure_base_v10 node test/model_test_v10_broad_pose.js

# Custom path-blocking obstacle test (20 cases)
VERSION=v8_pure_base_v10 node test/model_test_obstacle_block_full1000.js
```

Set `CONCURRENCY` (default 3) and `TEST_BASE` if needed. Tests write JSON reports to the path
specified by `OUT_FILE` or the default under `test/`.

## Data and model setup

The full project uses browser-captured image datasets and PyTorch checkpoints. Both are excluded
from Git because datasets alone are multi-GB and checkpoints are tens of MB each; core assets are
published publicly in the [v0.1.0 Release](https://github.com/webots0/safesplit/releases/tag/v0.1.0)
under MIT. Users can also regenerate scenes/data with the provided `tools/`.

### Download model weights

```bash
python scripts/download_weights.py --list
python scripts/download_weights.py --set v10       # latest SafeSplit model (default)
python scripts/download_weights.py --set full1000  # full1000 model
python scripts/download_weights.py --set vla       # unified VLA comparison model
python scripts/download_weights.py --set all
```

Assets, target paths and SHA256 checksums are documented in
[`weights/README.md`](weights/README.md) and [`weights/manifest.json`](weights/manifest.json).

### Download datasets (one bundle per model family)

```bash
python scripts/download_datasets.py --list
python scripts/download_datasets.py --set v8    # v8 model family: dataset_v8 + dataset_v9_phase
python scripts/download_datasets.py --set v10   # v10 model: dataset_v10_obstacle_pose + dataset_v10_phase
python scripts/download_datasets.py --set all
```

Dataset bundles verify SHA256 and extract `dataset_*` directories into the repository root. Details
and generation workflow are in [`datasets/README.md`](datasets/README.md),
[`datasets/manifest.json`](datasets/manifest.json) and [`docs/datasets.md`](docs/datasets.md).
`server/infer_server.py` needs both the dataset directory and checkpoint to enable a version.

### Generate a dataset

Example: generate and finalize the **v10 obstacle + broad-initial-pose** dataset (500 episodes):

```bash
node tools/capture_v10_dataset.js
node tools/finalize_dataset_v10.js
node tools/build_dataset_v10_phase.js
python training_v8/build_frame_cache_v8.py \
  --data-dir dataset_v10_obstacle_pose \
  --cache-dir training_v8_pure_base_v10/cache
```

`capture_v10_dataset.js` writes `dataset_v10_obstacle_pose/`; `build_dataset_v10_phase.js` writes
phase labels to `dataset_v10_phase/` (images are referenced from the source dataset, not copied).
The v8 dataset (1000 episodes) uses `tools/capture_v8_dataset.js` +
`tools/capture_v8_extra_dataset.js` + `tools/finalize_dataset_v8.js`, followed by
`tools/build_dataset_v9_phase.js`.

Dataset formats and distributions are documented in [`docs/datasets.md`](docs/datasets.md).

### Train / place checkpoints

All training configs use `ROOT`-relative paths, and checkpoints are written into
`training_*/outputs/`. See [`docs/checkpoints.md`](docs/checkpoints.md) for the expected
checkpoint paths used by `server/infer_server.py`, model parameter counts and the training recipe.
Typical order:

```bash
# 1) model 1 (2-box) -> prediction cache
python training_v8_pure_base_v10/train_model1_2box_v10.py \
  --config training_v8_pure_base_v10/configs/model1_2box_v10.yaml
python training_v8_pure_base_v10/cache_preds_v10.py \
  --config training_v8_pure_base_v10/configs/model1_cache_v10.yaml \
  --model1-ckpt training_v8_pure_base_v10/outputs/model1_2box_v10/best.pt \
  --out-dir training_v8_pure_base_v10/outputs/model1_preds_v10

# 2) model 2 base -> transport -> grasp/wrapper
python training_v8_2box/train_model2_2box.py \
  --config training_v8_pure_base_v10/configs/model2_base_v10.yaml
python training_v8_pure_base_v10/train_model2_transport_v10.py \
  --config training_v8_pure_base_v10/configs/model2_transport_v10.yaml
python training_v8_pure_base_v10/train_model2_grasp_v10.py \
  --config training_v8_pure_base_v10/configs/model2_grasp_v10.yaml
```

Each experiment folder README records its initialization, epochs and validation setup.

## Architecture overview

### Two-model modular policy (V8 / V10)

```text
12×128×128 frames + instruction + action history
        │
        ▼
  Model 1 (two-box)  ──► safety[12,5] + bbox_grasp[4] + bbox_place[4] + done logit
        │
        │ gate: any actuator column mean < 0.95 → call Model 2
        ▼
  Model 2 (ActionChunkPolicy + branches)
  input: state_hist[12,43] + safety[12,5] + bbox[8]
  output: action chunk [H,9] = Δq[4] + gripper mode[3] + Δgap + F_target
```

- The base `ActionChunkPolicy` handles common phases; `grasp_head` specializes phases 1–2;
  `transport_head` specializes phase 6. Mode/force consistency guards are applied at deployment.
- State: `q4, qd4, τ4, tracking_err4, q_des4, gap, gapVel, mode3, F2, F_des, slip, contact,
  phase one-hot(11), ee_2d(2)`.
- `v8_pure_base_v10` adds an input/state source tutorial: see `training_v8_pure_base_v10/README.md`.

### Unified VLA variant

```text
video[12,3,128,128] + instruction_id + state_hist[12,22] (no action_hist)
        │
        ▼
  Frozen visual-language backbone + state/action fusion Transformer
        │
        ▼
  action chunk[2,9] + bbox_grasp[4] + bbox_place[4]   (no safety matrix)
```

The 22-D sensor state keeps only quantities obtainable from a real arm: `q, qd, tau, gap,
gapVel, mode3, F2, contact, ee2d`. Details are in [`docs/architecture.md`](docs/architecture.md).

## Benchmarks at a glance

Selected closed-loop results from the local simulator (small controlled samples; see caveats below):

| Model / test | Result |
|---|---:|
| `v8_pure_base` — same 20 random initial poses | 17/20 (85.0%) |
| `v8_pure_base_full1000` — same 20 / 50 random initial poses | 19/20 (95.0%) / 43/50 (86.0%) |
| `v8_vla_sensor_nohist_20ep` — same 20 / 50 random poses | 13/20 (65.0%) / 35/50 (70.0%) |
| `v8_pure_base_v10` — same 20 old-range poses | 17/20 (85.0%) |
| `v8_pure_base_v10` — 30 broad-height poses (10 height bands) | 20/30 (66.7%) |
| `v8_pure_base_v10` — custom blocking obstacle, 20 cases | 10/20 task successes, but **20/20 trajectories intersect the obstacle** |
| `v8_pure_base_full1000` — custom blocking obstacle, 20 cases | 3/20 task successes, 20/20 intersect |

**Important evaluation caveats**

- These are small, simulator-specific evaluations (20–50 cases), not statistically definitive.
- Current physics does **not** include rigid arm/object-vs-obstacle collision; the custom-obstacle
  test uses an AABB approximation for evaluation only. Task success does not imply obstacle avoidance.
- Initial-state/obstacle distributions differ between v8 (narrow S0–S9 pose range, fixed obstacle
  geometries) and v10 (full reachable table x/z, y 0.06–0.66 m height bands, randomized obstacle
  sizes). Compare within the same protocol only.
- Full reports are in [`benchmarks/`](benchmarks/) and interpretation is in
  [`docs/benchmarks.md`](docs/benchmarks.md).

## Tests

- `test/model_test_v10_broad_pose.js` — 30 broad initial poses across 10 height bands.
- `test/model_test_random_init_20_compare.js` / `_50_compare.js` — fixed-seed random initial-state comparisons.
- `test/model_test_obstacle_block_full1000.js` — custom path-blocking obstacle with AABB intersection stats.
- `test/model_test_v8_pure_base_closed_loop.js` — fixed-layout closed-loop regression.
- `server/infer_server.py` starts locally as the test backend; see `docs/checkpoints.md`.

A quick static check of the release can be run with:

```bash
python scripts/check_release.py
```

## Limitations and responsible use

This is a research/education prototype, **not** a production or safety-certified robot controller.

- The simulator simplifies contact/friction, table and camera models; arm/environment collision is
  not fully simulated.
- Dataset labels are generated from scripted demonstrations and geometry heuristics; they are not
  real-robot ground truth.
- Obstacle avoidance, dynamic obstacles, deformable objects, camera calibration noise and real
  actuator latency are out of scope of the current policy.
- Policies should not be run on physical hardware without independent safety limits, collision
  detection, E-stop and validation.
- If you add datasets/checkpoints from third parties, verify their licenses before redistribution.

## License

Code and documentation are released under the [MIT License](LICENSE). Third-party components are
listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
