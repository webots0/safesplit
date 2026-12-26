# Datasets / 数据集

SafeSplit 的完整图像数据集以 MIT License 公开在 GitHub Release，按**模型路线**各提供一组
可直接使用的数据包（均包含图像本体、metadata、split 索引和对应的 phase 标签）：

**Release:** [SafeSplit v0.1.0](https://github.com/webots0/safesplit/releases/tag/v0.1.0)

| 数据集包 | 对应模型 | 包含目录 | 规模 | 大小 |
|---|---|---|---|---:|
| [`safesplit_dataset_v8.zip`](https://github.com/webots0/safesplit/releases/download/v0.1.0/safesplit_dataset_v8.zip) | `v8_pure_base`、`v8_pure_base_full1000`、`v8_vla_sensor_nohist_20ep_rest500` | `dataset_v8/` + `dataset_v9_phase/` | 1000 episodes，800/100/100 split，87,875 帧，76,875 决策样本 | 1637.8 MiB |
| [`safesplit_dataset_v10.zip`](https://github.com/webots0/safesplit/releases/download/v0.1.0/safesplit_dataset_v10.zip) | `v8_pure_base_v10` | `dataset_v10_obstacle_pose/` + `dataset_v10_phase/` | 500 episodes，400/50/50 split，45,402 帧，39,902 决策样本 | 851.3 MiB |

每个包解压后直接在仓库根目录生成对应 `dataset_*` 目录，`server/infer_server.py` 和训练脚本即可使用；
`dataset_v9_phase` / `dataset_v10_phase` 只存阶段/放置框标签与索引，图像复用对应图像数据集的
`frames/cam0/`，不重复存储。

完整 SHA256、目标目录和生成命令见 [`manifest.json`](manifest.json) 与
[`../docs/datasets.md`](../docs/datasets.md)。

## 下载与解压

```bash
python scripts/download_datasets.py --list
python scripts/download_datasets.py --set v8    # v8 组合包
python scripts/download_datasets.py --set v10   # v10 组合包
python scripts/download_datasets.py --set all   # 两个都下载
```

脚本会校验压缩包 SHA256，并安全解压到仓库根目录。

## 数据集是怎么生成的

所有数据均由本项目 3D 仿真器 + Playwright 脚本演示自动采集，不依赖真实机械臂或第三方数据。

### v8 组（对应 v8 系列模型）

```bash
npm install && npx playwright install chromium
node tools/capture_v8_dataset.js        # ep_000001–ep_000500
node tools/capture_v8_extra_dataset.js  # 追加 ep_000501–ep_001000
node tools/finalize_dataset_v8.js       # 生成 metadata/stats/dataset_card
node tools/build_dataset_v9_phase.js    # 派生 dataset_v9_phase 阶段标签
```

- 场景：10 条固定指令 × 10 个初始状态分区 S0–S9 × 每组合 10 条 = 1000 episodes；
  按 `instruction_id × initial_state_id` 分层划分为 800 train / 100 val / 100 test；
- 相机：`cam0` 128×128 RGB，固定在桌面中央上方（位置 `[-0.18, 2.05, 0]`，始终俯视桌面中心），
  绕竖直轴随机械臂底座偏航 `q[0]` 同步旋转；
- 初始状态：S0–S9 固定范围（`x[-0.28,-0.06]`、`y[0.24,0.40]`、`z[-0.15,0.15]`），
  在范围内连续随机采样并通过 IK 求解关节角；
- 目标/放置区：覆盖机械臂可达桌面范围随机采样；支持 pick 和 move 两类任务；
  5 个障碍物几何尺寸固定、位置随机；
- 每帧记录：12 帧历史窗口、43 维状态、9 维动作块（Δq4 + mode3 + Δgap + F_target）、
  `safety[12,5]` 安全标签、抓取框 `bbox[4]`、`done` 标签；L_MAX=160；
- 演示由脚本状态机完成，所有 episode 通过最终校验（1000/1000 success）。

### v10 组（对应 v8_pure_base_v10）

```bash
node tools/capture_v10_dataset.js       # 生成 500 episodes
node tools/finalize_dataset_v10.js      # 生成 metadata/stats/dataset_card
node tools/build_dataset_v10_phase.js   # 派生 dataset_v10_phase 阶段标签
```

- 场景：10 条固定指令 × 10 个初始高度带 × 每组合 5 条 = 500 episodes；
  按 `instruction_id × height_band` 分层划分为 400 train / 50 val / 50 test；
- 初始末端工具位姿：x∈[-0.88, 0.18] m、z∈[-0.41, 0.41] m 覆盖可达桌面，
  y∈[0.06, 0.66] m 分为 10 个 0.06 m 高度带；500 个初始位姿互不相同，且做 IK 校验与避障检查；
- 障碍物：每个 episode 随机 5 个，形状随机 box / cylinder：
  - box：宽/深 0.03–0.14 m，高 0.025–0.18 m；
  - cylinder：半径 0.012–0.05 m，高 0.03–0.18 m；
  - 位置 x∈[-0.86, 0.16] m、z∈[-0.40, 0.40] m，拒绝与目标/放置区重叠；
  共 2500 个障碍物（1258 box + 1242 cylinder）；
- 相机、43 维状态、9 维动作、`safety[12,5]`、双框、L_MAX=160 与 v8 完全一致；
  全部 500/500 episode 采集成功。

`CAPTURE_LIMIT=10` 可用于快速试跑，`SHARD_START`/`SHARD_END` 可并行分片采集；
完整 schema、字段定义和校验说明见 [`../docs/datasets.md`](../docs/datasets.md)。
