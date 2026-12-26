# v3 数据集（2000 条 · 10 个机械臂初始状态分区）与展示页

## 数据位置

- 数据集目录：`dataset_v3/`（旧 `dataset_v0/`、`dataset_v2/` 未改动）
- 规模：**10 条固定指令 × 10 个初始状态分区 × 每个组合 20 条 = 2000 条 Episode**
- 划分：每个 `(指令 × 初始状态)` 组合 14 train / 3 val / 3 test，共 **train 1400 / val 300 / test 300**
- 总帧数：152,894；训练样本（决策帧）：130,894；时间窗口仍为 128×128@4Hz，3 秒 = 12 决策步
- 采集校验：`dataset_v3/stats/validation_report.json` 全部 12 项 PASS，2000/2000 成功

### v3 相对 v2 的新增内容：机械臂初始状态随机

初始状态用末端工具初始位姿 `(x,y,z)` 参数化，由 `solveIK` 生成夹爪竖直向下的初始关节角 `q_init`：

- 10 个初始状态分区：x 分 5 档（`[-0.28, -0.06]`，每档 0.044 m）× y 高度分 2 档（`[0.24, 0.40]`，每档 0.08 m）；
- `z∈[-0.15, 0.15]` 在每个分区内连续随机；
- 每个分区内 x/y/z 连续随机采样，2000 条数据实测 2000 个不同初始工具位姿，IK 误差全部为 0；
- 初始速度 `qd=0`；`pick` 初始夹爪张开，`move` 初始夹爪闭合；
- 初始状态在每个分区内连续变化，不是 10 个固定姿态；每条 Episode 记录 `initial_state_id`、`initial_state.tool_actual`、`initial_state.q_init` 等字段；
- 目标位置/放置区/障碍物/干扰物/力控目标等仍沿用 v2 的随机规则；
- 固定相机 128×128@4Hz 与 v2 相同。

分区统计见 `dataset_v3/metadata/initial_states.json`，每条 Episode 的完整布局见 `dataset_v3/stats/layouts.json`。

## 采集/汇总脚本

- 采集场景：`capture_v3.html` + `js/capture_v3.js`（基于 capture_v2，不修改旧文件）
- 批量采集：`tools/capture_dataset_v3.js`（顺序模式；前 408 条由该脚本采集）
- 分片/可恢复采集：`tools/capture_v3_resume.js`（每 60 条重启浏览器避免内存累积；自动跳过已完成 Episode，可 `--start/--end` 分片）
- 汇总元数据：`tools/finalize_dataset_v3.js`（从 2000 条 Episode 重新汇总 `metadata/`、`samples/`、`stats/` 与 dataset_card）

## 数据集展示页

- v3 展示页：`dataset-viewer/v3.html`
- 旧 v1 展示页：`dataset-viewer/index.html`（顶部有链接进入 v3，页面功能未受影响）
- 启动本地 HTTP 服务后打开（也可用模型测试后端 server 的静态服务）：
  - `http://127.0.0.1:7860/dataset-viewer/v3.html`
- 展示页功能：
  - 默认展示 `ep_000001`，可按 10 条指令分组列出全部 2000 条 Episode；
  - 新增「初始状态分区 S0–S9」筛选，可和任务类型 / 目标物体 / train-val-test 组合筛选；
  - 左侧概览显示当前 Episode 的初始状态分区、初始工具位姿、初始关节角 `q_init`；
  - 播放器/时间轴/样本检查器/二维框/安全矩阵/动作历史与旧展示页一致，帧图片直接读取 `../dataset_v3/episodes/<episode_id>/frames/`；
  - 按需加载 `dataset-viewer/data_v3/episodes/ep_XXXXXX.js`，不需要一次加载 2000 条大文件。

展示数据生成命令：

```bash
node tools/build_viewer_data_v3.js
```

## 验证

- `test/viewer_v3_test.js`：v3 展示页 Playwright 测试通过（2000 条列表、S0–S9 筛选、任务/划分筛选、ep_002000 切换、帧路径 dataset_v3、无 JS 错误）。
- `test/viewer_test.js`：旧 v1 展示页回归测试通过。
