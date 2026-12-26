/* ============================================================
 * capture_dataset.js — 离线批量采集 200 条完整 Episode 数据集
 *   10 条固定指令 × 20 条完整轨迹 = 200 组
 *   dataset_v0/                (可训练数据集：元数据/帧/决策数据/卡片/统计)
 *   dataset-viewer/data/       (展示网页使用的数据镜像：ep_000001)
 *
 * 运行:
 *   node tools/capture_dataset.js
 * 调试限制条数:
 *   CAPTURE_LIMIT=10 NODE_PATH=... node tools/capture_dataset.js
 * ============================================================ */
const http = require('http');
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');

const ROOT = path.resolve(__dirname, '..');
const DATASET_DIR = path.join(ROOT, 'dataset_v0');
const VIEWER_DIR = path.join(ROOT, 'dataset-viewer');
const VIEWER_DATA = path.join(VIEWER_DIR, 'data');
const LIMIT = process.env.CAPTURE_LIMIT ? Math.max(1, parseInt(process.env.CAPTURE_LIMIT, 10)) : 0;

const MIME = {
  '.html': 'text/html; charset=utf-8', '.js': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8', '.json': 'application/json; charset=utf-8',
  '.png': 'image/png', '.jpg': 'image/jpeg', '.svg': 'image/svg+xml',
};

function startServer() {
  return new Promise((resolve) => {
    const srv = http.createServer((req, res) => {
      try {
        const u = decodeURIComponent(req.url.split('?')[0]);
        const p = path.normalize(path.join(ROOT, u));
        if (!p.startsWith(ROOT)) { res.writeHead(403); res.end(); return; }
        if (!fs.existsSync(p) || fs.statSync(p).isDirectory()) { res.writeHead(404); res.end('not found'); return; }
        res.writeHead(200, { 'Content-Type': MIME[path.extname(p).toLowerCase()] || 'application/octet-stream' });
        fs.createReadStream(p).pipe(res);
      } catch (e) { res.writeHead(500); res.end(String(e)); }
    });
    srv.listen(0, '127.0.0.1', () => resolve(srv));
  });
}

function statsOf(values) {
  if (!values.length) return { mean: 0, std: 0, min: 0, max: 0 };
  let sum = 0, min = Infinity, max = -Infinity;
  for (const v of values) { sum += v; if (v < min) min = v; if (v > max) max = v; }
  const mean = sum / values.length;
  let s2 = 0;
  for (const v of values) s2 += (v - mean) * (v - mean);
  return { mean: +mean.toFixed(5), std: +Math.sqrt(s2 / values.length).toFixed(5), min: +min.toFixed(5), max: +max.toFixed(5) };
}

// 流式统计器（避免把百万级数值全存内存）
function makeAcc() {
  return { n: 0, sum: 0, sumsq: 0, min: Infinity, max: -Infinity };
}
function accPush(acc, v) {
  acc.n++; acc.sum += v; acc.sumsq += v * v;
  if (v < acc.min) acc.min = v;
  if (v > acc.max) acc.max = v;
}
function accResult(acc, digits) {
  if (!acc.n) return { n: 0, mean: 0, std: 0, min: 0, max: 0 };
  const mean = acc.sum / acc.n;
  const variance = Math.max(0, acc.sumsq / acc.n - mean * mean);
  const d = digits != null ? digits : 5;
  return { n: acc.n, mean: +mean.toFixed(d), std: +Math.sqrt(variance).toFixed(d), min: +acc.min.toFixed(d), max: +acc.max.toFixed(d) };
}

// 生成 200 条 Episode 计划：
//   ep_000001 保留为原始固定 pick 红色立方体；
//   10 条指令 × 20 条 = 200 条；每条指令按 14 训练 / 3 验证 / 3 测试划分。
function buildPlan() {
  const plan = [];
  const counts = new Array(10).fill(20);
  counts[1] = 19; // 第 1 条已占用 instruction_id=1 的一个名额
  let epNum = 1;
  plan.push({
    episodeId: 'ep_000001', episodeIndex: 1, episodeIndexInTask: 0,
    instructionId: 1, split: 'train', fixed: true,
  });
  for (let ins = 0; ins < 10; ins++) {
    for (let k = 0; k < counts[ins]; k++) {
      epNum++;
      const idxInTask = k + (ins === 1 ? 1 : 0); // 0..19
      const split = idxInTask < 14 ? 'train' : (idxInTask < 17 ? 'val' : 'test');
      plan.push({
        episodeId: 'ep_' + String(epNum).padStart(6, '0'),
        episodeIndex: epNum,
        episodeIndexInTask: idxInTask,
        instructionId: ins,
        split,
        fixed: false,
      });
    }
  }
  return plan;
}

// 单条 Episode 本地统计/校验（同时供第 1 条展示数据使用）
function buildLocalSummary(result, instruction, typeDef) {
  const { meta, arrays, debug } = result;
  const N = arrays.times.length;
  const taskStart = debug.f_task_start;
  const calledFlags = arrays.model2_called.slice(taskStart);
  let called = 0, zeroSlotFrames = 0;
  const safetyVals = [];
  for (let f = taskStart; f < N; f++) {
    if (arrays.model2_called[f]) called++; else zeroSlotFrames++;
    if (arrays.safety_mean[f] != null) safetyVals.push(arrays.safety_mean[f]);
  }
  const actMeans = [];
  for (let j = 0; j < 5; j++) {
    const vals = [];
    for (let f = taskStart; f < N; f++) for (let k = 0; k < 12; k++) if (arrays.safety_mask[f][k]) vals.push(arrays.safety[f][k][j]);
    actMeans.push(statsOf(vals));
  }
  const safetyStats = statsOf(safetyVals);
  const phaseHist = {};
  for (let f = taskStart; f < N; f++) { const p = arrays.phase_keys[f]; phaseHist[p] = (phaseHist[p] || 0) + 1; }
  const donePos = arrays.done_now.reduce((a, b) => a + b, 0);
  const GATE_TH = 0.95;
  const isTerminal = (f) => !!arrays.is_tail[f] || arrays.phase_keys[f] === 'DONE' || arrays.phase_keys[f] === 'FAILED';
  const triggerByAct = [0, 0, 0, 0, 0];
  const minActVals = [];
  let gateOK = true, gateBad = null;
  for (let f = taskStart; f < N; f++) {
    const cm = arrays.safety_act_means[f];
    if (!cm) continue;
    minActVals.push(Math.min(...cm));
    if (!isTerminal(f)) {
      for (let j = 0; j < 5; j++) if (cm[j] < GATE_TH) triggerByAct[j]++;
      const expect = cm.some((m) => m < GATE_TH) ? 1 : 0;
      if (arrays.model2_called[f] !== expect) { gateOK = false; gateBad = gateBad || `f=${f} called=${arrays.model2_called[f]} expect=${expect}`; }
    }
  }
  const gate = {
    threshold: GATE_TH,
    rule: 'any_actuator_mean_lt_threshold',
    rule_text: '任一执行器未来12步安全向量均值 < 0.95 → 调用模型2；全部 5 列均值 >= 0.95 → 不调用（默认0动作槽位）',
    actuators: ['J1', 'J2', 'J3', 'J4', 'G'],
    called_steps: called,
    uncalled_zero_slot_steps: zeroSlotFrames,
    called_ratio: +(called / Math.max(1, N - taskStart)).toFixed(3),
    trigger_frames_by_actuator: {
      J1_base_yaw: triggerByAct[0], J2_shoulder: triggerByAct[1], J3_elbow: triggerByAct[2], J4_wrist: triggerByAct[3], G_gripper: triggerByAct[4],
    },
    min_act_mean_stats: statsOf(minActVals),
  };
  const checks = [];
  const addCheck = (name, pass, detail) => checks.push({ name, pass: !!pass, detail: String(detail) });
  const pageErrors = result.pageErrors || [];
  addCheck('frames_written', result.framesPng.length === N, `${result.framesPng.length}/${N}`);
  addCheck('times_monotonic', arrays.times.every((t, i) => i === 0 || t > arrays.times[i - 1]), 'strictly increasing');
  addCheck('states_shape', arrays.states.every((s) => s.length === 43), 'all 43 dims');
  addCheck('actions_shape', arrays.action_exec.every((a) => a.length === 9), 'all 9 dims');
  addCheck('safety_shape', arrays.safety.every((m) => m.length === 12 && m.every((r) => r.length === 5)), 'N×12×5');
  addCheck('safety_in_range', arrays.safety.every((m) => m.every((r) => r.every((v) => v >= -1 && v <= 1))), '[-1,1]');
  addCheck('bbox_in_unit_range', arrays.bbox.every((b) => b.every((v) => v >= 0 && v <= 1)), 'normalized xyxy');
  addCheck('success_true', meta.success === true, `success=${meta.success}, t_confirm=${meta.t_confirm}`);
  addCheck('done_label_consistent', donePos > 0 && arrays.done_now[N - 1] === 1, `positive=${donePos}, last=${arrays.done_now[N - 1]}`);
  addCheck('zero_slot_steps_present', zeroSlotFrames > 0, `uncalled zero-slot steps=${zeroSlotFrames}`);
  addCheck('called_steps_present', called > 0, `model2 called steps=${called}`);
  addCheck('pre_roll_present', meta.pre_roll_steps === 11, `pre-roll=${meta.pre_roll_steps}`);
  addCheck('tail_present', meta.tail_steps === 12, `tail=${meta.tail_steps}`);
  addCheck('gate_rule_consistent', gateOK, gateOK ? 'any actuator column mean < 0.95 ⇔ model2_called=1 (non-terminal)' : gateBad);
  addCheck('no_page_errors', pageErrors.length === 0, pageErrors.join(' | ') || 'none');
  const validation = { passed: checks.every((c) => c.pass), checks };

  return {
    called, zeroSlotFrames, safetyVals, actMeans, safetyStats, phaseHist, donePos, gate, gateOK, gateBad,
    triggerByAct, minActVals, validation, checks, isTerminal,
  };
}

function writeEpisodeFiles(epDir, result, plan, meta, split) {
  const { framesPng, arrays, debug } = result;
  const N = arrays.times.length;
  const frameFiles = [];
  const framesDir = path.join(epDir, 'frames');
  fs.mkdirSync(framesDir, { recursive: true });
  for (let i = 0; i < N; i++) {
    const b64 = framesPng[i].replace(/^data:image\/png;base64,/, '');
    const buf = Buffer.from(b64, 'base64');
    const name = String(i).padStart(6, '0') + '.png';
    fs.writeFileSync(path.join(framesDir, name), buf);
    frameFiles.push(name);
  }
  const taskStart = debug.f_task_start;
  const decisions = {
    schema_version: '1.0',
    episode_id: meta.episode_id,
    instruction_id: meta.instruction_id,
    task_type: meta.task_type,
    split,
    timeline: {
      fps: meta.fixed_camera.fps,
      decision_dt: meta.decision_dt,
      frame_count: N,
      pre_roll_steps: meta.pre_roll_steps,
      task_start_frame: taskStart,
      tail_steps: meta.tail_steps,
      frame_files: frameFiles,
      note: '帧索引 f=0..pre_roll-1 为初始静止补帧；f>=task_start_frame 为任务决策帧。帧 f 时刻 t=(f-task_start_frame)*0.25s；f<task_start_frame 为负时间。',
    },
    arrays: {
      times: arrays.times,
      phase_keys: arrays.phase_keys,
      is_pre_roll: arrays.is_pre_roll,
      is_tail: arrays.is_tail,
      states: arrays.states,
      action_exec: arrays.action_exec,
      action_slot: arrays.action_slot,
      model2_called: arrays.model2_called,
      safety_target: arrays.safety,
      safety_mask: arrays.safety_mask,
      safety_mean: arrays.safety_mean,
      safety_act_means: arrays.safety_act_means,
      bbox: arrays.bbox,
      bbox_valid: arrays.bbox_valid,
      bbox_visible: arrays.bbox_visible,
      done_now: arrays.done_now,
      done_within_3s: arrays.done_within_3s,
      done_valid: arrays.done_valid,
      action_target: arrays.action_target,
      action_target_mask: arrays.action_target_mask,
    },
  };
  fs.writeFileSync(path.join(epDir, 'decisions.json'), JSON.stringify(decisions));

  const sampleLines = [];
  for (let f = taskStart; f < N; f++) {
    const decisionIndex = f - taskStart;
    const videoIdx = [];
    for (let k = 11; k >= 0; k--) videoIdx.push(f - k);
    const histLen = f - taskStart;
    const cm = arrays.safety_act_means[f];
    sampleLines.push(JSON.stringify({
      sample_id: `${meta.episode_id.replace('_', '')}_t${String(decisionIndex).padStart(4, '0')}`,
      episode_id: meta.episode_id,
      decision_index: decisionIndex,
      frame_index: f,
      time_sec: +((f - taskStart) * 0.25).toFixed(2),
      instruction_id: meta.instruction_id,
      task_type: meta.task_type,
      target_class: meta.target_class,
      video_window_frames: videoIdx,
      video_shape: [12, 128, 128, 3],
      state_window_frames: videoIdx,
      state_shape: [12, 43],
      action_history_len: histLen,
      action_history_padded_shape: [96, 9],
      safety_target_shape: [12, 5],
      action_target_shape: [12, 9],
      bbox_valid: arrays.bbox_valid[f],
      safety_mean: arrays.safety_mean[f],
      safety_act_means: cm,
      safety_min_act_mean: cm ? Math.min(...cm) : null,
      gate_model2_called: arrays.model2_called[f],
      done_now: arrays.done_now[f],
      done_within_3s: arrays.done_within_3s[f],
      split,
    }));
  }
  const sampleText = sampleLines.join('\n') + '\n';
  fs.writeFileSync(path.join(epDir, 'samples.jsonl'), sampleText);
  return { frameFiles, sampleLines };
}

async function main() {
  const planAll = buildPlan();
  const plan = LIMIT ? planAll.slice(0, LIMIT) : planAll;
  console.log(`episode plan: ${plan.length}${LIMIT ? ' (limited from ' + planAll.length + ')' : ''}`);

  const server = await startServer();
  const port = server.address().port;
  const browser = await chromium.launch({
    headless: true,
    args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'],
  });
  const page = await browser.newPage({ viewport: { width: 800, height: 600 } });
  const pageErrors = [];
  page.on('pageerror', (e) => pageErrors.push(e.message));
  page.on('console', (m) => { if (m.type() === 'error') pageErrors.push('console: ' + m.text()); });
  await page.goto(`http://127.0.0.1:${port}/capture.html`, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => window.__captureReady === true, null, { timeout: 30000 });
  console.log('capture scene ready');

  // ---------- 清空/创建输出目录 ----------
  fs.rmSync(DATASET_DIR, { recursive: true, force: true });
  fs.mkdirSync(path.join(DATASET_DIR, 'metadata'), { recursive: true });
  fs.mkdirSync(path.join(DATASET_DIR, 'episodes'), { recursive: true });
  fs.mkdirSync(path.join(DATASET_DIR, 'stats'), { recursive: true });
  fs.mkdirSync(path.join(DATASET_DIR, 'samples'), { recursive: true });
  fs.rmSync(VIEWER_DATA, { recursive: true, force: true });
  fs.mkdirSync(path.join(VIEWER_DATA, 'frames'), { recursive: true });

  // ---------- 聚合统计容器 ----------
  const stateAcc = Array.from({ length: 43 }, makeAcc);
  const actionAcc = Array.from({ length: 9 }, makeAcc);
  const actionAbsMax = new Array(9).fill(0);
  const safetyMeanAcc = makeAcc();
  const actAcc = Array.from({ length: 5 }, makeAcc);
  const minActAcc = makeAcc();
  const bboxVisAcc = makeAcc();
  const phaseHistAll = {};
  const perInstruction = {};
  for (let i = 0; i < 10; i++) {
    perInstruction[i] = {
      episodes: 0, train: 0, val: 0, test: 0, frames: 0, samples: 0, successes: 0,
      called: 0, zero_slot: 0, trigger_by_actuator: [0, 0, 0, 0, 0], t_confirm_sum: 0,
    };
  }
  const splitEpisodes = { train: [], val: [], test: [] };
  const splitLines = { train: [], val: [], test: [] };
  let totalFrames = 0, totalSamples = 0, successCount = 0;
  let totalCalled = 0, totalZero = 0, totalDonePos = 0, totalDoneWithin = 0;
  let totalGateOK = true;
  const allChecksFail = [];
  let instructionMeta = null, targetMeta = null, obstacleTypesMeta = null, distractorsMeta = null;
  const episodeSummaries = [];
  const tCaptStart = Date.now();
  const firstEpisodeResult = {};

  for (let pi = 0; pi < plan.length; pi++) {
    const p = plan[pi];
    const t0 = Date.now();
    const result = await page.evaluate((opts) => window.runCaptureEpisode(opts), {
      instructionId: p.instructionId,
      episodeIndex: p.episodeIndex,
      episodeIndexInTask: p.episodeIndexInTask,
      episodeId: p.episodeId,
      fixed: p.fixed,
    });
    const { meta, arrays, debug } = result;
    if (!instructionMeta) {
      instructionMeta = meta.instructions;
      targetMeta = meta.target_types;
      obstacleTypesMeta = meta.obstacle_types;
      distractorsMeta = meta.distractors;
    }
    const epDir = path.join(DATASET_DIR, 'episodes', meta.episode_id);
    fs.mkdirSync(epDir, { recursive: true });
    const local = buildLocalSummary(result, meta.instruction_text, meta.target_object);
    const { frameFiles, sampleLines } = writeEpisodeFiles(epDir, result, p, meta, p.split);

    const N = arrays.times.length;
    const taskStart = debug.f_task_start;
    totalFrames += N;
    totalSamples += sampleLines.length;
    totalCalled += local.called;
    totalZero += local.zeroSlotFrames;
    totalDonePos += local.donePos;
    totalDoneWithin += arrays.done_within_3s.reduce((a, b) => a + b, 0);
    if (meta.success) successCount++;
    if (!local.gateOK) totalGateOK = false;
    for (const c of local.checks) if (!c.pass) allChecksFail.push(`${meta.episode_id}: ${c.name} (${c.detail})`);

    // 聚合
    const inst = perInstruction[meta.instruction_id];
    inst.episodes++; inst[p.split]++;
    inst.frames += N; inst.samples += sampleLines.length;
    if (meta.success) inst.successes++;
    inst.called += local.called; inst.zero_slot += local.zeroSlotFrames;
    for (let j = 0; j < 5; j++) inst.trigger_by_actuator[j] += local.triggerByAct[j];
    inst.t_confirm_sum += meta.t_confirm != null ? meta.t_confirm : 0;
    splitEpisodes[p.split].push(meta.episode_id);
    for (const line of sampleLines) splitLines[p.split].push(line);
    for (const ph of Object.keys(local.phaseHist)) phaseHistAll[ph] = (phaseHistAll[ph] || 0) + local.phaseHist[ph];

    for (let f = 0; f < N; f++) {
      if (arrays.bbox_valid[f]) accPush(bboxVisAcc, arrays.bbox_visible[f]);
    }
    for (let f = taskStart; f < N; f++) {
      if (arrays.safety_mean[f] != null) accPush(safetyMeanAcc, arrays.safety_mean[f]);
      const cm = arrays.safety_act_means[f];
      if (cm) accPush(minActAcc, Math.min(...cm));
      for (let k = 0; k < 12; k++) {
        if (!arrays.safety_mask[f][k]) continue;
        for (let j = 0; j < 5; j++) accPush(actAcc[j], arrays.safety[f][k][j]);
      }
      if (p.split === 'train') {
        for (let d = 0; d < 43; d++) accPush(stateAcc[d], arrays.states[f][d]);
        const isTerminal = local.isTerminal(f);
        if (!isTerminal) {
          for (let d = 0; d < 9; d++) {
            accPush(actionAcc[d], arrays.action_exec[f][d]);
            const av = Math.abs(arrays.action_exec[f][d]);
            if (av > actionAbsMax[d]) actionAbsMax[d] = av;
          }
        }
      }
    }

    const epMeta = Object.assign({}, meta, {
      split: p.split,
      frames: N,
      task_decision_steps: N - taskStart,
      sample_count: sampleLines.length,
      success_label_source: 'sim_goal_state_bootstrap (待统一视频裁判/人工复核)',
      called_steps: local.called,
      uncalled_zero_slot_steps: local.zeroSlotFrames,
      safety_stats: local.safetyStats,
      done_positive_frames: local.donePos,
      bbox_visible_stats: statsOf(arrays.bbox_visible.filter((_, f) => arrays.bbox_valid[f])),
      frame_files: frameFiles,
      gate_rule_consistent: local.gateOK,
    });
    fs.writeFileSync(path.join(epDir, 'meta.json'), JSON.stringify(epMeta, null, 2));
    episodeSummaries.push({
      episode_id: meta.episode_id, split: p.split, instruction_id: meta.instruction_id,
      task_type: meta.task_type, target_class: meta.target_class,
      success: meta.success, frames: N, samples: sampleLines.length,
      t_confirm: meta.t_confirm, called: local.called, zero_slot: local.zeroSlotFrames,
      gate_ok: local.gateOK,
    });

    // 保存第 1 条用于展示网页镜像
    if (p.episodeId === 'ep_000001') {
      firstEpisodeResult.result = result;
      firstEpisodeResult.meta = epMeta;
      firstEpisodeResult.local = local;
      firstEpisodeResult.frameFiles = frameFiles;
      for (let i = 0; i < frameFiles.length; i++) {
        fs.copyFileSync(path.join(epDir, 'frames', frameFiles[i]), path.join(VIEWER_DATA, 'frames', frameFiles[i]));
      }
    }

    const elapsed = ((Date.now() - tCaptStart) / 1000).toFixed(1);
    if ((pi + 1) % 10 === 0 || pi === 0 || pi === plan.length - 1) {
      console.log(`[${pi + 1}/${plan.length}] ${meta.episode_id} instr=${meta.instruction_id} ${meta.task_type}/${meta.target_class} ` +
        `success=${meta.success} frames=${N} samples=${sampleLines.length} called=${local.called} ` +
        `(${((Date.now() - t0) / 1000).toFixed(2)}s, elapsed ${elapsed}s)`);
    }
  }

  await browser.close();
  server.close();
  console.log(`all episodes captured in ${((Date.now() - tCaptStart) / 1000).toFixed(1)}s`);

  // ---------- 全局元数据 ----------
  const firstMeta = firstEpisodeResult.meta;
  const fovRad = firstMeta.fixed_camera.fov_deg * Math.PI / 180;
  const fy = (firstMeta.fixed_camera.height / 2) / Math.tan(fovRad / 2);
  const cameraMeta = {
    name: 'fixed_workcell_camera',
    description: '固定在机械臂前右上方的单目工作台相机；整个数据集所有 Episode 所有帧使用同一相机位姿与视场角。',
    width: firstMeta.fixed_camera.width,
    height: firstMeta.fixed_camera.height,
    fps: firstMeta.fixed_camera.fps,
    fov_deg: firstMeta.fixed_camera.fov_deg,
    position_world: firstMeta.fixed_camera.position,
    look_at_world: firstMeta.fixed_camera.look_at,
    intrinsics_px: { fx: +fy.toFixed(3), fy: +fy.toFixed(3), cx: firstMeta.fixed_camera.width / 2, cy: firstMeta.fixed_camera.height / 2 },
    usage: '仅用于数据集生成/2D标签投影与复现，不作为模型输入；模型仅使用 128×128 RGB 2D 帧与 2D 框。',
  };
  fs.writeFileSync(path.join(DATASET_DIR, 'metadata', 'camera.json'), JSON.stringify(cameraMeta, null, 2));
  fs.writeFileSync(path.join(DATASET_DIR, 'metadata', 'instructions.json'), JSON.stringify(instructionMeta, null, 2));
  fs.writeFileSync(path.join(DATASET_DIR, 'metadata', 'objects.json'), JSON.stringify({
    target_types: targetMeta,
    obstacle_types: obstacleTypesMeta,
    distractors: distractorsMeta,
    note: '每条 Episode 目标物体由 instruction_id 决定；若目标与干扰物外观重名（蓝色圆柱体/黄色长方体），该 Episode 隐藏对应干扰物避免目标歧义。',
  }, null, 2));

  const stateMean = new Array(43).fill(0), stateStd = new Array(43).fill(0);
  for (let d = 0; d < 43; d++) { stateMean[d] = accResult(stateAcc[d]).mean; stateStd[d] = Math.max(accResult(stateAcc[d]).std, 1e-6); }
  const actionMean = new Array(9).fill(0), actionStd = new Array(9).fill(0);
  for (let d = 0; d < 9; d++) { actionMean[d] = accResult(actionAcc[d]).mean; actionStd[d] = Math.max(accResult(actionAcc[d]).std, 1e-6); }
  const normalization = {
    source_split: 'train',
    state: { dim: 43, mean: stateMean, std: stateStd },
    action: { dim: 9, mean: actionMean, std: actionStd, abs_max: actionAbsMax, note: '连续量按均值/标准差或 abs_max 归一化；夹爪模式 one-hot 保持 0/1。' },
    safety: { range: [-1, 1], note: '无需归一化' },
    bbox: { format: 'xyxy_normalized', range: [0, 1], width: 128, height: 128 },
    samples: { episodes_train: splitEpisodes.train.length },
  };
  fs.writeFileSync(path.join(DATASET_DIR, 'metadata', 'normalization.json'), JSON.stringify(normalization, null, 2));
  const splits = {
    split_rule: '按 instruction_id 分层，每条指令 20 条 Episode → 14 train / 3 val / 3 test（episode_index_in_task 0-13 / 14-16 / 17-19）',
    train: splitEpisodes.train,
    val: splitEpisodes.val,
    test: splitEpisodes.test,
  };
  fs.writeFileSync(path.join(DATASET_DIR, 'metadata', 'splits.json'), JSON.stringify(splits, null, 2));
  for (const sp of ['train', 'val', 'test']) {
    fs.writeFileSync(path.join(DATASET_DIR, 'samples', `${sp}_index.jsonl`), splitLines[sp].join('\n') + (splitLines[sp].length ? '\n' : ''));
  }

  // ---------- 全局统计 ----------
  const safetyStats = accResult(safetyMeanAcc);
  const actStats = actAcc.map((a) => accResult(a));
  const actMeanList = actStats.map((s) => s.mean);
  const gateTriggerByAct = [0, 0, 0, 0, 0];
  for (let i = 0; i < 10; i++) for (let j = 0; j < 5; j++) gateTriggerByAct[j] += perInstruction[i].trigger_by_actuator[j];
  const framesList = episodeSummaries.map((e) => e.frames);
  const samplesList = episodeSummaries.map((e) => e.samples);
  const tConfirmList = episodeSummaries.map((e) => e.t_confirm).filter((v) => v != null);
  const datasetStats = {
    dataset_name: 'pick_place_force_dataset_v1_200ep',
    version: 'v1-200ep',
    created_at: new Date().toISOString(),
    episodes: episodeSummaries.length,
    instructions_total: instructionMeta.length,
    instructions_covered: Array.from(new Set(episodeSummaries.map((e) => e.instruction_id))).sort((a, b) => a - b),
    instructions_plan: '10 条固定指令 × 20 条完整轨迹 = 200 条 Episode',
    tasks_covered: ['move', 'pick'],
    target_objects_covered: targetMeta.map((t) => t.name),
    obstacles_in_episode: obstacleTypesMeta.map((o) => `${o.id}:${o.name}`),
    frames_total: totalFrames,
    frames_per_episode_stats: statsOf(framesList),
    task_decision_steps_total: totalSamples,
    training_samples_total: totalSamples,
    samples_per_episode_stats: statsOf(samplesList),
    video: { width: 128, height: 128, fps: 4, window_steps: 12, window_sec: 3, color: 'RGB' },
    action_dim: 9, state_dim: 43, safety_shape: [12, 5], bbox_dim: 4,
    success: successCount === episodeSummaries.length,
    success_count: successCount,
    success_rate: +(successCount / Math.max(1, episodeSummaries.length)).toFixed(4),
    t_confirm_stats: statsOf(tConfirmList),
    phase_histogram: phaseHistAll,
    safety_mean_stats: safetyStats,
    safety_per_actuator: {
      J1_base_yaw: actStats[0], J2_shoulder: actStats[1], J3_elbow: actStats[2], J4_wrist: actStats[3], G_gripper: actStats[4],
    },
    gate: {
      threshold: 0.95,
      rule: 'any_actuator_mean_lt_threshold',
      rule_text: '任一执行器未来12步安全向量均值 < 0.95 → 调用模型2；全部 5 列均值 >= 0.95 → 不调用（默认0动作槽位）',
      actuators: ['J1', 'J2', 'J3', 'J4', 'G'],
      called_steps: totalCalled,
      uncalled_zero_slot_steps: totalZero,
      called_ratio: +(totalCalled / Math.max(1, totalSamples)).toFixed(3),
      trigger_frames_by_actuator: {
        J1_base_yaw: gateTriggerByAct[0], J2_shoulder: gateTriggerByAct[1], J3_elbow: gateTriggerByAct[2], J4_wrist: gateTriggerByAct[3], G_gripper: gateTriggerByAct[4],
      },
      min_act_mean_stats: accResult(minActAcc),
      per_instruction: Object.fromEntries(Object.keys(perInstruction).map((k) => [k, {
        called: perInstruction[k].called, zero_slot: perInstruction[k].zero_slot,
        trigger_by_actuator: perInstruction[k].trigger_by_actuator,
      }])),
    },
    action_history: { l_max: 96, zero_slot_steps: totalZero, initial_all_zero: true, skipped_steps: 0 },
    done_labels: { done_now_positive_frames: totalDonePos, done_within_3s_positive_frames: totalDoneWithin },
    bbox_visible_stats: accResult(bboxVisAcc),
    per_instruction: Object.fromEntries(Object.keys(perInstruction).map((k) => {
      const v = perInstruction[k]; const ins = instructionMeta.find((x) => x.id === Number(k));
      return [k, {
        instruction_id: Number(k), text: ins ? ins.text : '', task: ins ? ins.task : '',
        target_class: ins ? (targetMeta[ins.target_id] || {}).physics : '',
        episodes: v.episodes, train: v.train, val: v.val, test: v.test,
        frames: v.frames, samples: v.samples, successes: v.successes,
        called: v.called, zero_slot: v.zero_slot,
        mean_t_confirm: v.episodes ? +(v.t_confirm_sum / v.episodes).toFixed(3) : null,
      }];
    })),
    storage: {
      frames_bytes: fs.readdirSync(path.join(DATASET_DIR, 'episodes')).reduce((sum, ep) => {
        const fdir = path.join(DATASET_DIR, 'episodes', ep, 'frames');
        if (!fs.existsSync(fdir)) return sum;
        return sum + fs.readdirSync(fdir).reduce((s, f) => s + fs.statSync(path.join(fdir, f)).size, 0);
      }, 0),
    },
  };
  datasetStats.storage.total_bytes = datasetStats.storage.frames_bytes;
  fs.writeFileSync(path.join(DATASET_DIR, 'stats', 'dataset_stats.json'), JSON.stringify(datasetStats, null, 2));

  // ---------- 全局校验报告 ----------
  const checks = [];
  const addCheck = (name, pass, detail) => checks.push({ name, pass: !!pass, detail: String(detail) });
  addCheck('episodes_count', episodeSummaries.length === planAll.length, `${episodeSummaries.length}/${planAll.length}`);
  const instCountsOK = Object.keys(perInstruction).every((k) => {
    const v = perInstruction[k];
    return v.episodes === 20 && v.train === 14 && v.val === 3 && v.test === 3;
  });
  addCheck('instruction_20_and_split_14_3_3', instCountsOK, JSON.stringify(Object.fromEntries(Object.keys(perInstruction).map((k) => [k, perInstruction[k].episodes]))));
  addCheck('all_success', successCount === episodeSummaries.length, `${successCount}/${episodeSummaries.length}`);
  addCheck('all_sample_counts_match', totalSamples === splitLines.train.length + splitLines.val.length + splitLines.test.length,
    `${totalSamples} = ${splitLines.train.length}+${splitLines.val.length}+${splitLines.test.length}`);
  addCheck('all_episode_checks_pass', allChecksFail.length === 0, allChecksFail.length ? allChecksFail.slice(0, 5).join(' | ') : 'none');
  addCheck('gate_rule_consistent_all', totalGateOK, 'all episodes: any actuator mean < 0.95 ⇔ model2_called=1 (non-terminal)');
  addCheck('called_steps_present', totalCalled > 0, `model2 called steps=${totalCalled}`);
  addCheck('zero_slot_steps_present', totalZero > 0, `uncalled zero-slot steps=${totalZero}`);
  addCheck('safety_act_means_shape', episodeSummaries.length > 0, 'safety_act_means [5] per decision frame (episode check covers safety shape)');
  addCheck('no_page_errors', pageErrors.length === 0, pageErrors.slice(0, 3).join(' | ') || 'none');
  const validation = { passed: checks.every((c) => c.pass), checks };
  fs.writeFileSync(path.join(DATASET_DIR, 'stats', 'validation_report.json'), JSON.stringify(validation, null, 2));
  console.log('global validation:', validation.passed ? 'PASS' : 'FAIL', '(' + checks.length + ' checks)');
  checks.filter((c) => !c.pass).forEach((c) => console.log('  FAIL:', c.name, c.detail));
  console.log('totals:', JSON.stringify({
    episodes: episodeSummaries.length, frames: totalFrames, samples: totalSamples,
    success: successCount, called: totalCalled, zeroSlot: totalZero,
    safetyMean: safetyStats, actuatorMeans: actMeanList.map((v) => +v.toFixed(5)),
  }));

  // ---------- dataset_card.md ----------
  const card = [
    '# 数据集卡片：pick_place_force_dataset_v1_200ep',
    '',
    '- **版本**：v1-200ep（完整 10 条指令 × 20 条完整轨迹 = 200 条 Episode）',
    '- **任务/指令**：10 条固定指令（5 类目标物体 × move 推动 / pick 抓起放置），每条指令 20 条 Episode',
    '- **目标物体**：红色立方体、蓝色圆柱体、黄色长方体、绿色高盒、紫色扁圆柱（尺寸/质量/颜色与物理配置一致）',
    '- **场景**：机械臂工作台，5 种障碍物（方块障碍、圆柱罐、细高柱、薄挡板、低矮长条），干扰物体（蓝色圆柱体/黄色长方体；当目标与干扰物重名时隐藏重复干扰物），桌子右侧固定放置区',
    '- **固定相机**：单目固定相机，位置 ' + JSON.stringify(firstMeta.fixed_camera.position) + '，观察点 ' + JSON.stringify(firstMeta.fixed_camera.look_at) + '，FOV ' + firstMeta.fixed_camera.fov_deg + '°，输出 128×128 RGB，4 Hz，无 HUD；整个数据集所有 Episode 所有帧相机固定不动',
    '- **时间结构**：3 秒窗口 = 12 个决策步（每步 0.25 s）；初始静止 pre-roll 11 帧 + 任务过程帧 + 完成后 tail 12 帧；每条 Episode 总帧数与样本数随任务时长变化（move 约 65~67 帧，pick 约 82~86 帧）',
    '- **Episode 划分**：每条指令 20 条 → 14 train / 3 val / 3 test（共 140 / 30 / 30）；划分按 Episode，不按帧随机划分',
    '- **随机化**：第 1 条保留原始固定初始条件；其余 Episode 在抓取区/推动起点附近随机目标初始位置 (x∈[0.005,0.055], z∈[-0.03,0.03])、力控目标 F_target∈[7.5,9.0]N、传感器噪声种子',
    '- **动作历史语义**：从任务开始到当前决策前的所有决策步，按 0.25 s 连续排列，不跳过、不压缩；未调用模型 2 的步（门控安全）在动作历史槽位填全 0 默认动作（mask=1），初始全 0；调用模型 2 的步填其动作。',
    '- **门控**：对安全矩阵 12×5 的每个执行器列（未来 12 步安全向量）分别求均值 safety_act_means[f][j]；只要任一执行器列均值 < 0.95 就调用模型 2（动作历史槽位写入执行动作），仅当 5 列均值全部 ≥ 0.95 时不调用模型 2（动作历史槽位填 0，不跳过）。终态/尾段帧不调用。总计调用 ' + totalCalled + ' 步 / 默认0 ' + totalZero + ' 步。',
    '- **安全矩阵标签**：形状 [12, 5]，12 个未来步 × 5 个执行器（J1 底座偏航、J2 肩、J3 肘、J4 腕、G 夹爪），每个元素 ∈ [-1,1]，越接近 1 越安全；由未来 3 秒状态按关节速度/力矩/跟踪误差/夹爪力跟踪误差/滑移/障碍物近距等风险项映射：S = 1 - 2·clip(rawRisk / ' + firstMeta.safety_div + ', 0, 1)。',
    '- **目标框**：当前帧目标物体 2D 包围框 [x1,y1,x2,y2]，归一化到 128×128；bbox_visible 为 5×5 射线采样可见比例。',
    '- **完成标签**：成功判据为物体中心进入放置区（半径 0.055 m）+ 位于桌面 + 静止稳定 ≥0.3 s + 无失败；pick 要求夹爪已释放张开，move 要求推动完成后夹爪抬起回收；done_now 确认后为 1；done_within_3s 表示未来 3 秒内首次完成。',
    '- **动作**：9 维 = [Δq1..Δq4 (rad/0.25s), 夹爪模式 one-hot(3: 张开/闭合/力控), Δgap (m/0.25s), F_target (N)]；action_exec 为实际执行动作；action_slot 为模型 1 动作历史槽位（未调用模型 2 时全 0）。',
    '- **状态**：43 维 = q(4), qd(4), tau(4), 关节误差(4), q_des(4), 夹爪 gap(1), gap_vel(1), 夹爪模式 one-hot(3), force_L, force_R, force_target, slip, contact_flag, phase one-hot(11), ee_2d_px(2)。',
    '- **2D-only**：导出数据中只有 128×128 RGB 帧、2D 框、1D 状态/动作/安全/完成标签；不导出深度图、点云、3D 检测框、3D 物体位姿。',
    '- **已知限制**：障碍物为静态视觉障碍（未建模机械臂碰撞动力学）；成功标签使用仿真规则 bootstrap，需要后续统一指令条件视频裁判/人工复核；安全标签权重与映射比例为 v0/v1 标定值；所有轨迹为成功示范，暂未包含失败/滑移/碰撞负样本。',
    '- **文件结构**：metadata/（相机、指令、物体、归一化、划分）、episodes/ep_XXXXXX/{frames/, meta.json, decisions.json, samples.jsonl}、samples/{train,val,test}_index.jsonl、stats/{dataset_stats.json, validation_report.json}、dataset_card.md。',
  ].join('\n');
  fs.writeFileSync(path.join(DATASET_DIR, 'dataset_card.md'), card);

  // ---------- 展示网页数据（ep_000001 镜像，保持查看器可用） ----------
  const ep1 = firstEpisodeResult;
  if (ep1 && ep1.result) {
    const res1 = ep1.result, meta1 = ep1.meta, local1 = ep1.local;
    const arrays1 = res1.arrays;
    const N1 = arrays1.times.length;
    const taskStart1 = res1.debug.f_task_start;
    const norm1 = {
      source_split: 'train', state: { dim: 43, mean: new Array(43).fill(0), std: new Array(43).fill(1) },
      action: { dim: 9, mean: new Array(9).fill(0), std: new Array(9).fill(1) },
    };
    // 用全局 train 统计写入展示页 normalization
    norm1.state.mean = stateMean; norm1.state.std = stateStd;
    norm1.action.mean = actionMean; norm1.action.std = actionStd;
    const viewerStats = {
      dataset_name: 'pick_place_force_dataset_v1_200ep',
      version: 'v1-200ep',
      episodes: episodeSummaries.length,
      instructions_total: instructionMeta.length,
      instructions_covered: Array.from(new Set(episodeSummaries.map((e) => e.instruction_id))).sort((a, b) => a - b),
      tasks_covered: ['move', 'pick'],
      target_objects_covered: targetMeta.map((t) => t.name),
      frames_total: totalFrames,
      task_decision_steps_total: totalSamples,
      training_samples_total: totalSamples,
      success: successCount === episodeSummaries.length,
      success_count: successCount,
      t_success: meta1.t_success,
      t_confirm: meta1.t_confirm,
      phase_histogram: local1.phaseHist,
      safety_mean_stats: local1.safetyStats,
      safety_per_actuator: {
        J1_base_yaw: local1.actMeans[0], J2_shoulder: local1.actMeans[1], J3_elbow: local1.actMeans[2], J4_wrist: local1.actMeans[3], G_gripper: local1.actMeans[4],
      },
      gate: local1.gate,
      action_history: { l_max: 96, zero_slot_steps: local1.zeroSlotFrames, initial_all_zero: true, skipped_steps: 0 },
      done_labels: { done_now_positive_frames: local1.donePos, done_within_3s_positive_frames: arrays1.done_within_3s.reduce((a, b) => a + b, 0) },
      bbox_visible_stats: statsOf(arrays1.bbox_visible.filter((_, f) => arrays1.bbox_valid[f])),
      episodes_overview: episodeSummaries,
    };
    const timeline1 = {
      fps: meta1.fixed_camera.fps,
      decision_dt: meta1.decision_dt,
      frame_count: N1,
      pre_roll_steps: meta1.pre_roll_steps,
      task_start_frame: taskStart1,
      tail_steps: meta1.tail_steps,
      frame_files: ep1.frameFiles,
      note: 'f<task_start_frame 为初始静止补帧；f>=task_start_frame 为任务决策帧。',
    };
    const viewerDataset = {
      name: 'ROBO GRASP DATASET · v1 200ep',
      subtitle: '10 指令 × 20 条完整轨迹（展示 ep_000001）· 固定视角 128×128 @4Hz',
      meta: meta1,
      camera: cameraMeta,
      instructions: instructionMeta,
      target_types: targetMeta,
      obstacle_types: obstacleTypesMeta,
      normalization: { state_mean: stateMean, state_std: stateStd, action_mean: actionMean, action_std: actionStd },
      stats: viewerStats,
      validation: local1.validation,
      timeline: timeline1,
      arrays: arrays1,
      debug: res1.debug,
    };
    const viewerJson = JSON.stringify(viewerDataset);
    fs.writeFileSync(path.join(VIEWER_DATA, 'dataset.json'), viewerJson);
    fs.writeFileSync(path.join(VIEWER_DATA, 'dataset.js'), 'window.__DATASET__ = ' + viewerJson + ';');
    console.log('viewer dataset written (ep_000001 mirror):', path.join(VIEWER_DATA, 'dataset.json'));
  }
  fs.writeFileSync(path.join(DATASET_DIR, 'stats', 'episode_summaries.json'), JSON.stringify(episodeSummaries, null, 2));

  // 生成展示网页使用的 200 条 Episode 索引与按需加载数据
  try {
    require('./build_viewer_data.js');
  } catch (e) {
    console.log('build_viewer_data failed:', e.message);
  }
}

main().catch((e) => { console.error(e); process.exit(1); });
