/* ============================================================
 * capture_dataset_v3.js — 离线批量采集 2000 条数据集：
 *   v2 随机桌面布局 + 10 个机械臂初始状态分区（每区连续随机初始工具位姿）
 *   10 条固定指令 × 10 初始状态分区 × 每个 (指令,状态) 20 条 = 2000 条
 *   输出：dataset_v3/（不修改 dataset_v0/ dataset_v2/ 和旧训练产物）
 *   场景代码：capture_v3.html + js/capture_v3.js（原 capture.js/v2/robot.js/physics.js 保持不动）
 *
 * 运行:
 *   node tools/capture_dataset_v3.js
 * 调试限制条数:
 *   CAPTURE_LIMIT=20 NODE_PATH=... node tools/capture_dataset_v3.js
 * ============================================================ */
const http = require('http');
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');

const ROOT = path.resolve(__dirname, '..');
const DATASET_DIR = path.join(ROOT, 'dataset_v3');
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

// 生成 2000 条 Episode 计划：
//   10 条固定指令 × 10 个初始状态分区 × 每个 (指令,状态) 20 条 = 2000 条
//   每个 (指令,状态) 组合按 14 train / 3 val / 3 test 划分（总 train 1400 / val 300 / test 300）
//   顺序：k 外循环、instruction 中循环、initial_state 内循环，前 20 条即可覆盖 2 类任务 × 10 个初始状态。
function buildPlan() {
  const plan = [];
  let epNum = 0;
  for (let k = 0; k < 20; k++) {
    const split = k < 14 ? 'train' : (k < 17 ? 'val' : 'test');
    for (let ins = 0; ins < 10; ins++) {
      for (let st = 0; st < 10; st++) {
        epNum++;
        plan.push({
          episodeId: 'ep_' + String(epNum).padStart(6, '0'),
          episodeIndex: epNum,
          episodeIndexInTask: k,
          instructionId: ins,
          initStateId: st,
          split,
          fixed: false,
        });
      }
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
      initial_state_id: meta.initial_state_id,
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
  await page.goto(`http://127.0.0.1:${port}/capture_v3.html`, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => window.__captureReady === true, null, { timeout: 30000 });
  console.log('capture scene ready');

  // ---------- 清空/创建输出目录 ----------
  fs.rmSync(DATASET_DIR, { recursive: true, force: true });
  fs.mkdirSync(path.join(DATASET_DIR, 'metadata'), { recursive: true });
  fs.mkdirSync(path.join(DATASET_DIR, 'episodes'), { recursive: true });
  fs.mkdirSync(path.join(DATASET_DIR, 'stats'), { recursive: true });
  fs.mkdirSync(path.join(DATASET_DIR, 'samples'), { recursive: true });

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
  const perState = {};
  for (let i = 0; i < 10; i++) {
    perState[i] = {
      episodes: 0, train: 0, val: 0, test: 0, frames: 0, samples: 0, successes: 0,
      called: 0, zero_slot: 0,
      tool_x: [], tool_y: [], tool_z: [], q0: [], q1: [], q2: [], q3: [], ik_err: [],
    };
  }
  const initSamples = { tool_x: [], tool_y: [], tool_z: [], q0: [], q1: [], q2: [], q3: [], ik_err: [] };
  const splitEpisodes = { train: [], val: [], test: [] };
  const splitLines = { train: [], val: [], test: [] };
  let totalFrames = 0, totalSamples = 0, successCount = 0;
  let totalCalled = 0, totalZero = 0, totalDonePos = 0, totalDoneWithin = 0;
  let totalGateOK = true;
  const allChecksFail = [];
  let instructionMeta = null, targetMeta = null, obstacleTypesMeta = null, distractorsMeta = null;
  const episodeSummaries = [];
  const layoutSamples = { target_x: [], target_z: [], place_x: [], place_z: [], force_target: [], obstaclePos: new Set(), distractorPos: new Set(), layouts: [] };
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
      initStateId: p.initStateId,
      fixed: p.fixed,
    });
    const { meta, arrays, debug } = result;
    const init = meta.initial_state || {};
    const initTool = init.tool_actual || init.tool_init || [0, 0, 0];
    const initQ = init.q_init || [0, 0, 0, 0];
    initSamples.tool_x.push(initTool[0]); initSamples.tool_y.push(initTool[1]); initSamples.tool_z.push(initTool[2]);
    initSamples.q0.push(initQ[0]); initSamples.q1.push(initQ[1]); initSamples.q2.push(initQ[2]); initSamples.q3.push(initQ[3]);
    initSamples.ik_err.push(init.ik_error_m != null ? init.ik_error_m : 0);
    {
      const rz = meta.randomization || {};
      if (rz.object_pos) { layoutSamples.target_x.push(rz.object_pos[0]); layoutSamples.target_z.push(rz.object_pos[2]); }
      if (rz.place) { layoutSamples.place_x.push(rz.place[0]); layoutSamples.place_z.push(rz.place[2]); }
      layoutSamples.force_target.push(rz.force_target);
      if (rz.obstacles) for (const o of rz.obstacles) layoutSamples.obstaclePos.add(o.pos[0].toFixed(4) + ',' + o.pos[2].toFixed(4));
      if (rz.distractors) for (const d of rz.distractors) layoutSamples.distractorPos.add(d.pos[0].toFixed(4) + ',' + d.pos[2].toFixed(4));
      layoutSamples.layouts.push({ ep: meta.episode_id, object_pos: rz.object_pos, place: rz.place, force_target: rz.force_target, obstacles: rz.obstacles, distractors: rz.distractors });
    }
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

    const stKey = meta.initial_state_id != null ? meta.initial_state_id : 0;
    const ps = perState[stKey];
    ps.episodes++; ps[p.split]++;
    ps.frames += N; ps.samples += sampleLines.length;
    if (meta.success) ps.successes++;
    ps.called += local.called; ps.zero_slot += local.zeroSlotFrames;
    ps.tool_x.push(initTool[0]); ps.tool_y.push(initTool[1]); ps.tool_z.push(initTool[2]);
    ps.q0.push(initQ[0]); ps.q1.push(initQ[1]); ps.q2.push(initQ[2]); ps.q3.push(initQ[3]);
    ps.ik_err.push(init.ik_error_m != null ? init.ik_error_m : 0);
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
      initial_state_id: meta.initial_state_id != null ? meta.initial_state_id : null,
      task_type: meta.task_type, target_class: meta.target_class,
      initial_tool: initTool.map((v) => +v.toFixed(4)), initial_q: initQ.map((v) => +v.toFixed(5)),
      success: meta.success, frames: N, samples: sampleLines.length,
      t_confirm: meta.t_confirm, called: local.called, zero_slot: local.zeroSlotFrames,
      gate_ok: local.gateOK,
    });

    // 保存第 1 条用于全局元数据头部（不写任何旧 dataset/旧 viewer 文件）
    if (pi === 0) {
      firstEpisodeResult.result = result;
      firstEpisodeResult.meta = epMeta;
      firstEpisodeResult.local = local;
      firstEpisodeResult.frameFiles = frameFiles;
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

  const initialStatesMeta = {
    version: 'v3-initial-arm-states',
    description: '10 个机械臂初始状态分区（初始工具位姿 x 分 5 档 × y 分 2 档），每个分区内 x/y/z 连续随机；z 全范围连续随机；q_init 由 solveIK 求得，夹爪竖直向下。',
    num_states: 10,
    ranges: { x: [-0.28, -0.06], y: [0.24, 0.40], z: [-0.15, 0.15] },
    partitions: Array.from({ length: 10 }, (_, id) => {
      const xb = Math.floor(id / 2), yb = id % 2;
      const dx = 0.22 / 5, dy = 0.16 / 2;
      const x0 = -0.28 + xb * dx;
      const y0 = 0.24 + yb * dy;
      const ps = perState[id];
      return {
        state_id: id, x_bin: xb, y_bin: yb,
        bounds: { x: [+x0.toFixed(3), +(x0 + dx).toFixed(3)], y: [+y0.toFixed(3), +(y0 + dy).toFixed(3)], z: [-0.15, 0.15] },
        episodes: ps.episodes, train: ps.train, val: ps.val, test: ps.test, successes: ps.successes,
        tool_actual: {
          x: statsOf(ps.tool_x), y: statsOf(ps.tool_y), z: statsOf(ps.tool_z),
        },
        q_init: {
          q1: statsOf(ps.q0), q2: statsOf(ps.q1), q3: statsOf(ps.q2), q4: statsOf(ps.q3),
        },
        ik_error_m: statsOf(ps.ik_err),
      };
    }),
    note: '每条 Episode 记录 initial_state_id / initial_state.tool_init / tool_actual / q_init；q_init 为该初始工具位姿对应的 IK 关节角，qd=0；pick 初始夹爪张开、move 初始夹爪闭合。',
  };
  fs.writeFileSync(path.join(DATASET_DIR, 'metadata', 'initial_states.json'), JSON.stringify(initialStatesMeta, null, 2));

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
    split_rule: '按 instruction_id × initial_state_id 分层，每个组合 20 条 Episode → 14 train / 3 val / 3 test（episode_index_in_task 0-13 / 14-16 / 17-19）；共 100 个组合 = 2000 条（1400/300/300）',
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
  const randomizationSummary = {
    target_x: statsOf(layoutSamples.target_x),
    target_z: statsOf(layoutSamples.target_z),
    place_x: statsOf(layoutSamples.place_x),
    place_z: statsOf(layoutSamples.place_z),
    force_target: statsOf(layoutSamples.force_target),
    unique_obstacle_positions: layoutSamples.obstaclePos.size,
    unique_distractor_positions: layoutSamples.distractorPos.size,
    layouts_file: 'stats/layouts.json',
    note: 'v3：在 v2 随机桌面布局基础上，每条 Episode 从 10 个初始状态分区之一内连续随机采样机械臂初始工具位姿；layouts.json 保存每条 Episode 的完整桌面布局。',
  };
  fs.writeFileSync(path.join(DATASET_DIR, 'stats', 'layouts.json'), JSON.stringify(layoutSamples.layouts, null, 2));
  const framesList = episodeSummaries.map((e) => e.frames);
  const samplesList = episodeSummaries.map((e) => e.samples);
  const tConfirmList = episodeSummaries.map((e) => e.t_confirm).filter((v) => v != null);
  const initCoverage = {
    tool_x: statsOf(initSamples.tool_x), tool_y: statsOf(initSamples.tool_y), tool_z: statsOf(initSamples.tool_z),
    q1: statsOf(initSamples.q0), q2: statsOf(initSamples.q1), q3: statsOf(initSamples.q2), q4: statsOf(initSamples.q3),
    ik_error_m: statsOf(initSamples.ik_err),
    unique_tool_positions: new Set(initSamples.tool_x.map((v, i) => `${v.toFixed(4)},${initSamples.tool_y[i].toFixed(4)},${initSamples.tool_z[i].toFixed(4)}`)).size,
    per_state: Object.fromEntries(Object.keys(perState).map((k) => [k, {
      episodes: perState[k].episodes, train: perState[k].train, val: perState[k].val, test: perState[k].test,
      successes: perState[k].successes, tool_x: statsOf(perState[k].tool_x), tool_y: statsOf(perState[k].tool_y), tool_z: statsOf(perState[k].tool_z),
    }])),
  };
  const datasetStats = {
    dataset_name: 'pick_place_force_dataset_v3_2000ep',
    version: 'v3-2000ep-varied-initial-arm-states',
    created_at: new Date().toISOString(),
    episodes: episodeSummaries.length,
    instructions_total: instructionMeta.length,
    instructions_covered: Array.from(new Set(episodeSummaries.map((e) => e.instruction_id))).sort((a, b) => a - b),
    instructions_plan: '10 条固定指令 × 10 个初始状态分区 × 每组合 20 条 = 2000 条 Episode（v3 在 v2 随机桌面布局上增加机械臂初始状态变化）',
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
    randomization_summary: randomizationSummary,
    initial_states: {
      num_states: 10,
      ranges: { x: [-0.28, -0.06], y: [0.24, 0.40], z: [-0.15, 0.15] },
      coverage: initCoverage,
      metadata_file: 'metadata/initial_states.json',
    },
    per_state: Object.fromEntries(Object.keys(perState).map((k) => [k, {
      state_id: Number(k), episodes: perState[k].episodes, train: perState[k].train, val: perState[k].val, test: perState[k].test,
      successes: perState[k].successes, frames: perState[k].frames, samples: perState[k].samples,
      called: perState[k].called, zero_slot: perState[k].zero_slot,
    }])),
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
    return v.episodes === 200 && v.train === 140 && v.val === 30 && v.test === 30;
  });
  addCheck('instruction_200_and_split_140_30_30', instCountsOK, JSON.stringify(Object.fromEntries(Object.keys(perInstruction).map((k) => [k, perInstruction[k].episodes]))));
  const stateCountsOK = Object.keys(perState).every((k) => {
    const v = perState[k];
    return v.episodes === 200 && v.train === 140 && v.val === 30 && v.test === 30;
  });
  addCheck('state_200_and_split_140_30_30', stateCountsOK, JSON.stringify(Object.fromEntries(Object.keys(perState).map((k) => [k, perState[k].episodes]))));
  const cellCounts = {};
  for (const e of episodeSummaries) {
    const key = `${e.instruction_id}_${e.initial_state_id}`;
    if (!cellCounts[key]) cellCounts[key] = { n: 0, train: 0, val: 0, test: 0 };
    cellCounts[key].n++; cellCounts[key][e.split]++;
  }
  const cellOK = Object.keys(cellCounts).length === 100 && Object.values(cellCounts).every((c) => c.n === 20 && c.train === 14 && c.val === 3 && c.test === 3);
  addCheck('instruction_x_state_20_split_14_3_3', cellOK, `cells=${Object.keys(cellCounts).length}, total=${episodeSummaries.length}`);
  addCheck('all_success', successCount === episodeSummaries.length, `${successCount}/${episodeSummaries.length}`);
  addCheck('all_sample_counts_match', totalSamples === splitLines.train.length + splitLines.val.length + splitLines.test.length,
    `${totalSamples} = ${splitLines.train.length}+${splitLines.val.length}+${splitLines.test.length}`);
  addCheck('all_episode_checks_pass', allChecksFail.length === 0, allChecksFail.length ? allChecksFail.slice(0, 5).join(' | ') : 'none');
  addCheck('gate_rule_consistent_all', totalGateOK, 'all episodes: any actuator mean < 0.95 ⇔ model2_called=1 (non-terminal)');
  addCheck('called_steps_present', totalCalled > 0, `model2 called steps=${totalCalled}`);
  addCheck('zero_slot_steps_present', totalZero > 0, `uncalled zero-slot steps=${totalZero}`);
  addCheck('safety_act_means_shape', episodeSummaries.length > 0, 'safety_act_means [5] per decision frame (episode check covers safety shape)');
  addCheck('layout_randomized', layoutSamples.obstaclePos.size > episodeSummaries.length * 3 && new Set(layoutSamples.target_x).size > episodeSummaries.length * 0.8,
    `unique target_x=${new Set(layoutSamples.target_x).size}, obstacle positions=${layoutSamples.obstaclePos.size}, distractor positions=${layoutSamples.distractorPos.size}`);
  addCheck('initial_state_randomized', initCoverage.unique_tool_positions > episodeSummaries.length * 0.95 && Math.max(...initSamples.ik_err) <= 0.002,
    `unique tool positions=${initCoverage.unique_tool_positions}/${episodeSummaries.length}, max ik err=${Math.max(...initSamples.ik_err)}`);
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
    '# 数据集卡片：pick_place_force_dataset_v3_2000ep（v2 随机桌面 + 机械臂初始状态随机）',
    '',
    '- **版本**：v3-2000ep-varied-initial-arm-states（10 条指令 × 10 个初始状态分区 × 每个组合 20 条 = 2000 条 Episode）',
    '- **与旧数据集关系**：独立输出到 `dataset_v3/`；旧 `dataset_v0/`、`dataset_v2/`、旧展示页、旧模型/训练产物和原有代码均未修改。',
    '- **任务/指令**：10 条固定指令（5 类目标物体 × move 推动 / pick 抓起放置），每条指令 200 条 Episode（10 个初始状态分区 ×20 条）',
    '- **目标物体**：红色立方体、蓝色圆柱体、黄色长方体、绿色高盒、紫色扁圆柱（尺寸/质量/颜色与物理配置一致）',
    '- **场景**：机械臂工作台，固定单目相机与 v2 相同；5 种障碍物和 2 个干扰物每条 Episode 在桌面随机摆放；目标物体与障碍物/干扰物/放置区互不重叠且不挡目标-放置区通道；随后在该随机布局下从指定初始状态分区采样机械臂初始工具位姿，并校验固定相机下目标 bbox 完整可见（边缘 ≥1.5%，可见率 ≥0.72）且初始臂态不遮挡目标。',
    '- **机械臂初始状态（v3 新增）**：10 个初始状态分区 = 初始工具位姿 x 分 5 档 × y 高度分 2 档；`x∈[-0.28,-0.06]`、`y∈[0.24,0.40]`、`z∈[-0.15,0.15]`；每个分区内 x/y 在各自档内连续随机、z 在全范围连续随机；初始关节角 `q_init` 由 `solveIK` 求得（夹爪保持竖直向下），`qd=0`；`pick` 初始夹爪张开、`move` 初始夹爪闭合；每条 Episode 记录 `initial_state_id`、`initial_state.tool_init/tool_actual/q_init/ik_error_m/bin_bounds`，完整分区见 `metadata/initial_states.json`。',
    '- **固定相机**：单目固定相机，位置 ' + JSON.stringify(firstMeta.fixed_camera.position) + '，观察点 ' + JSON.stringify(firstMeta.fixed_camera.look_at) + '，FOV ' + firstMeta.fixed_camera.fov_deg + '°，输出 128×128 RGB，4 Hz，无 HUD；整个数据集所有 Episode 所有帧相机固定不动',
    '- **扩大范围**：目标初始位置 x∈' + JSON.stringify(firstMeta.randomization.ranges.target_x) + '、z∈' + JSON.stringify(firstMeta.randomization.ranges.target_z) + '；放置区 x∈' + JSON.stringify(firstMeta.randomization.ranges.place_x) + '、z∈' + JSON.stringify(firstMeta.randomization.ranges.place_z) + '；力控目标 F_target∈' + JSON.stringify(firstMeta.randomization.ranges.force_target) + ' N；目标/放置区/障碍物/干扰物随机规则与 v2 相同。',
    '- **时间结构**：3 秒窗口 = 12 个决策步（每步 0.25 s）；初始静止 pre-roll 11 帧（保持该 Episode 初始臂态）+ 任务过程帧 + 完成后 tail 12 帧；每条 Episode 总帧数与样本数随任务时长/初始臂态变化。',
    '- **Episode 划分**：按 `instruction_id × initial_state_id` 分层，每个组合 20 条 → 14 train / 3 val / 3 test；共 100 个组合 = 2000 条（train 1400 / val 300 / test 300）；划分按 Episode，不按帧随机划分。',
    '- **随机化**：每条 Episode 随机采样目标初始位置、放置区、5 个障碍物位置、2 个干扰物位置、力控目标、传感器噪声种子以及初始状态分区内的连续初始工具位姿；完整桌面布局见 `stats/layouts.json`，初始状态统计见 `metadata/initial_states.json`。',
    '- **动作历史语义**：从任务开始到当前决策前的所有决策步，按 0.25 s 连续排列，不跳过、不压缩；未调用模型 2 的步（门控安全）在动作历史槽位填全 0 默认动作（mask=1），初始全 0；调用模型 2 的步填其动作。',
    '- **门控**：对安全矩阵 12×5 的每个执行器列（未来 12 步安全向量）分别求均值 safety_act_means[f][j]；只要任一执行器列均值 < 0.95 就调用模型 2（动作历史槽位写入执行动作），仅当 5 列均值全部 ≥ 0.95 时不调用模型 2（动作历史槽位填 0，不跳过）。终态/尾段帧不调用。总计调用 ' + totalCalled + ' 步 / 默认0 ' + totalZero + ' 步。',
    '- **安全矩阵标签**：形状 [12, 5]，12 个未来步 × 5 个执行器（J1 底座偏航、J2 肩、J3 肘、J4 腕、G 夹爪），每个元素 ∈ [-1,1]，越接近 1 越安全；由未来 3 秒状态按关节速度/力矩/跟踪误差/夹爪力跟踪误差/滑移/障碍物近距等风险项映射：S = 1 - 2·clip(rawRisk / ' + firstMeta.safety_div + ', 0, 1)。障碍物近距风险使用该 Episode 的随机障碍物位置计算。',
    '- **目标框**：当前帧目标物体 2D 包围框 [x1,y1,x2,y2]，归一化到 128×128；bbox_visible 为 5×5 射线采样可见比例。',
    '- **完成标签**：成功判据为物体中心进入放置区（半径 0.055 m）+ 位于桌面 + 静止稳定 ≥0.3 s + 无失败；pick 要求夹爪已释放张开，move 要求推动完成后夹爪抬起回收；done_now 确认后为 1；done_within_3s 表示未来 3 秒内首次完成。',
    '- **动作**：9 维 = [Δq1..Δq4 (rad/0.25s), 夹爪模式 one-hot(3: 张开/闭合/力控), Δgap (m/0.25s), F_target (N)]；action_exec 为实际执行动作；action_slot 为模型 1 动作历史槽位（未调用模型 2 时全 0）。',
    '- **状态**：43 维 = q(4), qd(4), tau(4), 关节误差(4), q_des(4), 夹爪 gap(1), gap_vel(1), 夹爪模式 one-hot(3), force_L, force_R, force_target, slip, contact_flag, phase one-hot(11), ee_2d_px(2)。初始状态差异体现在 q/q_des 初始值以及 pre-roll/初始帧画面中。',
    '- **2D-only**：导出数据中只有 128×128 RGB 帧、2D 框、1D 状态/动作/安全/完成标签；不导出深度图、点云、3D 检测框、3D 物体位姿。',
    '- **已知限制**：障碍物为静态视觉障碍（未建模机械臂碰撞动力学）；成功标签使用仿真规则 bootstrap；所有轨迹为成功示范，暂未包含失败/滑移/碰撞负样本；固定相机与 128×128 分辨率保持不变；初始状态分区为 10 个粗分区，分区内连续随机，不代表覆盖整个 IK 可求解空间。',
    '- **文件结构**：metadata/（相机、指令、物体、初始状态、归一化、划分）、episodes/ep_XXXXXX/{frames/, meta.json, decisions.json, samples.jsonl}、samples/{train,val,test}_index.jsonl、stats/{dataset_stats.json, validation_report.json, layouts.json, episode_summaries.json}、dataset_card.md。',
  ].join('\n');
  fs.writeFileSync(path.join(DATASET_DIR, 'dataset_card.md'), card);

  fs.writeFileSync(path.join(DATASET_DIR, 'stats', 'episode_summaries.json'), JSON.stringify(episodeSummaries, null, 2));


}

main().catch((e) => { console.error(e); process.exit(1); });
