/* ============================================================
 * capture_v8_extra_dataset.js — 向 dataset_v8 追加 500 条 Episode（ep_000501–ep_001000）
 *   已有 ep_000001–ep_000500 保留不动；本脚本只生成新增的 10 条指令 × 10 初始状态分区 × 5 条 = 500 条
 *   追加后总计 1000 条；随后用 tools/reassign_splits_v8.js 重新划分为 800 train / 100 val / 100 test（80%/10%/10%）
 *   每帧保存 cam0 一张 128×128 PNG（相机位置/高度固定，始终俯视桌面中心，绕竖直轴随底座偏航同步旋转）
 *   初始状态与目标/放置位置按全桌面可达范围随机分布
 *   输出：dataset_v8/episodes/ep_000501..ep_001000（不修改旧数据集 dataset_v0–v7）
 *   场景代码：capture_v8.html + js/capture_v8.js
 *
 * 运行:
 *   node tools/capture_v8_extra_dataset.js
 * 调试限制条数:
 *   CAPTURE_LIMIT=20 NODE_PATH=... node tools/capture_v8_extra_dataset.js
 * ============================================================ */
const http = require('http');
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');

const ROOT = path.resolve(__dirname, '..');
const DATASET_DIR = path.join(ROOT, 'dataset_v8');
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

// 生成新增 500 条 Episode 计划（ep_000501–ep_001000）：
//   10 条固定指令 × 10 个初始状态分区 × 每个 (指令,状态) 5 条 = 500 条（k = 5..9）
//   追加后每个 (instruction, state) 单元共有 10 条（原有 5 条 + 新增 5 条）；
//   重新划分后：val 单元 state_id == instruction_id（10 单元 × 10 = 100）
//               test 单元 state_id == (instruction_id + 5) % 10（10 单元 × 10 = 100）
//               其余 80 单元 × 10 = 800 为 train（80% train / 10% val / 10% test）
//   顺序：k 外循环、instruction 中循环、initial_state 内循环。
function buildPlan() {
  const plan = [];
  for (let k = 5; k < 10; k++) {
    for (let ins = 0; ins < 10; ins++) {
      for (let st = 0; st < 10; st++) {
        const epNum = k * 100 + ins * 10 + st + 1;
        const split = (st === ins) ? 'val' : (st === (ins + 5) % 10 ? 'test' : 'train');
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
  const frameFilesCam0 = [];
  const framesDirCam0 = path.join(epDir, 'frames', 'cam0');
  fs.mkdirSync(framesDirCam0, { recursive: true });
  for (let i = 0; i < N; i++) {
    const name = String(i).padStart(6, '0') + '.png';
    const b0 = framesPng[i].replace(/^data:image\/png;base64,/, '');
    fs.writeFileSync(path.join(framesDirCam0, name), Buffer.from(b0, 'base64'));
    frameFilesCam0.push(name);
  }
  const taskStart = debug.f_task_start;
  const decisions = {
    schema_version: 'v8-high-center-camera-128-1.0',
    episode_id: meta.episode_id,
    instruction_id: meta.instruction_id,
    task_type: meta.task_type,
    split,
    views: ['cam0'],
    bbox_view: 'cam0',
    input_size: meta.fixed_camera.width,
    camera_tracking: meta.camera_tracking,
    timeline: {
      fps: meta.fixed_camera.fps,
      decision_dt: meta.decision_dt,
      frame_count: N,
      pre_roll_steps: meta.pre_roll_steps,
      l_max: meta.l_max,
      task_start_frame: taskStart,
      tail_steps: meta.tail_steps,
      frame_files: frameFilesCam0,
      frame_dir_layout: 'frames/cam0/<idx>.png',
      image_size: [meta.fixed_camera.width, meta.fixed_camera.height],
      note: '帧索引 f=0..pre_roll-1 为初始静止补帧；f>=task_start_frame 为任务决策帧。帧 f 时刻 t=(f-task_start_frame)*0.25s；f<task_start_frame 为负时间。仅 cam0 单相机 128×128 RGB 帧；相机位置/高度固定在桌面中央高处，视角绕竖直轴旋转且与底座偏航 q[0] 同步；bbox 数组为当前帧旋转后相机图像坐标系。',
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
      camera_look_at: arrays.camera_look_at,
      camera_base_yaw_rad: arrays.camera_base_yaw_rad,
      camera_rotation_y_rad: arrays.camera_rotation_y_rad,
      camera_quaternion: arrays.camera_quaternion,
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
      video_views: ['cam0'],
      video_shape: [12, 128, 128, 3],
      image_size: 128,
      camera_tracking: true,
      camera_base_yaw_rad: arrays.camera_base_yaw_rad ? arrays.camera_base_yaw_rad[f] : null,
      camera_rotation_y_rad: arrays.camera_rotation_y_rad ? arrays.camera_rotation_y_rad[f] : null,
      l_max: meta.l_max || 160,
      state_window_frames: videoIdx,
      state_shape: [12, 43],
      bbox_view: 'cam0',
      action_history_len: histLen,
      action_history_padded_shape: [meta.l_max || 160, 9],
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
  return { frameFilesCam0, sampleLines };
}


function parseRange(planAll) {
  const argv = process.argv.slice(2);
  let start = 0, end = planAll.length;
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === '--start') start = parseInt(argv[++i], 10);
    if (argv[i] === '--end') end = parseInt(argv[++i], 10);
  }
  if (process.env.SHARD_START) start = parseInt(process.env.SHARD_START, 10);
  if (process.env.SHARD_END) end = parseInt(process.env.SHARD_END, 10);
  if (!isFinite(start) || start < 0) start = 0;
  if (!isFinite(end) || end > planAll.length) end = planAll.length;
  return { start, end };
}

function episodeComplete(epId) {
  const epDir = path.join(DATASET_DIR, 'episodes', epId);
  const mp = path.join(epDir, 'meta.json');
  const dp = path.join(epDir, 'decisions.json');
  const sp = path.join(epDir, 'samples.jsonl');
  if (!fs.existsSync(mp) || !fs.existsSync(dp) || !fs.existsSync(sp)) return false;
  try {
    const m = JSON.parse(fs.readFileSync(mp, 'utf8'));
    if (!m || m.frames == null || !m.success) return false;
    if (!m.fixed_camera || m.fixed_camera.width !== 128 || m.fixed_camera.height !== 128 || m.views !== 1) return false;
    const fdir = path.join(epDir, 'frames', 'cam0');
    if (!fs.existsSync(fdir)) return false;
    const files = fs.readdirSync(fdir).filter((f) => f.endsWith('.png'));
    if (files.length !== m.frames) return false;
    if (!m.frame_files || !m.frame_files.cam0 || m.frame_files.cam0.length !== m.frames) return false;
    if (m.frame_files.cam1) return false;
    const dec = JSON.parse(fs.readFileSync(dp, 'utf8'));
    if (!dec.timeline || dec.timeline.frame_count !== m.frames) return false;
    if (dec.timeline.frame_files_cam1 || dec.timeline.image_size[0] !== 128) return false;
    return true;
  } catch (e) { return false; }
}

async function launchPage(port, pageErrors) {
  const browser = await chromium.launch({
    headless: true,
    args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'],
  });
  const page = await browser.newPage({ viewport: { width: 800, height: 600 } });
  page.on('pageerror', (e) => pageErrors.push(e.message));
  page.on('console', (m) => { if (m.type() === 'error') pageErrors.push('console: ' + m.text()); });
  await page.goto('http://127.0.0.1:' + port + '/capture_v8.html', { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => window.__captureReady === true, null, { timeout: 30000 });
  return { browser, page };
}

async function main() {
  const planAll = buildPlan();
  const { start, end } = parseRange(planAll);
  console.log('resume/shard plan range: ' + start + '..' + (end - 1) + ' of ' + planAll.length);
  fs.mkdirSync(path.join(DATASET_DIR, 'episodes'), { recursive: true });
  const server = await startServer();
  const port = server.address().port;
  const pageErrors = [];
  const CHUNK = process.env.V5_BROWSER_CHUNK ? Math.max(1, parseInt(process.env.V5_BROWSER_CHUNK, 10)) : 40;
  let browser = null, page = null;
  async function ensurePage() { if (!page) { const x = await launchPage(port, pageErrors); browser = x.browser; page = x.page; } }
  async function closePage() {
    if (browser) { try { await browser.close(); } catch (e) {} }
    browser = null; page = null;
  }
  let skipped = 0, captured = 0, failed = 0, sinceRestart = 0;
  const t0 = Date.now();
  for (let pi = start; pi < end; pi++) {
    const p = planAll[pi];
    if (episodeComplete(p.episodeId)) { skipped++; continue; }
    let result = null, attempts = 0, lastErr = '';
    while (attempts < 3 && !result) {
      attempts++;
      try {
        await ensurePage();
        const opts = {
          instructionId: p.instructionId,
          episodeIndex: p.episodeIndex,
          episodeIndexInTask: p.episodeIndexInTask,
          episodeId: p.episodeId,
          initStateId: p.initStateId,
          fixed: p.fixed,
        };
        if (attempts > 1) opts.seed = 20261216 + p.episodeIndex * 7919 + (attempts - 1) * 1000003;
        const r = await page.evaluate((o) => window.runCaptureEpisode(o), opts);
        if (r && r.meta && r.meta.success) result = r;
        else lastErr = 'success=false fail=' + (r && r.meta ? r.meta.fail_reason : 'null');
      } catch (e) {
        lastErr = e.message;
        console.log('[retry] ' + p.episodeId + ' attempt ' + attempts + ' error: ' + e.message);
        await closePage();
      }
    }
    if (!result) {
      failed++;
      console.log('[FAILED] ' + p.episodeId + ' instr=' + p.instructionId + ' st=' + p.initStateId + ' ' + lastErr);
      continue;
    }
    const { meta, arrays, debug } = result;
    const epDir = path.join(DATASET_DIR, 'episodes', meta.episode_id);
    if (fs.existsSync(epDir)) fs.rmSync(epDir, { recursive: true, force: true });
    fs.mkdirSync(epDir, { recursive: true });
    const local = buildLocalSummary(result, meta.instruction_text, meta.target_object);
    const { frameFilesCam0, sampleLines } = writeEpisodeFiles(epDir, result, p, meta, p.split);
    const N = arrays.times.length;
    const taskStart = debug.f_task_start;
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
      frame_files: { cam0: frameFilesCam0 },
      gate_rule_consistent: local.gateOK,
    });
    fs.writeFileSync(path.join(epDir, 'meta.json'), JSON.stringify(epMeta, null, 2));
    captured++;
    sinceRestart++;
    if (captured % 10 === 0 || captured === 1) {
      const elapsed = ((Date.now() - t0) / 1000).toFixed(1);
      console.log('[' + (pi + 1) + '/' + planAll.length + '] ' + meta.episode_id + ' instr=' + meta.instruction_id + ' st=' + meta.initial_state_id +
        ' ' + meta.task_type + '/' + meta.target_class + ' success=' + meta.success + ' frames=' + N + ' views=1 size=128 cameraYawSync' +
        ' elapsed=' + elapsed + 's captured=' + captured + ' skipped=' + skipped);
    }
    if (sinceRestart >= CHUNK) { await closePage(); sinceRestart = 0; }
  }
  await closePage();
  server.close();
  console.log('shard finished: captured=' + captured + ' skipped=' + skipped + ' failed=' + failed + ' elapsed=' + ((Date.now() - t0) / 1000).toFixed(1) + 's');
  if (failed > 0 || pageErrors.length) {
    console.log('pageErrors:', pageErrors.slice(0, 5).join(' | '));
    process.exit(1);
  }
}

main().catch((e) => { console.error(e); process.exit(1); });
