/* ============================================================
 * capture_v7_dataset.js — 10 条视角验证 Episode 采集（高位中央固定高度相机，绕竖直轴随底座同步旋转）
 *   - ep_000002–ep_000011：覆盖 10 条指令与 S0–S9 初始状态；每条强制底座竖直轴初始→目标偏航差 >= 100°、整轨迹跨度 >= 100°
 *   - 原 ep_000001 已按要求删除
 *   - 单相机 128×128 RGB；位置/高度固定在桌面中央高处，垂直俯视桌面中心；
 *     视角绕竖直轴（Z 轴）旋转，旋转角与机械臂底座偏航 q[0] 保持一致
 *   - 输出 dataset_v7/episodes/ep_XXXXXX/{frames/cam0/*.png, meta.json, decisions.json, samples.jsonl}
 * 运行:
 *   node tools/capture_v7_dataset.js
 * ============================================================ */
const http = require('http');
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');

const ROOT = path.resolve(__dirname, '..');
const DATASET_DIR = path.join(ROOT, 'dataset_v7');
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

function yawMetrics(result) {
  const base = { x: -0.45, z: 0 };
  const wrap = (a) => Math.atan2(Math.sin(a), Math.cos(a));
  const q0 = result.arrays.states.map((s) => s[0]);
  const initQ = (result.meta.initial_state && result.meta.initial_state.q_init) || [0, 0, 0, 0];
  const yawInit = initQ[0];
  const rp = result.meta.randomization.object_pos || [0, 0, 0];
  const yawTarget = Math.atan2(rp[2] - base.z, rp[0] - base.x);
  const initTargetDiffDeg = Math.abs(wrap(yawTarget - yawInit)) * 180 / Math.PI;
  let minQ = Infinity, maxQ = -Infinity, maxRawStep = 0, maxWrappedStep = 0;
  for (let i = 0; i < q0.length; i++) {
    if (q0[i] < minQ) minQ = q0[i];
    if (q0[i] > maxQ) maxQ = q0[i];
    if (i > 0) {
      maxRawStep = Math.max(maxRawStep, Math.abs(q0[i] - q0[i - 1]) * 180 / Math.PI);
      maxWrappedStep = Math.max(maxWrappedStep, Math.abs(wrap(q0[i] - q0[i - 1])) * 180 / Math.PI);
    }
  }
  const spanDeg = (maxQ - minQ) * 180 / Math.PI;
  return { yawInitDeg: yawInit * 180 / Math.PI, yawTargetDeg: yawTarget * 180 / Math.PI, initTargetDiffDeg, spanDeg, maxRawStepDeg: maxRawStep, maxWrappedStepDeg: maxWrappedStep };
}

function writeEpisode(epDir, result, meta, opts) {
  const { framesPng, arrays, debug } = result;
  const N = arrays.times.length;
  const framesDir = path.join(epDir, 'frames', 'cam0');
  fs.mkdirSync(framesDir, { recursive: true });
  const frameFiles = [];
  for (let i = 0; i < N; i++) {
    const name = String(i).padStart(6, '0') + '.png';
    const b = framesPng[i].replace(/^data:image\/png;base64,/, '');
    fs.writeFileSync(path.join(framesDir, name), Buffer.from(b, 'base64'));
    frameFiles.push(name);
  }
  const taskStart = debug.f_task_start;
  const decisions = {
    schema_version: 'v7-high-center-tracking-camera-1.0',
    episode_id: meta.episode_id,
    instruction_id: meta.instruction_id,
    task_type: meta.task_type,
    split: 'train',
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
      frame_files: frameFiles,
      frame_dir_layout: 'frames/cam0/<idx>.png',
      image_size: [meta.fixed_camera.width, meta.fixed_camera.height],
      note: 'v7：相机位置/高度固定在桌面中央高处，垂直俯视桌面中心；视角绕垂直于桌面的竖直轴（Z 轴）旋转，旋转角与机械臂底座偏航 q[0] 保持一致（相机世界 rotation.y = -q[0]）；每帧旋转角记录在 arrays.camera_rotation_y_rad / camera_base_yaw_rad / camera_quaternion。',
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
      camera_look_at: arrays.camera_look_at[f],
      camera_base_yaw_rad: arrays.camera_base_yaw_rad ? arrays.camera_base_yaw_rad[f] : null,
      camera_rotation_y_rad: arrays.camera_rotation_y_rad ? arrays.camera_rotation_y_rad[f] : null,
      l_max: meta.l_max || 160,
      state_window_frames: videoIdx,
      state_shape: [12, 43],
      bbox_view: 'cam0',
      action_history_len: f - taskStart,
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
      split: 'train',
    }));
  }
  fs.writeFileSync(path.join(epDir, 'samples.jsonl'), sampleLines.join('\n') + '\n');
  const epMeta = Object.assign({}, meta, {
    split: 'train',
    frames: N,
    task_decision_steps: N - taskStart,
    sample_count: sampleLines.length,
    frame_files: { cam0: frameFiles },
    success_label_source: 'sim_goal_state_bootstrap (视角验证示例集)',
  });
  fs.writeFileSync(path.join(epDir, 'meta.json'), JSON.stringify(epMeta, null, 2));
  return { frameFiles, sampleLines, epMeta };
}

async function main() {
  const srv = await startServer();
  const port = srv.address().port;
  const errors = [];
  const browser = await chromium.launch({
    headless: true,
    args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'],
  });
  const page = await browser.newPage({ viewport: { width: 800, height: 600 } });
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('console', (m) => { if (m.type() === 'error') errors.push('console: ' + m.text()); });
  await page.goto('http://127.0.0.1:' + port + '/capture_v7.html', { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => window.__captureReady === true, null, { timeout: 30000 });

  // 删除原第一条 ep_000001；保留 10 条 ep_000002–ep_000011（覆盖 10 条指令与 S0–S9）
  const plan = [
    { episodeId: 'ep_000002', episodeIndex: 2, instructionId: 0, initStateId: 0 },
    { episodeId: 'ep_000003', episodeIndex: 3, instructionId: 1, initStateId: 1 },
    { episodeId: 'ep_000004', episodeIndex: 4, instructionId: 2, initStateId: 2 },
    { episodeId: 'ep_000005', episodeIndex: 5, instructionId: 3, initStateId: 3 },
    { episodeId: 'ep_000006', episodeIndex: 6, instructionId: 4, initStateId: 4 },
    { episodeId: 'ep_000007', episodeIndex: 7, instructionId: 5, initStateId: 5 },
    { episodeId: 'ep_000008', episodeIndex: 8, instructionId: 6, initStateId: 6 },
    { episodeId: 'ep_000009', episodeIndex: 9, instructionId: 7, initStateId: 7 },
    { episodeId: 'ep_000010', episodeIndex: 10, instructionId: 8, initStateId: 8 },
    { episodeId: 'ep_000011', episodeIndex: 11, instructionId: 9, initStateId: 9 },
  ];
  const t0 = Date.now();
  let ok = 0, failed = 0;
  for (const p of plan) {
    let result = null, lastErr = '';
    for (let attempt = 0; attempt < 8 && !result; attempt++) {
      const opts = {
        instructionId: p.instructionId,
        episodeIndex: p.episodeIndex,
        episodeIndexInTask: 0,
        episodeId: p.episodeId,
        initStateId: p.initStateId,
        fixed: false,
      };
      if (attempt > 0) opts.seed = 20261216 + p.episodeIndex * 7919 + attempt * 1000003;
      try {
        const r = await page.evaluate((o) => window.runCaptureEpisode(o), opts);
        if (r && r.meta && r.meta.success) {
          const ym = yawMetrics(r);
          if (ym.initTargetDiffDeg >= 100 && ym.spanDeg >= 100 && ym.maxRawStepDeg <= 60) {
            result = r;
            result._yawMetrics = ym;
          } else {
            lastErr = `yaw constraint not met: init→target=${ym.initTargetDiffDeg.toFixed(1)}° span=${ym.spanDeg.toFixed(1)}° maxStep=${ym.maxRawStepDeg.toFixed(1)}°`;
          }
        } else lastErr = 'success=false fail=' + (r && r.meta ? r.meta.fail_reason : 'null');
      } catch (e) {
        lastErr = e.message;
        console.log(`[retry] ${p.episodeId} attempt ${attempt + 1} error: ${e.message}`);
      }
    }
    if (!result) {
      failed++;
      console.log(`[FAILED] ${p.episodeId} instr=${p.instructionId} state=${p.initStateId} ${lastErr}`);
      continue;
    }
    const epDir = path.join(DATASET_DIR, 'episodes', p.episodeId);
    if (fs.existsSync(epDir)) fs.rmSync(epDir, { recursive: true, force: true });
    fs.mkdirSync(epDir, { recursive: true });
    const out = writeEpisode(epDir, result, result.meta, {});
    const ym = result._yawMetrics || yawMetrics(result);
    ok++;
    console.log(`[${ok}/${plan.length}] ${out.epMeta.episode_id} instr=${p.instructionId} S${p.initStateId} success=${out.epMeta.success} ` +
      `frames=${out.epMeta.frames} samples=${out.sampleLines.length} size=${out.epMeta.fixed_camera.width}x${out.epMeta.fixed_camera.height} ` +
      `yaw init=${ym.yawInitDeg.toFixed(1)}° target=${ym.yawTargetDeg.toFixed(1)}° init→target=${ym.initTargetDiffDeg.toFixed(1)}° span=${ym.spanDeg.toFixed(1)}° maxStep=${ym.maxRawStepDeg.toFixed(1)}° elapsed=${((Date.now() - t0) / 1000).toFixed(1)}s`);
  }
  // 删除不在计划内的旧 Episode（含原第一条 ep_000001）
  const epRoot = path.join(DATASET_DIR, 'episodes');
  const keep = new Set(plan.map((x) => x.episodeId));
  if (fs.existsSync(epRoot)) {
    for (const d of fs.readdirSync(epRoot)) {
      if (/^ep_\d+$/.test(d) && !keep.has(d)) {
        fs.rmSync(path.join(epRoot, d), { recursive: true, force: true });
        console.log('[removed]', d);
      }
    }
  }
  await browser.close();
  srv.close();
  if (errors.length) console.log('pageErrors:', errors.slice(0, 5).join(' | '));
  console.log(`v7 capture finished: ok=${ok} failed=${failed} total=${plan.length}`);
  if (failed > 0) process.exit(1);
}

main().catch((e) => { console.error(e); process.exit(1); });
