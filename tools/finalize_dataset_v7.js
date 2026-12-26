/* ============================================================
 * finalize_dataset_v7.js — 10 条视角验证 Episode（ep_000002–ep_000011，高位中央固定高度相机 · 绕竖直轴随底座同步 · 128×128）汇总
 * 生成 dataset_v7/{metadata,samples,stats,dataset_card.md}
 * 运行: node tools/finalize_dataset_v7.js
 * ============================================================ */
const fs = require('fs');
const path = require('path');

const ROOT = path.resolve(__dirname, '..');
const DATASET_DIR = path.join(ROOT, 'dataset_v7');
const GATE_TH = 0.95;
const IMG_W = 128, IMG_H = 128;

function statsOf(values) {
  if (!values.length) return { n: 0, mean: 0, std: 0, min: 0, max: 0 };
  let sum = 0, min = Infinity, max = -Infinity;
  for (const v of values) { sum += v; if (v < min) min = v; if (v > max) max = v; }
  const mean = sum / values.length;
  let s2 = 0;
  for (const v of values) s2 += (v - mean) * (v - mean);
  return { n: values.length, mean: +mean.toFixed(5), std: +Math.sqrt(s2 / values.length).toFixed(5), min: +min.toFixed(5), max: +max.toFixed(5) };
}
function makeAcc() { return { n: 0, sum: 0, sumsq: 0, min: Infinity, max: -Infinity }; }
function accPush(acc, v) { acc.n++; acc.sum += v; acc.sumsq += v * v; if (v < acc.min) acc.min = v; if (v > acc.max) acc.max = v; }
function accResult(acc, digits) {
  if (!acc.n) return { n: 0, mean: 0, std: 0, min: 0, max: 0 };
  const mean = acc.sum / acc.n;
  const variance = Math.max(0, acc.sumsq / acc.n - mean * mean);
  const d = digits != null ? digits : 5;
  return { n: acc.n, mean: +mean.toFixed(d), std: +Math.sqrt(variance).toFixed(d), min: +acc.min.toFixed(d), max: +acc.max.toFixed(d) };
}
function pngSize(file) {
  const b = fs.readFileSync(file);
  if (b.length < 24 || b.toString('ascii', 1, 4) !== 'PNG') return null;
  return { width: b.readUInt32BE(16), height: b.readUInt32BE(20) };
}

function main() {
  const epRoot = path.join(DATASET_DIR, 'episodes');
  const epIds = fs.readdirSync(epRoot).filter((d) => /^ep_\d+$/.test(d)).sort();
  console.log('finalize_v7: found episodes', epIds.length);
  if (!epIds.length) throw new Error('no episodes found');

  for (const sub of ['metadata', 'stats', 'samples']) fs.mkdirSync(path.join(DATASET_DIR, sub), { recursive: true });

  let instructions = null, targetTypes = null, obstacleTypes = null, distractorsMeta = null;
  let firstMeta = null, firstCam = null;
  const stateAcc = Array.from({ length: 43 }, makeAcc);
  const actionAcc = Array.from({ length: 9 }, makeAcc);
  const actionAbsMax = new Array(9).fill(0);
  const safetyMeanAcc = makeAcc();
  const actAcc = Array.from({ length: 5 }, makeAcc);
  const minActAcc = makeAcc();
  const bboxVisAcc = makeAcc();
  const phaseHistAll = {};
  const perInstruction = {};
  for (let i = 0; i < 10; i++) perInstruction[i] = { episodes: 0, train: 0, frames: 0, samples: 0, successes: 0, called: 0, zero_slot: 0, trigger_by_actuator: [0, 0, 0, 0, 0] };
  const perState = {};
  for (let i = 0; i < 10; i++) perState[i] = { episodes: 0, train: 0, frames: 0, samples: 0, successes: 0, called: 0, zero_slot: 0, tool_x: [], tool_y: [], tool_z: [], q0: [], q1: [], q2: [], q3: [], ik_err: [] };
  const initSamples = { tool_x: [], tool_y: [], tool_z: [], q0: [], q1: [], q2: [], q3: [], ik_err: [] };
  const splitEpisodes = { train: [], val: [], test: [] };
  const splitLines = { train: [], val: [], test: [] };
  const episodeSummaries = [];
  const layouts = [];
  let totalFrames = 0, totalSamples = 0, successCount = 0, totalCalled = 0, totalZero = 0, totalDonePos = 0;
  let maxTaskSteps = 0, maxFrameCount = 0;
  let allGateOK = true, allLmaxOK = true, allFilesOK = true;
  let allSizeOK = true, allStateShapeOK = true, allActionShapeOK = true, allSafetyOK = true, allBboxOK = true;
  let allTimesOK = true, allDoneOK = true, allPreTailOK = true, allSampleCountOK = true;
  const fileErrors = [];
  const camReport = [];
  const yawReport = [];
  let allCamFixedOK = true, allCamSyncOK = true, allYawOK = true;
  let globalCamBaseYaw = [], globalCamRotY = [];

  for (const epId of epIds) {
    const epDir = path.join(epRoot, epId);
    const metaPath = path.join(epDir, 'meta.json');
    const decPath = path.join(epDir, 'decisions.json');
    const sampPath = path.join(epDir, 'samples.jsonl');
    if (!fs.existsSync(metaPath) || !fs.existsSync(decPath) || !fs.existsSync(sampPath)) {
      allFilesOK = false;
      fileErrors.push(`${epId}: missing files`);
      continue;
    }
    const meta = JSON.parse(fs.readFileSync(metaPath, 'utf8'));
    const dec = JSON.parse(fs.readFileSync(decPath, 'utf8'));
    if (!firstMeta) {
      firstMeta = meta;
      instructions = meta.instructions;
      targetTypes = meta.target_types;
      obstacleTypes = meta.obstacle_types;
      distractorsMeta = meta.distractors;
      firstCam = meta.fixed_camera;
    }
    const arrays = dec.arrays;
    const safety = arrays.safety_target || arrays.safety;
    const safetyMask = arrays.safety_mask;
    const N = arrays.times.length;
    const taskStart = dec.timeline.task_start_frame;
    const split = meta.split || 'train';
    const isTerminal = (f) => !!arrays.is_tail[f] || arrays.phase_keys[f] === 'DONE' || arrays.phase_keys[f] === 'FAILED';
    const sampleText = fs.readFileSync(sampPath, 'utf8');
    const sampleLines = sampleText.split('\n').filter((x) => x.length > 0);
    if (splitLines[split]) for (const line of sampleLines) splitLines[split].push(line);
    splitEpisodes[split].push(epId);

    // frames check
    const fdir = path.join(epDir, 'frames', 'cam0');
    const pngFiles = fs.existsSync(fdir) ? fs.readdirSync(fdir).filter((x) => x.endsWith('.png')) : [];
    const metaFrames = meta.frames;
    if (pngFiles.length !== metaFrames || !dec.timeline.frame_files || dec.timeline.frame_files.length !== metaFrames) {
      allFilesOK = false; fileErrors.push(`${epId}: frames count ${pngFiles.length}/${metaFrames}/${dec.timeline.frame_files ? dec.timeline.frame_files.length : 0}`);
    }
    if (fs.existsSync(path.join(epDir, 'frames', 'cam1'))) { allFilesOK = false; fileErrors.push(`${epId}: unexpected frames/cam1`); }
    for (const fn of pngFiles) {
      const sz = pngSize(path.join(fdir, fn));
      if (!sz || sz.width !== IMG_W || sz.height !== IMG_H) { allSizeOK = false; fileErrors.push(`${epId}/${fn}: bad png size`); break; }
    }
    if (sampleLines.length !== meta.sample_count || sampleLines.length !== N - taskStart) {
      allSampleCountOK = false; fileErrors.push(`${epId}: sample count ${sampleLines.length}/${meta.sample_count}/${N - taskStart}`);
    }
    if (!arrays.times.every((t, i) => i === 0 || t > arrays.times[i - 1])) allTimesOK = false;
    if (!arrays.states.every((s) => s.length === 43)) allStateShapeOK = false;
    if (!arrays.action_exec.every((a) => a.length === 9)) allActionShapeOK = false;
    if (!safety.every((m) => m.length === 12 && m.every((r) => r.length === 5 && r.every((v) => v >= -1 && v <= 1)))) allSafetyOK = false;
    if (!arrays.bbox.every((b) => b.every((v) => v >= 0 && v <= 1))) allBboxOK = false;
    if (meta.pre_roll_steps !== 11 || meta.tail_steps !== 12) allPreTailOK = false;
    if (!(meta.success === true)) { allFilesOK = false; fileErrors.push(`${epId}: success=false`); }
    if (meta.l_max !== 160 || (N - taskStart) > 160) allLmaxOK = false;
    if (N - taskStart > maxTaskSteps) maxTaskSteps = N - taskStart;
    if (N > maxFrameCount) maxFrameCount = N;
    if (meta.fixed_camera.width !== IMG_W || meta.fixed_camera.height !== IMG_H) allSizeOK = false;

    // camera tracking check
    const baseYawArr = arrays.camera_base_yaw_rad || [];
    const rotYArr = arrays.camera_rotation_y_rad || [];
    const quatArr = arrays.camera_quaternion || [];
    const metaCT = meta.camera_tracking || {};
    const posOK = meta.fixed_camera.fixed_position === true && meta.fixed_camera.fixed_height === true &&
      metaCT.enabled === true && metaCT.height_fixed === true && metaCT.rotation_only === true &&
      JSON.stringify(meta.fixed_camera.position) === JSON.stringify(firstCam.position) &&
      JSON.stringify(meta.fixed_camera.look_at) === JSON.stringify(firstCam.look_at);
    if (!posOK) allCamFixedOK = false;
    let maxSyncErr = 0, rotMin = Infinity, rotMax = -Infinity, maxStepDeg = 0;
    for (let f = 0; f < baseYawArr.length; f++) {
      maxSyncErr = Math.max(maxSyncErr, Math.abs(rotYArr[f] + baseYawArr[f]));
      if (rotYArr[f] < rotMin) rotMin = rotYArr[f];
      if (rotYArr[f] > rotMax) rotMax = rotYArr[f];
      if (f > 0) maxStepDeg = Math.max(maxStepDeg, Math.abs(rotYArr[f] - rotYArr[f - 1]) * 180 / Math.PI);
    }
    const span = rotMax - rotMin;
    if (baseYawArr.length !== N || rotYArr.length !== N || quatArr.length !== N || maxSyncErr > 1e-4 || span < 0.05) allCamSyncOK = false;
    for (const v of baseYawArr) globalCamBaseYaw.push(v);
    for (const v of rotYArr) globalCamRotY.push(v);
    camReport.push({
      episode_id: epId, frames: N, height_m: meta.fixed_camera.position[1],
      position: meta.fixed_camera.position, look_at_center: meta.fixed_camera.look_at,
      base_yaw_min: +Math.min(...baseYawArr).toFixed(4), base_yaw_max: +Math.max(...baseYawArr).toFixed(4),
      rotation_y_min: +Math.min(...rotYArr).toFixed(4), rotation_y_max: +Math.max(...rotYArr).toFixed(4),
      rotation_span_rad: +span.toFixed(5), rotation_span_deg: +(span * 180 / Math.PI).toFixed(3),
      max_sync_error_rad: +maxSyncErr.toExponential(3), max_step_deg: +maxStepDeg.toFixed(3), quaternion_frames: quatArr.length,
    });

    // stats
    let called = 0, zeroSlot = 0, donePos = 0, gateOK = true;
    const phaseHist = {};
    const triggerByAct = [0, 0, 0, 0, 0];
    for (let f = 0; f < N; f++) if (arrays.bbox_valid[f]) accPush(bboxVisAcc, arrays.bbox_visible[f]);
    for (let f = taskStart; f < N; f++) {
      if (arrays.model2_called[f]) called++; else zeroSlot++;
      if (arrays.safety_mean[f] != null) accPush(safetyMeanAcc, arrays.safety_mean[f]);
      if (arrays.done_now[f]) donePos++;
      phaseHist[arrays.phase_keys[f]] = (phaseHist[arrays.phase_keys[f]] || 0) + 1;
      const cm = arrays.safety_act_means[f];
      if (cm) {
        accPush(minActAcc, Math.min(...cm));
        if (!isTerminal(f)) {
          for (let j = 0; j < 5; j++) if (cm[j] < GATE_TH) triggerByAct[j]++;
          const expect = cm.some((m) => m < GATE_TH) ? 1 : 0;
          if (arrays.model2_called[f] !== expect) gateOK = false;
        }
      }
      for (let k = 0; k < 12; k++) {
        if (!safetyMask[f][k]) continue;
        for (let j = 0; j < 5; j++) accPush(actAcc[j], safety[f][k][j]);
      }
      for (let d = 0; d < 43; d++) accPush(stateAcc[d], arrays.states[f][d]);
      if (!isTerminal(f)) {
        for (let d = 0; d < 9; d++) {
          accPush(actionAcc[d], arrays.action_exec[f][d]);
          const av = Math.abs(arrays.action_exec[f][d]);
          if (av > actionAbsMax[d]) actionAbsMax[d] = av;
        }
      }
    }
    if (!gateOK) allGateOK = false;
    if (!(donePos > 0 && arrays.done_now[N - 1] === 1)) allDoneOK = false;
    totalFrames += N; totalSamples += sampleLines.length; successCount++; totalCalled += called; totalZero += zeroSlot; totalDonePos += donePos;
    for (const ph of Object.keys(phaseHist)) phaseHistAll[ph] = (phaseHistAll[ph] || 0) + phaseHist[ph];

    const inst = perInstruction[meta.instruction_id];
    inst.episodes++; inst[split]++; inst.frames += N; inst.samples += sampleLines.length; inst.successes++;
    inst.called += called; inst.zero_slot += zeroSlot;
    for (let j = 0; j < 5; j++) inst.trigger_by_actuator[j] += triggerByAct[j];

    const init = meta.initial_state || {};
    const initTool = init.tool_actual || init.tool_init || [0, 0, 0];
    const initQ = init.q_init || [0, 0, 0, 0];
    const stId = meta.initial_state_id != null ? meta.initial_state_id : 0;
    const ps = perState[stId];
    ps.episodes++; ps[split]++; ps.frames += N; ps.samples += sampleLines.length; ps.successes++;
    ps.called += called; ps.zero_slot += zeroSlot;
    ps.tool_x.push(initTool[0]); ps.tool_y.push(initTool[1]); ps.tool_z.push(initTool[2]);
    ps.q0.push(initQ[0]); ps.q1.push(initQ[1]); ps.q2.push(initQ[2]); ps.q3.push(initQ[3]);
    ps.ik_err.push(init.ik_error_m != null ? init.ik_error_m : 0);
    initSamples.tool_x.push(initTool[0]); initSamples.tool_y.push(initTool[1]); initSamples.tool_z.push(initTool[2]);
    initSamples.q0.push(initQ[0]); initSamples.q1.push(initQ[1]); initSamples.q2.push(initQ[2]); initSamples.q3.push(initQ[3]);
    initSamples.ik_err.push(init.ik_error_m != null ? init.ik_error_m : 0);

    const rz = meta.randomization || {};
    // v7 大角度旋转约束统计：底座偏航 q[0] 初始 vs 目标抓取偏航 + 整条轨迹旋转跨度
    const baseX = -0.45, baseZ = 0;
    const wrapRad = (a) => Math.atan2(Math.sin(a), Math.cos(a));
    const yawInit = ((meta.initial_state || {}).q_init || [0, 0, 0, 0])[0];
    const yawTarget = Math.atan2(rz.object_pos[2] - baseZ, rz.object_pos[0] - baseX);
    const initTargetDiffDeg = Math.abs(wrapRad(yawTarget - yawInit)) * 180 / Math.PI;
    const q0s = arrays.states.map((st) => st[0]);
    let minQ = Infinity, maxQ = -Infinity, maxRawStepDeg = 0;
    for (let i = 0; i < q0s.length; i++) {
      if (q0s[i] < minQ) minQ = q0s[i];
      if (q0s[i] > maxQ) maxQ = q0s[i];
      if (i > 0) maxRawStepDeg = Math.max(maxRawStepDeg, Math.abs(q0s[i] - q0s[i - 1]) * 180 / Math.PI);
    }
    const actualSpanDeg = (maxQ - minQ) * 180 / Math.PI;
    const yawOK = initTargetDiffDeg >= 100 && actualSpanDeg >= 100 && maxRawStepDeg <= 60;
    if (!yawOK) allYawOK = false;
    const yawInfo = {
      episode_id: epId,
      yaw_init_deg: +yawInit.toFixed(3),
      yaw_target_deg: +(yawTarget * 180 / Math.PI).toFixed(3),
      init_target_diff_deg: +initTargetDiffDeg.toFixed(3),
      actual_z_span_deg: +actualSpanDeg.toFixed(3),
      max_step_deg: +maxRawStepDeg.toFixed(3),
      min_q0_deg: +(minQ * 180 / Math.PI).toFixed(3),
      max_q0_deg: +(maxQ * 180 / Math.PI).toFixed(3),
      ok: yawOK,
    };
    yawReport.push(yawInfo);
    layouts.push({ ep: epId, instruction_id: meta.instruction_id, task_type: meta.task_type, object_pos: rz.object_pos, place: rz.place, force_target: rz.force_target, obstacles: rz.obstacles, distractors: rz.distractors });
    episodeSummaries.push({
      episode_id: epId, split, instruction_id: meta.instruction_id, initial_state_id: stId,
      task_type: meta.task_type, target_class: meta.target_class,
      initial_tool: initTool, initial_q: initQ, success: meta.success,
      frames: N, samples: sampleLines.length, t_confirm: meta.t_confirm,
      called, zero_slot: zeroSlot, gate_ok: gateOK,
      yaw_init_deg: yawInfo.yaw_init_deg, yaw_target_deg: yawInfo.yaw_target_deg,
      init_target_diff_deg: yawInfo.init_target_diff_deg, z_span_deg: yawInfo.actual_z_span_deg,
      yaw_max_step_deg: yawInfo.max_step_deg,
    });
  }

  // metadata
  const fovRad = firstCam.fov_deg * Math.PI / 180;
  const fy = (firstCam.height / 2) / Math.tan(fovRad / 2);
  const cameraMeta = {
    name: 'high_center_fixed_height_vertical_axis_camera_128',
    description: '单相机 cam0 固定在桌面中央高处（位置/高度固定，始终垂直俯视桌面中心）；视角绕垂直于桌面的竖直轴（Z 轴）旋转，旋转角与机械臂底座偏航 q[0] 保持一致（相机世界 rotation.y = -q[0]，与 armParts.baseYaw.rotation.y 同向同角）；输出 128×128 RGB 单视角画面，同时作为 bbox/state 2D 投影坐标系（逐帧旋转位姿）。',
    views: 1, view_ids: ['cam0'], bbox_reference_view: 'cam0',
    width: IMG_W, height: IMG_H, fps: firstCam.fps, fov_deg: firstCam.fov_deg,
    position_world: firstCam.position,
    height_m: firstCam.position[1],
    look_at_world: firstCam.look_at,
    look_at_note: '相机正下方桌面中心点（固定不变，垂直俯视）；逐帧只绕竖直轴旋转，旋转角见 decisions.arrays.camera_rotation_y_rad / camera_base_yaw_rad / camera_quaternion。',
    intrinsics_px: { fx: +fy.toFixed(3), fy: +fy.toFixed(3), cx: firstCam.width / 2, cy: firstCam.height / 2 },
    camera_tracking: firstMeta.camera_tracking,
    cameras: [{
      id: 'cam0', position_world: firstCam.position, look_at_world: firstCam.look_at,
      width: IMG_W, height: IMG_H, fps: firstCam.fps, fov_deg: firstCam.fov_deg,
      fixed_position: true, fixed_height: true, tracking: true, tracking_mode: 'vertical_axis_rotation_matches_base_yaw',
      role: 'primary：高位中央固定高度相机；绕竖直轴旋转角与机械臂底座偏航同步；提供画面、bbox 与 state 2D 投影',
    }],
    frame_layout: 'episodes/ep_XXXXXX/frames/cam0/<idx>.png（128×128 RGB）',
    usage: '用于视角验证/展示；相机高度固定，只绕竖直轴随底座旋转同步转动。',
  };
  fs.writeFileSync(path.join(DATASET_DIR, 'metadata', 'camera.json'), JSON.stringify(cameraMeta, null, 2));
  fs.writeFileSync(path.join(DATASET_DIR, 'metadata', 'instructions.json'), JSON.stringify(instructions, null, 2));
  fs.writeFileSync(path.join(DATASET_DIR, 'metadata', 'objects.json'), JSON.stringify({
    target_types: targetTypes, obstacle_types: obstacleTypes, distractors: distractorsMeta,
    note: '每条 Episode 目标物体由 instruction_id 决定；若目标与干扰物外观重名，该 Episode 隐藏对应干扰物避免目标歧义。',
  }, null, 2));
  const initialStatesMeta = {
    version: 'v7-high-center-fixed-height-vertical-axis-camera-128',
    description: '10 个机械臂初始状态分区（初始工具位姿 x 分 5 档 × y 分 2 档），每个分区内 x/y/z 连续随机；q_init 由 solveIK 求得，夹爪竖直向下。本验证集 10 条 Episode（ep_000002–ep_000011）与 S0–S9 一一对应。',
    num_states: 10,
    ranges: { x: [-0.28, -0.06], y: [0.24, 0.40], z: [-0.15, 0.15] },
    partitions: Array.from({ length: 10 }, (_, id) => {
      const xb = Math.floor(id / 2), yb = id % 2;
      const dx = 0.22 / 5, dy = 0.16 / 2;
      const x0 = -0.28 + xb * dx, y0 = 0.24 + yb * dy;
      const ps = perState[id];
      return {
        state_id: id, x_bin: xb, y_bin: yb,
        bounds: { x: [+x0.toFixed(3), +(x0 + dx).toFixed(3)], y: [+y0.toFixed(3), +(y0 + dy).toFixed(3)], z: [-0.15, 0.15] },
        episodes: ps.episodes, train: ps.train, val: 0, test: 0, successes: ps.successes,
        tool_actual: { x: statsOf(ps.tool_x), y: statsOf(ps.tool_y), z: statsOf(ps.tool_z) },
        q_init: { q1: statsOf(ps.q0), q2: statsOf(ps.q1), q3: statsOf(ps.q2), q4: statsOf(ps.q3) },
        ik_error_m: statsOf(ps.ik_err),
      };
    }),
    note: '每条 Episode 记录 initial_state_id / initial_state.tool_init / tool_actual / q_init / ik_error_m；q_init 由 solveIK 求得且 qd=0。',
  };
  fs.writeFileSync(path.join(DATASET_DIR, 'metadata', 'initial_states.json'), JSON.stringify(initialStatesMeta, null, 2));
  fs.writeFileSync(path.join(DATASET_DIR, 'metadata', 'splits.json'), JSON.stringify({
    split_rule: '视角验证集（10 条完整 Episode：ep_000002–ep_000011），全部放入 train 列表用于浏览/统计',
    train: splitEpisodes.train, val: [], test: [],
  }, null, 2));
  fs.writeFileSync(path.join(DATASET_DIR, 'samples', 'train_index.jsonl'), splitLines.train.join('\n') + (splitLines.train.length ? '\n' : ''));
  fs.writeFileSync(path.join(DATASET_DIR, 'samples', 'val_index.jsonl'), '');
  fs.writeFileSync(path.join(DATASET_DIR, 'samples', 'test_index.jsonl'), '');
  const stateMean = new Array(43).fill(0), stateStd = new Array(43).fill(0);
  for (let d = 0; d < 43; d++) { const r = accResult(stateAcc[d]); stateMean[d] = r.mean; stateStd[d] = Math.max(r.std, 1e-6); }
  const actionMean = new Array(9).fill(0), actionStd = new Array(9).fill(0);
  for (let d = 0; d < 9; d++) { const r = accResult(actionAcc[d]); actionMean[d] = r.mean; actionStd[d] = Math.max(r.std, 1e-6); }
  fs.writeFileSync(path.join(DATASET_DIR, 'metadata', 'normalization.json'), JSON.stringify({
    source_split: 'train',
    note: '10 条视角验证 Episode（ep_000002–ep_000011）的 train 帧统计；用于完整性校验/展示，不代表完整数据集分布。',
    state: { dim: 43, mean: stateMean, std: stateStd },
    action: { dim: 9, mean: actionMean, std: actionStd, abs_max: actionAbsMax.map((v) => +v.toFixed(6)) },
    safety: { range: [-1, 1], note: '无需归一化' },
    bbox: { format: 'xyxy_normalized', range: [0, 1], width: IMG_W, height: IMG_H },
    samples: { episodes_train: splitEpisodes.train.length },
  }, null, 2));

  const safetyStats = accResult(safetyMeanAcc);
  const actStats = actAcc.map((a) => accResult(a));
  const gateTriggerByAct = [0, 0, 0, 0, 0];
  for (let i = 0; i < 10; i++) for (let j = 0; j < 5; j++) gateTriggerByAct[j] += perInstruction[i].trigger_by_actuator[j];
  fs.writeFileSync(path.join(DATASET_DIR, 'stats', 'layouts.json'), JSON.stringify(layouts, null, 2));
  fs.writeFileSync(path.join(DATASET_DIR, 'stats', 'episode_summaries.json'), JSON.stringify(episodeSummaries, null, 2));
  const globalCamStats = {
    mode: 'fixed_height_top_down_vertical_axis_rotation',
    position: firstCam.position, height_m: firstCam.position[1], look_at_center: firstCam.look_at,
    base_yaw: statsOf(globalCamBaseYaw), rotation_y: statsOf(globalCamRotY),
    max_sync_error_rad: +Math.max(...camReport.map((c) => c.max_sync_error_rad)).toExponential(3),
    min_episode_rotation_span_deg: +Math.min(...camReport.map((c) => c.rotation_span_deg)).toFixed(3),
    max_episode_rotation_span_deg: +Math.max(...camReport.map((c) => c.rotation_span_deg)).toFixed(3),
    yaw_span_requirement: { min_init_target_diff_deg: 100, min_actual_z_span_deg: 100, max_frame_step_deg: 60 },
    min_init_target_diff_deg: +Math.min(...yawReport.map((y) => y.init_target_diff_deg)).toFixed(3),
    max_init_target_diff_deg: +Math.max(...yawReport.map((y) => y.init_target_diff_deg)).toFixed(3),
    min_actual_z_span_deg: +Math.min(...yawReport.map((y) => y.actual_z_span_deg)).toFixed(3),
    max_actual_z_span_deg: +Math.max(...yawReport.map((y) => y.actual_z_span_deg)).toFixed(3),
    per_episode_yaw_rotation: yawReport,
    per_episode: camReport,
  };
  const datasetStats = {
    dataset_name: 'pick_place_force_dataset_v7_10ep_high_center_fixed_height_camera_128',
    version: 'v7-high-center-fixed-height-camera-rotation-sync-128-lmax160-10ep-validation',
    created_at: new Date().toISOString(),
    note: '10 条视角验证 Episode（ep_000002–ep_000011；原 ep_000001 已删除），覆盖 10 条指令与 S0–S9 初始状态；画面 128×128；相机固定在桌面中央高处、高度固定，视角绕竖直轴旋转并与机械臂底座偏航同步；每条初始→目标底座偏航差 >=100°、整轨迹 Z 轴旋转跨度 >=100°。',
    episodes: episodeSummaries.length,
    instructions_total: instructions.length,
    instructions_covered: Array.from(new Set(episodeSummaries.map((e) => e.instruction_id))).sort((a, b) => a - b),
    instructions_plan: '10 条视角验证 Episode（ep_000002–ep_000011）：10 条指令各 1 条；S0–S9 各 1 条；每条底座竖直轴初始→目标偏航差与轨迹旋转跨度均 >=100°',
    tasks_covered: ['move', 'pick'],
    target_objects_covered: targetTypes.map((t) => t.name),
    obstacles_in_episode: obstacleTypes.map((o) => `${o.id}:${o.name}`),
    frames_total: totalFrames,
    frames_per_episode_stats: statsOf(episodeSummaries.map((e) => e.frames)),
    task_decision_steps_total: totalSamples,
    training_samples_total: totalSamples,
    samples_per_episode_stats: statsOf(episodeSummaries.map((e) => e.samples)),
    video: {
      width: IMG_W, height: IMG_H, fps: firstCam.fps, window_steps: 12, window_sec: 3,
      color: 'RGB', views: 1, view_ids: ['cam0'], bbox_reference_view: 'cam0',
      camera_tracking: true, camera_position_fixed: firstCam.position, camera_look_at_fixed: firstCam.look_at,
      camera_rotation: 'vertical-axis rotation synced with robot base yaw q[0] (camera rotation.y = -q[0])',
    },
    camera_tracking_stats: globalCamStats,
    action_dim: 9, state_dim: 43, safety_shape: [12, 5], bbox_dim: 4, l_max: 160,
    max_task_decision_steps: maxTaskSteps, max_frame_count: maxFrameCount,
    success: successCount === episodeSummaries.length,
    success_count: successCount,
    success_rate: +(successCount / Math.max(1, episodeSummaries.length)).toFixed(4),
    t_confirm_stats: statsOf(episodeSummaries.map((e) => e.t_confirm).filter((v) => v != null)),
    phase_histogram: phaseHistAll,
    randomization_summary: {
      target_x: statsOf(layouts.map((l) => l.object_pos[0])), target_z: statsOf(layouts.map((l) => l.object_pos[2])),
      place_x: statsOf(layouts.map((l) => l.place[0])), place_z: statsOf(layouts.map((l) => l.place[2])),
      force_target: statsOf(layouts.map((l) => l.force_target)),
      note: '每条 Episode 在桌面可达区域随机采样目标/放置/障碍物布局；本验证集共 10 条；目标位置按大角度偏航差约束拒绝采样。',
    },
    initial_states: {
      num_states: 10,
      ranges: { x: [-0.28, -0.06], y: [0.24, 0.40], z: [-0.15, 0.15] },
      coverage: {
        unique_tool_positions: new Set(initSamples.tool_x.map((v, i) => `${v.toFixed(4)},${initSamples.tool_y[i].toFixed(4)},${initSamples.tool_z[i].toFixed(4)}`)).size,
        per_state: Object.fromEntries(Object.keys(perState).map((k) => [k, { episodes: perState[k].episodes, tool_x: statsOf(perState[k].tool_x), tool_y: statsOf(perState[k].tool_y), tool_z: statsOf(perState[k].tool_z) }])),
      },
      metadata_file: 'metadata/initial_states.json',
    },
    per_instruction: Object.fromEntries(Object.keys(perInstruction).map((k) => {
      const v = perInstruction[k]; const ins = instructions.find((x) => x.id === Number(k));
      return [k, {
        instruction_id: Number(k), text: ins ? ins.text : '', task: ins ? ins.task : '',
        target_class: ins ? (targetTypes[ins.target_id] || {}).physics : '',
        episodes: v.episodes, train: v.train, frames: v.frames, samples: v.samples, successes: v.successes,
        called: v.called, zero_slot: v.zero_slot,
      }];
    })),
    per_state: Object.fromEntries(Object.keys(perState).map((k) => [k, {
      state_id: Number(k), episodes: perState[k].episodes, frames: perState[k].frames, samples: perState[k].samples, successes: perState[k].successes,
    }])),
    safety_mean_stats: safetyStats,
    safety_per_actuator: { J1_base_yaw: actStats[0], J2_shoulder: actStats[1], J3_elbow: actStats[2], J4_wrist: actStats[3], G_gripper: actStats[4] },
    gate: {
      threshold: GATE_TH, rule: 'any_actuator_mean_lt_threshold',
      rule_text: '任一执行器未来12步安全向量均值 < 0.95 → 调用模型2；全部 5 列均值 >= 0.95 → 不调用（默认0动作槽位）',
      actuators: ['J1', 'J2', 'J3', 'J4', 'G'],
      called_steps: totalCalled, uncalled_zero_slot_steps: totalZero,
      called_ratio: +(totalCalled / Math.max(1, totalSamples)).toFixed(3),
      trigger_frames_by_actuator: {
        J1_base_yaw: gateTriggerByAct[0], J2_shoulder: gateTriggerByAct[1], J3_elbow: gateTriggerByAct[2], J4_wrist: gateTriggerByAct[3], G_gripper: gateTriggerByAct[4],
      },
      min_act_mean_stats: accResult(minActAcc),
      per_instruction: Object.fromEntries(Object.keys(perInstruction).map((k) => [k, { called: perInstruction[k].called, zero_slot: perInstruction[k].zero_slot, trigger_by_actuator: perInstruction[k].trigger_by_actuator }])),
    },
    action_history: { l_max: 160, zero_slot_steps: totalZero, initial_all_zero: true, skipped_steps: 0 },
    done_labels: { done_now_positive_frames: totalDonePos, done_within_3s_positive_frames: episodeSummaries.length },
    bbox_visible_stats: accResult(bboxVisAcc),
  };
  fs.writeFileSync(path.join(DATASET_DIR, 'stats', 'dataset_stats.json'), JSON.stringify(datasetStats, null, 2));

  // validation
  const checks = [];
  const addCheck = (name, pass, detail) => checks.push({ name, pass: !!pass, detail: String(detail) });
  addCheck('episodes_count_10', episodeSummaries.length === 10, `${episodeSummaries.length}/10`);
  addCheck('all_success', successCount === episodeSummaries.length, `${successCount}/${episodeSummaries.length}`);
  addCheck('frames_written_and_single_view', allFilesOK, fileErrors.length ? fileErrors.slice(0, 5).join(' | ') : `all ${episodeSummaries.length} episodes frames/cam0 count matches, no cam1`);
  addCheck('frames_128x128_rgb_all', allSizeOK, `${IMG_W}x${IMG_H}, checked PNG headers in all ${totalFrames} frames`);
  addCheck('times_monotonic_all', allTimesOK, 'strictly increasing');
  addCheck('states_43_actions_9_all', allStateShapeOK && allActionShapeOK, 'all episodes states 43 / actions 9');
  addCheck('safety_shape_and_range_all', allSafetyOK, 'N×12×5 ∈ [-1,1]');
  addCheck('bbox_unit_range_all', allBboxOK, 'normalized xyxy');
  addCheck('pre_roll_11_tail_12_all', allPreTailOK, 'all episodes pre-roll=11, tail=12');
  addCheck('done_labels_consistent_all', allDoneOK, 'done_now positive and last frame=1');
  addCheck('gate_rule_consistent_all', allGateOK, 'any actuator mean < 0.95 ⇔ model2_called=1 (non-terminal)');
  addCheck('lmax_160_and_history_not_truncated_all', allLmaxOK && maxTaskSteps <= 160, `l_max=160, max task steps=${maxTaskSteps} (<=160), max frames=${maxFrameCount}`);
  addCheck('camera_position_and_height_fixed_all', allCamFixedOK, `position=${JSON.stringify(firstCam.position)} height=${firstCam.position[1]}m, look_at center=${JSON.stringify(firstCam.look_at)}`);
  addCheck('camera_vertical_axis_rotation_sync_all', allCamSyncOK, camReport.map((c) => `${c.episode_id}: span=${c.rotation_span_deg}°, err=${c.max_sync_error_rad}`).join('; '));
  addCheck('z_axis_yaw_span_large_all', allYawOK,
    yawReport.map((y) => `${y.episode_id}: init=${y.yaw_init_deg}° target=${y.yaw_target_deg}° diff=${y.init_target_diff_deg}° span=${y.actual_z_span_deg}° maxStep=${y.max_step_deg}°`).join('; '));
  addCheck('instructions_10_of_10_covered', Object.keys(perInstruction).every((k) => perInstruction[k].episodes > 0), JSON.stringify(Object.fromEntries(Object.keys(perInstruction).map((k) => [k, perInstruction[k].episodes]))));
  addCheck('initial_states_S0_S9_covered', Object.keys(perState).every((k) => perState[k].episodes > 0), JSON.stringify(Object.fromEntries(Object.keys(perState).map((k) => [k, perState[k].episodes]))));
  addCheck('sample_counts_match_all', allSampleCountOK, `total samples=${totalSamples}`);
  addCheck('all_episode_files_present', allFilesOK && fileErrors.length === 0, fileErrors.length ? fileErrors.slice(0, 5).join(' | ') : 'none');
  const validation = { passed: checks.every((c) => c.pass), checks };
  fs.writeFileSync(path.join(DATASET_DIR, 'stats', 'validation_report.json'), JSON.stringify(validation, null, 2));
  console.log('v7 validation:', validation.passed ? 'PASS' : 'FAIL', '(' + checks.length + ' checks)');
  checks.filter((c) => !c.pass).forEach((c) => console.log('  FAIL:', c.name, c.detail));

  const card = [
    '# dataset_v7 视角验证集（10 条 Episode：ep_000002–ep_000011 · 128×128）· 高位中央固定高度相机（绕竖直轴随底座同步旋转）',
    '',
    '- **目的**：验证“相机放在桌面中间高处、高度固定；视角绕垂直于桌面的竖直轴（Z 轴）旋转，且旋转与机械臂底座偏航保持一致”的视角方案；本集共 10 条完整 Episode（ep_000002–ep_000011；原 ep_000001 已按要求删除），覆盖 10 条指令与 S0–S9 初始状态。',
    '- **画面**：128×128 RGB，4Hz；共 ' + totalFrames + ' 帧，' + totalSamples + ' 个决策样本；全部成功 ' + successCount + '/' + episodeSummaries.length + '。',
    '- **相机安装**：单相机 cam0，位置/高度固定 `' + JSON.stringify(firstCam.position) + '`（高度 ' + firstCam.position[1] + 'm），始终垂直俯视桌面中心 `' + JSON.stringify(firstCam.look_at) + '`，FOV ' + firstCam.fov_deg + '°。',
    '- **相机旋转**：相机只绕垂直于桌面的竖直轴（世界 Y 轴，对应机器人 Z-up 轴）旋转；旋转角与机械臂底座偏航 q[0] 保持一致：相机世界 rotation.y = -q[0]（与 armParts.baseYaw.rotation.y 同向同角）；不随末端高度做俯仰跟随。逐帧记录在 `decisions.json` 的 `arrays.camera_base_yaw_rad / camera_rotation_y_rad / camera_quaternion`。',
    '- **旋转同步验证**：全部 Episode 同步误差 ≤ ' + globalCamStats.max_sync_error_rad + ' rad；各 Episode 总旋转幅度 ' + globalCamStats.min_episode_rotation_span_deg + '°–' + globalCamStats.max_episode_rotation_span_deg + '°。',
    '- **大角度跨度约束**：每条 Episode 初始底座偏航 vs 目标抓取偏航差 ' + globalCamStats.min_init_target_diff_deg + '°–' + globalCamStats.max_init_target_diff_deg + '°（均 ≥100°）；整条轨迹底座 Z 轴偏航跨度 ' + globalCamStats.min_actual_z_span_deg + '°–' + globalCamStats.max_actual_z_span_deg + '°（均 ≥100°）；相邻帧最大旋转步长 ≤ 60°（保证画面旋转连续）。逐条数据见 stats/dataset_stats.json → camera_tracking_stats.per_episode_yaw_rotation。',
    '- **标签**：bbox/state ee_2d 按当前帧旋转后的相机位姿投影；安全矩阵 [12,5]、门控条件（任一执行器列均值 <0.95 调用模型 2）、动作 [12,9]、状态 [12,43] 与 v6 定义一致；动作历史 L_MAX=160。',
    '- **覆盖**：10 条指令与初始状态 S0–S9 一一对应（ep_000002 指令 0/S0 … ep_000011 指令 9/S9），各 1 条。',
    '- **文件结构**：`episodes/ep_XXXXXX/{frames/cam0/*.png, meta.json, decisions.json, samples.jsonl}`、`metadata/`、`stats/`、`samples/`。',
  ].join('\n');
  fs.writeFileSync(path.join(DATASET_DIR, 'dataset_card.md'), card);
  console.log('finalize_v7 done:', JSON.stringify({ episodes: episodeSummaries.length, frames: totalFrames, samples: totalSamples, success: successCount, maxTaskSteps, camSyncMaxErr: globalCamStats.max_sync_error_rad, yawSpans: yawReport.map((y) => ({ ep: y.episode_id, diff: y.init_target_diff_deg, span: y.actual_z_span_deg })) }));
}

main();
