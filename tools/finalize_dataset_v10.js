/* ============================================================
 * finalize_dataset_v8.js — 从已采集的 dataset_v8/episodes（高位中央固定高度相机 · 绕竖直轴随底座同步旋转 · 128×128 + 全桌面随机 + L_MAX=160 · 1000 条）汇总生成：
 *   metadata/{camera,instructions,objects,initial_states,normalization,splits}.json
 *   samples/{train,val,test}_index.jsonl
 *   stats/{dataset_stats,validation_report,layouts,episode_summaries}.json
 *   dataset_card.md
 * 只读 dataset_v8，不改动旧数据集。
 * 运行: node tools/finalize_dataset_v8.js
 * ============================================================ */
const fs = require('fs');
const path = require('path');

const ROOT = path.resolve(__dirname, '..');
const DATASET_DIR = path.join(ROOT, 'dataset_v10_obstacle_pose');
const GATE_TH = 0.95;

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

function main() {
  const epRoot = path.join(DATASET_DIR, 'episodes');
  if (!fs.existsSync(epRoot)) throw new Error('missing ' + epRoot);
  const epIds = fs.readdirSync(epRoot).filter((d) => /^ep_\d+$/.test(d)).sort();
  console.log('finalize: found episodes', epIds.length);
  if (!epIds.length) throw new Error('no episodes found');

  for (const sub of ['metadata', 'stats', 'samples']) fs.mkdirSync(path.join(DATASET_DIR, sub), { recursive: true });

  // 从第一条 Episode 读取全局元数据
  const firstMeta = JSON.parse(fs.readFileSync(path.join(epRoot, epIds[0], 'meta.json'), 'utf8'));
  const instructions = firstMeta.instructions;
  const targetTypes = firstMeta.target_types;
  const obstacleTypes = firstMeta.obstacle_types;
  const distractorsMeta = firstMeta.distractors;
  const firstCamera = firstMeta.fixed_camera;
  const fixedCameras = firstMeta.fixed_cameras || [{
    id: 'cam0', position: firstCamera.position, look_at: firstCamera.look_at,
    fov_deg: firstCamera.fov_deg, width: firstCamera.width, height: firstCamera.height, fps: firstCamera.fps,
  }];
  const fovRad = firstCamera.fov_deg * Math.PI / 180;
  const fy = (firstCamera.height / 2) / Math.tan(fovRad / 2);
  const cameraMeta = {
    name: 'high_center_fixed_height_vertical_axis_camera_128',
    description: '单相机 cam0 固定在桌面中央高处（位置/高度固定，始终垂直俯视桌面中心）；视角绕垂直于桌面的竖直轴（Z 轴）旋转，旋转角与机械臂底座偏航 q[0] 保持一致（相机世界 rotation.y = -q[0]，与 armParts.baseYaw.rotation.y 同向同角）；输出 128×128 RGB 单视角画面，同时作为 bbox/state 2D 投影坐标系（逐帧旋转位姿）。',
    views: 1,
    view_ids: ['cam0'],
    bbox_reference_view: 'cam0',
    width: firstCamera.width, height: firstCamera.height, fps: firstCamera.fps, fov_deg: firstCamera.fov_deg,
    position_world: firstCamera.position,
    height_m: firstCamera.position[1],
    look_at_world: firstCamera.look_at,
    look_at_note: '相机正下方桌面中心点（固定不变，垂直俯视）；逐帧只绕竖直轴旋转，旋转角见 decisions.arrays.camera_rotation_y_rad / camera_base_yaw_rad / camera_quaternion。',
    camera_tracking: firstMeta.camera_tracking,
    cameras: fixedCameras.map((c) => ({
      id: c.id, position_world: c.position, look_at_world: c.look_at,
      width: c.width, height: c.height, fps: c.fps, fov_deg: c.fov_deg,
      fixed_position: true, fixed_height: true, tracking: true, tracking_mode: 'vertical_axis_rotation_matches_base_yaw',
      intrinsics_px: { fx: +((c.height / 2) / Math.tan(c.fov_deg * Math.PI / 360)).toFixed(3), fy: +((c.height / 2) / Math.tan(c.fov_deg * Math.PI / 360)).toFixed(3), cx: c.width / 2, cy: c.height / 2 },
      role: 'primary：模型 1 单视角输入画面与单 box 输出 / state 2D 投影坐标系（高位中央固定高度相机，绕竖直轴随底座偏航同步旋转）',
    })),
    intrinsics_px: { fx: +fy.toFixed(3), fy: +fy.toFixed(3), cx: firstCamera.width / 2, cy: firstCamera.height / 2 },
    frame_layout: 'episodes/ep_XXXXXX/frames/cam0/<idx>.png（128×128 RGB）',
    usage: '仅用于数据集生成/2D标签投影与复现；模型 1 输入为单路 128×128 RGB 2D 帧（相机高度固定，绕竖直轴随底座旋转同步），单 box 标签对应 cam0。',
  };

  const stateAcc = Array.from({ length: 43 }, makeAcc);
  const actionAcc = Array.from({ length: 9 }, makeAcc);
  const actionAbsMax = new Array(9).fill(0);
  const safetyMeanAcc = makeAcc();
  const actAcc = Array.from({ length: 5 }, makeAcc);
  const minActAcc = makeAcc();
  const bboxVisAcc = makeAcc();
  const phaseHistAll = {};
  const perInstruction = {};
  for (let i = 0; i < 10; i++) perInstruction[i] = { episodes: 0, train: 0, val: 0, test: 0, frames: 0, samples: 0, successes: 0, called: 0, zero_slot: 0, trigger_by_actuator: [0, 0, 0, 0, 0], t_confirm_sum: 0 };
  const perState = {};
  for (let i = 0; i < 10; i++) perState[i] = { episodes: 0, train: 0, val: 0, test: 0, frames: 0, samples: 0, successes: 0, called: 0, zero_slot: 0, tool_x: [], tool_y: [], tool_z: [], q0: [], q1: [], q2: [], q3: [], ik_err: [] };
  const initSamples = { tool_x: [], tool_y: [], tool_z: [], q0: [], q1: [], q2: [], q3: [], ik_err: [] };
  const splitEpisodes = { train: [], val: [], test: [] };
  const splitLines = { train: [], val: [], test: [] };
  let totalFrames = 0, totalSamples = 0, successCount = 0, totalCalled = 0, totalZero = 0, totalDonePos = 0, totalDoneWithin = 0;
  let maxTaskSteps = 0, maxFrameCount = 0, lmaxOK = true, lmaxSet = new Set();
  let totalGateOK = true;
  const allChecksFail = [];
  const episodeSummaries = [];
  const layoutSamples = { target_x: [], target_z: [], place_x: [], place_z: [], force_target: [], obstaclePos: new Set(), distractorPos: new Set(), layouts: [] };
  let camFixedOK = true, camSyncOK = true, camMaxSyncErr = 0;
  const camYawSpans = [], camMaxSteps = [];

  for (let ei = 0; ei < epIds.length; ei++) {
    const epId = epIds[ei];
    const epDir = path.join(epRoot, epId);
    const metaPath = path.join(epDir, 'meta.json');
    const decPath = path.join(epDir, 'decisions.json');
    const sampPath = path.join(epDir, 'samples.jsonl');
    if (!fs.existsSync(metaPath) || !fs.existsSync(decPath) || !fs.existsSync(sampPath)) {
      allChecksFail.push(`${epId}: missing files`);
      continue;
    }
    const metaPre = JSON.parse(fs.readFileSync(metaPath, 'utf8'));
    if (metaPre.views !== 1 || metaPre.fixed_camera.width !== 128 || metaPre.fixed_camera.height !== 128) {
      allChecksFail.push(`${epId}: expected single-view 128x128 meta`);
    }
    if (fs.existsSync(path.join(epDir, 'frames', 'cam1'))) {
      allChecksFail.push(`${epId}: unexpected frames/cam1 in single-view v8 dataset`);
    }
    {
      const fd = path.join(epDir, 'frames', 'cam0');
      const nPng = fs.existsSync(fd) ? fs.readdirSync(fd).filter((x) => x.endsWith('.png')).length : 0;
      if (nPng !== metaPre.frames) allChecksFail.push(`${epId}: frames/cam0 count ${nPng} != frames`);
    }
    const meta = metaPre;
    const dec = JSON.parse(fs.readFileSync(decPath, 'utf8'));
    const arrays = dec.arrays;
    const N = arrays.times.length;
    const taskStart = dec.timeline.task_start_frame;
    // v8 相机检查：位置/高度固定 + 绕竖直轴旋转与底座偏航 q[0] 逐帧一致
    const camBaseYaw = arrays.camera_base_yaw_rad || [];
    const camRotY = arrays.camera_rotation_y_rad || [];
    const camQuat = arrays.camera_quaternion || [];
    const metaCT = meta.camera_tracking || {};
    const camPosOK = meta.fixed_camera.fixed_position === true && meta.fixed_camera.fixed_height === true &&
      metaCT.enabled === true && metaCT.height_fixed === true && metaCT.rotation_only === true &&
      JSON.stringify(meta.fixed_camera.position) === JSON.stringify(firstCamera.position) &&
      JSON.stringify(meta.fixed_camera.look_at) === JSON.stringify(firstCamera.look_at);
    if (!camPosOK) camFixedOK = false;
    let camSyncErr = 0, camRotMin = Infinity, camRotMax = -Infinity, camMaxStepDeg = 0;
    for (let f = 0; f < camBaseYaw.length; f++) {
      camSyncErr = Math.max(camSyncErr, Math.abs(camRotY[f] + camBaseYaw[f]));
      if (camRotY[f] < camRotMin) camRotMin = camRotY[f];
      if (camRotY[f] > camRotMax) camRotMax = camRotY[f];
      if (f > 0) camMaxStepDeg = Math.max(camMaxStepDeg, Math.abs(camRotY[f] - camRotY[f - 1]) * 180 / Math.PI);
    }
    if (camBaseYaw.length !== N || camRotY.length !== N || camQuat.length !== N || camSyncErr > 1e-4) camSyncOK = false;
    if (camSyncErr > camMaxSyncErr) camMaxSyncErr = camSyncErr;
    camYawSpans.push((camRotMax - camRotMin) * 180 / Math.PI);
    camMaxSteps.push(camMaxStepDeg);
    const safety = arrays.safety_target || arrays.safety;
    const safetyMask = arrays.safety_mask;
    const split = meta.split;
    const sampleText = fs.readFileSync(sampPath, 'utf8');
    const sampleLines = sampleText.split('\n').filter((x) => x.length > 0);
    if (sampleLines.length !== meta.sample_count) allChecksFail.push(`${epId}: sample_count mismatch ${sampleLines.length} vs ${meta.sample_count}`);
    if (splitLines[split]) for (const line of sampleLines) splitLines[split].push(line);
    const isTerminal = (f) => !!arrays.is_tail[f] || arrays.phase_keys[f] === 'DONE' || arrays.phase_keys[f] === 'FAILED';

    let called = 0, zeroSlot = 0;
    const safetyVals = [];
    const triggerByAct = [0, 0, 0, 0, 0];
    const minActVals = [];
    let gateOK = true;
    const phaseHist = {};
    for (let f = taskStart; f < N; f++) {
      if (arrays.model2_called[f]) called++; else zeroSlot++;
      if (arrays.safety_mean[f] != null) safetyVals.push(arrays.safety_mean[f]);
      const ph = arrays.phase_keys[f];
      phaseHist[ph] = (phaseHist[ph] || 0) + 1;
      const cm = arrays.safety_act_means[f];
      if (cm) {
        minActVals.push(Math.min(...cm));
        if (!isTerminal(f)) {
          for (let j = 0; j < 5; j++) if (cm[j] < GATE_TH) triggerByAct[j]++;
          const expect = cm.some((m) => m < GATE_TH) ? 1 : 0;
          if (arrays.model2_called[f] !== expect) gateOK = false;
        }
      }
    }
    if (!gateOK) totalGateOK = false;
    const safetyStats = statsOf(safetyVals);
    const donePos = arrays.done_now.reduce((a, b) => a + b, 0);
    totalFrames += N;
    totalSamples += sampleLines.length;
    const taskStepsEp = N - taskStart;
    if (taskStepsEp > maxTaskSteps) maxTaskSteps = taskStepsEp;
    if (N > maxFrameCount) maxFrameCount = N;
    lmaxSet.add(meta.l_max);
    if (meta.l_max !== 160 || taskStepsEp > meta.l_max) lmaxOK = false;
    totalCalled += called;
    totalZero += zeroSlot;
    totalDonePos += donePos;
    totalDoneWithin += arrays.done_within_3s.reduce((a, b) => a + b, 0);
    if (meta.success) successCount++;

    const inst = perInstruction[meta.instruction_id];
    inst.episodes++; inst[split]++;
    inst.frames += N; inst.samples += sampleLines.length;
    if (meta.success) inst.successes++;
    inst.called += called; inst.zero_slot += zeroSlot;
    for (let j = 0; j < 5; j++) inst.trigger_by_actuator[j] += triggerByAct[j];
    inst.t_confirm_sum += meta.t_confirm != null ? meta.t_confirm : 0;

    const init = meta.initial_state || {};
    const initTool = init.tool_actual || init.tool_init || [0, 0, 0];
    const initQ = init.q_init || [0, 0, 0, 0];
    const stId = meta.initial_state_id != null ? meta.initial_state_id : 0;
    const ps = perState[stId];
    ps.episodes++; ps[split]++;
    ps.frames += N; ps.samples += sampleLines.length;
    if (meta.success) ps.successes++;
    ps.called += called; ps.zero_slot += zeroSlot;
    ps.tool_x.push(initTool[0]); ps.tool_y.push(initTool[1]); ps.tool_z.push(initTool[2]);
    ps.q0.push(initQ[0]); ps.q1.push(initQ[1]); ps.q2.push(initQ[2]); ps.q3.push(initQ[3]);
    ps.ik_err.push(init.ik_error_m != null ? init.ik_error_m : 0);
    initSamples.tool_x.push(initTool[0]); initSamples.tool_y.push(initTool[1]); initSamples.tool_z.push(initTool[2]);
    initSamples.q0.push(initQ[0]); initSamples.q1.push(initQ[1]); initSamples.q2.push(initQ[2]); initSamples.q3.push(initQ[3]);
    initSamples.ik_err.push(init.ik_error_m != null ? init.ik_error_m : 0);

    const rz = meta.randomization || {};
    if (rz.object_pos) { layoutSamples.target_x.push(rz.object_pos[0]); layoutSamples.target_z.push(rz.object_pos[2]); }
    if (rz.place) { layoutSamples.place_x.push(rz.place[0]); layoutSamples.place_z.push(rz.place[2]); }
    layoutSamples.force_target.push(rz.force_target);
    if (rz.obstacles) for (const o of rz.obstacles) layoutSamples.obstaclePos.add(o.pos[0].toFixed(4) + ',' + o.pos[2].toFixed(4));
    if (rz.distractors) for (const d of rz.distractors) layoutSamples.distractorPos.add(d.pos[0].toFixed(4) + ',' + d.pos[2].toFixed(4));
    layoutSamples.layouts.push({ ep: meta.episode_id, object_pos: rz.object_pos, place: rz.place, force_target: rz.force_target, obstacles: rz.obstacles, distractors: rz.distractors });

    for (const ph of Object.keys(phaseHist)) phaseHistAll[ph] = (phaseHistAll[ph] || 0) + phaseHist[ph];
    for (let f = 0; f < N; f++) if (arrays.bbox_valid[f]) accPush(bboxVisAcc, arrays.bbox_visible[f]);
    for (let f = taskStart; f < N; f++) {
      if (arrays.safety_mean[f] != null) accPush(safetyMeanAcc, arrays.safety_mean[f]);
      const cm = arrays.safety_act_means[f];
      if (cm) accPush(minActAcc, Math.min(...cm));
      for (let k = 0; k < 12; k++) {
        if (!safetyMask[f][k]) continue;
        for (let j = 0; j < 5; j++) accPush(actAcc[j], safety[f][k][j]);
      }
      if (split === 'train') {
        for (let d = 0; d < 43; d++) accPush(stateAcc[d], arrays.states[f][d]);
        if (!isTerminal(f)) {
          for (let d = 0; d < 9; d++) {
            accPush(actionAcc[d], arrays.action_exec[f][d]);
            const av = Math.abs(arrays.action_exec[f][d]);
            if (av > actionAbsMax[d]) actionAbsMax[d] = av;
          }
        }
      }
    }
    splitEpisodes[split].push(epId);
    episodeSummaries.push({
      episode_id: epId, split, instruction_id: meta.instruction_id,
      initial_state_id: meta.initial_state_id != null ? meta.initial_state_id : null,
      task_type: meta.task_type, target_class: meta.target_class,
      initial_tool: initTool.map((v) => +v.toFixed(4)), initial_q: initQ.map((v) => +v.toFixed(5)),
      success: meta.success, frames: N, samples: sampleLines.length,
      t_confirm: meta.t_confirm, called, zero_slot: zeroSlot, gate_ok: gateOK,
    });
    if ((ei + 1) % 200 === 0) console.log('finalize progress', ei + 1, '/', epIds.length);
  }

  // metadata
  fs.writeFileSync(path.join(DATASET_DIR, 'metadata', 'camera.json'), JSON.stringify(cameraMeta, null, 2));
  fs.writeFileSync(path.join(DATASET_DIR, 'metadata', 'instructions.json'), JSON.stringify(instructions, null, 2));
  fs.writeFileSync(path.join(DATASET_DIR, 'metadata', 'objects.json'), JSON.stringify({
    target_types: targetTypes, obstacle_types: obstacleTypes, distractors: distractorsMeta,
    note: '每条 Episode 目标物体由 instruction_id 决定；若目标与干扰物外观重名（蓝色圆柱体/黄色长方体），该 Episode 隐藏对应干扰物避免目标歧义。',
  }, null, 2));
  const V10_INIT_RANGES = { x: [-0.88, 0.18], y: [0.06, 0.66], z: [-0.41, 0.41] };
  const initialStatesMeta = {
    version: 'v10-broad-pose-varied-obstacles-128-lmax160',
    description: '10 个机械臂初始高度带（y 0.06–0.66m），x/z 覆盖可达桌面全区域；每个高度带内 x/y/z 连续随机；q_init 由 solveIK 求得，夹爪竖直向下。',
    num_states: 10,
    ranges: V10_INIT_RANGES,
    partitions: Array.from({ length: 10 }, (_, id) => {
      const y0 = V10_INIT_RANGES.y[0] + (V10_INIT_RANGES.y[1] - V10_INIT_RANGES.y[0]) * id / 10;
      const y1 = V10_INIT_RANGES.y[0] + (V10_INIT_RANGES.y[1] - V10_INIT_RANGES.y[0]) * (id + 1) / 10;
      const ps = perState[id];
      return {
        state_id: id,
        height_band: { id, y_min: +y0.toFixed(3), y_max: +y1.toFixed(3) },
        bounds: { x: V10_INIT_RANGES.x, y: [+y0.toFixed(3), +y1.toFixed(3)], z: V10_INIT_RANGES.z },
        episodes: ps.episodes, train: ps.train, val: ps.val, test: ps.test, successes: ps.successes,
        tool_actual: { x: statsOf(ps.tool_x), y: statsOf(ps.tool_y), z: statsOf(ps.tool_z) },
        q_init: { q1: statsOf(ps.q0), q2: statsOf(ps.q1), q3: statsOf(ps.q2), q4: statsOf(ps.q3) },
        ik_error_m: statsOf(ps.ik_err),
      };
    }),
    note: 'v10 每条 Episode 记录 initial_state_id（高度带 0–9）/ initial_state.tool_init / tool_actual / q_init；初始 x/z 覆盖可达桌面全区域，y 覆盖 0.06–0.66m 全高度范围；q_init 由 solveIK 求得，qd=0；pick 初始夹爪张开、move 初始夹爪闭合。',
  };
  fs.writeFileSync(path.join(DATASET_DIR, 'metadata', 'initial_states.json'), JSON.stringify(initialStatesMeta, null, 2));

  const stateMean = new Array(43).fill(0), stateStd = new Array(43).fill(0);
  for (let d = 0; d < 43; d++) { stateMean[d] = accResult(stateAcc[d]).mean; stateStd[d] = Math.max(accResult(stateAcc[d]).std, 1e-6); }
  const actionMean = new Array(9).fill(0), actionStd = new Array(9).fill(0);
  for (let d = 0; d < 9; d++) { actionMean[d] = accResult(actionAcc[d]).mean; actionStd[d] = Math.max(accResult(actionAcc[d]).std, 1e-6); }
  fs.writeFileSync(path.join(DATASET_DIR, 'metadata', 'normalization.json'), JSON.stringify({
    source_split: 'train',
    state: { dim: 43, mean: stateMean, std: stateStd },
    action: { dim: 9, mean: actionMean, std: actionStd, abs_max: actionAbsMax, note: '连续量按均值/标准差或 abs_max 归一化；夹爪模式 one-hot 保持 0/1。' },
    safety: { range: [-1, 1], note: '无需归一化' },
    bbox: { format: 'xyxy_normalized', range: [0, 1], width: 128, height: 128 },
    samples: { episodes_train: splitEpisodes.train.length },
  }, null, 2));
  fs.writeFileSync(path.join(DATASET_DIR, 'metadata', 'splits.json'), JSON.stringify({
    split_rule: '按 instruction_id × initial_state_id 分层，每组合 5 条；train 400 / val 50 / test 50（80%/10%/10%）。val 单元为 state_id == instruction_id（10 个组合 × 5 条），test 单元为 state_id == (instruction_id + 5) % 10（10 个组合 × 5 条），其余 80 个组合 × 5 条为 train。',
    train: splitEpisodes.train, val: splitEpisodes.val, test: splitEpisodes.test,
  }, null, 2));
  for (const sp of ['train', 'val', 'test']) {
    fs.writeFileSync(path.join(DATASET_DIR, 'samples', `${sp}_index.jsonl`), splitLines[sp].join('\n') + (splitLines[sp].length ? '\n' : ''));
  }

  // global stats
  const safetyStats = accResult(safetyMeanAcc);
  const actStats = actAcc.map((a) => accResult(a));
  const gateTriggerByAct = [0, 0, 0, 0, 0];
  for (let i = 0; i < 10; i++) for (let j = 0; j < 5; j++) gateTriggerByAct[j] += perInstruction[i].trigger_by_actuator[j];
  const tgtXStats = statsOf(layoutSamples.target_x), tgtZStats = statsOf(layoutSamples.target_z);
  const plcXStats = statsOf(layoutSamples.place_x), plcZStats = statsOf(layoutSamples.place_z);
  const randomizationSummary = {
    target_x: tgtXStats, target_z: tgtZStats,
    place_x: plcXStats, place_z: plcZStats,
    full_reachable_table: {
      target_x_span: +(tgtXStats.max - tgtXStats.min).toFixed(4), target_z_span: +(tgtZStats.max - tgtZStats.min).toFixed(4),
      place_x_span: +(plcXStats.max - plcXStats.min).toFixed(4), place_z_span: +(plcZStats.max - plcZStats.min).toFixed(4),
    },
    force_target: statsOf(layoutSamples.force_target),
    unique_obstacle_positions: layoutSamples.obstaclePos.size,
    unique_distractor_positions: layoutSamples.distractorPos.size,
    layouts_file: 'stats/layouts.json',
    note: 'v10：目标/放置区在全桌面可达区域随机采样；障碍物每 Episode 随机形状/尺寸/位置（大小不一）；初始工具位姿在 x/z 全可达桌面与 y 0.06–0.66m 10 个高度带内随机；相机与 L_MAX=160 沿用 v8。',
  };
  fs.writeFileSync(path.join(DATASET_DIR, 'stats', 'layouts.json'), JSON.stringify(layoutSamples.layouts, null, 2));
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
  const obsBoxW = [], obsBoxD = [], obsBoxH = [], obsCylR = [], obsCylH = [];
  const obsKinds = { box: 0, cylinder: 0 };
  for (const lay of layoutSamples.layouts) {
    for (const o of (lay.obstacles || [])) {
      if (o.kind === 'cylinder') {
        obsKinds.cylinder++;
        obsCylR.push(o.radius); obsCylH.push(o.height);
      } else {
        obsKinds.box++;
        if (o.size) { obsBoxW.push(o.size[0]); obsBoxH.push(o.size[1]); obsBoxD.push(o.size[2]); }
      }
    }
  }
  const obstacleSizeStats = {
    count: obsKinds.box + obsKinds.cylinder,
    kinds: obsKinds,
    box_width: statsOf(obsBoxW), box_depth: statsOf(obsBoxD), box_height: statsOf(obsBoxH),
    cyl_radius: statsOf(obsCylR), cyl_height: statsOf(obsCylH),
  };
  const framesList = episodeSummaries.map((e) => e.frames);
  const samplesList = episodeSummaries.map((e) => e.samples);
  const tConfirmList = episodeSummaries.map((e) => e.t_confirm).filter((v) => v != null);
  const datasetStats = {
    dataset_name: 'pick_place_force_dataset_v10_500ep_broad_pose_varied_obstacles',
    version: 'v10-500ep-broad-pose-varied-obstacles-128-lmax160',
    created_at: new Date().toISOString(),
    episodes: episodeSummaries.length,
    instructions_total: instructions.length,
    instructions_covered: Array.from(new Set(episodeSummaries.map((e) => e.instruction_id))).sort((a, b) => a - b),
    instructions_plan: '10 条固定指令 × 10 个初始高度带 × 每组合 5 条 = 500 条 Episode（v10：宽范围初始末端位姿 + 多样尺寸障碍物 + 全桌面随机可达范围目标/放置区 + 任意方向 move + 128×128 + L_MAX=160）',
    tasks_covered: ['move', 'pick'],
    target_objects_covered: targetTypes.map((t) => t.name),
    obstacles_in_episode: obstacleTypes.map((o) => `${o.id}:${o.name}`),
    frames_total: totalFrames,
    frames_per_episode_stats: statsOf(framesList),
    task_decision_steps_total: totalSamples,
    training_samples_total: totalSamples,
    samples_per_episode_stats: statsOf(samplesList),
    video: { width: 128, height: 128, fps: 4, window_steps: 12, window_sec: 3, color: 'RGB', views: 1, view_ids: ['cam0'], bbox_reference_view: 'cam0', camera_tracking: true, camera_position_fixed: firstCamera.position, camera_look_at_fixed: firstCamera.look_at, camera_rotation: 'vertical-axis rotation synced with robot base yaw q[0] (camera rotation.y = -q[0])' },
    action_dim: 9, state_dim: 43, safety_shape: [12, 5], bbox_dim: 4, l_max: 160, max_task_decision_steps: maxTaskSteps, max_frame_count: maxFrameCount,
    success: successCount === episodeSummaries.length,
    success_count: successCount,
    success_rate: +(successCount / Math.max(1, episodeSummaries.length)).toFixed(4),
    t_confirm_stats: statsOf(tConfirmList),
    phase_histogram: phaseHistAll,
    randomization_summary: randomizationSummary,
    obstacle_size_stats: obstacleSizeStats,
    initial_states: {
      num_states: 10,
      ranges: V10_INIT_RANGES,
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
      threshold: 0.95, rule: 'any_actuator_mean_lt_threshold',
      rule_text: '任一执行器未来12步安全向量均值 < 0.95 → 调用模型2；全部 5 列均值 >= 0.95 → 不调用（默认0动作槽位）',
      actuators: ['J1', 'J2', 'J3', 'J4', 'G'],
      called_steps: totalCalled, uncalled_zero_slot_steps: totalZero,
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
    camera_tracking_stats: { mode: 'fixed_height_top_down_vertical_axis_rotation', position: firstCamera.position, height_m: firstCamera.position[1], look_at_center: firstCamera.look_at, max_sync_error_rad: +camMaxSyncErr.toExponential(3), min_rotation_span_deg: +Math.min(...camYawSpans).toFixed(3), max_rotation_span_deg: +Math.max(...camYawSpans).toFixed(3), avg_rotation_span_deg: +(camYawSpans.reduce((a, b) => a + b, 0) / camYawSpans.length).toFixed(3), max_frame_step_deg: +Math.max(...camMaxSteps).toFixed(3) },
    action_history: { l_max: 160, zero_slot_steps: totalZero, initial_all_zero: true, skipped_steps: 0 },
    done_labels: { done_now_positive_frames: totalDonePos, done_within_3s_positive_frames: totalDoneWithin },
    bbox_visible_stats: accResult(bboxVisAcc),
    per_instruction: Object.fromEntries(Object.keys(perInstruction).map((k) => {
      const v = perInstruction[k]; const ins = instructions.find((x) => x.id === Number(k));
      return [k, {
        instruction_id: Number(k), text: ins ? ins.text : '', task: ins ? ins.task : '',
        target_class: ins ? (targetTypes[ins.target_id] || {}).physics : '',
        episodes: v.episodes, train: v.train, val: v.val, test: v.test,
        frames: v.frames, samples: v.samples, successes: v.successes,
        called: v.called, zero_slot: v.zero_slot,
        mean_t_confirm: v.episodes ? +(v.t_confirm_sum / v.episodes).toFixed(3) : null,
      }];
    })),
  };
  fs.writeFileSync(path.join(DATASET_DIR, 'stats', 'dataset_stats.json'), JSON.stringify(datasetStats, null, 2));

  // validation
  const checks = [];
  const addCheck = (name, pass, detail) => checks.push({ name, pass: !!pass, detail: String(detail) });
  addCheck('episodes_count', episodeSummaries.length === 500, `${episodeSummaries.length}/500`);
  const instOK = Object.keys(perInstruction).every((k) => {
    const v = perInstruction[k]; return v.episodes === 50 && v.train === 40 && v.val === 5 && v.test === 5;
  });
  addCheck('instruction_50_and_split_80_10_10', instOK, JSON.stringify(Object.fromEntries(Object.keys(perInstruction).map((k) => [k, perInstruction[k].episodes]))));
  const stateOK = Object.keys(perState).every((k) => {
    const v = perState[k]; return v.episodes === 50 && v.train === 40 && v.val === 5 && v.test === 5;
  });
  addCheck('state_50_and_split_80_10_10', stateOK, JSON.stringify(Object.fromEntries(Object.keys(perState).map((k) => [k, perState[k].episodes]))));
  const cellCounts = {};
  for (const e of episodeSummaries) {
    const key = `${e.instruction_id}_${e.initial_state_id}`;
    if (!cellCounts[key]) cellCounts[key] = { n: 0, train: 0, val: 0, test: 0 };
    cellCounts[key].n++; cellCounts[key][e.split]++;
  }
  const cellOK = Object.keys(cellCounts).length === 100 && Object.values(cellCounts).every((c) => c.n === 5 && ((c.train === 5 && c.val === 0 && c.test === 0) || (c.val === 5 && c.train === 0 && c.test === 0) || (c.test === 5 && c.train === 0 && c.val === 0)));
  const nTrainCells = Object.values(cellCounts).filter((c) => c.train === 5).length;
  const nValCells = Object.values(cellCounts).filter((c) => c.val === 5).length;
  const nTestCells = Object.values(cellCounts).filter((c) => c.test === 5).length;
  addCheck('instruction_x_state_10_split_80_10_10', cellOK && nTrainCells === 80 && nValCells === 10 && nTestCells === 10, `cells=${Object.keys(cellCounts).length}, cells(train/val/test)=${nTrainCells}/${nValCells}/${nTestCells}, total=${episodeSummaries.length}`);
  addCheck('train_ratio_at_least_80pct', splitEpisodes.train.length / Math.max(1, episodeSummaries.length) >= 0.8, `train=${splitEpisodes.train.length}/${episodeSummaries.length}=${(100 * splitEpisodes.train.length / Math.max(1, episodeSummaries.length)).toFixed(1)}% (val=${splitEpisodes.val.length}, test=${splitEpisodes.test.length})`);
  addCheck('all_success', successCount === episodeSummaries.length, `${successCount}/${episodeSummaries.length}`);
  addCheck('all_sample_counts_match', totalSamples === splitLines.train.length + splitLines.val.length + splitLines.test.length,
    `${totalSamples} = ${splitLines.train.length}+${splitLines.val.length}+${splitLines.test.length}`);
  addCheck('all_episode_files_present', allChecksFail.length === 0, allChecksFail.length ? allChecksFail.slice(0, 5).join(' | ') : 'none');
  addCheck('gate_rule_consistent_all', totalGateOK, 'all episodes: any actuator mean < 0.95 ⇔ model2_called=1 (non-terminal)');
  addCheck('called_steps_present', totalCalled > 0, `model2 called steps=${totalCalled}`);
  addCheck('zero_slot_steps_present', totalZero > 0, `uncalled zero-slot steps=${totalZero}`);
  const uniqueTargetX = new Set(layoutSamples.target_x.map((v) => Number(v).toFixed(4))).size;
  const uniqueTargetZ = new Set(layoutSamples.target_z.map((v) => Number(v).toFixed(4))).size;
  addCheck('layout_randomized', layoutSamples.obstaclePos.size > 500 && uniqueTargetX > 100 && uniqueTargetZ > 100,
    `unique target_x=${uniqueTargetX}, unique target_z=${uniqueTargetZ}, obstacle positions=${layoutSamples.obstaclePos.size}, distractor positions=${layoutSamples.distractorPos.size}`);
  addCheck('initial_state_randomized', initCoverage.unique_tool_positions > episodeSummaries.length * 0.95 && Math.max(...initSamples.ik_err) <= 0.002,
    `unique tool positions=${initCoverage.unique_tool_positions}/${episodeSummaries.length}, max ik err=${Math.max(...initSamples.ik_err)}`);
  addCheck('initial_height_and_table_pose_spread',
    initCoverage.tool_y.min < 0.15 && initCoverage.tool_y.max > 0.55 &&
    initCoverage.tool_x.min < -0.75 && initCoverage.tool_x.max > 0.05 &&
    initCoverage.tool_z.min < -0.25 && initCoverage.tool_z.max > 0.25,
    `tool x[${initCoverage.tool_x.min},${initCoverage.tool_x.max}] y[${initCoverage.tool_y.min},${initCoverage.tool_y.max}] z[${initCoverage.tool_z.min},${initCoverage.tool_z.max}] (unique=${initCoverage.unique_tool_positions})`);
  addCheck('obstacle_sizes_varied',
    obsKinds.box > 0 && obsKinds.cylinder > 0 &&
    obstacleSizeStats.box_height.max - obstacleSizeStats.box_height.min > 0.10 &&
    obstacleSizeStats.box_width.max - obstacleSizeStats.box_width.min > 0.05 &&
    obstacleSizeStats.cyl_height.max - obstacleSizeStats.cyl_height.min > 0.08 &&
    obstacleSizeStats.cyl_radius.max - obstacleSizeStats.cyl_radius.min > 0.02,
    `kinds=${JSON.stringify(obsKinds)} boxH[${obstacleSizeStats.box_height.min},${obstacleSizeStats.box_height.max}] boxW[${obstacleSizeStats.box_width.min},${obstacleSizeStats.box_width.max}] cylH[${obstacleSizeStats.cyl_height.min},${obstacleSizeStats.cyl_height.max}] cylR[${obstacleSizeStats.cyl_radius.min},${obstacleSizeStats.cyl_radius.max}]`);
  addCheck('single_view_128x128', firstCamera.width === 128 && firstCamera.height === 128 && fixedCameras.length === 1 && fixedCameras[0].id === 'cam0', `width=${firstCamera.width}, height=${firstCamera.height}, cameras=${fixedCameras.map((c) => c.id).join(',')}`);
  addCheck('camera_position_height_fixed_all', camFixedOK, `position=${JSON.stringify(firstCamera.position)} height=${firstCamera.position[1]}m, look_at center=${JSON.stringify(firstCamera.look_at)} (all 500 episodes)`);
  addCheck('camera_vertical_axis_rotation_sync_all', camSyncOK, `max |camera_rot_y + base_yaw| = ${camMaxSyncErr.toExponential(3)} rad; rotation span min/avg/max=${Math.min(...camYawSpans).toFixed(1)}°/${(camYawSpans.reduce((a, b) => a + b, 0) / camYawSpans.length).toFixed(1)}°/${Math.max(...camYawSpans).toFixed(1)}°; max frame step=${Math.max(...camMaxSteps).toFixed(1)}°`);
  addCheck('lmax_160_and_history_not_truncated', lmaxOK && lmaxSet.size === 1 && lmaxSet.has(160) && maxTaskSteps <= 160,
    `l_max set=${Array.from(lmaxSet).join(',')}, max task steps=${maxTaskSteps} (<=160), max frames=${maxFrameCount}`);
  addCheck('full_reachable_table_target_place_spans',
    tgtXStats.min < -0.60 && tgtXStats.max > 0.05 && tgtZStats.min < -0.25 && tgtZStats.max > 0.25 &&
    plcXStats.min < -0.60 && plcXStats.max > 0.05 && plcZStats.min < -0.25 && plcZStats.max > 0.25,
    `target x[${tgtXStats.min},${tgtXStats.max}] z[${tgtZStats.min},${tgtZStats.max}] place x[${plcXStats.min},${plcXStats.max}] z[${plcZStats.min},${plcZStats.max}]`);
  const validation = { passed: checks.every((c) => c.pass), checks };
  fs.writeFileSync(path.join(DATASET_DIR, 'stats', 'validation_report.json'), JSON.stringify(validation, null, 2));
  console.log('global validation:', validation.passed ? 'PASS' : 'FAIL', '(' + checks.length + ' checks)');
  checks.filter((c) => !c.pass).forEach((c) => console.log('  FAIL:', c.name, c.detail));
  console.log('totals:', JSON.stringify({
    episodes: episodeSummaries.length, frames: totalFrames, samples: totalSamples, success: successCount,
    called: totalCalled, zeroSlot: totalZero, safetyMean: safetyStats, actuatorMeans: actStats.map((s) => s.mean),
  }));

  // dataset card
  const card = [
    '# 数据集卡片：pick_place_force_dataset_v10_500ep（宽范围初始位姿 + 多样尺寸障碍物）',
    '',
    '- **版本**：v10-500ep-broad-pose-varied-obstacles-128-lmax160（10 条指令 × 10 个初始高度带 × 每组合 5 条 = 500 条 Episode；每条单路 128×128 RGB；L_MAX=160）',
    '- **与旧数据集关系**：独立输出到 `dataset_v10_obstacle_pose/`；旧 `dataset_v0/`–`dataset_v9_phase`、旧模型/训练产物和原有代码均未修改。',
    '- **任务/指令**：10 条固定指令（5 类目标物体 × move / pick），每条指令 50 条 Episode（10 个高度带 × 5 条）。',
    '- **初始状态**：x/z 覆盖可达桌面全区域（x∈' + JSON.stringify(V10_INIT_RANGES.x) + '，z∈' + JSON.stringify(V10_INIT_RANGES.z) + '），y 覆盖桌面到最大可达高度的全区间（' + JSON.stringify(V10_INIT_RANGES.y) + '），按 10 个高度带分层随机；solveIK 求 q_init，夹爪竖直向下，qd=0；拒绝与目标/障碍物重叠的低位初始位姿。',
    '- **障碍物**：每 Episode 随机 5 个障碍物，形状随机 box/cylinder，尺寸随机（box 宽/深 0.03–0.14m、高 0.025–0.18m；cylinder 半径 0.012–0.05m、高 0.03–0.18m），位置随机；5 个随机障碍物 + 2 个干扰物。',
    '- **相机**：与 v8 一致，单相机 cam0 固定在桌面中央高处 ' + JSON.stringify(firstCamera.position) + '，垂直俯视桌面中心，绕竖直轴随底座偏航 q[0] 同步旋转，128×128 RGB @4Hz。',
    '- **Episode 划分**：按 instruction_id × initial_state_id 分层，每组合 5 条；val state==instruction（50），test state==(instruction+5)%10（50），train 400；train/val/test = 400/50/50（80%/10%/10%），无跨 split 泄漏。',
    '- **动作历史 / 状态 / 动作 / 安全矩阵 / 目标框 / 完成标签**：格式与 v8 一致（L_MAX=160，43 维状态，9 维动作，safety [12,5]，bbox [4]，done 标签）。',
    '- **故障/限制**：障碍物仍为静态视觉物体，物理引擎未建模机械臂-障碍物碰撞；全为成功示范；成功标签为仿真规则 bootstrap。',
    '- **文件结构**：metadata/、episodes/ep_XXXXXX/{frames/cam0/, meta.json, decisions.json, samples.jsonl}、samples/{train,val,test}_index.jsonl、stats/{dataset_stats.json, validation_report.json, layouts.json, episode_summaries.json}、dataset_card.md。',
  ].join('\n');
  fs.writeFileSync(path.join(DATASET_DIR, 'dataset_card.md'), card);
  fs.writeFileSync(path.join(DATASET_DIR, 'stats', 'episode_summaries.json'), JSON.stringify(episodeSummaries, null, 2));
  console.log('finalize v10 done');
}

main();
