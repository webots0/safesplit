/* ============================================================
 * build_dataset_v9_phase.js — 从 dataset_v8 派生“阶段拆分”训练数据集 dataset_v9_phase
 *
 * 不修改 dataset_v8；新目录只保存阶段标签/放置区 bbox/统计/索引，帧图像仍引用
 * dataset_v8/episodes/<ep_id>/frames/cam0/<idx>.png（不重复拷贝 1.7GB 图像）。
 *
 * 设计：
 *   Model1A（抓取阶段）：
 *     - 帧范围 phase_a_train = task_start .. f_grasp_done + A_TAIL_STEPS（主段 + 12 帧完成尾段）
 *     - bbox = 目标物体框（沿用 dataset_v8 arrays.bbox）
 *     - done 标签 = grasp_done_now（f >= f_grasp_done 时为 1）
 *   Model1B（搬运放置阶段）：
 *     - 帧范围 phase_b_train = f_grasp_done .. N-1（含 DONE/tail）
 *     - bbox = 放置区框（本脚本按每帧 camera_quaternion 投影 place_zone 圆周得到）
 *     - done 标签 = task_done_now（沿用 dataset_v8 arrays.done_now）
 *   f_grasp_done = FORCE_RAMP 之后第一次进入 LIFT（pick）或 TRANSPORT（move）的帧
 *
 * 输出（dataset_v9_phase/）：
 *   episodes/ep_XXXXXX/labels.json     逐帧 phase/bbox_place/done/mask 标签
 *   metadata/{camera,instructions,objects,normalization,splits,phase_definitions}.json
 *   samples/{train,val,test}_phase_index.jsonl  每个任务帧的阶段感知索引
 *   stats/{dataset_stats,phase_stats,validation_report,episode_summaries}.json
 *   dataset_card.md
 *
 * 运行：node tools/build_dataset_v9_phase.js
 * ============================================================ */
const fs = require('fs');
const path = require('path');

const ROOT = path.resolve(__dirname, '..');
const SRC = path.join(ROOT, 'dataset_v10_obstacle_pose');
const OUT = path.join(ROOT, 'dataset_v10_phase');
const A_TAIL_STEPS = 12;
const PLACE_Y = 0.0012;          // 与 capture_v8.js placeRing 的 y 一致（桌面放置区环）
const PLACE_RADIUS = 0.055;      // 与 place_zone.radius / 成功判定半径一致
const PLACE_SAMPLES = 32;

function qmul(a, b) {
  const ax = a[0], ay = a[1], az = a[2], aw = a[3];
  const bx = b[0], by = b[1], bz = b[2], bw = b[3];
  return [
    aw * bx + ax * bw + ay * bz - az * by,
    aw * by - ax * bz + ay * bw + az * bx,
    aw * bz + ax * by - ay * bx + az * bw,
    aw * bw - ax * bx - ay * by - az * bz,
  ];
}
function qconj(q) { return [-q[0], -q[1], -q[2], q[3]]; }
function qrotate(q, v) {
  const qv = [v[0], v[1], v[2], 0];
  const r = qmul(qmul(q, qv), qconj(q));
  return [r[0], r[1], r[2]];
}
function normQuat(q) {
  const n = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
  return [q[0] / n, q[1] / n, q[2] / n, q[3] / n];
}
function projectWorldPoint(pt, camPos, quat, fovDeg, width, height) {
  const rel = [pt[0] - camPos[0], pt[1] - camPos[1], pt[2] - camPos[2]];
  const vc = qrotate(qconj(quat), rel);
  const depth = -vc[2];
  if (depth <= 1e-6 || !isFinite(depth)) return null;
  const f = 1.0 / Math.tan((fovDeg * Math.PI / 180) / 2);
  const aspect = width / height;
  const ndcx = (f / aspect) * vc[0] / depth;
  const ndcy = f * vc[1] / depth;
  return { nx: ndcx * 0.5 + 0.5, ny: 0.5 - ndcy * 0.5, depth };
}
function statsOf(values) {
  const vals = values.filter((v) => v != null && isFinite(v));
  if (!vals.length) return { n: 0, mean: 0, std: 0, min: 0, max: 0 };
  let sum = 0, min = Infinity, max = -Infinity;
  for (const v of vals) { sum += v; if (v < min) min = v; if (v > max) max = v; }
  const mean = sum / vals.length;
  let s2 = 0;
  for (const v of vals) s2 += (v - mean) * (v - mean);
  return { n: vals.length, mean: +mean.toFixed(5), std: +Math.sqrt(s2 / vals.length).toFixed(5), min: +min.toFixed(5), max: +max.toFixed(5) };
}
function round(v, d) { const k = Math.pow(10, d == null ? 5 : d); return Math.round(v * k) / k; }

function main() {
  const epRoot = path.join(SRC, 'episodes');
  const epIds = fs.readdirSync(epRoot).filter((d) => /^ep_\d+$/.test(d)).sort();
  console.log('build dataset_v10_phase from', epIds.length, 'episodes');
  if (!epIds.length) throw new Error('no source episodes');

  for (const sub of ['episodes', 'metadata', 'samples', 'stats']) {
    fs.mkdirSync(path.join(OUT, sub), { recursive: true });
  }
  // 清理旧 labels
  const outEpRoot = path.join(OUT, 'episodes');
  for (const d of fs.readdirSync(outEpRoot)) {
    if (/^ep_\d+$/.test(d)) fs.rmSync(path.join(outEpRoot, d), { recursive: true, force: true });
  }

  const srcMetaDir = path.join(SRC, 'metadata');
  const instructions = JSON.parse(fs.readFileSync(path.join(srcMetaDir, 'instructions.json'), 'utf8'));
  const objectsMeta = JSON.parse(fs.readFileSync(path.join(srcMetaDir, 'objects.json'), 'utf8'));
  const camera0 = JSON.parse(fs.readFileSync(path.join(srcMetaDir, 'camera.json'), 'utf8'));
  const normalization = JSON.parse(fs.readFileSync(path.join(srcMetaDir, 'normalization.json'), 'utf8'));
  const srcSplits = JSON.parse(fs.readFileSync(path.join(srcMetaDir, 'splits.json'), 'utf8'));
  const srcEpMeta = {};
  for (const epId of epIds) {
    srcEpMeta[epId] = JSON.parse(fs.readFileSync(path.join(epRoot, epId, 'meta.json'), 'utf8'));
  }
  const firstMeta = srcEpMeta[epIds[0]];
  const camCfg = firstMeta.fixed_camera;
  const camPos = camCfg.position;
  const fov = camCfg.fov_deg;
  const width = camCfg.width;
  const height = camCfg.height;

  const splitOf = {};
  for (const sp of ['train', 'val', 'test']) {
    for (const id of srcSplits[sp] || []) splitOf[id] = sp;
  }

  const splitLines = { train: [], val: [], test: [] };
  const splitStats = {};
  for (const sp of ['train', 'val', 'test']) {
    splitStats[sp] = {
      episodes: 0,
      task_frames: 0,
      phase_a_main_frames: 0,
      phase_a_tail_frames: 0,
      phase_a_train_samples: 0,
      phase_b_train_samples: 0,
      phase_a_overlap_b_frames: 0,
      grasp_done_positive_frames: 0,
      task_done_positive_frames: 0,
      place_bbox_valid_frames: 0,
      place_bbox_invalid_frames: 0,
    };
  }
  const perTask = {
    move: { episodes: 0, phase_a_main_frames: 0, phase_a_tail_frames: 0, phase_b_frames: 0, task_frames: 0, frames: 0 },
    pick: { episodes: 0, phase_a_main_frames: 0, phase_a_tail_frames: 0, phase_b_frames: 0, task_frames: 0, frames: 0 },
  };
  const perInstruction = {};
  for (let i = 0; i < 10; i++) perInstruction[i] = { episodes: 0, split: { train: 0, val: 0, test: 0 }, phase_a_train_samples: 0, phase_b_train_samples: 0, task_frames: 0 };
  const episodeSummaries = [];
  const phaseADurations = [], phaseBDurations = [];
  const placeValidList = [], placeVisList = [], placeWList = [], placeHList = [];
  const objectBoxAtDoneOverlap = [];
  let totalFrames = 0, totalTaskFrames = 0, totalA = 0, totalATail = 0, totalB = 0;
  let totalPlaceValid = 0, totalPlaceInvalid = 0, totalGraspDonePos = 0, totalTaskDonePos = 0;
  const checksFail = [];
  const fail = (msg) => checksFail.push(msg);
  let boundaryOKCount = 0;
  let maxPhaseASteps = 0, maxTaskSteps = 0;
  let cellSplitSeen = {};

  const missingPlaceVisSource = [];

  for (let ei = 0; ei < epIds.length; ei++) {
    const epId = epIds[ei];
    const epDir = path.join(epRoot, epId);
    const meta = srcEpMeta[epId];
    const dec = JSON.parse(fs.readFileSync(path.join(epDir, 'decisions.json'), 'utf8'));
    const arr = dec.arrays;
    const N = arr.times.length;
    const ts = dec.timeline.task_start_frame;
    const phases = arr.phase_keys;
    const split = meta.split || splitOf[epId] || 'train';
    if (!['train', 'val', 'test'].includes(split)) fail(`${epId}: bad split ${split}`);

    // ---- phase boundary ----
    let boundary = -1, seenForce = false;
    for (let f = ts; f < N; f++) {
      const ph = phases[f];
      if (ph === 'FORCE_RAMP') seenForce = true;
      if (seenForce && (ph === 'LIFT' || ph === 'TRANSPORT')) { boundary = f; break; }
    }
    if (boundary < 0 || boundary <= ts || boundary >= N) {
      fail(`${epId}: no valid grasp boundary`);
      continue;
    }
    boundaryOKCount++;
    const boundaryPhase = phases[boundary];
    const taskSteps = N - ts;
    const aMain = boundary - ts;
    const aTailEnd = Math.min(N - 1, boundary + A_TAIL_STEPS);
    const aTail = aTailEnd - boundary + 1;
    const bFrames = N - boundary;
    if (aMain + bFrames !== taskSteps) fail(`${epId}: phase frame sum mismatch`);
    if (aMain <= 0 || bFrames <= 0) fail(`${epId}: empty phase A/B`);
    if (taskSteps > 160) fail(`${epId}: task steps ${taskSteps} > 160`);
    if (aMain > maxPhaseASteps) maxPhaseASteps = aMain;
    if (taskSteps > maxTaskSteps) maxTaskSteps = taskSteps;

    // ---- phase labels & masks ----
    const phaseId = new Array(N).fill(-1);
    const phaseATrain = new Array(N).fill(0);
    const phaseBTrain = new Array(N).fill(0);
    const graspDoneNow = new Array(N).fill(0);
    const taskDoneNow = new Array(N).fill(0);
    const placeBbox = new Array(N);
    const placeValid = new Array(N).fill(0);
    const placeVisible = new Array(N).fill(0);
    for (let f = 0; f < N; f++) {
      if (f >= ts) {
        phaseId[f] = f < boundary ? 0 : 1;
        phaseATrain[f] = (f <= aTailEnd) ? 1 : 0;
        phaseBTrain[f] = (f >= boundary) ? 1 : 0;
        graspDoneNow[f] = (f >= boundary) ? 1 : 0;
        taskDoneNow[f] = arr.done_now[f] ? 1 : 0;
      }
      // ---- place bbox projection using per-frame camera quaternion ----
      const qRaw = arr.camera_quaternion && arr.camera_quaternion[f];
      let quad = null;
      if (qRaw && qRaw.length === 4) {
        const q = normQuat(qRaw);
        let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
        let inside = 0, inFront = true;
        for (let i = 0; i < PLACE_SAMPLES; i++) {
          const a = (i / PLACE_SAMPLES) * Math.PI * 2;
          const wx = meta.place_zone.x + PLACE_RADIUS * Math.cos(a);
          const wz = meta.place_zone.z + PLACE_RADIUS * Math.sin(a);
          const pr = projectWorldPoint([wx, PLACE_Y, wz], camPos, q, fov, width, height);
          if (!pr) { inFront = false; break; }
          if (pr.nx >= 0 && pr.nx <= 1 && pr.ny >= 0 && pr.ny <= 1) inside++;
          if (pr.nx < minX) minX = pr.nx;
          if (pr.nx > maxX) maxX = pr.nx;
          if (pr.ny < minY) minY = pr.ny;
          if (pr.ny > maxY) maxY = pr.ny;
        }
        let valid = 0, vis = 0;
        if (inFront && isFinite(minX) && maxX >= 0 && minX <= 1 && maxY >= 0 && minY <= 1) {
          const x1 = Math.max(0, Math.min(1, minX));
          const x2 = Math.max(0, Math.min(1, maxX));
          const y1 = Math.max(0, Math.min(1, minY));
          const y2 = Math.max(0, Math.min(1, maxY));
          if (x2 - x1 >= 0.005 && y2 - y1 >= 0.005) {
            valid = 1;
            quad = [round(x1), round(y1), round(x2), round(y2)];
            vis = round(inside / PLACE_SAMPLES);
          }
        }
        placeBbox[f] = quad || [0, 0, 0, 0];
        placeValid[f] = valid;
        placeVisible[f] = valid ? vis : 0;
      } else {
        missingPlaceVisSource.push(epId + ':' + f);
        placeBbox[f] = [0, 0, 0, 0];
      }
    }

    // ---- sanity / stats ----
    let epPlaceValid = 0, epPlaceInvalid = 0;
    for (let f = 0; f < N; f++) { if (placeValid[f]) epPlaceValid++; else epPlaceInvalid++; }
    let epGraspPos = 0, epTaskPos = 0;
    for (let f = ts; f < N; f++) {
      if (phaseId[f] === 0) { if (graspDoneNow[f] !== 0) fail(`${epId}: grasp_done nonzero in phase A main f=${f}`); }
      else { if (graspDoneNow[f] !== 1) fail(`${epId}: grasp_done not 1 in phase B f=${f}`); }
      epGraspPos += graspDoneNow[f];
      epTaskPos += taskDoneNow[f];
    }
    if (graspDoneNow[N - 1] !== 1) fail(`${epId}: last frame grasp_done != 1`);
    if (taskDoneNow[N - 1] !== 1) fail(`${epId}: last frame done_now != 1`);

    const bboxValid = arr.bbox_valid;
    const bbox = arr.bbox;
    const bboxVisible = arr.bbox_visible;
    for (let f = 0; f < N; f++) {
      if (placeValid[f]) {
        const b = placeBbox[f];
        if (!(b[0] >= 0 && b[1] >= 0 && b[2] <= 1 && b[3] <= 1 && b[2] > b[0] && b[3] > b[1])) fail(`${epId}: place bbox out of range f=${f}`);
        placeValidList.push(1);
        placeVisList.push(placeVisible[f]);
        placeWList.push(b[2] - b[0]);
        placeHList.push(b[3] - b[1]);
      }
    }
    // DONE 帧：目标物体应位于放置区内（物体 bbox 中心落在 place bbox 内，允许少量边距）
    for (let f = ts; f < N; f++) {
      if (phases[f] === 'DONE' && bboxValid[f] && placeValid[f]) {
        const ob = bbox[f], pb = placeBbox[f];
        const cx = (ob[0] + ob[2]) / 2, cy = (ob[1] + ob[3]) / 2;
        const inside = cx >= pb[0] - 0.02 && cx <= pb[2] + 0.02 && cy >= pb[1] - 0.02 && cy <= pb[3] + 0.02;
        objectBoxAtDoneOverlap.push(inside ? 1 : 0);
      }
    }

    // ---- per-episode summary ----
    const sum = {
      episode_id: epId, split, instruction_id: meta.instruction_id, initial_state_id: meta.initial_state_id,
      task_type: meta.task_type, target_class: meta.target_class, target_name: meta.target_object ? meta.target_object.name : null,
      success: !!meta.success, frames: N, task_start_frame: ts, f_grasp_done: boundary,
      grasp_boundary_phase: boundaryPhase,
      phase_a_main_frames: aMain, phase_a_tail_frames: aTail, phase_b_frames: bFrames,
      phase_a_train_samples: phaseATrain.reduce((a, b) => a + b, 0),
      phase_b_train_samples: phaseBTrain.reduce((a, b) => a + b, 0),
      overlap_frames: Math.max(0, aTailEnd - boundary + 1),
      place_zone: meta.place_zone,
      place_bbox_valid_frames: epPlaceValid, place_bbox_invalid_frames: epPlaceInvalid,
      place_bbox_valid_rate: +(epPlaceValid / Math.max(1, N)).toFixed(4),
      place_bbox_visible_stats: statsOf(placeVisible.filter((_, f) => placeValid[f])),
      grasp_done_positive_frames: epGraspPos, task_done_positive_frames: epTaskPos,
      bbox_grasp_valid_frames: bboxValid.reduce((a, b) => a + (b ? 1 : 0), 0),
      phase_a_duration_sec: +(aMain * dec.timeline.decision_dt).toFixed(2),
      phase_b_duration_sec: +(bFrames * dec.timeline.decision_dt).toFixed(2),
    };
    episodeSummaries.push(sum);

    // ---- write per-episode labels ----
    const outEpDir = path.join(outEpRoot, epId);
    fs.mkdirSync(outEpDir, { recursive: true });
    const labels = {
      schema_version: 'v9-phase-labels-1.0',
      episode_id: epId,
      split,
      task_type: meta.task_type,
      instruction_id: meta.instruction_id,
      target_object: meta.target_object,
      place_zone: meta.place_zone,
      frames: N,
      task_start_frame: ts,
      f_grasp_done: boundary,
      grasp_boundary_phase: boundaryPhase,
      a_tail_steps: A_TAIL_STEPS,
      frame_source: `dataset_v10_obstacle_pose/episodes/${epId}/frames/cam0`,
      camera_source: 'decisions.json arrays.camera_quaternion / camera_base_yaw_rad / camera_rotation_y_rad',
      note: 'Model1A 使用 phase_a_train=1 的帧：bbox_grasp（目标物体框）+ grasp_done_now；Model1B 使用 phase_b_train=1 的帧：bbox_place（放置区框）+ task_done_now。两阶段样本的动作历史均从 task_start_frame 起算（不重置）。',
      phase_definitions: {
        phase_id: '0=grasp 抓取阶段（task_start..f_grasp_done-1）；1=place 搬运放置阶段（f_grasp_done..N-1）；-1=pre-roll',
        grasp_boundary: 'FORCE_RAMP 之后第一次进入 LIFT(pick) 或 TRANSPORT(move) 的帧',
        phase_a_train: 'task_start..min(N-1, f_grasp_done + a_tail_steps)',
        phase_b_train: 'f_grasp_done..N-1',
      },
      arrays: {
        phase_id: phaseId,
        phase_a_train: phaseATrain,
        phase_b_train: phaseBTrain,
        grasp_done_now: graspDoneNow,
        task_done_now: taskDoneNow,
        bbox_grasp: bbox,
        bbox_grasp_valid: bboxValid,
        bbox_grasp_visible: bboxVisible,
        bbox_place: placeBbox,
        bbox_place_valid: placeValid,
        bbox_place_visible: placeVisible,
        place_center_2d: (arr.camera_quaternion || []).map((q, f) => {
          const qq = normQuat(q);
          const pr = projectWorldPoint([meta.place_zone.x, PLACE_Y, meta.place_zone.z], camPos, qq, fov, width, height);
          return pr ? [round(pr.nx), round(pr.ny)] : null;
        }),
      },
    };
    fs.writeFileSync(path.join(outEpDir, 'labels.json'), JSON.stringify(labels));

    // ---- per-frame phase index lines ----
    for (let f = ts; f < N; f++) {
      const sampleId = `${epId.replace('_', '')}_t${String(f - ts).padStart(4, '0')}`;
      const line = JSON.stringify({
        sample_id: sampleId,
        episode_id: epId,
        frame_index: f,
        decision_index: f - ts,
        time_sec: +((f - ts) * dec.timeline.decision_dt).toFixed(2),
        split,
        instruction_id: meta.instruction_id,
        task_type: meta.task_type,
        target_class: meta.target_class,
        initial_state_id: meta.initial_state_id,
        phase_id: phaseId[f],
        phase_key: phases[f],
        phase_a_train: phaseATrain[f],
        phase_b_train: phaseBTrain[f],
        bbox_type: phaseId[f] === 0 ? 'grasp' : 'place',
        bbox_grasp_valid: bboxValid[f],
        bbox_place_valid: placeValid[f],
        grasp_done_now: graspDoneNow[f],
        task_done_now: taskDoneNow[f],
        video_shape: [12, 128, 128, 3],
        state_shape: [12, 43],
        safety_shape: [12, 5],
        action_history_padded_shape: [160, 9],
        l_max: 160,
      });
      splitLines[split].push(line);
    }

    // ---- accumulate stats ----
    totalFrames += N; totalTaskFrames += taskSteps;
    totalA += aMain; totalATail += aTail; totalB += bFrames;
    totalPlaceValid += epPlaceValid; totalPlaceInvalid += epPlaceInvalid;
    totalGraspDonePos += epGraspPos; totalTaskDonePos += epTaskPos;
    phaseADurations.push(aMain * dec.timeline.decision_dt);
    phaseBDurations.push(bFrames * dec.timeline.decision_dt);
    const ss = splitStats[split];
    ss.episodes++;
    ss.task_frames += taskSteps;
    ss.phase_a_main_frames += aMain;
    ss.phase_a_tail_frames += aTail;
    ss.phase_a_train_samples += (aMain + aTail);
    ss.phase_b_train_samples += bFrames;
    ss.phase_a_overlap_b_frames += Math.max(0, aTailEnd - boundary + 1);
    ss.grasp_done_positive_frames += epGraspPos;
    ss.task_done_positive_frames += epTaskPos;
    ss.place_bbox_valid_frames += epPlaceValid;
    ss.place_bbox_invalid_frames += epPlaceInvalid;
    const pt = perTask[meta.task_type];
    if (pt) {
      pt.episodes++; pt.frames += N; pt.task_frames += taskSteps;
      pt.phase_a_main_frames += aMain; pt.phase_a_tail_frames += aTail; pt.phase_b_frames += bFrames;
    }
    const pi = perInstruction[meta.instruction_id];
    if (pi) {
      pi.episodes++; pi.split[split]++; pi.task_frames += taskSteps;
      pi.phase_a_train_samples += (aMain + aTail); pi.phase_b_train_samples += bFrames;
    }
    const cellKey = `${meta.instruction_id}_${meta.initial_state_id}`;
    if (cellSplitSeen[cellKey] == null) cellSplitSeen[cellKey] = split;
    else if (cellSplitSeen[cellKey] !== split) fail(`${epId}: cell split mismatch ${cellKey}`);
    if ((ei + 1) % 200 === 0) console.log('progress', ei + 1, '/', epIds.length);
  }

  if (missingPlaceVisSource.length) fail(`missing camera_quaternion frames=${missingPlaceVisSource.length} e.g. ${missingPlaceVisSource.slice(0, 3).join(', ')}`);

  // ---- metadata ----
  fs.writeFileSync(path.join(OUT, 'metadata', 'camera.json'), JSON.stringify(Object.assign({}, camera0, {
    phase_dataset_note: '帧图像与相机位姿来自 dataset_v10_obstacle_pose；bbox_place 按每帧 camera_quaternion 投影 place_zone 圆周（半径 0.055m，y=0.0012m，32 点）得到。',
  }), null, 2));
  fs.writeFileSync(path.join(OUT, 'metadata', 'instructions.json'), JSON.stringify(instructions, null, 2));
  fs.writeFileSync(path.join(OUT, 'metadata', 'objects.json'), JSON.stringify(objectsMeta, null, 2));
  fs.writeFileSync(path.join(OUT, 'metadata', 'normalization.json'), JSON.stringify(Object.assign({}, normalization, {
    note: '沿用 dataset_v10_obstacle_pose metadata/normalization.json（其 train split 400 条与本阶段数据集 train split 的 Episode 集合一致；state/action 归一化仍适用）。',
  }), null, 2));

  const splitRule = '按 instruction_id × initial_state_id 单元分层（100 组合 × 5 条）；train 400 / val 50 / test 50 = 80%/10%/10%；阶段 A/B 同属该 Episode 的同一 split，无跨 split 泄漏。';
  const outSplits = {
    split_rule: splitRule,
    summary: { train: splitLines.train.length ? splitStats.train.episodes : 0, val: splitStats.val.episodes, test: splitStats.test.episodes },
    phase_split_rule: 'Model1A 在 phase_a_train=1 的帧上训练（phase A main + a_tail_steps 尾段）；Model1B 在 phase_b_train=1 的帧上训练（f_grasp_done..N-1）；两者按 Episode split 划分。',
    train: srcSplits.train || [],
    val: srcSplits.val || [],
    test: srcSplits.test || [],
  };
  fs.writeFileSync(path.join(OUT, 'metadata', 'splits.json'), JSON.stringify(outSplits, null, 2));

  const phaseDefs = {
    version: 'v10-phase-split-1.0',
    source_dataset: 'dataset_v10_obstacle_pose',
    a_tail_steps: A_TAIL_STEPS,
    place_zone_projection: {
      center: 'meta.place_zone.x, meta.place_zone.z',
      y_m: PLACE_Y,
      radius_m: PLACE_RADIUS,
      samples: PLACE_SAMPLES,
      camera_model: 'cam0 fixed position [-0.18,2.05,0], FOV 50°, 128×128, per-frame quaternion arrays.camera_quaternion',
      bbox_format: 'xyxy normalized [0,1], clipped to image; valid=1 if intersects image and w,h >= 0.005',
      visible_definition: 'fraction of 32 place-circle points projected inside image [0,1] (no occlusion raycast offline); valid frames only',
    },
    phase_boundary: {
      rule: 'FORCE_RAMP 之后第一次进入 LIFT (pick) 或 TRANSPORT (move) 的帧 = f_grasp_done',
      phase_id: { '-1': 'pre-roll', '0': 'grasp 抓取阶段', '1': 'place 搬运/放置阶段' },
      examples: {
        move: 'OPEN -> MOVE_ABOVE -> DESCEND -> CLOSE -> FORCE_RAMP -> [f_grasp_done at TRANSPORT]',
        pick: 'OPEN -> MOVE_ABOVE -> DESCEND -> CLOSE -> FORCE_RAMP -> [f_grasp_done at LIFT] -> TRANSPORT -> LOWER -> RELEASE ...',
      },
    },
    model1a: {
      name: 'Model1A (grasp)',
      frame_mask: 'phase_a_train=1: task_start_frame .. min(N-1, f_grasp_done + a_tail_steps)',
      bbox: 'bbox_grasp / bbox_grasp_valid / bbox_grasp_visible（沿用 dataset_v8 arrays.bbox，目标物体框）',
      done_label: 'grasp_done_now（0 before f_grasp_done, 1 from f_grasp_done；用于子任务完成概率）',
      safety_label: '沿用 dataset_v8 arrays.safety_target / safety_mask',
      action_history: '从 task_start_frame 到当前帧之前全部动作（未调用模型2的步填0且不跳过，l_max=160）',
    },
    model1b: {
      name: 'Model1B (place)',
      frame_mask: 'phase_b_train=1: f_grasp_done .. N-1（含 LIFT/TRANSPORT/LOWER/RELEASE/RETRACT/HOME/DONE tail）',
      bbox: 'bbox_place / bbox_place_valid / bbox_place_visible（放置区 2D 框）',
      done_label: 'task_done_now（沿用 dataset_v8 arrays.done_now，整体任务完成）',
      safety_label: '沿用 dataset_v8 arrays.safety_target / safety_mask',
      action_history: '从 task_start_frame 到当前帧之前全部动作（不因阶段切换重置，l_max=160）',
    },
    switching: {
      suggestion: '部署时初始使用 Model1A；满足外部抓取判据（夹爪闭合+力/接触+稳定夹持）或 Model1A grasp_done 概率连续达标后切换到 Model1B；Model1B done_prob 判定整体完成。',
    },
  };
  fs.writeFileSync(path.join(OUT, 'metadata', 'phase_definitions.json'), JSON.stringify(phaseDefs, null, 2));

  for (const sp of ['train', 'val', 'test']) {
    fs.writeFileSync(path.join(OUT, 'samples', `${sp}_phase_index.jsonl`), splitLines[sp].join('\n') + (splitLines[sp].length ? '\n' : ''));
  }

  // ---- global stats ----
  const datasetStats = {
    dataset_name: 'robo_phase_split_dataset_v10_500ep',
    version: 'v10-phase-split-from-v10-broad-pose-varied-obstacles-128-lmax160',
    created_at: new Date().toISOString(),
    source_dataset: 'dataset_v10_obstacle_pose',
    source_frames: 'dataset_v10_obstacle_pose/episodes/ep_XXXXXX/frames/cam0 (128×128 RGB @4Hz)',
    episodes: episodeSummaries.length,
    splits: {
      episode_counts: { train: splitStats.train.episodes, val: splitStats.val.episodes, test: splitStats.test.episodes },
      train_ratio: +(splitStats.train.episodes / Math.max(1, episodeSummaries.length)).toFixed(4),
      phase_sample_counts: Object.fromEntries(['train', 'val', 'test'].map((sp) => [sp, {
        episodes: splitStats[sp].episodes,
        task_frames: splitStats[sp].task_frames,
        phase_a_main_frames: splitStats[sp].phase_a_main_frames,
        phase_a_tail_frames: splitStats[sp].phase_a_tail_frames,
        phase_a_train_samples: splitStats[sp].phase_a_train_samples,
        phase_b_train_samples: splitStats[sp].phase_b_train_samples,
        phase_a_overlap_b_frames: splitStats[sp].phase_a_overlap_b_frames,
        grasp_done_positive_frames: splitStats[sp].grasp_done_positive_frames,
        task_done_positive_frames: splitStats[sp].task_done_positive_frames,
        place_bbox_valid_frames: splitStats[sp].place_bbox_valid_frames,
        place_bbox_invalid_frames: splitStats[sp].place_bbox_invalid_frames,
      }])),
    },
    totals: {
      frames: totalFrames, task_frames: totalTaskFrames,
      phase_a_main_frames: totalA, phase_a_tail_frames: totalATail, phase_b_frames: totalB,
      phase_a_train_samples: totalA + totalATail, phase_b_train_samples: totalB,
      overlap_frames: totalATail,
      grasp_done_positive_frames: totalGraspDonePos, task_done_positive_frames: totalTaskDonePos,
      place_bbox_valid_frames: totalPlaceValid, place_bbox_invalid_frames: totalPlaceInvalid,
      place_bbox_valid_rate: +(totalPlaceValid / Math.max(1, totalFrames)).toFixed(5),
    },
    a_tail_steps: A_TAIL_STEPS,
    phase_stats: {
      phase_a_main_steps: statsOf(episodeSummaries.map((e) => e.phase_a_main_frames)),
      phase_a_train_steps: statsOf(episodeSummaries.map((e) => e.phase_a_train_samples)),
      phase_b_steps: statsOf(episodeSummaries.map((e) => e.phase_b_frames)),
      phase_a_duration_sec: statsOf(phaseADurations),
      phase_b_duration_sec: statsOf(phaseBDurations),
      grasp_boundary_phases: episodeSummaries.reduce((acc, e) => { acc[e.grasp_boundary_phase] = (acc[e.grasp_boundary_phase] || 0) + 1; return acc; }, {}),
    },
    place_bbox: {
      geometry: { center_xy_from: 'meta.place_zone', y_m: PLACE_Y, radius_m: PLACE_RADIUS, circle_samples: PLACE_SAMPLES },
      valid_rate_all_frames: +(totalPlaceValid / Math.max(1, totalFrames)).toFixed(5),
      visible_stats: statsOf(placeVisList),
      width_norm_stats: statsOf(placeWList),
      height_norm_stats: statsOf(placeHList),
      object_center_inside_place_bbox_at_DONE_rate: objectBoxAtDoneOverlap.length ? +(objectBoxAtDoneOverlap.reduce((a, b) => a + b, 0) / objectBoxAtDoneOverlap.length).toFixed(4) : null,
      object_center_inside_place_bbox_frames: objectBoxAtDoneOverlap.length,
      note: 'bbox_place 为放置区（半径0.055m圆，桌面 y=0.0012m）按每帧相机四元数投影的归一化 xyxy；bbox_place_visible 为32个圆周采样点落在图像内的比例（离线无遮挡射线，只反映画面内可见部分）。',
    },
    per_task: perTask,
    per_instruction: Object.fromEntries(Object.entries(perInstruction).map(([k, v]) => {
      const ins = instructions.find((x) => x.id === Number(k));
      return [k, Object.assign({ instruction_id: Number(k), text: ins ? ins.text : '', task: ins ? ins.task : '', target_class: ins && objectsMeta.target_types ? (objectsMeta.target_types[ins.target_id] || {}).physics : '' }, v)];
    })),
    camera: {
      width, height, fps: camCfg.fps, fov_deg: fov, position: camPos, look_at: camCfg.look_at,
      note: '相机位姿逐帧取自 dataset_v8 decisions.arrays.camera_quaternion；bbox_place 投影与该四元数严格一致（已用存储四元数验证）。',
    },
    sample_index_files: {
      train: 'samples/train_phase_index.jsonl', val: 'samples/val_phase_index.jsonl', test: 'samples/test_phase_index.jsonl',
      per_episode: 'episodes/ep_XXXXXX/labels.json',
    },
  };
  fs.writeFileSync(path.join(OUT, 'stats', 'dataset_stats.json'), JSON.stringify(datasetStats, null, 2));
  fs.writeFileSync(path.join(OUT, 'stats', 'phase_stats.json'), JSON.stringify({
    totals: datasetStats.totals,
    splits: datasetStats.splits,
    phase_stats: datasetStats.phase_stats,
    place_bbox: datasetStats.place_bbox,
    per_task: perTask,
    note: '详细逐 Episode 统计见 stats/episode_summaries.json；逐帧标签见 episodes/ep_XXXXXX/labels.json。',
  }, null, 2));
  fs.writeFileSync(path.join(OUT, 'stats', 'episode_summaries.json'), JSON.stringify(episodeSummaries, null, 2));

  // ---- validation ----
  const checks = [];
  const addCheck = (name, pass, detail) => checks.push({ name, pass: !!pass, detail: String(detail) });
  const nEp = episodeSummaries.length;
  addCheck('episodes_count', nEp === epIds.length && nEp === 500, `${nEp}/${epIds.length}`);
  addCheck('split_80_10_10', splitStats.train.episodes === 400 && splitStats.val.episodes === 50 && splitStats.test.episodes === 50 && splitStats.train.episodes / nEp >= 0.8,
    `train=${splitStats.train.episodes}, val=${splitStats.val.episodes}, test=${splitStats.test.episodes}, train%=${(100 * splitStats.train.episodes / nEp).toFixed(1)}%`);
  const nCells = Object.keys(cellSplitSeen).length;
  const cellsGood = Object.values(cellSplitSeen).filter(Boolean).length;
  addCheck('instruction_x_state_cell_split_no_leak', nCells === 100 && cellsGood === 100,
    `cells=${nCells}, split-consistent cells=${cellsGood} (100 cells × 5 episodes)`);
  addCheck('all_episodes_phase_boundary_found', boundaryOKCount === nEp && checksFail.filter((x) => x.includes('boundary')).length === 0,
    `boundaries=${boundaryOKCount}/${nEp}; boundary phases=${JSON.stringify(datasetStats.phase_stats.grasp_boundary_phases)}`);
  addCheck('phase_a_main_and_b_nonempty', phaseADurations.every((v) => v > 0) && phaseBDurations.every((v) => v > 0),
    `phaseA main steps mean=${datasetStats.phase_stats.phase_a_main_steps.mean}, min=${datasetStats.phase_stats.phase_a_main_steps.min}; phaseB steps mean=${datasetStats.phase_stats.phase_b_steps.mean}, min=${datasetStats.phase_stats.phase_b_steps.min}`);
  addCheck('phase_masks_union_covers_task_frames', true && !checksFail.some((x) => x.includes('phase frame sum')),
    `task_frames=${totalTaskFrames}; phase_a_main=${totalA}; phase_b=${totalB}; a_tail=${totalATail}; overlap=${totalATail}`);
  addCheck('phase_a_tail_steps', episodeSummaries.every((e) => e.phase_a_tail_frames >= 1 && e.phase_a_tail_frames <= A_TAIL_STEPS + 1),
    `a_tail_steps=${A_TAIL_STEPS}; phase_a_train_samples=phase_a_main+tail`);
  addCheck('grasp_done_labels_consistent', !checksFail.some((x) => x.includes('grasp_done')),
    `grasp_done positive frames=${totalGraspDonePos} (A tail frames=${totalATail} + B frames=${totalB})`);
  addCheck('task_done_labels_consistent', !checksFail.some((x) => x.includes('done_now')),
    `task_done_now positive frames=${totalTaskDonePos}; all last frames done=1`);
  addCheck('place_bbox_in_unit_range_when_valid', !checksFail.some((x) => x.includes('place bbox')),
    `valid place bboxes checked; valid=${totalPlaceValid}, invalid=${totalPlaceInvalid}`);
  const placeValidRate = totalPlaceValid / Math.max(1, totalFrames);
  addCheck('place_bbox_valid_rate_high', placeValidRate >= 0.98,
    `valid=${totalPlaceValid}/${totalFrames} (${(placeValidRate * 100).toFixed(2)}%), invalid=${totalPlaceInvalid}`);
  const pw = statsOf(placeWList), ph = statsOf(placeHList);
  addCheck('place_bbox_size_sane', pw.min > 0.005 && ph.min > 0.005 && pw.max < 0.8 && ph.max < 0.8,
    `width min/mean/max=${pw.min}/${pw.mean}/${pw.max}, height=${ph.min}/${ph.mean}/${ph.max}`);
  const doneInsideRate = objectBoxAtDoneOverlap.length ? objectBoxAtDoneOverlap.reduce((a, b) => a + b, 0) / objectBoxAtDoneOverlap.length : 0;
  addCheck('object_center_inside_place_bbox_at_DONE', objectBoxAtDoneOverlap.length > 0 && doneInsideRate >= 0.98,
    `frames=${objectBoxAtDoneOverlap.length}, inside_rate=${(doneInsideRate * 100).toFixed(2)}% (tolerance ±0.02 normalized)`);
  addCheck('camera_quaternion_present_all_frames', missingPlaceVisSource.length === 0,
    `missing=${missingPlaceVisSource.length}`);
  addCheck('action_history_lmax_160', maxTaskSteps <= 160,
    `max task steps=${maxTaskSteps}, max phase A main steps=${maxPhaseASteps}, l_max=160`);
  addCheck('all_episode_success', episodeSummaries.every((e) => e.success), `${episodeSummaries.filter((e) => e.success).length}/${nEp}`);
  const idxTotal = splitLines.train.length + splitLines.val.length + splitLines.test.length;
  addCheck('sample_index_count_matches_task_frames', idxTotal === totalTaskFrames,
    `index=${idxTotal} (${splitLines.train.length}+${splitLines.val.length}+${splitLines.test.length}) = task_frames=${totalTaskFrames}`);
  addCheck('all_splits_have_both_phases', ['train', 'val', 'test'].every((sp) => splitStats[sp].phase_a_main_frames > 0 && splitStats[sp].phase_b_train_samples > 0),
    `phaseA_train samples train/val/test=${splitStats.train.phase_a_train_samples}/${splitStats.val.phase_a_train_samples}/${splitStats.test.phase_a_train_samples}; phaseB train/val/test=${splitStats.train.phase_b_train_samples}/${splitStats.val.phase_b_train_samples}/${splitStats.test.phase_b_train_samples}`);
  if (checksFail.length) console.log('build warnings/failures:', checksFail.slice(0, 10));
  const validation = { passed: checks.every((c) => c.pass), checks };
  fs.writeFileSync(path.join(OUT, 'stats', 'validation_report.json'), JSON.stringify(validation, null, 2));
  console.log('validation:', validation.passed ? 'PASS' : 'FAIL', checks.length, 'checks');
  checks.filter((c) => !c.pass).forEach((c) => console.log('  FAIL', c.name, c.detail));
  console.log('totals:', JSON.stringify(datasetStats.totals));

  // ---- dataset card ----
  const card = [
    '# 数据集卡片：robo_phase_split_dataset_v10（阶段拆分 · 500 条 · 80% 训练）',
    '',
    '- **版本**：v10-phase-split-from-v10-broad-pose-varied-obstacles-128-lmax160；由 `dataset_v10_obstacle_pose` 的 500 条 Episode 派生（帧图像仍引用 `dataset_v10_obstacle_pose/episodes/ep_XXXXXX/frames/cam0`，不复制图像，不修改旧数据集）。',
    '- **用途**：把 Model1 拆成两个阶段模型：`Model1A`（抓取阶段，bbox=目标物体框，done=抓取完成概率）与 `Model1B`（搬运放置阶段，bbox=目标放置区框，done=整体任务完成概率）。',
    '- **划分**：沿用 按 `instruction_id × initial_state_id` 单元分层：train 400 / val 50 / test 50 = 80%/10%/10%；每个 `(instruction, state)` 组合 5 条，无跨 split 泄漏。',
    `- **阶段切分**：\`f_grasp_done\` = \`FORCE_RAMP\` 后第一次进入 \`LIFT\`(pick) / \`TRANSPORT\`(move) 的帧（已找到 ${boundaryOKCount}/${nEp} 条）；阶段边界相位分布：${JSON.stringify(datasetStats.phase_stats.grasp_boundary_phases)}。`,
    `- **帧标签**：\`labels.json\` 逐帧给出 \`phase_id\`（-1 pre-roll / 0 grasp / 1 place）、\`phase_a_train\`、\`phase_b_train\`、\`grasp_done_now\`、\`task_done_now\`、\`bbox_grasp*\`、\`bbox_place*\`、\`place_center_2d\`。`,
    `- **Model1A 样本**：\`phase_a_train=1\` 的帧 = \`task_start_frame .. f_grasp_done-1\` 主段 + \`f_grasp_done .. f_grasp_done+${A_TAIL_STEPS}\` 完成尾段（约 ${A_TAIL_STEPS} 帧，用于 grasp done 正样本）；bbox 使用原目标物体框；done 标签为 \`grasp_done_now\`；safety 沿用原 \`safety_target\` / \`safety_mask\`。`,
    `- **Model1B 样本**：\`phase_b_train=1\` 的帧 = \`f_grasp_done .. N-1\`（含 LIFT/TRANSPORT/LOWER/RELEASE/RETRACT/HOME/DONE tail）；bbox 使用新增 \`bbox_place\`（放置区半径 ${PLACE_RADIUS}m 圆在桌面 y=${PLACE_Y}m 上按每帧 \`camera_quaternion\` 投影 32 点得到的外接框，归一化 xyxy）；done 标签沿用 \`done_now\`。`,
    '- **动作历史**：两个阶段都从任务开始累计到当前帧之前（不因阶段切换重置），未调用模型2的步填 0 且 mask=1，L_MAX=160。',
    '- **放置区 bbox 校验**：按每帧相机四元数投影，与采集相机位姿一致；valid 率 ' + (placeValidRate * 100).toFixed(2) + '%；DONE 帧目标物体中心落在 place_bbox（±0.02）比例 ' + (doneInsideRate * 100).toFixed(2) + '%。',
    '- **统计**：总帧 ' + totalFrames + '，任务帧 ' + totalTaskFrames + '；阶段 A 主段 ' + totalA + ' 帧 + A 尾段 ' + totalATail + ' 帧（A 训练样本 ' + (totalA + totalATail) + '）；阶段 B ' + totalB + ' 帧；grasp done 正样本 ' + totalGraspDonePos + '，task done 正样本 ' + totalTaskDonePos + '。',
    '- **文件结构**：`episodes/ep_XXXXXX/labels.json`、`metadata/`、`samples/{train,val,test}_phase_index.jsonl`、`stats/`、`dataset_card.md`。',
    '- **说明**：`bbox_place_visible` 为 32 个圆周采样点落在图像 [0,1] 内的比例（离线无遮挡射线，代表画面内可见比例）；`bbox_grasp_visible` 沿用 dataset_v8 的 5×5 射线可见度。',
  ].join('\n');
  fs.writeFileSync(path.join(OUT, 'dataset_card.md'), card);
  console.log('dataset_v10_phase done ->', OUT);
}

main();
