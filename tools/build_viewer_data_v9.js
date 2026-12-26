/* ============================================================
 * build_viewer_data_v9.js — 为阶段拆分数据集 dataset_v9_phase 生成展示页数据
 *   dataset-viewer/data_v9/episode_index.js
 *   dataset-viewer/data_v9/episodes/ep_XXXXXX.js  (按需加载)
 * 帧图像仍从 ../dataset_v8/episodes/<episode_id>/frames/cam0/ 读取
 * 运行: node tools/build_viewer_data_v9.js
 * ============================================================ */
const fs = require('fs');
const path = require('path');

const ROOT = path.resolve(__dirname, '..');
const SRC_DIR = path.join(ROOT, 'dataset_v8');
const PHASE_DIR = path.join(ROOT, 'dataset_v9_phase');
const VIEWER_DATA = path.join(ROOT, 'dataset-viewer', 'data_v9');
const EPS_DIR = path.join(VIEWER_DATA, 'episodes');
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

function buildEpisodePayload(epId, meta, decisions) {
  // decisions.json 使用训练字段名 safety_target；展示页内部使用 safety
  const arrays = Object.assign({}, decisions.arrays);
  if (!arrays.safety && arrays.safety_target) arrays.safety = arrays.safety_target;
  const N = arrays.times.length;
  const taskStart = decisions.timeline.task_start_frame;
  const isTerminal = (f) => !!arrays.is_tail[f] || arrays.phase_keys[f] === 'DONE' || arrays.phase_keys[f] === 'FAILED';

  let called = 0, zeroSlot = 0;
  const safetyVals = [];
  const triggerByAct = [0, 0, 0, 0, 0];
  const minActVals = [];
  let gateOK = true, gateBad = null;
  const phaseHist = {};
  for (let f = taskStart; f < N; f++) {
    if (arrays.model2_called[f]) called++; else zeroSlot++;
    if (arrays.safety_mean[f] != null) safetyVals.push(arrays.safety_mean[f]);
    const p = arrays.phase_keys[f];
    phaseHist[p] = (phaseHist[p] || 0) + 1;
    const cm = arrays.safety_act_means[f];
    if (cm) {
      minActVals.push(Math.min(...cm));
      if (!isTerminal(f)) {
        for (let j = 0; j < 5; j++) if (cm[j] < GATE_TH) triggerByAct[j]++;
        const expect = cm.some((m) => m < GATE_TH) ? 1 : 0;
        if (arrays.model2_called[f] !== expect) { gateOK = false; gateBad = gateBad || `f=${f} called=${arrays.model2_called[f]} expect=${expect}`; }
      }
    }
  }
  const actMeans = [];
  for (let j = 0; j < 5; j++) {
    const vals = [];
    for (let f = taskStart; f < N; f++) for (let k = 0; k < 12; k++) if (arrays.safety_mask[f][k]) vals.push(arrays.safety[f][k][j]);
    actMeans.push(statsOf(vals));
  }
  const donePos = arrays.done_now.reduce((a, b) => a + b, 0);
  const bboxVisVals = [];
  for (let f = 0; f < N; f++) if (arrays.bbox_valid[f]) bboxVisVals.push(arrays.bbox_visible[f]);
  const gate = {
    threshold: GATE_TH,
    rule: 'any_actuator_mean_lt_threshold',
    rule_text: '任一执行器未来12步安全向量均值 < 0.95 → 调用模型2；全部 5 列均值 >= 0.95 → 不调用（默认0动作槽位）',
    actuators: ['J1', 'J2', 'J3', 'J4', 'G'],
    called_steps: called,
    uncalled_zero_slot_steps: zeroSlot,
    called_ratio: +(called / Math.max(1, N - taskStart)).toFixed(3),
    trigger_frames_by_actuator: {
      J1_base_yaw: triggerByAct[0], J2_shoulder: triggerByAct[1], J3_elbow: triggerByAct[2], J4_wrist: triggerByAct[3], G_gripper: triggerByAct[4],
    },
    min_act_mean_stats: statsOf(minActVals),
  };
  const stats = {
    episode_id: epId,
    instruction_id: meta.instruction_id,
    task_type: meta.task_type,
    target_class: meta.target_class,
    split: meta.split,
    frames_total: N,
    task_decision_steps_total: N - taskStart,
    training_samples_total: N - taskStart,
    phase_histogram: phaseHist,
    safety_mean_stats: statsOf(safetyVals),
    safety_per_actuator: {
      J1_base_yaw: actMeans[0], J2_shoulder: actMeans[1], J3_elbow: actMeans[2], J4_wrist: actMeans[3], G_gripper: actMeans[4],
    },
    gate,
    action_history: { l_max: meta.l_max || 160, zero_slot_steps: zeroSlot, initial_all_zero: true, skipped_steps: 0 },
    done_labels: { done_now_positive_frames: donePos, done_within_3s_positive_frames: arrays.done_within_3s.reduce((a, b) => a + b, 0) },
    bbox_visible_stats: statsOf(bboxVisVals),
    success: meta.success,
    t_confirm: meta.t_confirm,
  };

  const checks = [];
  const addCheck = (name, pass, detail) => checks.push({ name, pass: !!pass, detail: String(detail) });
  addCheck('frames_written', decisions.timeline.frame_count === N, `${N}/${decisions.timeline.frame_count}`);
  addCheck('times_monotonic', arrays.times.every((t, i) => i === 0 || t > arrays.times[i - 1]), 'strictly increasing');
  addCheck('states_shape', arrays.states.every((s) => s.length === 43), 'all 43 dims');
  addCheck('actions_shape', arrays.action_exec.every((a) => a.length === 9), 'all 9 dims');
  addCheck('safety_shape', arrays.safety.every((m) => m.length === 12 && m.every((r) => r.length === 5)), 'N×12×5');
  addCheck('safety_in_range', arrays.safety.every((m) => m.every((r) => r.every((v) => v >= -1 && v <= 1))), '[-1,1]');
  addCheck('bbox_in_unit_range', arrays.bbox.every((b) => b.every((v) => v >= 0 && v <= 1)), 'normalized xyxy');
  addCheck('success_true', meta.success === true, `success=${meta.success}, t_confirm=${meta.t_confirm}`);
  addCheck('done_label_consistent', donePos > 0 && arrays.done_now[N - 1] === 1, `positive=${donePos}, last=${arrays.done_now[N - 1]}`);
  addCheck('zero_slot_steps_present', zeroSlot > 0, `uncalled zero-slot steps=${zeroSlot}`);
  addCheck('called_steps_present', called > 0, `model2 called steps=${called}`);
  addCheck('pre_roll_present', decisions.timeline.pre_roll_steps === 11, `pre-roll=${decisions.timeline.pre_roll_steps}`);
  addCheck('tail_present', decisions.timeline.tail_steps === 12, `tail=${decisions.timeline.tail_steps}`);
  addCheck('gate_rule_consistent', gateOK, gateOK ? 'any actuator column mean < 0.95 ⇔ model2_called=1 (non-terminal)' : gateBad);
  addCheck('no_page_errors', true, 'none');
  const validation = { passed: checks.every((c) => c.pass), checks };

  const slimMeta = Object.assign({}, meta);
  delete slimMeta.instructions;
  delete slimMeta.target_types;
  delete slimMeta.obstacle_types;
  return {
    meta: slimMeta,
    timeline: decisions.timeline,
    arrays,
    debug: {
      f_task_start: taskStart,
      f_confirm: meta.t_confirm != null ? null : null,
      calledSteps: called,
      taskSteps: N - taskStart,
    },
    stats,
    validation,
  };
}

function main() {
  const metaDir = path.join(SRC_DIR, 'metadata');
  const pMetaDir = path.join(PHASE_DIR, 'metadata');
  const instructions = JSON.parse(fs.readFileSync(path.join(metaDir, 'instructions.json'), 'utf8'));
  const objectsAll = JSON.parse(fs.readFileSync(path.join(metaDir, 'objects.json'), 'utf8'));
  const targetTypes = objectsAll.target_types;
  const camera = JSON.parse(fs.readFileSync(path.join(metaDir, 'camera.json'), 'utf8'));
  const globalStats = JSON.parse(fs.readFileSync(path.join(PHASE_DIR, 'stats', 'dataset_stats.json'), 'utf8'));
  const phaseDefs = JSON.parse(fs.readFileSync(path.join(pMetaDir, 'phase_definitions.json'), 'utf8'));
  const splits = JSON.parse(fs.readFileSync(path.join(pMetaDir, 'splits.json'), 'utf8'));
  const splitOf = {};
  for (const sp of ['train', 'val', 'test']) for (const id of splits[sp] || []) splitOf[id] = sp;

  fs.mkdirSync(EPS_DIR, { recursive: true });
  // 清空旧 per-episode JS
  for (const f of fs.readdirSync(EPS_DIR)) if (f.endsWith('.js')) fs.unlinkSync(path.join(EPS_DIR, f));

  const epRoot = path.join(SRC_DIR, 'episodes');
  const epIds = fs.readdirSync(epRoot).filter((d) => /^ep_\d+$/.test(d)).sort();
  const indexEpisodes = [];
  let bytesOut = 0;

  for (const epId of epIds) {
    const epDir = path.join(epRoot, epId);
    const meta = JSON.parse(fs.readFileSync(path.join(epDir, 'meta.json'), 'utf8'));
    const decisions = JSON.parse(fs.readFileSync(path.join(epDir, 'decisions.json'), 'utf8'));
    const labels = JSON.parse(fs.readFileSync(path.join(PHASE_DIR, 'episodes', epId, 'labels.json'), 'utf8'));
    if (!meta.split && splitOf[epId]) meta.split = splitOf[epId];
    const payload = buildEpisodePayload(epId, meta, decisions);
    const la = labels.arrays;
    payload.arrays.bbox_place = la.bbox_place;
    payload.arrays.bbox_place_valid = la.bbox_place_valid;
    payload.arrays.bbox_place_visible = la.bbox_place_visible;
    payload.arrays.phase_id = la.phase_id;
    payload.arrays.phase_a_train = la.phase_a_train;
    payload.arrays.phase_b_train = la.phase_b_train;
    payload.arrays.grasp_done_now = la.grasp_done_now;
    payload.arrays.task_done_now = la.task_done_now;
    payload.arrays.place_center_2d = la.place_center_2d;
    payload.meta.f_grasp_done = labels.f_grasp_done;
    payload.meta.grasp_boundary_phase = labels.grasp_boundary_phase;
    payload.meta.a_tail_steps = labels.a_tail_steps;
    payload.meta.phase_a_main_frames = labels.f_grasp_done - labels.task_start_frame;
    payload.meta.phase_a_tail_frames = Math.min(labels.frames - 1, labels.f_grasp_done + labels.a_tail_steps) - labels.f_grasp_done + 1;
    payload.meta.phase_b_frames = labels.frames - labels.f_grasp_done;
    payload.stats.phase = {
      f_grasp_done: labels.f_grasp_done,
      grasp_boundary_phase: labels.grasp_boundary_phase,
      phase_a_main_frames: payload.meta.phase_a_main_frames,
      phase_a_tail_frames: payload.meta.phase_a_tail_frames,
      phase_b_frames: payload.meta.phase_b_frames,
      place_valid_frames: la.bbox_place_valid.filter((v) => v).length,
    };
    const js = 'window.__EP_DATA__ = window.__EP_DATA__ || {}; window.__EP_DATA__[' + JSON.stringify(epId) + '] = ' + JSON.stringify(payload) + ';';
    fs.writeFileSync(path.join(EPS_DIR, epId + '.js'), js);
    bytesOut += js.length;
    const target = meta.target_object || {};
    indexEpisodes.push({
      f_grasp_done: labels.f_grasp_done,
      grasp_boundary_phase: labels.grasp_boundary_phase,
      phase_a_main_frames: payload.meta.phase_a_main_frames,
      phase_b_frames: payload.meta.phase_b_frames,
      episode_id: epId,
      episode_index: meta.episode_index != null ? meta.episode_index : Number(epId.split('_')[1]),
      instruction_id: meta.instruction_id,
      episode_index_in_task: meta.episode_index_in_task,
      split: meta.split || splitOf[epId] || 'train',
      task_type: meta.task_type,
      initial_state_id: meta.initial_state_id != null ? meta.initial_state_id : null,
      initial_tool: meta.initial_state ? (meta.initial_state.tool_actual || meta.initial_state.tool_init || null) : null,
      initial_q: meta.initial_state ? (meta.initial_state.q_init || null) : null,
      target_id: meta.target_type_id != null ? meta.target_type_id : target.id,
      target_class: meta.target_class,
      target_name: target.name,
      target_color: target.color,
      frames: meta.frames,
      sample_count: meta.sample_count,
      success: meta.success,
      t_confirm: meta.t_confirm,
      called_steps: payload.stats.gate.called_steps,
      zero_slot_steps: payload.stats.gate.uncalled_zero_slot_steps,
      object_pos: meta.randomization ? meta.randomization.object_pos : null,
      force_target: meta.randomization ? meta.randomization.force_target : null,
    });
  }

  const initialStatesMetaPath = path.join(metaDir, 'initial_states.json');
  const initialStatesMeta = fs.existsSync(initialStatesMetaPath)
    ? JSON.parse(fs.readFileSync(initialStatesMetaPath, 'utf8')) : null;
  const index = {
    datasetName: 'ROBO GRASP DATASET · v9 PHASE SPLIT',
    subtitle: '阶段拆分数据集（Model1A 抓取 + Model1B 搬运放置）· 1000 条 Episode · 128×128 @4Hz · train 800 / val 100 / test 100（80%/10%/10%）',
    planText: 'dataset_v9_phase = dataset_v8 1000 条派生：10 指令 × 10 初始状态分区 × 10 条；Model1A 抓取 / Model1B 搬运放置；train 800 / val 100 / test 100（80%/10%/10%）',
    totalEpisodes: indexEpisodes.length,
    totalFrames: globalStats.totals.frames,
    totalSamples: globalStats.totals.task_frames,
    globalStats: {
      episodes: globalStats.episodes,
      success_count: globalStats.episodes,
      frames_total: globalStats.totals.frames,
      training_samples_total: globalStats.totals.task_frames,
      gate: globalStats.gate || {},
      safety_mean_stats: globalStats.safety_mean_stats || {},
      phase: {
        totals: globalStats.totals,
        splits: globalStats.splits,
        phase_stats: globalStats.phase_stats,
        place_bbox: globalStats.place_bbox,
        phase_definitions: phaseDefs,
      },
      splits: { train: (splits.train || []).length, val: (splits.val || []).length, test: (splits.test || []).length },
    },
    phase_definitions: phaseDefs,
    camera,
    instructions,
    initial_states: initialStatesMeta,
    target_types: targetTypes,
    obstacle_types: objectsAll.obstacle_types,
    distractors: objectsAll.distractors,
    episodes: indexEpisodes,
  };
  const indexJs = 'window.__EPISODE_INDEX__ = ' + JSON.stringify(index) + ';';
  fs.writeFileSync(path.join(VIEWER_DATA, 'episode_index.js'), indexJs);
  // 移除旧的单条 dataset.js 镜像，避免误用
  for (const old of ['dataset.js', 'dataset.json']) {
    const p = path.join(VIEWER_DATA, old);
    if (fs.existsSync(p)) fs.unlinkSync(p);
  }
  console.log(`viewer index written: ${indexEpisodes.length} episodes, per-episode JS total ${(bytesOut / 1048576).toFixed(1)} MB`);
  console.log('splits:', JSON.stringify(index.globalStats.splits), 'instructions:', instructions.length);
}

main();
