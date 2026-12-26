/* ============================================================
 * dataset-viewer/app_v9.js — v9 阶段拆分数据集（Model1A 抓取 + Model1B 搬运放置 · 1000 条 Episode · 128×128）展示页
 * 读取 data_v9/episode_index.js 与按需加载 data_v9/episodes/ep_XXXXXX.js，展示阶段拆分（Model1A/Model1B）标注与放置区 bbox：
 *   总览统计 / Episode 时间轴播放器 / 模型1+模型2 输入输出样本检查器 / 数据分布
 * ============================================================ */
(function () {
  'use strict';
  const IDX = window.__EPISODE_INDEX__;
  const $ = (id) => document.getElementById(id);
  const FIRST_EP = (IDX && IDX.episodes && IDX.episodes[0]) ? IDX.episodes[0].episode_id : 'ep_000001';
  if (!IDX || !window.__EP_DATA__ || !window.__EP_DATA__[FIRST_EP]) {
    document.body.innerHTML = '<div style="padding:40px;color:#ff8">未找到 dataset-viewer/data_v9/episode_index.js 或 episodes/ 数据，请先运行 node tools/build_viewer_data_v9.js。</div>';
    return;
  }
  // 当前 Episode 的可变上下文（切换 Episode 时整体替换）
  let D = null;
  let A = null;
  let meta = null;
  let N = 0;
  let taskStart = 0;
  let L_MAX = 160;
  let FRAME_DIR = '';
  let files = [];
  let currentEpisodeId = FIRST_EP;
  let loadingEpisodeId = null;
  const clamp = (x, a, b) => Math.max(a, Math.min(b, x));

  const PHASE_CN = {
    IDLE: '待机', OPEN: '张开夹爪', MOVE_ABOVE: '移至上空', DESCEND: '下降接近',
    CLOSE: '闭合接触', FORCE_RAMP: '力控加载', LIFT: '提升物体', TRANSPORT: '水平搬运',
    LOWER: '下放物体', RELEASE: '释放物体', RETRACT: '抬臂回收', HOME: '返回原点',
    DONE: '完成', FAILED: '失败',
  };
  const PHASE_COLOR = {
    OPEN: '#5b6f86', MOVE_ABOVE: '#3c6c8e', DESCEND: '#3c7e9e', CLOSE: '#a67c3d',
    FORCE_RAMP: '#c98a2e', LIFT: '#2f7d6a', TRANSPORT: '#2c7b8e', LOWER: '#337a69',
    RELEASE: '#5d7a4a', RETRACT: '#58657a', HOME: '#4a5a70', DONE: '#2e5547', FAILED: '#8a3040',
  };
  const ACT_NAMES = ['Δq1', 'Δq2', 'Δq3', 'Δq4', 'open', 'close', 'force', 'Δgap', 'F_t'];
  const ACT_COLORS = ['#4fd1ff', '#ffb454', '#3fe0a0', '#ff7a9c', '#c7d5e5'];
  const ACTUATORS = ['J1 底座偏航', 'J2 肩', 'J3 肘', 'J4 腕', 'G 夹爪'];
  const ACTUATOR_SHORT = ['J1', 'J2', 'J3', 'J4', 'G'];

  // ---------- 状态 ----------
  let curFrame = taskStart;
  let playing = false;
  let playLast = 0;
  let playAcc = 0;
  const imgCache = new Map();
  let stripBuilt = false;
  let timelineHit = null;
  let draggingTimeline = false;
  let currentStateChannel = 'q';
  let actionScale = [1, 1, 1, 1, 1, 1, 1, 1, 1];

  // 确定默认展示帧：优先选择被门控调用模型2的代表性任务帧
  function chooseDefaultFrame() {
    const preferred = ['FORCE_RAMP', 'LIFT', 'TRANSPORT', 'DESCEND', 'LOWER', 'MOVE_ABOVE', 'CLOSE', 'RETRACT'];
    let pick = -1;
    for (const ph of preferred) {
      for (let f = taskStart; f < N; f++) {
        if (!A.is_tail[f] && A.phase_keys[f] === ph && A.model2_called[f] === 1) { pick = f; break; }
      }
      if (pick >= 0) break;
    }
    if (pick < 0) {
      for (let f = taskStart; f < N; f++) { if (A.model2_called[f] === 1) { pick = f; break; } }
    }
    if (pick < 0) pick = taskStart;
    return pick;
  }

  // ============================================================
  // 工具
  // ============================================================
  function hex(num) { return '#' + ('000000' + Number(num || 0).toString(16)).slice(-6); }
  function fmt(v, d) { return Number(v).toFixed(d == null ? 3 : d); }
  function getImg(f) {
    let img = imgCache.get(f);
    if (!img) {
      img = new Image();
      img.onload = () => { if (f === curFrame) renderFrameImage(); };
      img.src = FRAME_DIR + files[f];
      imgCache.set(f, img);
    }
    return img;
  }
  function safetyColor(v) {
    v = clamp(v, -1, 1);
    let r, g, b;
    if (v <= 0) {
      const t = v + 1;
      r = 255 + (238 - 255) * t; g = 93 + (206 - 93) * t; b = 108 + (120 - 108) * t;
    } else {
      const t = v;
      r = 238 + (63 - 238) * t; g = 206 + (224 - 206) * t; b = 120 + (160 - 120) * t;
    }
    return `rgb(${Math.round(r)},${Math.round(g)},${Math.round(b)})`;
  }
  function textOn(rgb) { return '#081018'; }
  // 某决策帧 5 个执行器列（未来 12 步安全向量）的均值；优先取采集时导出的 safety_act_means
  function actColMeans(f) {
    const pre = A.safety_act_means && A.safety_act_means[f];
    if (pre) return pre.map(Number);
    const mat = A.safety[f], mask = A.safety_mask[f];
    const sum = [0, 0, 0, 0, 0]; let cnt = 0;
    for (let k = 0; k < 12; k++) {
      if (!mask[k]) continue;
      cnt++;
      for (let j = 0; j < 5; j++) sum[j] += mat[k][j];
    }
    return cnt ? sum.map((v) => v / cnt) : null;
  }
  function minActMean(f) {
    const cm = actColMeans(f);
    return cm ? Math.min(...cm) : null;
  }
  const GATE_TH = 0.95;
  function setupCanvas(canvas) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(20, rect.width), h = Math.max(20, rect.height);
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }
  function roundRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y); ctx.lineTo(x + w - r, y); ctx.quadraticCurveTo(x + w, y, x + w, y + r);
    ctx.lineTo(x + w, y + h - r); ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
    ctx.lineTo(x + r, y + h); ctx.quadraticCurveTo(x, y + h, x, y + h - r);
    ctx.lineTo(x, y + r); ctx.quadraticCurveTo(x, y, x + r, y); ctx.closePath();
  }

  // ============================================================
  // 静态初始化
  // ============================================================
  function initHeader() {
    const v = D.validation || { passed: false, checks: [] };
    const vb = $('validBadge');
    vb.textContent = v.passed ? 'VALIDATION PASS · ' + v.checks.length + ' checks' : 'VALIDATION FAIL';
    vb.className = 'badge ' + (v.passed ? 'ok' : 'fail');
    $('formatBadge').textContent = `${meta.fixed_camera.width}×${meta.fixed_camera.height} · ${meta.fixed_camera.fps}Hz · 3s = 12 steps`;
    $('episodeBadge').textContent = `${meta.episode_id} · ${meta.split} · ${meta.task_type} · ${meta.target_object.name}`;
    $('playerBadge').textContent = meta.episode_id.toUpperCase();
    $('gateBadge').textContent = `GATE · 任一执行器列均值 < ${D.stats.gate.threshold != null ? D.stats.gate.threshold : 0.95} → 调用模型 2 · 调用 ${D.stats.gate.called_steps}/${meta.task_decision_steps} 步`;
    $('subtitle').textContent = `当前展示 ${meta.episode_id}（${meta.split}）· #${meta.instruction_id} ${meta.instruction_text} · 全库 ${IDX.totalEpisodes} 条`;
  }

  function initStatStrip() {
    const called = D.stats.gate.called_steps;
    const taskSteps = meta.task_decision_steps;
    const preSteps = meta.pre_roll_steps;
    const tailSteps = meta.tail_steps;
    const processSteps = meta.task_process_frames != null ? meta.task_process_frames : Math.max(0, taskSteps - tailSteps);
    const cards = [
      { k: 'EPISODES', v: IDX.totalEpisodes, s: `当前 ${meta.episode_id} · ${meta.split} · ${IDX.planText || ''}` },
      { k: 'FRAMES · 当前轨迹', v: N, s: `pre-roll ${preSteps} + 任务 ${processSteps} + tail ${tailSteps}`, },
      { k: 'DECISION STEPS', v: taskSteps, s: `任务 ${processSteps} + tail ${tailSteps} · 0.25s/步`, cls: 'accent' },
      { k: 'TRAIN SAMPLES', v: meta.sample_count, s: `任务 ${processSteps} + tail ${tailSteps} 条 3s 窗口样本`, cls: 'accent' },
      { k: 'PHASE SPLIT', v: 'A + B', s: `A 主 ${meta.phase_a_main_frames || '-'} + 尾 ${meta.phase_a_tail_frames || '-'} 帧 / B ${meta.phase_b_frames || '-'} 帧 · 边界 ${meta.grasp_boundary_phase || '-'}`, cls: 'accent' },
      { k: 'VIDEO', v: `${meta.fixed_camera.width}×${meta.fixed_camera.height}`, s: 'RGB · 12 帧 / 3 秒窗口 · 相机随臂转动', cls: 'accent' },
      { k: 'SAFETY LABEL', v: '12×5', s: '未来3s × 5执行器 ∈[-1,1]' },
      { k: 'GATE CALLED', v: called + ' / ' + taskSteps, s: `未调用(默认0) ${taskSteps - called} 步`, cls: 'warn' },
      { k: 'EPISODE SUCCESS', v: meta.success ? '1 / 1' : '0 / 1', s: `t_confirm = ${meta.t_confirm != null ? meta.t_confirm + 's' : '-'}`, cls: meta.success ? 'ok' : 'warn' },
    ];
    $('statStrip').innerHTML = cards.map((c) => `
      <div class="stat-card ${c.cls || ''}">
        <div class="k">${c.k}</div>
        <div class="v">${c.v}</div>
        <div class="s">${c.s}</div>
      </div>`).join('');
  }

  function initFilters() {
    const targetSel = $('epFilterTarget');
    if (targetSel.options.length <= 1) {
      for (const t of IDX.target_types) {
        const opt = document.createElement('option');
        opt.value = String(t.id);
        opt.textContent = `${t.name} · ${t.kind}`;
        targetSel.appendChild(opt);
      }
    }
    const stateSel = $('epFilterState');
    if (stateSel) {
      const seen = new Set();
      for (const e of IDX.episodes) if (e.initial_state_id != null) seen.add(e.initial_state_id);
      const ids = Array.from(seen).sort((x, y) => Number(x) - Number(y));
      for (const sid of ids) {
        const opt = document.createElement('option');
        const d = IDX.initial_states && IDX.initial_states.partitions ? IDX.initial_states.partitions.find((p) => p.state_id === sid) : null;
        opt.value = String(sid);
        opt.textContent = d ? `初始状态 S${sid} · x[${d.bounds.x[0]},${d.bounds.x[1]}] y[${d.bounds.y[0]},${d.bounds.y[1]}]` : `初始状态 S${sid}`;
        stateSel.appendChild(opt);
      }
      stateSel.addEventListener('change', renderEpisodeList);
    }
    $('epFilterTask').addEventListener('change', renderEpisodeList);
    $('epFilterTarget').addEventListener('change', renderEpisodeList);
    $('epFilterSplit').addEventListener('change', renderEpisodeList);
  }

  function renderDatasetInfo() {
    const rnd = meta.randomization || {};
    const pos = rnd.object_pos || [0, 0, 0];
    const ist = meta.initial_state || {};
    const itool = ist.tool_actual || ist.tool_init || [0, 0, 0];
    const iq = ist.q_init || [0, 0, 0, 0];
    const info = [
      ['数据集', `${IDX.totalEpisodes} Episodes · ${IDX.planText || ''}`],
      ['当前 Episode', `${meta.episode_id} · ${meta.split}`],
      ['指令', `#${meta.instruction_id} · ${meta.instruction_text}`],
      ['任务 / 目标', `${meta.task_type} / ${meta.target_object.name}`],
      ['初始状态分区', `S${meta.initial_state_id} · x档${ist.x_bin != null ? ist.x_bin : '-'} / y档${ist.y_bin != null ? ist.y_bin : '-'}`],
      ['初始工具位姿', `(${Number(itool[0]).toFixed(3)}, ${Number(itool[1]).toFixed(3)}, ${Number(itool[2]).toFixed(3)})`],
      ['初始关节 q_init', `[${iq.map((v) => Number(v).toFixed(3)).join(', ')}]`],
      ['初始随机化', `目标 (${Number(pos[0]).toFixed(3)}, ${Number(pos[2]).toFixed(3)}) · F=${rnd.force_target != null ? Number(rnd.force_target).toFixed(2) : '-'}N`],
      ['数据划分', 'train 800 / val 100 / test 100（80% / 10% / 10%）'],
      ['阶段边界 f_grasp_done', `frame ${meta.f_grasp_done != null ? meta.f_grasp_done : '-'} · ${meta.grasp_boundary_phase || '-'}（FORCE_RAMP 后首次 LIFT/TRANSPORT）`],
      ['阶段帧数', `A 抓取主段 ${meta.phase_a_main_frames || '-'} 帧 + A 尾段 ${meta.phase_a_tail_frames || '-'} 帧 · B 搬运放置 ${meta.phase_b_frames || '-'} 帧`],
      ['Model1A bbox', 'bbox_grasp = 原目标物体框（dataset_v8 arrays.bbox）'],
      ['Model1B bbox', 'bbox_place = 放置区框（v9 新投影标签，半径 0.055m）'],
      ['时间窗口', '3 秒 = 12 决策步（0.25s/步）'],
      ['相机', `高位中央固定高度相机 · ${meta.fixed_camera.width}×${meta.fixed_camera.height} · ${meta.fixed_camera.fps}Hz · 绕竖直轴随底座偏航同步`],
      ['相机运动', '相机固定在桌面中央高处，高度固定；视角绕垂直桌面轴（Z 轴）旋转，旋转角与机械臂底座 J1 偏航 q[0] 保持一致'],
      ['放置区', `(${meta.place_zone.x}, ${meta.place_zone.z}) · r=${meta.place_zone.radius}m`],
      ['成功 / 完成确认', `${meta.success ? '成功' : '失败'} · t_confirm=${meta.t_confirm != null ? meta.t_confirm + 's' : '-'}`],
      ['时长 / 样本数', `${meta.duration_sec}s · ${meta.sample_count} 样本`],
      ['门控规则', '任一执行器列均值 < 0.95 → 调用模型2'],
    ];
    $('datasetInfo').innerHTML = info.map(([k, v]) => `<div class="info-row"><span>${k}</span><b>${v}</b></div>`).join('');
  }

  function renderInstructionList() {
    const counts = {};
    for (const e of IDX.episodes) counts[e.instruction_id] = (counts[e.instruction_id] || 0) + 1;
    $('instructionList').innerHTML = IDX.instructions.map((ins) => {
      const active = ins.id === meta.instruction_id;
      return `<div class="instr-item ${active ? 'active' : 'pending'}" data-ins="${ins.id}" title="点击筛选该指令的 ${counts[ins.id] || 0} 条 Episode">
        <span class="iid">${String(ins.id).padStart(2, '0')}</span>
        <span class="itask ${ins.task}">${ins.task === 'pick' ? '抓' : '推'}</span>
        <span class="itext">${ins.text}</span>
        <span class="icount">${counts[ins.id] || 0}</span>
      </div>`;
    }).join('');
    document.querySelectorAll('#instructionList .instr-item').forEach((el) => {
      el.addEventListener('click', () => {
        const ins = IDX.instructions.find((x) => x.id === Number(el.dataset.ins));
        if (!ins) return;
        $('epFilterTask').value = ins.task;
        $('epFilterTarget').value = String(ins.target_id);
        $('epFilterSplit').value = '';
        renderEpisodeList();
      });
    });
  }

  function renderSceneInfo() {
    const target = meta.target_object;
    let html = '<div class="scene-group-label">TARGET / 目标物体</div>';
    html += `<div class="obj-chip"><span class="obj-dot" style="background:${hex(target.color)}"></span>${target.name}<small>目标 · ${target.kind}</small></div>`;
    html += '<div class="scene-group-label">DISTRACTORS / 干扰物体</div>';
    const dists = meta.distractors || [];
    if (!dists.length) html += '<div class="obj-chip"><span class="muted">无</span></div>';
    for (const d of dists) {
      html += `<div class="obj-chip"><span class="obj-dot" style="background:${hex(d.color)}"></span>${d.name}<small>静态干扰</small></div>`;
    }
    if (meta.hidden_distractors && meta.hidden_distractors.length) {
      html += `<div class="scene-group-label">HIDDEN / 已隐藏重复干扰物</div>`;
      for (const h of meta.hidden_distractors) html += `<div class="obj-chip"><span class="muted">${h.id} ${h.name}</span><small>与目标同类</small></div>`;
    }
    html += '<div class="scene-group-label">OBSTACLES / 5 类障碍物</div>';
    for (const o of meta.obstacles) {
      html += `<div class="obj-chip"><span class="obj-dot" style="background:${hex(o.color)}"></span>${o.id} ${o.name}<small>${o.kind}</small></div>`;
    }
    $('sceneInfo').innerHTML = html;
  }

  function renderEpisodeList() {
    const ft = $('epFilterTask').value;
    const fg = $('epFilterTarget').value;
    const fs = $('epFilterSplit').value;
    const fst = $('epFilterState') ? $('epFilterState').value : '';
    const all = IDX.episodes;
    const filtered = all.filter((e) =>
      (!ft || e.task_type === ft) &&
      (fg === '' || String(e.target_id) === fg) &&
      (!fs || e.split === fs) &&
      (fst === '' || String(e.initial_state_id) === fst));
    $('epListCount').textContent = `${filtered.length}/${all.length}`;
    const groups = new Map();
    for (const e of filtered) {
      if (!groups.has(e.instruction_id)) groups.set(e.instruction_id, []);
      groups.get(e.instruction_id).push(e);
    }
    let html = '';
    for (const ins of IDX.instructions) {
      const list = groups.get(ins.id);
      if (!list || !list.length) continue;
      const spCount = { train: 0, val: 0, test: 0 };
      for (const e of list) spCount[e.split] = (spCount[e.split] || 0) + 1;
      html += `<div class="ep-group">
        <div class="ep-group-head">
          <span class="ep-gid">#${String(ins.id).padStart(2, '0')}</span>
          <span class="itask ${ins.task}">${ins.task === 'pick' ? '抓取' : '推动'}</span>
          <span class="ep-gname">${ins.object}</span>
          <span class="ep-gcount">${list.length} 条</span>
        </div>
        <div class="ep-group-sub">${ins.text} · train ${spCount.train} / val ${spCount.val} / test ${spCount.test}</div>
        <div class="ep-items">` +
        list.map((e) => `<button class="ep-btn ${e.episode_id === currentEpisodeId ? 'active' : ''}" data-ep="${e.episode_id}" title="${e.episode_id} · ${e.split} · S${e.initial_state_id} · ${e.task_type} · ${e.target_name} · ${e.sample_count} 样本">
          <span class="ep-id">${e.episode_id}</span>
          <span class="ep-tags"><i class="ep-split ${e.split}">${e.split}</i><i class="ep-task ${e.task_type}">${e.task_type === 'pick' ? '抓取' : '推动'}</i><i class="ep-state">S${e.initial_state_id}</i></span>
          <span class="ep-sub">S${e.initial_state_id} · ${e.sample_count} 样本 · 调用 ${e.called_steps} · ${e.success ? '成功' : '失败'}</span>
        </button>`).join('') +
        `</div></div>`;
    }
    if (!html) html = '<div class="ep-empty">当前筛选条件下没有 Episode</div>';
    const box = $('episodeList');
    box.innerHTML = html;
    box.querySelectorAll('.ep-btn').forEach((b) => {
      b.addEventListener('click', () => loadEpisode(b.getAttribute('data-ep')));
    });
  }

  function initSidebar() {
    renderDatasetInfo();
    renderInstructionList();
    renderSceneInfo();
    renderEpisodeList();
  }

  function initShapeTable() {
    const rows = [
      { head: true, name: '字段', shape: 'SHAPE', desc: '含义 / 对应机器人模型' },
      { name: 'video_in', shape: '[12,128,128,3]', desc: '模型1输入 · 过去3秒单视角RGB视频(12帧,4Hz，v8 相机绕竖直轴随底座同步旋转)' },
      { name: 'instruction_id', shape: '[1] / [10]', desc: '模型1输入 · 10条指令之一(id或one-hot/embedding)' },
      { name: 'action_hist', shape: '[160,9]+mask[160]', desc: '模型1输入 · 从任务开始全部历史动作；未调用模型2的步填0不跳过' },
      { name: 'safety_target', shape: '[12,5]', desc: '模型1输出/标签 · 未来3秒×5执行器安全系数 ∈[-1,1]' },
      { name: 'safety_act_means', shape: '[5]', desc: '门控依据 · 各执行器安全向量(12步)均值；任一 < 0.95 调用模型2' },
      { name: 'bbox', shape: '[4]', desc: '模型1输出/标签 · 当前帧目标2D框 [x1,y1,x2,y2] 归一化' },
      { name: 'done_now', shape: '[1]', desc: '模型1输出/标签 · 任务完成概率(标签为0/1)' },
      { name: 'state_hist', shape: '[12,43]', desc: '模型2输入 · 过去3秒机器人状态(12步)' },
      { name: 'action_chunk', shape: '[12,9]', desc: '模型2输出/标签 · 未来3秒动作 Δq1..4+模式3+Δgap+F_target' },
    ];
    $('shapeSpecTable').innerHTML = rows.map((r) => `<div class="shape-row ${r.head ? 'head' : ''}">
      <span class="sname">${r.name}</span><span class="sshape">${r.shape}</span><span class="sdesc">${r.desc}</span>
    </div>`).join('');
  }

  function computeActionScale() {
    const sc = [0, 0, 0, 0, 0, 0, 0, 0, 0];
    for (let f = taskStart; f < N; f++) {
      if (A.is_tail[f]) continue;
      const a = A.action_exec[f];
      for (let d = 0; d < 9; d++) sc[d] = Math.max(sc[d], Math.abs(a[d]));
    }
    actionScale = sc.map((v, i) => Math.max(v, i < 4 ? 0.25 : (i < 7 ? 1 : (i === 7 ? 0.02 : 2))));
  }

  // ============================================================
  // 播放器帧渲染
  // ============================================================
  function buildVideoStrip() {
    const strip = $('videoStrip');
    strip.innerHTML = '';
    for (let k = 0; k < 12; k++) {
      const div = document.createElement('div');
      div.className = 'vid-thumb';
      div.innerHTML = `<img alt=""><span class="vt"></span>`;
      div.addEventListener('click', () => {
        const idx = parseInt(div.dataset.frame, 10);
        if (!isNaN(idx)) { setPlaying(false); setFrame(idx, true); }
      });
      strip.appendChild(div);
    }
    stripBuilt = true;
  }

  function updateVideoStrip(f) {
    if (!stripBuilt) buildVideoStrip();
    const strip = $('videoStrip');
    const thumbs = strip.children;
    for (let k = 0; k < 12; k++) {
      const idx = f - 11 + k;
      const el = thumbs[k];
      const img = el.querySelector('img');
      const vt = el.querySelector('.vt');
      if (idx >= 0 && idx < N) {
        const src = FRAME_DIR + files[idx];
        if (img.getAttribute('src') !== src) img.src = src;
        el.dataset.frame = String(idx);
        vt.textContent = `${idx} · ${A.times[idx].toFixed(2)}s`;
        el.classList.toggle('now', idx === f);
        el.style.visibility = 'visible';
      } else {
        el.style.visibility = 'hidden';
      }
    }
  }

  function renderFrameImage() {
    const canvas = $('frameCanvas');
    const ctx = canvas.getContext('2d');
    const S = 512;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.fillStyle = '#05080d';
    ctx.fillRect(0, 0, S, S);
    const img = getImg(curFrame);
    if (img.complete && img.naturalWidth) {
      ctx.drawImage(img, 0, 0, S, S);
    } else {
      ctx.fillStyle = '#6c7f95'; ctx.font = '20px monospace'; ctx.textAlign = 'center';
      ctx.fillText('loading frame…', S / 2, S / 2);
      ctx.textAlign = 'left';
    }
    // 目标 2D 框
    if ($('toggleBbox').checked && A.bbox_valid[curFrame]) {
      const b = A.bbox[curFrame];
      const x = b[0] * S, y = b[1] * S, w = (b[2] - b[0]) * S, h = (b[3] - b[1]) * S;
      ctx.save();
      ctx.strokeStyle = '#4fd1ff';
      ctx.lineWidth = 4;
      ctx.setLineDash([12, 7]);
      ctx.shadowColor = 'rgba(79,209,255,0.85)';
      ctx.shadowBlur = 8;
      ctx.strokeRect(x, y, w, h);
      ctx.setLineDash([]);
      ctx.shadowBlur = 0;
      // 角标
      const cs = Math.min(22, w / 2, h / 2);
      ctx.lineWidth = 4;
      ctx.strokeStyle = '#d9f7ff';
      for (const [cx, cy, sx, sy] of [[x, y, 1, 1], [x + w, y, -1, 1], [x, y + h, 1, -1], [x + w, y + h, -1, -1]]) {
        ctx.beginPath(); ctx.moveTo(cx + sx * cs, cy); ctx.lineTo(cx, cy); ctx.lineTo(cx, cy + sy * cs); ctx.stroke();
      }
      // 标签
      const lbl = 'grasp bbox';
      ctx.font = 'bold 16px "JetBrains Mono", Consolas, monospace';
      const tw = ctx.measureText(lbl).width + 14;
      const lx = clamp(x, 4, S - tw - 4);
      const ly = clamp(y - 30, 4, S - 36);
      ctx.fillStyle = 'rgba(8,16,24,0.82)';
      roundRect(ctx, lx, ly, tw, 24, 5); ctx.fill();
      ctx.strokeStyle = 'rgba(79,209,255,0.6)'; ctx.lineWidth = 1.5; ctx.stroke();
      ctx.fillStyle = '#bdefff';
      ctx.fillText(lbl, lx + 7, ly + 17);
      ctx.restore();
    }
    // 放置区 2D 框（v9 新增：Model1B bbox_place）
    if ($('togglePlaceBbox') && $('togglePlaceBbox').checked && A.bbox_place_valid && A.bbox_place_valid[curFrame]) {
      const b = A.bbox_place[curFrame];
      const x = b[0] * S, y = b[1] * S, w = (b[2] - b[0]) * S, h = (b[3] - b[1]) * S;
      ctx.save();
      ctx.strokeStyle = '#ffb454';
      ctx.lineWidth = 3;
      ctx.setLineDash([8, 5]);
      ctx.shadowColor = 'rgba(255,180,84,0.85)';
      ctx.shadowBlur = 7;
      ctx.strokeRect(x, y, w, h);
      ctx.setLineDash([]);
      ctx.shadowBlur = 0;
      const lbl = 'place bbox';
      ctx.font = 'bold 14px "JetBrains Mono", Consolas, monospace';
      const tw = ctx.measureText(lbl).width + 14;
      const lx = clamp(x, 4, S - tw - 4);
      const ly = clamp(y + h + 6, 4, S - 30);
      ctx.fillStyle = 'rgba(24,16,8,0.82)';
      roundRect(ctx, lx, ly, tw, 23, 5); ctx.fill();
      ctx.strokeStyle = 'rgba(255,180,84,0.65)'; ctx.lineWidth = 1.5; ctx.stroke();
      ctx.fillStyle = '#ffe1b5';
      ctx.fillText(lbl, lx + 7, ly + 16);
      ctx.restore();
    }
    // 末端 2D 投影
    if ($('toggleEE').checked) {
      const st = A.states[curFrame];
      const ex = st[41] * S, ey = st[42] * S;
      ctx.save();
      ctx.strokeStyle = '#ffb454';
      ctx.fillStyle = '#ffb454';
      ctx.lineWidth = 3;
      ctx.shadowColor = 'rgba(255,180,84,0.9)';
      ctx.shadowBlur = 8;
      ctx.beginPath(); ctx.arc(ex, ey, 6, 0, Math.PI * 2); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(ex - 12, ey); ctx.lineTo(ex + 12, ey); ctx.moveTo(ex, ey - 12); ctx.lineTo(ex, ey + 12); ctx.stroke();
      ctx.shadowBlur = 0;
      ctx.font = 'bold 13px "JetBrains Mono", Consolas, monospace';
      ctx.fillStyle = '#ffe1b5';
      const tx = clamp(ex + 12, 4, S - 90), ty = clamp(ey - 10, 16, S - 8);
      ctx.fillStyle = 'rgba(8,16,24,0.78)';
      roundRect(ctx, tx - 4, ty - 14, 74, 20, 4); ctx.fill();
      ctx.fillStyle = '#ffe1b5';
      ctx.fillText('TCP 2D', tx, ty);
      ctx.restore();
    }
    $('frameTag').textContent = `frame ${curFrame} · ${files[curFrame]}`;
  }

  function updatePlayerUI() {
    const f = curFrame;
    const t = A.times[f];
    const phase = A.phase_keys[f];
    const isPre = !!A.is_pre_roll[f];
    const isTail = !!A.is_tail[f];
    const pill = $('phasePill');
    const phaseId = (A.phase_id && A.phase_id[f] != null) ? A.phase_id[f] : -1;
    const phaseTag = phaseId === 0 ? '阶段1 抓取·M1A' : (phaseId === 1 ? '阶段2 搬运·M1B' : 'pre-roll');
    let pillText;
    if (isPre) pillText = 'PRE-ROLL · 初始静止补帧';
    else if (phase === 'DONE') pillText = `DONE · ${phaseTag} · 任务完成`;
    else if (isTail) pillText = `TAIL · ${phaseTag} · 完成后 3s 尾段`;
    else pillText = `${phaseTag} · ${phase} · ${PHASE_CN[phase] || phase}`;
    pill.textContent = pillText;
    pill.className = 'phase-pill ' + (isPre ? 'pre' : (isTail || phase === 'DONE' ? 'tail' : (phase === 'FAILED' ? 'fail' : '')));
    $('nowTime').textContent = `t = ${t >= 0 ? '+' : ''}${t.toFixed(2)} s`;
    $('nowFrame').textContent = `frame ${f}/${N - 1}`;
    $('frameSlider').value = String(f);
    $('frameSlider').max = String(N - 1);
    const called = A.model2_called[f];
    const minCol = isPre ? null : minActMean(f);
    const colMeans = isPre ? null : actColMeans(f);
    let lowActs = [];
    if (colMeans) colMeans.forEach((m, j) => { if (m < GATE_TH) lowActs.push(ACTUATOR_SHORT[j]); });
    const kpis = [
      { k: '决策步', v: isPre ? 'pre-roll' : `step ${f - taskStart} / ${N - taskStart - 1}`, cls: '' },
      { k: '阶段 / 模型', v: isPre ? '-' : (phaseId === 0 ? '阶段1 抓取 · Model1A' : '阶段2 搬运放置 · Model1B'), cls: phaseId === 1 ? 'warn' : '' },
      { k: '模型2门控', v: isPre ? '-' : (called ? `调用模型2${lowActs.length ? ' · ' + lowActs.join('/') + '<0.95' : ''}` : (isTail || phase === 'DONE' ? '终态·默认0' : '全部≥0.95·保持')), cls: called ? 'warn' : 'ok' },
      { k: '最小执行器列均值', v: minCol == null ? '-' : minCol.toFixed(4), cls: minCol == null ? '' : (minCol < GATE_TH ? 'warn' : 'ok') },
      { k: '任务完成标签', v: isPre ? '-' : `done_now=${A.done_now[f]} · within3s=${A.done_within_3s[f]}`, cls: A.done_now[f] ? 'ok' : '' },
      { k: '目标 2D 框', v: A.bbox_valid[f] ? `valid · vis ${(A.bbox_visible[f] * 100).toFixed(0)}%` : 'invalid/occluded', cls: A.bbox_valid[f] ? '' : 'warn' },
      { k: '放置区 2D 框', v: (A.bbox_place_valid && A.bbox_place_valid[f]) ? `valid · vis ${(A.bbox_place_visible[f] * 100).toFixed(0)}%` : 'invalid', cls: (A.bbox_place_valid && A.bbox_place_valid[f]) ? '' : 'warn' },
      { k: 'Episode', v: `${meta.success ? 'SUCCESS' : 'FAIL'} · t_confirm=${meta.t_confirm}s`, cls: meta.success ? 'ok' : 'warn' },
    ];
    $('playerKpis').innerHTML = kpis.map((x) => `<div class="kpi"><span>${x.k}</span><b class="${x.cls}">${x.v}</b></div>`).join('');

    renderFrameImage();
    updateVideoStrip(f);
    if (f >= taskStart) {
      $('preRollNotice').classList.add('hidden');
      $('sampleBody').classList.remove('hidden');
      updateSample(f);
    } else {
      $('preRollNotice').classList.remove('hidden');
      $('sampleBody').classList.add('hidden');
      $('sampleId').textContent = `pre-roll frame ${f}`;
    }
    drawTimeline();
  }

  // ============================================================
  // 时间轴
  // ============================================================
  function drawTimeline() {
    const canvas = $('timelineCanvas');
    const { ctx, w, h } = setupCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    const yTop = 12, yBot = 50;
    const gap = 0.4;
    const colW = w / N;
    // 阶段色块
    let segStart = 0;
    for (let f = 0; f <= N; f++) {
      const endSeg = f === N || (A.is_pre_roll[f] !== A.is_pre_roll[segStart]) ||
        (A.is_tail[f] !== A.is_tail[segStart]) || A.phase_keys[f] !== A.phase_keys[segStart];
      if (!endSeg) continue;
      let color;
      if (A.is_pre_roll[segStart]) color = '#3a4554';
      else if (A.is_tail[segStart]) color = '#234237';
      else if (A.phase_keys[segStart] === 'DONE') color = '#28483e';
      else color = PHASE_COLOR[A.phase_keys[segStart]] || '#3b5068';
      const x0 = segStart * colW, x1 = f * colW;
      ctx.fillStyle = color;
      ctx.fillRect(x0 + gap / 2, yTop, Math.max(1, x1 - x0 - gap), yBot - yTop);
      // 顶部高光
      ctx.fillStyle = 'rgba(255,255,255,0.10)';
      ctx.fillRect(x0 + gap / 2, yTop, Math.max(1, x1 - x0 - gap), 2);
      // 标签
      const label = A.is_pre_roll[segStart] ? 'pre-roll' : (A.is_tail[segStart] ? 'tail' : (A.phase_keys[segStart] === 'DONE' ? 'DONE' : (PHASE_CN[A.phase_keys[segStart]] || A.phase_keys[segStart])));
      const segW = x1 - x0;
      if (segW > 34) {
        ctx.fillStyle = 'rgba(238,247,255,0.86)';
        ctx.font = '9px "PingFang SC","Microsoft YaHei",sans-serif';
        ctx.textAlign = 'center';
        ctx.fillText(label, (x0 + x1) / 2, yTop + 16);
        ctx.textAlign = 'left';
      }
      segStart = f;
    }
    // 门控标记：called 橙 / uncalled 灰（默认0动作）
    const markY = 58, markH = 14;
    for (let f = 0; f < N; f++) {
      if (A.is_pre_roll[f]) continue;
      const x = f * colW;
      if (A.model2_called[f]) {
        ctx.fillStyle = '#ffb454';
        ctx.fillRect(x + Math.max(0.5, colW * 0.15), markY, Math.max(1, colW - colW * 0.3), markH);
      } else {
        ctx.fillStyle = 'rgba(120,137,158,0.75)';
        ctx.fillRect(x + Math.max(0.5, colW * 0.15), markY + 5, Math.max(1, colW - colW * 0.3), markH - 5);
      }
    }
    ctx.fillStyle = '#75869a';
    ctx.font = '8px "JetBrains Mono",monospace';
    ctx.fillText('gate', 2, markY + 11);
    // 完成确认线
    let fDone = -1, fTail = -1;
    for (let f = taskStart; f < N; f++) {
      if (fDone < 0 && A.done_now[f] === 1) fDone = f;
      if (fTail < 0 && A.is_tail[f]) fTail = f;
      if (fDone >= 0 && fTail >= 0) break;
    }
    if (fDone >= 0) {
      const x = (fDone + 0.5) * colW;
      ctx.strokeStyle = '#3fe0a0'; ctx.lineWidth = 2; ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(x, 4); ctx.lineTo(x, h - 4); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = '#8dffd2'; ctx.font = '9px "JetBrains Mono",monospace';
      ctx.fillText('done', Math.min(x + 3, w - 32), h - 4);
    }
    if (fTail >= 0) {
      const x = fTail * colW;
      ctx.strokeStyle = 'rgba(63,224,160,0.35)'; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(x, yTop); ctx.lineTo(x, h - 4); ctx.stroke();
    }
    // v9 阶段边界：f_grasp_done（阶段1 Model1A → 阶段2 Model1B）
    if (meta.f_grasp_done != null && meta.f_grasp_done >= 0 && meta.f_grasp_done <= N) {
      const x = meta.f_grasp_done * colW;
      ctx.strokeStyle = '#ff7a9c'; ctx.lineWidth = 2; ctx.setLineDash([5, 3]);
      ctx.beginPath(); ctx.moveTo(x, 2); ctx.lineTo(x, h - 4); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = '#ffb3c4'; ctx.font = '9px "JetBrains Mono",monospace';
      ctx.fillText('grasp→place', Math.min(x + 3, w - 78), 10);
      ctx.fillStyle = 'rgba(79,209,255,0.85)'; ctx.font = 'bold 9px "PingFang SC","Microsoft YaHei",sans-serif';
      if (taskStart < meta.f_grasp_done) ctx.fillText('A 抓取', Math.min(taskStart * colW + 4, w - 40), yBot - 4);
      if (meta.f_grasp_done < N - 2) ctx.fillText('B 搬运放置', Math.min(meta.f_grasp_done * colW + 4, w - 70), yBot - 4);
    }
    // t=0 线
    {
      const x = taskStart * colW;
      ctx.strokeStyle = 'rgba(79,209,255,0.65)'; ctx.lineWidth = 1.5; ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(x, 4); ctx.lineTo(x, h - 4); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = '#9fe9ff'; ctx.font = '9px "JetBrains Mono",monospace';
      ctx.fillText('t=0', x + 3, 10);
    }
    // 光标
    const cx = (curFrame + 0.5) * colW;
    ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(cx, 2); ctx.lineTo(cx, h - 2); ctx.stroke();
    ctx.fillStyle = '#ffffff';
    ctx.beginPath(); ctx.moveTo(cx - 5, 1); ctx.lineTo(cx + 5, 1); ctx.lineTo(cx, 8); ctx.closePath(); ctx.fill();
    timelineHit = { w, n: N, colW };
  }

  // ============================================================
  // 样本检查器
  // ============================================================
  function updateSample(f) {
    const fIdx = f;
    const elapsed = fIdx - taskStart;
    const epCode = String(currentEpisodeId || meta.episode_id || '').replace('_', '');
    $('sampleId').textContent = `${epCode}_t${String(elapsed).padStart(4, '0')} · frame ${fIdx}`;
    const instruction = D.instructions.find((x) => x.id === meta.instruction_id) || { text: meta.instruction_text, task: meta.task_type, id: meta.instruction_id };
    $('m1Instruction').innerHTML = `<span class="k">INSTRUCTION #${instruction.id} · ${String(instruction.task).toUpperCase()}</span><span class="t">${instruction.text}</span>`;

    const sMean = A.safety_mean[fIdx];
    const minCol = minActMean(fIdx);
    const called = A.model2_called[fIdx];
    const chips = [
      { t: `t = ${A.times[fIdx].toFixed(2)}s`, cls: 'cyan' },
      { t: `phase <b>${A.phase_keys[fIdx]}</b>` },
      { t: `action_len <b>${elapsed}</b> / ${L_MAX}` },
      { t: `min act mean <b>${minCol == null ? '-' : minCol.toFixed(4)}</b>`, cls: minCol != null && minCol < GATE_TH ? 'amber' : 'green' },
      { t: `gate <b>${A.is_tail[fIdx] || A.phase_keys[fIdx] === 'DONE' ? 'terminal · default 0' : (called ? '调用模型2' : '不调用 · 默认0')}</b>`, cls: called ? 'amber' : '' },
      { t: `done_now <b>${A.done_now[fIdx]}</b> · within3s <b>${A.done_within_3s[fIdx]}</b>` },
      { t: `bbox_valid <b>${A.bbox_valid[fIdx]}</b>` },
      { t: `phase_id <b>${(A.phase_id && A.phase_id[fIdx] != null) ? A.phase_id[fIdx] : '-'}</b> · M1${(A.phase_id && A.phase_id[fIdx] === 0) ? 'A 抓取' : 'B 搬运'}` },
      { t: `grasp_done <b>${A.grasp_done_now ? A.grasp_done_now[fIdx] : '-'}</b> · task_done <b>${A.task_done_now ? A.task_done_now[fIdx] : '-'}</b>` },
      { t: `place_bbox_valid <b>${A.bbox_place_valid ? A.bbox_place_valid[fIdx] : '-'}</b>` },
    ];
    $('sampleMeta').innerHTML = chips.map((c) => `<span class="meta-chip ${c.cls || ''}">${c.t}</span>`).join('');

    // 视频缩略条在 updatePlayerUI 中已更新
    drawActionHistory(fIdx);
    drawSafetyHeatmap(fIdx);
    updateBboxAndDone(fIdx);

    // 模型2
    const isPhaseB = A.phase_id && A.phase_id[fIdx] === 1;
    const activeValid = isPhaseB ? (A.bbox_place_valid && A.bbox_place_valid[fIdx]) : A.bbox_valid[fIdx];
    const activeBox = isPhaseB ? (A.bbox_place ? A.bbox_place[fIdx] : null) : A.bbox[fIdx];
    $('m2Bbox').textContent = (activeValid && activeBox) ? `${isPhaseB ? 'place ' : 'grasp '}[${activeBox.map((v) => v.toFixed(3)).join(', ')}]` : 'invalid';
    $('m2SMean').textContent = minCol == null ? '-' : minCol.toFixed(4);
    drawStateChart(fIdx);
    drawActionChart(fIdx);
  }

  function drawActionHistory(f) {
    const canvas = $('actionHistCanvas');
    const { ctx, w, h } = setupCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    const elapsed = f - taskStart;
    const left = 28, top = 14, right = 6, bottom = 8;
    const plotW = w - left - right, plotH = h - top - bottom;
    const stepH = plotH / 9;
    // 背景行
    for (let d = 0; d < 9; d++) {
      if (d % 2 === 0) {
        ctx.fillStyle = 'rgba(255,255,255,0.022)';
        ctx.fillRect(left, top + d * stepH, plotW, stepH);
      }
    }
    ctx.font = '8px "JetBrains Mono",monospace';
    ctx.textAlign = 'right';
    for (let d = 0; d < 9; d++) {
      ctx.fillStyle = '#7f91a6';
      ctx.fillText(ACT_NAMES[d], left - 3, top + d * stepH + stepH * 0.72);
    }
    ctx.textAlign = 'left';
    if (elapsed <= 0) {
      ctx.fillStyle = 'rgba(132,148,169,0.7)';
      ctx.font = '11px "PingFang SC","Microsoft YaHei",sans-serif';
      ctx.fillText('尚无历史动作（t = 0 初始全 0）', left + 8, top + plotH / 2 + 4);
      $('actionLenVal').textContent = '0';
      $('actionHistStats').innerHTML = `<span class="mini-stat slate">已过决策步 0</span><span class="mini-stat slate">padding ${L_MAX}</span><span class="mini-stat slate">初始全 0</span>`;
      return;
    }
    const colW = plotW / elapsed;
    // 顶部标记：called 琥珀，uncalled 灰默认0
    for (let s = 0; s < elapsed; s++) {
      const fi = taskStart + s;
      const x = left + s * colW;
      const isCall = A.model2_called[fi] === 1;
      ctx.fillStyle = isCall ? '#ffb454' : 'rgba(130,146,166,0.72)';
      ctx.fillRect(x + 0.4, 2, Math.max(1, colW - 0.8), 6);
    }
    // 动作槽位热图
    for (let s = 0; s < elapsed; s++) {
      const fi = taskStart + s;
      const x = left + s * colW;
      const isCall = A.model2_called[fi] === 1;
      const act = A.action_slot[fi];
      if (!isCall) {
        ctx.fillStyle = 'rgba(125,143,166,0.19)';
        ctx.fillRect(x + 0.3, top, Math.max(1, colW - 0.6), plotH);
        if (colW > 3.5) {
          ctx.strokeStyle = 'rgba(180,196,214,0.16)';
          ctx.lineWidth = 1;
          for (let yy = top + 4; yy < top + plotH; yy += 7) {
            ctx.beginPath(); ctx.moveTo(x + 1, yy + 3); ctx.lineTo(x + Math.max(2, colW - 1), yy); ctx.stroke();
          }
        }
      } else {
        for (let d = 0; d < 9; d++) {
          const val = act[d];
          if (d >= 4 && d <= 6) {
            // 模式 one-hot 行
            if (val > 0.5) {
              ctx.fillStyle = d === 4 ? '#5a8fd6' : (d === 5 ? '#c69544' : '#3fb590');
              ctx.fillRect(x + 0.3, top + d * stepH + 1, Math.max(1, colW - 0.6), Math.max(1, stepH - 2));
            }
          } else {
            const scale = actionScale[d] || 1;
            const mag = clamp(Math.abs(val) / scale, 0, 1);
            if (mag > 0.01) {
              const col = val >= 0 ? `rgba(79,209,255,${0.12 + 0.88 * mag})` : `rgba(255,150,84,${0.12 + 0.88 * mag})`;
              ctx.fillStyle = col;
              ctx.fillRect(x + 0.3, top + d * stepH + 0.8, Math.max(1, colW - 0.6), Math.max(1, stepH - 1.6));
            }
          }
        }
      }
    }
    // 边框
    ctx.strokeStyle = 'rgba(255,255,255,0.08)';
    ctx.lineWidth = 1;
    ctx.strokeRect(left, top, plotW, plotH);
    // 图例文字
    ctx.font = '8px "JetBrains Mono",monospace';
    ctx.fillStyle = '#ffb454'; ctx.fillRect(w - 92, 12, 7, 6);
    ctx.fillStyle = '#9fb0c4'; ctx.fillText('调用M2', w - 82, 18);
    ctx.fillStyle = 'rgba(130,146,166,0.8)'; ctx.fillRect(w - 42, 12, 7, 6);
    ctx.fillStyle = '#9fb0c4'; ctx.fillText('默认0', w - 32, 18);

    // 统计
    let calledCount = 0;
    for (let s = 0; s < elapsed; s++) if (A.model2_called[taskStart + s] === 1) calledCount++;
    const zeroCount = elapsed - calledCount;
    const padding = Math.max(0, L_MAX - elapsed);
    $('actionLenVal').textContent = String(elapsed);
    $('actionHistStats').innerHTML = `
      <span class="mini-stat">已过决策步 ${elapsed} / ${L_MAX}</span>
      <span class="mini-stat orange">模型2动作槽位 ${calledCount}</span>
      <span class="mini-stat slate">默认0动作槽位 ${zeroCount}</span>
      <span class="mini-stat slate">padding ${padding}</span>
      <span class="mini-stat slate">跳过步数 0（时间轴连续）</span>`;
  }

  function drawSafetyHeatmap(f) {
    const container = $('safetyHeatmap');
    const mat = A.safety[f];
    const mask = A.safety_mask[f];
    const rows = [];
    let html = '<div class="sh-head"></div>' + ACTUATOR_SHORT.map((n, j) => `<div class="sh-head" title="${ACTUATORS[j]}">${n}</div>`).join('');
    for (let k = 0; k < 12; k++) {
      const dt = ((k + 1) * 0.25).toFixed(2);
      html += `<div class="sh-rowlab">+${dt}s</div>`;
      for (let j = 0; j < 5; j++) {
        if (!mask[k]) {
          html += `<div class="sh-cell masked" title="masked (超出episode尾部)">—</div>`;
        } else {
          const v = mat[k][j];
          const bg = safetyColor(v);
          html += `<div class="sh-cell" style="background:${bg}" title="未来 +${dt}s · ${ACTUATORS[j]} · S=${v.toFixed(4)}">${v.toFixed(2)}</div>`;
        }
      }
    }
    // 列均值（每个执行器未来 12 步安全向量均值，即门控依据）
    const cm = actColMeans(f);
    html += `<div class="sh-rowlab" style="color:#c2d6e8">列均值</div>`;
    for (let j = 0; j < 5; j++) {
      const m = cm ? cm[j] : 0;
      const low = !!cm && m < GATE_TH;
      html += `<div class="sh-cell mean-row ${low ? 'low' : ''}" title="${ACTUATORS[j]} 未来12步安全向量均值=${m.toFixed(4)}${low ? ' < 0.95 → 触发调用模型2' : ' ≥ 0.95'}">${m.toFixed(3)}</div>`;
    }
    container.innerHTML = html;

    const gateEl = $('gateBox');
    const terminal = A.is_tail[f] || A.phase_keys[f] === 'DONE' || A.phase_keys[f] === 'FAILED';
    let lowActs = [];
    if (cm) cm.forEach((m, j) => { if (m < GATE_TH) lowActs.push(`${ACTUATOR_SHORT[j]}=${m.toFixed(4)}`); });
    const colText = cm ? cm.map((m, j) => `${ACTUATOR_SHORT[j]} ${m.toFixed(4)}`).join(' · ') : '-';
    if (terminal) {
      gateEl.className = 'gate-box terminal';
      gateEl.innerHTML = `<div class="g-title">GATE · 终态/尾段</div>任务已结束或处于完成后尾段：不调用模型 2；本决策步动作历史槽位记全 0 默认动作（mask=1，不跳过）。`;
    } else if (cm && lowActs.length === 0) {
      gateEl.className = 'gate-box hold';
      gateEl.innerHTML = `<div class="g-title">GATE · 不调用模型 2（全部执行器 ≥ 0.95 · 安全保持）</div>各执行器安全向量均值：<b>${colText}</b>，全部 ≥ 0.95 → 保持并延续上一动作继续运动；本决策步动作历史槽位按规范记为 <b>全 0 默认动作</b>，时间槽保留不跳过。`;
    } else {
      gateEl.className = 'gate-box call';
      gateEl.innerHTML = `<div class="g-title">GATE · 调用模型 2（${lowActs.length ? lowActs.join('、') + ' &lt; 0.95' : '无有效窗口'}）</div>各执行器安全向量均值：<b>${colText}</b>；只要有一个执行器列均值 &lt; 0.95（此处 ${lowActs.length ? lowActs.join('、') : '无有效未来步'}）→ 调用模型 2 输出动作；本决策步动作历史槽位写入模型 2 执行动作（后续样本的历史中可见）。`;
    }
  }

  function updateBboxAndDone(f) {
    const b = A.bbox[f];
    $('bboxCoords').textContent = `[${b.map((v) => v.toFixed(3)).join(', ')}]`;
    const W = (meta.fixed_camera && meta.fixed_camera.width) || 128;
    const px = b.map((v) => (v * W).toFixed(1));
    const camYaw = A.camera_base_yaw_rad ? (A.camera_base_yaw_rad[f] * 180 / Math.PI).toFixed(1) : null;
    const camRot = A.camera_rotation_y_rad ? (A.camera_rotation_y_rad[f] * 180 / Math.PI).toFixed(1) : null;
    $('bboxMeta').textContent = `px [${px.join(', ')}] · valid=${A.bbox_valid[f]} · visible=${(A.bbox_visible[f] * 100).toFixed(1)}%` + (camYaw != null ? ` · 底座偏航=${camYaw}° · 相机绕竖直轴=${camRot}°` : '');
    if ($('placeBboxCoords')) {
      const bp = (A.bbox_place && A.bbox_place[f]) || [0, 0, 0, 0];
      $('placeBboxCoords').textContent = `[${bp.map((v) => v.toFixed(3)).join(', ')}]`;
      if ($('placeBboxMeta')) {
        const ppx = bp.map((v) => (v * W).toFixed(1));
        const pv = A.bbox_place_visible ? A.bbox_place_visible[f] : 0;
        $('placeBboxMeta').textContent = `px [${ppx.join(', ')}] · valid=${A.bbox_place_valid ? A.bbox_place_valid[f] : 0} · visible=${(pv * 100).toFixed(1)}%`;
      }
    }
    $('doneLabels').textContent = `done_now=${A.done_now[f]} · within3s=${A.done_within_3s[f]} · valid=${A.done_valid[f]} · grasp_done=${A.grasp_done_now ? A.grasp_done_now[f] : '-'}`;
    $('doneMeta').textContent = `episode success=${meta.success} · t_confirm=${meta.t_confirm}s · t_success=${meta.t_success}s · 标签来源: bootstrap`;
  }

  // ----------------------------------------------
  // 通用折线图
  // ----------------------------------------------
  function drawLineChart(canvas, series, xLabels, opts) {
    opts = opts || {};
    const { ctx, w, h } = setupCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    const padL = 30, padR = 8, padT = 18, padB = 18;
    const plotW = w - padL - padR, plotH = h - padT - padB;
    let yMin = Infinity, yMax = -Infinity, any = false;
    for (const s of series) for (const v of s.data) { if (v == null || !isFinite(v)) continue; yMin = Math.min(yMin, v); yMax = Math.max(yMax, v); any = true; }
    if (!any) {
      ctx.fillStyle = 'rgba(132,148,169,0.7)';
      ctx.font = '10px "PingFang SC","Microsoft YaHei",sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(opts.emptyText || '无数据', w / 2, h / 2);
      ctx.textAlign = 'left';
      return;
    }
    if (opts.yMinFixed != null) yMin = Math.min(yMin, opts.yMinFixed);
    if (opts.yMaxFixed != null) yMax = Math.max(yMax, opts.yMaxFixed);
    if (yMax - yMin < 1e-6) { yMax += 1; yMin -= 1; }
    const padY = (yMax - yMin) * 0.12;
    yMin -= (opts.zeroIncluded ? 0 : padY);
    yMax += padY;
    if (opts.zeroIncluded) { yMin = Math.min(yMin, 0); yMax = Math.max(yMax, 0); }
    const len = Math.max(...series.map((s) => s.data.length), 2);
    const X = (i) => padL + (i / (len - 1)) * plotW;
    const Y = (v) => padT + plotH - ((v - yMin) / (yMax - yMin)) * plotH;
    // 网格
    ctx.strokeStyle = 'rgba(255,255,255,0.06)';
    ctx.lineWidth = 1;
    for (let g = 0; g <= 3; g++) {
      const yy = padT + (g / 3) * plotH;
      ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(w - padR, yy); ctx.stroke();
      ctx.fillStyle = '#6d7e92'; ctx.font = '8px "JetBrains Mono",monospace';
      const val = yMax - (g / 3) * (yMax - yMin);
      ctx.fillText(val.toFixed(opts.yDigits != null ? opts.yDigits : 2), 3, yy + 3);
    }
    if (yMin < 0 && yMax > 0) {
      ctx.strokeStyle = 'rgba(255,255,255,0.12)';
      ctx.beginPath(); ctx.moveTo(padL, Y(0)); ctx.lineTo(w - padR, Y(0)); ctx.stroke();
    }
    // 阈值线
    if (opts.hLines) {
      for (const hl of opts.hLines) {
        if (hl.y < yMin || hl.y > yMax) continue;
        ctx.save();
        ctx.strokeStyle = hl.color || '#ff5d6c';
        ctx.lineWidth = 1.2;
        ctx.setLineDash([4, 4]);
        ctx.beginPath(); ctx.moveTo(padL, Y(hl.y)); ctx.lineTo(w - padR, Y(hl.y)); ctx.stroke();
        ctx.restore();
        ctx.fillStyle = hl.color || '#ff5d6c';
        ctx.font = '8px "JetBrains Mono",monospace';
        ctx.fillText(hl.label || '', w - padR - 32, Y(hl.y) - 3);
      }
    }
    // x 标签
    if (xLabels) {
      ctx.fillStyle = '#6d7e92'; ctx.font = '8px "JetBrains Mono",monospace';
      const ticks = Math.min(6, len);
      for (let t = 0; t < ticks; t++) {
        const i = Math.round((t / Math.max(1, ticks - 1)) * (len - 1));
        const x = X(i);
        ctx.textAlign = t === 0 ? 'left' : (t === ticks - 1 ? 'right' : 'center');
        ctx.fillText(xLabels[i] != null ? xLabels[i] : String(i), x, h - 3);
      }
      ctx.textAlign = 'left';
    }
    // 曲线
    for (const s of series) {
      ctx.save();
      ctx.strokeStyle = s.color;
      ctx.lineWidth = s.width || 1.8;
      ctx.lineJoin = 'round';
      ctx.shadowColor = s.color;
      ctx.shadowBlur = 4;
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < s.data.length; i++) {
        const v = s.data[i];
        if (v == null || !isFinite(v)) { started = false; continue; }
        const x = X(i), y = Y(v);
        if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.restore();
      // 点
      if (s.points) {
        for (let i = 0; i < s.data.length; i++) {
          const v = s.data[i];
          if (v == null || !isFinite(v)) continue;
          ctx.fillStyle = s.pointColors ? s.pointColors[i] : s.color;
          ctx.beginPath(); ctx.arc(X(i), Y(v), 2.2, 0, Math.PI * 2); ctx.fill();
        }
      }
    }
    // 图例
    let lx = padL;
    ctx.font = '9px "JetBrains Mono",monospace';
    for (const s of series) {
      if (s.hideLegend) continue;
      ctx.fillStyle = s.color;
      ctx.fillRect(lx, 4, 9, 2.5);
      ctx.fillStyle = '#a9bccf';
      ctx.fillText(s.name, lx + 12, 9);
      lx += 14 + ctx.measureText(s.name).width + 12;
    }
  }

  // 状态曲线
  function writeStateChannelInfo(channel) {
    const infoMap = {
      q: '43维状态中的 q[0..3]（rad）',
      qd: '状态中的 qd[4..7]（rad/s）',
      tau: '状态中的 tau[8..11]（N·m）',
      grip: 'force_L[25], force_R[26], force_target[27]（N）',
      gap: 'gap[20]（m）, slip[28]（m）',
      gripmode: 'mode[22..24] one-hot, contact_flag[29]',
    };
    $('stateChannelInfo').textContent = infoMap[channel] || '';
  }

  function drawStateChart(f) {
    const channel = currentStateChannel;
    writeStateChannelInfo(channel);
    const winFrames = [];
    for (let k = 11; k >= 0; k--) winFrames.push(f - k);
    const states = winFrames.map((idx) => A.states[idx]);
    const xLabels = winFrames.map((idx) => A.times[idx].toFixed(2) + 's');
    let series = [];
    if (channel === 'q') {
      series = [0, 1, 2, 3].map((j, i) => ({ name: 'J' + (j + 1), color: ACT_COLORS[i], data: states.map((s) => s[j]) }));
    } else if (channel === 'qd') {
      series = [4, 5, 6, 7].map((j, i) => ({ name: 'J' + (i + 1) + ' qd', color: ACT_COLORS[i], data: states.map((s) => s[j]) }));
    } else if (channel === 'tau') {
      series = [8, 9, 10, 11].map((j, i) => ({ name: 'J' + (i + 1) + ' τ', color: ACT_COLORS[i], data: states.map((s) => s[j]) }));
    } else if (channel === 'grip') {
      series = [
        { name: 'force_L', color: '#4fd1ff', data: states.map((s) => s[25]) },
        { name: 'force_R', color: '#ffb454', data: states.map((s) => s[26]) },
        { name: 'F_target', color: '#3fe0a0', data: states.map((s) => s[27]) },
      ];
    } else if (channel === 'gap') {
      series = [
        { name: 'gap(m)', color: '#4fd1ff', data: states.map((s) => s[20]) },
        { name: 'slip(m)', color: '#ff7a9c', data: states.map((s) => s[28]) },
      ];
    } else if (channel === 'gripmode') {
      series = [
        { name: 'open', color: '#5a8fd6', data: states.map((s) => s[22]) },
        { name: 'close', color: '#c69544', data: states.map((s) => s[23]) },
        { name: 'force', color: '#3fb590', data: states.map((s) => s[24]) },
        { name: 'contact', color: '#ff7a9c', data: states.map((s) => s[29]) },
      ];
    }
    drawLineChart($('stateChart'), series, xLabels, { zeroIncluded: channel !== 'gripmode', yDigits: channel === 'tau' ? 1 : 2 });
  }

  // 模型2动作标签图
  function drawActionChart(f) {
    const target = A.action_target[f];
    const mask = A.action_target_mask[f];
    const dataDeltas = [0, 1, 2, 3].map((j) => target.map((row, k) => (mask[k] ? row[j] : null)));
    const anyValid = mask.some((v) => v);
    const series = [0, 1, 2, 3].map((j) => ({ name: 'Δq' + (j + 1), color: ACT_COLORS[j], data: dataDeltas[j], points: true }));
    if (!anyValid) {
      drawLineChart($('actionChart'), [], null, { emptyText: '终态/尾段：无未来动作标签（mask 全 0）' });
    } else {
      drawLineChart($('actionChart'), series, target.map((_, k) => '+' + ((k) * 0.25).toFixed(2) + 's'), { });
    }
    // 夹爪总结
    const chips = [];
    const validRows = target.map((row, k) => ({ row, k })).filter((x) => mask[x.k]);
    if (validRows.length) {
      const modeSeq = [];
      for (const { row } of validRows) {
        const mi = row[4] > 0.5 ? 0 : (row[5] > 0.5 ? 1 : (row[6] > 0.5 ? 2 : -1));
        const nm = ['open', 'close', 'force'][mi] || '-';
        if (!modeSeq.length || modeSeq[modeSeq.length - 1].nm !== nm) modeSeq.push({ nm, count: 1 });
        else modeSeq[modeSeq.length - 1].count++;
      }
      const gapVals = validRows.map(({ row }) => row[7]);
      const fVals = validRows.map(({ row }) => row[8]);
      chips.push(`<span class="act-chip">有效动作步 ${validRows.length}/12</span>`);
      chips.push(`<span class="act-chip">夹爪模式 ${modeSeq.map((m) => `${m.nm}×${m.count}`).join(' → ')}</span>`);
      chips.push(`<span class="act-chip">Δgap [${Math.min(...gapVals).toFixed(3)}, ${Math.max(...gapVals).toFixed(3)}] m</span>`);
      chips.push(`<span class="act-chip">F_target max ${Math.max(...fVals).toFixed(1)} N</span>`);
      chips.push(`<span class="act-chip ${meta.task_type === 'pick' ? 'pick' : 'move'}">task: ${meta.task_type}</span>`);
    } else {
      chips.push(`<span class="act-chip">无有效动作标签（终态/尾段）</span>`);
    }
    $('actionSummary').innerHTML = chips.join('');
  }

  // ============================================================
  // 底部统计图
  // ============================================================
  function drawStatsCharts() {
    // 1) 门控指标：各执行器列均值的最小值 + 12×5 整体均值随时间
    const frames = [];
    for (let f = taskStart; f < N; f++) frames.push(f);
    const vals = frames.map((f) => minActMean(f));
    const overall = frames.map((f) => A.safety_mean[f]);
    const pointColors = frames.map((f) => A.model2_called[f] ? '#ffb454' : '#7f95ad');
    const xLabels = frames.map((f) => A.times[f].toFixed(1) + 's');
    drawLineChart($('safetySeriesCanvas'), [
      {
        name: 'min_j(act_mean_j)', color: '#4fd1ff', data: vals, width: 2,
        points: true, pointColors,
      },
      { name: 'mean(12×5)', color: '#6f8ca8', data: overall, width: 1.1 },
    ], xLabels, {
      hLines: [{ y: 0.95, color: '#ff5d6c', label: 'gate 0.95' }],
      yMinFixed: 0.88, yMaxFixed: 1.0, yDigits: 2,
    });

    // 2) 各执行器安全均值柱状
    const stats = D.stats.safety_per_actuator;
    const names = ['J1 底座', 'J2 肩', 'J3 肘', 'J4 腕', 'G 夹爪'];
    const keys = ['J1_base_yaw', 'J2_shoulder', 'J3_elbow', 'J4_wrist', 'G_gripper'];
    const means = keys.map((k) => stats[k].mean);
    const c = $('actuatorBarCanvas');
    const { ctx, w, h } = setupCanvas(c);
    ctx.clearRect(0, 0, w, h);
    const padL = 34, padR = 12, padT = 20, padB = 26;
    const plotW = w - padL - padR, plotH = h - padT - padB;
    const yLo = 0.88, yHi = 1.0;
    const Y = (v) => padT + plotH - ((clamp(v, yLo, yHi) - yLo) / (yHi - yLo)) * plotH;
    ctx.strokeStyle = 'rgba(255,255,255,0.06)';
    for (let g = 0; g <= 3; g++) {
      const val = yLo + (g / 3) * (yHi - yLo);
      const yy = Y(val);
      ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(w - padR, yy); ctx.stroke();
      ctx.fillStyle = '#6d7e92'; ctx.font = '8px "JetBrains Mono",monospace';
      ctx.fillText(val.toFixed(2), 4, yy + 3);
    }
    // threshold
    ctx.save(); ctx.strokeStyle = '#ff5d6c'; ctx.setLineDash([4, 4]); ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.moveTo(padL, Y(0.95)); ctx.lineTo(w - padR, Y(0.95)); ctx.stroke(); ctx.restore();
    ctx.fillStyle = '#ff8a95'; ctx.font = '8px "JetBrains Mono",monospace';
    ctx.fillText('0.95', w - padR - 24, Y(0.95) - 3);
    const bw = plotW / means.length;
    means.forEach((m, i) => {
      const x = padL + i * bw + bw * 0.24;
      const y = Y(m);
      const barW = bw * 0.52;
      const col = m >= 0.95 ? '#3fe0a0' : '#ffb454';
      ctx.fillStyle = col;
      roundRect(ctx, x, y, barW, (padT + plotH) - y, 4); ctx.fill();
      ctx.fillStyle = '#e8f3ff';
      ctx.font = 'bold 9px "JetBrains Mono",monospace';
      ctx.textAlign = 'center';
      ctx.fillText(m.toFixed(3), x + barW / 2, y - 5);
      ctx.fillStyle = '#8fa2b6';
      ctx.font = '9px "PingFang SC","Microsoft YaHei",sans-serif';
      ctx.fillText(names[i], x + barW / 2, h - 8);
      ctx.textAlign = 'left';
    });
    const trig = D.stats.gate.trigger_frames_by_actuator || {};
    const trigTxt = ['J1_base_yaw', 'J2_shoulder', 'J3_elbow', 'J4_wrist', 'G_gripper'].map((k, i) => `${names[i]} ${trig[k] != null ? trig[k] : '-'}`).join(' / ');
    $('barNote').textContent = `门控规则：任一执行器列均值 < 0.95 → 调用模型2；调用 ${D.stats.gate.called_steps} 步 / 未调用(默认0) ${D.stats.gate.uncalled_zero_slot_steps} 步 · 调用比例 ${(D.stats.gate.called_ratio * 100).toFixed(1)}% · 各列触发帧数：${trigTxt} · 柱为全轨迹未来3秒安全标签均值。`;

    // 3) bbox 可见率
    const visData = [];
    const frameLabels = [];
    const placeVisData = [];
    for (let f = 0; f < N; f++) {
      visData.push(A.bbox_valid[f] ? A.bbox_visible[f] : null);
      placeVisData.push((A.bbox_place_valid && A.bbox_place_valid[f]) ? A.bbox_place_visible[f] : null);
      frameLabels.push(A.times[f].toFixed(1) + 's');
    }
    drawLineChart($('bboxVisCanvas'), [
      { name: 'grasp visible_ratio', color: '#4fd1ff', data: visData, width: 1.8, points: true },
      { name: 'place visible_ratio', color: '#ffb454', data: placeVisData, width: 1.8, points: true },
    ], frameLabels, {
      yMinFixed: 0, yMaxFixed: 1, yDigits: 2,
    });
  }

  // ============================================================
  // 帧切换 / 播放
  // ============================================================
  function setFrame(f, pause) {
    if (pause) setPlaying(false);
    curFrame = clamp(Math.round(f), 0, N - 1);
    updatePlayerUI();
  }
  function setPlaying(v) {
    playing = v;
    $('btnPlay').textContent = playing ? '⏸ 暂停' : '▶ 播放';
    if (playing) { playLast = performance.now(); playAcc = 0; }
  }
  function tick(now) {
    if (playing) {
      const dt = Math.min((now - playLast) / 1000, 0.2);
      playLast = now;
      const speed = parseFloat($('speedSel').value) || 1;
      playAcc += dt * speed * 4; // 4 fps 基准
      let moved = false;
      while (playAcc >= 1) {
        playAcc -= 1;
        moved = true;
        if (curFrame >= N - 1) {
          if ($('loopChk').checked) curFrame = 0;
          else { curFrame = N - 1; setPlaying(false); break; }
        } else {
          curFrame++;
        }
      }
      if (moved) updatePlayerUI();
    }
    requestAnimationFrame(tick);
  }

  function bindEvents() {
    $('btnPlay').addEventListener('click', () => setPlaying(!playing));
    $('btnPrev').addEventListener('click', () => setFrame(curFrame - 1, true));
    $('btnNext').addEventListener('click', () => setFrame(curFrame + 1, true));
    $('frameSlider').addEventListener('input', (e) => setFrame(parseFloat(e.target.value), true));
    $('toggleBbox').addEventListener('change', renderFrameImage);
    $('toggleEE').addEventListener('change', renderFrameImage);
    $('stateChannelSel').addEventListener('change', (e) => {
      currentStateChannel = e.target.value;
      if (curFrame >= taskStart) drawStateChart(curFrame);
    });
    // timeline 交互
    const tl = $('timelineCanvas');
    function tlFrameFromEvent(e) {
      const rect = tl.getBoundingClientRect();
      const x = clamp(e.clientX - rect.left, 0, rect.width - 1);
      const hit = timelineHit || { w: rect.width, n: N };
      return clamp(Math.floor((x / rect.width) * N), 0, N - 1);
    }
    tl.addEventListener('pointerdown', (e) => {
      draggingTimeline = true;
      try { tl.setPointerCapture(e.pointerId); } catch (err) {}
      setFrame(tlFrameFromEvent(e), true);
    });
    tl.addEventListener('pointermove', (e) => { if (draggingTimeline) setFrame(tlFrameFromEvent(e), true); });
    tl.addEventListener('pointerup', (e) => { draggingTimeline = false; try { tl.releasePointerCapture(e.pointerId); } catch (err) {} });
    tl.addEventListener('pointercancel', () => { draggingTimeline = false; });

    window.addEventListener('resize', () => {
      renderFrameImage();
      drawTimeline();
      drawStatsCharts();
      if (curFrame >= taskStart) {
        drawActionHistory(curFrame);
        drawStateChart(curFrame);
        drawActionChart(curFrame);
      }
    });
    window.addEventListener('keydown', (e) => {
      if (e.target && ['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName)) return;
      if (e.code === 'Space') { e.preventDefault(); setPlaying(!playing); }
      else if (e.code === 'ArrowLeft') { e.preventDefault(); setFrame(curFrame - 1, true); }
      else if (e.code === 'ArrowRight') { e.preventDefault(); setFrame(curFrame + 1, true); }
    });
  }

  // ============================================================
  // 切换 Episode（按需加载 data/episodes/ep_XXXXXX.js）
  // ============================================================
  function applyEpisode(payload) {
    setPlaying(false);
    const m = payload.meta;
    currentEpisodeId = m.episode_id;
    if ($('epQuickSel')) $('epQuickSel').value = m.episode_id;
    D = {
      name: IDX.datasetName,
      subtitle: IDX.subtitle,
      meta: m,
      camera: IDX.camera,
      instructions: IDX.instructions,
      target_types: IDX.target_types,
      obstacle_types: IDX.obstacle_types,
      stats: Object.assign({}, payload.stats, { episodes: IDX.totalEpisodes }),
      validation: payload.validation,
      timeline: payload.timeline,
      arrays: payload.arrays,
      debug: payload.debug,
    };
    A = payload.arrays;
    meta = m;
    N = A.times.length;
    taskStart = payload.timeline.task_start_frame;
    L_MAX = m.l_max || 160;
    FRAME_DIR = '../dataset_v8/episodes/' + m.episode_id + '/frames/cam0/';
    files = payload.timeline.frame_files;
    imgCache.clear();
    stripBuilt = false;
    curFrame = chooseDefaultFrame();
    computeActionScale();
    initHeader();
    initStatStrip();
    initSidebar();
    buildVideoStrip();
    updatePlayerUI();
    drawStatsCharts();
    // 让左侧列表当前选中的 Episode 自动滚动到可见位置
    try {
      const activeBtn = document.querySelector('#episodeList .ep-btn.active');
      if (activeBtn && activeBtn.scrollIntoView) activeBtn.scrollIntoView({ block: 'nearest' });
    } catch (e) {}
    for (let f = 0; f < N; f++) getImg(f);
    try { history.replaceState(null, '', '#' + m.episode_id); } catch (e) {}
    requestAnimationFrame(() => {
      updatePlayerUI();
      drawStatsCharts();
    });
  }

  function initQuickSel() {
    const sel = $('epQuickSel');
    if (!sel) return;
    sel.innerHTML = IDX.episodes.map((e) =>
      `<option value="${e.episode_id}">${e.episode_id} · #${e.instruction_id} ${e.task_type === 'pick' ? '抓取' : '推动'} · S${e.initial_state_id} · ${e.target_name}</option>`
    ).join('');
    sel.value = FIRST_EP;
    sel.addEventListener('change', () => loadEpisode(sel.value));
  }

  function loadEpisode(id) {
    if (!id || id === currentEpisodeId) return;
    const cached = window.__EP_DATA__ && window.__EP_DATA__[id];
    if (cached) { applyEpisode(cached); return; }
    if (loadingEpisodeId === id) return;
    loadingEpisodeId = id;
    $('subtitle').textContent = `正在加载 ${id} …`;
    const s = document.createElement('script');
    s.src = 'data_v9/episodes/' + id + '.js';
    s.onload = () => {
      loadingEpisodeId = null;
      const payload = window.__EP_DATA__ && window.__EP_DATA__[id];
      if (payload) applyEpisode(payload);
      else $('subtitle').textContent = '加载失败：' + id;
    };
    s.onerror = () => {
      loadingEpisodeId = null;
      $('subtitle').textContent = '加载失败：' + id;
    };
    document.head.appendChild(s);
  }

  // ============================================================
  // 启动
  // ============================================================
  function init() {
    initFilters();
    initShapeTable();
    bindEvents();
    initQuickSel();
    // 先记录初始 URL hash，再加载默认 Episode（applyEpisode 会 replaceState 当前 id 到 hash）
    const initialHashId = (location.hash || '').replace(/^#/, '');
    applyEpisode(window.__EP_DATA__[FIRST_EP]);
    if (initialHashId && initialHashId !== FIRST_EP && IDX.episodes.some((e) => e.episode_id === initialHashId)) loadEpisode(initialHashId);
    window.addEventListener('hashchange', () => {
      const id = (location.hash || '').replace(/^#/, '');
      if (id && id !== currentEpisodeId && IDX.episodes.some((e) => e.episode_id === id)) loadEpisode(id);
    });
    requestAnimationFrame(() => {
      updatePlayerUI();
      drawStatsCharts();
      requestAnimationFrame(tick);
    });
  }
  init();
})();
