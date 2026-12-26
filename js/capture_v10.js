/* ============================================================
 * capture_v8.js — 高位中央固定高度相机（绕竖直轴随底座同步旋转）+ 128×128 + L_MAX=160（500 条训练集）
 * 基于 capture_v7.js，不修改旧文件，输出独立 dataset_v8。
 * 单相机 cam0 固定在桌面中央高处（位置/高度固定、不随臂平移，始终俯视桌面中心）；
 * 相机绕垂直于桌面的竖直轴（Z 轴）旋转，旋转角与机械臂底座偏航 q[0] 保持一致：
 *   camera.quaternion = R_y(-q[0]) * lookDownQuat  （与 armParts.baseYaw.rotation.y 同向同角）
 * 输出单路 128×128 RGB 帧；bbox/state 2D 投影均在当前帧旋转后的相机图像坐标系下计算；
 * 初始状态与目标/放置位置在全桌面可达区域随机采样（不强制 v7 的 >=100° 角度差约束）。
 * 单一 cam0 同时提供画面、bbox 目标框与 ee_2d 投影。
 * 复用 Robot.Simulator + 轻量 three.js 场景，离线生成一条完整 Episode：
 *   初始静止补帧 → 张开→移臂→下降→闭合→力控→提升→搬运→下放→释放→回位
 *   → 完成后 3s 尾段
 * 每条轨迹按 0.25s 决策步记录：
 *   128×128 RGB 帧（相机绕竖直轴随底座同步转动）、43维状态、9维动作、完整动作历史槽位、
 *   12×5 安全矩阵标签、2D目标框、完成标签、12×9 动作标签
 * ============================================================ */
(function () {
  'use strict';
  const M = window.M;
  const Robot = window.Robot;
  const { PHASES, PHASE_INDEX } = Robot;
  const A = Robot.ARM;
  const clamp = (x, a, b) => Math.max(a, Math.min(b, x));

  // ---------------- 采集配置 ----------------
  const CFG = {
    W: 128,
    H: 128,
    FPS: 4,
    DECISION_DT: 0.25,
    DT_PHYS: 1 / 240,
    STEPS_PER_DECISION: 60,
    PRE_ROLL: 11,      // 11 帧初始静止 + 当前 t=0 帧 = 完整 12 帧 / 3s 输入窗口
    TAIL_STEPS: 12,    // 完成后 3s 尾段
    L_MAX: 160,   // v5：扩大范围 + 任意方向 push 后动作历史加长到 160 步，保证完整历史不截断
    FOV: 50,
    // v7：相机安装在桌面中央高处（位置/高度固定），垂直俯视桌面中心；
    // 视角绕垂直桌面的竖直轴（Z 轴）旋转，旋转角与机械臂底座偏航 q[0] 保持一致。
    CAM_POS: [-0.18, 2.05, 0.00],
    // 相机正下方桌面中心点（固定不变，保证高度固定、只绕竖直轴旋转，不做俯仰跟随）
    CAM_LOOK: [-0.18, 0.00, 0.00],
    SAFETY_DIV: 0.15,  // 安全映射校准：S = 1 - 2*clip(rawRisk / SAFETY_DIV, 0, 1)
    SAFETY_THRESHOLD: 0.95,
  };

  // ---------------- 场景配置 ----------------
  const OBSTACLES = [
    { id: 'O0', name: '方块障碍', kind: 'box', pos: [0.20, 0, -0.22], size: [0.05, 0.05, 0.05], color: 0x9298a2, bound: 0.043 },
    { id: 'O1', name: '圆柱罐', kind: 'cylinder', pos: [0.17, 0, 0.05], radius: 0.0225, height: 0.08, color: 0x1fb7b0, bound: 0.048 },
    { id: 'O2', name: '细高柱', kind: 'cylinder', pos: [-0.12, 0, -0.25], radius: 0.009, height: 0.13, color: 0x3c4552, bound: 0.066 },
    { id: 'O3', name: '薄挡板', kind: 'box', pos: [0.23, 0, 0.26], size: [0.12, 0.07, 0.012], color: 0xe0b23a, bound: 0.07 },
    { id: 'O4', name: '低矮长条', kind: 'box', pos: [-0.15, 0, 0.09], size: [0.13, 0.012, 0.03], color: 0xd8dde5, bound: 0.067 },
  ];
  const DISTRACTORS = [
    { id: 'D0', name: '蓝色圆柱体', kind: 'cylinder', pos: [0.145, 0, -0.105], radius: 0.03, height: 0.09, color: 0x2f86e8, bound: 0.045 },
    { id: 'D1', name: '黄色长方体', kind: 'box', pos: [-0.075, 0, -0.18], size: [0.07, 0.045, 0.045], color: 0xe8b62a, bound: 0.042 },
  ];
  const TARGET_DEF = { id: 'T0', name: '红色立方体', physics: 'cube', kind: 'box', pos: [A.pick.x, 0, A.pick.z], size: [0.06, 0.06, 0.06], color: 0xe8452a, mass: 0.35 };
  const TARGET_TYPES = [
    { id: 0, name: '红色立方体', physics: 'cube', kind: 'box', size: [0.06, 0.06, 0.06], color: 0xe8452a, mass: 0.35 },
    { id: 1, name: '蓝色圆柱体', physics: 'cylinder', kind: 'cylinder', radius: 0.03, height: 0.09, color: 0x2f86e8, mass: 0.45 },
    { id: 2, name: '黄色长方体', physics: 'yellow_box', kind: 'box', size: [0.07, 0.045, 0.045], color: 0xe8b62a, mass: 0.40 },
    { id: 3, name: '绿色高盒', physics: 'green_box', kind: 'box', size: [0.04, 0.09, 0.04], color: 0x2fb46a, mass: 0.30 },
    { id: 4, name: '紫色扁圆柱', physics: 'purple_cylinder', kind: 'cylinder', radius: 0.035, height: 0.04, color: 0x8b5cf6, mass: 0.50 },
  ];

  const INSTRUCTIONS = [
    { id: 0, task: 'move', target_id: 0, object: '红色立方体', text: '推动红色立方体到桌面上指定的放置区' },
    { id: 1, task: 'pick', target_id: 0, object: '红色立方体', text: '抓起红色立方体并放到桌面上指定的放置区' },
    { id: 2, task: 'move', target_id: 1, object: '蓝色圆柱体', text: '推动蓝色圆柱体到桌面上指定的放置区' },
    { id: 3, task: 'pick', target_id: 1, object: '蓝色圆柱体', text: '抓起蓝色圆柱体并放到桌面上指定的放置区' },
    { id: 4, task: 'move', target_id: 2, object: '黄色长方体', text: '推动黄色长方体到桌面上指定的放置区' },
    { id: 5, task: 'pick', target_id: 2, object: '黄色长方体', text: '抓起黄色长方体并放到桌面上指定的放置区' },
    { id: 6, task: 'move', target_id: 3, object: '绿色高盒', text: '推动绿色高盒到桌面上指定的放置区' },
    { id: 7, task: 'pick', target_id: 3, object: '绿色高盒', text: '抓起绿色高盒并放到桌面上指定的放置区' },
    { id: 8, task: 'move', target_id: 4, object: '紫色扁圆柱', text: '推动紫色扁圆柱到桌面上指定的放置区' },
    { id: 9, task: 'pick', target_id: 4, object: '紫色扁圆柱', text: '抓起紫色扁圆柱并放到桌面上指定的放置区' },
  ];

  // ---------------- v5 全桌面可达范围与随机摆放配置 ----------------
  // 桌面物理范围 x∈[-0.93,0.57], z∈[-0.45,0.45]；机械臂底座 (-0.45,0)，
  // 通过 IK 可达 + 底座避让 + 表格边缘余量，目标/放置区可在整个可达桌面区域自由采样。
  const V2_RANGES = {
    target_x: [-0.88, 0.18],
    target_z: [-0.41, 0.41],
    place_x: [-0.88, 0.18],
    place_z: [-0.41, 0.41],
    place_min_dist: 0.10,
    place_min_z_offset: 0.10,          // 兼容字段（v5 不再强制 +z 方向）
    force_target: [7.0, 9.5],
    obstacle_x: [-0.86, 0.16],
    obstacle_z: [-0.40, 0.40],
    distractor_x: [-0.80, 0.20],
    distractor_z: [-0.35, 0.35],
    target_bounds: [0.015, 0.985],
    target_visible_min: 0.72,
    min_reach: 0.20,                   // 机械臂底座附近避让半径
    max_reach: 0.65,
    table_x: [-0.93, 0.57],
    table_z: [-0.45, 0.45],
    push_gap_pad: 0.016,
  };
  // v8：全桌面随机分布（不强制大角度差；与 v7 验证集的 >=100° 约束不同）
  const V7_YAW_CFG = {
    min_init_target_diff_deg: 0,
    layout_try_max: 200,
  };
  function _wrapRad(a) { return Math.atan2(Math.sin(a), Math.cos(a)); }
  function _yawOfPoint(x, z) { return Math.atan2(z - A.base[2], x - A.base[0]); }

  // ---------------- v10 宽范围机械臂初始状态随机化配置 ----------------
  // 初始状态用末端工具位姿(x,y,z)参数化：x/z 覆盖可达桌面全区域，y 覆盖桌面到最大可达高度的 10 个高度带；
  // solveIK 保证夹爪竖直向下且关节空间合法；再拒绝与目标/障碍物/干扰物重叠的低位初始位姿。
  const V3_INIT_CFG = {
    x_range: [-0.88, 0.18],
    z_range: [-0.41, 0.41],
    y_range: [0.06, 0.66],
    num_states: 10,
    min_tool_y: 0.05,
    min_reach: 0.18,
    max_reach: 0.67,
    max_ik_error: 0.002,
  };

  function _initPoseClear(x, y, z, avoid) {
    if (!avoid) return true;
    const toolR = 0.055, toolHalfH = 0.055;
    if (avoid.target && avoid.typeDef) {
      const td = avoid.typeDef;
      const ox = avoid.target.x, oz = avoid.target.z;
      const orad = td.kind === 'cylinder' ? td.radius : Math.max(td.size[0], td.size[2]) * 0.5;
      const oh = td.kind === 'cylinder' ? td.height : td.size[1];
      if (Math.hypot(x - ox, z - oz) < toolR + orad + 0.015 && (y - toolHalfH) < oh + 0.02) return false;
    }
    for (const list of [avoid.obstacles || [], avoid.distractors || []]) {
      for (const o of list) {
        const ox = o.pos[0], oz = o.pos[2];
        const ob = o.bound || (o.kind === 'cylinder' ? o.radius : Math.max(o.size[0], o.size[2]) * 0.5);
        const oh = o.kind === 'cylinder' ? o.height : o.size[1];
        if (Math.hypot(x - ox, z - oz) < toolR + ob + 0.015 && (y - toolHalfH) < oh + 0.02) return false;
      }
    }
    return true;
  }

  function sampleV3InitState(rng, forcedStateId, avoid) {
    const C = V3_INIT_CFG;
    const bandId = forcedStateId != null
      ? clamp(Math.round(Number(forcedStateId) || 0), 0, C.num_states - 1)
      : Math.floor(rng() * C.num_states);
    const y0 = C.y_range[0] + (C.y_range[1] - C.y_range[0]) * bandId / C.num_states;
    const y1 = C.y_range[0] + (C.y_range[1] - C.y_range[0]) * (bandId + 1) / C.num_states;
    let tx = -0.18, ty = (y0 + y1) / 2, tz = 0;
    let found = false;
    for (let t = 0; t < 500; t++) {
      const x = C.x_range[0] + (C.x_range[1] - C.x_range[0]) * rng();
      const z = C.z_range[0] + (C.z_range[1] - C.z_range[0]) * rng();
      const y = y0 + (y1 - y0) * rng();
      const r = Math.hypot(x - A.base[0], z - A.base[2]);
      if (r < C.min_reach || r > C.max_reach) continue;
      if (_ikErrorAt(x, y, z) > C.max_ik_error) continue;
      if (!_initPoseClear(x, y, z, avoid)) continue;
      tx = x; ty = y; tz = z; found = true; break;
    }
    if (!found) {
      for (let t = 0; t < 500; t++) {
        const x = -0.45 + (rng() * 2 - 1) * 0.30;
        const z = (rng() * 2 - 1) * 0.30;
        const y = (y0 + y1) * 0.5;
        if (_ikErrorAt(x, y, z) <= C.max_ik_error) { tx = x; ty = y; tz = z; break; }
      }
    }
    return {
      state_id: bandId,
      partition_index: bandId,
      height_band: { id: bandId, y_min: +y0.toFixed(4), y_max: +y1.toFixed(4) },
      tool_init: [+tx.toFixed(4), +ty.toFixed(4), +tz.toFixed(4)],
      ranges: {
        x: C.x_range.slice(), y: C.y_range.slice(), z: C.z_range.slice(),
        num_states: C.num_states, min_reach: C.min_reach, max_reach: C.max_reach,
      },
      note: 'v10 宽范围初始状态：x/z 覆盖可达桌面全区域，y 覆盖 0.06–0.66m 的 10 个高度带；solveIK 保证夹爪竖直向下；拒绝与目标/障碍物重叠的低位初始位姿。',
    };
  }

  // 将采样到的初始工具位姿写入 Simulator（覆盖 reset 的默认 home 初始位姿）
  function applyV3InitState(simObj, init) {
    const q0 = simObj.solveIK(init.tool_init);
    const fk = simObj.fk(q0);
    const tool = fk.pos.slice();
    const err = Math.hypot(tool[0] - init.tool_init[0], tool[1] - init.tool_init[1], tool[2] - init.tool_init[2]);
    simObj.q = q0.slice();
    simObj.qd = [0, 0, 0, 0];
    simObj.tDes = tool.slice();
    simObj.traj = null;
    simObj.toolPos = tool.slice();
    simObj.toolYaw = q0[0];
    simObj.toolAngle = fk.toolAngle;
    simObj.toolVel = [0, 0, 0];
    simObj.angVelY = 0;
    simObj._prevToolPos = tool.slice();
    simObj._prevYaw = q0[0];
    simObj._jointErr = [0, 0, 0, 0];
    simObj._jointTau = [0, 0, 0, 0];
    simObj._prevQDes = q0.slice();
    simObj.qDesCurrent = q0.slice();
    simObj._manualFrom = q0.slice();
    simObj._manualDelta = [0, 0, 0, 0];
    simObj._manualQTarget = q0.slice();
    simObj._manualPrevTarget = null;
    simObj._manualSeg = null;
    simObj._manualT = 0;
    simObj._manualActive = false;
    simObj._syncToolToWorld(0);
    init.q_init = q0.map((v) => +v.toFixed(6));
    init.tool_actual = tool.map((v) => +v.toFixed(5));
    init.ik_error_m = +err.toFixed(6);
    return init;
  }

  // 当前 Episode 的桌面布局（每条 Episode 独立随机后写入 meta）
  let curObstacles = OBSTACLES.map((o) => Object.assign({}, o));
  let curDistractors = DISTRACTORS.map((d) => Object.assign({}, d));
  let curPlace = { x: A.place.x, z: A.place.z };

  function _distToSegment(px, pz, a, b) {
    const vx = b.x - a.x, vz = b.z - a.z;
    const len2 = vx * vx + vz * vz;
    if (len2 < 1e-12) return Math.hypot(px - a.x, pz - a.z);
    let t = ((px - a.x) * vx + (pz - a.z) * vz) / len2;
    t = clamp(t, 0, 1);
    return Math.hypot(px - (a.x + t * vx), pz - (a.z + t * vz));
  }
  function _pointFree(p, radius, placed) {
    for (const q of placed) {
      if (Math.hypot(p.x - q.x, p.z - q.z) < radius + q.r + 0.015) return false;
    }
    return true;
  }

  // ---------- v5 可达性辅助（IK / 推动路径 / 桌面边缘） ----------
  let _reachSim = null;
  function _ikErrorAt(x, y, z) {
    if (!_reachSim) _reachSim = new Robot.Simulator({ objectType: 'cube', manual: true });
    const q = _reachSim.solveIK([x, y, z]);
    const p = _reachSim.fk(q).pos;
    return Math.hypot(p[0] - x, p[1] - y, p[2] - z);
  }
  function _reachableTablePoint(x, z) {
    const R = V2_RANGES;
    if (x < R.target_x[0] || x > R.target_x[1] || z < R.target_z[0] || z > R.target_z[1]) return false;
    const r = Math.hypot(x - A.base[0], z - A.base[2]);
    if (r < R.min_reach || r > R.max_reach) return false;
    return _ikErrorAt(x, A.graspY, z) <= 0.002 && _ikErrorAt(x, A.liftY, z) <= 0.002;
  }
  function _typeExtentAlong(typeDef, dx, dz) {
    if (typeDef.kind === 'cylinder') return typeDef.radius;
    return typeDef.size[0] * 0.5 * Math.abs(dx) + typeDef.size[2] * 0.5 * Math.abs(dz);
  }
  function _movePushReachable(target, place, typeDef) {
    const R = V2_RANGES;
    let dx = place.x - target.x, dz = place.z - target.z;
    const L = Math.hypot(dx, dz);
    if (L < 1e-6) return false;
    dx /= L; dz /= L;
    const ext = _typeExtentAlong(typeDef, dx, dz);
    const gp = R.push_gap_pad;
    const bx = target.x - dx * (ext + gp + 0.03);
    const bz = target.z - dz * (ext + gp + 0.03);
    const ex = place.x - dx * (ext + gp + 0.004);
    const ez = place.z - dz * (ext + gp + 0.004);
    for (const p of [[bx, bz], [ex, ez]]) {
      if (p[0] < R.table_x[0] + 0.02 || p[0] > R.table_x[1] - 0.02 || p[1] < R.table_z[0] + 0.02 || p[1] > R.table_z[1] - 0.02) return false;
      if (_ikErrorAt(p[0], 0.055, p[1]) > 0.002) return false;
    }
    // 推线不能穿过底座/机械臂底座中心区域
    if (_distToSegment(A.base[0], A.base[2], target, place) < R.min_reach + 0.03) return false;
    return true;
  }

  // v5：在全桌面可达区域拒绝采样桌面布局：
  // 目标与放置区均可在可达桌面区域内任意采样；5 障碍物/2 干扰物不重叠且不挡 target→place 通道
  function sampleV2Layout(rng, typeDef, task) {
    const R = V2_RANGES;
    for (let attempt = 0; attempt < 1600; attempt++) {
      const tx = R.target_x[0] + (R.target_x[1] - R.target_x[0]) * rng();
      const tz = R.target_z[0] + (R.target_z[1] - R.target_z[0]) * rng();
      const target = { x: +tx.toFixed(4), z: +tz.toFixed(4) };
      if (!_reachableTablePoint(target.x, target.z)) continue;

      let place = null;
      for (let pt = 0; pt < 80; pt++) {
        const px = R.place_x[0] + (R.place_x[1] - R.place_x[0]) * rng();
        const pz = R.place_z[0] + (R.place_z[1] - R.place_z[0]) * rng();
        if (!_reachableTablePoint(px, pz)) continue;
        if (Math.hypot(px - target.x, pz - target.z) < R.place_min_dist) continue;
        // v5 move 采用夹持拖动，不再限制推动方向/夹爪朝向；仅要求 target→place 路径避开底座
        if (_distToSegment(A.base[0], A.base[2], target, { x: px, z: pz }) < R.min_reach + 0.03) continue;
        place = { x: +px.toFixed(4), z: +pz.toFixed(4) };
        break;
      }
      if (!place) continue;

      const placed = [
        { x: target.x, z: target.z, r: 0.075 },
        { x: place.x, z: place.z, r: 0.085 },
        { x: A.base[0], z: A.base[2], r: 0.18 },
      ];
      const obstacles = [];
      const O_COLORS = [0x9298a2, 0x1fb7b0, 0x3c4552, 0xe0b23a, 0xd8dde5, 0xb06be0, 0x58a65c, 0xc9784a];
      let ok = true;
      for (let oi = 0; oi < OBSTACLES.length; oi++) {
        const kind = rng() < 0.5 ? 'box' : 'cylinder';
        let def;
        if (kind === 'cylinder') {
          const radius = +(0.012 + 0.038 * rng()).toFixed(4);
          const height = +(0.03 + 0.15 * rng()).toFixed(4);
          def = { id: 'O' + oi, name: '随机圆柱障碍' + oi, kind: 'cylinder', radius, height,
            color: O_COLORS[Math.floor(rng() * O_COLORS.length)], bound: +radius.toFixed(4) };
        } else {
          const w = +(0.03 + 0.11 * rng()).toFixed(4);
          const d = +(0.03 + 0.11 * rng()).toFixed(4);
          const h = +(0.025 + 0.155 * rng()).toFixed(4);
          def = { id: 'O' + oi, name: '随机方体障碍' + oi, kind: 'box', size: [w, h, d],
            color: O_COLORS[Math.floor(rng() * O_COLORS.length)], bound: +(Math.max(w, d) * 0.5).toFixed(4) };
        }
        let sample = null;
        for (let t = 0; t < 240; t++) {
          const p = {
            x: R.obstacle_x[0] + (R.obstacle_x[1] - R.obstacle_x[0]) * rng(),
            z: R.obstacle_z[0] + (R.obstacle_z[1] - R.obstacle_z[0]) * rng(),
          };
          if (!_pointFree(p, def.bound, placed)) continue;
          if (_distToSegment(p.x, p.z, target, place) < def.bound + 0.055) continue;
          sample = p; break;
        }
        if (!sample) { ok = false; break; }
        def.pos = [+sample.x.toFixed(4), 0, +sample.z.toFixed(4)];
        obstacles.push(def);
        placed.push({ x: sample.x, z: sample.z, r: def.bound });
      }
      if (!ok) continue;

      const distractors = [];
      for (const base of DISTRACTORS) {
        let sample = null;
        for (let t = 0; t < 180; t++) {
          const p = {
            x: R.distractor_x[0] + (R.distractor_x[1] - R.distractor_x[0]) * rng(),
            z: R.distractor_z[0] + (R.distractor_z[1] - R.distractor_z[0]) * rng(),
          };
          if (!_pointFree(p, base.bound, placed)) continue;
          if (_distToSegment(p.x, p.z, target, place) < base.bound + 0.065) continue;
          sample = p; break;
        }
        if (!sample) { ok = false; break; }
        const dd = Object.assign({}, base, { pos: [+sample.x.toFixed(4), 0, +sample.z.toFixed(4)] });
        distractors.push(dd);
        placed.push({ x: sample.x, z: sample.z, r: base.bound });
      }
      if (!ok) continue;
      return { target, place, obstacles, distractors };
    }
    throw new Error('v5 layout sampling failed');
  }

  function applyV2Layout(layout, typeDef) {
    curObstacles = layout.obstacles.map((o) => Object.assign({}, o));
    curDistractors = layout.distractors.map((d) => Object.assign({}, d));
    curPlace = { x: layout.place.x, z: layout.place.z };
    for (let i = 0; i < obstacleEntries.length; i++) {
      rebuildStaticObject(obstacleEntries[i], curObstacles[i], true);
    }
    for (let i = 0; i < distractorEntries.length; i++) {
      const def = curDistractors[i];
      distractorEntries[i].def = def;
      distractorEntries[i].group.position.set(def.pos[0], def.pos[1], def.pos[2]);
    }
    placeRing.position.set(layout.place.x, 0.0012, layout.place.z);
    configureScene(typeDef);
  }

  // ============================================================
  // 1. three.js 场景
  // ============================================================
  const canvas = document.getElementById('captureCanvas');
  const statusEl = document.getElementById('status');
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(1);
  renderer.setSize(CFG.W, CFG.H, false);
  canvas.style.width = '256px';
  canvas.style.height = '256px';
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.1;
  if ('outputColorSpace' in renderer && THREE.SRGBColorSpace) renderer.outputColorSpace = THREE.SRGBColorSpace;
  else if ('outputEncoding' in renderer && THREE.sRGBEncoding) renderer.outputEncoding = THREE.sRGBEncoding;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x080b11);
  scene.fog = new THREE.Fog(0x080b11, 3.4, 8.0);

  const camera = new THREE.PerspectiveCamera(CFG.FOV, CFG.W / CFG.H, 0.03, 30);
  camera.position.set(CFG.CAM_POS[0], CFG.CAM_POS[1], CFG.CAM_POS[2]);
  // 高位俯视时固定相机 up 为桌面 -z 方向，避免 lookAt 接近竖直向下时画面产生不定向滚动
  camera.up.set(0, 0, -1);
  camera.lookAt(CFG.CAM_LOOK[0], CFG.CAM_LOOK[1], CFG.CAM_LOOK[2]);
  camera.updateMatrixWorld(true);

  const CAMERAS = [
    { id: 'cam0', camera },
  ];

  function setSRGB(tex) {
    if ('colorSpace' in tex && THREE.SRGBColorSpace) tex.colorSpace = THREE.SRGBColorSpace;
    else if ('encoding' in tex && THREE.sRGBEncoding) tex.encoding = THREE.sRGBEncoding;
  }

  // 环境贴图
  (function buildEnv() {
    const c = document.createElement('canvas'); c.width = 512; c.height = 256;
    const g = c.getContext('2d');
    const grad = g.createLinearGradient(0, 0, 0, 256);
    grad.addColorStop(0, '#101a28'); grad.addColorStop(0.45, '#1c2b3e');
    grad.addColorStop(0.55, '#42566e'); grad.addColorStop(0.65, '#182230'); grad.addColorStop(1, '#06090e');
    g.fillStyle = grad; g.fillRect(0, 0, 512, 256);
    g.filter = 'blur(10px)';
    g.fillStyle = 'rgba(255,244,226,0.95)'; g.fillRect(50, 28, 125, 40);
    g.fillStyle = 'rgba(170,220,255,0.8)'; g.fillRect(320, 22, 105, 48);
    g.fillStyle = 'rgba(255,150,80,0.55)'; g.fillRect(215, 66, 75, 22);
    g.filter = 'none';
    const tex = new THREE.CanvasTexture(c);
    tex.mapping = THREE.EquirectangularReflectionMapping;
    setSRGB(tex);
    const pmrem = new THREE.PMREMGenerator(renderer);
    pmrem.compileEquirectangularShader();
    scene.environment = pmrem.fromEquirectangular(tex).texture;
    tex.dispose(); pmrem.dispose();
  })();

  // 灯光
  scene.add(new THREE.HemisphereLight(0xc4d8f5, 0x0a0f18, 0.5));
  const keyLight = new THREE.DirectionalLight(0xfff0dc, 2.4);
  keyLight.position.set(0.85, 1.95, 1.05);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(1024, 1024);
  keyLight.shadow.camera.left = -1.1; keyLight.shadow.camera.right = 1.1;
  keyLight.shadow.camera.top = 1.1; keyLight.shadow.camera.bottom = -1.1;
  keyLight.shadow.camera.near = 0.4; keyLight.shadow.camera.far = 4.5;
  keyLight.shadow.bias = -0.0004; keyLight.shadow.normalBias = 0.02;
  keyLight.target.position.set(-0.1, 0.05, 0.02);
  scene.add(keyLight, keyLight.target);
  const fill = new THREE.DirectionalLight(0x86c5ff, 0.75);
  fill.position.set(-1.4, 1.0, -1.1);
  scene.add(fill);
  const rim = new THREE.DirectionalLight(0xffb27a, 0.45);
  rim.position.set(-0.7, 0.8, 1.5);
  scene.add(rim);

  // 材质
  const MAT = {
    darkMetal: new THREE.MeshStandardMaterial({ color: 0x232b35, metalness: 0.88, roughness: 0.36, envMapIntensity: 0.9 }),
    graphite: new THREE.MeshStandardMaterial({ color: 0x141a22, metalness: 0.62, roughness: 0.5, envMapIntensity: 0.8 }),
    silver: new THREE.MeshStandardMaterial({ color: 0xbfc7d2, metalness: 0.95, roughness: 0.24, envMapIntensity: 1.1 }),
    light: new THREE.MeshStandardMaterial({ color: 0xdde3ec, metalness: 0.32, roughness: 0.42, envMapIntensity: 0.85 }),
    orange: new THREE.MeshStandardMaterial({ color: 0xff6a1f, metalness: 0.4, roughness: 0.4, envMapIntensity: 0.9, emissive: 0x351200, emissiveIntensity: 0.35 }),
    rubber: new THREE.MeshStandardMaterial({ color: 0x0c0e11, metalness: 0.05, roughness: 0.94, envMapIntensity: 0.35 }),
    leg: new THREE.MeshStandardMaterial({ color: 0x161c25, metalness: 0.72, roughness: 0.46, envMapIntensity: 0.7 }),
  };
  const ledMat = new THREE.MeshStandardMaterial({ color: 0x0a2129, emissive: 0x4fd1ff, emissiveIntensity: 1.8, metalness: 0.2, roughness: 0.35 });

  function makeWoodTexture() {
    const c = document.createElement('canvas'); c.width = 512; c.height = 256;
    const g = c.getContext('2d');
    const rng = M.makeRng(777);
    const base = g.createLinearGradient(0, 0, 512, 256);
    base.addColorStop(0, '#5f4129'); base.addColorStop(0.5, '#73512f'); base.addColorStop(1, '#4f3520');
    g.fillStyle = base; g.fillRect(0, 0, 512, 256);
    for (let i = 0; i < 230; i++) {
      const y = rng() * 256, amp = 1 + rng() * 5, freq = 0.008 + rng() * 0.02, alpha = 0.03 + rng() * 0.09;
      g.strokeStyle = rng() < 0.55 ? `rgba(26,14,6,${alpha})` : `rgba(255,214,164,${alpha * 0.55})`;
      g.lineWidth = 0.6 + rng() * 1.2;
      g.beginPath();
      for (let x = -5; x <= 517; x += 8) {
        const yy = y + Math.sin(x * freq + i * 1.7) * amp + Math.sin(x * freq * 2.6 + i * 0.7) * amp * 0.32;
        if (x === -5) g.moveTo(x, yy); else g.lineTo(x, yy);
      }
      g.stroke();
    }
    for (let p = 1; p < 4; p++) {
      const y = (p * 256) / 4;
      g.strokeStyle = 'rgba(12,6,2,0.5)'; g.lineWidth = 1.3;
      g.beginPath(); g.moveTo(0, y); g.lineTo(512, y); g.stroke();
    }
    const tex = new THREE.CanvasTexture(c);
    tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(1.3, 1.3);
    tex.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
    setSRGB(tex);
    return tex;
  }

  // 地面 / 桌子
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(12, 12), new THREE.MeshStandardMaterial({ color: 0x0c1118, roughness: 0.86, metalness: 0.12 }));
  floor.rotation.x = -Math.PI / 2; floor.position.set(-0.1, -0.72, 0); floor.receiveShadow = true;
  scene.add(floor);

  const TABLE = { cx: -0.18, cz: 0, w: 1.5, d: 0.9, thick: 0.05 };
  const tableTop = new THREE.Mesh(
    new THREE.BoxGeometry(TABLE.w, TABLE.thick, TABLE.d),
    new THREE.MeshStandardMaterial({ map: makeWoodTexture(), roughness: 0.58, metalness: 0.06, envMapIntensity: 0.55 })
  );
  tableTop.position.set(TABLE.cx, -TABLE.thick / 2, TABLE.cz);
  tableTop.castShadow = true; tableTop.receiveShadow = true;
  scene.add(tableTop);
  const legH = 0.67;
  for (const sx of [-1, 1]) for (const sz of [-1, 1]) {
    const leg = new THREE.Mesh(new THREE.BoxGeometry(0.055, legH, 0.055), MAT.leg);
    leg.position.set(TABLE.cx + sx * (TABLE.w / 2 - 0.07), -0.05 - legH / 2, TABLE.cz + sz * (TABLE.d / 2 - 0.06));
    leg.castShadow = true; leg.receiveShadow = true;
    scene.add(leg);
  }

  // 区域标记
  function makeZoneRing(x, z, color) {
    const grp = new THREE.Group();
    const ring = new THREE.Mesh(new THREE.RingGeometry(0.052, 0.064, 40), new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.62, side: THREE.DoubleSide, depthWrite: false }));
    ring.rotation.x = -Math.PI / 2; grp.add(ring);
    const dot = new THREE.Mesh(new THREE.CircleGeometry(0.0035, 12), new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.8, side: THREE.DoubleSide, depthWrite: false }));
    dot.rotation.x = -Math.PI / 2; grp.add(dot);
    grp.position.set(x, 0.0012, z);
    scene.add(grp);
    return grp;
  }
  const pickRing = makeZoneRing(A.pick.x, A.pick.z, 0x36d6ff);
  const placeRing = makeZoneRing(A.place.x, A.place.z, 0xffb347);
  pickRing.visible = false; // v2：目标初始位置随机，不再用固定的青色抓取点标记

  // ---------- 机械臂建模 (与主页面保持一致的工业机械臂外观) ----------
  function cylGeo(rt, rb, h, rad) { return new THREE.CylinderGeometry(rt, rb, h, rad || 32); }
  function cylZ(rt, rb, h, rad) { const g = cylGeo(rt, rb, h, rad); g.rotateX(Math.PI / 2); return g; }
  function cylX(rt, rb, h, rad) { const g = cylGeo(rt, rb, h, rad); g.rotateZ(Math.PI / 2); return g; }
  function addMesh(parent, geo, mat, x, y, z) {
    const m = new THREE.Mesh(geo, mat);
    m.position.set(x || 0, y || 0, z || 0);
    m.castShadow = true; m.receiveShadow = true;
    parent.add(m);
    return m;
  }
  function makeCable(points, radius) {
    const curve = new THREE.CatmullRomCurve3(points.map((p) => new THREE.Vector3(p[0], p[1], p[2])));
    const mesh = new THREE.Mesh(new THREE.TubeGeometry(curve, 22, radius || 0.0075, 6, false), MAT.rubber);
    mesh.castShadow = true;
    return mesh;
  }

  const armParts = {};
  const armOccluders = [];
  (function buildRobot() {
    const root = new THREE.Group();
    root.position.set(A.base[0], A.base[1], A.base[2]);
    scene.add(root);
    function reg(m) { armOccluders.push(m); return m; }
    reg(addMesh(root, cylGeo(0.108, 0.116, 0.022, 40), MAT.darkMetal, 0, 0.011, 0));
    for (let i = 0; i < 8; i++) {
      const a = (i / 8) * Math.PI * 2 + 0.2;
      reg(addMesh(root, cylGeo(0.0075, 0.0075, 0.01, 10), MAT.silver, Math.cos(a) * 0.093, 0.026, Math.sin(a) * 0.093));
    }
    reg(addMesh(root, cylGeo(0.058, 0.068, 0.085, 36), MAT.graphite, 0, 0.068, 0));
    reg(addMesh(root, cylGeo(0.061, 0.061, 0.014, 36), MAT.orange, 0, 0.036, 0));
    reg(addMesh(root, cylGeo(0.054, 0.058, 0.075, 36), MAT.darkMetal, 0, 0.142, 0));

    const baseYaw = new THREE.Group(); root.add(baseYaw); armParts.baseYaw = baseYaw;
    reg(addMesh(baseYaw, cylGeo(0.059, 0.059, 0.028, 36), MAT.silver, 0, 0.184, 0));
    reg(addMesh(baseYaw, new THREE.BoxGeometry(0.105, 0.072, 0.138), MAT.light, 0, 0.203, 0));
    reg(addMesh(baseYaw, new THREE.BoxGeometry(0.04, 0.066, 0.146), MAT.orange, -0.032, 0.203, 0));
    for (const z of [-0.074, 0.074]) reg(addMesh(baseYaw, cylZ(0.064, 0.064, 0.022, 28), MAT.darkMetal, 0, A.h0, z));
    reg(addMesh(baseYaw, cylZ(0.028, 0.028, 0.168, 20), MAT.silver, 0, A.h0, 0));

    const shoulder = new THREE.Group(); shoulder.position.set(0, A.h0, 0); baseYaw.add(shoulder); armParts.shoulder = shoulder;
    reg(addMesh(shoulder, cylZ(0.058, 0.058, 0.128, 32), MAT.darkMetal, 0, 0, 0));
    reg(addMesh(shoulder, cylZ(0.034, 0.034, 0.142, 22), MAT.silver, 0, 0, 0));
    reg(addMesh(shoulder, new THREE.BoxGeometry(0.268, 0.072, 0.062), MAT.light, 0.176, 0, 0));
    reg(addMesh(shoulder, new THREE.BoxGeometry(0.056, 0.076, 0.066), MAT.orange, 0.238, 0, 0));
    reg(addMesh(shoulder, new THREE.BoxGeometry(0.17, 0.082, 0.02), MAT.graphite, 0.165, 0, 0));

    const elbow = new THREE.Group(); elbow.position.set(A.L1, 0, 0); shoulder.add(elbow); armParts.elbow = elbow;
    reg(addMesh(elbow, cylZ(0.05, 0.05, 0.104, 28), MAT.darkMetal, 0, 0, 0));
    reg(addMesh(elbow, cylZ(0.03, 0.03, 0.114, 20), MAT.silver, 0, 0, 0));
    reg(addMesh(elbow, new THREE.BoxGeometry(0.228, 0.058, 0.05), MAT.light, 0.166, 0, 0));
    reg(addMesh(elbow, new THREE.BoxGeometry(0.048, 0.062, 0.054), MAT.orange, 0.196, 0, 0));
    reg(addMesh(elbow, new THREE.BoxGeometry(0.14, 0.066, 0.017), MAT.graphite, 0.16, 0, 0));

    const wrist = new THREE.Group(); wrist.position.set(A.L2, 0, 0); elbow.add(wrist); armParts.wrist = wrist;
    reg(addMesh(wrist, cylZ(0.04, 0.04, 0.082, 26), MAT.darkMetal, 0, 0, 0));
    reg(addMesh(wrist, cylZ(0.022, 0.022, 0.09, 18), MAT.silver, 0, 0, 0));
    reg(addMesh(wrist, cylX(0.032, 0.035, 0.044, 30), MAT.graphite, 0.026, 0, 0));
    reg(addMesh(wrist, cylX(0.036, 0.036, 0.008, 28), MAT.orange, 0.046, 0, 0));
    reg(addMesh(wrist, cylX(0.041, 0.041, 0.022, 32), MAT.silver, 0.061, 0, 0));
    reg(addMesh(wrist, cylX(0.035, 0.035, 0.004, 28), MAT.darkMetal, 0.053, 0, 0));
    reg(addMesh(wrist, cylX(0.035, 0.035, 0.004, 28), MAT.darkMetal, 0.069, 0, 0));
    const ledRing = new THREE.Mesh(new THREE.TorusGeometry(0.0432, 0.0036, 10, 40), ledMat);
    ledRing.rotation.y = Math.PI / 2; ledRing.position.set(0.061, 0, 0); wrist.add(ledRing);
    reg(addMesh(wrist, new THREE.BoxGeometry(0.04, 0.14, 0.08), MAT.darkMetal, 0.089, 0, 0));
    reg(addMesh(wrist, new THREE.BoxGeometry(0.012, 0.148, 0.088), MAT.silver, 0.107, 0, 0));
    for (const sy of [-1, 1]) {
      const strip = new THREE.Mesh(new THREE.BoxGeometry(0.022, 0.004, 0.052), ledMat);
      strip.position.set(0.087, sy * 0.0715, 0);
      wrist.add(strip);
    }
    const PAD_T = 0.014;
    function buildFinger(sign) {
      const grp = new THREE.Group(); wrist.add(grp);
      reg(addMesh(grp, new THREE.BoxGeometry(0.095, 0.085, PAD_T), MAT.rubber, A.Lg, 0, sign * (PAD_T / 2)));
      reg(addMesh(grp, new THREE.BoxGeometry(0.108, 0.094, 0.018), MAT.silver, A.Lg, 0, sign * (PAD_T + 0.009)));
      reg(addMesh(grp, new THREE.BoxGeometry(0.05, 0.096, 0.022), MAT.darkMetal, 0.118, 0, sign * (PAD_T + 0.02)));
      return grp;
    }
    armParts.fingerR = buildFinger(1);
    armParts.fingerL = buildFinger(-1);
  })();

  // ---------- 目标物体、干扰物、障碍物 ----------
  const targetGroup = new THREE.Group();
  let targetMesh = null;
  scene.add(targetGroup);
  const obstacleEntries = [];
  const distractorEntries = [];
  let activeStaticMeshes = [];

  function buildTargetMesh(typeDef) {
    // 清理旧目标几何/材质
    while (targetGroup.children.length) {
      const ch = targetGroup.children.pop();
      if (ch.geometry) ch.geometry.dispose();
      if (ch.material) ch.material.dispose();
    }
    const mat = new THREE.MeshStandardMaterial({ color: typeDef.color, metalness: 0.25, roughness: 0.4, envMapIntensity: 0.9 });
    let geo;
    if (typeDef.kind === 'cylinder') {
      geo = new THREE.CylinderGeometry(typeDef.radius, typeDef.radius, typeDef.height, 32);
    } else {
      const s = typeDef.size;
      geo = new THREE.BoxGeometry(s[0], s[1], s[2]);
    }
    targetMesh = new THREE.Mesh(geo, mat);
    targetMesh.castShadow = true; targetMesh.receiveShadow = true;
    targetGroup.add(targetMesh);
    if (typeDef.kind === 'box') {
      const s = typeDef.size;
      const edges = new THREE.LineSegments(
        new THREE.EdgesGeometry(new THREE.BoxGeometry(s[0] + 0.0005, s[1] + 0.0005, s[2] + 0.0005)),
        new THREE.LineBasicMaterial({ color: typeDef.color, transparent: true, opacity: 0.55 })
      );
      targetGroup.add(edges);
    } else {
      const edges = new THREE.LineSegments(
        new THREE.EdgesGeometry(new THREE.CylinderGeometry(typeDef.radius + 0.0004, typeDef.radius + 0.0004, typeDef.height + 0.0005, 24)),
        new THREE.LineBasicMaterial({ color: typeDef.color, transparent: true, opacity: 0.45 })
      );
      targetGroup.add(edges);
    }
    targetGroup.visible = true;
  }

  function configureScene(typeDef) {
    buildTargetMesh(typeDef);
    activeStaticMeshes = [];
    for (const e of obstacleEntries) { e.group.visible = true; activeStaticMeshes.push(e.mesh); }
    for (const e of distractorEntries) {
      // 目标物体与干扰物外观重名时隐藏重复干扰物 (如蓝色圆柱体/黄色长方体)
      const dup = e.def.name === typeDef.name;
      e.group.visible = !dup;
      if (!dup) activeStaticMeshes.push(e.mesh);
    }
  }

  function buildStaticObject(def, isObstacle) {
    const grp = new THREE.Group();
    const color = def.color;
    const mat = new THREE.MeshStandardMaterial({ color, metalness: isObstacle ? 0.35 : 0.45, roughness: 0.42, envMapIntensity: 0.85 });
    let mesh;
    if (def.kind === 'cylinder') {
      mesh = new THREE.Mesh(new THREE.CylinderGeometry(def.radius, def.radius, def.height, 32), mat);
      mesh.position.y = def.height / 2;
    } else {
      const s = def.size;
      mesh = new THREE.Mesh(new THREE.BoxGeometry(s[0], s[1], s[2]), mat);
      mesh.position.y = s[1] / 2;
    }
    mesh.castShadow = true; mesh.receiveShadow = true;
    grp.add(mesh);
    grp.position.set(def.pos[0], def.pos[1], def.pos[2]);
    scene.add(grp);
    return { def, group: grp, mesh };
  }
  function rebuildStaticObject(entry, def, isObstacle) {
    const grp = entry.group;
    while (grp.children.length) {
      const ch = grp.children.pop();
      if (ch.geometry) ch.geometry.dispose();
      if (ch.material) ch.material.dispose();
    }
    const mat = new THREE.MeshStandardMaterial({
      color: def.color, metalness: isObstacle ? 0.35 : 0.45, roughness: 0.42, envMapIntensity: 0.85,
    });
    let mesh;
    if (def.kind === 'cylinder') {
      mesh = new THREE.Mesh(new THREE.CylinderGeometry(def.radius, def.radius, def.height, 24), mat);
      mesh.position.y = def.height / 2;
    } else {
      const sz = def.size;
      mesh = new THREE.Mesh(new THREE.BoxGeometry(sz[0], sz[1], sz[2]), mat);
      mesh.position.y = sz[1] / 2;
    }
    mesh.castShadow = true; mesh.receiveShadow = true;
    grp.add(mesh);
    grp.position.set(def.pos[0], def.pos[1], def.pos[2]);
    entry.def = def;
    entry.mesh = mesh;
  }
  OBSTACLES.forEach((o) => obstacleEntries.push(buildStaticObject(o, true)));
  DISTRACTORS.forEach((d) => distractorEntries.push(buildStaticObject(d, false)));
  configureScene(TARGET_TYPES[0]);

  // ============================================================
  // 2. 仿真器与采集
  // ============================================================
  let sim = null;

  function syncRobot() {
    const q = sim.q;
    armParts.baseYaw.rotation.y = -q[0];
    armParts.shoulder.rotation.z = q[1];
    armParts.elbow.rotation.z = q[2];
    armParts.wrist.rotation.z = q[3];
    const s = sim.world.fingers[0].s;
    armParts.fingerR.position.z = s;
    armParts.fingerL.position.z = -s;
    ledMat.emissive.setHex(sim.gripMode === 'force' ? 0xffb454 : (sim.state === 'DONE' ? 0x3fe0a0 : 0x4fd1ff));
  }

  function syncTarget() {
    const b = sim.body;
    if (!b) return;
    targetGroup.position.set(b.pos[0], b.pos[1], b.pos[2]);
    targetGroup.quaternion.set(b.quat[0], b.quat[1], b.quat[2], b.quat[3]);
  }

  function extractState() {
    const q = sim.q, qd = sim.qd, tau = sim._jointTau, err = sim._jointErr;
    const qDes = sim.solveIK(sim.tDes);
    const modeOH = sim.gripMode === 'force' ? [0, 0, 1] : (sim.gripCmd === 'open' ? [1, 0, 0] : [0, 1, 0]);
    const phase = new Array(11).fill(0);
    const pi = PHASE_INDEX[sim.state];
    if (pi != null) phase[pi] = 1;
    const F = sim.forceSensor;
    const gap = sim.gap;
    const gapVel = 2 * sim.world.fingers[0].v;
    const contact = Math.min(F[0], F[1]) > 0.15 ? 1 : 0;
    const p3 = new THREE.Vector3(sim.toolPos[0], sim.toolPos[1], sim.toolPos[2]).project(camera);
    const ex = clamp(p3.x * 0.5 + 0.5, 0, 1);
    const ey = clamp(0.5 - p3.y * 0.5, 0, 1);
    return [
      q[0], q[1], q[2], q[3],
      qd[0], qd[1], qd[2], qd[3],
      tau[0], tau[1], tau[2], tau[3],
      err[0], err[1], err[2], err[3],
      qDes[0], qDes[1], qDes[2], qDes[3],
      gap, gapVel,
      modeOH[0], modeOH[1], modeOH[2],
      F[0], F[1], sim.forceDes, sim.slip, contact,
      phase[0], phase[1], phase[2], phase[3], phase[4], phase[5],
      phase[6], phase[7], phase[8], phase[9], phase[10],
      ex, ey,
    ];
  }

  function projectTargetBBox(cam) {
    cam = cam || camera;
    const b = sim.body;
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    let inFront = true;
    const localPts = [];
    if (b.shape === 'box') {
      for (const sx of [-1, 1]) for (const sy of [-1, 1]) for (const sz of [-1, 1]) {
        localPts.push([sx * b.hx, sy * b.hy, sz * b.hz]);
      }
    } else {
      const N = 16, hh = b.height * 0.5;
      for (let i = 0; i < N; i++) {
        const a = (i / N) * Math.PI * 2;
        localPts.push([Math.cos(a) * b.radius, hh, Math.sin(a) * b.radius]);
        localPts.push([Math.cos(a) * b.radius, -hh, Math.sin(a) * b.radius]);
      }
    }
    for (const loc of localPts) {
      const rw = M.qRotate(b.quat, loc);
      const v = new THREE.Vector3(rw[0] + b.pos[0], rw[1] + b.pos[1], rw[2] + b.pos[2]);
      const camSpace = v.clone().applyMatrix4(cam.matrixWorldInverse);
      if (camSpace.z > -0.01) { inFront = false; }
      v.project(cam);
      const nx = v.x * 0.5 + 0.5;
      const ny = 0.5 - v.y * 0.5;
      if (!isFinite(nx) || !isFinite(ny)) return { bbox: [0, 0, 0, 0], valid: 0 };
      if (nx < minX) minX = nx; if (nx > maxX) maxX = nx;
      if (ny < minY) minY = ny; if (ny > maxY) maxY = ny;
    }
    if (!inFront) return { bbox: [0, 0, 0, 0], valid: 0 };
    // 与画面相交
    if (maxX < 0 || minX > 1 || maxY < 0 || minY > 1) return { bbox: [0, 0, 0, 0], valid: 0 };
    const x1 = clamp(minX, 0, 1), x2 = clamp(maxX, 0, 1);
    const y1 = clamp(minY, 0, 1), y2 = clamp(maxY, 0, 1);
    if (x2 - x1 < 0.005 || y2 - y1 < 0.005) return { bbox: [0, 0, 0, 0], valid: 0 };
    return { bbox: [x1, y1, x2, y2], valid: 1 };
  }

  const raycaster = new THREE.Raycaster();
  function computeVisibility(bbox, valid, cam) {
    cam = cam || camera;
    if (!valid) return 0;
    const G = 5;
    let vis = 0, tot = 0;
    const occl = [targetMesh, ...armOccluders, ...activeStaticMeshes];
    for (let iy = 0; iy < G; iy++) {
      for (let ix = 0; ix < G; ix++) {
        const nx = bbox[0] + ((ix + 0.5) / G) * (bbox[2] - bbox[0]);
        const ny = bbox[1] + ((iy + 0.5) / G) * (bbox[3] - bbox[1]);
        if (nx < 0 || nx > 1 || ny < 0 || ny > 1) continue;
        tot++;
        const ndc = new THREE.Vector2(nx * 2 - 1, 1 - ny * 2);
        raycaster.setFromCamera(ndc, cam);
        const hits = raycaster.intersectObjects(occl, false);
        if (hits.length && hits[0].object === targetMesh) vis++;
      }
    }
    return tot ? vis / tot : 0;
  }

  function projectPointInView(x, y, z, cam, margin) {
    const v = new THREE.Vector3(x, y, z);
    const camSpace = v.clone().applyMatrix4(cam.matrixWorldInverse);
    if (camSpace.z > -0.01) return false;
    v.project(cam);
    const nx = v.x * 0.5 + 0.5, ny = 0.5 - v.y * 0.5;
    const m = margin != null ? margin : 0.02;
    return isFinite(nx) && isFinite(ny) && nx >= m && nx <= 1 - m && ny >= m && ny <= 1 - m;
  }

  function objectRestY(body) {
    const cfg = sim.world.cfg.object[sim.objectType];
    return body.shape === 'box' ? cfg.halfY : cfg.height * 0.5;
  }

  function checkSuccessNow() {
    if (!sim || sim.failed) return false;
    const b = sim.world.body;
    if (!b) return false;
    const place = sim.place || A.place;
    const dx = b.pos[0] - place.x, dz = b.pos[2] - place.z;
    const inZone = Math.hypot(dx, dz) <= 0.055;
    const restY = objectRestY(b);
    const onTable = b.pos[1] <= restY + 0.012;
    const speed = Math.hypot(b.vel[0], b.vel[1], b.vel[2]);
    const task = sim.task || 'pick';
    const released = task === 'move'
      ? (sim.state === 'RETRACT' || sim.state === 'HOME' || sim.state === 'DONE')
      : sim.world.fingers[0].s >= A.sOpen * 0.86;
    return inZone && onTable && released && speed < 0.015;
  }

  function snapFrame(time, isPreRoll, isTail) {
    syncRobot();
    syncTarget();
    // v7 高位中央相机：位置与高度固定、始终俯视桌面中心；
    // 绕垂直桌面的竖直轴（世界 Y 轴 = 机器人 Z 轴，垂直桌面）旋转，
    // 旋转角与机械臂底座偏航 q[0] 保持一致（相机世界旋转量 = -q[0]，与 armParts.baseYaw.rotation.y 同向同角）。
    const look = CFG.CAM_LOOK;
    const baseYaw = sim.q[0];
    const rotY = -baseYaw;
    camera.position.set(CFG.CAM_POS[0], CFG.CAM_POS[1], CFG.CAM_POS[2]);
    camera.up.set(0, 0, -1);
    camera.lookAt(look[0], look[1], look[2]);
    camera.quaternion.premultiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), rotY));
    camera.updateMatrixWorld(true);
    scene.updateMatrixWorld(true);
    // 单相机 cam0：128×128 PNG，负责画面、2D bbox 标签与 state ee_2d 投影
    renderer.render(scene, camera);
    const png = renderer.domElement.toDataURL('image/png');
    const state = extractState();
    const bboxInfo = projectTargetBBox(camera);
    const vis = computeVisibility(bboxInfo.bbox, bboxInfo.valid, camera);
    return {
      time: +time.toFixed(4),
      isPreRoll: !!isPreRoll,
      isTail: !!isTail,
      state,
      bbox: bboxInfo.bbox,
      bboxValid: bboxInfo.valid ? 1 : 0,
      bboxVisible: +vis.toFixed(4),
      phaseKey: sim.state,
      phaseIdx: PHASE_INDEX[sim.state] != null ? PHASE_INDEX[sim.state] : -1,
      failed: !!sim.failed,
      gripMode: sim.gripMode,
      gripCmd: sim.gripCmd,
      forceAvg: sim.forceAvg,
      forceDes: sim.forceDes,
      slip: sim.slip,
      toolPos: sim.toolPos.slice(),
      objPos: sim.body.pos.slice(),
      objQuat: sim.body.quat.slice(),
      objVel: sim.body.vel.slice(),
      actionExec: new Array(9).fill(0),
      cameraLookAt: [look[0], look[1], look[2]],
      cameraBaseYaw: baseYaw,
      cameraRotationY: rotY,
      cameraQuat: camera.quaternion.toArray(),
      png,
    };
  }

  function obstacleClearanceRisk(toolPos) {
    if (!toolPos) return 0;
    let minClear = Infinity;
    for (const o of curObstacles) {
      const cy = o.kind === 'cylinder' ? o.height / 2 : o.size[1] / 2;
      const cx = o.pos[0], cz = o.pos[2];
      const d = Math.hypot(toolPos[0] - cx, toolPos[1] - cy, toolPos[2] - cz) - o.bound;
      if (d < minClear) minClear = d;
    }
    return clamp((0.06 - minClear) / 0.06, 0, 1);
  }

  // 最终安全系数标签映射（由未来帧状态计算，逐执行器 5 列）
  function safetyRowFromRecord(rec) {
    const st = rec.state;
    const qd = [st[4], st[5], st[6], st[7]];
    const tau = [st[8], st[9], st[10], st[11]];
    const err = [st[12], st[13], st[14], st[15]];
    const forceMode = st[24] > 0.5;
    const F = (st[25] + st[26]) * 0.5;
    const Fdes = st[27];
    const slip = st[28];
    const rObs = obstacleClearanceRisk(rec.toolPos);
    const vcap = [2.2, 2.2, 2.8, 3.2];
    const tmax = [70, 110, 55, 12];
    const row = [];
    for (let j = 0; j < 4; j++) {
      const rv = clamp(Math.abs(qd[j]) / vcap[j], 0, 1);
      const rt = clamp(Math.abs(tau[j]) / tmax[j], 0, 1);
      const re = clamp(Math.abs(err[j]) / 0.05, 0, 1);
      let raw = 0.45 * rv * rv + 0.30 * rt * rt + 0.15 * re * re + 0.10 * rObs;
      if (rec.failed) raw = 10;
      row.push(+(1 - 2 * clamp(raw / CFG.SAFETY_DIV, 0, 1)).toFixed(5));
    }
    const forceErr = forceMode ? clamp(Math.abs(F - Fdes) / Math.max(Fdes, 1), 0, 1) : 0;
    const slipR = clamp(slip / 0.02, 0, 1);
    const contactLoss = forceMode && F < 0.3 ? 1 : 0;
    let rawG = 0.55 * forceErr + 0.25 * slipR + 0.10 * contactLoss + 0.10 * rObs;
    if (rec.failed) rawG = 10;
    row.push(+(1 - 2 * clamp(rawG / CFG.SAFETY_DIV, 0, 1)).toFixed(5));
    return row;
  }

  // ============================================================
  // 3. 完整 Episode 采集
  // ============================================================
  function runCaptureEpisode(opts) {
    opts = opts || {};
    const instructionId = opts.instructionId != null ? opts.instructionId : 1;
    const instruction = INSTRUCTIONS[instructionId] || INSTRUCTIONS[1];
    const typeDef = TARGET_TYPES[instruction.target_id != null ? instruction.target_id : Math.floor(instruction.id / 2)] || TARGET_TYPES[0];
    const task = instruction.task;
    const episodeIndex = opts.episodeIndex != null ? opts.episodeIndex : 1;
    const episodeId = opts.episodeId || ('ep_' + String(episodeIndex).padStart(6, '0'));
    const fixed = !!opts.fixed;
    const seed = opts.seed != null ? opts.seed : (20261216 + episodeIndex * 7919);
    const rng = M.makeRng(seed);
    const forceTarget = opts.forceTarget != null
      ? +opts.forceTarget
      : +(V2_RANGES.force_target[0] + (V2_RANGES.force_target[1] - V2_RANGES.force_target[0]) * rng()).toFixed(3);
    const simSeed = opts.simSeed != null
      ? opts.simSeed
      : (20260000 + episodeIndex * 131);
    // v10：在指定高度带内、全桌面可达区域采样宽范围初始工具位姿；候选布局采样后再做避让检查
    let initState = null;

    // v2/v3：目标位置、放置区、5 个障碍物、2 个干扰物全部每条 Episode 随机采样；
    // 同时校验固定相机下目标 bbox 完整可见，以及该初始臂态不遮挡目标/不撞桌面。
    let layout = null;
    let objPos = null;
    let place = null;
    let layoutOK = false;
    let lastReject = '';
    for (let layoutTry = 0; layoutTry < V7_YAW_CFG.layout_try_max; layoutTry++) {
      let cand;
      try { cand = sampleV2Layout(rng, typeDef, task); } catch (e) { lastReject = e.message; continue; }
      if (opts.objectPos) cand.target = { x: +opts.objectPos.x, z: +opts.objectPos.z };
      if (opts.place) cand.place = { x: +opts.place.x, z: +opts.place.z };
      initState = sampleV3InitState(rng, opts.initStateId, {
        target: cand.target, typeDef, obstacles: cand.obstacles, distractors: cand.distractors,
      });
      applyV2Layout(cand, typeDef);
      sim = new Robot.Simulator({
        objectType: typeDef.physics, forceTarget, task,
        objectPos: cand.target, place: cand.place, seed: simSeed,
      });
      sim.reset(typeDef.physics);
      sim.forceTarget = forceTarget;
      applyV3InitState(sim, initState);
      syncRobot(); syncTarget();
      // 布局校验使用相机初始中心朝向（相机位置固定在桌面中央高处）
      camera.position.set(CFG.CAM_POS[0], CFG.CAM_POS[1], CFG.CAM_POS[2]);
      camera.up.set(0, 0, -1);
      camera.lookAt(CFG.CAM_LOOK[0], CFG.CAM_LOOK[1], CFG.CAM_LOOK[2]);
      camera.updateMatrixWorld(true);
      scene.updateMatrixWorld(true);
      const bb = projectTargetBBox(camera);
      const vis = computeVisibility(bb.bbox, bb.valid, camera);
      const b = bb.bbox;
      const inside = bb.valid && b[0] >= V2_RANGES.target_bounds[0] && b[1] >= V2_RANGES.target_bounds[0]
        && b[2] <= V2_RANGES.target_bounds[1] && b[3] <= V2_RANGES.target_bounds[1];
      const placeIn0 = projectPointInView(cand.place.x, 0.035, cand.place.z, camera, 0.02);
      const initOK = sim.toolPos[1] >= V3_INIT_CFG.min_tool_y && initState.ik_error_m <= V3_INIT_CFG.max_ik_error;
      // v8：不设角度差约束（随机全桌面分布）
      const yawInit = initState.q_init ? initState.q_init[0] : _yawOfPoint(initState.tool_actual[0], initState.tool_actual[2]);
      const yawTarget = _yawOfPoint(cand.target.x, cand.target.z);
      const yawDiffDeg = Math.abs(_wrapRad(yawTarget - yawInit)) * 180 / Math.PI;
      const yawOK = yawDiffDeg >= V7_YAW_CFG.min_init_target_diff_deg;
      if (inside && placeIn0 && vis >= 0.55 && initOK && yawOK) {
        layout = cand; objPos = cand.target; place = cand.place; layoutOK = true;
        break;
      }
      lastReject = `inside=${inside} place0=${placeIn0} vis=${vis.toFixed(3)} initOK=${initOK} yawDiff=${yawDiffDeg.toFixed(1)}°`;
    }
    if (!layoutOK) throw new Error('v8: no valid layout/init state found after retries (' + lastReject + ')');
    configureScene(typeDef);
    const frameRecords = [];

    // --- 初始静止 pre-roll：11 帧 (-2.75s .. -0.25s) ---
    for (let p = 0; p < CFG.PRE_ROLL; p++) {
      const t = -(CFG.PRE_ROLL - p) * CFG.DECISION_DT;
      frameRecords.push(snapFrame(t, true, false));
    }

    // --- 任务过程 ---
    let successHold = 0, tSuccess = null, tConfirm = null;
    function updateSuccess(dt) {
      if (checkSuccessNow()) {
        successHold += dt;
        if (successHold >= 0.30 && tConfirm === null) {
          tConfirm = sim.time;
          tSuccess = sim.time - successHold;
        }
      } else {
        successHold = 0;
      }
    }

    sim.start();
    let cur = snapFrame(0, false, false);
    frameRecords.push(cur);

    let guard = 0;
    while (sim.state !== 'DONE' && !sim.failed && guard < 240) {
      guard++;
      const qDesBefore = sim.solveIK(sim.tDes).slice();
      const gapBefore = sim.gap;
      let mid = null;
      for (let s = 0; s < CFG.STEPS_PER_DECISION; s++) {
        sim.step(CFG.DT_PHYS);
        if (s === 29) {
          mid = { mode: sim.gripMode, cmd: sim.gripCmd, forceDes: sim.forceDes, forceTarget: sim.forceTarget };
        }
        updateSuccess(CFG.DT_PHYS);
      }
      const qDesAfter = sim.solveIK(sim.tDes);
      const dq = [];
      for (let j = 0; j < 4; j++) dq.push(M.wrapAngle(qDesAfter[j] - qDesBefore[j]));
      const dg = sim.gap - gapBefore;
      const modeOH = !mid ? [0, 1, 0] : (mid.mode === 'force' ? [0, 0, 1] : (mid.cmd === 'open' ? [1, 0, 0] : [0, 1, 0]));
      const fT = mid && mid.mode === 'force' ? mid.forceDes : 0;
      cur.actionExec = [...dq, ...modeOH, dg, fT];
      cur = snapFrame(sim.time, false, false);
      frameRecords.push(cur);
    }
    // 循环结束时 cur 为 DONE / FAILED 帧
    const finalSimTime = sim.time;
    if ((frameRecords.length - CFG.PRE_ROLL) > CFG.L_MAX) {
      throw new Error('v8: task decision steps ' + (frameRecords.length - CFG.PRE_ROLL) + ' exceeds L_MAX=' + CFG.L_MAX);
    }
    const success = tConfirm !== null && !sim.failed;
    if (tConfirm === null && checkSuccessNow()) {
      tConfirm = sim.time;
      tSuccess = sim.time;
    }

    // --- 完成后 3s 尾段（12 帧）---
    for (let k = 1; k <= CFG.TAIL_STEPS; k++) {
      frameRecords.push(snapFrame(finalSimTime + k * CFG.DECISION_DT, false, true));
    }

    const N = frameRecords.length;
    const fTaskStart = CFG.PRE_ROLL;
    const times = frameRecords.map((r) => r.time);
    const lastTime = times[N - 1];
    const phaseKeys = frameRecords.map((r) => r.phaseKey);
    const isPreRoll = frameRecords.map((r) => r.isPreRoll ? 1 : 0);
    const isTail = frameRecords.map((r) => r.isTail ? 1 : 0);
    const terminal = frameRecords.map((r) => r.isTail || r.phaseKey === 'DONE' || r.phaseKey === 'FAILED');

    // done 标签
    let fConfirm = null;
    if (success) {
      for (let f = fTaskStart; f < N; f++) {
        if (times[f] >= tConfirm - 1e-9) { fConfirm = f; break; }
      }
    }
    const doneNow = new Array(N).fill(0);
    const doneWithin3s = new Array(N).fill(0);
    const doneValid = new Array(N).fill(0);
    for (let f = fTaskStart; f < N; f++) {
      doneValid[f] = 1;
      if (success && fConfirm != null && f >= fConfirm) doneNow[f] = 1;
      if (success && tConfirm !== null && times[f] < tConfirm - 1e-9 && tConfirm - times[f] <= 3.0 + 1e-9) doneWithin3s[f] = 1;
    }

    // 安全矩阵标签 [N, 12, 5]
    const safety = [];
    const safetyMask = [];
    for (let f = 0; f < N; f++) {
      const rows = [];
      const mask = [];
      for (let k = 0; k < 12; k++) {
        const fut = f + 1 + k;
        if (f >= fTaskStart && fut < N) {
          rows.push(safetyRowFromRecord(frameRecords[fut]));
          mask.push(1);
        } else {
          rows.push([0, 0, 0, 0, 0]);
          mask.push(0);
        }
      }
      safety.push(rows);
      safetyMask.push(mask);
    }
    const safetyMean = new Array(N).fill(null);
    const safetyActMeans = new Array(N).fill(null);
    for (let f = fTaskStart; f < N; f++) {
      let sum = 0, cnt = 0;
      const colSum = [0, 0, 0, 0, 0];
      for (let k = 0; k < 12; k++) {
        if (safetyMask[f][k]) {
          cnt++;
          for (let j = 0; j < 5; j++) { sum += safety[f][k][j]; colSum[j] += safety[f][k][j]; }
        }
      }
      safetyMean[f] = cnt ? sum / (cnt * 5) : null;
      safetyActMeans[f] = cnt ? colSum.map((v) => +(v / cnt).toFixed(5)) : null;
    }
    // 门控：任一执行器列（未来 12 步安全向量）的均值 < 0.95 → 调用模型2；
    //       仅当 5 个执行器列均值全部 ≥ 0.95 时保持并延续上一动作（历史槽位=0，不跳过）
    const model2Called = new Array(N).fill(0);
    for (let f = fTaskStart; f < N; f++) {
      if (terminal[f]) { model2Called[f] = 0; continue; }
      const colMeans = safetyActMeans[f];
      model2Called[f] = (colMeans != null && colMeans.every((m) => m >= CFG.SAFETY_THRESHOLD)) ? 0 : 1;
    }

    const zeroAct = new Array(9).fill(0);
    const actionExec = frameRecords.map((r) => r.actionExec.map((v) => +v.toFixed(6)));
    const actionSlot = actionExec.map((a, f) => {
      if (f < fTaskStart) return zeroAct.slice();
      return model2Called[f] === 1 ? a.slice() : zeroAct.slice();
    });

    // 动作标签（模型2未来 12 步）：当前步 f 到 f+11 的实际执行动作
    const actionTarget = [];
    const actionTargetMask = [];
    for (let f = 0; f < N; f++) {
      const rows = [], mask = [];
      for (let k = 0; k < 12; k++) {
        const fut = f + k;
        const valid = f >= fTaskStart && fut >= fTaskStart && fut < N && !terminal[fut];
        if (valid) { rows.push(actionExec[fut].slice()); mask.push(1); }
        else { rows.push(zeroAct.slice()); mask.push(0); }
      }
      actionTarget.push(rows);
      actionTargetMask.push(mask);
    }

    const states = frameRecords.map((r) => r.state.map((v) => +(+v).toFixed(6)));
    const bbox = frameRecords.map((r) => r.bbox.map((v) => +v.toFixed(5)));
    const bboxValid = frameRecords.map((r) => r.bboxValid);
    const bboxVisible = frameRecords.map((r) => Number(r.bboxVisible));

    const activeDistractors = curDistractors.filter((d) => d.name !== typeDef.name);
    const hiddenDistractors = curDistractors.filter((d) => d.name === typeDef.name);
    const meta = {
      episode_id: episodeId,
      episode_index: episodeIndex,
      episode_index_in_task: opts.episodeIndexInTask != null ? opts.episodeIndexInTask : null,
      seed,
      sim_seed: simSeed,
      instruction_id: instruction.id,
      instruction_text: instruction.text,
      task_type: instruction.task,
      target_type_id: typeDef.id,
      target_class: typeDef.physics,
      target_object: Object.assign({}, typeDef, { id: 'T0', pos: [objPos.x, 0, objPos.z] }),
      instructions: INSTRUCTIONS,
      target_types: TARGET_TYPES,
      obstacles: curObstacles,
      obstacle_types: curObstacles.map((o) => Object.assign({}, o)),
      distractors: activeDistractors,
      hidden_distractors: hiddenDistractors.map((d) => ({ id: d.id, name: d.name, reason: '与目标物体同类，避免重复目标' })),
      initial_state_id: initState.state_id,
      initial_state: initState,
      randomization: {
        version: 'v10-broad-pose-varied-obstacles-128-lmax160',
        object_pos: [objPos.x, 0, objPos.z],
        force_target: forceTarget,
        place: [place.x, 0, place.z],
        obstacles: curObstacles.map((o) => Object.assign({}, o, { pos: o.pos.slice() })),
        distractors: curDistractors.map((d) => ({ id: d.id, name: d.name, pos: d.pos.slice() })),
        ranges: {
          target_x: V2_RANGES.target_x, target_z: V2_RANGES.target_z,
          place_x: V2_RANGES.place_x, place_z: V2_RANGES.place_z,
          force_target: V2_RANGES.force_target,
          obstacle_x: V2_RANGES.obstacle_x, obstacle_z: V2_RANGES.obstacle_z,
          distractor_x: V2_RANGES.distractor_x, distractor_z: V2_RANGES.distractor_z,
          init_tool_x: V3_INIT_CFG.x_range, init_tool_y: V3_INIT_CFG.y_range, init_tool_z: V3_INIT_CFG.z_range,
          init_state_num: V3_INIT_CFG.num_states,
          place_min_dist: V2_RANGES.place_min_dist,
          min_reach: V2_RANGES.min_reach,
          max_reach: V2_RANGES.max_reach,
          l_max: CFG.L_MAX,
        },
        initial_state_id: initState.state_id,
        initial_tool_init: initState.tool_init,
        initial_q: initState.q_init,
        seed,
        note: 'v10：在 dataset_v8 基础上扩大初始末端工具位姿到全可达桌面 x/z 与 0.06–0.66m 全高度范围（10 个高度带）；障碍物每 Episode 随机形状/尺寸/位置（尺寸多样）；相机、动作、状态、安全矩阵、bbox、L_MAX=160 与 v8 一致。',
      },
      place_zone: { x: place.x, z: place.z, radius: 0.055 },
      views: 1,
      view_ids: ['cam0'],
      input_size: CFG.W,
      fixed_camera: {
        id: 'cam0', position: CFG.CAM_POS, look_at: CFG.CAM_LOOK, fov_deg: CFG.FOV,
        width: CFG.W, height: CFG.H, fps: CFG.FPS,
        fixed_position: true, fixed_height: true, tracking: true, tracking_mode: 'vertical_axis_rotation_matches_base_yaw',
      },
      fixed_cameras: [
        { id: 'cam0', position: CFG.CAM_POS, look_at: CFG.CAM_LOOK, fov_deg: CFG.FOV, width: CFG.W, height: CFG.H, fps: CFG.FPS, fixed_position: true, fixed_height: true, tracking: true, tracking_mode: 'vertical_axis_rotation_matches_base_yaw' },
      ],
      yaw_span_requirement: {
        description: 'v8 随机分布：不强制初始/目标角度差或旋转跨度门槛；相机旋转角仍与底座偏航 q[0] 逐帧同步',
        min_init_target_diff_deg: null,
        min_episode_rotation_span_deg: null,
      },
      camera_tracking: {
        enabled: true,
        mode: 'high_center_fixed_height_vertical_axis_rotation_matches_base_yaw',
        description: '相机固定在桌面中央高处，位置与高度固定，始终垂直俯视桌面中心；视角绕垂直于桌面的竖直轴（Z 轴）旋转，旋转角与机械臂底座偏航 q[0] 保持一致（相机世界 rotation.y = -q[0]，与 armParts.baseYaw.rotation.y 同向同角）；不随末端高度做俯仰跟随。',
        position: CFG.CAM_POS,
        height_m: CFG.CAM_POS[1],
        look_at_center: CFG.CAM_LOOK,
        rotation_axis: 'vertical axis perpendicular to table (scene world Y = robot Z-up axis)',
        rotation_source: 'sim.q[0] (J1 base yaw)',
        rotation_world_y: '-sim.q[0] (same as armParts.baseYaw.rotation.y)',
        height_fixed: true,
        rotation_only: true,
        fov_deg: CFG.FOV,
      },
      bbox_reference_view: 'cam0',
      bbox_note: '单目标框为当前帧 cam0（高位中央固定高度、绕垂直轴随底座偏航同步旋转的相机）图像坐标系下的归一化 xyxy [x1,y1,x2,y2]；bbox/state ee_2d 按当前帧旋转后的相机位姿投影；每帧相机旋转角记录在 arrays.camera_rotation_y_rad / camera_base_yaw_rad / camera_quaternion 中。',
      pre_roll_steps: CFG.PRE_ROLL,
      tail_steps: CFG.TAIL_STEPS,
      decision_dt: CFG.DECISION_DT,
      frames: N,
      task_decision_steps: N - fTaskStart,
      task_process_frames: N - fTaskStart - CFG.TAIL_STEPS,
      tail_frames: CFG.TAIL_STEPS,
      duration_sec: +(times[N - 1] - times[0]).toFixed(2),
      success,
      t_success: tSuccess != null ? +tSuccess.toFixed(3) : null,
      t_confirm: tConfirm != null ? +tConfirm.toFixed(3) : null,
      fail_reason: sim.failed ? (sim.failReason || 'failed') : null,
      final_sim_state: sim.state,
      safety_div: CFG.SAFETY_DIV,
      safety_threshold: CFG.SAFETY_THRESHOLD,
      gate_rule: 'any_actuator_mean_lt_threshold',
      gate_actuators: ['J1', 'J2', 'J3', 'J4', 'G'],
      gate_note: 'safety_act_means[f][j] 为执行器 j 未来 12 步安全向量均值；任一 j 的均值 < 0.95 即调用模型 2，全部 >= 0.95 才保持（默认 0 动作槽位）。',
      action_dim: 9,
      state_dim: 43,
      act_safety: 5,
      horizon: 12,
      l_max: CFG.L_MAX,
    };

    return {
      meta,
      framesPng: frameRecords.map((r) => r.png),
      arrays: {
        times, phase_keys: phaseKeys, is_pre_roll: isPreRoll, is_tail: isTail,
        states, action_exec: actionExec, action_slot: actionSlot,
        model2_called: model2Called,
        safety, safety_mask: safetyMask, safety_mean: safetyMean.map((v) => (v == null ? null : +v.toFixed(5))),
        safety_act_means: safetyActMeans,
        bbox, bbox_valid: bboxValid, bbox_visible: bboxVisible,
        camera_look_at: frameRecords.map((r) => (r.cameraLookAt || [0, 0, 0]).map((v) => +v.toFixed(5))),
        camera_base_yaw_rad: frameRecords.map((r) => +(r.cameraBaseYaw || 0).toFixed(6)),
        camera_rotation_y_rad: frameRecords.map((r) => +(r.cameraRotationY || 0).toFixed(6)),
        camera_quaternion: frameRecords.map((r) => (r.cameraQuat || [0, 0, 0, 1]).map((v) => +v.toFixed(6))),
        done_now: doneNow, done_within_3s: doneWithin3s, done_valid: doneValid,
        action_target: actionTarget, action_target_mask: actionTargetMask,
      },
      debug: {
        f_task_start: fTaskStart, f_confirm: fConfirm,
        calledSteps: model2Called.reduce((a, b) => a + b, 0),
        taskSteps: N - fTaskStart,
        finalObjPos: sim.body.pos.slice(),
        place: [place.x, 0, place.z],
        target: [objPos.x, 0, objPos.z],
        pushDir: sim._pushDir ? [sim._pushDir.x, sim._pushDir.z] : null,
      },
    };
  }

  window.runCaptureEpisode = runCaptureEpisode;
  statusEl.textContent = 'capture scene ready (v8 500ep high-center fixed-height camera, vertical-axis rotation syncs with base yaw + random full reachable table + L_MAX=160) · 1×128×128 @4Hz';
  window.__captureReady = true;
  // 初始展示一帧
  try {
    configureScene(TARGET_TYPES[0]);
    sim = new Robot.Simulator({ objectType: 'cube', forceTarget: 8.0 });
    syncRobot(); syncTarget(); scene.updateMatrixWorld(true); renderer.render(scene, camera);
  } catch (e) {
    statusEl.textContent = 'init error: ' + e.message;
  }
})();
