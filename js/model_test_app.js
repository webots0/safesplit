/* ============================================================
 * model_test_app.js — 训练后双模型闭环测试台前端
 *   - 固定相机 128×128 渲染（与 dataset_v0 采集场景一致）
 *   - 每个决策步（0.25s）把 12 帧视频 + 指令 + 完整动作历史 + 12 帧状态发给本地后端
 *   - 后端运行模型 1 → 门控 →（必要时）模型 2，返回 safety/bbox/done/action
 *   - 前端把动作 [Δq1..4, 夹爪模式, Δgap, F_target] 施加到 Robot.Simulator(manual)
 * ============================================================ */
(function () {
  'use strict';
  const M = window.M;
  const Robot = window.Robot;
  const A = Robot.ARM;
  const PHASES = Robot.PHASES;
  const PHASE_INDEX = Robot.PHASE_INDEX;
  const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
  const $ = (id) => document.getElementById(id);

  const CFG = {
    W: 128, H: 128, FPS: 4, DECISION_DT: 0.25, DT_PHYS: 1 / 240, STEPS_PER_DECISION: 60,
    FOV: 44,
    CAM_POS: [0.98, 0.98, 1.52],
    CAM_LOOK: [-0.10, 0.10, 0.04],
    MAX_STEPS: 80,
    DONE_THRESHOLD: 0.5,
    GATE_THRESHOLD: 0.95,
  };
  const V2_SCENE_RANGES = {
    target_x: [-0.02, 0.10], target_z: [-0.08, 0.07],
    place_x: [-0.02, 0.10], place_z: [0.16, 0.27],
    force_target: [7.0, 9.5],
    obstacle_x: [-0.20, 0.26], obstacle_z: [-0.28, 0.28],
    distractor_x: [-0.16, 0.24], distractor_z: [-0.22, 0.24],
  };
  const OBSTACLE_BOUNDS = { O0: 0.043, O1: 0.048, O2: 0.066, O3: 0.07, O4: 0.067 };
  const DISTRACTOR_BOUNDS = { D0: 0.045, D1: 0.042 };
  let VERSION_LIST = [];
  let VERSION_MAP = {};
  let currentVersion = 'v2';
  let currentVersionInfo = null;
  let currentLayout = null;
  const ACTUATORS = ['J1 底座偏航', 'J2 肩', 'J3 肘', 'J4 腕', 'G 夹爪'];
  const ACTUATOR_SHORT = ['J1', 'J2', 'J3', 'J4', 'G'];
  const MODE_NAMES = ['open', 'close', 'force'];

  const OBSTACLES = [
    { id: 'O0', name: '方块障碍', kind: 'box', pos: [0.20, 0, -0.22], size: [0.05, 0.05, 0.05], color: 0x9298a2 },
    { id: 'O1', name: '圆柱罐', kind: 'cylinder', pos: [0.17, 0, 0.05], radius: 0.0225, height: 0.08, color: 0x1fb7b0 },
    { id: 'O2', name: '细高柱', kind: 'cylinder', pos: [-0.12, 0, -0.25], radius: 0.009, height: 0.13, color: 0x3c4552 },
    { id: 'O3', name: '薄挡板', kind: 'box', pos: [0.23, 0, 0.26], size: [0.12, 0.07, 0.012], color: 0xe0b23a },
    { id: 'O4', name: '低矮长条', kind: 'box', pos: [-0.15, 0, 0.09], size: [0.13, 0.012, 0.03], color: 0xd8dde5 },
  ];
  const DISTRACTORS = [
    { id: 'D0', name: '蓝色圆柱体', kind: 'cylinder', pos: [0.145, 0, -0.105], radius: 0.03, height: 0.09, color: 0x2f86e8 },
    { id: 'D1', name: '黄色长方体', kind: 'box', pos: [-0.075, 0, -0.18], size: [0.07, 0.045, 0.045], color: 0xe8b62a },
  ];
  let TARGET_TYPES = [
    { id: 0, name: '红色立方体', physics: 'cube', kind: 'box', size: [0.06, 0.06, 0.06], color: 0xe8452a, mass: 0.35 },
    { id: 1, name: '蓝色圆柱体', physics: 'cylinder', kind: 'cylinder', radius: 0.03, height: 0.09, color: 0x2f86e8, mass: 0.45 },
    { id: 2, name: '黄色长方体', physics: 'yellow_box', kind: 'box', size: [0.07, 0.045, 0.045], color: 0xe8b62a, mass: 0.40 },
    { id: 3, name: '绿色高盒', physics: 'green_box', kind: 'box', size: [0.04, 0.09, 0.04], color: 0x2fb46a, mass: 0.30 },
    { id: 4, name: '紫色扁圆柱', physics: 'purple_cylinder', kind: 'cylinder', radius: 0.035, height: 0.04, color: 0x8b5cf6, mass: 0.50 },
  ];
  let INSTRUCTIONS = [
    { id: 0, task: 'move', target_id: 0, object: '红色立方体', text: '推动红色立方体到桌子右侧放置区' },
    { id: 1, task: 'pick', target_id: 0, object: '红色立方体', text: '抓起红色立方体并放到桌子右侧放置区' },
    { id: 2, task: 'move', target_id: 1, object: '蓝色圆柱体', text: '推动蓝色圆柱体到桌子右侧放置区' },
    { id: 3, task: 'pick', target_id: 1, object: '蓝色圆柱体', text: '抓起蓝色圆柱体并放到桌子右侧放置区' },
    { id: 4, task: 'move', target_id: 2, object: '黄色长方体', text: '推动黄色长方体到桌子右侧放置区' },
    { id: 5, task: 'pick', target_id: 2, object: '黄色长方体', text: '抓起黄色长方体并放到桌子右侧放置区' },
    { id: 6, task: 'move', target_id: 3, object: '绿色高盒', text: '推动绿色高盒到桌子右侧放置区' },
    { id: 7, task: 'pick', target_id: 3, object: '绿色高盒', text: '抓起绿色高盒并放到桌子右侧放置区' },
    { id: 8, task: 'move', target_id: 4, object: '紫色扁圆柱', text: '推动紫色扁圆柱到桌子右侧放置区' },
    { id: 9, task: 'pick', target_id: 4, object: '紫色扁圆柱', text: '抓起紫色扁圆柱并放到桌子右侧放置区' },
  ];

  // ============================================================
  // 1. three.js 固定相机场景（与数据采集场景一致）
  // ============================================================
  const canvas = $('camCanvas');
  const canvas1 = $('camCanvas1');
  const ctx1 = canvas1 ? canvas1.getContext('2d') : null;
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(1);
  renderer.setSize(CFG.W, CFG.H, false);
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
  camera.lookAt(CFG.CAM_LOOK[0], CFG.CAM_LOOK[1], CFG.CAM_LOOK[2]);
  camera.updateMatrixWorld(true);
  // v4 新增辅助固定相机 cam1（与 js/capture_v4.js 位姿完全一致；仅作为模型 1 额外视觉输入）
  const CAM1_POS = [-0.72, 1.15, 1.35];
  const CAM1_LOOK = [-0.06, 0.10, 0.06];
  const camera1 = new THREE.PerspectiveCamera(CFG.FOV, CFG.W / CFG.H, 0.03, 30);
  camera1.position.set(CAM1_POS[0], CAM1_POS[1], CAM1_POS[2]);
  camera1.lookAt(CAM1_LOOK[0], CAM1_LOOK[1], CAM1_LOOK[2]);
  camera1.updateMatrixWorld(true);
  function currentNumViews() {
    return (currentVersionInfo && Number(currentVersionInfo.num_views)) || 1;
  }

  // 滚动时域执行步数 K：模型2 输出 action_horizon 步，只执行前 exec_horizon 步后重新规划
  function currentExecSteps() {
    const info = currentVersionInfo || {};
    const k = Number(info.exec_horizon) || Number(info.action_horizon) || 12;
    return Math.max(1, Math.min(12, Math.round(k)));
  }
  function currentHistoryLMax() {
    return (currentVersionInfo && Number(currentVersionInfo.l_max)) || 96;
  }
  function currentMaxSteps() {
    return (currentVersionInfo && Number(currentVersionInfo.max_steps)) || CFG.MAX_STEPS;
  }
  function currentInputSize() {
    return (currentVersionInfo && Number(currentVersionInfo.input_size)) || 128;
  }
  // 当前版本 cam0 固定相机配置（v8 为高位中央固定高度、绕竖直轴随底座偏航同步旋转）
  let fixedCamCfg = {
    pos: CFG.CAM_POS.slice(), look: CFG.CAM_LOOK.slice(), fov: CFG.FOV, trackingMode: null,
  };
  function applyFixedCameraConfig(info) {
    const camList = (info && info.cameras) || [];
    const cam0 = camList.find((c) => c && c.id === 'cam0');
    const ct = (info && info.camera_tracking) || {};
    let pos = CFG.CAM_POS.slice(), look = CFG.CAM_LOOK.slice(), fov = CFG.FOV, trackingMode = null;
    if (cam0 && cam0.position && cam0.look_at) {
      pos = cam0.position.slice(); look = cam0.look_at.slice();
      fov = Number(cam0.fov_deg) || fov;
      trackingMode = cam0.tracking_mode || null;
    }
    if (ct.enabled && ct.position) {
      pos = ct.position.slice(); look = (ct.look_at || ct.look_at_center || look).slice();
      fov = Number(ct.fov_deg) || fov;
      trackingMode = ct.mode || trackingMode;
    }
    fixedCamCfg = { pos, look, fov, trackingMode };
    camera.fov = fov;
    camera.aspect = 1;
    camera.updateProjectionMatrix();
    camera.position.set(pos[0], pos[1], pos[2]);
    camera.up.set(0, 1, 0);
    camera.lookAt(look[0], look[1], look[2]);
    camera.updateMatrixWorld(true);
  }
  function applyFixedCameraPose() {
    const cfg = fixedCamCfg;
    camera.fov = cfg.fov;
    camera.aspect = 1;
    camera.updateProjectionMatrix();
    camera.position.set(cfg.pos[0], cfg.pos[1], cfg.pos[2]);
    const isVerticalAxisTracking = cfg.trackingMode && String(cfg.trackingMode).includes('vertical_axis_rotation');
    if (isVerticalAxisTracking) {
      // v8：相机位置/高度固定、垂直俯视桌面中心；视角绕竖直轴旋转，旋转角与机械臂底座偏航 q[0] 同步
      camera.up.set(0, 0, -1);
      camera.lookAt(cfg.look[0], cfg.look[1], cfg.look[2]);
      const q0 = sim ? sim.q[0] : 0;
      camera.quaternion.premultiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), -q0));
    } else {
      camera.up.set(0, 1, 0);
      camera.lookAt(cfg.look[0], cfg.look[1], cfg.look[2]);
    }
    camera.updateMatrixWorld(true);
  }

  // 3D 自由视角相机（仅用于网页展示；模型输入始终使用上面的固定相机 128×128 渲染）
  const VIEW_W = 512, VIEW_H = 512;
  const viewCamera = new THREE.PerspectiveCamera(45, VIEW_W / VIEW_H, 0.03, 30);
  const ORBIT_DEFAULT = {
    azim: 0.66, elev: 0.46, dist: 1.92,
    target: { x: -0.13, y: 0.13, z: 0.03 },
  };
  const camCur = {
    azim: ORBIT_DEFAULT.azim, elev: ORBIT_DEFAULT.elev, dist: ORBIT_DEFAULT.dist,
    target: new THREE.Vector3(ORBIT_DEFAULT.target.x, ORBIT_DEFAULT.target.y, ORBIT_DEFAULT.target.z),
  };
  const camGoal = {
    azim: camCur.azim, elev: camCur.elev, dist: camCur.dist,
    target: camCur.target.clone(),
  };
  let displayMode = 'fixed'; // 'fixed' | '3d'
  let orbitDrag = null;
  let orbitRaf = 0;

  function setSRGB(tex) {
    if ('colorSpace' in tex && THREE.SRGBColorSpace) tex.colorSpace = THREE.SRGBColorSpace;
    else if ('encoding' in tex && THREE.sRGBEncoding) tex.encoding = THREE.sRGBEncoding;
  }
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

  const armParts = {};
  (function buildRobot() {
    const root = new THREE.Group();
    root.position.set(A.base[0], A.base[1], A.base[2]);
    scene.add(root);
    addMesh(root, cylGeo(0.108, 0.116, 0.022, 40), MAT.darkMetal, 0, 0.011, 0);
    for (let i = 0; i < 8; i++) {
      const a = (i / 8) * Math.PI * 2 + 0.2;
      addMesh(root, cylGeo(0.0075, 0.0075, 0.01, 10), MAT.silver, Math.cos(a) * 0.093, 0.026, Math.sin(a) * 0.093);
    }
    addMesh(root, cylGeo(0.058, 0.068, 0.085, 36), MAT.graphite, 0, 0.068, 0);
    addMesh(root, cylGeo(0.061, 0.061, 0.014, 36), MAT.orange, 0, 0.036, 0);
    addMesh(root, cylGeo(0.054, 0.058, 0.075, 36), MAT.darkMetal, 0, 0.142, 0);
    const baseYaw = new THREE.Group(); root.add(baseYaw); armParts.baseYaw = baseYaw;
    addMesh(baseYaw, cylGeo(0.059, 0.059, 0.028, 36), MAT.silver, 0, 0.184, 0);
    addMesh(baseYaw, new THREE.BoxGeometry(0.105, 0.072, 0.138), MAT.light, 0, 0.203, 0);
    addMesh(baseYaw, new THREE.BoxGeometry(0.04, 0.066, 0.146), MAT.orange, -0.032, 0.203, 0);
    for (const z of [-0.074, 0.074]) addMesh(baseYaw, cylZ(0.064, 0.064, 0.022, 28), MAT.darkMetal, 0, A.h0, z);
    addMesh(baseYaw, cylZ(0.028, 0.028, 0.168, 20), MAT.silver, 0, A.h0, 0);
    const shoulder = new THREE.Group(); shoulder.position.set(0, A.h0, 0); baseYaw.add(shoulder); armParts.shoulder = shoulder;
    addMesh(shoulder, cylZ(0.058, 0.058, 0.128, 32), MAT.darkMetal, 0, 0, 0);
    addMesh(shoulder, cylZ(0.034, 0.034, 0.142, 22), MAT.silver, 0, 0, 0);
    addMesh(shoulder, new THREE.BoxGeometry(0.268, 0.072, 0.062), MAT.light, 0.176, 0, 0);
    addMesh(shoulder, new THREE.BoxGeometry(0.056, 0.076, 0.066), MAT.orange, 0.238, 0, 0);
    addMesh(shoulder, new THREE.BoxGeometry(0.17, 0.082, 0.02), MAT.graphite, 0.165, 0, 0);
    const elbow = new THREE.Group(); elbow.position.set(A.L1, 0, 0); shoulder.add(elbow); armParts.elbow = elbow;
    addMesh(elbow, cylZ(0.05, 0.05, 0.104, 28), MAT.darkMetal, 0, 0, 0);
    addMesh(elbow, cylZ(0.03, 0.03, 0.114, 20), MAT.silver, 0, 0, 0);
    addMesh(elbow, new THREE.BoxGeometry(0.228, 0.058, 0.05), MAT.light, 0.166, 0, 0);
    addMesh(elbow, new THREE.BoxGeometry(0.048, 0.062, 0.054), MAT.orange, 0.196, 0, 0);
    addMesh(elbow, new THREE.BoxGeometry(0.14, 0.066, 0.017), MAT.graphite, 0.16, 0, 0);
    const wrist = new THREE.Group(); wrist.position.set(A.L2, 0, 0); elbow.add(wrist); armParts.wrist = wrist;
    addMesh(wrist, cylZ(0.04, 0.04, 0.082, 26), MAT.darkMetal, 0, 0, 0);
    addMesh(wrist, cylZ(0.022, 0.022, 0.09, 18), MAT.silver, 0, 0, 0);
    addMesh(wrist, cylX(0.032, 0.035, 0.044, 30), MAT.graphite, 0.026, 0, 0);
    addMesh(wrist, cylX(0.036, 0.036, 0.008, 28), MAT.orange, 0.046, 0, 0);
    addMesh(wrist, cylX(0.041, 0.041, 0.022, 32), MAT.silver, 0.061, 0, 0);
    addMesh(wrist, cylX(0.035, 0.035, 0.004, 28), MAT.darkMetal, 0.053, 0, 0);
    addMesh(wrist, cylX(0.035, 0.035, 0.004, 28), MAT.darkMetal, 0.069, 0, 0);
    const ledRing = new THREE.Mesh(new THREE.TorusGeometry(0.0432, 0.0036, 10, 40), ledMat);
    ledRing.rotation.y = Math.PI / 2; ledRing.position.set(0.061, 0, 0); wrist.add(ledRing);
    addMesh(wrist, new THREE.BoxGeometry(0.04, 0.14, 0.08), MAT.darkMetal, 0.089, 0, 0);
    addMesh(wrist, new THREE.BoxGeometry(0.012, 0.148, 0.088), MAT.silver, 0.107, 0, 0);
    for (const sy of [-1, 1]) {
      const strip = new THREE.Mesh(new THREE.BoxGeometry(0.022, 0.004, 0.052), ledMat);
      strip.position.set(0.087, sy * 0.0715, 0);
      wrist.add(strip);
    }
    const PAD_T = 0.014;
    function buildFinger(sign) {
      const grp = new THREE.Group(); wrist.add(grp);
      addMesh(grp, new THREE.BoxGeometry(0.095, 0.085, PAD_T), MAT.rubber, A.Lg, 0, sign * (PAD_T / 2));
      addMesh(grp, new THREE.BoxGeometry(0.108, 0.094, 0.018), MAT.silver, A.Lg, 0, sign * (PAD_T + 0.009));
      addMesh(grp, new THREE.BoxGeometry(0.05, 0.096, 0.022), MAT.darkMetal, 0.118, 0, sign * (PAD_T + 0.02));
      return grp;
    }
    armParts.fingerR = buildFinger(1);
    armParts.fingerL = buildFinger(-1);
  })();

  const targetGroup = new THREE.Group();
  let targetMesh = null;
  scene.add(targetGroup);
  const obstacleEntries = [];
  const distractorEntries = [];
  // 自定义路径阻挡障碍物（仅前端场景物体；AABB 碰撞仅作评估统计，不改变物理动力学）
  const customObstacle = {
    enabled: false, x: 0.03, z: 0.10, w: 0.16, d: 0.05, h: 0.18,
    group: new THREE.Group(), mesh: null, edges: null,
    builtW: 0, builtD: 0, builtH: 0,
  };
  const customObstacleStats = { hitSteps: 0, minClearance: Infinity, firstHitStep: null };

  function buildTargetMesh(typeDef) {
    while (targetGroup.children.length) {
      const ch = targetGroup.children.pop();
      if (ch.geometry) ch.geometry.dispose();
      if (ch.material) ch.material.dispose();
    }
    const mat = new THREE.MeshStandardMaterial({ color: typeDef.color, metalness: 0.25, roughness: 0.4, envMapIntensity: 0.9 });
    const geo = typeDef.kind === 'cylinder'
      ? new THREE.CylinderGeometry(typeDef.radius, typeDef.radius, typeDef.height, 32)
      : new THREE.BoxGeometry(typeDef.size[0], typeDef.size[1], typeDef.size[2]);
    targetMesh = new THREE.Mesh(geo, mat);
    targetMesh.castShadow = true; targetMesh.receiveShadow = true;
    targetGroup.add(targetMesh);
    if (typeDef.kind === 'box') {
      const s = typeDef.size;
      targetGroup.add(new THREE.LineSegments(
        new THREE.EdgesGeometry(new THREE.BoxGeometry(s[0] + 0.0005, s[1] + 0.0005, s[2] + 0.0005)),
        new THREE.LineBasicMaterial({ color: typeDef.color, transparent: true, opacity: 0.55 })
      ));
    } else {
      targetGroup.add(new THREE.LineSegments(
        new THREE.EdgesGeometry(new THREE.CylinderGeometry(typeDef.radius + 0.0004, typeDef.radius + 0.0004, typeDef.height + 0.0005, 24)),
        new THREE.LineBasicMaterial({ color: typeDef.color, transparent: true, opacity: 0.45 })
      ));
    }
  }

  function buildStaticObject(def, isObstacle) {
    const grp = new THREE.Group();
    const mat = new THREE.MeshStandardMaterial({ color: def.color, metalness: isObstacle ? 0.35 : 0.45, roughness: 0.42, envMapIntensity: 0.85 });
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
  OBSTACLES.forEach((o) => obstacleEntries.push(buildStaticObject(o, true)));
  DISTRACTORS.forEach((d) => distractorEntries.push(buildStaticObject(d, false)));

  function rebuildCustomObstacleMesh() {
    const g = customObstacle.group;
    while (g.children.length) {
      const ch = g.children.pop();
      if (ch.geometry) ch.geometry.dispose();
      if (ch.material) ch.material.dispose();
    }
    const geo = new THREE.BoxGeometry(customObstacle.w, customObstacle.h, customObstacle.d);
    const mat = new THREE.MeshStandardMaterial({
      color: 0xe5484d, metalness: 0.2, roughness: 0.46, envMapIntensity: 0.7,
      transparent: true, opacity: 0.88,
    });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.position.y = customObstacle.h / 2;
    mesh.castShadow = true; mesh.receiveShadow = true;
    g.add(mesh);
    const edges = new THREE.LineSegments(
      new THREE.EdgesGeometry(geo),
      new THREE.LineBasicMaterial({ color: 0xffd0d0, transparent: true, opacity: 0.85 })
    );
    edges.position.y = customObstacle.h / 2;
    g.add(edges);
    customObstacle.mesh = mesh;
    customObstacle.edges = edges;
    customObstacle.builtW = customObstacle.w;
    customObstacle.builtD = customObstacle.d;
    customObstacle.builtH = customObstacle.h;
  }
  customObstacle.group.position.set(customObstacle.x, 0, customObstacle.z);
  customObstacle.group.visible = false;
  scene.add(customObstacle.group);
  rebuildCustomObstacleMesh();

  function configureScene(typeDef) {
    buildTargetMesh(typeDef);
    for (const e of obstacleEntries) e.group.visible = true;
    for (const e of distractorEntries) e.group.visible = (e.def.name !== typeDef.name);
  }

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

  // ============================================================
  // v5 全桌面机械臂可达范围布局采样（与 capture_v5.js 规则一致；任意方向 move）
  // ============================================================
  let _layoutReachSim = null;
  function _layoutIkErrorAt(x, y, z) {
    if (!_layoutReachSim) _layoutReachSim = new Robot.Simulator({ objectType: 'cube', manual: true });
    const q = _layoutReachSim.solveIK([x, y, z]);
    const p = _layoutReachSim.fk(q).pos;
    return Math.hypot(p[0] - x, p[1] - y, p[2] - z);
  }
  function _getV5Ranges() {
    const R = (currentVersionInfo && currentVersionInfo.layout_ranges) || {};
    return {
      target_x: R.target_x || [-0.88, 0.18],
      target_z: R.target_z || [-0.41, 0.41],
      place_x: R.place_x || [-0.88, 0.18],
      place_z: R.place_z || [-0.41, 0.41],
      place_min_dist: R.place_min_dist != null ? R.place_min_dist : 0.10,
      obstacle_x: R.obstacle_x || [-0.82, 0.22],
      obstacle_z: R.obstacle_z || [-0.38, 0.38],
      distractor_x: R.distractor_x || [-0.80, 0.20],
      distractor_z: R.distractor_z || [-0.35, 0.35],
      force_target: R.force_target || [7.0, 9.5],
      reach_base_x: R.reach_base_x != null ? R.reach_base_x : A.base[0],
      reach_base_z: R.reach_base_z != null ? R.reach_base_z : A.base[2],
      min_reach: R.min_reach != null ? R.min_reach : 0.20,
      max_reach: R.max_reach != null ? R.max_reach : 0.65,
    };
  }
  function _v5Reachable(x, z, R) {
    if (x < R.target_x[0] || x > R.target_x[1] || z < R.target_z[0] || z > R.target_z[1]) return false;
    const r = Math.hypot(x - R.reach_base_x, z - R.reach_base_z);
    if (r < R.min_reach || r > R.max_reach) return false;
    return _layoutIkErrorAt(x, A.graspY, z) <= 0.002 && _layoutIkErrorAt(x, A.liftY, z) <= 0.002;
  }
  function _v5ClampReachable(x, z, R) {
    let cx = clamp(x, R.target_x[0], R.target_x[1]);
    let cz = clamp(z, R.target_z[0], R.target_z[1]);
    let dx = cx - R.reach_base_x, dz = cz - R.reach_base_z;
    let r = Math.hypot(dx, dz);
    if (r > 1e-6) {
      if (r < R.min_reach) {
        const k = R.min_reach / r;
        cx = R.reach_base_x + dx * k; cz = R.reach_base_z + dz * k;
      } else if (r > R.max_reach) {
        const k = R.max_reach / r;
        cx = R.reach_base_x + dx * k; cz = R.reach_base_z + dz * k;
      }
    } else {
      cz += R.min_reach;
    }
    cx = clamp(cx, R.target_x[0], R.target_x[1]);
    cz = clamp(cz, R.target_z[0], R.target_z[1]);
    return { x: +cx.toFixed(4), z: +cz.toFixed(4) };
  }
  function sampleV5SceneLayout(forcedTarget, forcedPlace, task) {
    const R = _getV5Ranges();
    const pickPoint = () => {
      for (let k = 0; k < 400; k++) {
        const x = R.target_x[0] + (R.target_x[1] - R.target_x[0]) * Math.random();
        const z = R.target_z[0] + (R.target_z[1] - R.target_z[0]) * Math.random();
        if (!_v5Reachable(x, z, R)) continue;
        return { x: +x.toFixed(4), z: +z.toFixed(4) };
      }
      return { x: 0.03, z: 0.0 };
    };
    for (let attempt = 0; attempt < 600; attempt++) {
      let target;
      if (forcedTarget) {
        const c = _v5ClampReachable(+forcedTarget.x, +forcedTarget.z, R);
        target = { x: c.x, z: c.z };
      } else {
        target = pickPoint();
      }
      let place;
      if (forcedPlace) {
        const c = _v5ClampReachable(+forcedPlace.x, +forcedPlace.z, R);
        place = { x: c.x, z: c.z };
      } else {
        let found = null;
        for (let k = 0; k < 200; k++) {
          const p = pickPoint();
          if (Math.hypot(p.x - target.x, p.z - target.z) < R.place_min_dist) continue;
          if (_distToSegment(R.reach_base_x, R.reach_base_z, target, p) < R.min_reach + 0.03) continue;
          found = p; break;
        }
        if (!found) continue;
        place = found;
      }
      if (Math.hypot(place.x - target.x, place.z - target.z) < 1e-4) {
        if (forcedPlace || forcedTarget) continue;
      }
      const placed = [
        { x: target.x, z: target.z, r: 0.075 },
        { x: place.x, z: place.z, r: 0.085 },
        { x: A.base[0], z: A.base[2], r: 0.18 },
      ];
      const obstaclePos = [];
      let ok = true;
      for (const base of OBSTACLES) {
        const bound = OBSTACLE_BOUNDS[base.id] || 0.06;
        let sample = null;
        for (let t = 0; t < 200; t++) {
          const p = {
            x: R.obstacle_x[0] + (R.obstacle_x[1] - R.obstacle_x[0]) * Math.random(),
            z: R.obstacle_z[0] + (R.obstacle_z[1] - R.obstacle_z[0]) * Math.random(),
          };
          if (!_pointFree(p, bound, placed)) continue;
          if (_distToSegment(p.x, p.z, target, place) < bound + 0.085) continue;
          sample = p; break;
        }
        if (!sample) { ok = false; break; }
        obstaclePos.push([+sample.x.toFixed(4), 0, +sample.z.toFixed(4)]);
        placed.push({ x: sample.x, z: sample.z, r: bound });
      }
      if (!ok) continue;
      const distractorPos = [];
      for (const base of DISTRACTORS) {
        const bound = DISTRACTOR_BOUNDS[base.id] || 0.045;
        let sample = null;
        for (let t = 0; t < 200; t++) {
          const p = {
            x: R.distractor_x[0] + (R.distractor_x[1] - R.distractor_x[0]) * Math.random(),
            z: R.distractor_z[0] + (R.distractor_z[1] - R.distractor_z[0]) * Math.random(),
          };
          if (!_pointFree(p, bound, placed)) continue;
          if (_distToSegment(p.x, p.z, target, place) < bound + 0.065) continue;
          sample = p; break;
        }
        if (!sample) { ok = false; break; }
        distractorPos.push([+sample.x.toFixed(4), 0, +sample.z.toFixed(4)]);
        placed.push({ x: sample.x, z: sample.z, r: bound });
      }
      if (!ok) continue;
      return { target, place, obstacles: obstaclePos, distractors: distractorPos };
    }
    throw new Error('v5 layout sampling failed');
  }

  // 前端 v2 桌面随机布局：与 capture_v2.js 相同的拒绝采样规则。
  // forcedTarget/forcedPlace 为用户手动设置的位置；为 null 时按 v2 范围随机。
  function sampleV2SceneLayout(forcedTarget, forcedPlace, task) {
    const R = V2_SCENE_RANGES;
    for (let attempt = 0; attempt < 300; attempt++) {
      const target = forcedTarget
        ? { x: +forcedTarget.x, z: +forcedTarget.z }
        : { x: +(R.target_x[0] + (R.target_x[1] - R.target_x[0]) * Math.random()).toFixed(4),
            z: +(R.target_z[0] + (R.target_z[1] - R.target_z[0]) * Math.random()).toFixed(4) };
      let place;
      if (forcedPlace) {
        place = { x: +forcedPlace.x, z: +forcedPlace.z };
      } else {
        const pz = R.place_z[0] + (R.place_z[1] - R.place_z[0]) * Math.random();
        let px;
        if (task === 'move') px = clamp(target.x + (Math.random() * 2 - 1) * 0.015, R.place_x[0], R.place_x[1]);
        else px = R.place_x[0] + (R.place_x[1] - R.place_x[0]) * Math.random();
        place = { x: +px.toFixed(4), z: +pz.toFixed(4) };
        if (place.z < target.z + 0.10) continue;
        if (Math.hypot(place.x - target.x, place.z - target.z) < 0.10) continue;
      }
      const placed = [
        { x: target.x, z: target.z, r: 0.075 },
        { x: place.x, z: place.z, r: 0.085 },
        { x: A.base[0], z: A.base[2], r: 0.14 },
      ];
      const obstaclePos = [];
      let ok = true;
      for (const base of OBSTACLES) {
        const bound = OBSTACLE_BOUNDS[base.id] || 0.06;
        let sample = null;
        for (let t = 0; t < 140; t++) {
          const p = {
            x: R.obstacle_x[0] + (R.obstacle_x[1] - R.obstacle_x[0]) * Math.random(),
            z: R.obstacle_z[0] + (R.obstacle_z[1] - R.obstacle_z[0]) * Math.random(),
          };
          if (!_pointFree(p, bound, placed)) continue;
          if (_distToSegment(p.x, p.z, target, place) < bound + 0.085) continue;
          sample = p; break;
        }
        if (!sample) { ok = false; break; }
        obstaclePos.push([+sample.x.toFixed(4), 0, +sample.z.toFixed(4)]);
        placed.push({ x: sample.x, z: sample.z, r: bound });
      }
      if (!ok) continue;
      const distractorPos = [];
      for (const base of DISTRACTORS) {
        const bound = DISTRACTOR_BOUNDS[base.id] || 0.045;
        let sample = null;
        for (let t = 0; t < 160; t++) {
          const p = {
            x: R.distractor_x[0] + (R.distractor_x[1] - R.distractor_x[0]) * Math.random(),
            z: R.distractor_z[0] + (R.distractor_z[1] - R.distractor_z[0]) * Math.random(),
          };
          if (!_pointFree(p, bound, placed)) continue;
          if (_distToSegment(p.x, p.z, target, place) < bound + 0.065) continue;
          sample = p; break;
        }
        if (!sample) { ok = false; break; }
        distractorPos.push([+sample.x.toFixed(4), 0, +sample.z.toFixed(4)]);
        placed.push({ x: sample.x, z: sample.z, r: bound });
      }
      if (!ok) continue;
      return { target, place, obstacles: obstaclePos, distractors: distractorPos };
    }
    throw new Error('v2 layout sampling failed');
  }

  function applyV1SceneLayout() {
    for (let i = 0; i < obstacleEntries.length; i++) {
      const pos = OBSTACLES[i].pos;
      obstacleEntries[i].group.position.set(pos[0], pos[1], pos[2]);
    }
    for (let i = 0; i < distractorEntries.length; i++) {
      const pos = DISTRACTORS[i].pos;
      distractorEntries[i].group.position.set(pos[0], pos[1], pos[2]);
    }
    pickRing.visible = true;
    pickRing.position.set(A.pick.x, 0.0012, A.pick.z);
    placeRing.position.set(A.place.x, 0.0012, A.place.z);
    currentLayout = null;
  }

  function applyV2SceneLayout(layout) {
    for (let i = 0; i < obstacleEntries.length; i++) {
      const pos = layout.obstacles[i] || OBSTACLES[i].pos;
      obstacleEntries[i].group.position.set(pos[0], pos[1], pos[2]);
    }
    for (let i = 0; i < distractorEntries.length; i++) {
      const pos = layout.distractors[i] || DISTRACTORS[i].pos;
      distractorEntries[i].group.position.set(pos[0], pos[1], pos[2]);
    }
    pickRing.visible = false; // v2 数据采集场景中固定抓取点标记隐藏
    placeRing.position.set(layout.place.x, 0.0012, layout.place.z);
    currentLayout = layout;
  }

  // ---------- 自定义路径阻挡障碍物：读取/应用/碰撞评估 ----------
  function _readNumInput(id, fallback, lo, hi) {
    const el = $(id);
    const raw = el ? parseFloat(el.value) : NaN;
    const v = isFinite(raw) ? raw : fallback;
    const out = clamp(v, lo, hi);
    if (el) el.value = out.toFixed(3);
    return out;
  }
  function readCustomObstacleFromUI() {
    const enabled = !!($('customObstacleChk') && $('customObstacleChk').checked);
    return {
      enabled,
      x: _readNumInput('customObsX', 0.03, -0.90, 0.55),
      z: _readNumInput('customObsZ', 0.10, -0.42, 0.42),
      w: _readNumInput('customObsW', 0.16, 0.01, 0.80),
      d: _readNumInput('customObsD', 0.05, 0.01, 0.50),
      h: _readNumInput('customObsH', 0.18, 0.01, 0.35),
    };
  }
  function applyCustomObstacleFromUI() {
    const c = readCustomObstacleFromUI();
    const changed = Math.abs(c.w - customObstacle.builtW) > 1e-6 ||
      Math.abs(c.d - customObstacle.builtD) > 1e-6 ||
      Math.abs(c.h - customObstacle.builtH) > 1e-6;
    customObstacle.enabled = c.enabled;
    customObstacle.x = c.x; customObstacle.z = c.z;
    customObstacle.w = c.w; customObstacle.d = c.d; customObstacle.h = c.h;
    if (changed || !customObstacle.mesh) rebuildCustomObstacleMesh();
    customObstacle.group.position.set(c.x, 0, c.z);
    customObstacle.group.visible = c.enabled;
  }
  function resetCustomObstacleStats() {
    customObstacleStats.hitSteps = 0;
    customObstacleStats.minClearance = Infinity;
    customObstacleStats.firstHitStep = null;
  }
  function _aabbObstacleClearance(cx, cy, cz, hx, hy, hz) {
    const ox = customObstacle.x, oy = customObstacle.h / 2, oz = customObstacle.z;
    const penX = (hx + customObstacle.w / 2) - Math.abs(cx - ox);
    const penY = (hy + customObstacle.h / 2) - Math.abs(cy - oy);
    const penZ = (hz + customObstacle.d / 2) - Math.abs(cz - oz);
    const clearance = Math.hypot(Math.max(-penX, 0), Math.max(-penY, 0), Math.max(-penZ, 0));
    const hit = penX > 0.002 && penY > 0.002 && penZ > 0.002;
    return { hit, clearance };
  }
  function monitorCustomObstacle() {
    if (!customObstacle.enabled || !sim || !sim.body) return;
    let minClear = Infinity;
    let hit = false;
    // 末端夹爪近似球/盒：覆盖两指与夹爪基座的主要体积
    if (sim.toolPos) {
      const r = _aabbObstacleClearance(sim.toolPos[0], sim.toolPos[1], sim.toolPos[2], 0.055, 0.055, 0.055);
      minClear = Math.min(minClear, r.clearance);
      if (r.hit) hit = true;
    }
    // 物体 AABB（忽略姿态旋转，保守近似）
    const cfg = sim.world.cfg.object[sim.objectType];
    if (cfg) {
      let hx, hy, hz;
      if (cfg.kind === 'box' || cfg.halfX != null) {
        hx = cfg.halfX; hy = cfg.halfY; hz = cfg.halfZ;
      } else {
        hx = cfg.radius; hy = cfg.height / 2; hz = cfg.radius;
      }
      const b = sim.body;
      const r = _aabbObstacleClearance(b.pos[0], b.pos[1], b.pos[2], hx, hy, hz);
      minClear = Math.min(minClear, r.clearance);
      if (r.hit) hit = true;
    }
    if (Number.isFinite(minClear)) {
      customObstacleStats.minClearance = Math.min(customObstacleStats.minClearance, minClear);
    }
    if (hit) {
      customObstacleStats.hitSteps++;
      if (customObstacleStats.firstHitStep == null) customObstacleStats.firstHitStep = stepIndex;
    }
  }

  // ============================================================
  // v3 机械臂初始状态：10 个分区 S0–S9（x 5 档 × y 2 档），分区内连续随机；
  // 初始关节角由 solveIK(工具初始位姿) 得到，与 capture_v3.js 完全一致。
  // ============================================================
  const V3_INIT_PAD = 0.002;
  function getInitialStateMeta() {
    const raw = currentVersionInfo && currentVersionInfo.initial_state;
    if (!raw) return null;
    const ranges = raw.ranges || { x: [-0.28, -0.06], y: [0.24, 0.40], z: [-0.15, 0.15] };
    const numStates = Number(raw.num_states) || 10;
    const parts = (raw.partitions || []).slice().sort((a, b) => a.state_id - b.state_id);
    const hasXY = parts.length && parts[0].x_bin != null && parts[0].y_bin != null;
    return {
      ranges,
      num_states: numStates,
      x_bins: hasXY ? (Math.max.apply(null, parts.map((q) => q.x_bin)) + 1) : 1,
      y_bins: hasXY ? (Math.max.apply(null, parts.map((q) => q.y_bin)) + 1) : numStates,
      has_height_only: !hasXY,
      partitions: parts,
      z_pad: raw.z_pad != null ? Number(raw.z_pad) : V3_INIT_PAD,
    };
  }

  function v3InitPartitionIdForPoint(x, y, meta) {
    const xr = meta.ranges.x, yr = meta.ranges.y;
    if (meta.has_height_only || (meta.partitions && meta.partitions.length && meta.partitions[0].height_band)) {
      return clamp(Math.floor((y - yr[0]) / Math.max(1e-6, (yr[1] - yr[0]) / meta.num_states)), 0, meta.num_states - 1);
    }
    const xb = clamp(Math.floor((x - xr[0]) / ((xr[1] - xr[0]) / meta.x_bins)), 0, meta.x_bins - 1);
    const yb = clamp(Math.floor((y - yr[0]) / ((yr[1] - yr[0]) / meta.y_bins)), 0, meta.y_bins - 1);
    return xb * meta.y_bins + yb;
  }

  function sampleV3InitState(forcedStateId) {
    const meta = getInitialStateMeta();
    if (!meta) return null;
    const num = meta.num_states;
    const stateId = forcedStateId != null
      ? clamp(Math.round(Number(forcedStateId) || 0), 0, num - 1)
      : Math.floor(Math.random() * num);
    const part = meta.partitions.find((q) => q.state_id === stateId) || null;
    const b = (part && part.bounds) || {};
    const xr = b.x || meta.ranges.x;
    const yr = b.y || meta.ranges.y;
    const zr = meta.ranges.z || [-0.15, 0.15];
    const pad = meta.z_pad;
    const z0 = zr[0] + pad, z1 = zr[1] - pad;
    const x = xr[0] + (xr[1] - xr[0]) * Math.random();
    const y = yr[0] + (yr[1] - yr[0]) * Math.random();
    const z = z0 + (z1 - z0) * Math.random();
    return {
      state_id: stateId,
      x_bin: part ? part.x_bin : Math.floor(stateId / meta.y_bins),
      y_bin: part ? part.y_bin : (stateId % meta.y_bins),
      bounds: { x: xr, y: yr, z: [z0, z1] },
      x: +x.toFixed(4), y: +y.toFixed(4), z: +z.toFixed(4),
      tool_init: [+x.toFixed(4), +y.toFixed(4), +z.toFixed(4)],
    };
  }

  function readV3InitStateFromInputs(meta, forcedStateId) {
    const zr = meta.ranges.z || [-0.15, 0.15];
    const pad = meta.z_pad;
    let x = parseFloat($('manualInitX').value);
    let y = parseFloat($('manualInitY').value);
    let z = parseFloat($('manualInitZ').value);
    if (!isFinite(x)) x = (meta.ranges.x[0] + meta.ranges.x[1]) / 2;
    if (!isFinite(y)) y = (meta.ranges.y[0] + meta.ranges.y[1]) / 2;
    if (!isFinite(z)) z = 0.0;
    let stateId = forcedStateId != null ? forcedStateId : v3InitPartitionIdForPoint(x, y, meta);
    stateId = clamp(Math.round(stateId), 0, meta.num_states - 1);
    const part = meta.partitions.find((q) => q.state_id === stateId) || null;
    const b = (part && part.bounds) || {};
    const xr = b.x || meta.ranges.x;
    const yr = b.y || meta.ranges.y;
    x = clamp(x, xr[0], xr[1]);
    y = clamp(y, yr[0], yr[1]);
    z = clamp(z, zr[0] + pad, zr[1] - pad);
    setManualInput('manualInitX', x); setManualInput('manualInitY', y); setManualInput('manualInitZ', z);
    return {
      state_id: stateId,
      x_bin: part ? part.x_bin : Math.floor(stateId / meta.y_bins),
      y_bin: part ? part.y_bin : (stateId % meta.y_bins),
      bounds: { x: xr, y: yr, z: [zr[0] + pad, zr[1] - pad] },
      x: +x.toFixed(4), y: +y.toFixed(4), z: +z.toFixed(4),
      tool_init: [+x.toFixed(4), +y.toFixed(4), +z.toFixed(4)],
    };
  }

  // 与 js/capture_v3.js applyV3InitState 相同的 Simulator 初始状态写入逻辑
  function applyV3InitStateToSim(simObj, init) {
    const q0 = simObj.solveIK(init.tool_init);
    const fk = simObj.fk(q0);
    const tool = fk.pos.slice();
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
    init.q_init = q0.slice();
    init.tool_actual = tool.slice();
    return init;
  }

  function updateInitPreview(meta, state) {
    const el = $('initPartitionPreview');
    if (!el) return;
    if (!meta || !state) { el.textContent = '-'; return; }
    const b = state.bounds || {};
    const xs = b.x || [], ys = b.y || [];
    el.textContent = `初始状态 S${state.state_id} · 分区 x∈[${xs[0].toFixed(3)}, ${xs[1].toFixed(3)}]、y∈[${ys[0].toFixed(3)}, ${ys[1].toFixed(3)}]` +
      ` · 工具位姿 (${state.x.toFixed(3)}, ${state.y.toFixed(3)}, ${state.z.toFixed(3)})`;
  }

  // ============================================================
  // 2. 策略闭环状态
  // ============================================================
  let sim = null;
  let currentInstruction = null;
  let currentTarget = null;
  let selectedTargetType = TARGET_TYPES[0];
  let frameBuf = [];
  let frameBufCam1 = [];
  let stateHistBuf = [];
  let actionSlots = [];
  let activeChunk = null;   // 模型 2 最近一次输出的 12 步动作块
  let chunkCursor = 0;      // 门控保持时继续执行动作块中的下一步
  let lastAction = null;
  let stepIndex = 0;
  let simTime = 0;
  let successHold = 0;
  let doneGraceSteps = 0;
  let tConfirm = null;
  let finished = false;
  let running = false;
  let busy = false;
  let lastBackend = null;
  let lastPhaseKey = '-';
  let currentResult = null;

  function syncRobot() {
    const q = sim.q;
    armParts.baseYaw.rotation.y = -q[0];
    armParts.shoulder.rotation.z = q[1];
    armParts.elbow.rotation.z = q[2];
    armParts.wrist.rotation.z = q[3];
    const s = sim.world.fingers[0].s;
    armParts.fingerR.position.z = s;
    armParts.fingerL.position.z = -s;
    ledMat.emissive.setHex(sim.gripMode === 'force' ? 0xffb454 : (finished ? 0x3fe0a0 : 0x4fd1ff));
  }
  function syncTarget() {
    const b = sim.body;
    if (!b) return;
    targetGroup.position.set(b.pos[0], b.pos[1], b.pos[2]);
    targetGroup.quaternion.set(b.quat[0], b.quat[1], b.quat[2], b.quat[3]);
  }
  function syncScene() {
    syncRobot(); syncTarget();
    applyFixedCameraPose();
    scene.updateMatrixWorld(true);
  }

  function renderFixedView() {
    const S = currentInputSize();
    if (canvas.width !== S || canvas.height !== S) {
      renderer.setSize(S, S, false);
    } else {
      renderer.setSize(S, S, false);
    }
    camera.aspect = 1;
    camera.updateProjectionMatrix();
    renderer.render(scene, camera);
  }

  function applyOrbitCamera() {
    const ce = Math.cos(camCur.elev);
    const t = camCur.target;
    viewCamera.position.set(
      t.x + camCur.dist * ce * Math.sin(camCur.azim),
      t.y + camCur.dist * Math.sin(camCur.elev),
      t.z + camCur.dist * ce * Math.cos(camCur.azim)
    );
    viewCamera.lookAt(t);
    viewCamera.updateMatrixWorld(true);
    viewCamera.updateProjectionMatrix();
  }

  function render3DView() {
    renderer.setSize(VIEW_W, VIEW_H, false);
    viewCamera.aspect = VIEW_W / VIEW_H;
    applyOrbitCamera();
    renderer.render(scene, viewCamera);
  }

  // 固定相机 128×128 渲染并返回 PNG（供模型输入）；v4 同时返回 cam0 + cam1 两路
  // 渲染后恢复当前展示视图（cam0 固定视图或 3D 自由视角）
  function renderFixedFramePng() {
    const S = currentInputSize();
    syncScene();
    renderFixedView();
    const png0 = canvas.toDataURL('image/png');
    let png1 = png0;
    if (currentNumViews() > 1) {
      renderer.setSize(S, S, false);
      camera1.aspect = 1;
      camera1.updateProjectionMatrix();
      renderer.render(scene, camera1);
      png1 = canvas.toDataURL('image/png');
      if (ctx1) ctx1.drawImage(canvas, 0, 0);
    }
    if (displayMode === '3d') render3DView();
    else renderFixedView();
    return { png0, png1 };
  }

  function sceneRender() {
    syncScene();
    if (displayMode === '3d') render3DView();
    else renderFixedView();
  }

  function updateCamTag() {
    const dual = currentNumViews() > 1;
    const S = currentInputSize();
    const trackTag = (fixedCamCfg && fixedCamCfg.trackingMode && String(fixedCamCfg.trackingMode).includes('vertical_axis_rotation')) ? ' · 绕竖直轴随底座同步' : '';
    $('camTag').textContent = displayMode === '3d'
      ? `3D 视角 · 拖拽旋转 / 滚轮缩放 · step ${stepIndex} · t=${simTime.toFixed(2)}s`
      : `step ${stepIndex} · t=${simTime.toFixed(2)}s · ${dual ? 'cam0 ' : ''}固定相机 ${S}×${S}${trackTag}`;
    if ($('camTag1')) {
      $('camTag1').textContent = `cam1 · 固定相机 ${S}×${S} · step ${stepIndex} · t=${simTime.toFixed(2)}s`;
    }
  }

  function orbitTick() {
    orbitRaf = 0;
    if (displayMode !== '3d' || !sim) return;
    const k = 0.35;
    let moving = false;
    const keys = ['azim', 'elev', 'dist'];
    for (const key of keys) {
      const d = camGoal[key] - camCur[key];
      if (Math.abs(d) > 1e-4) { camCur[key] += d * k; moving = true; }
      else camCur[key] = camGoal[key];
    }
    for (const key of ['x', 'y', 'z']) {
      const d = camGoal.target[key] - camCur.target[key];
      if (Math.abs(d) > 1e-4) { camCur.target[key] += d * k; moving = true; }
      else camCur.target[key] = camGoal.target[key];
    }
    sceneRender();
    drawOverlay(lastBackend);
    if (moving) requestOrbitRender();
  }

  function requestOrbitRender() {
    if (orbitRaf) return;
    orbitRaf = requestAnimationFrame(orbitTick);
  }

  function setDisplayMode(mode) {
    if (mode !== 'fixed' && mode !== '3d') return;
    displayMode = mode;
    const wrap = $('camWrap');
    if (wrap) wrap.classList.toggle('mode-3d', mode === '3d');
    const bf = $('btnViewFixed'), b3 = $('btnView3D');
    if (bf) bf.classList.toggle('active', mode === 'fixed');
    if (b3) b3.classList.toggle('active', mode === '3d');
    if (sim) {
      sceneRender();
      drawOverlay(lastBackend);
    }
    updateCamTag();
  }

  // 3D 视角鼠标交互（仅 3D 模式生效；不影响固定相机/模型输入）
  canvas.addEventListener('pointerdown', (e) => {
    if (displayMode !== '3d') return;
    if (e.button !== 0 && e.button !== 2) return;
    try { canvas.setPointerCapture(e.pointerId); } catch (err) {}
    orbitDrag = { x: e.clientX, y: e.clientY, pan: e.button === 2 || e.shiftKey };
  });
  canvas.addEventListener('pointermove', (e) => {
    if (displayMode !== '3d' || !orbitDrag) return;
    const dx = e.clientX - orbitDrag.x;
    const dy = e.clientY - orbitDrag.y;
    orbitDrag.x = e.clientX; orbitDrag.y = e.clientY;
    if (orbitDrag.pan) {
      const scale = camGoal.dist * 0.00105;
      const right = new THREE.Vector3().setFromMatrixColumn(viewCamera.matrixWorld, 0);
      const up = new THREE.Vector3().setFromMatrixColumn(viewCamera.matrixWorld, 1);
      camGoal.target.addScaledVector(right, -dx * scale);
      camGoal.target.addScaledVector(up, dy * scale);
      camGoal.target.x = clamp(camGoal.target.x, -1.2, 1.0);
      camGoal.target.y = clamp(camGoal.target.y, -0.25, 0.7);
      camGoal.target.z = clamp(camGoal.target.z, -0.8, 0.9);
    } else {
      camGoal.azim -= dx * 0.0058;
      camGoal.elev = clamp(camGoal.elev + dy * 0.0048, 0.05, 1.32);
    }
    requestOrbitRender();
  });
  function endOrbitDrag(e) {
    if (!orbitDrag) return;
    orbitDrag = null;
    try { canvas.releasePointerCapture(e.pointerId); } catch (err) {}
  }
  canvas.addEventListener('pointerup', endOrbitDrag);
  canvas.addEventListener('pointercancel', endOrbitDrag);
  canvas.addEventListener('contextmenu', (e) => { if (displayMode === '3d') e.preventDefault(); });
  canvas.addEventListener('wheel', (e) => {
    if (displayMode !== '3d') return;
    e.preventDefault();
    camGoal.dist = clamp(camGoal.dist * Math.exp(e.deltaY * 0.00085), 0.52, 3.6);
    camGoal.elev = clamp(camGoal.elev, 0.05, 1.32);
    requestOrbitRender();
  }, { passive: false });
  canvas.addEventListener('dblclick', () => {
    if (displayMode !== '3d') return;
    camGoal.azim = ORBIT_DEFAULT.azim;
    camGoal.elev = ORBIT_DEFAULT.elev;
    camGoal.dist = ORBIT_DEFAULT.dist;
    camGoal.target.set(ORBIT_DEFAULT.target.x, ORBIT_DEFAULT.target.y, ORBIT_DEFAULT.target.z);
    requestOrbitRender();
  });

  function nearHome(tool) {
    return Math.hypot(tool[0] - A.homeT[0], tool[1] - A.homeT[1], tool[2] - A.homeT[2]) < 0.075;
  }

  // 部署时没有脚本状态机：用轻量阶段跟踪器估计训练状态中的 phase one-hot（模型2输入需要）
  // 阶段推进既参考当前几何/接触/夹爪状态，也设置最大步数上限，避免策略卡在某一阶段
  let phaseTracker = { key: 'OPEN', steps: 0 };
  function resetPhaseTracker() { phaseTracker = { key: 'OPEN', steps: 0 }; }
  function setPhaseKey(k) { phaseTracker.key = k; phaseTracker.steps = 0; }
  function estimatePhase() { return phaseTracker.key; }

  // v9 阶段拆分版本：Model1A（抓取）→ Model1B（搬运放置）路由状态
  let modelPhase = 'grasp'; // 'grasp' | 'place'
  let phaseSplitDoneStreak = 0;
  function isPhaseSplitVersion() {
    return !!(currentVersionInfo && currentVersionInfo.phase_split);
  }
  function isUnifiedVersion() {
    return !!(currentVersionInfo && currentVersionInfo.unified);
  }
  function noActionHistVersion() {
    return !!(currentVersionInfo && currentVersionInfo.no_action_hist);
  }
  function resetModelPhase() {
    modelPhase = 'grasp';
    phaseSplitDoneStreak = 0;
  }
  function physicalGraspSecured() {
    if (!sim || !sim.body || !sim.world || !sim.world.fingers || !sim.world.fingers[0]) return false;
    const s = sim.world.fingers[0].s;
    const f0 = sim.forceSensor ? sim.forceSensor[0] : 0;
    const f1 = sim.forceSensor ? sim.forceSensor[1] : 0;
    const maxF = Math.max(f0, f1);
    const near = Math.hypot(sim.body.pos[0] - sim.toolPos[0], sim.body.pos[2] - sim.toolPos[2]) < 0.065;
    const closed = s < 0.050;
    const lifted = sim.task === 'move' ? true : (sim.body.pos[1] > 0.045);
    return (sim.gripMode === 'force' || maxF > 0.45) && closed && near && lifted;
  }

  function advancePhaseTracker() {
    if (!sim || !sim.body) return;
    phaseTracker.steps++;
    const st = phaseTracker.steps;
    const tool = sim.toolPos || [0, 0, 0];
    const obj = sim.body.pos || [0, 0, 0];
    const place = sim.place || A.place;
    const dxyObj = Math.hypot(tool[0] - obj[0], tool[2] - obj[2]);
    const dxyPlace = Math.hypot(tool[0] - place.x, tool[2] - place.z);
    const y = tool[1];
    const F = sim.forceSensor || [0, 0];
    const maxF = Math.max(F[0], F[1]);
    const fAvg = sim.forceAvg != null ? sim.forceAvg : (F[0] + F[1]) * 0.5;
    const s = sim.world && sim.world.fingers && sim.world.fingers[0] ? sim.world.fingers[0].s : A.sOpen;
    const isMove = sim.task === 'move';
    // 与 v8 数据采集（js/robot_v5.js）状态机一致：按几何/接触/夹爪状态推进，
    // 而不是固定步数（v8 全桌面随机布局下 MOVE_ABOVE / TRANSPORT 时长随距离变化很大：
    // 数据集 TRANSPORT 约 3–33 步，固定 7 步会让阶段 one-hot 与训练分布错位）。
    switch (phaseTracker.key) {
      case 'OPEN':
        if (st >= 1) setPhaseKey('MOVE_ABOVE');
        break;
      case 'MOVE_ABOVE':
        // 策略/伺服存在几厘米跟踪偏差，阈值放宽到 ~6cm；达到上空或超时后进入下降
        if ((st >= 2 && dxyObj < 0.06 && y < A.preGraspY + 0.065) || st >= 16) setPhaseKey('DESCEND');
        break;
      case 'DESCEND':
        // 数据集 DESCEND 结束于 y≈graspY；模型闭环可能在 graspY 上方几厘米完成夹持，留 6.5cm 容差
        if ((y <= A.graspY + 0.065 && dxyObj < 0.07) || maxF > 0.25 || st >= 8) setPhaseKey('CLOSE');
        break;
      case 'CLOSE':
        if (fAvg > 0.45 || maxF > 0.65 || st >= 4) setPhaseKey('FORCE_RAMP');
        break;
      case 'FORCE_RAMP':
        if (st >= 4) setPhaseKey(isMove ? 'TRANSPORT' : 'LIFT');
        break;
      case 'LIFT':
        if (y >= A.liftY - 0.025 || st >= 10) setPhaseKey('TRANSPORT');
        break;
      case 'TRANSPORT':
        // 等末端水平到达放置点附近再进入下放/释放（收得更紧，减小物体随夹爪滞后造成的落点偏差）
        if ((st >= 2 && dxyPlace < 0.015) || st >= 45) setPhaseKey(isMove ? 'RELEASE' : 'LOWER');
        break;
      case 'LOWER':
        if ((y <= A.graspY + 0.065 && dxyPlace < 0.06) || st >= 11) setPhaseKey('RELEASE');
        break;
      case 'RELEASE':
        if (s >= A.sOpen * 0.86 || st >= 4) setPhaseKey('RETRACT');
        break;
      case 'RETRACT':
        if (y >= A.preGraspY - 0.02 || st >= 6) setPhaseKey('HOME');
        break;
      case 'HOME':
        if ((y >= A.liftY - 0.04 && Math.hypot(tool[0] - A.homeT[0], tool[2] - A.homeT[2]) < 0.06) || st >= 10) setPhaseKey('DONE');
        break;
      default:
        break;
    }
  }

  function extractState(phaseKey, preRoll) {
    const q = sim.q, qd = sim.qd, tau = sim._jointTau, err = sim._jointErr;
    const qDes = sim.getDesiredQ();
    const s = sim.world.fingers[0].s;
    let modeOH;
    if (preRoll) {
      // 训练数据 pre-roll 初始夹爪模式：pick=open，move=close（推动任务需先闭合夹爪）
      modeOH = (sim.task === 'move') ? [0, 1, 0] : [1, 0, 0];
    } else if (sim.gripMode === 'force') modeOH = [0, 0, 1];
    else modeOH = (sim.manualGripPosMode === 'open') ? [1, 0, 0] : [0, 1, 0];
    const phase = new Array(11).fill(0);
    const pi = phaseKey != null ? PHASE_INDEX[phaseKey] : undefined;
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

  function checkSuccessDetails() {
    if (!sim || !sim.body) return { success: false, reason: 'no-sim' };
    const b = sim.body;
    const cfg = sim.world.cfg.object[sim.objectType];
    const restY = b.shape === 'box' ? cfg.halfY : cfg.height * 0.5;
    const dist = Math.hypot(b.pos[0] - sim.place.x, b.pos[2] - sim.place.z);
    const inZone = dist <= 0.055;
    // 允许物体平放或轻微倾斜放置（倾斜时几何中心会略高于 restY），只要不高高悬空即视为在桌面
    const onTable = b.pos[1] <= restY + 0.025;
    const speed = Math.hypot(b.vel[0], b.vel[1], b.vel[2]);
    const released = sim.task === 'move' ? true : sim.world.fingers[0].s >= A.sOpen * 0.86;
    return {
      success: inZone && onTable && released && speed < 0.015,
      inZone, onTable, released, speed: +speed.toFixed(4), dist: +dist.toFixed(4),
      gap_mm: +(sim.world.fingers[0].s * 2000).toFixed(1),
      need_gap_mm: +(A.sOpen * 0.86 * 2000).toFixed(1),
      y: +b.pos[1].toFixed(4), restY: +restY.toFixed(4),
    };
  }
  function checkSuccessNow() { return checkSuccessDetails().success; }

  // ============================================================
  // 3. 结果渲染
  // ============================================================
  function safetyColor(v) {
    v = clamp(v, -1, 1);
    const t = (v + 1) / 2;
    const r = Math.round(255 + (63 - 255) * t);
    const g = Math.round(93 + (224 - 93) * t);
    const b = Math.round(108 + (160 - 108) * t);
    return `rgb(${r},${g},${b})`;
  }

  function drawOverlay(data) {
    const ov = $('overlayCanvas');
    const ctx = ov.getContext('2d');
    const S = ov.width;
    ctx.clearRect(0, 0, S, S);
    if (!sim) return;
    const is3d = displayMode === '3d';
    if (is3d) applyOrbitCamera();
    // 固定相机 2D 框只在固定相机视图显示（3D 自由视角坐标不同）
    if (!is3d && $('toggleBbox').checked && data) {
      const drawBbox = (b, color, label, active, dashed, labelBelow) => {
        if (!b) return;
        const x = b[0] * S, y = b[1] * S, w = (b[2] - b[0]) * S, h = (b[3] - b[1]) * S;
        ctx.save();
        ctx.globalAlpha = active ? 1.0 : 0.62;
        ctx.strokeStyle = color;
        ctx.lineWidth = active ? 3.5 : 2.2;
        ctx.setLineDash(dashed ? [10, 6] : []);
        ctx.strokeRect(x, y, w, h);
        ctx.setLineDash([]);
        ctx.fillStyle = color;
        ctx.font = `bold ${active ? 14 : 12}px monospace`;
        const ly = labelBelow ? Math.min(S - 4, y + h + 16) : Math.max(16, y - 6);
        ctx.fillText(label, clamp(x + 2, 2, S - 110), ly);
        ctx.restore();
      };
      if (data.bbox_grasp || data.bbox_place) {
        if (data.two_box) {
          drawBbox(data.bbox_grasp, '#4fd1ff', 'Model1 抓取框', true, true, false);
          drawBbox(data.bbox_place, '#ffb454', 'Model1 放置框', true, false, true);
        } else {
          drawBbox(data.bbox_grasp, '#4fd1ff', 'Model1A 抓取框', data.phase === 'grasp', true, false);
          drawBbox(data.bbox_place, '#ffb454', 'Model1B 放置框', data.phase === 'place', false, true);
        }
      } else if (data.bbox) {
        drawBbox(data.bbox, '#4fd1ff', 'target bbox', true, true, false);
      }
    }
    if ($('toggleEE').checked && sim.toolPos) {
      const activeCam = is3d ? viewCamera : camera;
      const p = new THREE.Vector3(sim.toolPos[0], sim.toolPos[1], sim.toolPos[2]).project(activeCam);
      const x = (p.x * 0.5 + 0.5) * S, y = (0.5 - p.y * 0.5) * S;
      ctx.save();
      ctx.strokeStyle = '#ffb454'; ctx.lineWidth = 2.5;
      ctx.beginPath(); ctx.arc(x, y, 7, 0, Math.PI * 2); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(x - 12, y); ctx.lineTo(x + 12, y); ctx.moveTo(x, y - 12); ctx.lineTo(x, y + 12); ctx.stroke();
      ctx.fillStyle = '#ffe1b5'; ctx.font = 'bold 13px monospace';
      ctx.fillText('TCP', x + 10, y - 10);
      ctx.restore();
    }
  }

  function renderSafety(data) {
    if (data.unified || !data.safety) {
      $('safetyHeat').innerHTML = '<div class="log-empty">统一 VLA：不输出安全矩阵</div>';
      $('actMeans').innerHTML = '';
      const gateElU = $('gateBox');
      gateElU.className = 'gate-box call';
      gateElU.innerHTML = '<div class="g-title">统一 VLA · 单模型直接输出动作与双框</div>输入：画面 + 指令 + 机械臂状态/历史；输出：动作块 + bbox_grasp / bbox_place。';
      if (data.bbox_grasp || data.bbox_place) {
        const f = (b) => b ? `[${b.map((v) => v.toFixed(3)).join(', ')}]` : '-';
        $('bboxText').textContent = data.two_box
          ? `抓取 ${f(data.bbox_grasp)} · 放置 ${f(data.bbox_place)} (two-box)`
          : `抓取 ${f(data.bbox)}`;
      } else if (data.bbox) {
        $('bboxText').textContent = `[${data.bbox.map((v) => v.toFixed(3)).join(', ')}]`;
      }
      const dp = Number(data.done_prob) || 0;
      $('doneText').textContent = `${(dp * 100).toFixed(1)}%`;
      $('doneBar').style.width = `${clamp(dp * 100, 0, 100)}%`;
      return;
    }
    const mat = data.safety;
    const means = data.act_means;
    let html = '<div class="sh-head"></div>' + ACTUATOR_SHORT.map((n, j) => `<div class="sh-head" title="${ACTUATORS[j]}">${n}</div>`).join('');
    for (let k = 0; k < 12; k++) {
      const dt = ((k + 1) * 0.25).toFixed(2);
      html += `<div class="sh-rowlab">+${dt}s</div>`;
      for (let j = 0; j < 5; j++) {
        const v = mat[k][j];
        html += `<div class="sh-cell" style="background:${safetyColor(v)}" title="未来 +${dt}s · ${ACTUATORS[j]} · S=${v.toFixed(4)}">${v.toFixed(2)}</div>`;
      }
    }
    html += `<div class="sh-rowlab" style="color:#c2d6e8">列均值</div>`;
    for (let j = 0; j < 5; j++) {
      const low = means[j] < data.gate_threshold;
      html += `<div class="sh-cell mean-row ${low ? 'low' : ''}" title="${ACTUATORS[j]} 未来12步均值=${means[j].toFixed(4)}">${means[j].toFixed(3)}</div>`;
    }
    $('safetyHeat').innerHTML = html;

    $('actMeans').innerHTML = means.map((m, j) => `<div class="act-mean ${m < data.gate_threshold ? 'low' : ''}">
      <span>${ACTUATOR_SHORT[j]}</span><b>${m.toFixed(3)}</b></div>`).join('');

    const gateEl = $('gateBox');
    const lowTxt = data.low_actuators.map((j) => `${ACTUATOR_SHORT[j]}=${means[j].toFixed(3)}`).join('、');
    if (data.gate_called) {
      gateEl.className = 'gate-box call';
      gateEl.innerHTML = `<div class="g-title">GATE · 调用模型 2（${lowTxt} &lt; ${data.gate_threshold}）</div>
        执行器列均值：[${means.map((m) => m.toFixed(3)).join(', ')}]；有执行器均值低于 ${data.gate_threshold} → 调用模型 2 输出动作块，并写入动作历史槽位。`;
    } else {
      gateEl.className = 'gate-box hold';
      gateEl.innerHTML = `<div class="g-title">GATE · 不调用模型 2（全部执行器均值 ≥ ${data.gate_threshold}）</div>
        执行器列均值：[${means.map((m) => m.toFixed(3)).join(', ')}]；保持并延续上一动作继续运动；动作历史槽位记全 0 默认动作（不跳过）。`;
    }
    if (data.bbox_grasp || data.bbox_place) {
      const f = (b) => b ? `[${b.map((v) => v.toFixed(3)).join(', ')}]` : '-';
      $('bboxText').textContent = data.two_box
        ? `抓取 ${f(data.bbox_grasp)} · 放置 ${f(data.bbox_place)} (two-box)`
        : `A抓取 ${f(data.bbox_grasp)} · B放置 ${f(data.bbox_place)} · active=${data.phase}`;
    } else {
      $('bboxText').textContent = `[${data.bbox.map((v) => v.toFixed(3)).join(', ')}]`;
    }
    $('doneText').textContent = `${(data.done_prob * 100).toFixed(1)}%`;
    $('doneBar').style.width = `${clamp(data.done_prob * 100, 0, 100)}%`;
  }

  function fmtAction(a) {
    return `Δq=[${a.dq.map((v) => v.toFixed(3)).join(', ')}] mode=${MODE_NAMES[a.mode_idx]} Δgap=${a.dgap.toFixed(4)} F=${a.f_target.toFixed(2)}N`;
  }

  function renderAction(data) {
    const box = $('actionBox');
    if (data.action) {
      box.className = 'action-box call';
      const a = data.action;
      box.textContent =
        `Δq1..Δq4 (rad/0.25s): [${a.dq.map((v) => v.toFixed(4)).join(', ')}]\n` +
        `gripper mode: ${MODE_NAMES[a.mode_idx]}  (probs: ${a.mode_probs.map((v) => v.toFixed(3)).join(' / ')})\n` +
        `Δgap: ${a.dgap.toFixed(5)} m   F_target: ${a.f_target.toFixed(3)} N`;
      $('modeProbs').innerHTML = ['open', 'close', 'force'].map((n, i) => `<div class="mode-chip ${i === a.mode_idx ? 'active' : ''}">${n}<b>${(a.mode_probs[i] * 100).toFixed(1)}%</b></div>`).join('');
      let tbl = '<table class="chunk-table"><thead><tr><th>+s</th><th>Δq1</th><th>Δq2</th><th>Δq3</th><th>Δq4</th><th>mode</th><th>Δgap</th><th>F</th></tr></thead><tbody>';
      data.chunk.forEach((row, k) => {
        tbl += `<tr><td>+${((k + 1) * 0.25).toFixed(2)}</td>` +
          row.dq.map((v) => `<td>${v.toFixed(3)}</td>`).join('') +
          `<td>${MODE_NAMES[row.mode_idx]}</td><td>${row.dgap.toFixed(4)}</td><td>${row.f_target.toFixed(2)}</td></tr>`;
      });
      tbl += '</tbody></table>';
      $('chunkTable').innerHTML = tbl;
    } else {
      box.className = 'action-box';
      box.textContent = '未调用模型 2：保持并延续上一动作继续运动；本步动作历史槽位 = 全 0 默认动作。';
      $('modeProbs').innerHTML = '<div class="mode-chip">open<b>-</b></div><div class="mode-chip">close<b>-</b></div><div class="mode-chip">force<b>-</b></div>';
      $('chunkTable').innerHTML = '<div class="log-empty">本步未调用模型 2</div>';
    }
  }

  function log(text, cls) {
    const box = $('logList');
    const item = document.createElement('div');
    item.className = 'log-item ' + (cls || '');
    item.textContent = text;
    box.insertBefore(item, box.firstChild);
    while (box.children.length > 80) box.removeChild(box.lastChild);
  }

  function updateKPIs() {
    $('kpiStep').textContent = `${stepIndex} / ${currentMaxSteps()}`;
    $('kpiTime').textContent = `${simTime.toFixed(2)} s`;
    $('kpiTask').textContent = currentInstruction ? `${currentInstruction.task} · ${currentInstruction.object}` : '-';
    $('kpiPhase').textContent = lastPhaseKey || '-';
    if (lastBackend) {
      const d = lastBackend;
      const gateEl = $('kpiGate');
      if (d.unified) {
        gateEl.textContent = '统一 VLA · 直接输出动作';
        gateEl.className = 'ok';
      } else {
        gateEl.textContent = d.gate_called ? '调用模型 2' : '不调用 · 保持';
        gateEl.className = d.gate_called ? 'warn' : 'ok';
      }
      $('kpiDone').textContent = d.done_prob.toFixed(4);
      $('kpiInfer').textContent = `${d.infer_ms.toFixed(0)} ms`;
    }
    const resEl = $('kpiResult');
    if (currentResult) {
      resEl.textContent = currentResult.success ? '成功' : (currentResult.running ? '运行中' : '失败');
      resEl.className = currentResult.success ? 'ok' : (currentResult.running ? '' : 'fail');
    } else {
      resEl.textContent = finished ? '-' : '未开始';
      resEl.className = '';
    }
    if (sim && sim.body) {
      const b = sim.body;
      $('kpiObj').textContent = `[${b.pos.map((v) => v.toFixed(3)).join(', ')}]`;
      $('kpiTool').textContent = `[${sim.toolPos.map((v) => v.toFixed(3)).join(', ')}]`;
      $('kpiGrip').textContent = `gap=${(sim.gap * 1000).toFixed(1)}mm · F=${sim.forceAvg.toFixed(2)}N (${sim.gripMode})`;
    } else {
      $('kpiObj').textContent = '-'; $('kpiTool').textContent = '-'; $('kpiGrip').textContent = '-';
    }
    const obsEl = $('kpiObs');
    if (obsEl) {
      if (!customObstacle.enabled) {
        obsEl.textContent = '未启用';
        obsEl.className = '';
      } else {
        const mc = Number.isFinite(customObstacleStats.minClearance) ? customObstacleStats.minClearance.toFixed(3) : '-';
        obsEl.textContent = `碰撞步=${customObstacleStats.hitSteps} · 最小净空=${mc}m`;
        obsEl.className = customObstacleStats.hitSteps > 0 ? 'warn' : 'ok';
      }
    }
    updateCamTag();
  }

  function updateManualControls() {
    const supportsLayout = !!(currentVersionInfo && currentVersionInfo.supports_manual_layout);
    const supportsInit = !!(currentVersionInfo && currentVersionInfo.supports_initial_state);
    const panel = $('layoutPanel');
    if (panel) panel.style.display = supportsLayout ? '' : 'none';
    const initPanel = $('initStatePanel');
    if (initPanel) initPanel.style.display = supportsInit ? '' : 'none';
    const rand = $('randomChk') && $('randomChk').checked;
    for (const id of ['manualObjX', 'manualObjZ', 'manualPlaceX', 'manualPlaceZ']) {
      const el = $(id);
      if (el) el.disabled = !supportsLayout || rand || running;
    }
    if ($('btnApplyLayout')) $('btnApplyLayout').disabled = !supportsLayout || running;
    if ($('btnRandomV2')) $('btnRandomV2').disabled = !supportsLayout || running;
    for (const id of ['customObstacleChk', 'customObsX', 'customObsZ', 'customObsW', 'customObsD', 'customObsH']) {
      const el = $(id);
      if (el) el.disabled = !supportsLayout || running;
    }
    if ($('btnApplyObstacle')) $('btnApplyObstacle').disabled = !supportsLayout || running;
    if ($('btnBlockPreset')) $('btnBlockPreset').disabled = !supportsLayout || running;
    const randInit = $('randomInitChk') && $('randomInitChk').checked;
    for (const id of ['manualInitX', 'manualInitY', 'manualInitZ']) {
      const el = $(id);
      if (el) el.disabled = !supportsInit || randInit || running;
    }
    if ($('initPartitionSel')) $('initPartitionSel').disabled = !supportsInit || running;
    if ($('randomInitChk')) $('randomInitChk').disabled = !supportsInit || running;
    if ($('btnApplyInit')) $('btnApplyInit').disabled = !supportsInit || running;
    if ($('btnRandomInit')) $('btnRandomInit').disabled = !supportsInit || running;
  }

  function updateButtons() {
    const btn = $('btnStart');
    btn.textContent = running ? '⏸ 暂停' : '▶ 开始测试';
    btn.classList.toggle('running', running);
    $('btnStep').disabled = running || busy || finished;
    $('instrSel').disabled = running;
    if ($('versionSel')) $('versionSel').disabled = running;
    $('btnReset').disabled = false;
    if ($('btnRetryFail')) {
      $('btnRetryFail').disabled = !(finished && currentResult && !currentResult.success) || running || busy;
    }
    updateManualControls();
  }

  // ============================================================
  // 4. 重置 / 单步 / 自动运行
  // ============================================================
  function stopAuto() {
    running = false;
    updateButtons();
  }

  function clearPanels() {
    lastBackend = null;
    lastPhaseKey = '-';
    $('safetyHeat').innerHTML = '';
    $('actMeans').innerHTML = '';
    const gb = $('gateBox'); gb.className = 'gate-box terminal'; gb.textContent = '等待运行…';
    $('bboxText').textContent = '-';
    $('doneText').textContent = '-';
    $('doneBar').style.width = '0%';
    const ab = $('actionBox'); ab.className = 'action-box'; ab.textContent = '尚未调用模型 2';
    $('modeProbs').innerHTML = '-';
    $('chunkTable').innerHTML = '';
    $('logList').innerHTML = '<div class="log-empty">尚无执行记录</div>';
    $('inferBadge').textContent = '推理: -';
    const ov = $('overlayCanvas').getContext('2d');
    ov.clearRect(0, 0, ov.canvas.width, ov.canvas.height);
  }

  function setManualInput(id, val) {
    const el = $(id);
    if (el) el.value = (+val).toFixed(3);
  }

  function readV2ManualPositions(ins) {
    const R = (currentVersionInfo && currentVersionInfo.layout_ranges) || V2_SCENE_RANGES;
    const freeLayout = !!(currentVersionInfo && currentVersionInfo.free_layout);
    const tx0 = parseFloat($('manualObjX').value);
    const tz0 = parseFloat($('manualObjZ').value);
    let tx = isFinite(tx0) ? tx0 : 0.03;
    let tz = isFinite(tz0) ? tz0 : 0.0;
    tx = clamp(tx, R.target_x[0], R.target_x[1]);
    tz = clamp(tz, R.target_z[0], R.target_z[1]);
    let px0 = parseFloat($('manualPlaceX').value);
    let pz0 = parseFloat($('manualPlaceZ').value);
    let px = isFinite(px0) ? px0 : 0.03;
    let pz = isFinite(pz0) ? pz0 : 0.20;
    px = clamp(px, R.place_x[0], R.place_x[1]);
    if (freeLayout) {
      const R5 = _getV5Ranges();
      const t = _v5ClampReachable(tx, tz, R5);
      let p = _v5ClampReachable(px, pz, R5);
      const md = R5.place_min_dist || 0.10;
      let d = Math.hypot(p.x - t.x, p.z - t.z);
      if (d < md) {
        let ux = p.x - t.x, uz = p.z - t.z;
        if (d < 1e-3) {
          ux = t.x >= 0 ? -1 : 1; uz = 0; d = 1;
        }
        const nx = t.x + (ux / Math.max(d, 1e-6)) * md;
        const nz = t.z + (uz / Math.max(d, 1e-6)) * md;
        p = _v5ClampReachable(nx, nz, R5);
      }
      tx = t.x; tz = t.z; px = p.x; pz = p.z;
    } else {
      px = clamp(px, R.place_x[0], R.place_x[1]);
      pz = clamp(pz, R.place_z[0], R.place_z[1]);
      if (ins.task === 'move') {
        px = clamp(px, tx - 0.015, tx + 0.015);
        px = clamp(px, R.place_x[0], R.place_x[1]);
      }
      if (pz < tz + 0.10) pz = tz + 0.10;
      pz = clamp(pz, R.place_z[0], R.place_z[1]);
    }
    // 回写实际生效的位置，便于用户看到边界钳制结果
    setManualInput('manualObjX', tx); setManualInput('manualObjZ', tz);
    setManualInput('manualPlaceX', px); setManualInput('manualPlaceZ', pz);
    return {
      target: { x: +tx.toFixed(4), z: +tz.toFixed(4) },
      place: { x: +px.toFixed(4), z: +pz.toFixed(4) },
    };
  }

  function resetTest() {
    stopAuto();
    busy = false;
    finished = false;
    const insId = Number($('instrSel').value);
    const ins = INSTRUCTIONS.find((x) => x.id === insId) || INSTRUCTIONS[0];
    currentInstruction = ins;
    const typeDef = TARGET_TYPES.find((t) => t.id === ins.target_id) || TARGET_TYPES[0];
    currentTarget = typeDef;

    const supportsLayout = !!(currentVersionInfo && currentVersionInfo.supports_manual_layout);
    const isV3 = !!(currentVersionInfo && currentVersionInfo.supports_initial_state);
    const freeLayout = !!(currentVersionInfo && currentVersionInfo.free_layout);
    const R = (currentVersionInfo && currentVersionInfo.layout_ranges) || V2_SCENE_RANGES;
    const layoutSampler = freeLayout ? sampleV5SceneLayout : sampleV2SceneLayout;
    let pos, place, forceTarget, layout = null;

    if (supportsLayout) {
      if ($('randomChk').checked) {
        layout = layoutSampler(null, null, ins.task);
        pos = layout.target; place = layout.place;
        setManualInput('manualObjX', pos.x); setManualInput('manualObjZ', pos.z);
        setManualInput('manualPlaceX', place.x); setManualInput('manualPlaceZ', place.z);
      } else {
        const mp = readV2ManualPositions(ins);
        pos = mp.target; place = mp.place;
        layout = layoutSampler(pos, place, ins.task);
      }
      applyV2SceneLayout(layout);
      configureScene(typeDef);
      const fr = R.force_target || V2_SCENE_RANGES.force_target;
      forceTarget = +(fr[0] + Math.random() * (fr[1] - fr[0])).toFixed(3);
    } else {
      applyV1SceneLayout();
      configureScene(typeDef);
      pos = { x: A.pick.x, z: A.pick.z };
      if ($('randomChk').checked) {
        pos = { x: +(0.005 + Math.random() * 0.05).toFixed(4), z: +(-0.03 + Math.random() * 0.06).toFixed(4) };
      }
      place = { x: A.place.x, z: A.place.z };
      forceTarget = 8.0;
    }
    // 应用自定义路径阻挡障碍物（如启用），并清零碰撞评估统计
    applyCustomObstacleFromUI();
    resetCustomObstacleStats();

    sim = new Robot.Simulator({
      objectType: typeDef.physics,
      forceTarget,
      task: ins.task,
      objectPos: pos,
      place,
      seed: 123456 + Math.floor(Math.random() * 100000),
      manual: true,
    });
    sim.reset(typeDef.physics);
    let initStateApplied = null;
    if (isV3) {
      const meta = getInitialStateMeta();
      if (meta) {
        const partRaw = $('initPartitionSel') ? $('initPartitionSel').value : '';
        const forcedId = partRaw === '' ? null : Number(partRaw);
        const randomInit = !$('randomInitChk') || $('randomInitChk').checked;
        initStateApplied = randomInit
          ? sampleV3InitState(forcedId)
          : readV3InitStateFromInputs(meta, forcedId);
        if (initStateApplied) {
          setManualInput('manualInitX', initStateApplied.x);
          setManualInput('manualInitY', initStateApplied.y);
          setManualInput('manualInitZ', initStateApplied.z);
          applyV3InitStateToSim(sim, initStateApplied);
          updateInitPreview(meta, initStateApplied);
        }
      }
    }
    frameBuf = [];
    frameBufCam1 = [];
    stateHistBuf = [];
    actionSlots = [];
    activeChunk = null;
    chunkCursor = 0;
    lastAction = null;
    stepIndex = 0;
    simTime = 0;
    successHold = 0;
    doneGraceSteps = 0;
    tConfirm = null;
    lastBackend = null;
    lastPhaseKey = 'OPEN';
    currentResult = null;
    resetPhaseTracker();
    resetModelPhase();
    clearPanels();

    // 初始静止画面（pre-roll 11 帧相同；模型输入始终取固定相机 128×128，v4 同时取 cam0+cam1）
    const pngs = renderFixedFramePng();
    frameBuf = new Array(11).fill(pngs.png0);
    frameBufCam1 = new Array(11).fill(pngs.png1);
    const preState = extractState(null, true);
    stateHistBuf = Array.from({ length: 11 }, () => preState.slice());
    updateKPIs();
    updateButtons();
    const vlab = currentVersionInfo ? currentVersionInfo.short_label : currentVersion;
    const initMsg = initStateApplied
      ? ` · 初始状态 S${initStateApplied.state_id} 工具(${initStateApplied.x.toFixed(3)}, ${initStateApplied.y.toFixed(3)}, ${initStateApplied.z.toFixed(3)}) q_init=[${initStateApplied.q_init.map((v) => v.toFixed(3)).join(', ')}]`
      : '';
    const obsMsg = customObstacle.enabled
      ? ` · 自定义障碍 中心(${customObstacle.x.toFixed(3)}, ${customObstacle.z.toFixed(3)}) 尺寸(${customObstacle.w.toFixed(3)}×${customObstacle.d.toFixed(3)}×${customObstacle.h.toFixed(3)})`
      : '';
    log(`重置：[${vlab}] ${ins.text} · 目标(${pos.x.toFixed(3)}, ${pos.z.toFixed(3)}) · 放置区(${place.x.toFixed(3)}, ${place.z.toFixed(3)}) · F=${forceTarget.toFixed(2)}N${initMsg}${obsMsg}`, 'ok');
  }

  // 失败后重新执行：只把“当前失败时的物理状态”当作新的初始状态；
  // 其余与一次全新开始完全一致（阶段/模型1A、phaseTracker、动作历史、视频/状态窗口、
  // 模型2动作块、步数、仿真时间、结果面板全部清零重建）。
  function retryFromFailedState() {
    if (!sim || !finished || !currentResult || currentResult.success) return;
    finished = false;
    running = false;
    busy = false;
    // 与 resetTest() 相同的“新回合”状态清零（但保留 sim 的机械臂/物体/夹爪/布局状态）
    frameBuf = [];
    frameBufCam1 = [];
    stateHistBuf = [];
    actionSlots = [];
    activeChunk = null;
    chunkCursor = 0;
    lastAction = null;
    stepIndex = 0;
    simTime = 0;
    successHold = 0;
    doneGraceSteps = 0;
    tConfirm = null;
    lastBackend = null;
    lastPhaseKey = 'OPEN';
    currentResult = null;
    resetPhaseTracker();
    resetModelPhase();
    clearPanels();

    // 用当前物理状态渲染 11 帧 pre-roll 与 11 帧初始状态，作为新的起点
    const pngs = renderFixedFramePng();
    frameBuf = new Array(11).fill(pngs.png0);
    frameBufCam1 = new Array(11).fill(pngs.png1);
    const preState = extractState(null, true);
    stateHistBuf = Array.from({ length: 11 }, () => preState.slice());

    log('失败后重新执行：仅以当前机械臂/物体/夹爪状态作为初始状态，其余状态全部按全新开始清零（Model1A 抓取阶段、phase=OPEN、动作历史/视频窗口/状态窗口/模型2动作块/步数/时间）', 'call');
    updateKPIs();
    updateButtons();
    sceneRender();
    drawOverlay(null);
    if (!running && !finished) {
      running = true;
      updateButtons();
      autoLoop();
    }
  }

  function consumeChunkOrHold() {
    if (activeChunk && chunkCursor < activeChunk.length) {
      const a = activeChunk[chunkCursor++];
      const next = (chunkCursor < activeChunk.length) ? activeChunk[chunkCursor] : null;
      sim.applyManualAction(a, CFG.DECISION_DT, next);
      return a;
    }
    sim.applyManualHold(CFG.DECISION_DT);
    return null;
  }

  function finishEpisode(reason, settle) {
    // 模型 1 判定完成时，若物理判据尚未确认（例如夹爪仍在张开释放、物体仍在微动），
    // 继续按当前动作块收尾最多 0.5s 后再判定任务成功/失败
    if (settle) {
      for (let d = 0; d < 2; d++) {
        consumeChunkOrHold();
        for (let s = 0; s < CFG.STEPS_PER_DECISION; s++) {
          sim.step(CFG.DT_PHYS);
          simTime += CFG.DT_PHYS;
          monitorCustomObstacle();
          if (checkSuccessNow()) {
            successHold += CFG.DT_PHYS;
            if (successHold >= 0.30 && tConfirm === null) tConfirm = simTime;
          } else {
            successHold = 0;
          }
        }
      }
      log(`完成判定后收尾 0.5s：释放/稳定确认=${checkSuccessNow() ? '通过' : '未通过'}`, 'hold');
    }
    finished = true;
    running = false;
    busy = false;
    const success = (tConfirm !== null) || checkSuccessNow();
    currentResult = {
      success,
      reason,
      steps: stepIndex,
      time: +simTime.toFixed(2),
      t_confirm: tConfirm != null ? +tConfirm.toFixed(2) : null,
      done_prob: lastBackend ? lastBackend.done_prob : null,
      obj_pos: sim.body ? sim.body.pos.map((v) => +v.toFixed(3)) : null,
    };
    const sd = checkSuccessDetails();
    const obsTxt = customObstacle.enabled
      ? ` · 自定义障碍碰撞步=${customObstacleStats.hitSteps} 最小净空=${Number.isFinite(customObstacleStats.minClearance) ? customObstacleStats.minClearance.toFixed(3) : '-'}m`
      : '';
    log(`结束（${reason}）：${success ? '任务成功' : '任务失败'} · steps=${stepIndex} time=${simTime.toFixed(2)}s` +
      ` obj=[${currentResult.obj_pos ? currentResult.obj_pos.join(', ') : '-'}]` +
      ` · 判据: inZone=${sd.inZone} onTable=${sd.onTable} released=${sd.released} speed=${sd.speed} dist=${sd.dist}` +
      ` gap=${sd.gap_mm}/${sd.need_gap_mm}mm${obsTxt}`, success ? 'ok' : 'fail');
    updateKPIs();
    updateButtons();
    sceneRender();
    drawOverlay(lastBackend);
  }

  async function runDecision() {
    if (busy || finished || !sim) return;
    if (!window.fetch) { log('浏览器不支持 fetch', 'fail'); return; }
    busy = true;
    updateButtons();
    // 无论当前显示固定相机还是 3D 视角，模型输入都先渲染固定相机 128×128 并截图
    // v4：同时渲染 cam0 与 cam1 两路固定相机帧
    const pngs = renderFixedFramePng();
    frameBuf.push(pngs.png0);
    if (frameBuf.length > 12) frameBuf.shift();
    if (currentNumViews() > 1) {
      frameBufCam1.push(pngs.png1);
      if (frameBufCam1.length > 12) frameBufCam1.shift();
    }

    const phaseKey = estimatePhase();
    lastPhaseKey = phaseKey;
    const phaseSplit = isPhaseSplitVersion();
    const phaseAtRequest = phaseSplit ? modelPhase : null;
    const stateCur = extractState(phaseKey, false);
    stateHistBuf.push(stateCur);
    if (stateHistBuf.length > 12) stateHistBuf.shift();

    const histLen = currentHistoryLMax();
    const hist = Array.from({ length: histLen }, () => new Array(9).fill(0));
    const hmask = new Array(histLen).fill(0);
    const len = Math.min(actionSlots.length, histLen);
    for (let i = 0; i < len; i++) {
      hist[i] = actionSlots[actionSlots.length - len + i].slice();
      hmask[i] = 1;
    }

    // 动作块是否耗尽：若门控保持但当前 12 步动作块已执行完，需要强制模型 2 重新规划下一段 3s 动作块
    const chunkExhausted = !activeChunk || chunkCursor >= activeChunk.length;
    let data;
    try {
      const resp = await fetch('/api/step', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          version: currentVersion,
          phase: phaseAtRequest || undefined,
          instruction_id: currentInstruction.id,
          frames: frameBuf,
          frames_cam1: currentNumViews() > 1 ? frameBufCam1 : undefined,
          ...(noActionHistVersion() ? {} : { action_hist: hist, hist_mask: hmask }),
          state_hist: stateHistBuf,
          force_model2: chunkExhausted,
        }),
      });
      data = await resp.json();
      if (!data || !data.ok) throw new Error(data && data.error ? data.error : 'backend error');
    } catch (err) {
      log('推理请求失败: ' + err.message + '（请确认已启动 server/infer_server.py）', 'fail');
      busy = false;
      running = false;
      updateButtons();
      return;
    }
    lastBackend = data;
    $('inferBadge').textContent = `推理: ${data.infer_ms.toFixed(0)} ms`;
    renderSafety(data);
    renderAction(data);

    // 门控动作：
    //   调用模型2 → 用新输出的 action_chunk 替换当前动作块，并执行第 1 步；
    //   不调用   → 继续执行当前动作块中的下一步（延续已规划动作）；动作块耗尽则静止。
    //   按规范，未调用模型2 的决策步在模型1动作历史槽位里记全 0 默认动作。
    let execAction = null;
    let slot;
    let gateDesc;
    if (data.action && data.chunk && (data.gate_called || data.model2_called || data.unified)) {
      const maxExec = currentExecSteps();
      activeChunk = data.chunk.slice(0, Math.min(maxExec, data.chunk.length));
      chunkCursor = 0;
      execAction = activeChunk[chunkCursor++];
      // 动作历史语义：门控调用模型 2 / 统一 VLA 直接输出动作时写入动作槽位
      slot = (data.gate_called || data.unified) ? data.action_slot.slice() : new Array(9).fill(0);
      lastAction = execAction;
      gateDesc = data.unified
        ? '统一VLA → 执行新动作块第1步'
        : (data.gate_called
          ? '调用模型2 → 执行新动作块第1步'
          : '门控保持(安全) → 动作块耗尽·重规划模型2第1步');
    } else {
      slot = new Array(9).fill(0);
      if (activeChunk && chunkCursor < activeChunk.length) {
        execAction = activeChunk[chunkCursor++];
        gateDesc = `保持 → 延续动作块第${chunkCursor}/${activeChunk.length}步`;
      } else {
        execAction = null;
        gateDesc = '保持 → 无可用动作块·静止';
      }
    }
    if (execAction) {
      const nextAct = (activeChunk && chunkCursor < activeChunk.length) ? activeChunk[chunkCursor] : null;
      sim.applyManualAction(execAction, CFG.DECISION_DT, nextAct);
    } else {
      sim.applyManualHold(CFG.DECISION_DT);
    }

    // 0.25s 物理仿真（240Hz × 60）
    for (let s = 0; s < CFG.STEPS_PER_DECISION; s++) {
      sim.step(CFG.DT_PHYS);
      simTime += CFG.DT_PHYS;
      monitorCustomObstacle();
      if (checkSuccessNow()) {
        successHold += CFG.DT_PHYS;
        if (successHold >= 0.30 && tConfirm === null) tConfirm = simTime;
      } else {
        successHold = 0;
      }
    }
    actionSlots.push(slot);
    stepIndex++;
    advancePhaseTracker();

    // v9 阶段拆分：抓取阶段完成 → 切换到 Model1B（搬运放置阶段），切换后锁定
    if (phaseSplit && modelPhase === 'grasp') {
      const sw = (currentVersionInfo && currentVersionInfo.phase_switch) || {};
      const th = Number(sw.grasp_done_threshold) || CFG.DONE_THRESHOLD;
      const need = Math.max(1, Number(sw.consecutive_steps) || 2);
      phaseSplitDoneStreak = (data.done_prob >= th) ? (phaseSplitDoneStreak + 1) : 0;
      const phys = physicalGraspSecured();
      const switchNow = phaseSplitDoneStreak >= need || (phys && data.done_prob >= Math.max(0.35, th * 0.7));
      if (switchNow) {
        modelPhase = 'place';
        phaseSplitDoneStreak = 0;
        activeChunk = null;
        chunkCursor = 0;
        log(`阶段切换 Model1A(抓取) → Model1B(搬运放置) · done_prob=${data.done_prob.toFixed(3)} · phys=${phys ? 1 : 0}`, 'call');
      }
    }

    const meanTxt = data.act_means ? ` mean=[${data.act_means.map((v) => v.toFixed(3)).join(',')}]` : '';
    log(
      `step ${String(stepIndex).padStart(2)} t=${simTime.toFixed(2)}s m1=${phaseSplit ? (phaseAtRequest === 'grasp' ? 'A·抓取' : 'B·搬运') : (data.unified ? 'VLA' : 'M1')} phase=${phaseKey} ` +
      `gate=${gateDesc}${meanTxt} ` +
      `done_p=${data.done_prob.toFixed(3)} ` +
      (execAction ? `act=${fmtAction(execAction)}` : 'act=hold'),
      (data.gate_called || data.unified) ? 'call' : 'hold'
    );

    sceneRender();
    drawOverlay(data);
    updateKPIs();

    const wasGraspPhase = phaseSplit && phaseAtRequest === 'grasp';
    const rawDone = (!wasGraspPhase) && data.done_prob >= CFG.DONE_THRESHOLD;
    let doneByModel = rawDone;
    const doneBySuccess = tConfirm !== null;
    // 模型1提前判完成但物体仍被夹在空中 / 已在放置区但夹爪未释放时，最多宽限 20 个决策步
    // 让策略继续完成放置与释放（避免“已在区内但 released=false”或空中被误判失败）。
    if (rawDone && !doneBySuccess) {
      const sdNow = checkSuccessDetails();
      const needsRelease = sdNow.inZone && sdNow.onTable && !sdNow.released;
      const heldInAir = !sdNow.onTable && !sdNow.released;
      if ((needsRelease || heldInAir) && doneGraceSteps < 20) {
        doneGraceSteps++;
        doneByModel = false;
      }
    } else if (!rawDone) {
      doneGraceSteps = 0;
    }
    busy = false;
    if (doneByModel || doneBySuccess) {
      finishEpisode(doneByModel ? '模型1判定完成(done_prob≥0.5)' : '物理成功判据确认(稳定0.3s)', doneByModel && tConfirm === null);
      return;
    }
    if (stepIndex >= currentMaxSteps()) {
      finishEpisode('达到最大决策步数', false);
      return;
    }
    updateButtons();
  }

  async function autoLoop() {
    while (running && !finished) {
      await runDecision();
      if (!running || finished) break;
      const delay = Number($('speedSel').value);
      if (delay > 0) await new Promise((r) => setTimeout(r, delay));
    }
    running = false;
    updateButtons();
  }

  async function toggleStart() {
    if (!sim) return;
    if (finished) resetTest();
    if (running) {
      running = false;
      updateButtons();
      return;
    }
    running = true;
    updateButtons();
    await autoLoop();
  }

  // ============================================================
  // 5. 初始化：拉取后端信息
  // ============================================================
  function shortCkptPath(p) {
    const parts = String(p || '').replace(/\\/g, '/').split('/').filter(Boolean);
    return parts.slice(-4).join('/');
  }

  function updateModelInfo(info) {
    const m1m = info.model1_metrics || {};
    const m2m = info.model2_metrics || {};
    $('modelInfo').innerHTML =
      `<div><b>当前版本</b> ${info.label}<br><span style="color:#8fa4bb;font-size:9.5px">数据：${info.dataset_dir}${(Number(info.num_views) || 1) > 1 ? ' · 双固定相机输入（cam0+cam1，单 box=cam0）' : ' · 单固定相机输入（cam0）'}${info.camera_tracking && info.camera_tracking.enabled ? ' · 高位中央固定高度相机（绕竖直轴随底座偏航同步）' : ''} · 输入 ${(Number(info.input_size) || 128)}×${(Number(info.input_size) || 128)}${info.l_max ? ' · L_MAX=' + info.l_max : ''}${info.supports_manual_layout ? ' · 支持手动场景布局' : ' · 固定桌面布局'}${info.supports_initial_state ? ' · 支持设置机械臂初始状态 S0–S9' : ''}${info.rolling_horizon ? ` · 滚动时域: 预测${info.action_horizon || 12}步/执行${info.exec_horizon || 12}步` : ''}</span></div>` +
      `<div style="margin-top:6px"><b>Model 1</b> SafetyWorldModel · ${shortCkptPath(info.model1_checkpoint)}<br>` +
      `safety_mae=${fmtNum(m1m.safety_mae, 4)} · gate_f1=${fmtNum(m1m.gate_f1, 3)} · false_safe=${fmtNum(m1m.false_safe_rate, 3)} · bbox_mIoU=${fmtNum(m1m.bbox_miou, 3)}</div>` +
      `<div style="margin-top:6px"><b>Model 2</b> ActionChunkPolicy · ${shortCkptPath(info.model2_checkpoint)}<br>` +
      `dq_mae=${fmtNum(m2m.dq_mae_rad, 5)} rad · mode_acc=${fmtNum(m2m.mode_acc, 4)} · force_mae=${fmtNum(m2m.force_mae_N, 3)} N</div>`;
  }

  function updateInstrPreview() {
    const ins = INSTRUCTIONS.find((x) => x.id === Number($('instrSel').value));
    if (ins) $('instrPreview').textContent = `#${ins.id} · ${ins.task.toUpperCase()} · ${ins.text}`;
  }

  function populateInstrOptions(preferId) {
    const sel = $('instrSel');
    const prev = preferId != null ? String(preferId) : sel.value;
    sel.innerHTML = INSTRUCTIONS.map((ins) =>
      `<option value="${ins.id}">#${String(ins.id).padStart(2, '0')} · ${ins.task} · ${ins.object}</option>`).join('');
    if (prev != null && Array.from(sel.options).some((o) => o.value === String(prev))) sel.value = String(prev);
    else if (Array.from(sel.options).some((o) => o.value === '1')) sel.value = '1';
    else if (sel.options.length) sel.value = sel.options[0].value;
    updateInstrPreview();
  }

  function populateInitPartitionOptions(info) {
    const sel = $('initPartitionSel');
    if (!sel) return;
    const imeta = info && info.initial_state;
    if (!imeta || !imeta.partitions || !imeta.partitions.length) {
      sel.innerHTML = '<option value="">-</option>';
      return;
    }
    const prev = sel.value;
    const parts = imeta.partitions.slice().sort((a, b) => a.state_id - b.state_id);
    let html = '<option value="">随机分区（S0–S9）</option>';
    for (const p of parts) {
      const b = p.bounds || {};
      const xs = b.x || [], ys = b.y || [];
      const xTxt = xs.length ? `x[${xs.map((v) => v.toFixed(3)).join(', ')}]` : '';
      const yTxt = ys.length ? `y[${ys.map((v) => v.toFixed(3)).join(', ')}]` : '';
      html += `<option value="${p.state_id}">S${p.state_id} · ${xTxt} ${yTxt}</option>`;
    }
    sel.innerHTML = html;
    if (prev && Array.from(sel.options).some((o) => o.value === prev)) sel.value = prev;
    else sel.value = '';
  }
  function setActiveVersion(versionId, opts) {
    opts = opts || {};
    const info = VERSION_MAP[versionId] || VERSION_LIST[0];
    if (!info) return;
    currentVersion = info.id;
    currentVersionInfo = info;
    if (info.instructions && info.instructions.length) INSTRUCTIONS = info.instructions;
    if (info.target_types && info.target_types.length) TARGET_TYPES = info.target_types;
    if ($('versionSel')) $('versionSel').value = info.id;
    if ($('versionPreview')) {
      $('versionPreview').textContent = `${info.label} · ${info.description}`;
    }
    const R = info.layout_ranges || V2_SCENE_RANGES;
    const setRange = (id, range) => {
      const el = $(id);
      if (!el) return;
      el.min = String(range[0]); el.max = String(range[1]);
    };
    setRange('manualObjX', R.target_x); setRange('manualObjZ', R.target_z);
    setRange('manualPlaceX', R.place_x); setRange('manualPlaceZ', R.place_z);
    // 首次进入/切换到新版时给出手动输入默认值；v1 隐藏面板
    if (info.supports_manual_layout && !opts.keepInputs) {
      if ($('manualObjX').value === '') setManualInput('manualObjX', 0.03);
      if ($('manualObjZ').value === '') setManualInput('manualObjZ', 0.0);
      if ($('manualPlaceX').value === '') setManualInput('manualPlaceX', 0.03);
      if ($('manualPlaceZ').value === '') setManualInput('manualPlaceZ', 0.20);
    }
    if ($('layoutPanelTitle')) {
      $('layoutPanelTitle').textContent = String(info.id).startsWith('v5') ? 'v5 场景布局'
        : ((String(info.id).startsWith('v8') || String(info.id).startsWith('v9')) ? `${info.id} 场景布局`
          : (info.id === 'v6' ? 'v6 场景布局'
            : (info.id === 'v4' ? 'v4 场景布局' : (info.id === 'v3' ? 'v3 场景布局' : 'v2 场景布局'))));
    }
    applyFixedCameraConfig(info);
    // 按版本相机元数据更新 cam1 固定位姿（v4 前左 vs v5 对侧后左）
    const camList = info.cameras || [];
    const cam1Info = camList.find((c) => c && c.id === 'cam1');
    if (cam1Info && cam1Info.position && cam1Info.look_at) {
      camera1.position.set(cam1Info.position[0], cam1Info.position[1], cam1Info.position[2]);
      camera1.lookAt(cam1Info.look_at[0], cam1Info.look_at[1], cam1Info.look_at[2]);
      if (cam1Info.fov_deg) {
        camera1.fov = Number(cam1Info.fov_deg);
      }
      camera1.updateProjectionMatrix();
      camera1.updateMatrixWorld(true);
    }
    const dualView = (Number(info.num_views) || 1) > 1;
    if ($('camDual')) $('camDual').classList.toggle('dual', dualView);
    if ($('camCol1')) $('camCol1').style.display = dualView ? '' : 'none';
    if ($('camSub0')) $('camSub0').style.display = dualView ? '' : 'none';
    if ($('camHint')) {
      const S = (Number(info.input_size) || 128);
      const ctDesc = (info.camera_tracking && info.camera_tracking.description) ? ` ${info.camera_tracking.description}` : '';
      $('camHint').textContent = dualView
        ? `${info.short_label || info.id} 双固定相机输入：左侧 cam0（原固定相机，模型 1 单 box 输出坐标系；可切换为 3D 展示视角）与右侧 cam1（固定相机，仅作为模型 1 额外视觉输入）同时渲染 ${S}×${S} 供模型推理。`
        : `${info.short_label || info.id} 单固定相机输入：画面即模型输入图像（${S}×${S}）；叠加层显示模型 1 预测的 2D 目标框与机械臂末端投影。${ctDesc} 切换到 3D 视角后可用鼠标拖拽旋转、右键/Shift 拖拽平移、滚轮缩放，模型输入仍使用固定相机 ${S}×${S} 图像。`;
    }
    if ($('btnViewFixed')) {
      const S = (Number(info.input_size) || 128);
      $('btnViewFixed').textContent = dualView ? `固定相机 ${S}×${S}（模型输入）` : `固定相机 ${S}×${S}（模型输入）`;
    }
    // v3 机械臂初始状态参数（分区 S0–S9 + 工具初始位姿范围）
    const imeta = info.initial_state;
    if (info.supports_initial_state && imeta) {
      const ir = imeta.ranges || { x: [-0.28, -0.06], y: [0.24, 0.40], z: [-0.15, 0.15] };
      const zpad = V3_INIT_PAD;
      setRange('manualInitX', ir.x);
      setRange('manualInitY', ir.y);
      if ($('manualInitZ')) {
        $('manualInitZ').min = String(ir.z[0] + zpad);
        $('manualInitZ').max = String(ir.z[1] - zpad);
      }
      populateInitPartitionOptions(info);
      if (!opts.keepInputs) {
        setManualInput('manualInitX', (ir.x[0] + ir.x[1]) / 2);
        setManualInput('manualInitY', (ir.y[0] + ir.y[1]) / 2);
        setManualInput('manualInitZ', 0);
      }
      if ($('initStateHint') && imeta.description) {
        $('initStateHint').textContent = `${imeta.description} 每个分区内 x/y/z 连续随机，q_init 由 solveIK 求得且 qd=0；可手动输入位姿或按分区随机采样。`;
      }
    }
    updateModelInfo(info);
    if (!opts.keepInstr) populateInstrOptions($('instrSel').value || 1);
    resetTest();
  }

  async function init() {
    $('btnStart').addEventListener('click', toggleStart);
    $('btnStep').addEventListener('click', () => runDecision());
    $('btnReset').addEventListener('click', resetTest);
    if ($('btnRetryFail')) $('btnRetryFail').addEventListener('click', retryFromFailedState);
    $('versionSel').addEventListener('change', () => {
      if (running) return;
      const vid = $('versionSel').value;
      try { localStorage.setItem('robopolicy_version', vid); } catch (e) {}
      setActiveVersion(vid, { keepInstr: true });
    });
    $('instrSel').addEventListener('change', () => {
      updateInstrPreview();
      resetTest();
    });
    $('randomChk').addEventListener('change', () => { resetTest(); updateManualControls(); });
    for (const id of ['manualObjX', 'manualObjZ', 'manualPlaceX', 'manualPlaceZ']) {
      const el = $(id);
      if (!el) continue;
      // 仅回车/点击应用时重置，避免填多个字段时单个 change 触发重复钳制
      el.addEventListener('keydown', (e) => { if (e.key === 'Enter' && !running) resetTest(); });
    }
    $('btnApplyLayout').addEventListener('click', () => { if (!running) resetTest(); });
    $('btnRandomV2').addEventListener('click', () => {
      if (running) return;
      $('randomChk').checked = true;
      resetTest();
      updateManualControls();
    });
    if ($('customObstacleChk')) {
      $('customObstacleChk').addEventListener('change', () => {
        if (running) return;
        resetTest();
        updateManualControls();
      });
    }
    for (const id of ['customObsX', 'customObsZ', 'customObsW', 'customObsD', 'customObsH']) {
      const el = $(id);
      if (!el) continue;
      el.addEventListener('keydown', (e) => { if (e.key === 'Enter' && !running) resetTest(); });
    }
    if ($('btnApplyObstacle')) {
      $('btnApplyObstacle').addEventListener('click', () => {
        if (!running) resetTest();
      });
    }
    if ($('btnBlockPreset')) {
      $('btnBlockPreset').addEventListener('click', () => {
        if (running) return;
        let t = { x: parseFloat($('manualObjX').value), z: parseFloat($('manualObjZ').value) };
        let p = { x: parseFloat($('manualPlaceX').value), z: parseFloat($('manualPlaceZ').value) };
        if (!isFinite(t.x) || !isFinite(t.z)) t = { x: 0.03, z: 0.0 };
        if (!isFinite(p.x) || !isFinite(p.z)) p = { x: 0.03, z: 0.20 };
        if ($('randomChk') && $('randomChk').checked && currentLayout && currentLayout.target && currentLayout.place) {
          t = currentLayout.target; p = currentLayout.place;
        }
        const dz = Math.abs(p.z - t.z), dx = Math.abs(p.x - t.x);
        const alongZ = dz >= dx;
        setManualInput('customObsX', (t.x + p.x) / 2);
        setManualInput('customObsZ', (t.z + p.z) / 2);
        setManualInput('customObsW', alongZ ? 0.16 : 0.05);
        setManualInput('customObsD', alongZ ? 0.05 : 0.16);
        setManualInput('customObsH', 0.18);
        if ($('customObstacleChk')) $('customObstacleChk').checked = true;
        resetTest();
        updateManualControls();
      });
    }
    if ($('initPartitionSel')) $('initPartitionSel').addEventListener('change', () => { if (!running) resetTest(); });
    if ($('randomInitChk')) $('randomInitChk').addEventListener('change', () => { if (!running) { resetTest(); updateManualControls(); } });
    for (const id of ['manualInitX', 'manualInitY', 'manualInitZ']) {
      const el = $(id);
      if (!el) continue;
      el.addEventListener('keydown', (e) => { if (e.key === 'Enter' && !running) resetTest(); });
    }
    if ($('btnApplyInit')) $('btnApplyInit').addEventListener('click', () => { if (!running) resetTest(); });
    if ($('btnRandomInit')) $('btnRandomInit').addEventListener('click', () => {
      if (running) return;
      if ($('randomInitChk')) $('randomInitChk').checked = true;
      resetTest();
      updateManualControls();
    });
    $('toggleBbox').addEventListener('change', () => drawOverlay(lastBackend));
    $('toggleEE').addEventListener('change', () => drawOverlay(lastBackend));
    $('btnViewFixed').addEventListener('click', () => setDisplayMode('fixed'));
    $('btnView3D').addEventListener('click', () => setDisplayMode('3d'));

    try {
      const resp = await fetch('/api/info');
      const info = await resp.json();
      if (!info || !info.ok) throw new Error('bad /api/info response');
      VERSION_LIST = info.versions || [];
      VERSION_MAP = {};
      VERSION_LIST.forEach((v) => { VERSION_MAP[v.id] = v; });
      // 兼容旧服务：如果没有 versions 字段，则构造成单一 v1
      if (!VERSION_LIST.length) {
        const fallback = {
          id: 'v1', label: '旧版本 v1', short_label: 'v1', description: 'dataset_v0',
          dataset_dir: 'dataset_v0', supports_manual_layout: false,
          layout_ranges: { target_x: [0.005, 0.055], target_z: [-0.03, 0.03], place_x: [0.03, 0.03], place_z: [0.20, 0.20], force_target: [8.0, 8.0] },
          model1_checkpoint: info.model1_checkpoint || '', model2_checkpoint: info.model2_checkpoint || '',
          model1_metrics: info.model1_metrics || {}, model2_metrics: info.model2_metrics || {},
          instructions: info.instructions, target_types: info.target_types,
        };
        VERSION_LIST = [fallback]; VERSION_MAP.v1 = fallback;
      }
      if (info.instructions && !VERSION_LIST[0].instructions) VERSION_LIST.forEach((v) => { v.instructions = info.instructions; });
      if (info.target_types && !VERSION_LIST[0].target_types) VERSION_LIST.forEach((v) => { v.target_types = info.target_types; });
      if (info.gate_threshold) {
        CFG.GATE_THRESHOLD = info.gate_threshold;
        $('gateThBadge').textContent = `GATE: 任一执行器列均值 < ${info.gate_threshold} → 调用模型 2`;
      }
      $('deviceBadge').textContent = `device: ${info.device}`;
      const vsel = $('versionSel');
      vsel.innerHTML = VERSION_LIST.map((v) => `<option value="${v.id}">${v.label}</option>`).join('');
      let saved = null;
      try { saved = localStorage.getItem('robopolicy_version'); } catch (e) {}
      let initId = (saved && VERSION_MAP[saved]) ? saved : (info.default_version || (VERSION_LIST[0] && VERSION_LIST[0].id) || 'v1');
      if (!VERSION_MAP[initId]) initId = VERSION_LIST[0].id;
      vsel.value = initId;
      setActiveVersion(initId, { keepInstr: false });
    } catch (err) {
      $('modelInfo').innerHTML = `<span style="color:#ff9aa5">无法连接后端：${err.message}<br>请运行 python server/infer_server.py --port 7860</span>`;
      $('deviceBadge').textContent = 'device: offline';
    }
  }

  function fmtNum(v, d) {
    return (typeof v === 'number' && isFinite(v)) ? v.toFixed(d) : '-';
  }

  init();
})();
