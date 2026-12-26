/* ============================================================
 * app.js — 3D 场景 / 灯光 / 机械臂与夹爪建模 / 相机交互 / HUD
 * ============================================================ */
(function () {
  'use strict';
  const M = window.M;
  const Robot = window.Robot;
  const { PHASES, PHASE_INDEX } = Robot;

  const $ = (id) => document.getElementById(id);
  const clamp = (x, a, b) => Math.max(a, Math.min(b, x));

  // ============================================================
  // 1. 渲染器 / 场景 / 相机
  // ============================================================
  const canvas = $('viewport');
  // ?quality=low 用于低配/软件渲染环境 (关闭阴影与高 DPR)
  const LOW_QUALITY = new URLSearchParams(window.location.search).get('quality') === 'low';
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(LOW_QUALITY ? 1 : Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.shadowMap.enabled = !LOW_QUALITY;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.12;
  if ('outputColorSpace' in renderer && THREE.SRGBColorSpace) {
    renderer.outputColorSpace = THREE.SRGBColorSpace;
  } else if ('outputEncoding' in renderer && THREE.sRGBEncoding) {
    renderer.outputEncoding = THREE.sRGBEncoding;
  }

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x080b11);
  scene.fog = new THREE.Fog(0x080b11, 3.2, 7.2);

  const camera = new THREE.PerspectiveCamera(40, window.innerWidth / window.innerHeight, 0.03, 30);

  function setSRGB(tex) {
    if ('colorSpace' in tex && THREE.SRGBColorSpace) tex.colorSpace = THREE.SRGBColorSpace;
    else if ('encoding' in tex && THREE.sRGBEncoding) tex.encoding = THREE.sRGBEncoding;
  }

  // ---- 程序化环境贴图 (渐变 + 柔光箱, 用于金属反射) ----
  function buildEnvironment() {
    const c = document.createElement('canvas');
    c.width = 1024; c.height = 512;
    const g = c.getContext('2d');
    const grad = g.createLinearGradient(0, 0, 0, 512);
    grad.addColorStop(0.0, '#101a28');
    grad.addColorStop(0.42, '#1c2b3e');
    grad.addColorStop(0.53, '#42566e');
    grad.addColorStop(0.60, '#1a2432');
    grad.addColorStop(0.78, '#0d131c');
    grad.addColorStop(1.0, '#06090e');
    g.fillStyle = grad; g.fillRect(0, 0, 1024, 512);

    g.filter = 'blur(16px)';
    g.fillStyle = 'rgba(255,244,226,0.95)'; g.fillRect(90, 55, 250, 78);
    g.fillStyle = 'rgba(170,220,255,0.8)'; g.fillRect(640, 42, 210, 96);
    g.fillStyle = 'rgba(255,150,80,0.55)'; g.fillRect(430, 130, 150, 42);
    g.fillStyle = 'rgba(120,200,255,0.35)'; g.fillRect(250, 240, 420, 26);
    g.filter = 'none';

    const tex = new THREE.CanvasTexture(c);
    tex.mapping = THREE.EquirectangularReflectionMapping;
    setSRGB(tex);
    const pmrem = new THREE.PMREMGenerator(renderer);
    pmrem.compileEquirectangularShader();
    const env = pmrem.fromEquirectangular(tex).texture;
    tex.dispose();
    pmrem.dispose();
    return env;
  }
  scene.environment = buildEnvironment();

  // ---- 灯光 ----
  const hemi = new THREE.HemisphereLight(0xc4d8f5, 0x0a0f18, 0.42);
  scene.add(hemi);

  const keyLight = new THREE.DirectionalLight(0xfff0dc, 2.35);
  keyLight.position.set(0.85, 1.95, 1.05);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(2048, 2048);
  keyLight.shadow.camera.left = -1.15;
  keyLight.shadow.camera.right = 1.15;
  keyLight.shadow.camera.top = 1.15;
  keyLight.shadow.camera.bottom = -1.15;
  keyLight.shadow.camera.near = 0.4;
  keyLight.shadow.camera.far = 4.5;
  keyLight.shadow.bias = -0.00035;
  keyLight.shadow.normalBias = 0.018;
  keyLight.shadow.radius = 3;
  keyLight.target.position.set(-0.1, 0.05, 0.02);
  scene.add(keyLight, keyLight.target);

  const fillLight = new THREE.DirectionalLight(0x86c5ff, 0.72);
  fillLight.position.set(-1.4, 1.0, -1.1);
  scene.add(fillLight);

  const rimLight = new THREE.DirectionalLight(0xffb27a, 0.45);
  rimLight.position.set(-0.7, 0.8, 1.5);
  scene.add(rimLight);

  // ============================================================
  // 2. 材质
  // ============================================================
  const MAT = {
    darkMetal: new THREE.MeshStandardMaterial({ color: 0x232b35, metalness: 0.88, roughness: 0.36, envMapIntensity: 0.9 }),
    graphite: new THREE.MeshStandardMaterial({ color: 0x141a22, metalness: 0.62, roughness: 0.5, envMapIntensity: 0.8 }),
    silver: new THREE.MeshStandardMaterial({ color: 0xbfc7d2, metalness: 0.95, roughness: 0.24, envMapIntensity: 1.1 }),
    light: new THREE.MeshStandardMaterial({ color: 0xdde3ec, metalness: 0.32, roughness: 0.42, envMapIntensity: 0.85 }),
    orange: new THREE.MeshStandardMaterial({ color: 0xff6a1f, metalness: 0.4, roughness: 0.4, envMapIntensity: 0.9, emissive: 0x351200, emissiveIntensity: 0.35 }),
    rubber: new THREE.MeshStandardMaterial({ color: 0x0c0e11, metalness: 0.05, roughness: 0.94, envMapIntensity: 0.35 }),
    black: new THREE.MeshStandardMaterial({ color: 0x0e1218, metalness: 0.25, roughness: 0.68, envMapIntensity: 0.55 }),
    leg: new THREE.MeshStandardMaterial({ color: 0x161c25, metalness: 0.72, roughness: 0.46, envMapIntensity: 0.7 }),
  };
  const statusLedMat = new THREE.MeshStandardMaterial({
    color: 0x0a2129,
    emissive: 0x4fd1ff,
    emissiveIntensity: 1.8,
    metalness: 0.2,
    roughness: 0.35,
  });

  // ============================================================
  // 3. 桌面 / 地面 / 环境
  // ============================================================
  function makeWoodTexture() {
    const c = document.createElement('canvas');
    c.width = 1024; c.height = 512;
    const g = c.getContext('2d');
    const rng = M.makeRng(777);
    const base = g.createLinearGradient(0, 0, 1024, 512);
    base.addColorStop(0, '#5f4129');
    base.addColorStop(0.45, '#73512f');
    base.addColorStop(1, '#4f3520');
    g.fillStyle = base; g.fillRect(0, 0, 1024, 512);

    // 木板分块
    const planks = 4;
    for (let p = 0; p < planks; p++) {
      const y0 = (p * 512) / planks;
      g.fillStyle = p % 2 ? 'rgba(255,220,180,0.035)' : 'rgba(15,8,3,0.055)';
      g.fillRect(0, y0, 1024, 512 / planks);
    }
    // 木纹
    for (let i = 0; i < 460; i++) {
      const y = rng() * 512;
      const amp = 2 + rng() * 9;
      const freq = 0.004 + rng() * 0.011;
      const alpha = 0.028 + rng() * 0.085;
      g.strokeStyle = rng() < 0.55 ? `rgba(26,14,6,${alpha})` : `rgba(255,214,164,${alpha * 0.55})`;
      g.lineWidth = 0.6 + rng() * 1.6;
      g.beginPath();
      for (let x = -10; x <= 1034; x += 16) {
        const yy = y + Math.sin(x * freq + i * 1.7) * amp + Math.sin(x * freq * 2.6 + i * 0.7) * amp * 0.32;
        if (x === -10) g.moveTo(x, yy); else g.lineTo(x, yy);
      }
      g.stroke();
    }
    // 板缝
    for (let p = 1; p < planks; p++) {
      const y = (p * 512) / planks;
      g.strokeStyle = 'rgba(12,6,2,0.5)'; g.lineWidth = 2.2;
      g.beginPath(); g.moveTo(0, y); g.lineTo(1024, y); g.stroke();
      g.strokeStyle = 'rgba(255,220,180,0.07)'; g.lineWidth = 1;
      g.beginPath(); g.moveTo(0, y + 2.4); g.lineTo(1024, y + 2.4); g.stroke();
    }
    // 木节
    for (let k = 0; k < 5; k++) {
      const x = rng() * 1024, y = rng() * 512;
      g.strokeStyle = 'rgba(32,16,7,0.22)'; g.lineWidth = 1.4;
      for (let r = 3; r < 15; r += 4) {
        g.beginPath(); g.ellipse(x, y, r * 2.2, r * 0.8, 0, 0, Math.PI * 2); g.stroke();
      }
    }
    const tex = new THREE.CanvasTexture(c);
    tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(1.25, 1.25);
    tex.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
    setSRGB(tex);
    return tex;
  }

  // 地面
  const floorMat = new THREE.MeshStandardMaterial({ color: 0x0c1118, roughness: 0.86, metalness: 0.12, envMapIntensity: 0.45 });
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(14, 14), floorMat);
  floor.rotation.x = -Math.PI / 2;
  floor.position.set(-0.1, -0.72, 0.0);
  floor.receiveShadow = true;
  scene.add(floor);

  const grid = new THREE.GridHelper(9, 36, 0x223246, 0x141e2b);
  grid.position.set(-0.1, -0.716, 0.0);
  grid.material.transparent = true;
  grid.material.opacity = 0.5;
  grid.material.depthWrite = false;
  scene.add(grid);

  // 工作台
  const TABLE = { cx: -0.18, cz: 0.0, w: 1.5, d: 0.9, top: 0.0, thick: 0.05, floor: -0.72 };
  const woodTex = makeWoodTexture();
  const tableTopMat = new THREE.MeshStandardMaterial({
    map: woodTex,
    roughness: 0.58,
    metalness: 0.06,
    envMapIntensity: 0.55,
  });
  const tableTop = new THREE.Mesh(new THREE.BoxGeometry(TABLE.w, TABLE.thick, TABLE.d), tableTopMat);
  tableTop.position.set(TABLE.cx, -TABLE.thick / 2, TABLE.cz);
  tableTop.castShadow = true;
  tableTop.receiveShadow = true;
  scene.add(tableTop);

  // 桌面边缘金属包边
  const trimMat = MAT.leg;
  const trimH = 0.012;
  for (const [w, d, x, z] of [
    [TABLE.w + 0.014, 0.016, TABLE.cx, TABLE.cz - TABLE.d / 2 - 0.002],
    [TABLE.w + 0.014, 0.016, TABLE.cx, TABLE.cz + TABLE.d / 2 + 0.002],
    [0.016, TABLE.d + 0.014, TABLE.cx - TABLE.w / 2 - 0.002, TABLE.cz],
    [0.016, TABLE.d + 0.014, TABLE.cx + TABLE.w / 2 + 0.002, TABLE.cz],
  ]) {
    const m = new THREE.Mesh(new THREE.BoxGeometry(w, trimH, d), trimMat);
    m.position.set(x, -0.004, z);
    m.castShadow = true; m.receiveShadow = true;
    scene.add(m);
  }

  // 桌腿与横梁
  const legH = -TABLE.floor - 0.05;
  for (const sx of [-1, 1]) {
    for (const sz of [-1, 1]) {
      const leg = new THREE.Mesh(new THREE.BoxGeometry(0.055, legH, 0.055), MAT.leg);
      leg.position.set(TABLE.cx + sx * (TABLE.w / 2 - 0.07), -0.05 - legH / 2, TABLE.cz + sz * (TABLE.d / 2 - 0.06));
      leg.castShadow = true; leg.receiveShadow = true;
      scene.add(leg);
      const foot = new THREE.Mesh(new THREE.BoxGeometry(0.085, 0.018, 0.085), MAT.darkMetal);
      foot.position.set(leg.position.x, TABLE.floor + 0.009, leg.position.z);
      foot.castShadow = true; foot.receiveShadow = true;
      scene.add(foot);
    }
  }
  for (const sz of [-1, 1]) {
    const beam = new THREE.Mesh(new THREE.BoxGeometry(TABLE.w - 0.15, 0.055, 0.035), MAT.leg);
    beam.position.set(TABLE.cx, -0.09, TABLE.cz + sz * (TABLE.d / 2 - 0.06));
    beam.castShadow = true; beam.receiveShadow = true;
    scene.add(beam);
  }
  for (const sx of [-1, 1]) {
    const beam = new THREE.Mesh(new THREE.BoxGeometry(0.035, 0.055, TABLE.d - 0.12), MAT.leg);
    beam.position.set(TABLE.cx + sx * (TABLE.w / 2 - 0.07), -0.09, TABLE.cz);
    beam.castShadow = true; beam.receiveShadow = true;
    scene.add(beam);
  }

  // 抓取区 / 放置区 标记
  function makeZoneRing(x, z, color) {
    const grp = new THREE.Group();
    const ring = new THREE.Mesh(
      new THREE.RingGeometry(0.052, 0.064, 56),
      new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.62, side: THREE.DoubleSide, depthWrite: false })
    );
    ring.rotation.x = -Math.PI / 2;
    grp.add(ring);
    const disc = new THREE.Mesh(
      new THREE.CircleGeometry(0.051, 48),
      new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.055, side: THREE.DoubleSide, depthWrite: false })
    );
    disc.rotation.x = -Math.PI / 2;
    grp.add(disc);
    // 四个角标
    for (let i = 0; i < 4; i++) {
      const a = (i / 4) * Math.PI * 2 + Math.PI / 4;
      const tick = new THREE.Mesh(
        new THREE.RingGeometry(0.068, 0.072, 8, 1, a - 0.16, 0.32),
        new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.85, side: THREE.DoubleSide, depthWrite: false })
      );
      tick.rotation.x = -Math.PI / 2;
      grp.add(tick);
    }
    // 中心点
    const dot = new THREE.Mesh(
      new THREE.CircleGeometry(0.0035, 16),
      new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.8, side: THREE.DoubleSide, depthWrite: false })
    );
    dot.rotation.x = -Math.PI / 2;
    grp.add(dot);
    grp.position.set(x, 0.0012, z);
    grp.traverse((o) => { if (o.isMesh) o.renderOrder = 2; });
    scene.add(grp);
    return grp;
  }
  makeZoneRing(Robot.ARM.pick.x, Robot.ARM.pick.z, 0x36d6ff);
  makeZoneRing(Robot.ARM.place.x, Robot.ARM.place.z, 0xffb347);

  // ============================================================
  // 4. 机械臂建模
  // ============================================================
  function cylGeo(rTop, rBottom, height, radial) {
    return new THREE.CylinderGeometry(rTop, rBottom, height, radial || 36);
  }
  function cylZ(rTop, rBottom, height, radial) {
    const g = cylGeo(rTop, rBottom, height, radial);
    g.rotateX(Math.PI / 2);
    return g;
  }
  function cylX(rTop, rBottom, height, radial) {
    const g = cylGeo(rTop, rBottom, height, radial);
    g.rotateZ(Math.PI / 2);
    return g;
  }
  function addMesh(parent, geo, mat, x, y, z) {
    const m = new THREE.Mesh(geo, mat);
    m.position.set(x || 0, y || 0, z || 0);
    m.castShadow = true;
    m.receiveShadow = true;
    parent.add(m);
    return m;
  }
  function makeCable(points, radius) {
    const curve = new THREE.CatmullRomCurve3(points.map((p) => new THREE.Vector3(p[0], p[1], p[2])));
    const geo = new THREE.TubeGeometry(curve, 26, radius || 0.0075, 7, false);
    const mesh = new THREE.Mesh(geo, MAT.rubber);
    mesh.castShadow = true;
    return mesh;
  }

  const A = Robot.ARM;
  const armParts = {};

  function buildRobot() {
    const root = new THREE.Group();
    root.position.set(A.base[0], A.base[1], A.base[2]);
    scene.add(root);

    // ---- 固定底座 ----
    addMesh(root, cylGeo(0.108, 0.116, 0.022, 48), MAT.darkMetal, 0, 0.011, 0);
    for (let i = 0; i < 8; i++) {
      const a = (i / 8) * Math.PI * 2 + 0.2;
      addMesh(root, cylGeo(0.0075, 0.0075, 0.01, 12), MAT.silver, Math.cos(a) * 0.093, 0.026, Math.sin(a) * 0.093);
    }
    addMesh(root, cylGeo(0.058, 0.068, 0.085, 44), MAT.graphite, 0, 0.068, 0);
    addMesh(root, cylGeo(0.061, 0.061, 0.014, 44), MAT.orange, 0, 0.036, 0);
    addMesh(root, cylGeo(0.054, 0.058, 0.075, 44), MAT.darkMetal, 0, 0.142, 0);

    // ---- 偏航转台 ----
    const baseYaw = new THREE.Group();
    root.add(baseYaw);
    armParts.baseYaw = baseYaw;

    addMesh(baseYaw, cylGeo(0.059, 0.059, 0.028, 44), MAT.silver, 0, 0.184, 0);
    addMesh(baseYaw, new THREE.BoxGeometry(0.105, 0.072, 0.138), MAT.light, 0, 0.203, 0);
    addMesh(baseYaw, new THREE.BoxGeometry(0.04, 0.066, 0.146), MAT.orange, -0.032, 0.203, 0);
    // 肩关节两侧端盖
    for (const z of [-0.074, 0.074]) {
      addMesh(baseYaw, cylZ(0.064, 0.064, 0.022, 36), MAT.darkMetal, 0, A.h0, z);
    }
    addMesh(baseYaw, cylZ(0.028, 0.028, 0.168, 24), MAT.silver, 0, A.h0, 0);

    // ---- 肩关节 + 大臂 ----
    const shoulder = new THREE.Group();
    shoulder.position.set(0, A.h0, 0);
    baseYaw.add(shoulder);
    armParts.shoulder = shoulder;

    addMesh(shoulder, cylZ(0.058, 0.058, 0.128, 40), MAT.darkMetal, 0, 0, 0);
    addMesh(shoulder, cylZ(0.034, 0.034, 0.142, 26), MAT.silver, 0, 0, 0);
    // 大臂主梁
    addMesh(shoulder, new THREE.BoxGeometry(0.268, 0.072, 0.062), MAT.light, 0.176, 0, 0);
    addMesh(shoulder, new THREE.BoxGeometry(0.056, 0.076, 0.066), MAT.orange, 0.238, 0, 0);
    // 加强筋
    addMesh(shoulder, new THREE.BoxGeometry(0.17, 0.082, 0.02), MAT.graphite, 0.165, 0, 0);
    // 线缆
    shoulder.add(makeCable([
      [-0.045, 0.062, -0.042],
      [0.05, 0.088, -0.048],
      [0.17, 0.082, -0.045],
      [0.28, 0.05, -0.04],
      [0.335, 0.02, -0.03],
    ], 0.0075));

    // ---- 肘关节 + 小臂 ----
    const elbow = new THREE.Group();
    elbow.position.set(A.L1, 0, 0);
    shoulder.add(elbow);
    armParts.elbow = elbow;

    addMesh(elbow, cylZ(0.05, 0.05, 0.104, 36), MAT.darkMetal, 0, 0, 0);
    addMesh(elbow, cylZ(0.03, 0.03, 0.114, 24), MAT.silver, 0, 0, 0);
    addMesh(elbow, new THREE.BoxGeometry(0.228, 0.058, 0.05), MAT.light, 0.166, 0, 0);
    addMesh(elbow, new THREE.BoxGeometry(0.048, 0.062, 0.054), MAT.orange, 0.196, 0, 0);
    addMesh(elbow, new THREE.BoxGeometry(0.14, 0.066, 0.017), MAT.graphite, 0.16, 0, 0);
    elbow.add(makeCable([
      [-0.038, 0.048, -0.034],
      [0.06, 0.068, -0.038],
      [0.17, 0.06, -0.035],
      [0.27, 0.03, -0.03],
      [0.312, 0.0, -0.022],
    ], 0.0065));

    // ---- 腕关节 + 夹爪 ----
    const wrist = new THREE.Group();
    wrist.position.set(A.L2, 0, 0);
    elbow.add(wrist);
    armParts.wrist = wrist;

    addMesh(wrist, cylZ(0.04, 0.04, 0.082, 32), MAT.darkMetal, 0, 0, 0);
    addMesh(wrist, cylZ(0.022, 0.022, 0.09, 20), MAT.silver, 0, 0, 0);
    // 腕部至夹爪过渡筒 (沿工具轴 +X)
    addMesh(wrist, cylX(0.032, 0.035, 0.044, 36), MAT.graphite, 0.026, 0, 0);
    addMesh(wrist, cylX(0.036, 0.036, 0.008, 32), MAT.orange, 0.046, 0, 0);
    // 力传感器单元
    addMesh(wrist, cylX(0.041, 0.041, 0.022, 40), MAT.silver, 0.061, 0, 0);
    addMesh(wrist, cylX(0.035, 0.035, 0.004, 32), MAT.darkMetal, 0.053, 0, 0);
    addMesh(wrist, cylX(0.035, 0.035, 0.004, 32), MAT.darkMetal, 0.069, 0, 0);
    // 力传感器状态 LED 环
    const ledRing = new THREE.Mesh(new THREE.TorusGeometry(0.0432, 0.0036, 12, 56), statusLedMat);
    ledRing.rotation.y = Math.PI / 2;
    ledRing.position.set(0.061, 0, 0);
    wrist.add(ledRing);
    armParts.ledRing = ledRing;

    // 夹爪掌体
    addMesh(wrist, new THREE.BoxGeometry(0.04, 0.14, 0.08), MAT.darkMetal, 0.089, 0, 0);
    addMesh(wrist, new THREE.BoxGeometry(0.012, 0.148, 0.088), MAT.silver, 0.107, 0, 0);
    // 掌体侧面 LED 条
    for (const sy of [-1, 1]) {
      const strip = new THREE.Mesh(new THREE.BoxGeometry(0.022, 0.004, 0.052), statusLedMat);
      strip.position.set(0.087, sy * 0.0715, 0);
      wrist.add(strip);
    }

    // 两指 (内侧面位于 z = ±s)
    const PAD_T = 0.014;
    function buildFinger(sign) {
      const grp = new THREE.Group();
      wrist.add(grp);
      // 橡胶指垫 (与物理指垫尺寸一致: 95×85×14 mm)
      const padMat = MAT.rubber.clone();
      padMat.color.setHex(0x0c0e11);
      const pad = addMesh(grp, new THREE.BoxGeometry(0.095, 0.085, PAD_T), padMat, A.Lg, 0, sign * (PAD_T / 2));
      // 指垫表面防滑纹
      for (let k = -2; k <= 2; k++) {
        const groove = new THREE.Mesh(
          new THREE.BoxGeometry(0.0945, 0.0022, 0.0012),
          new THREE.MeshStandardMaterial({ color: 0x1d2127, roughness: 0.9, metalness: 0.05 })
        );
        groove.position.set(A.Lg, k * 0.015, sign * (PAD_T - 0.0002));
        grp.add(groove);
      }
      // 铝合金指背
      addMesh(grp, new THREE.BoxGeometry(0.108, 0.094, 0.018), MAT.silver, A.Lg, 0, sign * (PAD_T + 0.009));
      // 指根滑块
      addMesh(grp, new THREE.BoxGeometry(0.05, 0.096, 0.022), MAT.darkMetal, 0.118, 0, sign * (PAD_T + 0.02));
      return grp;
    }
    const fingerR = buildFinger(1);
    const fingerL = buildFinger(-1);
    armParts.fingerR = fingerR;
    armParts.fingerL = fingerL;
  }
  buildRobot();

  // ============================================================
  // 5. 物体建模
  // ============================================================
  function buildObjects() {
    // 立方体
    const cubeGroup = new THREE.Group();
    const cubeMat = new THREE.MeshStandardMaterial({
      color: 0xf25a28,
      metalness: 0.28,
      roughness: 0.38,
      envMapIntensity: 0.9,
    });
    const cubeMesh = new THREE.Mesh(new THREE.BoxGeometry(0.06, 0.06, 0.06), cubeMat);
    cubeMesh.castShadow = true;
    cubeMesh.receiveShadow = true;
    cubeGroup.add(cubeMesh);
    const edges = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(0.0603, 0.0603, 0.0603)),
      new THREE.LineBasicMaterial({ color: 0x7a2208, transparent: true, opacity: 0.65 })
    );
    cubeGroup.add(edges);
    // 表面小凹点装饰 (中心圆点)
    const dotMat = new THREE.MeshStandardMaterial({ color: 0xffc49e, roughness: 0.5, metalness: 0.2 });
    for (const [x, y, z, rx, ry] of [[0, 0.0302, 0, -Math.PI / 2, 0], [0, 0, 0.0302, 0, 0], [0.0302, 0, 0, 0, Math.PI / 2]]) {
      const d = new THREE.Mesh(new THREE.CylinderGeometry(0.006, 0.006, 0.0012, 20), dotMat);
      d.position.set(x, y, z);
      if (rx) d.rotation.x = rx;
      if (ry) d.rotation.y = ry;
      cubeGroup.add(d);
    }
    scene.add(cubeGroup);

    // 圆柱体
    const cylGroup = new THREE.Group();
    const cylMat = new THREE.MeshStandardMaterial({
      color: 0x2f86e8,
      metalness: 0.62,
      roughness: 0.26,
      envMapIntensity: 1.05,
    });
    const cylMesh = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.03, 0.09, 48), cylMat);
    cylMesh.castShadow = true;
    cylMesh.receiveShadow = true;
    cylGroup.add(cylMesh);
    // 上下端盖 & 装饰环
    const capMat = new THREE.MeshStandardMaterial({ color: 0x1b4f8f, metalness: 0.78, roughness: 0.3 });
    for (const sy of [-1, 1]) {
      const cap = new THREE.Mesh(new THREE.CylinderGeometry(0.0302, 0.0302, 0.003, 48), capMat);
      cap.position.y = sy * 0.044;
      cylGroup.add(cap);
    }
    const bandMat = new THREE.MeshStandardMaterial({ color: 0x9fd4ff, metalness: 0.85, roughness: 0.22 });
    for (const sy of [-1, 1]) {
      const band = new THREE.Mesh(new THREE.CylinderGeometry(0.0306, 0.0306, 0.004, 48), bandMat);
      band.position.y = sy * 0.026;
      cylGroup.add(band);
    }
    scene.add(cylGroup);

    return { cubeGroup, cylGroup };
  }
  const objects = buildObjects();

  function updateObjectVisibility(type) {
    objects.cubeGroup.visible = type === 'cube';
    objects.cylGroup.visible = type === 'cylinder';
  }
  updateObjectVisibility('cube');

  // ============================================================
  // 6. 仿真实例与状态
  // ============================================================
  const sim = new Robot.Simulator({ objectType: 'cube', forceTarget: 8.0 });
  const FIXED_DT = 1 / 240;
  let uiSpeed = 1.0;
  let paused = false;
  let accumulator = 0;

  // ============================================================
  // 7. 相机轨道控制
  // ============================================================
  const VIEWS = {
    overview: { azim: 0.66, elev: 0.46, dist: 1.92, target: new THREE.Vector3(-0.13, 0.13, 0.03) },
    closeup: { azim: 1.13, elev: 0.27, dist: 0.82, target: new THREE.Vector3(0.03, 0.075, 0.015) },
  };
  const camCur = {
    azim: VIEWS.overview.azim,
    elev: VIEWS.overview.elev,
    dist: VIEWS.overview.dist,
    target: VIEWS.overview.target.clone(),
  };
  const camGoal = {
    azim: camCur.azim,
    elev: camCur.elev,
    dist: camCur.dist,
    target: camCur.target.clone(),
  };
  let drag = null;

  canvas.addEventListener('pointerdown', (e) => {
    if (e.button !== 0 && e.button !== 2) return;
    try { canvas.setPointerCapture(e.pointerId); } catch (err) {}
    drag = { x: e.clientX, y: e.clientY, pan: e.button === 2 || e.shiftKey };
    canvas.style.cursor = 'grabbing';
  });
  canvas.addEventListener('pointermove', (e) => {
    if (!drag) return;
    const dx = e.clientX - drag.x;
    const dy = e.clientY - drag.y;
    drag.x = e.clientX; drag.y = e.clientY;
    if (drag.pan) {
      const scale = camGoal.dist * 0.00105;
      const right = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 0);
      const up = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 1);
      camGoal.target.addScaledVector(right, -dx * scale);
      camGoal.target.addScaledVector(up, dy * scale);
      camGoal.target.x = clamp(camGoal.target.x, -1.2, 1.0);
      camGoal.target.y = clamp(camGoal.target.y, -0.25, 0.7);
      camGoal.target.z = clamp(camGoal.target.z, -0.8, 0.9);
    } else {
      camGoal.azim -= dx * 0.0058;
      camGoal.elev = clamp(camGoal.elev + dy * 0.0048, 0.05, 1.32);
    }
  });
  const endDrag = (e) => {
    if (!drag) return;
    drag = null;
    canvas.style.cursor = 'grab';
    try { canvas.releasePointerCapture(e.pointerId); } catch (err) {}
  };
  canvas.addEventListener('pointerup', endDrag);
  canvas.addEventListener('pointercancel', endDrag);
  canvas.addEventListener('contextmenu', (e) => e.preventDefault());
  canvas.addEventListener('wheel', (e) => {
    e.preventDefault();
    camGoal.dist = clamp(camGoal.dist * Math.exp(e.deltaY * 0.00085), 0.52, 3.6);
    camGoal.elev = clamp(camGoal.elev, 0.05, 1.32);
  }, { passive: false });

  function setView(name) {
    const v = VIEWS[name];
    if (!v) return;
    camGoal.azim = v.azim;
    camGoal.elev = v.elev;
    camGoal.dist = v.dist;
    camGoal.target.copy(v.target);
  }

  // ============================================================
  // 8. UI 引用 & 事件
  // ============================================================
  const ui = {
    objBtns: Array.from(document.querySelectorAll('#objSelect .seg-btn')),
    forceSlider: $('forceSlider'),
    forceVal: $('forceVal'),
    minForceVal: $('minForceVal'),
    forceHint: $('forceHint'),
    forceHintLead: $('forceHintLead'),
    forceHintTail: $('forceHintTail'),
    speedBtns: Array.from(document.querySelectorAll('#speedGroup button')),
    startBtn: $('startBtn'),
    resetBtn: $('resetBtn'),
    pauseBtn: $('pauseBtn'),
    viewResetBtn: $('viewResetBtn'),
    viewCloseBtn: $('viewCloseBtn'),
    stateLabel: $('stateLabel'),
    stateSub: $('stateSub'),
    phaseGrid: $('phaseGrid'),
    progressFill: $('progressFill'),
    progressLabel: $('progressLabel'),
    simTimeLabel: $('simTimeLabel'),
    forceBig: $('forceBig'),
    forceL: $('forceL'),
    forceR: $('forceR'),
    gaugeFill: $('gaugeFill'),
    gaugeMin: $('gaugeMin'),
    gaugeTarget: $('gaugeTarget'),
    gripStatus: $('gripStatus'),
    marginVal: $('marginVal'),
    tcpPos: $('tcpPos'),
    gapVal: $('gapVal'),
    toolSpeed: $('toolSpeed'),
    jointErrMax: $('jointErrMax'),
    contactVal: $('contactVal'),
    forceTag: $('forceTag'),
    forceTagVal: $('forceTagVal'),
    toast: $('toast'),
    chartCanvas: $('forceChart'),
  };

  // 关节读数元素
  const jVals = [1, 2, 3, 4].map((i) => $('j' + i + 'Val'));
  const jErrs = [1, 2, 3, 4].map((i) => $('j' + i + 'Err'));

  // 构建阶段 chips
  const chipEls = [];
  PHASES.forEach((p, idx) => {
    const el = document.createElement('div');
    el.className = 'phase-chip';
    el.innerHTML = `<span class="idx">${String(idx + 1).padStart(2, '0')}</span><span>${p.label}</span>`;
    ui.phaseGrid.appendChild(el);
    chipEls.push(el);
  });

  const STATE_SUBS = {
    IDLE: '机械臂已就位 · 等待开始',
    OPEN: '位置模式 · 张开夹爪',
    MOVE_ABOVE: '解析 IK · 五次多项式轨迹',
    DESCEND: '低速垂直进给 · 对准物体中心',
    CLOSE: '速度模式闭合 · 接触检测',
    FORCE_RAMP: 'PI + 力前馈 · 加载目标夹持力',
    LIFT: '保持夹持力 · 摩擦力承载',
    TRANSPORT: '保持夹持力 · 偏航搬运',
    LOWER: '保持夹持力 · 低速下放',
    RELEASE: '位置模式 · 张开释放物体',
    RETRACT: '抬臂离开放置区',
    HOME: '返回待机位',
    DONE: '物体已稳定放置到目标区',
    FAILED: '',
  };
  const HOLD_STATES = new Set(['FORCE_RAMP', 'LIFT', 'TRANSPORT', 'LOWER']);

  let toastHideTimer = null;
  let toastShownFor = '';
  function showToast(kind, text, autoHideMs) {
    ui.toast.className = 'toast show ' + kind;
    ui.toast.textContent = text;
    if (toastHideTimer) { clearTimeout(toastHideTimer); toastHideTimer = null; }
    if (autoHideMs) {
      toastHideTimer = setTimeout(() => { ui.toast.classList.remove('show'); }, autoHideMs);
    }
  }
  function hideToast() {
    if (toastHideTimer) { clearTimeout(toastHideTimer); toastHideTimer = null; }
    ui.toast.classList.remove('show');
    toastShownFor = '';
  }

  // ---- 图表 ----
  const chart = {
    ctx: ui.chartCanvas.getContext('2d'),
    w: 300, h: 112, dpr: 1,
    data: [],
    lastSampleT: -1,
  };
  function resizeChart() {
    const rect = ui.chartCanvas.getBoundingClientRect();
    if (rect.width < 10 || rect.height < 10) return;
    chart.dpr = Math.min(window.devicePixelRatio || 1, 2);
    chart.w = rect.width;
    chart.h = rect.height;
    ui.chartCanvas.width = Math.round(rect.width * chart.dpr);
    ui.chartCanvas.height = Math.round(rect.height * chart.dpr);
    chart.ctx.setTransform(chart.dpr, 0, 0, chart.dpr, 0, 0);
  }
  resizeChart();
  window.addEventListener('resize', () => {
    renderer.setSize(window.innerWidth, window.innerHeight);
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    resizeChart();
  });

  function clearChart() {
    chart.data = [];
    chart.lastSampleT = -1;
  }

  function drawChart() {
    const ctx = chart.ctx;
    const w = chart.w, h = chart.h;
    if (!w || !h) return;
    ctx.clearRect(0, 0, w, h);

    const padL = 8, padR = 8, padT = 8, padB = 8;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    const tNow = sim.time;
    const windowEnd = Math.max(8, tNow);
    const windowStart = windowEnd - 8;
    const yMax = Math.max(12, sim.forceTarget * 1.3, sim.minGripForce * 2.2);

    // 网格
    ctx.strokeStyle = 'rgba(255,255,255,0.055)';
    ctx.lineWidth = 1;
    for (let i = 0; i <= 3; i++) {
      const y = padT + (i / 3) * plotH;
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
    }
    // 垂直网格 (秒)
    for (let s = 0; s <= 8; s += 2) {
      const tt = Math.ceil(windowStart / 2) * 2 + s * 1;
      if (tt < windowStart || tt > windowEnd) continue;
      const x = padL + ((tt - windowStart) / 8) * plotW;
      ctx.strokeStyle = 'rgba(255,255,255,0.032)';
      ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, h - padB); ctx.stroke();
    }

    const yOf = (v) => padT + plotH - clamp(v / yMax, 0, 1) * plotH;
    const xOf = (t) => padL + ((t - windowStart) / 8) * plotW;

    // 最小所需夹持力 (红虚线)
    const yMin = yOf(sim.minGripForce);
    ctx.save();
    ctx.strokeStyle = 'rgba(255,93,108,0.8)';
    ctx.lineWidth = 1.2;
    ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(padL, yMin); ctx.lineTo(w - padR, yMin); ctx.stroke();
    ctx.restore();

    // 目标力 (琥珀虚线)
    const yTgt = yOf(sim.forceTarget);
    ctx.save();
    ctx.strokeStyle = 'rgba(255,180,84,0.85)';
    ctx.lineWidth = 1.2;
    ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(padL, yTgt); ctx.lineTo(w - padR, yTgt); ctx.stroke();
    ctx.restore();

    // 数据曲线
    const d = chart.data;
    if (d.length > 1) {
      // 面积渐变填充
      ctx.beginPath();
      ctx.moveTo(xOf(d[0].t), h - padB);
      for (const p of d) ctx.lineTo(xOf(p.t), yOf(p.f));
      ctx.lineTo(xOf(d[d.length - 1].t), h - padB);
      ctx.closePath();
      const grad = ctx.createLinearGradient(0, padT, 0, h - padB);
      grad.addColorStop(0, 'rgba(79,209,255,0.24)');
      grad.addColorStop(1, 'rgba(79,209,255,0.01)');
      ctx.fillStyle = grad;
      ctx.fill();

      // 折线 (带发光)
      ctx.save();
      ctx.strokeStyle = sim.failed ? '#ff5d6c' : (sim.gripMode === 'force' ? '#ffc46b' : '#4fd1ff');
      ctx.lineWidth = 1.9;
      ctx.lineJoin = 'round';
      ctx.lineCap = 'round';
      ctx.shadowColor = ctx.strokeStyle;
      ctx.shadowBlur = 7;
      ctx.beginPath();
      for (let i = 0; i < d.length; i++) {
        const x = xOf(d[i].t), y = yOf(d[i].f);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.restore();

      // 末端圆点
      const last = d[d.length - 1];
      const lx = xOf(last.t), ly = yOf(last.f);
      ctx.fillStyle = sim.failed ? '#ff5d6c' : (sim.gripMode === 'force' ? '#ffc46b' : '#4fd1ff');
      ctx.beginPath(); ctx.arc(lx, ly, 3, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = 'rgba(8,12,18,0.95)';
      ctx.beginPath(); ctx.arc(lx, ly, 1.2, 0, Math.PI * 2); ctx.fill();
    } else {
      ctx.fillStyle = 'rgba(132,148,169,0.55)';
      ctx.font = '10px ' + getComputedStyle(document.body).fontFamily;
      ctx.textAlign = 'center';
      ctx.fillText('等待力传感器数据…', w / 2, h / 2 + 3);
      ctx.textAlign = 'left';
    }

    // 刻度文字
    ctx.fillStyle = 'rgba(132,148,169,0.6)';
    ctx.font = '9px "JetBrains Mono", Consolas, monospace';
    ctx.textAlign = 'left';
    ctx.fillText(yMax.toFixed(0) + ' N', padL + 2, padT + 8);
    ctx.textAlign = 'right';
    ctx.fillText('t - 8s', w - padR - 1, h - padB - 1);
    ctx.textAlign = 'left';
  }

  // ---- 交互逻辑 ----
  function refreshForceTargetUI() {
    const v = sim.forceTarget;
    const minF = sim.minGripForce;
    ui.forceVal.textContent = v.toFixed(1) + ' N';
    ui.minForceVal.textContent = minF.toFixed(1) + ' N';
    ui.forceHint.classList.remove('warn', 'danger');
    let lead = '静摩擦所需 ≥ ';
    let tail = ' / 指（μ = 0.65）';
    if (v < minF * 1.02) {
      ui.forceHint.classList.add('danger');
      lead = '低于摩擦所需 ';
      tail = ' / 指 → 无法夹持，必然打滑';
    } else if (v < minF * 1.14) {
      ui.forceHint.classList.add('warn');
      tail = ' / 指，余量偏低，可能打滑';
    }
    ui.forceHintLead.textContent = lead;
    ui.forceHintTail.textContent = tail;
    const pct = (x) => clamp((x / 20) * 100, 0, 100);
    ui.gaugeTarget.style.left = pct(v) + '%';
    ui.gaugeMin.style.left = pct(minF) + '%';
  }

  function refreshRunningControls() {
    const running = sim.running;
    ui.objBtns.forEach((b) => { b.disabled = running; });
    if (running) {
      ui.startBtn.disabled = true;
      ui.startBtn.textContent = '⟳ 演示进行中…';
    } else {
      ui.startBtn.disabled = false;
      ui.startBtn.textContent = (sim.state === 'DONE') ? '▶ 再次演示'
        : (sim.state === 'FAILED') ? '▶ 再次尝试' : '▶ 开始自动夹取';
    }
  }

  function resetAll(type) {
    const objType = type || sim.objectType;
    sim.objectType = objType;
    sim.forceTarget = parseFloat(ui.forceSlider.value);
    sim.reset(objType);
    paused = false;
    accumulator = 0;
    updatePauseBtn();
    updateObjectVisibility(objType);
    ui.objBtns.forEach((b) => b.classList.toggle('active', b.dataset.obj === objType));
    clearChart();
    hideToast();
    refreshForceTargetUI();
    refreshRunningControls();
    syncArmVisuals();
    syncObjectVisual();
  }

  function updatePauseBtn() {
    ui.pauseBtn.textContent = paused ? '▶ 继续' : '⏸ 暂停';
    ui.pauseBtn.classList.toggle('on', paused);
  }

  ui.objBtns.forEach((b) => {
    b.addEventListener('click', () => {
      if (sim.running) return;
      resetAll(b.dataset.obj);
      // 状态机阶段高亮立即刷新
      updateHUD(true);
    });
  });

  ui.forceSlider.addEventListener('input', () => {
    sim.forceTarget = parseFloat(ui.forceSlider.value);
    refreshForceTargetUI();
  });

  ui.speedBtns.forEach((b) => {
    b.addEventListener('click', () => {
      uiSpeed = parseFloat(b.dataset.speed);
      ui.speedBtns.forEach((x) => x.classList.toggle('active', x === b));
    });
  });

  ui.startBtn.addEventListener('click', () => {
    if (sim.running) return;
    sim.forceTarget = parseFloat(ui.forceSlider.value);
    if (sim.state === 'DONE' || sim.state === 'FAILED') {
      resetAll(sim.objectType);
    }
    paused = false;
    accumulator = 0;
    updatePauseBtn();
    hideToast();
    clearChart();
    const ok = sim.start();
    if (ok) refreshRunningControls();
    updateHUD(true);
  });

  ui.resetBtn.addEventListener('click', () => { resetAll(sim.objectType); updateHUD(true); });

  ui.pauseBtn.addEventListener('click', () => {
    paused = !paused;
    updatePauseBtn();
  });

  ui.viewResetBtn.addEventListener('click', () => setView('overview'));
  ui.viewCloseBtn.addEventListener('click', () => setView('closeup'));

  window.addEventListener('keydown', (e) => {
    if (e.code === 'Space') {
      const t = e.target;
      if (t && (t.tagName === 'INPUT' || t.tagName === 'BUTTON')) return;
      e.preventDefault();
      paused = !paused;
      updatePauseBtn();
    } else if (e.code === 'KeyR') {
      const t = e.target;
      if (t && t.tagName === 'INPUT') return;
      resetAll(sim.objectType);
      updateHUD(true);
    }
  });

  // ============================================================
  // 9. 场景同步
  // ============================================================
  function syncArmVisuals() {
    const q = sim.q;
    armParts.baseYaw.rotation.y = -q[0];
    armParts.shoulder.rotation.z = q[1];
    armParts.elbow.rotation.z = q[2];
    armParts.wrist.rotation.z = q[3];
    const s = sim.world.fingers[0].s;
    armParts.fingerR.position.z = s;
    armParts.fingerL.position.z = -s;
  }

  function syncObjectVisual() {
    const b = sim.body;
    if (!b) return;
    updateObjectVisibility(sim.objectType);
    const m = sim.objectType === 'cube' ? objects.cubeGroup : objects.cylGroup;
    m.position.set(b.pos[0], b.pos[1], b.pos[2]);
    m.quaternion.set(b.quat[0], b.quat[1], b.quat[2], b.quat[3]);
  }

  function updateLed(time) {
    let color = 0x4fd1ff;
    let intensity = 1.7;
    if (sim.failed) {
      color = 0xff4054;
      intensity = 2.3 + Math.sin(time * 18) * 0.8;
    } else if (sim.slipping) {
      color = 0xff4054;
      intensity = 2.1 + Math.sin(time * 24) * 0.9;
    } else if (sim.completed || sim.state === 'DONE') {
      color = 0x3fe0a0;
      intensity = 1.8;
    } else if (HOLD_STATES.has(sim.state) || sim.gripMode === 'force' || sim.state === 'CLOSE') {
      color = 0xffb454;
      intensity = 1.9 + Math.sin(time * 4.5) * 0.25;
    } else if (sim.running) {
      color = 0x4fd1ff;
      intensity = 1.7 + Math.sin(time * 5) * 0.22;
    } else {
      color = 0x4fd1ff;
      intensity = 1.25 + Math.sin(time * 2.2) * 0.15;
    }
    statusLedMat.color.setHex(color);
    statusLedMat.emissive.setHex(color);
    statusLedMat.emissiveIntensity = intensity;
  }

  // ============================================================
  // 10. HUD 更新
  // ============================================================
  const PHASE_DUR = [0.2, 1.56, 1.73, 0.77, 0.96, 2.04, 1.88, 2.04, 0.63, 1.03, 2.07];
  const chartCssFont = getComputedStyle(document.body).fontFamily;
  let hudAccum = 0;
  let lastStateSeen = '';

  function phaseChipState(idx) {
    const st = sim.state;
    if (st === 'IDLE') return 'pending';
    if (st === 'DONE') return 'done';
    if (st === 'FAILED') {
      const fi = PHASE_INDEX[sim.failPhase] != null ? PHASE_INDEX[sim.failPhase] : 0;
      if (idx < fi) return 'done';
      if (idx === fi) return 'fail';
      return 'pending';
    }
    const cur = PHASE_INDEX[st];
    if (cur == null) return 'pending';
    if (idx < cur) return 'done';
    if (idx === cur) return (HOLD_STATES.has(st) ? 'active hold' : 'active');
    return 'pending';
  }

  function updateHUD(forceNow) {
    // 状态机提示
    const st = sim.state;
    if (st !== lastStateSeen) {
      lastStateSeen = st;
      if (sim.running) refreshRunningControls();
      // toast
      if (st === 'FAILED') {
        toastShownFor = 'FAILED';
        showToast('error', '⚠ 夹取失败：' + sim.failReason, 0);
      } else if (st === 'DONE') {
        toastShownFor = 'DONE';
        showToast('success', '✓ 夹取完成 · 物体已稳定放置到目标区', 5200);
      }
      // update chip classes immediately
      chipEls.forEach((el, idx) => {
        el.className = 'phase-chip ' + phaseChipState(idx);
      });
    }

    // 状态文字
    let label = st;
    let sub = STATE_SUBS[st] || '';
    let cls = '';
    if (st === 'IDLE') { label = '待机'; cls = ''; }
    else if (st === 'DONE') { label = '演示完成'; cls = 'done'; }
    else if (st === 'FAILED') { label = '夹取失败'; cls = 'fail'; sub = '夹持力不足 · 物体滑落'; }
    else if (PHASE_INDEX[st] != null) {
      label = PHASES[PHASE_INDEX[st]].label;
      if (HOLD_STATES.has(st)) cls = 'hold';
      else if (st === 'CLOSE' || st === 'RELEASE') cls = 'hold';
      else cls = 'active';
    }
    ui.stateLabel.textContent = label;
    ui.stateLabel.className = cls;
    ui.stateSub.textContent = sub;

    // 进度
    let progFrac = 0;
    let progClass = '';
    if (st === 'IDLE') progFrac = 0;
    else if (st === 'DONE') { progFrac = 1; progClass = 'done'; }
    else if (st === 'FAILED') {
      const fi = PHASE_INDEX[sim.failPhase] != null ? PHASE_INDEX[sim.failPhase] : 0;
      progFrac = (fi + 0.5) / PHASES.length;
      progClass = 'fail';
    } else {
      const idx = PHASE_INDEX[st];
      if (idx != null) {
        const dur = PHASE_DUR[idx] || 1.2;
        progFrac = (idx + clamp(sim.stateT / dur, 0, 1)) / PHASES.length;
      }
    }
    ui.progressFill.style.width = (progFrac * 100).toFixed(1) + '%';
    ui.progressFill.className = 'progress-fill ' + progClass;
    ui.progressLabel.textContent = Math.round(progFrac * 100) + '%';
    ui.simTimeLabel.textContent = 'T+ ' + sim.time.toFixed(1) + ' s';

    // 力传感器数字
    const fAvg = sim.forceAvg;
    const fL = sim.forceSensor[0];
    const fR = sim.forceSensor[1];
    ui.forceBig.innerHTML = fAvg.toFixed(2) + '<span>N</span>';
    let bigCls = '';
    if (sim.failed || (sim.slipping && sim.gripMode === 'force')) bigCls = 'fail';
    else if (sim.gripMode === 'force') bigCls = 'hold';
    ui.forceBig.className = 'big-num ' + bigCls;
    ui.forceL.textContent = fL.toFixed(2) + ' N';
    ui.forceR.textContent = fR.toFixed(2) + ' N';

    // 力条
    const fillPct = clamp((fAvg / 20) * 100, 0, 100);
    ui.gaugeFill.style.width = fillPct.toFixed(1) + '%';
    ui.gaugeFill.className = 'gauge-fill ' + (sim.failed ? 'fail' : (sim.gripMode === 'force' ? 'hold' : ''));

    // 夹持状态 pill
    let pillText = '等待夹持';
    let pillCls = 'neutral';
    if (sim.state === 'FAILED') { pillText = '夹取失败 · 物体滑落'; pillCls = 'warn'; }
    else if (sim.slipping) { pillText = '打滑警告 · 摩擦力不足'; pillCls = 'warn'; }
    else if (sim.gripMode === 'force') {
      if (sim.forceTarget < sim.minGripForce * 1.14) { pillText = '夹持力偏低'; pillCls = 'hold'; }
      else { pillText = '夹持稳定 · 力闭环调节中'; pillCls = 'ok'; }
    } else if (sim.state === 'CLOSE') { pillText = '闭合中 · 接触检测'; pillCls = 'ready'; }
    else if (sim.state === 'DONE') { pillText = '放置完成'; pillCls = 'ok'; }
    else if (sim.running) { pillText = '机械臂运动中'; pillCls = 'ready'; }
    ui.gripStatus.textContent = pillText;
    ui.gripStatus.className = 'pill ' + pillCls;

    const ratio = fAvg / Math.max(sim.minGripForce, 0.01);
    ui.marginVal.textContent = fAvg > 0.15 ? ratio.toFixed(1) + '×' : '—';
    ui.marginVal.style.color = fAvg > 0.15 && ratio < 1.2 ? '#ff7b86' : '';

    // 机械臂遥测
    const qDeg = sim.q.map((v) => (v * 180) / Math.PI);
    const errDeg = sim._jointErr.map((v) => (v * 180) / Math.PI);
    let maxErr = 0;
    for (let i = 0; i < 4; i++) {
      jVals[i].textContent = (qDeg[i] >= 0 ? '+' : '') + qDeg[i].toFixed(1) + '°';
      jErrs[i].textContent = '±' + Math.abs(errDeg[i]).toFixed(2) + '°';
      jErrs[i].classList.toggle('bad', Math.abs(errDeg[i]) > 0.5);
      if (Math.abs(errDeg[i]) > maxErr) maxErr = Math.abs(errDeg[i]);
    }
    ui.tcpPos.textContent =
      sim.toolPos[0].toFixed(3) + ', ' + sim.toolPos[1].toFixed(3) + ', ' + sim.toolPos[2].toFixed(3);
    ui.gapVal.textContent = (sim.gap * 1000).toFixed(1) + ' mm';
    const tv = Math.hypot(sim.toolVel[0], sim.toolVel[1], sim.toolVel[2]);
    ui.toolSpeed.textContent = tv.toFixed(3) + ' m/s';
    ui.jointErrMax.textContent = maxErr.toFixed(2) + '°';
    ui.contactVal.textContent = sim.lastContactCount + ' · ' + (sim.slip * 1000).toFixed(1) + 'mm';

    // 3D 力标签
    const showTag = sim.running || sim.state === 'FAILED';
    if (showTag) {
      const p = new THREE.Vector3(sim.toolPos[0], sim.toolPos[1] + 0.155, sim.toolPos[2]).project(camera);
      const sx = (p.x * 0.5 + 0.5) * window.innerWidth;
      const sy = (-p.y * 0.5 + 0.5) * window.innerHeight;
      if (p.z < 1 && sx > 0 && sx < window.innerWidth) {
        ui.forceTag.classList.add('visible');
        ui.forceTag.style.transform = `translate(-50%, -100%) translate(${sx.toFixed(1)}px, ${(sy - 4).toFixed(1)}px)`;
      } else {
        ui.forceTag.classList.remove('visible');
      }
      ui.forceTag.classList.remove('hold', 'fail');
      if (sim.failed || sim.slipping) ui.forceTag.classList.add('fail');
      else if (sim.gripMode === 'force') ui.forceTag.classList.add('hold');
      ui.forceTagVal.textContent = 'F = ' + fAvg.toFixed(1) + ' N';
    } else {
      ui.forceTag.classList.remove('visible');
    }
  }

  // ============================================================
  // 11. 主循环
  // ============================================================
  let lastFrame = performance.now();
  let simClock = 0;

  function animate(now) {
    requestAnimationFrame(animate);
    const realDt = Math.min((now - lastFrame) / 1000, 0.12);
    lastFrame = now;
    simClock += realDt;

    // 固定步长物理推进 (待机与完成状态保持静止, 不消耗时间)
    const simActive = !paused && sim.state !== 'IDLE' && sim.state !== 'DONE';
    if (simActive) {
      accumulator += realDt * uiSpeed;
      let steps = 0;
      const maxSteps = 40;
      while (accumulator >= FIXED_DT && steps < maxSteps) {
        sim.step(FIXED_DT);
        accumulator -= FIXED_DT;
        steps++;
      }
      if (accumulator > FIXED_DT * maxSteps) accumulator = 0;
      // 图表采样 (30Hz 仿真时间)
      if (sim.time - chart.lastSampleT >= 1 / 30) {
        chart.lastSampleT = sim.time;
        chart.data.push({ t: sim.time, f: sim.forceAvg });
        while (chart.data.length && chart.data[0].t < sim.time - 8.6) chart.data.shift();
      }
    }

    // 相机阻尼插值
    const camK = 1 - Math.exp(-realDt * 11);
    camCur.azim += (camGoal.azim - camCur.azim) * camK;
    camCur.elev += (camGoal.elev - camCur.elev) * camK;
    camCur.dist += (camGoal.dist - camCur.dist) * camK;
    camCur.target.lerp(camGoal.target, camK);
    const ce = Math.cos(camCur.elev);
    camera.position.set(
      camCur.target.x + camCur.dist * ce * Math.sin(camCur.azim),
      camCur.target.y + camCur.dist * Math.sin(camCur.elev),
      camCur.target.z + camCur.dist * ce * Math.cos(camCur.azim)
    );
    camera.lookAt(camCur.target);
    camera.updateMatrixWorld();

    // 场景同步
    syncArmVisuals();
    syncObjectVisual();
    updateLed(simClock);

    // HUD 节流刷新
    hudAccum += realDt;
    if (hudAccum >= 0.04) {
      hudAccum = 0;
      updateHUD();
      drawChart();
      refreshRunningControls();
    }

    renderer.render(scene, camera);
  }

  // 初始化界面
  resetAll('cube');
  setView('overview');
  requestAnimationFrame(animate);
})();
