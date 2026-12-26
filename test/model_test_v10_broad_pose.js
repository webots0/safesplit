/* v8_pure_base_v10 宽范围初始位姿 + 随机障碍物网页闭环测试
 * 30 组：每个高度带（y 0.06–0.66m 的 10 个 0.06m 带）各 3 组；x/z 覆盖可达桌面全区域；
 * 初始位姿经 IK 校验可达；页面随机布局会随机生成障碍物。
 * 运行:
 *   node test/model_test_v10_broad_pose.js
 */
const fs = require('fs');
const path = require('path');
const vm = require('vm');
const { chromium } = require('playwright');

const ROOT = path.resolve(__dirname, '..');
const BASE = process.env.TEST_BASE || 'http://127.0.0.1:7860';
const CONCURRENCY = Math.max(1, Number(process.env.CONCURRENCY || 3));
const VERSION = process.env.VERSION || 'v8_pure_base_v10';
const OUT_FILE = process.env.OUT_FILE || path.join(ROOT, 'test', 'random_init_30_broadpose_v8_pure_base_v10_report.json');

function makeRng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function loadRobotSim() {
  const ctx = { console, Math, setTimeout };
  ctx.window = ctx;
  vm.createContext(ctx);
  for (const f of ['js/math.js', 'js/physics.js', 'js/robot_v5.js']) {
    vm.runInContext(fs.readFileSync(path.join(ROOT, f), 'utf8'), ctx, { filename: f });
  }
  return new ctx.Robot.Simulator({ objectType: 'cube', manual: true });
}

function makeCases(count = 30) {
  const rnd = makeRng(2026122103);
  const sim = loadRobotSim();
  const ikErr = (x, y, z) => {
    const q = sim.solveIK([x, y, z]);
    const p = sim.fk(q).pos;
    return Math.hypot(p[0] - x, p[1] - y, p[2] - z);
  };
  const Y0 = 0.06, Y1 = 0.66, NB = 10;
  const inits = [];
  for (let i = 0; i < count; i++) {
    const band = i % NB; // 10 个高度带各出现 3 次
    const yLo = Y0 + (Y1 - Y0) * band / NB + 0.004;
    const yHi = Y0 + (Y1 - Y0) * (band + 1) / NB - 0.004;
    let picked = null;
    for (let t = 0; t < 3000; t++) {
      const x = -0.88 + (0.18 + 0.88) * rnd();
      const z = -0.41 + (0.41 + 0.41) * rnd();
      const y = yLo + (yHi - yLo) * rnd();
      const r = Math.hypot(x + 0.45, z);
      if (r < 0.20 || r > 0.64) continue;
      if (ikErr(x, y, z) > 0.002) continue;
      picked = { x: +x.toFixed(4), y: +y.toFixed(4), z: +z.toFixed(4), band };
      break;
    }
    if (!picked) throw new Error('failed to sample valid IK pose band ' + band);
    inits.push(picked);
  }
  const groups = [
    ...Array(12).fill('pick_standard'),
    ...Array(9).fill('pick_interior'),
    ...Array(9).fill('move_standard'),
  ];
  for (let i = groups.length - 1; i > 0; i--) {
    const j = Math.floor(rnd() * (i + 1));
    [groups[i], groups[j]] = [groups[j], groups[i]];
  }
  const cases = [];
  for (let i = 0; i < count; i++) {
    const g = groups[i];
    let c;
    if (g === 'pick_standard') c = { group: g, instr: '1', obj: [0.03, 0.0], place: [0.03, 0.20] };
    else if (g === 'pick_interior') c = { group: g, instr: '1', obj: [0.05, 0.10], place: [0.03, 0.20] };
    else c = { group: g, instr: '0', obj: [0.03, 0.0], place: [0.03, 0.20] };
    cases.push({ index: i + 1, init: inits[i], ...c });
  }
  return cases;
}

async function setInput(page, id, val) {
  await page.evaluate(({ id, val }) => {
    const el = document.getElementById(id);
    el.value = Number(val).toFixed(3);
    el.dispatchEvent(new Event('input', { bubbles: true }));
    el.dispatchEvent(new Event('change', { bubbles: true }));
  }, { id, val });
}
function parseVec(text) {
  const m = String(text || '').match(/\[([^\]]+)\]/);
  if (!m) return null;
  const vals = m[1].split(',').map((x) => parseFloat(x.trim()));
  return vals.every(Number.isFinite) ? vals : null;
}

async function runCase(page, c) {
  await page.selectOption('#instrSel', c.instr);
  await page.waitForTimeout(40);
  await page.selectOption('#speedSel', '0');
  if (await page.isChecked('#randomChk')) await page.uncheck('#randomChk');
  if (await page.isChecked('#randomInitChk')) await page.uncheck('#randomInitChk');
  if (await page.isChecked('#customObstacleChk')) await page.uncheck('#customObstacleChk');
  await setInput(page, 'manualObjX', c.obj[0]);
  await setInput(page, 'manualObjZ', c.obj[1]);
  await setInput(page, 'manualPlaceX', c.place[0]);
  await setInput(page, 'manualPlaceZ', c.place[1]);
  await setInput(page, 'manualInitX', c.init.x);
  await setInput(page, 'manualInitY', c.init.y);
  await setInput(page, 'manualInitZ', c.init.z);
  await page.click('#btnApplyLayout');
  await page.waitForTimeout(120);
  const resetLog = await page.evaluate(() => {
    const items = document.querySelectorAll('#logList .log-item');
    return items.length ? items[items.length - 1].textContent : '';
  });
  const uiInit = await page.evaluate(() => ({
    x: document.getElementById('manualInitX').value,
    y: document.getElementById('manualInitY').value,
    z: document.getElementById('manualInitZ').value,
  }));
  await page.click('#btnStart');
  await page.waitForFunction(() => {
    const t = (document.getElementById('kpiResult').textContent || '').trim();
    return t === '成功' || t === '失败';
  }, null, { timeout: 240000 });
  const res = await page.evaluate(() => ({
    result: document.getElementById('kpiResult').textContent.trim(),
    obj: document.getElementById('kpiObj').textContent.trim(),
    step: document.getElementById('kpiStep').textContent.trim(),
    time: document.getElementById('kpiTime').textContent.trim(),
    lastLog: (document.querySelector('#logList .log-item') || {}).textContent || '',
  }));
  const obj = parseVec(res.obj) || [NaN, NaN, NaN];
  const dist = Math.hypot(obj[0] - c.place[0], obj[2] - c.place[1]);
  const ok = res.result === '成功' && dist <= 0.055;
  return {
    case: c.index, group: c.group, init: c.init, ui_init_applied: uiInit, layout: { obj: c.obj, place: c.place },
    ok, result: res.result, dist_m: +dist.toFixed(4), obj_final: obj,
    steps: res.step, sim_time: res.time, reset_log: resetLog, end_log: res.lastLog,
  };
}

(async () => {
  const cases = makeCases(30);
  console.log('cases=', cases.map((c) => `${c.index}:${c.group}:y${c.init.band}`).join(','));
  const report = { created_at: new Date().toISOString(), version: VERSION, cases: cases.length, rows: [], errors: [] };
  const browser = await chromium.launch({
    headless: true,
    args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'],
  });
  const results = new Array(cases.length).fill(null);
  const errors = [];
  const worker = async (workerId) => {
    const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
    page.on('pageerror', (e) => errors.push(`w${workerId} pageerror: ${e.message}`));
    page.on('console', (m) => { if (m.type() === 'error') errors.push(`w${workerId} console: ${m.text()}`); });
    await page.goto(BASE + '/model-test.html', { waitUntil: 'domcontentloaded' });
    await page.waitForFunction((vid) => {
      const sel = document.getElementById('versionSel');
      return sel && Array.from(sel.options).some((o) => o.value === vid);
    }, VERSION, { timeout: 30000 });
    await page.selectOption('#versionSel', VERSION);
    await page.waitForTimeout(500);
    for (let i = workerId; i < cases.length; i += CONCURRENCY) {
      const c = cases[i];
      try {
        const row = await runCase(page, c);
        results[i] = row;
        console.log(`[${VERSION}] case ${c.index}/${cases.length} ${c.group} band=${c.init.band} y=${c.init.y} ${row.ok ? 'PASS' : 'FAIL'} ${row.result} dist=${row.dist_m} steps=${row.steps}`);
      } catch (e) {
        results[i] = { case: c.index, group: c.group, init: c.init, ok: false, result: 'ERROR', error: e.message };
        console.log(`[${VERSION}] case ${c.index}/${cases.length} ERROR ${e.message}`);
      }
      fs.writeFileSync(OUT_FILE, JSON.stringify({ ...report, rows: results.filter(Boolean), errors }, null, 2), 'utf8');
    }
    await page.close();
  };
  await Promise.all(Array.from({ length: Math.min(CONCURRENCY, cases.length) }, (_, k) => worker(k)));
  await browser.close();
  const rows = results.filter(Boolean);
  const passed = rows.filter((r) => r.ok).length;
  const byGroup = {};
  const byBand = {};
  for (const r of rows) {
    const g = byGroup[r.group] || { runs: 0, passed: 0 };
    g.runs++; if (r.ok) g.passed++; byGroup[r.group] = g;
    const b = r.init.band;
    const bb = byBand[b] || { runs: 0, passed: 0, ys: [] };
    bb.runs++; if (r.ok) bb.passed++; bb.ys.push(r.init.y); byBand[b] = bb;
  }
  for (const k of Object.keys(byGroup)) byGroup[k].rate = +(byGroup[k].passed / Math.max(1, byGroup[k].runs)).toFixed(4);
  for (const k of Object.keys(byBand)) {
    byBand[k].rate = +(byBand[k].passed / Math.max(1, byBand[k].runs)).toFixed(4);
    byBand[k].y_min = Math.min(...byBand[k].ys); byBand[k].y_max = Math.max(...byBand[k].ys); delete byBand[k].ys;
  }
  const dists = rows.filter((r) => typeof r.dist_m === 'number' && r.result !== 'ERROR').map((r) => r.dist_m);
  const summary = {
    created_at: report.created_at, version: VERSION, cases: rows.length, passed,
    rate: +(passed / Math.max(1, rows.length)).toFixed(4),
    by_group: byGroup, by_height_band: byBand,
    mean_dist_m: dists.length ? +(dists.reduce((a, b) => a + b, 0) / dists.length).toFixed(4) : null,
    errors, rows,
  };
  fs.writeFileSync(OUT_FILE, JSON.stringify(summary, null, 2), 'utf8');
  console.log('\nSUMMARY', JSON.stringify({ ...summary, rows: undefined }, null, 2));
  console.log('written ' + OUT_FILE);
})().catch((e) => { console.error('BROAD TEST FAILED:', e); process.exit(1); });
