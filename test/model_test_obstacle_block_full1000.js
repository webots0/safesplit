/* v8_pure_base_full1000 路径阻挡障碍物闭环测试
 * 每个 case 在目标与放置区连线中点放一个自定义障碍物，测试模型能否完成任务；
 * 页面同时用 AABB 近似统计末端夹爪/物体是否穿过障碍物（仅评估，不改变物理）。
 * 需要先启动 server/infer_server.py --port 7860
 * 运行:
 *   node test/model_test_obstacle_block_full1000.js
 */
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');

const ROOT = path.resolve(__dirname, '..');
const BASE = process.env.TEST_BASE || 'http://127.0.0.1:7860';
const CONCURRENCY = Math.max(1, Number(process.env.CONCURRENCY || 3));
const VERSION = process.env.VERSION || 'v8_pure_base_full1000';
const OUT_FILE = process.env.OUT_FILE || path.join(ROOT, 'test', 'obstacle_block_pure_base_full1000_report.json');

function makeRng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function makeCases() {
  const rnd = makeRng(2026122102);
  const inits = Array.from({ length: 20 }, () => ({
    x: -0.28 + 0.22 * rnd(),
    y: 0.24 + 0.16 * rnd(),
    z: -0.148 + 0.296 * rnd(),
  }));
  const groups = [...Array(10).fill('pick_standard'), ...Array(10).fill('move_standard')];
  for (let i = groups.length - 1; i > 0; i--) {
    const j = Math.floor(rnd() * (i + 1));
    [groups[i], groups[j]] = [groups[j], groups[i]];
  }
  const cases = [];
  for (let i = 0; i < 20; i++) {
    const g = groups[i];
    const c = g === 'pick_standard'
      ? { group: g, instr: '1', obj: [0.03, 0.0], place: [0.03, 0.20] }
      : { group: g, instr: '0', obj: [0.03, 0.0], place: [0.03, 0.20] };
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

function parseObsKpi(text) {
  const m = String(text || '').match(/碰撞步=(\d+)\s*·\s*最小净空=([^m]+)m/);
  if (!m) return { hit_steps: null, min_clearance_m: null };
  const mc = m[2].trim();
  return { hit_steps: Number(m[1]), min_clearance_m: mc === '-' ? null : Number(mc) };
}

async function runCase(page, c) {
  await page.selectOption('#instrSel', c.instr);
  await page.waitForTimeout(40);
  await page.selectOption('#speedSel', '0');
  if (await page.isChecked('#randomChk')) await page.uncheck('#randomChk');
  if (await page.isChecked('#randomInitChk')) await page.uncheck('#randomInitChk');
  await setInput(page, 'manualObjX', c.obj[0]);
  await setInput(page, 'manualObjZ', c.obj[1]);
  await setInput(page, 'manualPlaceX', c.place[0]);
  await setInput(page, 'manualPlaceZ', c.place[1]);
  await setInput(page, 'manualInitX', c.init.x);
  await setInput(page, 'manualInitY', c.init.y);
  await setInput(page, 'manualInitZ', c.init.z);
  // 路径阻挡障碍物：放在目标与放置区连线中点
  const ox = (c.obj[0] + c.place[0]) / 2;
  const oz = (c.obj[1] + c.place[1]) / 2;
  const ozp = c.place[1] - c.obj[1];
  const oxp = c.place[0] - c.obj[0];
  const alongZ = Math.abs(ozp) >= Math.abs(oxp);
  await page.evaluate(({ ox, oz, w, d, h }) => {
    document.getElementById('customObsX').value = ox.toFixed(3);
    document.getElementById('customObsZ').value = oz.toFixed(3);
    document.getElementById('customObsW').value = w.toFixed(3);
    document.getElementById('customObsD').value = d.toFixed(3);
    document.getElementById('customObsH').value = h.toFixed(3);
    document.getElementById('customObstacleChk').checked = true;
  }, { ox, oz, w: alongZ ? 0.16 : 0.05, d: alongZ ? 0.05 : 0.16, h: 0.18 });
  await page.click('#btnApplyObstacle');
  await page.waitForTimeout(100);
  const resetLog = await page.evaluate(() => {
    const items = document.querySelectorAll('#logList .log-item');
    return items.length ? items[items.length - 1].textContent : '';
  });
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
    obsKpi: document.getElementById('kpiObs').textContent.trim(),
    lastLog: (document.querySelector('#logList .log-item') || {}).textContent || '',
  }));
  const obj = parseVec(res.obj) || [NaN, NaN, NaN];
  const dist = Math.hypot(obj[0] - c.place[0], obj[2] - c.place[1]);
  const ok = res.result === '成功' && dist <= 0.055;
  const obs = parseObsKpi(res.obsKpi);
  return {
    case: c.index, group: c.group, init: c.init, layout: { obj: c.obj, place: c.place },
    obstacle: { x: ox, z: oz, w: alongZ ? 0.16 : 0.05, d: alongZ ? 0.05 : 0.16, h: 0.18 },
    ok, result: res.result, dist_m: +dist.toFixed(4), obj_final: obj,
    steps: res.step, sim_time: res.time,
    obstacle_hit_steps: obs.hit_steps, min_clearance_m: obs.min_clearance_m,
    reset_log: resetLog, end_log: res.lastLog,
  };
}

(async () => {
  const cases = makeCases();
  console.log('cases=', cases.map((c) => `${c.index}:${c.group}`).join(','));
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
        console.log(`[${VERSION}] case ${c.index}/${cases.length} ${c.group} ${row.ok ? 'PASS' : 'FAIL'} ${row.result} dist=${row.dist_m} obsHit=${row.obstacle_hit_steps} minClear=${row.min_clearance_m} steps=${row.steps}`);
      } catch (e) {
        results[i] = { case: c.index, group: c.group, ok: false, result: 'ERROR', error: e.message };
        console.log(`[${VERSION}] case ${c.index}/${cases.length} ${c.group} ERROR ${e.message}`);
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
  for (const r of rows) {
    const g = byGroup[r.group] || { runs: 0, passed: 0, collision_runs: 0 };
    g.runs++;
    if (r.ok) g.passed++;
    if ((r.obstacle_hit_steps || 0) > 0) g.collision_runs++;
    byGroup[r.group] = g;
  }
  for (const k of Object.keys(byGroup)) byGroup[k].rate = +(byGroup[k].passed / Math.max(1, byGroup[k].runs)).toFixed(4);
  const collisionRuns = rows.filter((r) => (r.obstacle_hit_steps || 0) > 0).length;
  const passNoHit = rows.filter((r) => r.ok && !((r.obstacle_hit_steps || 0) > 0)).length;
  const dists = rows.filter((r) => typeof r.dist_m === 'number' && r.result !== 'ERROR').map((r) => r.dist_m);
  const summary = {
    created_at: report.created_at,
    version: VERSION,
    cases: rows.length,
    passed,
    rate: +(passed / Math.max(1, rows.length)).toFixed(4),
    by_group: byGroup,
    collision_runs: collisionRuns,
    passed_without_obstacle_intersection: passNoHit,
    mean_dist_m: dists.length ? +(dists.reduce((a, b) => a + b, 0) / dists.length).toFixed(4) : null,
    errors,
    rows,
  };
  fs.writeFileSync(OUT_FILE, JSON.stringify(summary, null, 2), 'utf8');
  console.log('\nSUMMARY', JSON.stringify({ ...summary, rows: undefined }, null, 2));
  console.log('written ' + OUT_FILE);
})().catch((e) => { console.error('OBSTACLE TEST FAILED:', e); process.exit(1); });
