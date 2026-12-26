/* 用测试模型网页对 v8_pure_base_full1000 做 50 组随机初始状态闭环测试。
 * 每组独立随机采样初始工具位姿，任务分布：
 *   - 20 组 pick 标准布局
 *   - 15 组 pick 内部物体布局
 *   - 15 组 move 标准布局
 * 需要先启动 server/infer_server.py --port 7860
 * 运行:
 *   node test/model_test_random_init_50_compare.js
 */
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');

const ROOT = path.resolve(__dirname, '..');
const BASE = process.env.TEST_BASE || 'http://127.0.0.1:7860';
const CONCURRENCY = Math.max(1, Number(process.env.CONCURRENCY || 3));
const VERSIONS = (process.env.VERSIONS || 'v8_pure_base_full1000')
  .split(',').map((s) => s.trim()).filter(Boolean);
const OUT_FILE = process.env.OUT_FILE || path.join(ROOT, 'test', 'random_init_50_pure_base_full1000_report.json');

function makeRng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function makeCases() {
  const rnd = makeRng(2026122101);
  const inits = Array.from({ length: 50 }, () => ({
    x: -0.28 + 0.22 * rnd(),
    y: 0.24 + 0.16 * rnd(),
    z: -0.148 + 0.296 * rnd(),
  }));
  const groups = [
    ...Array(20).fill('pick_standard'),
    ...Array(15).fill('pick_interior'),
    ...Array(15).fill('move_standard'),
  ];
  // 固定种子洗牌，避免同任务组连续排列带来的系统偏差
  for (let i = groups.length - 1; i > 0; i--) {
    const j = Math.floor(rnd() * (i + 1));
    [groups[i], groups[j]] = [groups[j], groups[i]];
  }
  const cases = [];
  for (let i = 0; i < 50; i++) {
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
  if (await page.isChecked('#randomChk')) await page.uncheck('#randomChk');
  if (await page.isChecked('#randomInitChk')) await page.uncheck('#randomInitChk');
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
    case: c.index, group: c.group, init: c.init, layout: { obj: c.obj, place: c.place },
    ok, result: res.result, dist_m: +dist.toFixed(4), obj_final: obj,
    steps: res.step, sim_time: res.time, reset_log: resetLog, end_log: res.lastLog,
  };
}

async function runVersion(version, cases) {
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
    }, version, { timeout: 30000 });
    await page.selectOption('#versionSel', version);
    await page.waitForTimeout(500);
    await page.selectOption('#speedSel', '0');
    for (let i = workerId; i < cases.length; i += CONCURRENCY) {
      const c = cases[i];
      try {
        const row = await runCase(page, c);
        results[i] = row;
        console.log(`[${version}] case ${c.index}/${cases.length} ${c.group} ${row.ok ? 'PASS' : 'FAIL'} ${row.result} dist=${row.dist_m} steps=${row.steps}`);
      } catch (e) {
        results[i] = { case: c.index, group: c.group, init: c.init, ok: false, result: 'ERROR', error: e.message };
        console.log(`[${version}] case ${c.index}/${cases.length} ${c.group} ERROR ${e.message}`);
      }
    }
    await page.close();
  };
  await Promise.all(Array.from({ length: Math.min(CONCURRENCY, cases.length) }, (_, k) => worker(k)));
  await browser.close();
  const rows = results.filter(Boolean);
  const byGroup = {};
  for (const r of rows) {
    const g = byGroup[r.group] || { runs: 0, passed: 0 };
    g.runs++;
    if (r.ok) g.passed++;
    byGroup[r.group] = g;
  }
  for (const k of Object.keys(byGroup)) byGroup[k].rate = +(byGroup[k].passed / byGroup[k].runs).toFixed(4);
  const totalPassed = rows.filter((r) => r.ok).length;
  return {
    version, runs: rows.length, passed: totalPassed,
    rate: +(totalPassed / Math.max(1, rows.length)).toFixed(4),
    by_group: byGroup, errors, rows,
  };
}

(async () => {
  const cases = makeCases();
  console.log('cases=', cases.map((c) => `${c.index}:${c.group}`).join(','));
  const report = { created_at: new Date().toISOString(), versions: {}, cases: cases.length, concurrency: CONCURRENCY };
  for (const v of VERSIONS) {
    console.log(`\n=== VERSION ${v} ===`);
    const t0 = Date.now();
    const r = await runVersion(v, cases);
    r.seconds = +((Date.now() - t0) / 1000).toFixed(1);
    report.versions[v] = r;
    console.log(`=== ${v}: ${r.passed}/${r.runs} (${(100 * r.rate).toFixed(1)}%) ${r.seconds}s ===`);
    fs.writeFileSync(OUT_FILE, JSON.stringify(report, null, 2), 'utf8');
  }
  console.log('\nSUMMARY');
  for (const v of VERSIONS) {
    const r = report.versions[v];
    console.log(`${v}: ${r.passed}/${r.runs} (${(100 * r.rate).toFixed(1)}%) groups=${JSON.stringify(r.by_group)}`);
  }
  console.log('written ' + OUT_FILE);
})().catch((e) => { console.error('COMPARE FAILED:', e); process.exit(1); });
