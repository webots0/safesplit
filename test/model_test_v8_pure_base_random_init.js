/* v8_pure_base 多组随机初始状态闭环验证。
 * 每组测试都会重新 reset，页面随机采样 S0–S9 分区与分区内连续 x/y/z 初始工具位姿，
 * 运行完整 pick/move 任务，统计任务成功率与物体最终落点距放置区中心误差。
 *
 * 需要先启动最新 server/infer_server.py --port 7860
 * 运行:
 *   node test/model_test_v8_pure_base_random_init.js
 */
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');

const ROOT = path.resolve(__dirname, '..');
const BASE = process.env.TEST_BASE || 'http://127.0.0.1:7860';
const VERSION = process.env.TEST_VERSION || 'v8_pure_base';
const SCALE = Number(process.env.N || 1);

const GROUPS = [
  { name: 'pick_standard_rand_init', instr: '1', obj: [0.03, 0.0], place: [0.03, 0.20], randomLayout: false, runs: 8 * SCALE },
  { name: 'pick_interior_rand_init', instr: '1', obj: [0.05, 0.10], place: [0.03, 0.20], randomLayout: false, runs: 6 * SCALE },
  { name: 'move_standard_rand_init', instr: '0', obj: [0.03, 0.0], place: [0.03, 0.20], randomLayout: false, runs: 6 * SCALE },
  { name: 'pick_random_layout_rand_init', instr: '1', randomLayout: true, runs: 5 * SCALE },
];

function parseVec(text) {
  const m = String(text || '').match(/\[([^\]]+)\]/);
  if (!m) return null;
  const vals = m[1].split(',').map((x) => parseFloat(x.trim()));
  return vals.every(Number.isFinite) ? vals : null;
}

async function setInput(page, id, val) {
  await page.evaluate(({ id, val }) => {
    const el = document.getElementById(id);
    el.value = Number(val).toFixed(3);
    el.dispatchEvent(new Event('input', { bubbles: true }));
    el.dispatchEvent(new Event('change', { bubbles: true }));
  }, { id, val });
}

(async () => {
  const browser = await chromium.launch({ headless: true, args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('console', (m) => { if (m.type() === 'error') errors.push('console: ' + m.text()); });
  await page.goto(BASE + '/model-test.html', { waitUntil: 'domcontentloaded' });
  await page.waitForFunction((vid) => {
    const sel = document.getElementById('versionSel');
    return sel && Array.from(sel.options).some((o) => o.value === vid);
  }, VERSION, { timeout: 20000 });
  await page.selectOption('#versionSel', VERSION);
  await page.waitForTimeout(400);
  await page.selectOption('#speedSel', '0');

  const report = { created_at: new Date().toISOString(), version: VERSION, groups: [] };
  let total = 0, passed = 0;

  for (const g of GROUPS) {
    await page.selectOption('#instrSel', g.instr);
    await page.waitForTimeout(80);
    if (g.randomLayout) {
      if (!(await page.isChecked('#randomChk'))) await page.check('#randomChk');
    } else {
      if (await page.isChecked('#randomChk')) await page.uncheck('#randomChk');
      await setInput(page, 'manualObjX', g.obj[0]);
      await setInput(page, 'manualObjZ', g.obj[1]);
      await setInput(page, 'manualPlaceX', g.place[0]);
      await setInput(page, 'manualPlaceZ', g.place[1]);
      await page.click('#btnApplyLayout');
      await page.waitForTimeout(120);
    }
    // 每次 reset 都会重新随机采样初始状态（S0–S9 分区 + 分区内连续 x/y/z）
    if (!(await page.isChecked('#randomInitChk'))) {
      await page.check('#randomInitChk');
      await page.waitForTimeout(80);
    }
    const rows = [];
    for (let i = 0; i < g.runs; i++) {
      await page.click('#btnReset');
      await page.waitForTimeout(120);
      const resetInfo = await page.evaluate(() => {
        const items = document.querySelectorAll('#logList .log-item');
        const last = items.length ? items[items.length - 1].textContent : '';
        return {
          resetLog: last,
          objX: parseFloat(document.getElementById('manualObjX').value),
          objZ: parseFloat(document.getElementById('manualObjZ').value),
          placeX: parseFloat(document.getElementById('manualPlaceX').value),
          placeZ: parseFloat(document.getElementById('manualPlaceZ').value),
        };
      });
      await page.click('#btnStart');
      await page.waitForFunction(() => {
        const t = (document.getElementById('kpiResult').textContent || '').trim();
        return t === '成功' || t === '失败';
      }, null, { timeout: 180000 });
      const res = await page.evaluate(() => ({
        result: document.getElementById('kpiResult').textContent.trim(),
        obj: document.getElementById('kpiObj').textContent.trim(),
        step: document.getElementById('kpiStep').textContent.trim(),
        time: document.getElementById('kpiTime').textContent.trim(),
        lastLog: (document.querySelector('#logList .log-item') || {}).textContent || '',
      }));
      const obj = parseVec(res.obj) || [NaN, NaN, NaN];
      const dist = Math.hypot(obj[0] - resetInfo.placeX, obj[2] - resetInfo.placeZ);
      const ok = res.result === '成功' && dist <= 0.055;
      total++; if (ok) passed++;
      const row = {
        run: i + 1, ok, result: res.result, dist_m: +dist.toFixed(4),
        obj_final: obj, layout_obj: [resetInfo.objX, resetInfo.objZ],
        layout_place: [resetInfo.placeX, resetInfo.placeZ],
        steps: res.step, time: res.time, reset_log: resetInfo.resetLog,
        end_log: res.lastLog,
      };
      rows.push(row);
      console.log(`  ${ok ? 'PASS' : 'FAIL'} ${g.name} #${i + 1}: ${res.result} dist=${dist.toFixed(4)}m steps=${res.step} t=${res.time} | ${resetInfo.resetLog.slice(0, 130)}`);
    }
    const nPass = rows.filter((r) => r.ok).length;
    const dists = rows.map((r) => r.dist_m).filter(Number.isFinite);
    const meanDist = dists.reduce((a, b) => a + b, 0) / Math.max(1, dists.length);
    report.groups.push({
      name: g.name, runs: rows.length, passed: nPass,
      success_rate: +(nPass / Math.max(1, rows.length)).toFixed(4),
      mean_final_dist_m: +meanDist.toFixed(4), rows,
    });
    console.log(`== ${g.name}: ${nPass}/${rows.length} (${(100 * nPass / Math.max(1, rows.length)).toFixed(1)}%) mean_dist=${meanDist.toFixed(4)}m`);
  }
  report.total = total; report.passed = passed;
  report.success_rate = +(passed / Math.max(1, total)).toFixed(4);
  if (errors.length) { report.page_errors = errors; console.error('PAGE ERRORS:', errors.join(' | ')); }
  const outDir = path.join(ROOT, 'training_v8_pure_base', 'outputs', 'eval');
  fs.mkdirSync(outDir, { recursive: true });
  const outFile = path.join(outDir, 'closed_loop_random_init_' + String(VERSION).replace(/[^a-zA-Z0-9_-]/g, '_') + '.json');
  fs.writeFileSync(outFile, JSON.stringify(report, null, 2), 'utf8');
  console.log(`\nTOTAL: ${passed}/${total} (${(100 * passed / Math.max(1, total)).toFixed(1)}%)`);
  console.log('written ' + outFile);
  await browser.close();
  if (errors.length) process.exit(1);
})().catch((e) => { console.error('RANDOM-INIT TEST FAILED:', e.message); process.exit(1); });
