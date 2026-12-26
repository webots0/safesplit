/* v8_pure_base 闭环验证：在测试网页手动布局上运行完整 pick / move 任务并读取最终结果。
 * 需要先启动最新 server/infer_server.py --port 7860
 * 运行:
 *   node test/model_test_v8_pure_base_closed_loop.js
 */
const path = require('path');
const { chromium } = require('playwright');

const BASE = process.env.TEST_BASE || 'http://127.0.0.1:7860';
const VERSION = process.env.TEST_VERSION || 'v8_pure_base';

const CASES = [
  { name: 'pick (0.03,0)->(0.03,0.20)', instr: '1', obj: [0.03, 0.0], place: [0.03, 0.20] },
  { name: 'pick (0.05,0.10)->(0.03,0.20)', instr: '1', obj: [0.05, 0.10], place: [0.03, 0.20] },
  { name: 'move (0.03,0)->(0.03,0.20)', instr: '0', obj: [0.03, 0.0], place: [0.03, 0.20] },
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
  await page.waitForFunction(() => {
    const sel = document.getElementById('versionSel');
    return sel && Array.from(sel.options).some((o) => o.value === 'v8_pure_base');
  }, null, { timeout: 20000 });
  await page.selectOption('#versionSel', VERSION);
  await page.waitForTimeout(400);
  await page.selectOption('#speedSel', '0');

  let allOk = true;
  for (const c of CASES) {
    // 先选指令（会触发 reset），再设置手动布局/初始状态
    await page.selectOption('#instrSel', c.instr);
    await page.waitForTimeout(200);
    if (await page.isChecked('#randomChk')) await page.uncheck('#randomChk');
    await setInput(page, 'manualObjX', c.obj[0]);
    await setInput(page, 'manualObjZ', c.obj[1]);
    await setInput(page, 'manualPlaceX', c.place[0]);
    await setInput(page, 'manualPlaceZ', c.place[1]);
    if (await page.isChecked('#randomInitChk')) {
      await page.uncheck('#randomInitChk');
      await page.waitForTimeout(100);
    }
    await setInput(page, 'manualInitX', -0.17);
    await setInput(page, 'manualInitY', 0.32);
    await setInput(page, 'manualInitZ', 0.0);
    await page.click('#btnApplyInit');
    await page.waitForTimeout(250);
    // 确认布局实际生效
    const applied = await page.evaluate(() => ({
      objX: parseFloat(document.getElementById('manualObjX').value),
      objZ: parseFloat(document.getElementById('manualObjZ').value),
      placeX: parseFloat(document.getElementById('manualPlaceX').value),
      placeZ: parseFloat(document.getElementById('manualPlaceZ').value),
    }));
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
    const dist = Math.hypot(obj[0] - applied.placeX, obj[2] - applied.placeZ);
    const ok = res.result === '成功' && dist <= 0.055;
    if (!ok) allOk = false;
    console.log(`${ok ? 'PASS' : 'FAIL'} | ${c.name} | layout obj(${applied.objX},${applied.objZ}) place(${applied.placeX},${applied.placeZ}) | ${res.result} | obj=${res.obj} | dist=${dist.toFixed(4)} m | steps=${res.step} t=${res.time}`);
    console.log('     ' + res.lastLog.slice(0, 260));
  }
  if (errors.length) {
    console.error('PAGE ERRORS:', errors.join(' | '));
    allOk = false;
  }
  await browser.close();
  if (!allOk) process.exit(1);
  console.log('\nALL V8_PURE_BASE CLOSED-LOOP CASES PASSED');
})().catch((e) => { console.error('CLOSED-LOOP TEST FAILED:', e.message); process.exit(1); });
