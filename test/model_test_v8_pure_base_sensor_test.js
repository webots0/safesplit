/* v8_pure_base_sensor 纯模型回归测试（base+TRANSPORT+抓取接近/下降学习分支）（双框输入直接输出动作，无 goal/坐标反投影/伺服分支；预测2步/执行2步）
 * 需要先启动最新 server/infer_server.py --port 7860
 * 运行:
 *   node test/model_test_v8_pure_base_sensor_test.js
 */
const http = require('http');
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');

const ROOT = path.resolve(__dirname, '..');
const BASE = process.env.TEST_BASE || 'http://127.0.0.1:7860';
function assert(cond, msg) { if (!cond) throw new Error('ASSERT FAILED: ' + msg); console.log('  ✓ ' + msg); }

function apiJson(method, urlPath, body) {
  return new Promise((resolve, reject) => {
    const data = body ? Buffer.from(JSON.stringify(body)) : null;
    const req = http.request(BASE + urlPath, {
      method,
      headers: data ? { 'Content-Type': 'application/json', 'Content-Length': data.length } : {},
    }, (res) => {
      let buf = '';
      res.on('data', (c) => { buf += c; });
      res.on('end', () => {
        try {
          const obj = JSON.parse(buf);
          if (res.statusCode >= 400) reject(new Error(`${res.statusCode}: ${buf.slice(0, 400)}`));
          else resolve(obj);
        } catch (e) { reject(new Error('bad json: ' + buf.slice(0, 300))); }
      });
    });
    req.on('error', reject);
    if (data) req.write(data);
    req.end();
  });
}

function loadStepPayload(epId, lMax) {
  const out = [];
  for (let i = 0; i < 12; i++) {
    const p = path.join(ROOT, 'dataset_v8', 'episodes', epId, 'frames', 'cam0', String(i).padStart(6, '0') + '.png');
    out.push('data:image/png;base64,' + fs.readFileSync(p).toString('base64'));
  }
  const dec = JSON.parse(fs.readFileSync(path.join(ROOT, 'dataset_v8', 'episodes', epId, 'decisions.json'), 'utf8'));
  const st = dec.arrays.states[dec.timeline.task_start_frame];
  return {
    frames: out, instruction_id: dec.instruction_id,
    action_hist: Array.from({ length: lMax }, () => new Array(9).fill(0)),
    hist_mask: new Array(lMax).fill(0),
    state_hist: Array.from({ length: 12 }, () => st.slice()),
  };
}

(async () => {
  console.log('== 后端 /api/info 与 v8_pure_base_sensor 推理 ==');
  const info = await apiJson('GET', '/api/info');
  assert(info.ok === true, '/api/info 正常');
  const vids = (info.versions || []).map((v) => v.id);
  assert(vids.includes('v8_pure_base_sensor'), 'versions 包含 v8_pure_base_sensor: ' + vids.join(','));
  const vp = info.versions.find((v) => v.id === 'v8_pure_base_sensor');
  assert(vp.dataset_dir === 'dataset_v8', 'v8_pure_base_sensor dataset_dir=dataset_v8');
  assert(vp.num_views === 1 && vp.input_size === 128 && vp.l_max === 160, 'v8_pure_base_sensor 1×128 / L_MAX=160');
  assert(vp.action_horizon === 2 && vp.exec_horizon === 2 && vp.rolling_horizon === true && vp.two_box === true && vp.pure === true, 'v8_pure_base_sensor action_horizon=2 / exec_horizon=2 / rolling=true / two_box=true / pure=true');
  assert(vp.use_servo === false, 'v8_pure_base_sensor 不使用坐标伺服分支');
  assert(String(vp.model1_checkpoint).includes('training_v8_2box') && String(vp.model1_checkpoint).includes('model1_2box'), 'v8_pure_base_sensor model1 权重为双框模型 1');
  assert(String(vp.model2_checkpoint).includes('training_v8_pure_base_sensor') && String(vp.model2_checkpoint).includes('model2_pure_base'), 'v8_pure_base_sensor model2 权重为 22 维状态纯模型 2');

  const payload = loadStepPayload('ep_000001', 160);
  payload.version = 'v8_pure_base_sensor';
  payload.force_model2 = true;
  const res = await apiJson('POST', '/api/step', payload);
  assert(res.ok === true && res.version === 'v8_pure_base_sensor' && res.input_size === 128 && res.l_max === 160, 'v8_pure_base_sensor /api/step 正常');
  assert(res.safety.length === 12 && res.safety[0].length === 5, 'v8_pure_base_sensor safety [12,5]');
  assert(res.two_box === true && Array.isArray(res.bbox_grasp) && res.bbox_grasp.length === 4 && Array.isArray(res.bbox_place) && res.bbox_place.length === 4, 'v8_pure_base_sensor 返回 bbox_grasp[4] 与 bbox_place[4]');
  assert(!('goal' in res), 'v8_pure_base_sensor 响应不包含 goal 派生向量');
  assert(res.chunk && res.chunk.length === 2, 'v8_pure_base_sensor chunk 长度=2 步: ' + (res.chunk && res.chunk.length));
  assert(res.action && res.action.action9.length === 9, 'v8_pure_base_sensor action9 有效');
  assert(res.chunk.every((c) => c.action9.length === 9 && c.action9.every(Number.isFinite)), 'v8_pure_base_sensor 2 步动作块数值有效');

  console.log('== 网页 v8_pure_base_sensor 选择、渲染与滚动时域显示 ==');
  const browser = await chromium.launch({ headless: true, args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('console', (m) => { if (m.type() === 'error') errors.push('console: ' + m.text()); });
  await page.goto(BASE + '/model-test.html', { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => {
    const sel = document.getElementById('versionSel');
    return sel && Array.from(sel.options).some((o) => o.value === 'v8_pure_base_sensor');
  }, null, { timeout: 20000 });
  await page.selectOption('#versionSel', 'v8_pure_base_sensor');
  await page.waitForTimeout(900);
  let ui = await page.evaluate(() => ({
    version: document.getElementById('versionSel').value,
    camTag: document.getElementById('camTag').textContent,
    canvasW: document.getElementById('camCanvas').width,
    modelInfo: document.getElementById('modelInfo').textContent,
    initDisplay: getComputedStyle(document.getElementById('initStatePanel')).display,
    layoutDisplay: getComputedStyle(document.getElementById('layoutPanel')).display,
  }));
  assert(ui.version === 'v8_pure_base_sensor', '页面可切换到 v8_pure_base_sensor');
  assert(ui.canvasW === 128 && ui.camTag.includes('绕竖直轴随底座同步'), 'v8_pure_base_sensor 128×128 相机与旋转标签正常');
  assert(ui.modelInfo.includes('v8_pure_base_sensor') || ui.modelInfo.includes('纯模型'), 'v8_pure_base_sensor 模型信息显示');
  assert(ui.initDisplay !== 'none' && ui.layoutDisplay !== 'none', 'v8_pure_base_sensor 初始状态与场景布局面板可用');

  await page.click('#btnStep');
  await page.waitForFunction(() => document.getElementById('kpiStep').textContent.startsWith('1 /'), null, { timeout: 60000 });
  ui = await page.evaluate(() => ({
    kpiStep: document.getElementById('kpiStep').textContent,
    rows: document.querySelectorAll('#chunkTable tbody tr').length,
    log: document.getElementById('logList').textContent,
    infer: document.getElementById('inferBadge').textContent,
    bboxText: document.getElementById('bboxText').textContent,
  }));
  assert(ui.kpiStep.startsWith('1 /'), 'v8_pure_base_sensor 单步执行成功: ' + ui.kpiStep);
  assert(ui.rows === 2, 'v8_pure_base_sensor 动作块表显示 2 行: ' + ui.rows);
  assert(ui.log.includes('gate=') && ui.infer.includes('ms'), 'v8_pure_base_sensor 推理状态正常');
  assert(ui.bboxText.includes('放置') || ui.bboxText.includes('two-box'), 'v8_pure_base_sensor bbox 面板显示抓取框与放置框: ' + ui.bboxText.slice(0, 80));
  assert(!ui.log.includes('推理请求失败'), 'v8_pure_base_sensor 网页推理成功');
  assert(errors.length === 0, '无 JS / 控制台错误' + (errors.length ? ': ' + errors.join(' | ') : ''));
  console.log('\nALL MODEL TEST V8_PURE_BASE_SENSOR TESTS PASSED');
  await browser.close();
})().catch((e) => { console.error('\nTEST FAILED:', e.message); process.exit(1); });
