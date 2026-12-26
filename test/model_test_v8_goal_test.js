/* v8_goal 回归测试（模型1 双框 + 模型2 TRANSPORT 目标伺服分支 goal[3]，预测 2 步 / 执行 2 步）
 * 需要先启动最新 server/infer_server.py --port 7860
 * 运行:
 *   node test/model_test_v8_goal_test.js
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
  console.log('== 后端 /api/info 与 v8_goal 推理 ==');
  const info = await apiJson('GET', '/api/info');
  assert(info.ok === true, '/api/info 正常');
  const vids = (info.versions || []).map((v) => v.id);
  assert(vids.includes('v8_goal'), 'versions 包含 v8_goal: ' + vids.join(','));
  const vg = info.versions.find((v) => v.id === 'v8_goal');
  assert(vg.dataset_dir === 'dataset_v8', 'v8_goal dataset_dir=dataset_v8');
  assert(vg.num_views === 1 && vg.input_size === 128 && vg.l_max === 160, 'v8_goal 1×128 / L_MAX=160');
  assert(vg.action_horizon === 2 && vg.exec_horizon === 2 && vg.rolling_horizon === true && vg.two_box === true && vg.use_servo === true, 'v8_goal action_horizon=2 / exec_horizon=2 / rolling=true / two_box=true / use_servo=true');
  assert(vg.goal_dim === 3, 'v8_goal goal_dim=3');
  assert(String(vg.model1_checkpoint).includes('training_v8_2box') && String(vg.model1_checkpoint).includes('model1_2box'), 'v8_goal model1 权重为双框模型 1');
  assert(String(vg.model2_checkpoint).includes('training_v8_goal') && String(vg.model2_checkpoint).includes('model2_goal'), 'v8_goal model2 权重为 goal 模型 2');

  const payload = loadStepPayload('ep_000001', 160);
  payload.version = 'v8_goal';
  payload.force_model2 = true;
  const res = await apiJson('POST', '/api/step', payload);
  assert(res.ok === true && res.version === 'v8_goal' && res.input_size === 128 && res.l_max === 160, 'v8_goal /api/step 正常');
  assert(res.safety.length === 12 && res.safety[0].length === 5, 'v8_goal safety [12,5]');
  assert(res.two_box === true && Array.isArray(res.bbox_grasp) && res.bbox_grasp.length === 4 && Array.isArray(res.bbox_place) && res.bbox_place.length === 4, 'v8_goal 返回 bbox_grasp[4] 与 bbox_place[4]');
  assert(Array.isArray(res.goal) && res.goal.length === 3 && res.goal.every(Number.isFinite), 'v8_goal 返回 goal[3]: ' + JSON.stringify(res.goal));
  assert(res.chunk && res.chunk.length === 2, 'v8_goal chunk 长度=2 步: ' + (res.chunk && res.chunk.length));
  assert(res.action && res.action.action9.length === 9, 'v8_goal action9 有效');
  assert(res.chunk.every((c) => c.action9.length === 9 && c.action9.every(Number.isFinite)), 'v8_goal 2 步动作块数值有效');

  console.log('== 网页 v8_goal 选择、渲染与滚动时域显示 ==');
  const browser = await chromium.launch({ headless: true, args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('console', (m) => { if (m.type() === 'error') errors.push('console: ' + m.text()); });
  await page.goto(BASE + '/model-test.html', { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => {
    const sel = document.getElementById('versionSel');
    return sel && Array.from(sel.options).some((o) => o.value === 'v8_goal');
  }, null, { timeout: 20000 });
  await page.selectOption('#versionSel', 'v8_goal');
  await page.waitForTimeout(900);
  let ui = await page.evaluate(() => ({
    version: document.getElementById('versionSel').value,
    camTag: document.getElementById('camTag').textContent,
    canvasW: document.getElementById('camCanvas').width,
    modelInfo: document.getElementById('modelInfo').textContent,
    initDisplay: getComputedStyle(document.getElementById('initStatePanel')).display,
    layoutDisplay: getComputedStyle(document.getElementById('layoutPanel')).display,
  }));
  assert(ui.version === 'v8_goal', '页面可切换到 v8_goal');
  assert(ui.canvasW === 128 && ui.camTag.includes('绕竖直轴随底座同步'), 'v8_goal 128×128 相机与旋转标签正常');
  assert(ui.modelInfo.includes('v8_goal') || ui.modelInfo.includes('目标'), 'v8_goal 模型信息显示');
  assert(ui.initDisplay !== 'none' && ui.layoutDisplay !== 'none', 'v8_goal 初始状态与场景布局面板可用');

  await page.click('#btnStep');
  await page.waitForFunction(() => document.getElementById('kpiStep').textContent.startsWith('1 /'), null, { timeout: 60000 });
  ui = await page.evaluate(() => ({
    kpiStep: document.getElementById('kpiStep').textContent,
    rows: document.querySelectorAll('#chunkTable tbody tr').length,
    log: document.getElementById('logList').textContent,
    infer: document.getElementById('inferBadge').textContent,
    bboxText: document.getElementById('bboxText').textContent,
  }));
  assert(ui.kpiStep.startsWith('1 /'), 'v8_goal 单步执行成功: ' + ui.kpiStep);
  assert(ui.rows === 2, 'v8_goal 动作块表显示 2 行: ' + ui.rows);
  assert(ui.log.includes('gate=') && ui.infer.includes('ms'), 'v8_goal 推理状态正常');
  assert(ui.bboxText.includes('放置') || ui.bboxText.includes('two-box'), 'v8_goal bbox 面板显示抓取框与放置框: ' + ui.bboxText.slice(0, 80));
  assert(!ui.log.includes('推理请求失败'), 'v8_goal 网页推理成功');
  assert(errors.length === 0, '无 JS / 控制台错误' + (errors.length ? ': ' + errors.join(' | ') : ''));
  console.log('\nALL MODEL TEST V8_GOAL TESTS PASSED');
  await browser.close();
})().catch((e) => { console.error('\nTEST FAILED:', e.message); process.exit(1); });
