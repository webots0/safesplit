/* v9_phase_noaux（无 threshold/gate 辅助损失）阶段拆分模型测试页回归测试
 * 需要先启动 server/infer_server.py --port 7860（v9_phase 权重训练完成后）
 * 运行:
 *   node test/model_test_v9_phase_test.js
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

function buildPayload(phase, frameIndex, lMax) {
  const epId = 'ep_000001';
  const dec = JSON.parse(fs.readFileSync(path.join(ROOT, 'dataset_v8', 'episodes', epId, 'decisions.json'), 'utf8'));
  const labels = JSON.parse(fs.readFileSync(path.join(ROOT, 'dataset_v9_phase', 'episodes', epId, 'labels.json'), 'utf8'));
  const f = frameIndex;
  const frames = [];
  for (let k = 11; k >= 0; k--) {
    const fi = Math.max(0, Math.min(f - k, dec.timeline.frame_count - 1));
    const p = path.join(ROOT, 'dataset_v8', 'episodes', epId, 'frames', 'cam0', String(fi).padStart(6, '0') + '.png');
    frames.push('data:image/png;base64,' + fs.readFileSync(p).toString('base64'));
  }
  const st = dec.arrays.states[f];
  return {
    version: 'v9_phase_noaux',
    phase,
    instruction_id: dec.instruction_id,
    frames,
    action_hist: Array.from({ length: lMax }, () => new Array(9).fill(0)),
    hist_mask: new Array(lMax).fill(0),
    state_hist: Array.from({ length: 12 }, () => st.slice()),
  };
}

(async () => {
  console.log('== 后端 /api/info 与 v9_phase 推理 ==');
  const info = await apiJson('GET', '/api/info');
  assert(info.ok === true, '/api/info 正常');
  const vids = (info.versions || []).map((v) => v.id);
  assert(vids.includes('v9_phase_noaux'), 'versions 包含 v9_phase_noaux: ' + vids.join(', '));
  const v9 = info.versions.find((v) => v.id === 'v9_phase_noaux');
  assert(v9.phase_split === true, 'v9_phase_noaux phase_split=true');
  assert(v9.phase_models && String(v9.phase_models.grasp).replace(/\\/g, '/').includes('training_v9_phase_noaux/outputs/model1_grasp/best.pt') && String(v9.phase_models.place).replace(/\\/g, '/').includes('training_v9_phase_noaux/outputs/model1_place/best.pt'), 'v9_phase 两个阶段模型路径正确');
  assert(String(v9.model2_checkpoint).replace(/\\/g, '/').includes('training_v9_phase_noaux/outputs/model2_stageb/best_pred.pt'), 'v9_phase 模型2路径正确');
  assert(v9.input_size === 128 && v9.l_max === 160 && v9.num_views === 1, 'v9_phase_noaux 128×128 / L_MAX=160 / 单视角');
  assert(v9.cameras && v9.cameras[0].tracking_mode === 'vertical_axis_rotation_matches_base_yaw', 'v9_phase_noaux 相机元数据保持随底座竖直轴同步');

  const resA = await apiJson('POST', '/api/step', buildPayload('grasp', 20, 160));
  assert(resA.ok === true && resA.phase === 'grasp' && resA.phase_split === true, 'phase=grasp 路由 Model1A 成功');
  assert(resA.safety.length === 12 && resA.safety[0].length === 5 && resA.bbox.length === 4 && Number.isFinite(resA.done_prob), 'Model1A 输出 safety[12,5]/bbox[4]/done_prob 有效');
  assert(resA.infer_ms >= 0, 'Model1A infer_ms 有效');

  const resB = await apiJson('POST', '/api/step', buildPayload('place', 45, 160));
  assert(resB.ok === true && resB.phase === 'place' && resB.phase_split === true, 'phase=place 路由 Model1B 成功');
  assert(resB.safety.length === 12 && resB.safety[0].length === 5 && resB.bbox.length === 4 && Number.isFinite(resB.done_prob), 'Model1B 输出 safety[12,5]/bbox[4]/done_prob 有效');
  const dxA = Math.abs(resA.bbox[0] - resB.bbox[0]) + Math.abs(resA.bbox[1] - resB.bbox[1]);
  assert(dxA > 0.005 || Math.abs(resA.bbox[2] - resB.bbox[2]) > 0.005 || Math.abs(resA.bbox[3] - resB.bbox[3]) > 0.005, 'Model1A(抓取物体框) 与 Model1B(放置区框) 输出 bbox 不同（阶段语义区分）');
  console.log('  A bbox=', resA.bbox, ' B bbox=', resB.bbox);

  console.log('== 测试网页 v9_phase_noaux 阶段版本接入 ==');
  const browser = await chromium.launch({ headless: true, args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('console', (m) => { if (m.type() === 'error') errors.push('console: ' + m.text()); });
  await page.goto(BASE + '/model-test.html', { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => document.querySelectorAll('#versionSel option').length > 0, null, { timeout: 30000 });
  await page.waitForTimeout(600);
  let ui = await page.evaluate(() => ({
    options: [...document.querySelectorAll('#versionSel option')].map((o) => o.value),
    version: document.getElementById('versionSel').value,
    initDisplay: getComputedStyle(document.getElementById('initStatePanel')).display,
    layoutTitle: document.getElementById('layoutPanelTitle').textContent,
    modelInfo: document.getElementById('modelInfo').textContent,
    camTag: document.getElementById('camTag').textContent,
    canvasW: document.getElementById('camCanvas').width,
  }));
  assert(ui.options.includes('v9_phase_noaux'), '版本下拉包含 v9_phase_noaux');
  await page.selectOption('#versionSel', 'v9_phase_noaux');
  await page.waitForTimeout(900);
  ui = await page.evaluate(() => ({
    version: document.getElementById('versionSel').value,
    initDisplay: getComputedStyle(document.getElementById('initStatePanel')).display,
    layoutTitle: document.getElementById('layoutPanelTitle').textContent,
    modelInfo: document.getElementById('modelInfo').textContent,
    camTag: document.getElementById('camTag').textContent,
    canvasW: document.getElementById('camCanvas').width,
    log: document.getElementById('logList').textContent,
  }));
  assert(ui.version === 'v9_phase_noaux', '页面切换到 v9_phase_noaux');
  assert(ui.layoutTitle.includes('v9_phase_noaux'), 'v9_phase_noaux 场景布局标题');
  assert(ui.modelInfo.includes('Model1A') && ui.modelInfo.includes('Model1B'), '模型信息显示阶段拆分 Model1A/Model1B');
  assert(ui.canvasW === 128 && ui.camTag.includes('绕竖直轴随底座同步'), 'v9_phase_noaux 画布 128×128 且相机标签正确');

  // 单步闭环：应发 phase=grasp 并返回 Model1A
  await page.click('#btnStep');
  await page.waitForFunction(() => document.getElementById('kpiStep').textContent.startsWith('1 /'), null, { timeout: 60000 });
  ui = await page.evaluate(() => ({
    kpiStep: document.getElementById('kpiStep').textContent,
    log: document.getElementById('logList').textContent,
    infer: document.getElementById('inferBadge').textContent,
    safetyCells: document.querySelectorAll('#safetyHeat .sh-cell').length,
  }));
  assert(ui.kpiStep === '1 / 200', 'v9_phase_noaux 单步后 kpiStep=1 / 200');
  assert(ui.log.includes('m1=A·抓取') && ui.log.includes('gate='), 'v9_phase_noaux 单步日志显示 Model1A 抓取阶段与门控结果');
  assert(ui.infer.includes('ms') && !ui.log.includes('推理请求失败'), 'v9_phase_noaux 单步推理成功');
  assert(ui.safetyCells === 65, '安全矩阵渲染 12×5+列均值');
  assert(errors.length === 0, '无 JS/控制台错误' + (errors.length ? ': ' + errors.join(' | ') : ''));

  await browser.close();
  console.log('\nALL V9 PHASE NOAUX MODEL TESTS PASSED');
})().catch((e) => { console.error('\nTEST FAILED:', e.message); process.exit(1); });
