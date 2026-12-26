/* 模型测试页 v4 集成回归测试（双固定相机输入 + 单 box cam0；需要先启动 server/infer_server.py --port 7860）
 * 运行:
 *   node test/model_test_v4_test.js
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

function loadStepPayloadV4(epId, datasetDir) {
  const readFrames = (view) => {
    const out = [];
    for (let i = 0; i < 12; i++) {
      const p = path.join(ROOT, datasetDir, 'episodes', epId, 'frames', view, String(i).padStart(6, '0') + '.png');
      out.push('data:image/png;base64,' + fs.readFileSync(p).toString('base64'));
    }
    return out;
  };
  const dec = JSON.parse(fs.readFileSync(path.join(ROOT, datasetDir, 'episodes', epId, 'decisions.json'), 'utf8'));
  const ts = dec.timeline.task_start_frame;
  const st = dec.arrays.states[ts];
  return {
    frames: readFrames('cam0'),
    frames_cam1: readFrames('cam1'),
    instruction_id: dec.instruction_id,
    action_hist: Array.from({ length: 96 }, () => new Array(9).fill(0)),
    hist_mask: new Array(96).fill(0),
    state_hist: Array.from({ length: 12 }, () => st.slice()),
  };
}

function loadStepPayloadSingle(epId, datasetDir) {
  const frames = [];
  for (let i = 0; i < 12; i++) {
    const p = path.join(ROOT, datasetDir, 'episodes', epId, 'frames', String(i).padStart(6, '0') + '.png');
    frames.push('data:image/png;base64,' + fs.readFileSync(p).toString('base64'));
  }
  const dec = JSON.parse(fs.readFileSync(path.join(ROOT, datasetDir, 'episodes', epId, 'decisions.json'), 'utf8'));
  const ts = dec.timeline.task_start_frame;
  const st = dec.arrays.states[ts];
  return {
    frames,
    instruction_id: dec.instruction_id,
    action_hist: Array.from({ length: 96 }, () => new Array(9).fill(0)),
    hist_mask: new Array(96).fill(0),
    state_hist: Array.from({ length: 12 }, () => st.slice()),
  };
}

(async () => {
  console.log('== 后端 /api/info 与多版本推理 ==');
  const info = await apiJson('GET', '/api/info');
  assert(info.ok === true, '/api/info 正常');
  const vids = (info.versions || []).map((v) => v.id);
  assert(['v1', 'v2', 'v3', 'v4'].every((v) => vids.includes(v)), 'versions 包含 v1/v2/v3/v4: ' + vids.join(','));
  assert(['v4', 'v5_single', 'v5_dual', 'v6', 'v8'].includes(info.default_version), '默认版本为 v4/v5/v6/v8: ' + info.default_version);
  const v4 = info.versions.find((v) => v.id === 'v4');
  assert(v4.dataset_dir === 'dataset_v4', 'v4 dataset_dir=dataset_v4');
  assert(v4.num_views === 2, 'v4 num_views=2');
  assert(Array.isArray(v4.cameras) && v4.cameras.length === 2, 'v4 cameras 2 台');
  assert(v4.supports_initial_state === true && v4.supports_manual_layout === true, 'v4 支持初始状态与场景布局');
  assert(v4.initial_state && v4.initial_state.partitions.length === 10, 'v4 初始状态分区 S0–S9 共 10 个');
  assert(String(v4.model1_checkpoint).includes('training_v4') && String(v4.model2_checkpoint).includes('training_v4'), 'v4 权重路径指向 training_v4/outputs');
  assert(v4.model1_metrics && Object.keys(v4.model1_metrics).length > 0, 'v4 模型 1 指标存在');
  assert(v4.model2_metrics && Object.keys(v4.model2_metrics).length > 0, 'v4 模型 2 指标存在');

  for (const vid of ['v1', 'v2', 'v3']) {
    const ds = vid === 'v1' ? 'dataset_v0' : (vid === 'v2' ? 'dataset_v2' : 'dataset_v3');
    const payload = loadStepPayloadSingle('ep_000001', ds);
    payload.version = vid;
    payload.force_model2 = true;
    const res = await apiJson('POST', '/api/step', payload);
    assert(res.ok === true && res.version === vid && res.num_views === 1, `/${vid} /api/step 正常（单视角）`);
    assert(res.safety.length === 12 && res.safety[0].length === 5 && res.chunk.length === 12 && res.action.action9.length === 9, `${vid} 输出 shape 有效`);
  }
  {
    const payload = loadStepPayloadV4('ep_000001', 'dataset_v4');
    payload.version = 'v4';
    payload.force_model2 = true;
    const res = await apiJson('POST', '/api/step', payload);
    assert(res.ok === true && res.version === 'v4' && res.num_views === 2, 'v4 /api/step 正常（双视角）');
    assert(res.safety.length === 12 && res.safety[0].length === 5, 'v4 safety [12,5]');
    assert(Array.isArray(res.bbox) && res.bbox.length === 4 && res.bbox.every((v) => v >= 0 && v <= 1), 'v4 单 bbox [4] 归一化');
    assert(res.chunk.length === 12 && res.action.action9.length === 9, 'v4 action_chunk [12,9]');
    assert(res.action.action9.every((v) => Number.isFinite(v)) && Number.isFinite(res.done_prob), 'v4 输出数值有效');
  }

  console.log('== 测试网页 v4 双相机与初始状态设置 ==');
  const browser = await chromium.launch({ headless: true, args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('console', (m) => { if (m.type() === 'error') errors.push('console: ' + m.text()); });

  await page.goto(BASE + '/model-test.html', { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => document.querySelectorAll('#versionSel option').length >= 4, null, { timeout: 20000 });
  await page.waitForTimeout(400);
  if (await page.inputValue('#versionSel') !== 'v4') {
    await page.selectOption('#versionSel', 'v4');
    await page.waitForTimeout(600);
  }
  const initUi = await page.evaluate(() => ({
    version: document.getElementById('versionSel').value,
    initDisplay: getComputedStyle(document.getElementById('initStatePanel')).display,
    layoutDisplay: getComputedStyle(document.getElementById('layoutPanel')).display,
    camCol1: getComputedStyle(document.getElementById('camCol1')).display,
    camDualClass: document.getElementById('camDual').className,
    camSub0: getComputedStyle(document.getElementById('camSub0')).display,
    partOpts: document.querySelectorAll('#initPartitionSel option').length,
    preview: document.getElementById('initPartitionPreview').textContent,
    layoutTitle: document.getElementById('layoutPanelTitle').textContent,
    modelInfo: document.getElementById('modelInfo').textContent,
    log: document.getElementById('logList').textContent,
    tag0: document.getElementById('camTag').textContent,
    tag1: document.getElementById('camTag1').textContent,
    cam1NonEmpty: (() => {
      const c = document.getElementById('camCanvas1');
      const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
      let sum = 0; for (let i = 0; i < d.length; i += 97) sum += d[i];
      return sum > 0;
    })(),
  }));
  assert(initUi.version === 'v4', '页面默认选中 v4');
  assert(initUi.initDisplay !== 'none' && initUi.layoutDisplay !== 'none', 'v4 显示初始状态面板与场景布局面板');
  assert(initUi.camCol1 !== 'none' && initUi.camDualClass.includes('dual') && initUi.camSub0 !== 'none', 'v4 显示 cam0 + cam1 双固定相机画面');
  assert(initUi.tag0.includes('cam0') && initUi.tag1.includes('cam1'), '相机标签分别标记 cam0/cam1');
  assert(initUi.cam1NonEmpty === true, 'cam1 画布已渲染非空图像');
  assert(initUi.partOpts === 11, '分区下拉 = 随机 + S0–S9 共 11 项');
  assert(/S[0-9]/.test(initUi.preview), '默认随机采样了某个初始状态分区: ' + initUi.preview);
  assert(initUi.layoutTitle.includes('v4'), '布局面板标题显示 v4 场景布局');
  assert(initUi.modelInfo.includes('training_v4') && initUi.modelInfo.includes('dataset_v4') && initUi.modelInfo.includes('双固定相机'), '模型信息显示 v4 双固定相机信息');
  assert(/初始状态 S[0-9]/.test(initUi.log) && initUi.log.includes('q_init='), '重置日志包含初始状态与 q_init');

  const p3 = v4.initial_state.partitions.find((p) => p.state_id === 3);
  await page.selectOption('#initPartitionSel', '3');
  await page.waitForTimeout(300);
  let s = await page.evaluate(() => ({
    preview: document.getElementById('initPartitionPreview').textContent,
    x: parseFloat(document.getElementById('manualInitX').value),
    y: parseFloat(document.getElementById('manualInitY').value),
  }));
  assert(s.preview.includes('S3'), '固定分区 S3 生效');
  assert(s.x >= p3.bounds.x[0] - 1e-6 && s.x <= p3.bounds.x[1] + 1e-6, `S3 random x=${s.x} 在范围内`);
  assert(s.y >= p3.bounds.y[0] - 1e-6 && s.y <= p3.bounds.y[1] + 1e-6, `S3 random y=${s.y} 在范围内`);

  await page.uncheck('#randomInitChk');
  await page.waitForTimeout(150);
  await page.fill('#manualInitX', '-0.200');
  await page.fill('#manualInitY', '0.350');
  await page.fill('#manualInitZ', '0.050');
  await page.click('#btnApplyInit');
  await page.waitForTimeout(300);
  s = await page.evaluate(() => ({
    preview: document.getElementById('initPartitionPreview').textContent,
    log: document.getElementById('logList').textContent,
  }));
  assert(s.preview.includes('S3') && s.preview.includes('(-0.200, 0.350, 0.050)'), '手动初始位姿应用到 S3');
  assert(s.log.includes('初始状态 S3 工具(-0.200, 0.350, 0.050)'), '日志显示手动初始位姿');

  // 版本切换：v3 隐藏 cam1 双视角面板；切回 v4 恢复
  await page.selectOption('#versionSel', 'v3');
  await page.waitForTimeout(600);
  let v = await page.evaluate(() => ({
    version: document.getElementById('versionSel').value,
    camCol1: getComputedStyle(document.getElementById('camCol1')).display,
    initDisplay: getComputedStyle(document.getElementById('initStatePanel')).display,
  }));
  assert(v.version === 'v3' && v.camCol1 === 'none' && v.initDisplay !== 'none', '切到 v3：隐藏 cam1 画面，保留单视角初始状态面板');
  await page.selectOption('#versionSel', 'v2');
  await page.waitForTimeout(500);
  v = await page.evaluate(() => ({
    version: document.getElementById('versionSel').value,
    initDisplay: getComputedStyle(document.getElementById('initStatePanel')).display,
    camCol1: getComputedStyle(document.getElementById('camCol1')).display,
  }));
  assert(v.version === 'v2' && v.initDisplay === 'none' && v.camCol1 === 'none', '切到 v2：单视角且隐藏初始状态面板');
  await page.selectOption('#versionSel', 'v4');
  await page.waitForTimeout(600);
  v = await page.evaluate(() => ({
    version: document.getElementById('versionSel').value,
    camCol1: getComputedStyle(document.getElementById('camCol1')).display,
    initDisplay: getComputedStyle(document.getElementById('initStatePanel')).display,
    preview: document.getElementById('versionPreview').textContent,
  }));
  assert(v.version === 'v4' && v.camCol1 !== 'none' && v.initDisplay !== 'none' && v.preview.includes('dataset_v4'), '切回 v4：恢复双相机与初始状态面板');

  // v4 单步决策：前端渲染两路帧 -> 后端双视角推理 -> 模型2
  await page.selectOption('#instrSel', '1');
  await page.waitForTimeout(300);
  await page.click('#btnStep');
  await page.waitForFunction(() => document.getElementById('kpiStep').textContent.startsWith('1 /'), null, { timeout: 30000 });
  const stepInfo = await page.evaluate(() => ({
    kpiStep: document.getElementById('kpiStep').textContent,
    log: document.getElementById('logList').textContent,
    infer: document.getElementById('inferBadge').textContent,
    gate: document.getElementById('gateBox').textContent,
    safetyCells: document.querySelectorAll('#safetyHeat .sh-cell').length,
    cam1NonEmpty: (() => {
      const c = document.getElementById('camCanvas1');
      const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
      let sum = 0; for (let i = 0; i < d.length; i += 97) sum += d[i];
      return sum > 0;
    })(),
  }));
  assert(stepInfo.kpiStep.startsWith('1 /'), 'v4 单步决策后 kpiStep=1');
  assert(stepInfo.log.includes('gate=') && stepInfo.log.includes('调用模型2'), '单步日志显示门控调用模型 2');
  assert(stepInfo.safetyCells === 65, '安全矩阵 12×5 + 列均值渲染');
  assert(stepInfo.cam1NonEmpty === true, '推理后 cam1 画布仍显示固定相机图像');
  assert(stepInfo.gate.length > 0, '门控结果已显示');

  assert(errors.length === 0, '无 JS / 控制台错误' + (errors.length ? ': ' + errors.join(' | ') : ''));
  console.log('\nALL MODEL TEST V4 TESTS PASSED');
  await browser.close();
})().catch((e) => { console.error('\nTEST FAILED:', e.message); process.exit(1); });
