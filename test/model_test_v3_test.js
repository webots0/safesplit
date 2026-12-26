/* 模型测试页 v3 集成回归测试（需要先启动 server/infer_server.py --port 7860）
 * 运行:
 *   node test/model_test_v3_test.js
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

function loadStepPayload(epId, frameDirDataset, datasetDir) {
  const frames = [];
  for (let i = 0; i < 12; i++) {
    const p = path.join(ROOT, frameDirDataset, 'episodes', epId, 'frames', String(i).padStart(6, '0') + '.png');
    frames.push('data:image/png;base64,' + fs.readFileSync(p).toString('base64'));
  }
  const dec = JSON.parse(fs.readFileSync(path.join(ROOT, datasetDir, 'episodes', epId, 'decisions.json'), 'utf8'));
  const ts = dec.timeline.task_start_frame;
  const st = dec.arrays.states[ts];
  const stateHist = Array.from({ length: 12 }, () => st.slice());
  const hist = Array.from({ length: 96 }, () => new Array(9).fill(0));
  const mask = new Array(96).fill(0);
  return {
    frames,
    instruction_id: dec.instruction_id,
    action_hist: hist,
    hist_mask: mask,
    state_hist: stateHist,
  };
}

(async () => {
  console.log('== 后端 /api/info 与多版本推理 ==');
  const info = await apiJson('GET', '/api/info');
  assert(info.ok === true, '/api/info 正常');
  const vids = (info.versions || []).map((v) => v.id);
  assert(['v1', 'v2', 'v3'].every((v) => vids.includes(v)), 'versions 包含 v1/v2/v3: ' + vids.join(','));
  assert(['v3', 'v4', 'v5_single', 'v5_dual', 'v6', 'v8'].includes(info.default_version), '默认版本为最新版: ' + info.default_version);
  const v3 = info.versions.find((v) => v.id === 'v3');
  assert(v3.dataset_dir === 'dataset_v3', 'v3 dataset_dir=dataset_v3');
  assert(v3.supports_initial_state === true && v3.supports_manual_layout === true, 'v3 支持初始状态与场景布局');
  assert(v3.initial_state && v3.initial_state.num_states === 10 && v3.initial_state.partitions.length === 10, 'v3 初始状态分区 S0–S9 共 10 个');
  assert(String(v3.model1_checkpoint).includes('outputs_v3') && String(v3.model2_checkpoint).includes('outputs_v3'), 'v3 权重路径指向 training/outputs_v3');
  assert(v3.model1_metrics && Object.keys(v3.model1_metrics).length > 0, 'v3 模型 1 指标存在');
  assert(v3.model2_metrics && Object.keys(v3.model2_metrics).length > 0, 'v3 模型 2 指标存在');

  for (const vid of ['v1', 'v2', 'v3']) {
    const ds = vid === 'v1' ? 'dataset_v0' : (vid === 'v2' ? 'dataset_v2' : 'dataset_v3');
    const payload = loadStepPayload('ep_000001', ds, ds);
    payload.version = vid;
    payload.force_model2 = true;
    const res = await apiJson('POST', '/api/step', payload);
    assert(res.ok === true && res.version === vid, `/${vid} /api/step 正常返回 version=${vid}`);
    assert(Array.isArray(res.safety) && res.safety.length === 12 && res.safety[0].length === 5, `${vid} safety [12,5]`);
    assert(Array.isArray(res.chunk) && res.chunk.length === 12 && res.action.action9.length === 9, `${vid} action_chunk [12,9]`);
    assert(res.action.action9.every((v) => Number.isFinite(v)) && Number.isFinite(res.done_prob), `${vid} 输出数值有效`);
  }

  console.log('== 测试网页 v3 版本与初始状态设置 ==');
  const browser = await chromium.launch({ headless: true, args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('console', (m) => { if (m.type() === 'error') errors.push('console: ' + m.text()); });

  await page.goto(BASE + '/model-test.html', { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => document.querySelectorAll('#versionSel option').length >= 3, null, { timeout: 20000 });
  await page.waitForTimeout(400);
  if (await page.inputValue('#versionSel') !== 'v3') {
    await page.selectOption('#versionSel', 'v3');
    await page.waitForTimeout(500);
  }
  const initUi = await page.evaluate(() => ({
    version: document.getElementById('versionSel').value,
    initDisplay: getComputedStyle(document.getElementById('initStatePanel')).display,
    layoutDisplay: getComputedStyle(document.getElementById('layoutPanel')).display,
    partOpts: document.querySelectorAll('#initPartitionSel option').length,
    randomInit: document.getElementById('randomInitChk').checked,
    xDisabled: document.getElementById('manualInitX').disabled,
    preview: document.getElementById('initPartitionPreview').textContent,
    layoutTitle: document.getElementById('layoutPanelTitle').textContent,
    modelInfo: document.getElementById('modelInfo').textContent,
    log: document.getElementById('logList').textContent,
  }));
  assert(initUi.version === 'v3', '页面默认选中 v3');
  assert(initUi.initDisplay !== 'none' && initUi.layoutDisplay !== 'none', 'v3 显示初始状态面板与场景布局面板');
  assert(initUi.partOpts === 11, '分区下拉 = 随机 + S0–S9 共 11 项');
  assert(initUi.randomInit === true && initUi.xDisabled === true, '默认随机初始状态（手动输入禁用）');
  assert(/S[0-9]/.test(initUi.preview), '默认随机采样了某个初始状态分区: ' + initUi.preview);
  assert(initUi.layoutTitle.includes('v3'), '布局面板标题显示 v3 场景布局');
  assert(initUi.modelInfo.includes('outputs_v3') && initUi.modelInfo.includes('dataset_v3'), '模型信息显示 outputs_v3 / dataset_v3 / 初始状态');
  assert(/初始状态 S[0-9]/.test(initUi.log) && initUi.log.includes('q_init='), '重置日志包含初始状态与 q_init');

  // 选择固定分区 S3，随机采样必须在 S3 范围内
  const p3 = v3.initial_state.partitions.find((p) => p.state_id === 3);
  await page.selectOption('#initPartitionSel', '3');
  await page.waitForTimeout(300);
  let s = await page.evaluate(() => ({
    preview: document.getElementById('initPartitionPreview').textContent,
    x: parseFloat(document.getElementById('manualInitX').value),
    y: parseFloat(document.getElementById('manualInitY').value),
    z: parseFloat(document.getElementById('manualInitZ').value),
  }));
  assert(s.preview.includes('S3'), '固定分区 S3 生效: ' + s.preview);
  assert(s.x >= p3.bounds.x[0] - 1e-6 && s.x <= p3.bounds.x[1] + 1e-6, `S3 随机 x=${s.x} 在 ${JSON.stringify(p3.bounds.x)} 内`);
  assert(s.y >= p3.bounds.y[0] - 1e-6 && s.y <= p3.bounds.y[1] + 1e-6, `S3 随机 y=${s.y} 在 ${JSON.stringify(p3.bounds.y)} 内`);
  assert(Math.abs(s.z) <= 0.148 + 1e-6, `z=${s.z} 在 [-0.148,0.148] 内`);

  // 手动设置初始位姿
  await page.uncheck('#randomInitChk');
  await page.waitForTimeout(200);
  const enabled = await page.evaluate(() => ({
    x: !document.getElementById('manualInitX').disabled,
    y: !document.getElementById('manualInitY').disabled,
    z: !document.getElementById('manualInitZ').disabled,
  }));
  assert(enabled.x && enabled.y && enabled.z, '取消随机后手动初始位姿输入可编辑');
  await page.fill('#manualInitX', '-0.200');
  await page.fill('#manualInitY', '0.350');
  await page.fill('#manualInitZ', '0.050');
  await page.click('#btnApplyInit');
  await page.waitForTimeout(300);
  s = await page.evaluate(() => ({
    preview: document.getElementById('initPartitionPreview').textContent,
    log: document.getElementById('logList').textContent,
  }));
  assert(s.preview.includes('S3') && s.preview.includes('(-0.200, 0.350, 0.050)'), '手动初始位姿应用到 S3: ' + s.preview);
  assert(s.log.includes('初始状态 S3 工具(-0.200, 0.350, 0.050)'), '日志显示手动初始位姿');

  // 随机分区 + 手动 x/y 自动推导分区编号
  await page.selectOption('#initPartitionSel', '');
  await page.fill('#manualInitX', '-0.260');
  await page.fill('#manualInitY', '0.270');
  await page.fill('#manualInitZ', '0.120');
  await page.click('#btnApplyInit');
  await page.waitForTimeout(300);
  s = await page.evaluate(() => ({
    preview: document.getElementById('initPartitionPreview').textContent,
    x: document.getElementById('manualInitX').value,
    y: document.getElementById('manualInitY').value,
    z: document.getElementById('manualInitZ').value,
  }));
  assert(s.preview.includes('S0') && s.preview.includes('(-0.260, 0.270, 0.120)'), '松开随机分区时由 x/y 推导 S0: ' + s.preview);
  assert(s.x === '-0.260' && s.y === '0.270' && s.z === '0.120', '手动输入未被错误钳制');

  // 越界输入应钳制在分区范围内
  await page.selectOption('#initPartitionSel', '9');
  await page.waitForTimeout(200);
  await page.fill('#manualInitX', '0.100');
  await page.fill('#manualInitY', '0.900');
  await page.fill('#manualInitZ', '5.0');
  await page.click('#btnApplyInit');
  await page.waitForTimeout(300);
  s = await page.evaluate(() => ({
    preview: document.getElementById('initPartitionPreview').textContent,
    x: parseFloat(document.getElementById('manualInitX').value),
    y: parseFloat(document.getElementById('manualInitY').value),
    z: parseFloat(document.getElementById('manualInitZ').value),
  }));
  const p9 = v3.initial_state.partitions.find((p) => p.state_id === 9);
  assert(s.preview.includes('S9'), '分区 S9 生效');
  assert(s.x <= p9.bounds.x[1] + 1e-6 && s.y <= p9.bounds.y[1] + 1e-6 && s.z <= 0.148 + 1e-6, '越界手动值被钳制到 S9 分区范围');

  // 版本切换：v2 隐藏初始状态面板；切回 v3 恢复
  await page.selectOption('#versionSel', 'v2');
  await page.waitForTimeout(500);
  let v = await page.evaluate(() => ({
    version: document.getElementById('versionSel').value,
    initDisplay: getComputedStyle(document.getElementById('initStatePanel')).display,
    layoutDisplay: getComputedStyle(document.getElementById('layoutPanel')).display,
    layoutTitle: document.getElementById('layoutPanelTitle').textContent,
    preview: document.getElementById('versionPreview').textContent,
  }));
  assert(v.version === 'v2' && v.initDisplay === 'none' && v.layoutDisplay !== 'none', '切换到 v2：隐藏初始状态面板，保留场景布局');
  assert(v.preview.includes('dataset_v2'), 'v2 版本预览正确');
  await page.selectOption('#versionSel', 'v3');
  await page.waitForTimeout(500);
  v = await page.evaluate(() => ({
    version: document.getElementById('versionSel').value,
    initDisplay: getComputedStyle(document.getElementById('initStatePanel')).display,
    preview: document.getElementById('versionPreview').textContent,
  }));
  assert(v.version === 'v3' && v.initDisplay !== 'none' && v.preview.includes('dataset_v3'), '切回 v3：恢复初始状态面板');

  // v3 单步决策，验证前端 -> 后端 -> 仿真闭环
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
  }));
  assert(stepInfo.kpiStep.startsWith('1 /'), 'v3 单步决策后 kpiStep=1');
  assert(stepInfo.log.includes('gate=') && stepInfo.infer.includes('ms'), '单步日志包含门控与推理耗时');
  assert(stepInfo.safetyCells === 65, '安全矩阵 12×5 + 列均值渲染');
  assert(stepInfo.gate.length > 0, '门控结果已显示');

  assert(errors.length === 0, '无 JS / 控制台错误' + (errors.length ? ': ' + errors.join(' | ') : ''));
  console.log('\nALL MODEL TEST V3 TESTS PASSED');
  await browser.close();
})().catch((e) => { console.error('\nTEST FAILED:', e.message); process.exit(1); });
