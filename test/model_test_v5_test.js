/* 模型测试页 v5 集成回归测试（单视角 + 双视角两套模型 · L_MAX=160 · 全桌面可达范围）
 * 需要先启动 server/infer_server.py --port 7860
 * 运行:
 *   node test/model_test_v5_test.js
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

function loadStepPayloadV5(epId, withCam1, lMax) {
  const readFrames = (view) => {
    const out = [];
    for (let i = 0; i < 12; i++) {
      const p = path.join(ROOT, 'dataset_v5', 'episodes', epId, 'frames', view, String(i).padStart(6, '0') + '.png');
      out.push('data:image/png;base64,' + fs.readFileSync(p).toString('base64'));
    }
    return out;
  };
  const dec = JSON.parse(fs.readFileSync(path.join(ROOT, 'dataset_v5', 'episodes', epId, 'decisions.json'), 'utf8'));
  const ts = dec.timeline.task_start_frame;
  const st = dec.arrays.states[ts];
  const payload = {
    frames: readFrames('cam0'),
    instruction_id: dec.instruction_id,
    action_hist: Array.from({ length: lMax }, () => new Array(9).fill(0)),
    hist_mask: new Array(lMax).fill(0),
    state_hist: Array.from({ length: 12 }, () => st.slice()),
  };
  if (withCam1) payload.frames_cam1 = readFrames('cam1');
  return payload;
}

(async () => {
  console.log('== 后端 /api/info 与 v5 单/双视角推理 ==');
  const info = await apiJson('GET', '/api/info');
  assert(info.ok === true, '/api/info 正常');
  const vids = (info.versions || []).map((v) => v.id);
  assert(['v1', 'v2', 'v3', 'v4', 'v5_single', 'v5_dual', 'v6', 'v8'].every((v) => vids.includes(v)), 'versions 包含 v1-v4、v5_single/v5_dual、v6 与 v8');
  assert(info.default_version === 'v8', '默认版本为 v8: ' + info.default_version);
  const vs = info.versions.find((v) => v.id === 'v5_single');
  const vd = info.versions.find((v) => v.id === 'v5_dual');
  assert(vs.dataset_dir === 'dataset_v5' && vd.dataset_dir === 'dataset_v5', '两个 v5 版本 dataset_dir=dataset_v5');
  assert(vs.num_views === 1 && vd.num_views === 2, 'v5_single num_views=1 / v5_dual num_views=2');
  assert(vs.l_max === 160 && vd.l_max === 160, 'v5 两个版本 l_max=160');
  assert(vs.max_steps === 200 && vd.max_steps === 200, 'v5 max_steps=200');
  assert(vs.free_layout === true && vd.free_layout === true, 'v5 free_layout=true');
  assert(String(vs.model1_checkpoint).replace(/\\/g, '/').includes('model1_single') && String(vs.model2_checkpoint).replace(/\\/g, '/').includes('/single/'), 'v5_single 权重路径正确');
  assert(String(vd.model1_checkpoint).replace(/\\/g, '/').includes('model1_dual') && String(vd.model2_checkpoint).replace(/\\/g, '/').includes('/dual/'), 'v5_dual 权重路径正确');
  assert(vs.layout_ranges.target_x[0] === -0.88 && vs.layout_ranges.target_x[1] === 0.18 && vs.layout_ranges.target_z[0] === -0.41 && vs.layout_ranges.target_z[1] === 0.41, 'v5 目标范围扩展到全可达桌面');
  assert(vs.initial_state && vs.initial_state.partitions.length === 10, 'v5 初始状态分区 S0–S9 共 10 个');
  assert(vd.cameras && vd.cameras.length === 2 && Math.abs(vd.cameras[1].position[2] + 1.45) < 1e-6, 'v5_dual cam1 位于对侧后左位姿');
  assert(vs.model1_metrics && Object.keys(vs.model1_metrics).length > 0 && vd.model1_metrics && Object.keys(vd.model1_metrics).length > 0, '两个 v5 模型指标存在');

  for (const [vid, withCam1] of [['v5_single', false], ['v5_dual', true]]) {
    const payload = loadStepPayloadV5('ep_000001', withCam1, 160);
    payload.version = vid;
    payload.force_model2 = true;
    const res = await apiJson('POST', '/api/step', payload);
    assert(res.ok === true && res.version === vid && res.l_max === 160, `/${vid} /api/step 正常（hist_len=160）`);
    assert(res.num_views === (withCam1 ? 2 : 1), `${vid} num_views=${withCam1 ? 2 : 1}`);
    assert(res.safety.length === 12 && res.safety[0].length === 5, `${vid} safety [12,5]`);
    assert(res.bbox.length === 4 && res.bbox.every((v) => v >= 0 && v <= 1), `${vid} 单 bbox [4] 归一化`);
    assert(res.chunk.length === 12 && res.action.action9.length === 9, `${vid} action_chunk [12,9]`);
    assert(res.action.action9.every((v) => Number.isFinite(v)) && Number.isFinite(res.done_prob), `${vid} 输出数值有效`);
  }
  // 旧版本 v4 仍可推理（hist_len=96）
  {
    const dec = JSON.parse(fs.readFileSync(path.join(ROOT, 'dataset_v4', 'episodes', 'ep_000001', 'decisions.json'), 'utf8'));
    const st = dec.arrays.states[dec.timeline.task_start_frame];
    const readFrames = (view) => { const out = []; for (let i = 0; i < 12; i++) out.push('data:image/png;base64,' + fs.readFileSync(path.join(ROOT, 'dataset_v4', 'episodes', 'ep_000001', 'frames', view, String(i).padStart(6, '0') + '.png')).toString('base64')); return out; };
    const payload = { version: 'v4', instruction_id: dec.instruction_id, frames: readFrames('cam0'), frames_cam1: readFrames('cam1'), hist_mask: new Array(96).fill(0), state_hist: Array.from({ length: 12 }, () => st.slice()) };
    payload.action_hist = Array.from({ length: 96 }, () => new Array(9).fill(0));
    const res = await apiJson('POST', '/api/step', payload);
    assert(res.ok === true && res.version === 'v4' && res.l_max === 96, '旧 v4 版本仍按 l_max=96 推理');
  }

  console.log('== 测试网页 v5 单/双视角与全桌面布局设置 ==');
  const browser = await chromium.launch({ headless: true, args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('console', (m) => { if (m.type() === 'error') errors.push('console: ' + m.text()); });

  await page.goto(BASE + '/model-test.html', { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => document.querySelectorAll('#versionSel option').length >= 8, null, { timeout: 20000 });
  await page.waitForTimeout(400);
  await page.selectOption('#versionSel', 'v5_dual');
  await page.waitForTimeout(600);
  let ui = await page.evaluate(() => ({
    version: document.getElementById('versionSel').value,
    initDisplay: getComputedStyle(document.getElementById('initStatePanel')).display,
    layoutDisplay: getComputedStyle(document.getElementById('layoutPanel')).display,
    layoutTitle: document.getElementById('layoutPanelTitle').textContent,
    camCol1: getComputedStyle(document.getElementById('camCol1')).display,
    partOpts: document.querySelectorAll('#initPartitionSel option').length,
    preview: document.getElementById('initPartitionPreview').textContent,
    modelInfo: document.getElementById('modelInfo').textContent,
    log: document.getElementById('logList').textContent,
    objMin: document.getElementById('manualObjX').min,
    objMax: document.getElementById('manualObjX').max,
    cam1NonEmpty: (() => { const c = document.getElementById('camCanvas1'); const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data; let s = 0; for (let i = 0; i < d.length; i += 97) s += d[i]; return s > 0; })(),
  }));
  assert(ui.version === 'v5_dual', '页面默认选中 v5_dual');
  assert(ui.initDisplay !== 'none' && ui.layoutDisplay !== 'none' && ui.layoutTitle.includes('v5'), 'v5_dual 显示 v5 初始状态与场景布局面板');
  assert(ui.camCol1 !== 'none' && ui.cam1NonEmpty === true, 'v5_dual 显示并渲染 cam0+cam1 双固定相机');
  assert(ui.modelInfo.includes('model1_dual') && ui.modelInfo.includes('dataset_v5') && ui.modelInfo.includes('L_MAX=160'), '模型信息显示 v5_dual / dataset_v5 / L_MAX=160');
  assert(ui.partOpts === 11 && /S[0-9]/.test(ui.preview), '初始状态分区 S0–S9 可用');
  assert(ui.objMin === '-0.88' && ui.objMax === '0.18', `手动目标 x 范围扩展到全桌面可达区域 [${ui.objMin},${ui.objMax}]`);
  assert(/初始状态 S[0-9]/.test(ui.log), '重置日志显示初始状态');

  // 切换到 v5_single：隐藏 cam1、保留初始状态与 v5 布局
  await page.selectOption('#versionSel', 'v5_single');
  await page.waitForTimeout(600);
  ui = await page.evaluate(() => ({
    version: document.getElementById('versionSel').value,
    camCol1: getComputedStyle(document.getElementById('camCol1')).display,
    initDisplay: getComputedStyle(document.getElementById('initStatePanel')).display,
    layoutTitle: document.getElementById('layoutPanelTitle').textContent,
    modelInfo: document.getElementById('modelInfo').textContent,
    preview: document.getElementById('versionPreview').textContent,
  }));
  assert(ui.version === 'v5_single' && ui.camCol1 === 'none', 'v5_single 隐藏 cam1 画面（单视角）');
  assert(ui.initDisplay !== 'none' && ui.layoutTitle.includes('v5'), 'v5_single 保留初始状态面板与 v5 场景布局');
  assert(ui.modelInfo.includes('model1_single') && ui.modelInfo.includes('单固定相机') && ui.preview.includes('dataset_v5'), 'v5_single 模型信息与版本预览正确');

  // 手动设置扩展后的目标/放置位置（move 任务也允许任意方向）
  await page.selectOption('#instrSel', '0');
  await page.waitForTimeout(250);
  await page.uncheck('#randomChk');
  await page.waitForTimeout(150);
  await page.fill('#manualObjX', '-0.600');
  await page.fill('#manualObjZ', '0.300');
  await page.fill('#manualPlaceX', '0.100');
  await page.fill('#manualPlaceZ', '0.300');
  await page.click('#btnApplyLayout');
  await page.waitForTimeout(400);
  ui = await page.evaluate(() => ({
    ox: document.getElementById('manualObjX').value,
    oz: document.getElementById('manualObjZ').value,
    px: document.getElementById('manualPlaceX').value,
    pz: document.getElementById('manualPlaceZ').value,
    log: document.getElementById('logList').textContent,
  }));
  assert(ui.ox === '-0.600' && ui.oz === '0.300' && ui.px === '0.100' && ui.pz === '0.300', 'v5 手动目标/放置位置在扩展范围内保持不被强制对齐');
  assert(ui.log.includes('目标(-0.600, 0.300)') && ui.log.includes('放置区(0.100, 0.300)'), 'v5 日志显示扩展范围布局');

  // 自动随机布局范围保持扩展
  await page.check('#randomChk');
  await page.waitForTimeout(500);
  ui = await page.evaluate(() => ({
    ox: parseFloat(document.getElementById('manualObjX').value),
    oz: parseFloat(document.getElementById('manualObjZ').value),
    px: parseFloat(document.getElementById('manualPlaceX').value),
    pz: parseFloat(document.getElementById('manualPlaceZ').value),
    log: document.getElementById('logList').textContent,
  }));
  assert(ui.ox >= -0.88 && ui.ox <= 0.18 && ui.oz >= -0.41 && ui.oz <= 0.41, 'v5 随机目标在扩展范围');
  assert(ui.px >= -0.88 && ui.px <= 0.18 && ui.pz >= -0.41 && ui.pz <= 0.41, 'v5 随机放置在扩展范围');
  assert(Math.hypot(ui.px - ui.ox, ui.pz - ui.oz) >= 0.099, 'v5 随机目标/放置最小距离 >= 0.10m');

  // v5_single 单步闭环（前端 hist 长度 160 -> 后端通过）
  await page.selectOption('#instrSel', '1');
  await page.waitForTimeout(300);
  await page.click('#btnStep');
  await page.waitForFunction(() => document.getElementById('kpiStep').textContent.startsWith('1 /'), null, { timeout: 30000 });
  ui = await page.evaluate(() => ({
    kpiStep: document.getElementById('kpiStep').textContent,
    log: document.getElementById('logList').textContent,
    infer: document.getElementById('inferBadge').textContent,
    safetyCells: document.querySelectorAll('#safetyHeat .sh-cell').length,
  }));
  assert(ui.kpiStep === '1 / 200', 'v5_single 单步后 kpiStep=1 / 200: ' + ui.kpiStep);
  assert(ui.log.includes('gate=') && ui.infer.includes('ms') && !ui.log.includes('推理请求失败'), 'v5_single 单步推理成功（hist_len=160）');
  assert(ui.safetyCells === 65, 'v5_single 安全矩阵渲染 12×5+列均值');

  // 切回 v5_dual 单步闭环
  await page.selectOption('#versionSel', 'v5_dual');
  await page.waitForTimeout(600);
  await page.click('#btnStep');
  await page.waitForFunction(() => document.getElementById('kpiStep').textContent.startsWith('1 /'), null, { timeout: 30000 });
  ui = await page.evaluate(() => ({
    version: document.getElementById('versionSel').value,
    kpiStep: document.getElementById('kpiStep').textContent,
    log: document.getElementById('logList').textContent,
    infer: document.getElementById('inferBadge').textContent,
    camCol1: getComputedStyle(document.getElementById('camCol1')).display,
    cam1NonEmpty: (() => { const c = document.getElementById('camCanvas1'); const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data; let s = 0; for (let i = 0; i < d.length; i += 97) s += d[i]; return s > 0; })(),
  }));
  assert(ui.version === 'v5_dual' && ui.camCol1 !== 'none' && ui.cam1NonEmpty, '切回 v5_dual 恢复双相机画面');
  assert(ui.kpiStep === '1 / 200' && ui.log.includes('gate=') && !ui.log.includes('推理请求失败'), 'v5_dual 单步推理成功（hist_len=160 + 双视角）');
  assert(ui.infer.includes('ms'), 'v5_dual 推理耗时显示');

  assert(errors.length === 0, '无 JS / 控制台错误' + (errors.length ? ': ' + errors.join(' | ') : ''));
  console.log('\nALL MODEL TEST V5 TESTS PASSED');
  await browser.close();
})().catch((e) => { console.error('\nTEST FAILED:', e.message); process.exit(1); });
