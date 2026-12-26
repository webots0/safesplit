/* 模型测试页 v6 集成回归测试（单视角 256×256 · dataset_v6 · L_MAX=160）
 * 需要先启动 server/infer_server.py --port 7860（v6 权重训练完成后）
 * 运行:
 *   node test/model_test_v6_test.js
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

function loadStepPayloadV6(epId, lMax) {
  const readFrames = (view) => {
    const out = [];
    for (let i = 0; i < 12; i++) {
      const p = path.join(ROOT, 'dataset_v6', 'episodes', epId, 'frames', view, String(i).padStart(6, '0') + '.png');
      out.push('data:image/png;base64,' + fs.readFileSync(p).toString('base64'));
    }
    return out;
  };
  const dec = JSON.parse(fs.readFileSync(path.join(ROOT, 'dataset_v6', 'episodes', epId, 'decisions.json'), 'utf8'));
  const ts = dec.timeline.task_start_frame;
  const st = dec.arrays.states[ts];
  return {
    frames: readFrames('cam0'),
    instruction_id: dec.instruction_id,
    action_hist: Array.from({ length: lMax }, () => new Array(9).fill(0)),
    hist_mask: new Array(lMax).fill(0),
    state_hist: Array.from({ length: 12 }, () => st.slice()),
  };
}

(async () => {
  console.log('== 后端 /api/info 与 v6 256×256 推理 ==');
  const info = await apiJson('GET', '/api/info');
  assert(info.ok === true, '/api/info 正常');
  const vids = (info.versions || []).map((v) => v.id);
  assert(['v1', 'v2', 'v3', 'v4', 'v5_single', 'v5_dual', 'v6', 'v8'].every((v) => vids.includes(v)), 'versions 包含 v1-v4、v5_single/v5_dual、v6 与 v8');
  assert(info.default_version === 'v8', '默认版本为 v8: ' + info.default_version);
  const v6 = info.versions.find((v) => v.id === 'v6');
  assert(v6.dataset_dir === 'dataset_v6', 'v6 dataset_dir=dataset_v6');
  assert(v6.num_views === 1, 'v6 num_views=1（单固定相机）');
  assert(v6.input_size === 256, 'v6 input_size=256');
  assert(v6.l_max === 160 && v6.max_steps === 200, 'v6 l_max=160 / max_steps=200');
  assert(v6.free_layout === true, 'v6 free_layout=true');
  assert(String(v6.model1_checkpoint).replace(/\\/g, '/').includes('training_v6/outputs/model1/best.pt'), 'v6 model1 权重路径正确');
  assert(String(v6.model2_checkpoint).replace(/\\/g, '/').includes('training_v6/outputs/model2_stageb/best_pred.pt'), 'v6 model2 权重路径正确');
  assert(v6.layout_ranges.target_x[0] === -0.88 && v6.layout_ranges.target_x[1] === 0.18 && v6.layout_ranges.target_z[0] === -0.41 && v6.layout_ranges.target_z[1] === 0.41, 'v6 目标范围覆盖全可达桌面');
  assert(v6.initial_state && v6.initial_state.partitions.length === 10, 'v6 初始状态分区 S0–S9 共 10 个');
  assert(v6.model1_metrics && Object.keys(v6.model1_metrics).length > 0 && v6.model2_metrics && Object.keys(v6.model2_metrics).length > 0, 'v6 模型指标存在');
  assert(v6.model1_metrics.safety_mae != null && v6.model1_metrics.bbox_miou != null, 'v6 模型1 指标字段完整');

  const payload = loadStepPayloadV6('ep_000001', 160);
  payload.version = 'v6';
  payload.force_model2 = true;
  const res = await apiJson('POST', '/api/step', payload);
  assert(res.ok === true && res.version === 'v6' && res.l_max === 160, 'v6 /api/step 正常（hist_len=160）');
  assert(res.num_views === 1 && res.input_size === 256, 'v6 推理返回 num_views=1 / input_size=256');
  assert(res.safety.length === 12 && res.safety[0].length === 5, 'v6 safety [12,5]');
  assert(res.bbox.length === 4 && res.bbox.every((v) => v >= 0 && v <= 1), 'v6 单 bbox [4] 归一化');
  assert(res.chunk.length === 12 && res.action.action9.length === 9, 'v6 action_chunk [12,9]');
  assert(res.action.action9.every((v) => Number.isFinite(v)) && Number.isFinite(res.done_prob), 'v6 输出数值有效');

  // 旧版本 v5_dual 仍可推理（hist_len=160，双视角 128）
  {
    const readFrames = (view) => { const out = []; for (let i = 0; i < 12; i++) out.push('data:image/png;base64,' + fs.readFileSync(path.join(ROOT, 'dataset_v5', 'episodes', 'ep_000001', 'frames', view, String(i).padStart(6, '0') + '.png')).toString('base64')); return out; };
    const dec = JSON.parse(fs.readFileSync(path.join(ROOT, 'dataset_v5', 'episodes', 'ep_000001', 'decisions.json'), 'utf8'));
    const st = dec.arrays.states[dec.timeline.task_start_frame];
    const p5 = {
      version: 'v5_dual', instruction_id: dec.instruction_id, frames: readFrames('cam0'), frames_cam1: readFrames('cam1'),
      action_hist: Array.from({ length: 160 }, () => new Array(9).fill(0)), hist_mask: new Array(160).fill(0),
      state_hist: Array.from({ length: 12 }, () => st.slice()),
    };
    const r5 = await apiJson('POST', '/api/step', p5);
    assert(r5.ok === true && r5.version === 'v5_dual' && r5.input_size === 128 && r5.num_views === 2, '旧 v5_dual 版本仍按 128 双视角推理');
  }

  console.log('== 测试网页 v6 256×256 单视角与全桌面布局设置 ==');
  const browser = await chromium.launch({ headless: true, args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('console', (m) => { if (m.type() === 'error') errors.push('console: ' + m.text()); });

  await page.goto(BASE + '/model-test.html', { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => document.querySelectorAll('#versionSel option').length >= 8, null, { timeout: 20000 });
  await page.waitForTimeout(400);
  await page.selectOption('#versionSel', 'v6');
  await page.waitForTimeout(700);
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
    camTag: document.getElementById('camTag').textContent,
    btnFixed: document.getElementById('btnViewFixed').textContent,
    canvasW: document.getElementById('camCanvas').width,
    canvasH: document.getElementById('camCanvas').height,
    cam0DataLen: document.getElementById('camCanvas').toDataURL('image/png').length,
  }));
  assert(ui.version === 'v6', '页面默认选中 v6');
  assert(ui.initDisplay !== 'none' && ui.layoutDisplay !== 'none' && ui.layoutTitle.includes('v6'), 'v6 显示 v6 初始状态与场景布局面板');
  assert(ui.camCol1 === 'none', 'v6 单视角隐藏 cam1 画面');
  assert(ui.modelInfo.includes('dataset_v6') && ui.modelInfo.includes('256×256') && ui.modelInfo.includes('L_MAX=160'), '模型信息显示 dataset_v6 / 256×256 / L_MAX=160');
  assert(ui.partOpts === 11 && /S[0-9]/.test(ui.preview), '初始状态分区 S0–S9 可用');
  assert(ui.objMin === '-0.88' && ui.objMax === '0.18', `手动目标 x 范围扩展到全桌面可达区域 [${ui.objMin},${ui.objMax}]`);
  assert(ui.canvasW === 256 && ui.canvasH === 256, `固定相机画布渲染尺寸为 256×256（实际 ${ui.canvasW}×${ui.canvasH}）`);
  assert(ui.camTag.includes('256×256') && ui.btnFixed.includes('256×256'), '相机标签与按钮显示 256×256');
  assert(ui.cam0DataLen > 2000, 'v6 固定相机画面已渲染（PNG 数据长度 ' + ui.cam0DataLen + '）');
  assert(/初始状态 S[0-9]/.test(ui.log), '重置日志显示初始状态');

  // 手动设置扩展后的目标/放置位置
  await page.selectOption('#instrSel', '0');
  await page.waitForTimeout(250);
  await page.uncheck('#randomChk');
  await page.waitForTimeout(150);
  await page.fill('#manualObjX', '-0.600');
  await page.fill('#manualObjZ', '0.300');
  await page.fill('#manualPlaceX', '0.100');
  await page.fill('#manualPlaceZ', '0.300');
  await page.click('#btnApplyLayout');
  await page.waitForTimeout(500);
  ui = await page.evaluate(() => ({
    ox: document.getElementById('manualObjX').value,
    oz: document.getElementById('manualObjZ').value,
    px: document.getElementById('manualPlaceX').value,
    pz: document.getElementById('manualPlaceZ').value,
    log: document.getElementById('logList').textContent,
  }));
  assert(ui.ox === '-0.600' && ui.oz === '0.300' && ui.px === '0.100' && ui.pz === '0.300', 'v6 手动目标/放置位置在扩展范围内保持不被强制对齐');
  assert(ui.log.includes('目标(-0.600, 0.300)') && ui.log.includes('放置区(0.100, 0.300)'), 'v6 日志显示扩展范围布局');

  // 自动随机布局范围保持扩展
  await page.check('#randomChk');
  await page.waitForTimeout(600);
  ui = await page.evaluate(() => ({
    ox: parseFloat(document.getElementById('manualObjX').value),
    oz: parseFloat(document.getElementById('manualObjZ').value),
    px: parseFloat(document.getElementById('manualPlaceX').value),
    pz: parseFloat(document.getElementById('manualPlaceZ').value),
  }));
  assert(ui.ox >= -0.88 && ui.ox <= 0.18 && ui.oz >= -0.41 && ui.oz <= 0.41, 'v6 随机目标在扩展范围');
  assert(ui.px >= -0.88 && ui.px <= 0.18 && ui.pz >= -0.41 && ui.pz <= 0.41, 'v6 随机放置在扩展范围');
  assert(Math.hypot(ui.px - ui.ox, ui.pz - ui.oz) >= 0.099, 'v6 随机目标/放置最小距离 >= 0.10m');

  // v6 单步闭环（前端渲染 256×256 帧 + 后端 v6 推理）
  await page.selectOption('#instrSel', '1');
  await page.waitForTimeout(400);
  await page.click('#btnStep');
  await page.waitForFunction(() => document.getElementById('kpiStep').textContent.startsWith('1 /'), null, { timeout: 60000 });
  ui = await page.evaluate(() => ({
    kpiStep: document.getElementById('kpiStep').textContent,
    log: document.getElementById('logList').textContent,
    infer: document.getElementById('inferBadge').textContent,
    safetyCells: document.querySelectorAll('#safetyHeat .sh-cell').length,
    canvasW: document.getElementById('camCanvas').width,
  }));
  assert(ui.kpiStep === '1 / 200', 'v6 单步后 kpiStep=1 / 200: ' + ui.kpiStep);
  assert(ui.canvasW === 256, 'v6 推理后画布保持 256×256');
  assert(ui.log.includes('gate=') && ui.infer.includes('ms') && !ui.log.includes('推理请求失败'), 'v6 单步推理成功（256×256 + hist_len=160）');
  assert(ui.safetyCells === 65, 'v6 安全矩阵渲染 12×5+列均值');

  // 切回 v5_dual：画布恢复 128×128 且显示 cam1
  await page.selectOption('#versionSel', 'v5_dual');
  await page.waitForTimeout(800);
  ui = await page.evaluate(() => ({
    version: document.getElementById('versionSel').value,
    camCol1: getComputedStyle(document.getElementById('camCol1')).display,
    canvasW: document.getElementById('camCanvas').width,
    camTag: document.getElementById('camTag').textContent,
  }));
  assert(ui.version === 'v5_dual' && ui.camCol1 !== 'none', '切回 v5_dual 恢复双相机画面');
  assert(ui.canvasW === 128 && ui.camTag.includes('128×128'), '切回 v5_dual 画布恢复 128×128');

  assert(errors.length === 0, '无 JS / 控制台错误' + (errors.length ? ': ' + errors.join(' | ') : ''));
  console.log('\nALL MODEL TEST V6 TESTS PASSED');
  await browser.close();
})().catch((e) => { console.error('\nTEST FAILED:', e.message); process.exit(1); });
