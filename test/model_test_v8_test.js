/* 模型测试页 v8 集成回归测试（dataset_v8 · 128×128 · 高位中央固定高度相机绕竖直轴随底座同步旋转 · 训练集 80%）
 * 需要先启动 server/infer_server.py --port 7860（v8 权重训练完成后）
 * 运行:
 *   node test/model_test_v8_test.js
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

function loadStepPayloadV8(epId, lMax) {
  const readFrames = () => {
    const out = [];
    for (let i = 0; i < 12; i++) {
      const p = path.join(ROOT, 'dataset_v8', 'episodes', epId, 'frames', 'cam0', String(i).padStart(6, '0') + '.png');
      out.push('data:image/png;base64,' + fs.readFileSync(p).toString('base64'));
    }
    return out;
  };
  const dec = JSON.parse(fs.readFileSync(path.join(ROOT, 'dataset_v8', 'episodes', epId, 'decisions.json'), 'utf8'));
  const ts = dec.timeline.task_start_frame;
  const st = dec.arrays.states[ts];
  return {
    frames: readFrames(),
    instruction_id: dec.instruction_id,
    action_hist: Array.from({ length: lMax }, () => new Array(9).fill(0)),
    hist_mask: new Array(lMax).fill(0),
    state_hist: Array.from({ length: 12 }, () => st.slice()),
  };
}

(async () => {
  console.log('== 后端 /api/info 与 v8 128×128 推理 ==');
  const info = await apiJson('GET', '/api/info');
  assert(info.ok === true, '/api/info 正常');
  const vids = (info.versions || []).map((v) => v.id);
  assert(vids.includes('v8') && vids.includes('v1'), 'versions 至少包含 v1 与 v8（缺失旧数据集的版本会被服务端跳过）: ' + vids.join(','));
  for (const legacy of ['v2', 'v3', 'v4', 'v5_single', 'v5_dual', 'v6']) {
    if (vids.includes(legacy)) console.log('  - legacy 版本可用: ' + legacy);
  }
  assert(info.default_version === 'v8', '默认版本为 v8: ' + info.default_version);
  const v8 = info.versions.find((v) => v.id === 'v8');
  assert(v8.dataset_dir === 'dataset_v8', 'v8 dataset_dir=dataset_v8');
  assert(String(v8.description).includes('1000 条') && String(v8.description).includes('25 epochs'), 'v8 元数据说明为 1000 条 / 模型1 25 epochs');
  assert(v8.num_views === 1 && v8.input_size === 128, 'v8 num_views=1 / input_size=128');
  assert(v8.l_max === 160 && v8.max_steps === 200, 'v8 l_max=160 / max_steps=200');
  assert(v8.free_layout === true, 'v8 free_layout=true');
  assert(String(v8.model1_checkpoint).replace(/\\/g, '/').includes('training_v8/outputs/model1/best.pt'), 'v8 model1 权重路径正确');
  assert(String(v8.model2_checkpoint).replace(/\\/g, '/').includes('training_v8/outputs/model2_stageb/best_pred.pt'), 'v8 model2 权重路径正确（best_pred.pt）');
  assert(v8.layout_ranges.target_x[0] === -0.88 && v8.layout_ranges.target_x[1] === 0.18 && v8.layout_ranges.target_z[0] === -0.41 && v8.layout_ranges.target_z[1] === 0.41, 'v8 目标/放置范围覆盖全可达桌面');
  assert(v8.initial_state && v8.initial_state.partitions.length === 10, 'v8 初始状态分区 S0–S9 共 10 个');
  assert(v8.cameras && v8.cameras.length === 1 && v8.cameras[0].id === 'cam0' && v8.cameras[0].tracking_mode === 'vertical_axis_rotation_matches_base_yaw', 'v8 cam0 元数据为高位绕竖直轴随底座同步相机');
  assert(v8.camera_tracking && v8.camera_tracking.enabled === true && v8.camera_tracking.height_fixed === true && v8.camera_tracking.rotation_only === true, 'v8 camera_tracking 元数据：高度固定、只旋转');
  assert(Math.abs(v8.camera_tracking.position[1] - 2.05) < 1e-6 && v8.camera_tracking.position[0] === -0.18, 'v8 相机位置 [-0.18, 2.05, 0] 固定');
  assert(v8.model1_metrics && Object.keys(v8.model1_metrics).length > 0 && v8.model2_metrics && Object.keys(v8.model2_metrics).length > 0, 'v8 模型指标存在');
  // 新版本 v8_ft500：新模型1（ft500 迁移训练）+ Stage B（500 条子集使用新模型1预测缓存微调）
  assert(vids.includes('v8_ft500'), 'versions 包含 v8_ft500: ' + vids.join(','));
  const vft = info.versions.find((v) => v.id === 'v8_ft500');
  assert(vft.dataset_dir === 'dataset_v8', 'v8_ft500 dataset_dir=dataset_v8');
  assert(vft.num_views === 1 && vft.input_size === 128 && vft.l_max === 160 && vft.max_steps === 200, 'v8_ft500 1×128 / L_MAX=160 / max_steps=200');
  assert(vft.free_layout === true && vft.initial_state && vft.initial_state.partitions.length === 10, 'v8_ft500 自由布局与 S0–S9 初始状态可用');
  assert(String(vft.model1_checkpoint).includes('training_v8_ft500') && String(vft.model1_checkpoint).includes('model1'), 'v8_ft500 model1 权重路径正确');
  assert(String(vft.model2_checkpoint).includes('training_v8_ft500') && String(vft.model2_checkpoint).includes('model2_stageb'), 'v8_ft500 model2 权重路径正确');
  assert(vft.cameras && vft.cameras.length === 1 && vft.cameras[0].tracking_mode === 'vertical_axis_rotation_matches_base_yaw', 'v8_ft500 相机元数据与 v8 一致');

  const payload = loadStepPayloadV8('ep_000001', 160);
  payload.version = 'v8';
  payload.force_model2 = true;
  const res = await apiJson('POST', '/api/step', payload);
  assert(res.ok === true && res.version === 'v8' && res.l_max === 160, 'v8 /api/step 正常（hist_len=160）');
  assert(res.num_views === 1 && res.input_size === 128, 'v8 推理返回 num_views=1 / input_size=128');
  assert(res.safety.length === 12 && res.safety[0].length === 5, 'v8 safety [12,5]');
  assert(res.bbox.length === 4 && res.bbox.every((v) => v >= 0 && v <= 1), 'v8 单 bbox [4] 归一化');
  assert(res.chunk.length === 12 && res.action.action9.length === 9, 'v8 action_chunk [12,9]');
  assert(res.action.action9.every((v) => Number.isFinite(v)) && Number.isFinite(res.done_prob), 'v8 输出数值有效');

  const resft = await apiJson('POST', '/api/step', Object.assign({}, payload, { version: 'v8_ft500' }));
  assert(resft.ok === true && resft.version === 'v8_ft500' && resft.l_max === 160, 'v8_ft500 /api/step 正常');
  assert(resft.safety.length === 12 && resft.safety[0].length === 5 && resft.bbox.length === 4 && resft.chunk.length === 12, 'v8_ft500 输出 shape 正确');
  assert(resft.action.action9.every((v) => Number.isFinite(v)) && Number.isFinite(resft.done_prob), 'v8_ft500 输出数值有效');

  // 检查 dataset_v8 划分：1000 条，train >= 80%
  {
    const sp = JSON.parse(fs.readFileSync(path.join(ROOT, 'dataset_v8', 'metadata', 'splits.json'), 'utf8'));
    const total = sp.train.length + sp.val.length + sp.test.length;
    assert(total === 1000 && sp.train.length === 800 && sp.val.length === 100 && sp.test.length === 100 && sp.train.length / total >= 0.8, `dataset_v8 划分 train=${sp.train.length}/1000 (80%), val=${sp.val.length}, test=${sp.test.length}`);
    const ds = JSON.parse(fs.readFileSync(path.join(ROOT, 'dataset_v8', 'stats', 'validation_report.json'), 'utf8'));
    assert(ds.passed === true, 'dataset_v8 18 项校验全部 PASS');
  }
  // 旧版本 v6 若数据集与权重可用则仍可推理（hist_len=160，input 256）
  if (vids.includes('v6')) {
    const dec = JSON.parse(fs.readFileSync(path.join(ROOT, 'dataset_v6', 'episodes', 'ep_000001', 'decisions.json'), 'utf8'));
    const st = dec.arrays.states[dec.timeline.task_start_frame];
    const readFrames = () => { const out = []; for (let i = 0; i < 12; i++) out.push('data:image/png;base64,' + fs.readFileSync(path.join(ROOT, 'dataset_v6', 'episodes', 'ep_000001', 'frames', 'cam0', String(i).padStart(6, '0') + '.png')).toString('base64')); return out; };
    const p6 = {
      version: 'v6', instruction_id: dec.instruction_id, frames: readFrames(),
      action_hist: Array.from({ length: 160 }, () => new Array(9).fill(0)), hist_mask: new Array(160).fill(0),
      state_hist: Array.from({ length: 12 }, () => st.slice()),
    };
    const r6 = await apiJson('POST', '/api/step', p6);
    assert(r6.ok === true && r6.version === 'v6' && r6.input_size === 256 && r6.num_views === 1, '旧 v6 版本仍按 256 单视角推理');
  } else {
    console.log('  - 跳过旧 v6 推理：dataset_v6 未在磁盘上');
  }

  console.log('== 测试网页 v8 128×128 单视角、相机随底座竖直轴旋转与全桌面布局 ==');
  const browser = await chromium.launch({ headless: true, args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('console', (m) => { if (m.type() === 'error') errors.push('console: ' + m.text()); });

  await page.goto(BASE + '/model-test.html', { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => document.querySelectorAll('#versionSel option').length >= 2, null, { timeout: 20000 });
  await page.waitForTimeout(800);
  let ui = await page.evaluate(() => ({
    version: document.getElementById('versionSel').value,
    initDisplay: getComputedStyle(document.getElementById('initStatePanel')).display,
    layoutDisplay: getComputedStyle(document.getElementById('layoutPanel')).display,
    layoutTitle: document.getElementById('layoutPanelTitle').textContent,
    camCol1: getComputedStyle(document.getElementById('camCol1')).display,
    partOpts: document.querySelectorAll('#initPartitionSel option').length,
    preview: document.getElementById('initPartitionPreview').textContent,
    modelInfo: document.getElementById('modelInfo').textContent,
    camHint: document.getElementById('camHint').textContent,
    camTag: document.getElementById('camTag').textContent,
    btnFixed: document.getElementById('btnViewFixed').textContent,
    log: document.getElementById('logList').textContent,
    objMin: document.getElementById('manualObjX').min,
    objMax: document.getElementById('manualObjX').max,
    canvasW: document.getElementById('camCanvas').width,
    canvasH: document.getElementById('camCanvas').height,
    camDataLen: document.getElementById('camCanvas').toDataURL('image/png').length,
  }));
  assert(ui.version === 'v8', '页面默认选中 v8');
  assert(ui.initDisplay !== 'none' && ui.layoutDisplay !== 'none' && ui.layoutTitle.includes('v8'), 'v8 显示 v8 初始状态与场景布局面板');
  assert(ui.camCol1 === 'none', 'v8 单视角隐藏 cam1 画面');
  assert(ui.modelInfo.includes('dataset_v8') && ui.modelInfo.includes('128×128') && ui.modelInfo.includes('L_MAX=160'), '模型信息显示 dataset_v8 / 128×128 / L_MAX=160');
  assert(ui.modelInfo.includes('高位中央固定高度相机') && ui.modelInfo.includes('绕竖直轴随底座偏航同步'), '模型信息显示高位中央固定高度+绕竖直轴随底座偏航同步相机');
  assert(ui.camHint.includes('高位') || ui.camHint.includes('竖直轴'), '相机提示说明高位固定高度/竖直轴同步');
  assert(ui.partOpts === 11 && /S[0-9]/.test(ui.preview), '初始状态分区 S0–S9 可用');
  assert(ui.objMin === '-0.88' && ui.objMax === '0.18', `手动目标 x 范围 [${ui.objMin},${ui.objMax}]`);
  assert(ui.canvasW === 128 && ui.canvasH === 128, `固定相机画布渲染尺寸为 128×128（实际 ${ui.canvasW}×${ui.canvasH}）`);
  assert(ui.camDataLen > 2000, 'v8 固定相机画面已渲染（PNG 数据长度 ' + ui.camDataLen + '）');
  assert(ui.camTag.includes('128×128') && ui.camTag.includes('绕竖直轴随底座同步'), '相机标签显示 128×128 且标明绕竖直轴随底座同步: ' + ui.camTag);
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
  assert(ui.ox === '-0.600' && ui.oz === '0.300' && ui.px === '0.100' && ui.pz === '0.300', 'v8 手动目标/放置位置在扩展范围内保持');
  assert(ui.log.includes('目标(-0.600, 0.300)') && ui.log.includes('放置区(0.100, 0.300)'), 'v8 日志显示扩展范围布局');

  // 自动随机布局范围保持扩展
  await page.check('#randomChk');
  await page.waitForTimeout(600);
  ui = await page.evaluate(() => ({
    ox: parseFloat(document.getElementById('manualObjX').value),
    oz: parseFloat(document.getElementById('manualObjZ').value),
    px: parseFloat(document.getElementById('manualPlaceX').value),
    pz: parseFloat(document.getElementById('manualPlaceZ').value),
  }));
  assert(ui.ox >= -0.88 && ui.ox <= 0.18 && ui.oz >= -0.41 && ui.oz <= 0.41, 'v8 随机目标在扩展范围');
  assert(ui.px >= -0.88 && ui.px <= 0.18 && ui.pz >= -0.41 && ui.pz <= 0.41, 'v8 随机放置在扩展范围');
  assert(Math.hypot(ui.px - ui.ox, ui.pz - ui.oz) >= 0.099, 'v8 随机目标/放置最小距离 >= 0.10m');

  // v8 单步闭环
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
    camTag: document.getElementById('camTag').textContent,
  }));
  assert(ui.kpiStep === '1 / 200', 'v8 单步后 kpiStep=1 / 200: ' + ui.kpiStep);
  assert(ui.canvasW === 128 && ui.camTag.includes('绕竖直轴随底座同步'), 'v8 推理后画布保持 128×128 且标签保持相机旋转说明');
  assert(ui.log.includes('gate=') && ui.infer.includes('ms') && !ui.log.includes('推理请求失败'), 'v8 单步推理成功（128×128 + hist_len=160 + 随臂旋转相机）');
  assert(ui.safetyCells === 65, 'v8 安全矩阵渲染 12×5+列均值');

  // 切换到新版本 v8_ft500：应保持 128×128、相机随底座旋转与全桌面布局
  await page.selectOption('#versionSel', 'v8_ft500');
  await page.waitForTimeout(900);
  ui = await page.evaluate(() => ({
    version: document.getElementById('versionSel').value,
    layoutTitle: document.getElementById('layoutPanelTitle').textContent,
    camTag: document.getElementById('camTag').textContent,
    canvasW: document.getElementById('camCanvas').width,
    modelInfo: document.getElementById('modelInfo').textContent,
  }));
  assert(ui.version === 'v8_ft500', '可切换到 v8_ft500');
  assert(ui.layoutTitle.includes('v8_ft500') && ui.canvasW === 128 && ui.camTag.includes('绕竖直轴随底座同步'), 'v8_ft500 网页显示新版本布局/128画布/竖直轴同步相机');
  assert(ui.modelInfo.includes('training_v8_ft500') || ui.modelInfo.includes('v8_ft500') || ui.modelInfo.includes('dataset_v8'), 'v8_ft500 模型信息正确显示');

  // 切换到另一个可用旧版本：不显示 v8 竖直轴同步标签；若 v5_dual 可用则恢复双相机画面
  const otherVersion = vids.includes('v5_dual') ? 'v5_dual' : (vids.includes('v1') ? 'v1' : null);
  if (otherVersion) {
    await page.selectOption('#versionSel', otherVersion);
    await page.waitForTimeout(800);
    ui = await page.evaluate(() => ({
      version: document.getElementById('versionSel').value,
      camCol1: getComputedStyle(document.getElementById('camCol1')).display,
      camTag: document.getElementById('camTag').textContent,
      canvasW: document.getElementById('camCanvas').width,
    }));
    assert(ui.version === otherVersion, `切回旧版本 ${otherVersion}`);
    if (otherVersion === 'v5_dual') assert(ui.camCol1 !== 'none', '切回 v5_dual 恢复双相机画面');
    assert(!ui.camTag.includes('绕竖直轴随底座同步'), `切回 ${otherVersion} 相机标签不含 v8 旋转说明`);
  }
  assert(errors.length === 0, '无 JS / 控制台错误' + (errors.length ? ': ' + errors.join(' | ') : ''));
  console.log('\nALL MODEL TEST V8 TESTS PASSED');
  await browser.close();
})().catch((e) => { console.error('\nTEST FAILED:', e.message); process.exit(1); });
