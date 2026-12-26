/* 数据集展示网页回归测试 (Playwright headless Chromium)
 * 运行:
 *   node test/viewer_test.js
 */
const http = require('http');
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');

const ROOT = path.resolve(__dirname, '..');
const SHOTS = path.join(__dirname, 'shots');
const MIME = { '.html': 'text/html; charset=utf-8', '.js': 'application/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8', '.json': 'application/json', '.png': 'image/png' };

function assert(cond, msg) {
  if (!cond) throw new Error('ASSERT FAILED: ' + msg);
  console.log('  ✓ ' + msg);
}

function startServer() {
  return new Promise((resolve) => {
    const srv = http.createServer((req, res) => {
      const p = path.normalize(path.join(ROOT, decodeURIComponent(req.url.split('?')[0])));
      if (!p.startsWith(ROOT) || !fs.existsSync(p) || fs.statSync(p).isDirectory()) { res.writeHead(404); res.end(); return; }
      res.writeHead(200, { 'Content-Type': MIME[path.extname(p).toLowerCase()] || 'application/octet-stream' });
      fs.createReadStream(p).pipe(res);
    });
    srv.listen(0, '127.0.0.1', () => resolve(srv));
  });
}

(async () => {
  const srv = await startServer();
  const port = srv.address().port;
  const browser = await chromium.launch({ headless: true, args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('console', (m) => { if (m.type() === 'error') errors.push('console: ' + m.text()); });

  console.log('== 加载与初始渲染 ==');
  await page.goto(`http://127.0.0.1:${port}/dataset-viewer/index.html`, { waitUntil: 'domcontentloaded' });
  await page.waitForTimeout(1000);
  assert((await page.title()).includes('数据集查看器'), '页面标题正确');
  assert((await page.locator('.stat-card').count()) === 8, '顶部 8 个统计卡片');
  assert((await page.locator('.sh-cell:not(.mean-row)').count()) === 60, '安全矩阵热图 12×5 = 60 个有效格');
  assert((await page.locator('.vid-thumb').count()) === 12, '视频窗口 12 帧缩略图');
  assert((await page.locator('.instr-item').count()) === 10, '指令列表 10 条');
  assert((await page.locator('.obj-chip').count()) === 8, '场景物体：1目标 + 2干扰 + 5障碍');
  const badge = await page.textContent('#validBadge');
  assert(badge.includes('PASS'), '验证徽章 PASS: ' + badge);

  // 默认选中帧为调用了模型 2 的代表性任务帧
  await page.evaluate(() => { const s = document.getElementById('frameSlider'); s.value = '53'; s.dispatchEvent(new Event('input', { bubbles: true })); });
  await page.waitForTimeout(200);
  const at53 = await page.evaluate(() => ({
    sample: document.getElementById('sampleId').textContent,
    phase: document.getElementById('phasePill').textContent,
    gateClass: document.getElementById('gateBox').className,
    actLen: document.getElementById('actionLenVal').textContent,
    gateText: document.getElementById('gateBox').textContent,
    bbox: document.getElementById('bboxCoords').textContent,
    stats: document.getElementById('actionHistStats').textContent,
    done: document.getElementById('doneLabels').textContent,
  }));
  assert(at53.sample.includes('t0042') && at53.sample.includes('frame 53'), '样本 ID / 帧号联动');
  assert(at53.phase.includes('LOWER'), '帧阶段显示 LOWER');
  assert(at53.actLen === '42', 'action_len = 42');
  assert(at53.stats.includes('跳过步数 0'), '动作历史声明不跳过步数');
  assert(at53.gateClass.includes('call') && at53.gateText.includes('调用模型 2'), '门控判定调用模型 2');
  assert(at53.bbox.includes('0.480'), '目标框坐标显示');
  assert(at53.done.includes('done_now=0'), '完成标签显示');

  // 安全热图 + 热图颜色
  const heat = await page.evaluate(() => {
    const cells = Array.from(document.querySelectorAll('.sh-cell:not(.mean-row)'));
    const bgs = cells.map((c) => c.style.background);
    return { total: cells.length, unique: new Set(bgs).size, masked: document.querySelectorAll('.sh-cell.masked').length };
  });
  assert(heat.total === 60 && heat.unique > 3, `安全热图颜色多样 (${heat.unique} 种颜色)`);
  const gateUi = await page.evaluate(() => ({
    lowCells: document.querySelectorAll('.sh-cell.mean-row.low').length,
    badge: document.getElementById('gateBadge').textContent,
    legend: document.querySelector('.heat-legend').textContent,
  }));
  assert(gateUi.lowCells === 2, `帧 53 有两列均值 < 0.95 高亮 (${gateUi.lowCells})`);
  assert(gateUi.badge.includes('任一执行器列均值') && gateUi.badge.includes('44/72'), '顶部徽章显示新门控规则与调用步数: ' + gateUi.badge);
  assert(gateUi.legend.includes('列均值') && gateUi.legend.includes('0.95'), '热图下方说明新门控依据');

  // 切换到 safe 帧（FORCE_RAMP f=31）
  await page.evaluate(() => { const s = document.getElementById('frameSlider'); s.value = '31'; s.dispatchEvent(new Event('input', { bubbles: true })); });
  await page.waitForTimeout(200);
  const at31 = await page.evaluate(() => ({
    phase: document.getElementById('phasePill').textContent,
    gateClass: document.getElementById('gateBox').className,
    gateText: document.getElementById('gateBox').textContent,
  }));
  assert(at31.phase.includes('FORCE_RAMP'), '帧 31 阶段 FORCE_RAMP');
  assert(at31.gateClass.includes('hold') && at31.gateText.includes('全 0 默认动作') && at31.gateText.includes('全部 ≥ 0.95'), '安全帧门控显示全部列均值≥0.95 / 不调用模型2 / 默认0动作');

  // pre-roll
  await page.evaluate(() => { const s = document.getElementById('frameSlider'); s.value = '3'; s.dispatchEvent(new Event('input', { bubbles: true })); });
  await page.waitForTimeout(200);
  const pre = await page.evaluate(() => ({
    noticeVisible: !document.getElementById('preRollNotice').classList.contains('hidden'),
    bodyHidden: document.getElementById('sampleBody').classList.contains('hidden'),
    phase: document.getElementById('phasePill').textContent,
  }));
  assert(pre.noticeVisible && pre.bodyHidden && pre.phase.includes('PRE-ROLL'), 'pre-roll 帧显示提示并隐藏样本');

  // 状态通道切换与播放
  await page.evaluate(() => { const s = document.getElementById('frameSlider'); s.value = '53'; s.dispatchEvent(new Event('input', { bubbles: true })); });
  await page.selectOption('#stateChannelSel', 'grip');
  await page.waitForTimeout(150);
  assert((await page.textContent('#stateChannelInfo')).includes('force_L'), '状态通道切换为夹爪力');
  await page.click('#btnPlay');
  const p1 = await page.textContent('#nowFrame');
  await page.waitForTimeout(700);
  const p2 = await page.textContent('#nowFrame');
  assert(p1 !== p2, `播放推进帧 (${p1} → ${p2})`);
  await page.click('#btnPlay');
  assert((await page.textContent('#btnPlay')).includes('播放'), '暂停后按钮恢复');

  // 时间轴点击
  const tl = await page.locator('#timelineCanvas').boundingBox();
  await page.mouse.click(tl.x + tl.width * 0.65, tl.y + 30);
  await page.waitForTimeout(200);
  const fAfter = await page.evaluate(() => document.getElementById('frameSlider').value);
  assert(Number(fAfter) > 40, `点击时间轴跳转帧 (frame ${fAfter})`);

  // bbox / EE 开关不报错
  await page.click('#toggleBbox'); await page.click('#toggleBbox');
  await page.click('#toggleEE'); await page.click('#toggleEE');
  await page.waitForTimeout(100);

  // 截图
  await page.evaluate(() => { const s = document.getElementById('frameSlider'); s.value = '53'; s.dispatchEvent(new Event('input', { bubbles: true })); });
  await page.waitForTimeout(200);
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({ path: path.join(SHOTS, 'viewer_final_top.png') });
  await page.evaluate(() => document.querySelector('.inspector-panel').scrollIntoView({ block: 'start' }));
  await page.waitForTimeout(200);
  await page.screenshot({ path: path.join(SHOTS, 'viewer_final_inspector.png') });
  await page.evaluate(() => document.querySelector('.charts-panel').scrollIntoView({ block: 'start' }));
  await page.waitForTimeout(200);
  await page.screenshot({ path: path.join(SHOTS, 'viewer_final_charts.png') });

  // 1280 宽度无横向溢出
  await page.setViewportSize({ width: 1280, height: 800 });
  await page.waitForTimeout(400);
  const overflow = await page.evaluate(() => ({ sw: document.documentElement.scrollWidth, cw: document.documentElement.clientWidth }));
  assert(overflow.sw <= overflow.cw + 1, `1280 宽度无横向溢出 (${overflow.sw}/${overflow.cw})`);

  // ---------------- 200 条 Episode 选择 / 分类筛选 ----------------
  console.log('== Episode 分类选择器 ==');
  assert((await page.locator('.ep-group').count()) === 10, 'Episode 列表按 10 条指令分 10 组');
  assert((await page.locator('.ep-btn').count()) === 200, '默认展示全部 200 条 Episode');
  await page.selectOption('#epFilterTask', 'move');
  await page.waitForTimeout(100);
  assert((await page.locator('.ep-btn').count()) === 100 && (await page.locator('.ep-group').count()) === 5, '按任务类型 move 筛选 = 100 条 / 5 组');
  await page.selectOption('#epFilterTask', 'pick');
  await page.selectOption('#epFilterSplit', 'test');
  await page.waitForTimeout(100);
  assert((await page.locator('.ep-btn').count()) === 15, 'pick + test 筛选 = 5 条指令 × 3 条 = 15');
  // 按目标物体筛选蓝色圆柱 + 推动
  await page.selectOption('#epFilterTask', 'move');
  await page.selectOption('#epFilterTarget', '1');
  await page.selectOption('#epFilterSplit', '');
  await page.waitForTimeout(100);
  const filtered = await page.evaluate(() => ({
    btns: document.querySelectorAll('.ep-btn').length,
    groups: document.querySelectorAll('.ep-group').length,
    head: document.querySelector('.ep-group-head') ? document.querySelector('.ep-group-head').textContent : '',
  }));
  assert(filtered.btns === 20 && filtered.groups === 1, 'move + 蓝色圆柱体 筛选 = 20 条 / 1 组');
  assert(filtered.head.includes('推动') && filtered.head.includes('蓝色圆柱体'), '分组标题显示任务类型与目标物体');

  // 点击切换到 ep_000043（move / 蓝色圆柱体 / train）
  await page.evaluate(() => {
    const b = document.querySelector('.ep-btn[data-ep="ep_000043"]');
    if (b) b.click();
  });
  await page.waitForTimeout(500);
  const ep43 = await page.evaluate(() => ({
    badge: document.getElementById('episodeBadge').textContent,
    playerBadge: document.getElementById('playerBadge').textContent,
    subtitle: document.getElementById('subtitle').textContent,
    info: document.getElementById('datasetInfo').textContent,
    scene: document.getElementById('sceneInfo').textContent,
    frame: document.getElementById('nowFrame').textContent,
    phase: document.getElementById('phasePill').textContent,
    samples: [...document.querySelectorAll('.stat-card')].map((c) => c.textContent).join(' | '),
    activeBtns: document.querySelectorAll('.ep-btn.active').length,
    gate: document.getElementById('gateBadge').textContent,
    imgLoaded: (() => { const img = document.querySelector('#videoStrip img'); return !!(img && img.getAttribute('src') && img.getAttribute('src').includes('/ep_000043/frames/')); })(),
  }));
  assert(ep43.badge.includes('ep_000043') && ep43.badge.includes('move'), '切换后顶部徽章显示 ep_000043 · move · 蓝色圆柱体');
  assert(ep43.playerBadge === 'EP_000043', `播放器右上角标签同步为当前 Episode (${ep43.playerBadge})`);
  assert(ep43.subtitle.includes('ep_000043') && ep43.info.includes('推动蓝色圆柱体'), '切换后概览与副标题同步更新');
  assert(ep43.scene.includes('蓝色圆柱体') && ep43.scene.includes('已隐藏重复干扰物'), '蓝色圆柱目标隐藏重复干扰物并在场景区标注');
  assert(ep43.frame.includes('/65') && ep43.phase.includes('TRANSPORT'), '切换后播放器帧数/阶段为 ep_000043 (move 推动)');
  assert(ep43.samples.includes('66') && ep43.gate.includes('/55'), '统计卡片与门控徽章按新 Episode 更新');
  assert(ep43.activeBtns === 1 && ep43.imgLoaded, '当前 Episode 高亮且帧图片路径切换到 dataset_v0/ep_000043');

  // 切换到 ep_000200（pick / 紫色扁圆柱 / test），清除筛选
  await page.evaluate(() => {
    for (const id of ['epFilterTask', 'epFilterTarget', 'epFilterSplit']) {
      const el = document.getElementById(id);
      el.value = '';
      el.dispatchEvent(new Event('change', { bubbles: true }));
    }
  });
  await page.waitForTimeout(150);
  assert((await page.locator('.ep-btn').count()) === 200, '清除筛选恢复 200 条');
  await page.evaluate(() => {
    const b = document.querySelector('.ep-btn[data-ep="ep_000200"]');
    if (b) b.click();
  });
  await page.waitForTimeout(500);
  const ep200 = await page.evaluate(() => ({
    badge: document.getElementById('episodeBadge').textContent,
    scene: document.getElementById('sceneInfo').textContent,
    frame: document.getElementById('nowFrame').textContent,
    phase: document.getElementById('phasePill').textContent,
    info: document.getElementById('datasetInfo').textContent,
    gate: document.getElementById('gateBadge').textContent,
    noOverflow: document.documentElement.scrollWidth <= document.documentElement.clientWidth + 1,
  }));
  assert(ep200.badge.includes('ep_000200') && ep200.badge.includes('pick') && ep200.badge.includes('紫色扁圆柱'), '切换后顶部徽章显示 ep_000200 · pick · 紫色扁圆柱');
  assert(ep200.scene.includes('紫色扁圆柱') && ep200.info.includes('test'), '切换后场景目标与数据划分(test)更新');
  assert(ep200.frame.includes('/81') && !ep200.phase.includes('PRE-ROLL'), 'ep_000200 为 pick 轨迹（82 帧，默认选中任务帧）');
  assert(ep200.gate.includes('调用') && ep200.noOverflow, 'ep_000200 门控统计更新且无横向溢出');
  await page.screenshot({ path: path.join(SHOTS, 'viewer_multi_episode.png') });

  assert(errors.length === 0, '无 JS 运行时错误' + (errors.length ? ': ' + errors.join(' | ') : ''));
  console.log('\nALL VIEWER TESTS PASSED');
  await browser.close();
  srv.close();
})().catch((e) => { console.error('\nTEST FAILED:', e.message); process.exit(1); });
