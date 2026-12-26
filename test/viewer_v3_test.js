/* v3 数据集展示页回归测试 (Playwright headless Chromium)
 * 运行:
 *   node test/viewer_v3_test.js
 */
const http = require('http');
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');

const ROOT = path.resolve(__dirname, '..');
const MIME = { '.html': 'text/html; charset=utf-8', '.js': 'application/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8', '.json': 'application/json', '.png': 'image/png' };
function assert(cond, msg) { if (!cond) throw new Error('ASSERT FAILED: ' + msg); console.log('  ✓ ' + msg); }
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

  console.log('== 加载 v3 数据集展示页 ==');
  await page.goto(`http://127.0.0.1:${port}/dataset-viewer/v3.html`, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => document.querySelectorAll('.ep-btn').length === 2000, null, { timeout: 30000 });
  await page.waitForTimeout(500);
  assert((await page.title()).includes('v3') && (await page.title()).includes('2000'), '标题显示 v3 2000 Episodes');
  assert((await page.locator('.stat-card').count()) === 8, '顶部 8 个统计卡片');
  assert((await page.locator('.sh-cell:not(.mean-row)').count()) === 60, '安全矩阵 12×5 = 60 格');
  assert((await page.locator('.vid-thumb').count()) === 12, '视频窗口 12 帧');
  assert((await page.locator('.instr-item').count()) === 10, '10 条指令');
  assert((await page.locator('.obj-chip').count()) === 8, '场景物体 1 目标+2 干扰+5 障碍');
  const badge = await page.textContent('#validBadge');
  assert(badge.includes('PASS'), '验证徽章 PASS: ' + badge);
  assert((await page.locator('.ep-group').count()) === 10, 'Episode 列表按 10 条指令分组');
  assert((await page.locator('.ep-btn').count()) === 2000, '默认展示全部 2000 条 Episode');
  const initInfo = await page.evaluate(() => ({
    listCount: document.getElementById('epListCount').textContent,
    datasetInfo: document.getElementById('datasetInfo').textContent,
    stateOpts: document.querySelectorAll('#epFilterState option').length,
    playerBadge: document.getElementById('playerBadge').textContent,
  }));
  assert(initInfo.listCount.includes('2000/2000'), '列表计数显示 2000/2000');
  assert(initInfo.datasetInfo.includes('2000 Episodes') && initInfo.datasetInfo.includes('初始状态分区'), '概览显示 2000 条与初始状态');
  assert(initInfo.stateOpts === 11, '初始状态筛选包含 全部 + S0–S9 = 11 项');
  assert(initInfo.playerBadge === 'EP_000001', '默认显示 ep_000001');

  console.log('== 初始状态 / 任务 / 划分筛选 ==');
  await page.selectOption('#epFilterState', '3');
  await page.waitForTimeout(150);
  assert((await page.locator('.ep-btn').count()) === 200 && (await page.locator('.ep-group').count()) === 10, '初始状态 S3 筛选 = 200 条 / 10 组');
  await page.selectOption('#epFilterTask', 'pick');
  await page.selectOption('#epFilterState', '5');
  await page.waitForTimeout(150);
  assert((await page.locator('.ep-btn').count()) === 100 && (await page.locator('.ep-group').count()) === 5, 'pick + S5 筛选 = 100 条 / 5 组');
  await page.selectOption('#epFilterTask', '');
  await page.selectOption('#epFilterState', '');
  await page.selectOption('#epFilterSplit', 'test');
  await page.waitForTimeout(150);
  assert((await page.locator('.ep-btn').count()) === 300, 'test 划分 = 300 条');

  // 清除筛选并加载 ep_002000（pick / 紫色扁圆柱 / 状态 S9 / test）
  await page.evaluate(() => {
    for (const id of ['epFilterTask', 'epFilterTarget', 'epFilterState', 'epFilterSplit']) {
      const el = document.getElementById(id); el.value = ''; el.dispatchEvent(new Event('change', { bubbles: true }));
    }
  });
  await page.waitForTimeout(200);
  await page.evaluate(() => {
    const b = document.querySelector('.ep-btn[data-ep="ep_002000"]');
    if (b) b.click();
  });
  await page.waitForFunction(() => document.getElementById('playerBadge').textContent === 'EP_002000', null, { timeout: 15000 });
  await page.waitForTimeout(800);
  const ep2000 = await page.evaluate(() => ({
    badge: document.getElementById('episodeBadge').textContent,
    playerBadge: document.getElementById('playerBadge').textContent,
    info: document.getElementById('datasetInfo').textContent,
    scene: document.getElementById('sceneInfo').textContent,
    frame: document.getElementById('nowFrame').textContent,
    phase: document.getElementById('phasePill').textContent,
    img: (() => { const img = document.querySelector('#videoStrip img'); return img ? img.getAttribute('src') : ''; })(),
    active: document.querySelectorAll('.ep-btn.active').length,
  }));
  assert(ep2000.playerBadge === 'EP_002000', '切换到 ep_002000');
  assert(ep2000.badge.includes('ep_002000') && ep2000.badge.includes('pick') && ep2000.badge.includes('紫色扁圆柱'), '顶部徽章显示 ep_002000 pick 紫色扁圆柱');
  assert(ep2000.info.includes('S9') && ep2000.info.includes('初始工具位姿') && ep2000.info.includes('初始关节'), '概览显示初始状态 S9 / 工具位姿 / q_init');
  assert(ep2000.scene.includes('紫色扁圆柱'), '场景信息同步');
  assert(ep2000.img.includes('/dataset_v3/episodes/ep_002000/frames/'), '帧图片路径指向 dataset_v3/ep_002000');
  assert(ep2000.active === 1 && !ep2000.phase.includes('PRE-ROLL'), '当前 Episode 高亮且已选任务帧');

  // ep_000001 初始状态 S0
  await page.evaluate(() => document.querySelector('.ep-btn[data-ep="ep_000001"]').click());
  await page.waitForFunction(() => document.getElementById('playerBadge').textContent === 'EP_000001', null, { timeout: 15000 });
  await page.waitForTimeout(300);
  const ep1 = await page.evaluate(() => document.getElementById('datasetInfo').textContent);
  assert(ep1.includes('S0') && ep1.includes('ep_000001'), '切回 ep_000001 显示初始状态 S0');

  assert(errors.length === 0, '无 JS 运行时错误' + (errors.length ? ': ' + errors.join(' | ') : ''));
  console.log('\nALL VIEWER V3 TESTS PASSED');
  await browser.close(); srv.close();
})().catch((e) => { console.error('\nTEST FAILED:', e.message); process.exit(1); });
