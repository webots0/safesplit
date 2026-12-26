/* 浏览器端自动化回归测试 (Playwright headless Chromium)
 * 运行: node test/browser_test.js
 * 需先启动本地静态服务: python -m http.server 8765
 */
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');

const URL = 'http://127.0.0.1:8765/index.html?quality=low';
const SHOTS = path.join(__dirname, 'shots');
if (!fs.existsSync(SHOTS)) fs.mkdirSync(SHOTS, { recursive: true });

function assert(cond, msg) {
  if (!cond) throw new Error('ASSERT FAILED: ' + msg);
  console.log('  ✓ ' + msg);
}

(async () => {
  const browser = await chromium.launch({
    headless: true,
    args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'],
  });
  const page = await browser.newPage({ viewport: { width: 1280, height: 720 } });
  const errors = [];
  page.on('pageerror', (e) => errors.push('pageerror: ' + e.message));
  page.on('console', (m) => { if (m.type() === 'error') errors.push('console: ' + m.text()); });
  global.__page = page;

  const txt = (sel) => page.textContent(sel);
  const num = async (sel) => parseFloat((await txt(sel)).replace(/[^\d.\-]/g, ''));
  const state = () => txt('#stateLabel');

  console.log('== 初始状态 ==');
  await page.goto(URL, { waitUntil: 'domcontentloaded' });
  await page.waitForTimeout(1000);
  assert((await state()) === '待机', '初始状态为待机');
  assert((await txt('#minForceVal')) === '2.6 N', '立方体最小夹持力 2.6 N');
  assert((await txt('#simTimeLabel')) === 'T+ 0.0 s', '计时器从 0 开始');
  const panelFit = await page.evaluate(() => {
    const p = document.querySelector('.panel-left');
    return { sh: p.scrollHeight, ch: p.clientHeight };
  });
  assert(panelFit.sh <= panelFit.ch + 1, `左面板在 720p 无需滚动 (${panelFit.sh}/${panelFit.ch})`);
  await page.screenshot({ path: path.join(SHOTS, '01_initial.png') });

  console.log('== 圆柱体 8N 全流程 ==');
  await page.click('#speedGroup button[data-speed="2"]');
  assert((await txt('#speedGroup button.active')) === '2.0×', '速度切换为 2.0×');
  await page.click('#objSelect [data-obj="cylinder"]');
  await page.waitForTimeout(250);
  assert((await txt('#minForceVal')) === '3.4 N', '圆柱体最小夹持力 3.4 N');
  assert((await txt('#forceHint')).includes('3.4 N'), '提示文字更新为 3.4 N');
  assert((await txt('#simTimeLabel')) === 'T+ 0.0 s', '切换对象后计时清零');
  await page.click('#viewCloseBtn');
  await page.waitForTimeout(700);
  await page.screenshot({ path: path.join(SHOTS, '02_cylinder_closeup_idle.png') });

  await page.click('#startBtn');
  await page.waitForFunction(() => /提升物体|水平搬运|下放物体/.test(document.getElementById('stateLabel').textContent), null, { timeout: 30000 });

  // 暂停/继续验证
  await page.click('#pauseBtn');
  const tPause = await txt('#simTimeLabel');
  await page.waitForTimeout(450);
  assert((await txt('#simTimeLabel')) === tPause, '暂停时仿真时间冻结');
  assert((await txt('#pauseBtn')) === '▶ 继续', '暂停按钮文字切换');
  await page.click('#pauseBtn');
  await page.waitForTimeout(300);

  const forceHold = await num('#forceBig');
  assert(forceHold > 7.4 && forceHold < 8.7, `夹持阶段力传感器读数 ≈ 8N (${forceHold})`);
  assert((await txt('#gripStatus')).includes('夹持稳定'), '状态标签显示夹持稳定');
  const margin = parseFloat(await txt('#marginVal'));
  assert(margin > 2.2 && margin < 3.2, `摩擦裕度合理 (${await txt('#marginVal')})`);
  const gapHold = await num('#gapVal');
  assert(gapHold > 57 && gapHold < 63, `夹持开口 ≈ 60mm (${gapHold}mm)`);
  await page.screenshot({ path: path.join(SHOTS, '03_cylinder_hold.png') });

  await page.waitForFunction(() => document.getElementById('stateLabel').textContent === '演示完成', null, { timeout: 60000 });
  await page.waitForTimeout(450);
  assert((await txt('#toast')).includes('夹取完成'), '完成提示出现');
  assert((await txt('#startBtn')) === '▶ 再次演示', '开始按钮变为再次演示');
  assert((await txt('#progressLabel')) === '100%', '进度 100%');
  assert((await txt('#gapVal')).startsWith('115.'), '完成后夹爪重新张开');
  await page.screenshot({ path: path.join(SHOTS, '04_cylinder_done.png') });

  console.log('== 再次演示 / 重置 ==');
  await page.click('#startBtn');
  await page.waitForTimeout(350);
  assert(/移至上空|张开夹爪/.test(await state()), '再次演示可重新启动 (当前: ' + (await state()) + ')');
  assert(await page.isDisabled('#startBtn'), '运行中开始按钮禁用');
  assert(await page.isDisabled('#objSelect [data-obj="cube"]'), '运行中对象选择禁用');
  await page.click('#resetBtn');
  await page.waitForTimeout(250);
  assert((await state()) === '待机', '重置回到待机');
  assert((await txt('#simTimeLabel')) === 'T+ 0.0 s', '重置后计时归零');

  console.log('== 立方体低夹持力失败流程 (1.5N) ==');
  await page.click('#objSelect [data-obj="cube"]');
  await page.waitForTimeout(200);
  await page.evaluate(() => {
    const s = document.getElementById('forceSlider');
    s.value = '1.5';
    s.dispatchEvent(new Event('input', { bubbles: true }));
  });
  assert((await txt('#forceVal')) === '1.5 N', '目标力显示 1.5 N');
  assert((await page.getAttribute('#forceHint', 'class')).includes('danger'), '低力提示切换为危险样式');
  assert((await txt('#forceHint')).includes('必然打滑'), '提示文字说明必然打滑');

  // 警告样式检查 (2.7N 接近阈值)
  await page.evaluate(() => {
    const s = document.getElementById('forceSlider');
    s.value = '2.8';
    s.dispatchEvent(new Event('input', { bubbles: true }));
  });
  assert((await page.getAttribute('#forceHint', 'class')).includes('warn'), '临界力提示切换为预警样式');

  await page.evaluate(() => {
    const s = document.getElementById('forceSlider');
    s.value = '1.5';
    s.dispatchEvent(new Event('input', { bubbles: true }));
  });
  await page.click('#viewResetBtn');
  await page.waitForTimeout(600);
  await page.click('#startBtn');
  await page.waitForFunction(() => document.getElementById('stateLabel').textContent === '夹取失败', null, { timeout: 60000 });
  await page.waitForTimeout(350);
  assert((await txt('#toast')).includes('夹持力不足'), '失败提示说明夹持力不足');
  assert((await page.getAttribute('#toast', 'class')).includes('error'), '失败提示为错误样式');
  assert((await txt('#gripStatus')).includes('失败'), '夹持状态显示失败');
  assert((await txt('#startBtn')) === '▶ 再次尝试', '按钮变为再次尝试');
  assert((await txt('#contactVal')).includes('mm'), '滑移读数可见: ' + (await txt('#contactVal')));
  await page.screenshot({ path: path.join(SHOTS, '05_cube_slip_fail.png') });

  console.log('== 1440×900 桌面布局 ==');
  await page.click('#resetBtn');
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.waitForTimeout(450);
  await page.screenshot({ path: path.join(SHOTS, '06_desktop_1440.png') });
  const engineVisible = await page.isVisible('.engine-card');
  assert(engineVisible, '1440×900 显示物理参数卡片');

  assert(errors.length === 0, '无 JS 运行时错误' + (errors.length ? ': ' + errors.join(' | ') : ''));
  console.log('\nALL BROWSER TESTS PASSED');
  await browser.close();
})().catch(async (e) => {
  console.error('\nTEST FAILED:', e.message);
  try { if (global.__page) await global.__page.screenshot({ path: path.join(SHOTS, 'failure.png') }); } catch (err) {}
  process.exit(1);
});
