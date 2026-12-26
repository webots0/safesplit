/* 将 dataset_v8 的 1000 条 Episode 划分为 train>=80%：800 train / 100 val / 100 test
 * val 单元: state_id == instruction_id；test 单元: state_id == (instruction_id+5)%10；其余 train
 * 更新每个 episode 的 meta.json / decisions.json / samples.jsonl 中的 split 字段。
 */
const fs = require('fs');
const path = require('path');
const ROOT = path.resolve(__dirname, '..');
const EP_ROOT = path.join(ROOT, 'dataset_v8', 'episodes');
const counts = { train: 0, val: 0, test: 0 };
const cells = {};
for (const epId of fs.readdirSync(EP_ROOT).filter((d) => /^ep_\d+$/.test(d)).sort()) {
  const dir = path.join(EP_ROOT, epId);
  const metaPath = path.join(dir, 'meta.json');
  const decPath = path.join(dir, 'decisions.json');
  const sampPath = path.join(dir, 'samples.jsonl');
  const meta = JSON.parse(fs.readFileSync(metaPath, 'utf8'));
  const ins = Number(meta.instruction_id), st = Number(meta.initial_state_id);
  const split = st === ins ? 'val' : (st === (ins + 5) % 10 ? 'test' : 'train');
  meta.split = split;
  fs.writeFileSync(metaPath, JSON.stringify(meta, null, 2));
  const dec = JSON.parse(fs.readFileSync(decPath, 'utf8'));
  dec.split = split;
  fs.writeFileSync(decPath, JSON.stringify(dec));
  const lines = fs.readFileSync(sampPath, 'utf8').split('\n').filter((x) => x.length > 0).map((line) => {
    const o = JSON.parse(line);
    o.split = split;
    return JSON.stringify(o);
  });
  fs.writeFileSync(sampPath, lines.join('\n') + '\n');
  counts[split]++;
  const key = ins + '_' + st;
  if (!cells[key]) cells[key] = split;
  else if (cells[key] !== split) throw new Error('cell split mismatch ' + key);
}
const cellSplitCounts = { train: 0, val: 0, test: 0 };
for (const k of Object.keys(cells)) cellSplitCounts[cells[k]]++;
console.log('episode counts:', counts, 'total', counts.train + counts.val + counts.test, 'train%', (100 * counts.train / (counts.train + counts.val + counts.test)).toFixed(1));
console.log('cell counts (5 ep each):', cellSplitCounts);
if (counts.train < 800 || counts.train + counts.val + counts.test !== 1000) process.exit(1);
