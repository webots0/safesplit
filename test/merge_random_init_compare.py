import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
files = [
    root / 'test' / 'random_init_20_compare_report.json',
    root / 'test' / 'random_init_20_compare_A.json',
    root / 'test' / 'random_init_20_compare_B.json',
]
merged = {'versions': {}, 'cases': 20}
for f in files:
    if not f.exists():
        continue
    d = json.loads(f.read_text(encoding='utf-8'))
    merged['versions'].update(d.get('versions', {}))
out = root / 'test' / 'random_init_20_compare_merged.json'
out.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding='utf-8')
order = ['v8_pure_base', 'v8_pure_base_sensor', 'v8_vla', 'v8_vla_dagger', 'v8_vla_dagger2',
         'v8_vla_sensor', 'v8_vla_sensor_nohist']
print('| 模型 | 20组通过 | 通过率 | pick_standard | pick_interior | move_standard | 平均落点误差(m) |')
print('|---|---:|---:|---:|---:|---:|---:|')
for name in order:
    r = merged['versions'].get(name)
    if not r:
        print(f'| {name} | - | - | - | - | - | - |')
        continue
    groups = r.get('by_group', {})
    def grp(k):
        g = groups.get(k)
        return f"{g['passed']}/{g['runs']}" if g else '-'
    dists = [row.get('dist_m') for row in r.get('rows', []) if isinstance(row.get('dist_m'), (int, float)) and row.get('result') != 'ERROR']
    mean_d = sum(dists) / len(dists) if dists else float('nan')
    print(f"| {name} | {r['passed']}/{r['runs']} | {100*r['rate']:.1f}% | {grp('pick_standard')} | {grp('pick_interior')} | {grp('move_standard')} | {mean_d:.4f} |")
