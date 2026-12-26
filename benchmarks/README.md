# Benchmark Reports

This directory contains selected JSON reports produced by the closed-loop test scripts in
`test/`, using the local server (`server/infer_server.py --port 7860`). Each report contains
per-case initial poses, final object positions, distances, step counts, logs and (for obstacle
tests) AABB obstacle-intersection statistics.

| File | Protocol |
|---|---|
| `reports/random_init_20_compare_merged.json` | Same 20 random initial states across multiple models/versions (older comparison) |
| `reports/random_init_20_v8_pure_base_v10_report.json` | v10 model on the same 20 old-range random poses |
| `reports/random_init_50_pure_base_full1000_report.json` | v8_pure_base_full1000 on 50 random poses |
| `reports/random_init_50_vla_sensor_nohist_20ep_rest500_report.json` | VLA rest500 on the same 50 random poses |
| `reports/random_init_30_broadpose_v8_pure_base_v10_report.json` | v10 model on 30 broad-height poses (10 height bands) |
| `reports/obstacle_block_pure_base_full1000_report.json` | full1000 model on 20 custom path-blocking obstacle cases |
| `reports/obstacle_block_v8_pure_base_v10_report.json` | v10 model on the same 20 custom blocking-obstacle cases |

Protocol details and caveats are in [`../docs/benchmarks.md`](../docs/benchmarks.md). In particular,
the obstacle intersection metric is an AABB approximation; the simulator does not include rigid
arm/object-versus-obstacle collision.
