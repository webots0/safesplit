# Benchmarks and Evaluation Notes

Selected closed-loop results are stored in `benchmarks/reports/`. All numbers below come from the
local simulator testbench, not a physical robot.

## Protocol summary

- **20 random initial states** (`random_init_20_*`): fixed seed 20261220; 8 pick_standard,
  6 pick_interior, 6 move_standard; initial tool poses sampled in the original S0–S9 ranges
  (`x [-0.28,-0.06]`, `y [0.24,0.40]`, `z [-0.148,0.148]`) with fixed layouts.
- **50 random initial states** (`random_init_50_*`): fixed seed 2026122101; 20 pick_standard,
  15 pick_interior, 15 move_standard; same old-range initial poses; 50 unique poses.
- **30 broad-pose states** (`random_init_30_broadpose_v8_pure_base_v10_report.json`): 10 height
  bands (y 0.06–0.66 m) × 3 cases, x/z across the full reachable table, 12 pick_standard /
  9 pick_interior / 9 move_standard; 30 unique IK-valid poses.
- **Custom blocking obstacle** (`obstacle_block_*`): 20 cases (10 pick_standard + 10 move_standard),
  fixed obstacle at path midpoint `(0.03, 0.10)` with size `0.16×0.05×0.18 m`. The page records
  AABB-based obstacle intersection steps; current simulator physics does not include arm-obstacle
  rigid collisions, so this is an evaluation approximation.
- Pass criterion for task success: `result == 成功` and final object center distance to place
  <= 0.055 m.

## Results from the reference run

| Model | Test | Passed | Groups |
|---|---|---:|---|
| `v8_pure_base` | 20 old-range random poses | 17/20 (85.0%) | pick_std 7/8, pick_int 4/6, move 6/6 |
| `v8_pure_base_full1000` | 20 old-range random poses | 19/20 (95.0%) | 8/8, 5/6, 6/6 |
| `v8_pure_base_full1000` | 50 old-range random poses | 43/50 (86.0%) | 17/20, 11/15, 15/15 |
| `v8_vla_sensor_nohist_20ep` | 20 old-range random poses | 13/20 (65.0%) | 6/8, 5/6, 2/6 |
| `v8_vla_sensor_nohist_20ep_rest500` | 20 old-range random poses | 17/20 (85.0%) | 8/8, 4/6, 5/6 |
| `v8_vla_sensor_nohist_20ep_rest500` | same 50 old-range poses | 35/50 (70.0%) | 11/20, 9/15, 15/15 |
| `v8_pure_base_v10` | 20 old-range random poses | 17/20 (85.0%) | 8/8, 5/6, 4/6 |
| `v8_pure_base_v10` | 30 broad-height poses | 20/30 (66.7%) | 11/12, 5/9, 4/9 |
| `v8_pure_base_v10` | 20 blocking obstacle | 10/20 (50.0%) | pick_std 6/10, move 4/10 |
| `v8_pure_base_full1000` | 20 blocking obstacle | 3/20 (15.0%) | pick_std 1/10, move 2/10 |

Obstacle intersection observations:

- For both obstacle-blocking runs, **20/20 trajectories** intersected the custom obstacle under
  the AABB monitor; `passed_without_obstacle_intersection` was **0**.
- The v10 model improved task completion under the obstacle from 3/20 to 10/20, but did not learn
  genuine avoidance: the obstacle is not modeled as a rigid collision in physics and the training
  data does not contain dedicated detour demonstrations.

## Modular policy vs standard VLA

The project compares two routes under the same closed-loop test protocol:

- **Our model — two-model modular policy**: Model 1 predicts `safety[12,5]`, grasp/place boxes and
  `done`; Model 2 outputs action chunks conditioned on safety and boxes, with phase-routed
  base/grasp/transport branches.
- **Standard VLA — unified end-to-end VLA**: video + instruction + 22-D proprioceptive state
  directly output action chunks and dual boxes; no safety matrix and, in the no-hist variant, the
  `done` head is disabled to avoid premature completion.

| Protocol | Two-model modular | Standard VLA |
|---|---|---|
| Same 20 random poses (first-500 stage) | **17/20 (85.0%)** `v8_pure_base` | 13/20 (65.0%) `v8_vla_sensor_nohist_20ep` |
| Same 20 random poses (cumulative-1000 stage) | **19/20 (95.0%)** `v8_pure_base_full1000` | 17/20 (85.0%) `v8_vla_sensor_nohist_20ep_rest500` |
| Same 50 random poses (cumulative-1000 stage) | **43/50 (86.0%)** `v8_pure_base_full1000` | 35/50 (70.0%) `v8_vla_sensor_nohist_20ep_rest500` |

The modular route leads by 20 points at the first-500 (20-case) stage, 10 points at the
cumulative-1000 (20-case) stage, and 16 points at the cumulative-1000 (50-case) stage, while using
8.80M total parameters (Model 1 7.01M + Model 2 1.79M) versus 12.30M for the unified VLA. It also
exposes explicit intermediate outputs (safety matrix, dual boxes, `done`) that the unified VLA
does not. The unified VLA is structurally simpler, and both routes undergo sequential cumulative
training, but epochs and synthetic augmentation ratios are not strictly budget-matched across
stages.

## Caveats

- Sample sizes are small (20–50 cases); differences of a few cases are not statistically robust.
- The 20/50 old-range tests and the 30 broad-pose test use different initial-state distributions
  and should not be read as a single ranking.
- The current simulator's obstacle collision approximation is intentionally labeled as an
  evaluation metric only; see `README.md` limitations.
- Full per-case rows, end logs, reset logs and obstacle hit counts are in the JSON files under
  `benchmarks/reports/`. The `random_init_20_compare_merged.json` report includes a wider set of
  historical models from the same 20-case protocol.
