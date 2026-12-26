# Datasets

Full image datasets are **not committed** to this repository. They are generated locally by the
provided capture tools and are ignored by `.gitignore`. Metadata examples and dataset cards are
included under `docs/datasets/` for schema reference. Core model weights are separately available
from the public [v0.1.0 Release](https://github.com/webots0/safesplit/releases/tag/v0.1.0); see
[`../weights/README.md`](../weights/README.md).

## Version summary

| Dataset | Episodes | Split | Main characteristics |
|---|---:|---|---|
| `dataset_v0` | small legacy | legacy | Original narrow table range / fixed tabletop layout |
| `dataset_v8` | 1000 | 800 train / 100 val / 100 test | 10 instructions × 10 initial-state cells × 10 episodes; single 128×128 `cam0`; L_MAX=160; table-wide target/place sampling; S0–S9 fixed initial-pose ranges (`x[-0.28,-0.06]`, `y[0.24,0.40]`, `z[-0.15,0.15]`); 5 obstacles with fixed base geometries but randomized positions |
| `dataset_v9_phase` | derived from v8 | same splits | Phase labels (`phase_a_train`, `phase_b_train`, `grasp_done_now`, `task_done_now`, `bbox_place`) referencing v8 frames |
| `dataset_v10_obstacle_pose` | 500 | 400 train / 50 val / 50 test | 10 instructions × 10 height bands × 5 episodes; 5 randomized obstacles (box/cylinder, varied sizes/positions); initial tool pose x/z over reachable table and y across 10 height bands 0.06–0.66 m; 128×128 camera; L_MAX=160 |
| `dataset_v10_phase` | derived from v10 | same splits | Phase labels / place-box labels referencing v10 frames |

## v10 detailed design

- Initial tool pose: `x ∈ [-0.88, 0.18] m`, `z ∈ [-0.41, 0.41] m`,
  `y ∈ [0.06, 0.66] m` divided into 10 height bands of 0.06 m each.
- `state_id` in v10 denotes the height band `0..9`; x/z are sampled over the full reachable
  table area and filtered by IK error ≤ 0.002 and non-overlap with target/obstacles.
- Obstacle generator per episode:
  - 5 obstacles, shape randomly `box` or `cylinder`;
  - box width/depth 0.03–0.14 m, height 0.025–0.18 m;
  - cylinder radius 0.012–0.05 m, height 0.03–0.18 m;
  - positions `x ∈ [-0.86, 0.16]`, `z ∈ [-0.40, 0.40]`,
    with rejection sampling to keep obstacles clear of the base and target/place circles.
- Episode split: `val` cells satisfy `height_band == instruction_id`,
  `test` cells satisfy `height_band == (instruction_id + 5) % 10`; remaining cells are train.
  Each cell contains 5 episodes; 80/10/10 cells split gives 400/50/50 episodes.

Observed v10 dataset statistics (from the local capture run):

- 500/500 episodes successful, 45,402 frames, 39,902 task samples;
- initial tool positions: x[-0.880, 0.159], y[0.060, 0.660], z[-0.406, 0.409];
  500 unique initial poses;
- 2500 obstacles: 1258 boxes + 1242 cylinders, with varied dimensions.

## On-disk format

```text
dataset_*/
├── episodes/ep_XXXXXX/
│   ├── frames/cam0/000000.png ...     # 128×128 RGB, 4 Hz
│   ├── meta.json                      # scene, objects, obstacles, initial state, camera
│   ├── decisions.json                 # arrays: times, states[43], action_exec[9],
│   │                                  # safety_target[12,5], action_target[12,9], ...
│   └── samples.jsonl                  # one index row per task frame
├── metadata/
│   ├── camera.json
│   ├── instructions.json
│   ├── objects.json
│   ├── initial_states.json
│   ├── normalization.json
│   └── splits.json
├── samples/{train,val,test}_index.jsonl
├── stats/dataset_stats.json, validation_report.json, layouts.json
└── dataset_card.md
```

### State / action / label shapes

| Field | Shape | Meaning |
|---|---|---|
| `states` | `[N, 43]` | 43-D state vector (see `docs/architecture.md`) |
| `action_exec` / `action_target` | `[N, 9]` | Δq4, mode one-hot(3), Δgap, F_target |
| `safety_target` | `[N, 12, 5]` | future 3 s actuator safety scores in `[-1,1]` |
| `bbox` | `[N, 4]` | normalized `xyxy` grasp box in `cam0` frame |
| `labels.bbox_place` | `[N, 4]` | projected place-zone box in `cam0` frame |
| `times` | `[N]` | decision time stamps |
| `action_slot` | `[N, 9]` | action history slot (zeros when gate holds) |

The v8/v10 `dataset_card.md` files are copied to `docs/datasets/` for reference; their original
text is preserved in those local dataset directories when generated.

## Regenerating a dataset

```bash
# Node dependencies: npm install && npx playwright install chromium
node tools/capture_v10_dataset.js       # writes dataset_v10_obstacle_pose/
node tools/finalize_dataset_v10.js      # writes metadata/, stats/, dataset_card.md
node tools/build_dataset_v10_phase.js   # writes dataset_v10_phase/
python training_v8/build_frame_cache_v8.py \
  --data-dir dataset_v10_obstacle_pose \
  --cache-dir training_v8_pure_base_v10/cache
```

`capture_v10_dataset.js` accepts `CAPTURE_LIMIT=n` for a quick smoke run and
`SHARD_START`/`SHARD_END` for parallel shards.
