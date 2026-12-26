# Datasets

SafeSplit's full image datasets are **open-sourced under the MIT License** as public GitHub
Release assets, together with phase labels. They were captured entirely from the project's own 3D
simulator; no real-robot data or third-party datasets are included.

**Release:** [SafeSplit v0.1.0](https://github.com/webots0/safesplit/releases/tag/v0.1.0)

## Download (one dataset bundle per model family)

| Bundle | Models served | Contains | Episodes / split | Frames | Size |
|---|---|---|---|---:|---:|
| [`safesplit_dataset_v8.zip`](https://github.com/webots0/safesplit/releases/download/v0.1.0/safesplit_dataset_v8.zip) | `v8_pure_base`, `v8_pure_base_full1000`, `v8_vla_sensor_nohist_20ep_rest500` | `dataset_v8/` + `dataset_v9_phase/` | 1000 (800 train / 100 val / 100 test) | 87,875 | 1637.8 MiB |
| [`safesplit_dataset_v10.zip`](https://github.com/webots0/safesplit/releases/download/v0.1.0/safesplit_dataset_v10.zip) | `v8_pure_base_v10` | `dataset_v10_obstacle_pose/` + `dataset_v10_phase/` | 500 (400 train / 50 val / 50 test) | 45,402 | 851.3 MiB |

Each zip extracts `dataset_*` directories at the repository root. `dataset_v9_phase` and
`dataset_v10_phase` store only phase/place-box labels and split indexes; their frames reference the
corresponding image dataset under `frames/cam0/` (images are not duplicated).

```bash
python scripts/download_datasets.py --list
python scripts/download_datasets.py --set v8    # dataset_v8 + dataset_v9_phase
python scripts/download_datasets.py --set v10   # dataset_v10_obstacle_pose + dataset_v10_phase
python scripts/download_datasets.py --set all   # both bundles
```

The helper validates the archive SHA256, then safely extracts to the repository root. Checksums,
target directories and generation commands are also in
[`../datasets/manifest.json`](../datasets/manifest.json) and [`../datasets/README.md`](../datasets/README.md).

> `server/infer_server.py` requires the dataset directory (metadata, instructions, normalization,
> layouts) to load a model version. Downloading only weights and no dataset leaves the version list
> empty. Datasets are ignored by `.gitignore` and are not committed to Git; they live in the
> public Release.

## Dataset generation — how every episode is produced

All datasets come from the same deterministic browser pipeline:

```text
Playwright launches capture_v*.html/js
        │
        ├─ builds a 3D Three.js tabletop scene (robot, objects, obstacles, camera)
        ├─ scripted state machine performs a pick / move demo
        ├─ fixed 128×128 cam0 frame captured at 4 Hz (0.25 s decisions)
        ├─ 240 Hz physics substeps: arm PD + gravity feedforward, gripper force control, friction
        └─ writes episode files and label arrays
        │
        ▼
episodes/ep_XXXXXX/{frames/cam0/*.png, meta.json, decisions.json, samples.jsonl}
        │
        ▼
finalize_dataset_v*.js  ──► metadata/, samples/, stats/, dataset_card.md
build_dataset_v*_phase.js ──► phase labels (phase_id, phase_a/b, done, bbox_place)
```

### Shared label schema

| Field | Shape / meaning |
|---|---|
| `frames` | 12-frame history window of 128×128 RGB `cam0` images, 4 Hz (`window_sec=3`) |
| `states` | `[N, 43]`: `q4, qd4, tau4, tracking_err4, q_des4, gap, gapVel, mode3, F2, force_des, slip, contact, phase_one_hot11, ee_2d2` |
| `action_exec` / `action_target` | `[N, 9]`: `Δq[4]` (rad per 0.25 s), `mode_one_hot[3]`, `Δgap`, `F_target` |
| `safety_target` | `[N, 12, 5]`: future 3-second actuator safety scores in `[-1, 1]` |
| `bbox` | `[N, 4]`: normalized grasp box `xyxy` in the current `cam0` frame |
| `labels.bbox_place` | `[N, 4]`: projected place-zone box `xyxy` |
| `done_now` / `task_done_now` | completion labels |
| `phase_id` / `phase_a_train` / `phase_b_train` | phase labels in `dataset_v9_phase` / `dataset_v10_phase` |

Every episode has `L_MAX=160`, `state_dim=43`, `action_dim=9`, `safety_shape=[12,5]`,
`bbox_dim=4`, single view `cam0`. The camera is fixed above the table center at
`[-0.18, 2.05, 0] m`, always looking at `[-0.18, 0, 0] m`, and rotates around the vertical axis
with the arm base yaw `q[0]`.

---

## v8 bundle — for the v8 model family

**Models:** `v8_pure_base`, `v8_pure_base_full1000`, `v8_vla_sensor_nohist_20ep_rest500`
(or any v8 experiment using `dataset_v8` + `dataset_v9_phase`).

**Scale:** 1000 episodes, 87,875 frames, 76,875 task decision steps; split 800 train / 100 val /
100 test. All 1000/1000 episodes passed capture validation.

### Scene and sampling design

- **Instructions:** 10 fixed Chinese instructions covering pick (`拿起...放到...`) and move
  (`推...到...`) tasks, 5 target object types (red cube, blue cylinder, yellow cuboid, green tall
  box, purple flat cylinder);
- **Initial state cells (S0–S9):** 10 cells with fixed tool-pose ranges
  `x ∈ [-0.28, -0.06] m`, `y ∈ [0.24, 0.40] m`, `z ∈ [-0.15, 0.15] m`; a continuous pose is
  sampled inside the cell and converted to `q_init` with IK (gripper pointing down, `qd=0`);
- **Episodes:** 10 instructions × 10 initial-state cells × 10 episodes per cell = 1000;
- **Target and place zone:** sampled anywhere on the reachable tabletop; move supports arbitrary
  drag directions;
- **Obstacles:** 5 obstacles per episode with fixed base shapes (`O0` block, `O1` cylinder can,
  `O2` thin tall pillar, `O3` thin board, `O4` low bar) at randomized positions.

### Regeneration commands

```bash
# Node 18+; from repository root
npm install
npx playwright install chromium

node tools/capture_v8_dataset.js        # ep_000001–ep_000500 (500 episodes)
node tools/capture_v8_extra_dataset.js  # append ep_000501–ep_001000 (500 episodes)
node tools/finalize_dataset_v8.js       # metadata/, samples/, stats/, dataset_card.md
node tools/build_dataset_v9_phase.js    # derive dataset_v9_phase labels
```

`capture_v8_dataset.js` and `capture_v8_extra_dataset.js` support:

- `CAPTURE_LIMIT=N` — capture only N episodes for a quick smoke test;
- `SHARD_START` / `SHARD_END` — capture a shard range in parallel.

`dataset_v9_phase` is derived from `dataset_v8`: it adds `phase_id`, `phase_a_train`,
`phase_b_train`, `grasp_done_now`, `task_done_now` and `bbox_place` labels without copying frames.

---

## v10 bundle — for `v8_pure_base_v10`

**Models:** `v8_pure_base_v10` (obstacle + broad-initial-pose experiment).

**Scale:** 500 episodes, 45,402 frames, 39,902 task decision steps; split 400 train / 50 val /
50 test. All 500/500 episodes passed capture validation.

### Scene and sampling design

- **Instructions:** same 10 fixed instructions and 5 target object types as v8;
- **Initial tool pose (broad):**
  - `x ∈ [-0.88, 0.18] m`, `z ∈ [-0.41, 0.41] m` covering the full reachable tabletop;
  - `y ∈ [0.06, 0.66] m` split into 10 height bands of 0.06 m each;
  - `q_init` solved by IK with a vertical gripper and checked for IK error and overlap with the
    target/obstacles; the 500 captured initial poses are all distinct;
- **Obstacles:** 5 per episode, each randomly a box or cylinder with randomized position and size:
  - box: width/depth `0.03–0.14 m`, height `0.025–0.18 m`;
  - cylinder: radius `0.012–0.05 m`, height `0.03–0.18 m`;
  - valid position ranges `x ∈ [-0.86, 0.16] m`, `z ∈ [-0.40, 0.40] m`, clear of target/place zones;
  - total 2500 obstacles in the captured set: 1258 boxes + 1242 cylinders;
- **Episodes:** 10 instructions × 10 height bands × 5 episodes per cell = 500.

### Regeneration commands

```bash
# Node 18+; from repository root
node tools/capture_v10_dataset.js       # 500 episodes, supports CAPTURE_LIMIT / SHARD_START / SHARD_END
node tools/finalize_dataset_v10.js      # metadata/, samples/, stats/, dataset_card.md
node tools/build_dataset_v10_phase.js   # derive dataset_v10_phase labels
```

`dataset_v10_phase` stores phase labels / place boxes and references `dataset_v10_obstacle_pose`
frames without duplicating images.

---

## On-disk format

```text
dataset_*/
├── episodes/ep_XXXXXX/
│   ├── frames/cam0/000000.png ...     # 128×128 RGB, 4 Hz
│   ├── meta.json                      # scene, objects, obstacles, initial state, camera
│   ├── decisions.json                 # arrays: times, states[43], action_exec[9],
│   │                                  # safety_target[12,5], action_target[12,9], bbox, done...
│   └── samples.jsonl                  # one index row per task frame
├── metadata/
│   ├── camera.json
│   ├── instructions.json
│   ├── objects.json
│   ├── initial_states.json
│   ├── normalization.json
│   └── splits.json
├── samples/{train,val,test}_index.jsonl
├── stats/dataset_stats.json, validation_report.json, layouts.json, episode_summaries.json
└── dataset_card.md
```

Metadata examples and dataset cards are also copied under `docs/datasets/` for quick schema
reference.

## Using the downloaded datasets

After extraction, start the server and run the testbench:

```bash
python server/infer_server.py --port 7860
# open http://127.0.0.1:7860/model-test.html
```

Downloaded weights (`scripts/download_weights.py --set v10|full1000|vla|all`) plus the matching
dataset bundle (`scripts/download_datasets.py --set v10|v8|all`) enable the corresponding server
versions without retraining. Datasets are licensed under MIT, same as the repository code.
