# Architecture

## 1. System layers

```text
Browser UI (model-test.html + js/model_test_app.js)
    ├─ renders 3D scene at 128×128 fixed camera
    ├─ runs Robot.Simulator (kinematics, PD servo, gripper force control, Physics.World)
    ├─ sends 12 frames + instruction + state/action history to /api/step
    └─ executes returned action chunks at 4 Hz (0.25 s decisions, 240 Hz physics substeps)
            │
            ▼
server/infer_server.py (Python HTTP + PyTorch)
    ├─ version registry → model 1 / model 2 / unified VLA
    ├─ preprocessing + normalization from dataset metadata
    └─ gate + action chunk postprocessing
```

## 2. Simulation

- `js/robot.js` / `js/robot_v5.js`: 4-DOF arm (base yaw, shoulder, elbow, wrist) with analytic IK,
  forward kinematics, PD + gravity feedforward servo, torque limits and trajectory planning.
- `js/physics.js`: lightweight rigid body solver for the held/pushed object, table plane and
  parallel gripper finger dynamics (contact, Coulomb friction, force sensor).
- `js/capture_v*.js`: scene + scripted demo state machine used to capture datasets. The latest
  capture scene is `capture_v10.js` (varied-size obstacles, broad initial poses).
- `js/model_test_app.js`: closed-loop testbench. Loads version metadata from `/api/info`, sends
  `/api/step` requests, renders fixed camera and 3D views, optional custom obstacle controls.

## 3. Two-model policy (V8 family)

### Model 1 — `SafetyWorldModelTwoBox`

- Input: `video[12,3,128,128]` (single camera `cam0`) + `instruction_id` +
  `action_hist[160,9]` + `hist_mask[160]`.
- Outputs:
  - `safety[12,5]` in `[-1,1]` (future actuator safety/risk scores),
  - `bbox_grasp[4]` and `bbox_place[4]` normalized `xyxy` in the `cam0` frame,
  - `threshold_logits[12,5]`, `gate_logit`, `done_logit`.
- Training uses safety SmoothL1, threshold/gate auxiliary BCE, bbox visibility-weighted
  SmoothL1+GIoU, done BCE.

### Model 2 — `ActionChunkPolicy` + branches

- Input: `state_hist[12,43]` + `safety[12,5]` + `bbox[8] = [bbox_grasp, bbox_place]`.
- Base: `ActionChunkPolicy` (transformer over state/safety/bbox tokens) predicts
  `action_chunk[H,9]`.
- `v8_pure_base` adds:
  - `transport_head`: 22-D geometric features → actions for phase 6 (TRANSPORT);
  - `grasp_head`: 33-D features (incl. phase one-hot) → actions for phases 1/2
    (MOVE_ABOVE / DESCEND).
- Phase routing selects `grasp_head`, `transport_head`, or frozen base. Mode/force guards enforce
  hold during phases 5–7 and open during phases 8–10.
- Action vector: `[Δq1..Δq4 (rad/0.25s), mode one-hot (open/close/force), Δgap (m), F_target (N)]`.

### 43-D state layout

```text
q[4], qd[4], tau[4], tracking_err[4], q_des[4],
gap, gapVel, mode_one_hot[3], F0, F1, force_des, slip, contact,
phase_one_hot[11], ee_2d[2]
```

`q_des`, `err`, `force_des`, `slip`, `phase` are simulator/controller-internal signals. The
sensor-only experiments replace them with the 22-D subset:

```text
q[4], qd[4], tau[4], gap, gapVel, mode[3], F0, F1, contact, ee_2d[2]
```

## 4. Unified VLA variant

`training_v8_vla/model_vla.py` defines `UnifiedVLAModel`; `training_v8_vla_sensor_nohist*/`
defines `UnifiedVLASensorNoHist`:

- frozen visual-language backbone (`Model 1` pretrained weights, 7,012,419 params);
- state encoder + action query decoder (~5,290,505 trainable params);
- input `video + instruction_id + state_hist[12,22]` (nohist variant omits action history);
- output `action_chunk[2,9] + bbox_grasp + bbox_place` (no safety matrix);
- `done_logit` disabled in the nohist variant to avoid false early completion.

## 5. Data pipeline

```text
capture_v*.html/js  ──Playwright──►  dataset_*/episodes/ep_XXXXXX/
                                      ├─ frames/cam0/000000.png ...
                                      ├─ meta.json
                                      ├─ decisions.json
                                      └─ samples.jsonl
tools/finalize_dataset_v*.js ──► metadata/, samples/, stats/, dataset_card.md
tools/build_dataset_v9/v10_phase.js ──► phase labels (bbox_place, grasp/place done, masks)
training_v8/build_frame_cache_v8.py ──► uint8 memmap cache
```

Episode split rule (v8): 10 instructions × 10 initial-state cells; 80% train / 10% val / 10%
test. v10 uses the same cell structure with 5 episodes per cell (400/50/50), broader initial
poses and randomized obstacle shapes/sizes.
