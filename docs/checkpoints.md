# Checkpoints and Model Registry

Model weights are **not committed directly to Git**, but the core public checkpoints are available
as assets of the [SafeSplit v0.1.0 Release](https://github.com/webots0/safesplit/releases/tag/v0.1.0)
(MIT License). See [`../weights/README.md`](../weights/README.md) and
[`../weights/manifest.json`](../weights/manifest.json) for asset names, target paths and SHA256
checksums. Download and place them with:

```bash
python scripts/download_weights.py --set v10       # latest SafeSplit model
python scripts/download_weights.py --set full1000  # full1000 model
python scripts/download_weights.py --set vla       # unified VLA comparison model
python scripts/download_weights.py --set all
```

Each asset is placed at the exact path expected by `server/infer_server.py` and verified by
SHA256. `server/infer_server.py` scans the version registry in the source and loads any version
whose dataset directory and checkpoint files exist at the expected relative paths; missing versions
are skipped with a log line. Matching dataset bundles are published in the same Release and can be
installed with `python scripts/download_datasets.py --set v8|v10|all` — see
[`../datasets/README.md`](../datasets/README.md) and [`datasets.md`](datasets.md).

## Selected versions and expected paths

| Version | Dataset directory | Model 1 / unified checkpoint | Model 2 / unified checkpoint |
|---|---|---|---|
| `v8_pure_base` | `dataset_v8` | `training_v8_2box/outputs/model1_2box/best.pt` | `training_v8_pure_base/outputs/model2_pure_base/best_pred.pt` |
| `v8_pure_base_full1000` | `dataset_v8` | `training_v8_pure_base_full1000/outputs/model1_2box_rest500/best.pt` | `training_v8_pure_base_full1000/outputs/model2_pure_base_full1000/best_pred.pt` |
| `v8_pure_base_v10` | `dataset_v10_obstacle_pose` | `training_v8_pure_base_v10/outputs/model1_2box_v10/best.pt` | `training_v8_pure_base_v10/outputs/model2_pure_base_v10/best_pred.pt` |
| `v8_vla_sensor_nohist_20ep_rest500` | `dataset_v8` | `training_v8_vla_sensor_nohist_20ep_rest500/outputs/model_vla_sensor_nohist_20ep_rest500/best_pred.pt` | same unified checkpoint |

All other legacy versions are registered in `server/infer_server.py` (`VERSIONS`) with analogous
paths. To enable a version, place the dataset directory and checkpoint at its path and restart the
server.

## Parameter counts (local checkpoints)

| Architecture | Total params | Components |
|---|---:|---|
| Model 1 two-box (`SafetyWorldModelTwoBox`) | 7,012,419 | frame encoder 98,448 + heads |
| Model 2 pure-base branch wrapper (`ActionChunkPolicyPureBaseBranch`) | 1,792,301 | base 1,635,849 + transport_head 76,818 + grasp_head 79,634 |
| Model 2 sensor wrapper (`ActionChunkPolicyPureBaseSensor`, 22-D) | 1,788,589 | base 1,633,161 + transport 76,306 + grasp 79,122 |
| Unified VLA sensor no-hist (`UnifiedVLASensorNoHist`) | 12,302,924 | frozen visual-language backbone 7,012,419 + trainable action/fusion 5,290,505 |

## Reproducing the latest v10 checkpoint

The v10 experiment continues training from the full1000 weights on
`dataset_v10_obstacle_pose`:

1. `training_v8_pure_base_v10/train_model1_2box_v10.py` — model 1 two-box, 20 epochs
   (`configs/model1_2box_v10.yaml`); frame cache is built with
   `training_v8/build_frame_cache_v8.py --data-dir dataset_v10_obstacle_pose --cache-dir training_v8_pure_base_v10/cache`.
2. `training_v8_pure_base_v10/cache_preds_v10.py` — cache model 1 predictions on v10
   (`configs/model1_cache_v10.yaml`).
3. `training_v8_2box/train_model2_2box.py` — model 2 base (`configs/model2_base_v10.yaml`).
4. `training_v8_pure_base_v10/train_model2_transport_v10.py` —
   (`configs/model2_transport_v10.yaml`).
5. `training_v8_pure_base_v10/train_model2_grasp_v10.py` —
   (`configs/model2_grasp_v10.yaml`) produces the complete wrapper `model2_pure_base_v10`.

The v10 README at `training_v8_pure_base_v10/README.md` records the validation metrics from the
reference run. To start the v8 branch, follow `training_v8_pure_base/README.md`; VLA variants live
in `training_v8_vla*`.
