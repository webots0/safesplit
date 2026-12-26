# Model Weights

SafeSplit's model weights are released publicly under the MIT License as GitHub Release assets
(they are not committed to Git, to keep the source repository small):

**Release:** [SafeSplit v0.1.0 — Model Weights](https://github.com/webots0/safesplit/releases/tag/v0.1.0)

| Asset | Size | Target path in repo | Purpose |
|---|---:|---|---|
| [`safesplit-v10-model1-two-box-best.pt`](https://github.com/webots0/safesplit/releases/download/v0.1.0/safesplit-v10-model1-two-box-best.pt) | 79.96 MiB | `training_v8_pure_base_v10/outputs/model1_2box_v10/best.pt` | Latest v10 Model 1 |
| [`safesplit-v10-model2-pure-base-best.pt`](https://github.com/webots0/safesplit/releases/download/v0.1.0/safesplit-v10-model2-pure-base-best.pt) | 6.89 MiB | `training_v8_pure_base_v10/outputs/model2_pure_base_v10/best_pred.pt` | Latest v10 Model 2 wrapper |
| [`safesplit-v10-model2-base-best.pt`](https://github.com/webots0/safesplit/releases/download/v0.1.0/safesplit-v10-model2-base-best.pt) | 18.87 MiB | `training_v8_pure_base_v10/outputs/model2_base_v10/best_pred.pt` | v10 Model 2 base (training) |
| [`safesplit-v10-model2-transport-best.pt`](https://github.com/webots0/safesplit/releases/download/v0.1.0/safesplit-v10-model2-transport-best.pt) | 6.58 MiB | `training_v8_pure_base_v10/outputs/model2_transport_v10/best_pred.pt` | v10 Model 2 transport (training) |
| [`safesplit-full1000-model1-two-box-best.pt`](https://github.com/webots0/safesplit/releases/download/v0.1.0/safesplit-full1000-model1-two-box-best.pt) | 79.96 MiB | `training_v8_pure_base_full1000/outputs/model1_2box_rest500/best.pt` | full1000 Model 1 |
| [`safesplit-full1000-model2-pure-base-best.pt`](https://github.com/webots0/safesplit/releases/download/v0.1.0/safesplit-full1000-model2-pure-base-best.pt) | 6.89 MiB | `training_v8_pure_base_full1000/outputs/model2_pure_base_full1000/best_pred.pt` | full1000 Model 2 wrapper |
| [`vla-sensor-nohist-20ep-rest500-best.pt`](https://github.com/webots0/safesplit/releases/download/v0.1.0/vla-sensor-nohist-20ep-rest500-best.pt) | 47.04 MiB | `training_v8_vla_sensor_nohist_20ep_rest500/outputs/model_vla_sensor_nohist_20ep_rest500/best_pred.pt` | Unified VLA comparison model |

Machine-readable checksums and paths are in [`manifest.json`](manifest.json).

## Download and place weights

Use the helper script from the repository root:

```bash
# Latest SafeSplit model (Model 1 + Model 2 wrapper + standalone branches)
python scripts/download_weights.py --set v10

# full1000 model
python scripts/download_weights.py --set full1000

# Unified VLA comparison model
python scripts/download_weights.py --set vla

# Everything
python scripts/download_weights.py --set all
```

The script downloads into the target paths listed in `manifest.json` and verifies SHA256 before
replacing files. Use `--force` to re-download existing files.

> Datasets are separate from weights: `server/infer_server.py` requires the corresponding
> `dataset_*` directory (or dataset metadata) to load a version. See
> [`../docs/datasets.md`](../docs/datasets.md) and [`../docs/checkpoints.md`](../docs/checkpoints.md).
