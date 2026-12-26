# SafeSplit — Open-Source Release Checklist

## Already prepared in this folder

- [x] Standalone project directory (`open_source/robo-policy-testbench`, project name **SafeSplit**) separate from the original local experiment archive.
- [x] Clean top-level `README.md`, `LICENSE` (MIT), `CONTRIBUTING.md`, `THIRD_PARTY_NOTICES.md`.
- [x] `.gitignore` excludes datasets, model weights, caches, outputs, logs, screenshots and node_modules.
- [x] `.gitattributes` and `.editorconfig`.
- [x] `requirements.txt` and `package.json` (Node/Playwright).
- [x] Source code for web UI, simulator, capture tools, training experiments and tests.
- [x] Dataset cards and small metadata examples under `docs/datasets/`.
- [x] Selected benchmark reports under `benchmarks/reports/`.
- [x] Local user-profile absolute paths removed from copied source/docs; release server can start with zero loaded versions.
- [x] Server startup patched to skip unavailable versions and print a source-only-checkout message.

## Not included (intentional)

- Full image datasets are not committed to Git, but the two core bundles are published as assets
  of the public [v0.1.0 Release](https://github.com/webots0/safesplit/releases/tag/v0.1.0):
  `safesplit_dataset_v8.zip` (`dataset_v8` + `dataset_v9_phase`) and
  `safesplit_dataset_v10.zip` (`dataset_v10_obstacle_pose` + `dataset_v10_phase`); see
  `datasets/README.md` and `scripts/download_datasets.py`.
- Model checkpoints are not committed to Git, but core weights are published as assets of the
  same public Release; see `weights/README.md` and `scripts/download_weights.py`.
- Training caches/feature arrays `*.npy` / `*.pt` — regenerate via training scripts.
- Generated screenshots `test/shots/`, local logs, `__pycache__`, temporary patch scripts.
- Real-robot hardware code or private credentials (none present in the source tree).

## Before the first push

1. Review `README.md` and replace any project-specific wording or license holder if desired.
2. Run from this folder:

   ```bash
   python scripts/check_release.py
   # optional local sanity: start server on a spare port
   python server/infer_server.py --port 7861
   ```

3. Initialize and inspect Git (do not commit until you are ready):

   ```bash
   git init
   git add .
   git status
   git ls-files | sort | head -100
   # make sure no dataset_*/, *.pt, *.npy, node_modules/ or logs are staged
   git commit -m "Initial open-source release"
   git branch -M main
   ```

4. Create a GitHub repository and add the remote only when ready:

   ```bash
   git remote add origin <your-repo-url>
   git push -u origin main
   ```

5. If you want to distribute large datasets/checkpoints later, use GitHub Releases, Zenodo,
   Hugging Face Datasets/Models, or Git LFS, and update `docs/datasets.md` /
   `docs/checkpoints.md` with download links and licenses.
