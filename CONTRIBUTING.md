# Contributing

Thanks for your interest in improving SafeSplit.

## Development setup

1. Create a Python virtual environment and install `requirements.txt`.
2. Install Node.js dependencies with `npm install` and run `npx playwright install chromium`.
3. Start the local inference/test server:

   ```bash
   python server/infer_server.py --port 7860
   ```

4. Open `http://127.0.0.1:7860/model-test.html`.

Datasets and model checkpoints are intentionally ignored by Git. See
`docs/datasets.md` and `docs/checkpoints.md` for the expected local layout and
how to regenerate assets.

## Pull requests

- Keep changes focused and describe the motivation in the PR.
- Do not commit datasets, model weights, caches, screenshots, or local logs.
- Run the relevant tests under `test/` when changing inference, simulation, or
  training code, and include the command plus result summary.
- Preserve the existing relative-path conventions (`ROOT`-based paths in Python
  and `ROOT`/`__dirname`/`path.resolve` in Node scripts). Do not hard-code
  machine-specific absolute paths.
- For visual/UI changes, include a short description of what was checked in
  `model-test.html` or the dataset viewer.

## Reporting issues

Please include:

- the script/model version involved,
- whether synthetic or real dataset assets were used,
- the exact command, relevant log excerpt, and expected vs actual behavior.
