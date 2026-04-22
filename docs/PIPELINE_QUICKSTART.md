# Pipeline Quickstart

This is the shortest path from raw data to per-class metrics.

## 1) Setup

```bash
make setup
```

## 2) Train

```bash
make train
```

Optional CPU run:

```bash
make train DEVICE=cpu EPOCHS=5 NUM_WORKERS=0
```

For very small debug subsets, training may end up with no validation split. In that case the script still saves `best_fasterrcnn.pt` and selects it by training loss.

## 3) Inference

```bash
make infer
```

`predictions.json` now includes both `image_path` and `image_key`. When inference runs on a directory tree, `image_key` is relative to the provided input root so repeated basenames from different sites stay distinct in evaluation.

## 4) Evaluate

```bash
make eval
```

By default, evaluation only scores images present in `predictions.json`. Use `--full-dataset-eval` with `eval_metrics.py` if you want strict false-negative accounting across every annotated image under `DATA_ROOT`.

## 5) Full Pipeline

```bash
make all
```

## 6) Fast Sanity Check

```bash
make smoke-test
```

`smoke-test` runs a tiny CPU subset (`--max-samples` and `--max-images`) and writes results under `./.smoke/`.

For unit tests, use:

```bash
make test-install
make test
```

If `make test-install` cannot reach package indexes, it now leaves a warning in place and `make test` falls back to `python3 -m pytest` when `pytest` is already available in your active environment.

GPU variant:

```bash
make smoke-test-gpu
```

This writes to `./.smoke-gpu/` and exits early if CUDA is not available.

## Useful Overrides

- `DATA_ROOT`: dataset root folder
- `OUTPUT_DIR`: training artifacts directory
- `PRED_DIR`: inference and metrics outputs
- `LABEL_MODE`: `tree`, `damage`, or `tree_damage`
- `SCORE_THRESHOLD`: confidence threshold in inference/eval
- `IOU_THRESHOLD`: IoU match threshold for evaluation

Example:

```bash
make all DEVICE=cpu EPOCHS=3 SCORE_THRESHOLD=0.3 IOU_THRESHOLD=0.3
```
