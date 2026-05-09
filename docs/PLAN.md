# Development Plan — MiT Capstone: Bark Beetle Kill Detector

**As of:** 2026-05-09

## Current baseline

| Area | Status |
|------|--------|
| Model | Faster R-CNN (ResNet50-FPN backbone), Pascal-VOC XML annotations |
| Training | `train_forest_detector.py`; CPU + GPU smoke tests; configurable confidence threshold |
| Evaluation | Per-class precision / recall / F1; `eval_metrics.py` |
| Tests | pytest suite; CPU and GPU smoke assertions; automated CI workflow (PR #1) |
| State | `main`, clean; PR #1 merged — CI workflow, smoke hardening, metadata cleanup |
| Last commit | `f44c5fa` |

## Near-term (small, self-contained)

### 1 — Precision/recall curve output

`eval_metrics.py` reports threshold-locked P/R/F1. Add:

- Full PR curve sweep across confidence thresholds (0.1 → 0.9, step 0.05).
- AP (average precision) per class computed from the curve.
- `scripts/plot_pr_curve.py` that saves a PNG; hook into `make eval-plots`.

Exit: `make eval-plots` produces `artifacts/pr_curves.png` with one curve per class.

### 2 — Confusion matrix and per-image drill-down

- Add a confusion matrix dump (TP / FP / FN / TN per class at the default
  threshold) to `eval_metrics.py`.
- Add `scripts/visualize_predictions.py` — overlay predicted and ground-truth
  boxes on sample images for qualitative inspection.
- Both outputs saved under `artifacts/` (already `.gitignore`-listed).

### 3 — Dataset split reproducibility

The current `data_loader.py` does not fix a random seed for train/val splits.
- Add a `--seed` argument (default `42`).
- Save the split manifest (`train_files.txt`, `val_files.txt`) to `artifacts/`
  alongside each training run so results are reproducible.

### 4 — ONNX export

Add `scripts/export_onnx.py`:

- Load the trained checkpoint and call `torch.onnx.export`.
- Validate round-trip: run an ONNX Runtime inference pass on one image and
  assert boxes match PyTorch within tolerance.
- Smoke test in pytest (CPU-only, tiny random input).

Exit: `make export` produces `artifacts/detector.onnx` and the pytest export
test passes in CI.

## Medium-term (moderate scope)

### 5 — Data augmentation pipeline

Current training uses minimal augmentation. Add:

- Random horizontal flip (already in Torchvision `transforms`).
- Random brightness / contrast jitter to model aerial lighting variation.
- Optional mosaic augmentation for small-object detection robustness.
- Document the augmentation strategy in `docs/DATA_AND_LABEL_NOTES.md`.

### 6 — Backbone comparison experiment

ResNet50-FPN is a solid baseline. Run a lightweight comparison:

- MobileNetV3 (faster inference, smaller footprint).
- ResNet34-FPN (fewer parameters than R50).
- Log each run's mAP + inference speed to a CSV in `artifacts/`.
- Keep ResNet50 as the default; document findings in README.

### 7 — Confidence threshold tuning script improvement

The existing `scripts/` tuning script picks a single threshold. Improve it to:

- Grid-search threshold jointly with NMS IoU threshold.
- Report a Pareto front (precision vs. recall) for each class.
- Save results to `artifacts/threshold_sweep.csv`.

### 8 — Inference CLI

`infer_forest_detector.py` runs inference but has no user-facing argument
parser. Wrap it with `argparse` (or Typer for consistency with `pc-wsl-github-starter`):

```
python infer_forest_detector.py --checkpoint artifacts/model.pth \
    --image path/to/image.jpg --threshold 0.5 --output artifacts/out.jpg
```

Add a pytest smoke test that runs inference on a synthetic 3×224×224 tensor.

## Longer horizon

| Theme | Aim |
|-------|-----|
| Dataset expansion | Acquire or annotate more imagery; explore public aerial survey datasets |
| Semi-supervised labeling | Use model predictions on unlabeled imagery to bootstrap new annotations |
| Tile-based inference | Slide a detection window over high-resolution aerial tiles; merge overlapping boxes with soft-NMS |
| Web demo | Simple Gradio or Streamlit app that accepts an image upload and returns annotated output |
| Edge deployment | Quantize ONNX model (INT8 via ONNX Runtime); evaluate on a Jetson Nano or RPi 5 |

## How to use this file

- Convert line items into GitHub issues with acceptance criteria before starting.
- Keep `artifacts/` in `.gitignore`; commit summary CSVs or report PDFs only when
  they represent a reproducible milestone.
- Update the **Current baseline** table when major milestones land.
