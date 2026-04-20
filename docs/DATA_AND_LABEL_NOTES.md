# Data and Label Notes

This note captures assumptions used by the training/inference scripts and practical guidance for future model iterations.

## Current Label Interpretation

Training script supports three label definitions:

- `tree`: class is derived from `<tree>`
- `damage`: class is derived from `<damage>`
- `tree_damage`: class is `<tree>_<damage>`

Observed labels in this dataset include:
- Tree: `spruce`, `pine`, `birch`, `aspen`, `other`
- Damage: mostly `other`, with rare `hd`

## Why `tree_damage` Is the Default Recommendation

`tree_damage` preserves species + damage context and keeps `spruce_hd` distinct from generic `hd` or non-damaged spruce.

This is usually better for pine/spruce bark beetle analysis where damage relevance depends on species.

## Class Imbalance

`hd` is much rarer than `other`.

Implications:
- Raw accuracy can look high while minority detection remains weak.
- Validation loss alone may not reflect minority-class quality.

Suggested mitigation in next iterations:
- Oversample images that include `hd` instances.
- Add class-aware sampling or weighted losses.
- Measure per-class precision/recall, not only aggregate loss.

## Bounding Boxes

The scripts parse VOC-style boxes:
- `xmin`, `ymin`, `xmax`, `ymax`

Invalid boxes where `xmax <= xmin` or `ymax <= ymin` are skipped.
Coordinates outside the image are clamped to valid image bounds before training targets are built.

## Dataset Discovery Rules

`train_forest_detector.py` discovers samples by scanning:
- `**/Annotations/*.xml`

For each annotation, it resolves the image by:
- XML `<filename>` in the sibling `Images/` folder when present
- Otherwise the annotation stem with common suffixes such as `.jpg`, `.jpeg`, or `.png`

This is more tolerant of mixed image extensions than the original same-stem `.jpg` assumption.

## Reproducibility Notes

Current split is random and controlled by:
- `--seed`
- `--val-ratio`

For very small subsets, the training script avoids empty train/validation splits where possible. If no validation split exists, checkpoint selection falls back to training loss.

## Prediction Identity

Inference writes:
- `image_path`: the full path processed at inference time
- `image_key`: a stable evaluation key, usually relative to the inference root

Evaluation prefers `image_key` so identically named images from different survey folders are not merged into one metric bucket.

If you need strict reproducibility across machines/runs:
- Keep the same seed
- Keep dataset file set unchanged
- Persist explicit train/val file lists in versioned metadata
