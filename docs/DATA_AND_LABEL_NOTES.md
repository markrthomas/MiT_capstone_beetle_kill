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

## Dataset Discovery Rules

`train_forest_detector.py` discovers samples by scanning:
- `**/Annotations/*.xml`

For each annotation, it expects image path:
- sibling folder `Images/` with the same stem and `.jpg` extension.

## Reproducibility Notes

Current split is random and controlled by:
- `--seed`
- `--val-ratio`

If you need strict reproducibility across machines/runs:
- Keep the same seed
- Keep dataset file set unchanged
- Persist explicit train/val file lists in versioned metadata

