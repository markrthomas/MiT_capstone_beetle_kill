#!/usr/bin/env python3
"""
Sweep confidence thresholds on predictions.json to maximize F1 for spruce_hd
(or another class name) using the same IoU matching as eval_metrics.py.

Inference must export low-score boxes into predictions.json, e.g.:

  python3 infer_forest_detector.py ... --score-threshold 0.5 \\
    --write-json-min-score 0.01

Then run this script on that JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval_metrics import compute_metrics, load_ground_truth, normalize_label


def read_raw_predictions(path: Path) -> Dict[str, List[dict]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    by_image: Dict[str, List[dict]] = {}
    for row in raw:
        image_key = Path(row["image_path"]).name
        preds = []
        for p in row.get("predictions", []):
            preds.append(
                {
                    "label_name": normalize_label(p["label_name"]),
                    "bbox_xyxy": [float(x) for x in p["bbox_xyxy"]],
                    "score": float(p["score"]),
                }
            )
        preds.sort(key=lambda x: x["score"], reverse=True)
        by_image[image_key] = preds
    return by_image


def filter_by_threshold(raw_by_image: Dict[str, List[dict]], t: float) -> Dict[str, List[dict]]:
    out: Dict[str, List[dict]] = {}
    for key, preds in raw_by_image.items():
        kept = [p for p in preds if p["score"] >= t]
        kept.sort(key=lambda x: x["score"], reverse=True)
        out[key] = kept
    return out


def parse_args():
    p = argparse.ArgumentParser(description="Tune score threshold for best spruce_hd F1.")
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--predictions-json", type=Path, required=True)
    p.add_argument("--label-mode", choices=["tree", "damage", "tree_damage"], default="tree_damage")
    p.add_argument("--iou-threshold", type=float, default=0.5)
    p.add_argument("--target-class", type=str, default="spruce_hd", help="Per-class F1 to maximize.")
    p.add_argument("--t-min", type=float, default=0.0)
    p.add_argument("--t-max", type=float, default=0.6)
    p.add_argument("--t-step", type=float, default=0.025)
    p.add_argument(
        "--full-dataset-eval",
        action="store_true",
        help="Evaluate against all GT images (not only those in predictions.json).",
    )
    p.add_argument("--output-json", type=Path, default=None, help="Optional path to save sweep table JSON.")
    return p.parse_args()


def frange(a: float, b: float, step: float) -> List[float]:
    if step <= 0:
        raise ValueError("t-step must be positive")
    out = []
    x = a
    while x <= b + 1e-9:
        out.append(round(x, 6))
        x += step
    return out


def main():
    args = parse_args()
    target = normalize_label(args.target_class)
    raw = read_raw_predictions(args.predictions_json)

    allowed_images = None if args.full_dataset_eval else set(raw.keys())
    gt_by_image = load_ground_truth(args.data_root, args.label_mode, allowed_images=allowed_images)

    rows = []
    best_t = None
    best_f1 = -1.0
    best_row = None

    for t in frange(args.t_min, args.t_max, args.t_step):
        pred_by_image = filter_by_threshold(raw, t)
        per_class, overall = compute_metrics(gt_by_image, pred_by_image, args.iou_threshold)
        m = per_class.get(
            target,
            {"tp": 0, "fp": 0, "fn": 0, "precision": 0.0, "recall": 0.0, "f1": 0.0},
        )
        row = {
            "score_threshold": t,
            "tp": m["tp"],
            "fp": m["fp"],
            "fn": m["fn"],
            "precision": m["precision"],
            "recall": m["recall"],
            "f1": m["f1"],
            "f1_micro": overall["f1_micro"],
        }
        rows.append(row)
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_t = t
            best_row = row

    print(f"Target class: {target}  (label-mode={args.label_mode}, IoU={args.iou_threshold})")
    print(f"Sweep: {args.t_min} .. {args.t_max} step {args.t_step}")
    print()
    if best_row is None:
        print("No thresholds evaluated.")
        return
    print(
        f"Best {target}: F1={best_row['f1']:.4f} at score_threshold={best_t:.4f} "
        f"(P={best_row['precision']:.4f} R={best_row['recall']:.4f} "
        f"TP={best_row['tp']} FP={best_row['fp']} FN={best_row['fn']})"
    )
    print(f"(Micro F1 at that threshold: {best_row['f1_micro']:.4f})")
    print()
    print("Top 10 by target F1:")
    for row in sorted(rows, key=lambda r: r["f1"], reverse=True)[:10]:
        print(
            f"  t={row['score_threshold']:.4f}  F1={row['f1']:.4f}  "
            f"P={row['precision']:.4f} R={row['recall']:.4f}  "
            f"TP={row['tp']} FP={row['fp']} FN={row['fn']}"
        )

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "target": target,
            "label_mode": args.label_mode,
            "iou_threshold": args.iou_threshold,
            "best": best_row,
            "rows": rows,
        }
        args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nWrote sweep table: {args.output_json}")


if __name__ == "__main__":
    main()
