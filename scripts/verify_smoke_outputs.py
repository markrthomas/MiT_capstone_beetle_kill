#!/usr/bin/env python3
"""
Validate smoke-test artifacts with explicit pass/fail gates.
"""

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify smoke-test prediction and metric artifacts.")
    parser.add_argument("--predictions-json", type=Path, required=True)
    parser.add_argument("--metrics-json", type=Path, required=True)
    parser.add_argument("--expected-images", type=int, default=1)
    parser.add_argument("--min-total-predictions", type=int, default=1)
    parser.add_argument("--min-images-with-predictions", type=int, default=1)
    return parser.parse_args()


def _load_json(path: Path):
    if not path.exists():
        raise SystemExit(f"Missing expected file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    args = parse_args()
    predictions = _load_json(args.predictions_json)
    metrics = _load_json(args.metrics_json)

    num_images = len(predictions)
    total_predictions = sum(len(row.get("predictions", [])) for row in predictions)
    images_with_predictions = sum(1 for row in predictions if row.get("predictions"))
    overall = metrics.get("overall", {})
    required_metric_keys = {"tp", "fp", "fn", "precision_micro", "recall_micro", "f1_micro"}

    if num_images < args.expected_images:
        raise SystemExit(
            f"Smoke verify failed: expected at least {args.expected_images} images, found {num_images}."
        )
    if total_predictions < args.min_total_predictions:
        raise SystemExit(
            "Smoke verify failed: total predictions below threshold "
            f"({total_predictions} < {args.min_total_predictions})."
        )
    if images_with_predictions < args.min_images_with_predictions:
        raise SystemExit(
            "Smoke verify failed: images with predictions below threshold "
            f"({images_with_predictions} < {args.min_images_with_predictions})."
        )
    if not required_metric_keys.issubset(overall.keys()):
        missing = sorted(required_metric_keys - set(overall.keys()))
        raise SystemExit(f"Smoke verify failed: metrics JSON missing keys: {missing}")

    print(
        "Smoke verify passed: "
        f"images={num_images}, total_predictions={total_predictions}, "
        f"images_with_predictions={images_with_predictions}, "
        f"overall_f1={overall.get('f1_micro', 0.0):.4f}"
    )


if __name__ == "__main__":
    main()
