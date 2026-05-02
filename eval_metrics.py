#!/usr/bin/env python3
"""
Evaluate per-class detection metrics from inference predictions.

Ground truth is parsed from the same XML format used in training.
Predictions are read from infer_forest_detector.py output JSON.
"""

import argparse
import json
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple


def normalize_label(value: str) -> str:
    return value.strip().lower().replace(" ", "_")


def compose_label(tree_name: str, damage_name: str, label_mode: str) -> str:
    tree_name = normalize_label(tree_name)
    damage_name = normalize_label(damage_name)

    if label_mode == "tree":
        return tree_name
    if label_mode == "damage":
        return damage_name
    if label_mode == "tree_damage":
        return f"{tree_name}_{damage_name}"
    raise ValueError(f"Unsupported label mode: {label_mode}")


def box_iou(a: List[float], b: List[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    if union <= 0.0:
        return 0.0
    return inter_area / union


def load_ground_truth(
    data_root: Path,
    label_mode: str,
    allowed_images: set | None = None,
) -> Dict[str, List[Dict]]:
    by_image: Dict[str, List[Dict]] = defaultdict(list)
    data_root_resolved = data_root.resolve()

    for xml_path in data_root.rglob("Annotations/*.xml"):
        root = ET.parse(xml_path).getroot()
        filename = root.findtext("filename", default=f"{xml_path.stem}.jpg")
        basename_key = Path(filename).name
        image_path = xml_path.parent.parent / "Images" / Path(filename).name
        try:
            image_key = str(image_path.resolve().relative_to(data_root_resolved))
        except ValueError:
            image_key = basename_key

        if allowed_images is not None and image_key not in allowed_images and basename_key in allowed_images:
            image_key = basename_key

        if allowed_images is not None and image_key not in allowed_images:
            continue

        for obj in root.findall("object"):
            tree_name = obj.findtext("tree", default="unknown")
            damage_name = obj.findtext("damage", default="unknown")
            label_name = compose_label(tree_name, damage_name, label_mode)

            bndbox = obj.find("bndbox")
            if bndbox is None:
                continue
            xmin = float(bndbox.findtext("xmin", default="0"))
            ymin = float(bndbox.findtext("ymin", default="0"))
            xmax = float(bndbox.findtext("xmax", default="0"))
            ymax = float(bndbox.findtext("ymax", default="0"))
            if xmax <= xmin or ymax <= ymin:
                continue

            by_image[image_key].append({"label_name": label_name, "bbox_xyxy": [xmin, ymin, xmax, ymax]})

    return by_image


def normalize_prediction_key(image_path: str, image_key: str | None, data_root: Path) -> str:
    if image_key:
        return image_key

    candidate = Path(image_path)
    try:
        return str(candidate.resolve().relative_to(data_root.resolve()))
    except ValueError:
        return candidate.name


def load_predictions(predictions_path: Path, score_threshold: float, data_root: Path) -> Dict[str, List[Dict]]:
    raw = json.loads(predictions_path.read_text(encoding="utf-8"))
    by_image: Dict[str, List[Dict]] = {}

    for row in raw:
        image_key = normalize_prediction_key(row["image_path"], row.get("image_key"), data_root)
        filtered = []
        for pred in row.get("predictions", []):
            if float(pred["score"]) < score_threshold:
                continue
            filtered.append(
                {
                    "label_name": normalize_label(pred["label_name"]),
                    "bbox_xyxy": [float(x) for x in pred["bbox_xyxy"]],
                    "score": float(pred["score"]),
                }
            )
        filtered.sort(key=lambda x: x["score"], reverse=True)
        by_image[image_key] = filtered

    return by_image


def compute_metrics(
    gt_by_image: Dict[str, List[Dict]],
    pred_by_image: Dict[str, List[Dict]],
    iou_threshold: float,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, float]]:
    counts = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    all_images = set(gt_by_image.keys()) | set(pred_by_image.keys())

    for image_key in all_images:
        gt_list = gt_by_image.get(image_key, [])
        pred_list = pred_by_image.get(image_key, [])

        gt_by_class = defaultdict(list)
        for gt in gt_list:
            gt_by_class[gt["label_name"]].append(gt)

        pred_by_class = defaultdict(list)
        for pred in pred_list:
            pred_by_class[pred["label_name"]].append(pred)

        all_classes = set(gt_by_class.keys()) | set(pred_by_class.keys())
        for class_name in all_classes:
            gt_class = gt_by_class.get(class_name, [])
            pred_class = pred_by_class.get(class_name, [])
            matched_gt = set()

            for pred in pred_class:
                best_iou = 0.0
                best_idx = -1
                for idx, gt in enumerate(gt_class):
                    if idx in matched_gt:
                        continue
                    iou = box_iou(pred["bbox_xyxy"], gt["bbox_xyxy"])
                    if iou > best_iou:
                        best_iou = iou
                        best_idx = idx

                if best_idx >= 0 and best_iou >= iou_threshold:
                    counts[class_name]["tp"] += 1
                    matched_gt.add(best_idx)
                else:
                    counts[class_name]["fp"] += 1

            counts[class_name]["fn"] += len(gt_class) - len(matched_gt)

    per_class = {}
    total_tp = total_fp = total_fn = 0
    for class_name, c in sorted(counts.items()):
        tp = c["tp"]
        fp = c["fp"]
        fn = c["fn"]
        total_tp += tp
        total_fp += fp
        total_fn += fn

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        per_class[class_name] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    micro_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = (
        2 * micro_precision * micro_recall / (micro_precision + micro_recall)
        if (micro_precision + micro_recall) > 0
        else 0.0
    )
    overall = {
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "precision_micro": micro_precision,
        "recall_micro": micro_recall,
        "f1_micro": micro_f1,
    }
    return per_class, overall


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate per-class precision/recall/F1 from predictions.")
    parser.add_argument("--data-root", type=Path, required=True, help="Dataset root with Annotations/* XML files.")
    parser.add_argument("--predictions-json", type=Path, required=True, help="Path to predictions.json")
    parser.add_argument("--label-mode", choices=["tree", "damage", "tree_damage"], default="tree_damage")
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument("--output-json", type=Path, default=Path("./predictions/metrics.json"))
    parser.add_argument(
        "--full-dataset-eval",
        action="store_true",
        help="If set, evaluate against all ground-truth images, not only images present in predictions.json.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    pred_by_image = load_predictions(args.predictions_json, args.score_threshold, args.data_root)
    allowed_images = None if args.full_dataset_eval else set(pred_by_image.keys())
    gt_by_image = load_ground_truth(args.data_root, args.label_mode, allowed_images=allowed_images)

    per_class, overall = compute_metrics(gt_by_image, pred_by_image, args.iou_threshold)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "settings": {
            "label_mode": args.label_mode,
            "iou_threshold": args.iou_threshold,
            "score_threshold": args.score_threshold,
        },
        "overall": overall,
        "per_class": per_class,
    }
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("Overall:")
    print(
        f"  TP={overall['tp']} FP={overall['fp']} FN={overall['fn']} "
        f"Precision={overall['precision_micro']:.4f} Recall={overall['recall_micro']:.4f} F1={overall['f1_micro']:.4f}"
    )
    print("\nPer class:")
    for class_name, m in per_class.items():
        print(
            f"  {class_name:20s} "
            f"TP={m['tp']:6d} FP={m['fp']:6d} FN={m['fn']:6d} "
            f"P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f}"
        )
    print(f"\nSaved metrics to: {args.output_json}")


if __name__ == "__main__":
    main()
