#!/usr/bin/env python3
"""
Run inference with a trained forest detector checkpoint.

Examples:
  python3 infer_forest_detector.py \
    --checkpoint ./outputs/best_fasterrcnn.pt \
    --input ./data/Data_Set_Spruce_Bark_Beetle/vertical/Viken_20180918/Images \
    --output-dir ./predictions \
    --score-threshold 0.5
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List

import torch
from PIL import Image
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms.functional import pil_to_tensor
from torchvision.utils import draw_bounding_boxes


IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")


def create_model(num_classes: int, min_size: int, max_size: int) -> torch.nn.Module:
    model = fasterrcnn_resnet50_fpn(
        weights=None,
        weights_backbone=None,
        min_size=min_size,
        max_size=max_size,
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def load_checkpoint(checkpoint_path: Path, device: torch.device, min_size: int, max_size: int):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    label_map = checkpoint["label_map"]
    inverse_label_map: Dict[int, str] = {int(v): k for k, v in label_map.items()}

    model = create_model(num_classes=len(label_map) + 1, min_size=min_size, max_size=max_size)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, inverse_label_map


def gather_input_images(input_path: Path, max_images: int = 0) -> List[Path]:
    if input_path.is_file():
        return [input_path]

    images = []
    for suffix in IMAGE_SUFFIXES:
        images.extend(input_path.rglob(f"*{suffix}"))
    images = sorted(set(images))
    if max_images > 0:
        return images[:max_images]
    return images


def build_image_key(image_path: Path, input_path: Path) -> str:
    if input_path.is_dir():
        try:
            return str(image_path.resolve().relative_to(input_path.resolve()))
        except ValueError:
            pass
    return image_path.name


@torch.inference_mode()
def run_inference(model, image: Image.Image, device: torch.device):
    image_tensor = pil_to_tensor(image).float() / 255.0
    predictions = model([image_tensor.to(device)])[0]
    return predictions


def to_serializable_predictions(predictions, label_lookup: Dict[int, str], score_threshold: float):
    results = []
    boxes = predictions["boxes"].detach().cpu()
    labels = predictions["labels"].detach().cpu()
    scores = predictions["scores"].detach().cpu()

    for box, label_idx, score in zip(boxes, labels, scores):
        score_value = float(score.item())
        if score_value < score_threshold:
            continue

        x1, y1, x2, y2 = [float(v) for v in box.tolist()]
        label_int = int(label_idx.item())
        label_name = label_lookup.get(label_int, f"class_{label_int}")
        results.append(
            {
                "label_id": label_int,
                "label_name": label_name,
                "score": score_value,
                "bbox_xyxy": [x1, y1, x2, y2],
            }
        )

    return results


def draw_predictions(image: Image.Image, predictions, label_lookup: Dict[int, str], score_threshold: float) -> Image.Image:
    image_tensor = pil_to_tensor(image)
    boxes = predictions["boxes"].detach().cpu()
    labels = predictions["labels"].detach().cpu()
    scores = predictions["scores"].detach().cpu()

    keep_boxes = []
    keep_labels = []
    for box, label_idx, score in zip(boxes, labels, scores):
        score_value = float(score.item())
        if score_value < score_threshold:
            continue
        keep_boxes.append(box)
        label_int = int(label_idx.item())
        label_name = label_lookup.get(label_int, f"class_{label_int}")
        keep_labels.append(f"{label_name}: {score_value:.2f}")

    if keep_boxes:
        box_tensor = torch.stack(keep_boxes).to(dtype=torch.int64)
        drawn = draw_bounding_boxes(
            image_tensor,
            boxes=box_tensor,
            labels=keep_labels,
            colors="red",
            width=3,
            font_size=18,
        )
    else:
        drawn = image_tensor

    return Image.fromarray(drawn.permute(1, 2, 0).numpy())


def parse_args():
    parser = argparse.ArgumentParser(description="Run inference for forest detector.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to best_fasterrcnn.pt checkpoint.")
    parser.add_argument("--input", type=Path, required=True, help="Input image file or directory.")
    parser.add_argument("--output-dir", type=Path, default=Path("./predictions"), help="Directory for outputs.")
    parser.add_argument("--score-threshold", type=float, default=0.5, help="Minimum confidence score to keep.")
    parser.add_argument(
        "--write-json-min-score",
        type=float,
        default=None,
        help=(
            "Minimum score to write into predictions.json. "
            "Default: same as --score-threshold. "
            "Use a low value (e.g. 0.01) to export low-score boxes for threshold tuning while keeping "
            "--score-threshold higher for overlays."
        ),
    )
    parser.add_argument("--min-size", type=int, default=800, help="Minimum image size for detector transform.")
    parser.add_argument("--max-size", type=int, default=1333, help="Maximum image size for detector transform.")
    parser.add_argument(
        "--max-images",
        type=int,
        default=0,
        help="If > 0, only process this many input images (for quick smoke tests).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Inference device: cuda or cpu.",
    )
    parser.add_argument(
        "--save-annotated-images",
        action="store_true",
        help="If set, save images with drawn bounding boxes.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    model, inverse_label_map = load_checkpoint(args.checkpoint, device, args.min_size, args.max_size)
    image_paths = gather_input_images(args.input, args.max_images)
    if not image_paths:
        raise RuntimeError(f"No input images found at: {args.input}")

    json_min_score = (
        args.write_json_min_score if args.write_json_min_score is not None else args.score_threshold
    )

    all_results = []
    for image_path in image_paths:
        image = Image.open(image_path).convert("RGB")
        predictions = run_inference(model, image, device)
        parsed = to_serializable_predictions(predictions, inverse_label_map, json_min_score)

        image_record = {
            "image_path": str(image_path),
            "image_key": build_image_key(image_path, args.input),
            "num_predictions": len(parsed),
            "predictions": parsed,
        }
        all_results.append(image_record)

        if args.save_annotated_images:
            vis_image = draw_predictions(image, predictions, inverse_label_map, args.score_threshold)
            output_img = args.output_dir / f"{image_path.stem}_pred{image_path.suffix.lower()}"
            vis_image.save(output_img)

    output_json = args.output_dir / "predictions.json"
    with output_json.open("w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    print(f"Processed {len(image_paths)} images")
    print(f"Predictions saved to: {output_json}")
    if args.save_annotated_images:
        print(f"Annotated images saved under: {args.output_dir}")


if __name__ == "__main__":
    main()
