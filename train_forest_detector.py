#!/usr/bin/env python3
"""
Train a PyTorch object detector on the spruce bark beetle survey dataset.

The dataset is expected to contain many survey folders, each with:
  - Images/*.jpg
  - Annotations/*.xml (Pascal VOC-like format with <tree>, <damage>, <bndbox>)

Example:
    python3 train_forest_detector.py \
      --data-root ./data/Data_Set_Spruce_Bark_Beetle \
      --label-mode tree_damage \
      --epochs 20 \
      --batch-size 2
"""

import argparse
import json
import random
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms.functional import pil_to_tensor


@dataclass
class Sample:
    image_path: Path
    annotation_path: Path


IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")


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


def discover_samples(data_root: Path) -> List[Sample]:
    samples: List[Sample] = []
    for annotation_path in data_root.rglob("Annotations/*.xml"):
        root = ET.parse(annotation_path).getroot()
        image_dir = annotation_path.parent.parent / "Images"
        candidate_names = [root.findtext("filename", default="").strip(), f"{annotation_path.stem}.jpg"]

        image_path = None
        for candidate_name in candidate_names:
            if not candidate_name:
                continue

            candidate_path = image_dir / Path(candidate_name).name
            if candidate_path.exists():
                image_path = candidate_path
                break

            stem = Path(candidate_name).stem or annotation_path.stem
            for suffix in IMAGE_SUFFIXES:
                suffix_candidate = image_dir / f"{stem}{suffix}"
                if suffix_candidate.exists():
                    image_path = suffix_candidate
                    break
            if image_path is not None:
                break

        if image_path is not None:
            samples.append(Sample(image_path=image_path, annotation_path=annotation_path))
    return samples


def build_label_map(samples: List[Sample], label_mode: str) -> Dict[str, int]:
    labels = set()
    for sample in samples:
        root = ET.parse(sample.annotation_path).getroot()
        for obj in root.findall("object"):
            tree_name = obj.findtext("tree", default="unknown")
            damage_name = obj.findtext("damage", default="unknown")
            labels.add(compose_label(tree_name, damage_name, label_mode))

    sorted_labels = sorted(labels)
    # Detection models reserve class 0 for background.
    return {name: idx + 1 for idx, name in enumerate(sorted_labels)}


class ForestSurveyDataset(Dataset):
    def __init__(self, samples: List[Sample], label_map: Dict[str, int], label_mode: str):
        self.samples = samples
        self.label_map = label_map
        self.label_mode = label_mode

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        image = Image.open(sample.image_path).convert("RGB")
        image_tensor = pil_to_tensor(image).float() / 255.0
        image_width, image_height = image.size

        root = ET.parse(sample.annotation_path).getroot()
        boxes: List[List[float]] = []
        labels: List[int] = []
        area: List[float] = []
        iscrowd: List[int] = []

        for obj in root.findall("object"):
            label_name = compose_label(
                obj.findtext("tree", default="unknown"),
                obj.findtext("damage", default="unknown"),
                self.label_mode,
            )
            if label_name not in self.label_map:
                continue

            bndbox = obj.find("bndbox")
            if bndbox is None:
                continue

            xmin = float(bndbox.findtext("xmin", default="0"))
            ymin = float(bndbox.findtext("ymin", default="0"))
            xmax = float(bndbox.findtext("xmax", default="0"))
            ymax = float(bndbox.findtext("ymax", default="0"))

            xmin = min(max(xmin, 0.0), float(image_width))
            xmax = min(max(xmax, 0.0), float(image_width))
            ymin = min(max(ymin, 0.0), float(image_height))
            ymax = min(max(ymax, 0.0), float(image_height))

            if xmax <= xmin or ymax <= ymin:
                continue

            boxes.append([xmin, ymin, xmax, ymax])
            labels.append(self.label_map[label_name])
            area.append((xmax - xmin) * (ymax - ymin))
            iscrowd.append(0)

        boxes_tensor = torch.tensor(boxes, dtype=torch.float32)
        if boxes_tensor.numel() == 0:
            boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)
        else:
            boxes_tensor = boxes_tensor.reshape(-1, 4)

        target = {
            "boxes": boxes_tensor,
            "labels": torch.tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor([idx], dtype=torch.int64),
            "area": torch.tensor(area, dtype=torch.float32),
            "iscrowd": torch.tensor(iscrowd, dtype=torch.int64),
        }
        return image_tensor, target


def collate_fn(batch):
    return tuple(zip(*batch))


def split_samples(samples: List[Sample], val_ratio: float, seed: int) -> Tuple[List[Sample], List[Sample]]:
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError("--val-ratio must be in the range [0.0, 1.0).")

    shuffled = list(samples)
    random.Random(seed).shuffle(shuffled)

    if len(shuffled) <= 1:
        return shuffled, []

    val_size = int(len(shuffled) * val_ratio)
    if val_ratio > 0.0:
        val_size = max(1, val_size)
        val_size = min(len(shuffled) - 1, val_size)

    val_samples = shuffled[:val_size]
    train_samples = shuffled[val_size:]
    return train_samples, val_samples


def create_model(num_classes: int, min_size: int, max_size: int) -> torch.nn.Module:
    model = fasterrcnn_resnet50_fpn(weights="DEFAULT", min_size=min_size, max_size=max_size)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def train_one_epoch(model, loader, optimizer, device) -> float:
    model.train()
    epoch_loss = 0.0

    for images, targets in loader:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        loss = sum(loss_dict.values())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += float(loss.item())

    return epoch_loss / max(len(loader), 1)


@torch.inference_mode()
def evaluate_loss(model, loader, device) -> float:
    if len(loader) == 0:
        return float("nan")

    # torchvision detection models only return losses in train() mode.
    model.train()
    total_loss = 0.0

    for images, targets in loader:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        loss_dict = model(images, targets)
        loss = sum(loss_dict.values())
        total_loss += float(loss.item())

    return total_loss / max(len(loader), 1)


def parse_args():
    parser = argparse.ArgumentParser(description="Train a forest survey object detector.")
    parser.add_argument("--data-root", type=Path, required=True, help="Dataset root directory.")
    parser.add_argument("--label-mode", choices=["tree", "damage", "tree_damage"], default="tree_damage")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--min-size", type=int, default=800, help="Minimum image size for detector transform.")
    parser.add_argument("--max-size", type=int, default=1333, help="Maximum image size for detector transform.")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="If > 0, only use this many discovered samples (for quick smoke tests).",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("./outputs"))
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Training device, e.g. cuda or cpu.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    samples = discover_samples(args.data_root)
    if not samples:
        raise RuntimeError(f"No matching image/annotation pairs found under: {args.data_root}")
    if args.max_samples > 0:
        rng = random.Random(args.seed)
        rng.shuffle(samples)
        samples = samples[: args.max_samples]
        print(f"Using sampled subset: {len(samples)} images (--max-samples)")

    label_map = build_label_map(samples, args.label_mode)
    inverse_label_map = {idx: name for name, idx in label_map.items()}

    train_samples, val_samples = split_samples(samples, args.val_ratio, args.seed)
    train_dataset = ForestSurveyDataset(train_samples, label_map, args.label_mode)
    val_dataset = ForestSurveyDataset(val_samples, label_map, args.label_mode)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )

    device = torch.device(args.device)
    model = create_model(num_classes=len(label_map) + 1, min_size=args.min_size, max_size=args.max_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_metric = float("inf")
    best_val_loss = float("inf")
    history = []

    print(f"Samples: total={len(samples)} train={len(train_samples)} val={len(val_samples)}")
    print(f"Classes ({len(label_map)}): {sorted(label_map.keys())}")
    print(f"Device: {device}")

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        val_loss = evaluate_loss(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        if val_samples:
            print(f"Epoch {epoch:03d} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")
        else:
            print(f"Epoch {epoch:03d} | train_loss={train_loss:.4f} | val_loss=n/a (no validation split)")

        current_metric = train_loss if not val_samples else val_loss
        if current_metric < best_metric:
            best_metric = current_metric
            best_val_loss = val_loss
            checkpoint_path = args.output_dir / "best_fasterrcnn.pt"
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "label_map": label_map,
                    "label_map_inverse": inverse_label_map,
                    "args": vars(args),
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "selection_metric": current_metric,
                    "selection_metric_name": "train_loss" if not val_samples else "val_loss",
                },
                checkpoint_path,
            )
            print(f"Saved new best checkpoint: {checkpoint_path}")

    with (args.output_dir / "train_history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    with (args.output_dir / "label_map.json").open("w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=2, sort_keys=True)

    print("Training finished.")
    if val_samples:
        print(f"Best val loss: {best_val_loss:.4f}")
    else:
        print("Best checkpoint selected by train loss because no validation split was created.")
    print(f"Artifacts saved under: {args.output_dir}")


if __name__ == "__main__":
    main()
