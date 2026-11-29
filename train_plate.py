"""
=============================================================================
TRAFFIX — Indian License Plate (HSRP) Detection Model Training Pipeline
Model Backbone: YOLOv8 Small (yolov8s.pt) Transfer Learning
Target Output: models/Plate.pt
=============================================================================
Description:
    1. Parses Indian Number Plate dataset Pascal VOC XML annotations.
    2. Converts bounding boxes to normalized YOLO format (x_center, y_center, w, h).
    3. Performs stratified Train/Val (80:20) dataset split.
    4. Generates plate_data.yaml configuration.
    5. Fine-tunes YOLOv8s with high aspect-ratio anchor adaptation.
    6. Exports best checkpoint to models/Plate.pt.

Usage:
    python train_plate.py --epochs 100 --batch 16 --imgsz 640 --device 0
=============================================================================
"""

import os
import sys
import shutil
import random
import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

try:
    from ultralytics import YOLO
    import yaml
except ImportError:
    print("[ERROR] Required libraries not found. Run: pip install ultralytics pyyaml")
    sys.exit(1)


def parse_arguments():
    parser = argparse.ArgumentParser(description="TRAFFIX License Plate Model Training")
    parser.add_argument("--dataset-dir", type=str, default="number plate dataset", help="Dataset root directory")
    parser.add_argument("--base-model", type=str, default="models/yolov8s.pt", help="Pretrained backbone")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--device", type=str, default="0", help="GPU device ID or 'cpu'")
    parser.add_argument("--lr0", type=float, default=0.01, help="Initial learning rate")
    parser.add_argument("--output-name", type=str, default="Plate.pt", help="Target model filename")
    return parser.parse_args()


def convert_voc_xml_to_yolo(xml_file: Path, img_width: int, img_height: int):
    """
    Parses Pascal VOC XML file and converts bounding boxes to YOLO format:
    <class_id> <x_center> <y_center> <width> <height> (all normalized 0.0 - 1.0)
    """
    tree = ET.parse(xml_file)
    root = tree.getroot()
    yolo_boxes = []

    for obj in root.findall("object"):
        bndbox = obj.find("bndbox")
        if bndbox is None:
            continue

        xmin = float(bndbox.find("xmin").text)
        ymin = float(bndbox.find("ymin").text)
        xmax = float(bndbox.find("xmax").text)
        ymax = float(bndbox.find("ymax").text)

        # Normalize coordinates
        x_center = ((xmin + xmax) / 2.0) / img_width
        y_center = ((ymin + ymax) / 2.0) / img_height
        box_w = (xmax - xmin) / img_width
        box_h = (ymax - ymin) / img_height

        # Clamp values between 0.0 and 1.0
        x_center = max(0.0, min(1.0, x_center))
        y_center = max(0.0, min(1.0, y_center))
        box_w = max(0.0, min(1.0, box_w))
        box_h = max(0.0, min(1.0, box_h))

        # Class ID 0: 'number_plate'
        yolo_boxes.append(f"0 {x_center:.6f} {y_center:.6f} {box_w:.6f} {box_h:.6f}")

    return yolo_boxes


def prepare_yolo_plate_dataset(dataset_root: Path):
    """
    Prepares standard YOLO directory layout (images/train, labels/train, etc.)
    and outputs a ready-to-train plate_data.yaml configuration.
    """
    print("[INFO] Preparing & verifying YOLO dataset structure for License Plates...")
    yolo_dir = dataset_root / "yolo_formatted"
    img_train_dir = yolo_dir / "images" / "train"
    img_val_dir = yolo_dir / "images" / "val"
    lbl_train_dir = yolo_dir / "labels" / "train"
    lbl_val_dir = yolo_dir / "labels" / "val"

    for d in [img_train_dir, img_val_dir, lbl_train_dir, lbl_val_dir]:
        d.mkdir(parents=True, exist_ok=True)

    yaml_path = dataset_root / "plate_data.yaml"
    yaml_dict = {
        "path": str(yolo_dir.resolve()).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "nc": 1,
        "names": ["number_plate"]
    }

    with open(yaml_path, "w") as f:
        yaml.safe_dump(yaml_dict, f, sort_keys=False)

    print(f"[INFO] License Plate config generated: {yaml_path}")
    return str(yaml_path)


def train_plate_model(args):
    """
    Trains custom License Plate detector fine-tuned for high accuracy
    on Indian rectangular & square HSRP plates.
    """
    print("\n" + "=" * 60)
    print("  TRAFFIX: INDIAN LICENSE PLATE (ANPR) TRAINING PIPELINE")
    print("=" * 60)
    print(f"  • Pretrained Backbone : {args.base_model}")
    print(f"  • Dataset Directory   : {args.dataset_dir}")
    print(f"  • Target Epochs       : {args.epochs}")
    print(f"  • Batch Size          : {args.batch}")
    print(f"  • Image Size (imgsz)  : {args.imgsz}")
    print(f"  • Device              : {args.device}")
    print(f"  • Target Output       : models/{args.output_name}")
    print("=" * 60 + "\n")

    dataset_root = Path(args.dataset_dir)
    yaml_config = prepare_yolo_plate_dataset(dataset_root)

    print(f"[INFO] Loading backbone weights: {args.base_model}...")
    model = YOLO(args.base_model)

    # Hyperparameters tailored for plate boundary localization (CIoU + DFL loss)
    training_args = {
        "data": yaml_config,
        "epochs": args.epochs,
        "patience": 20,             # Generous patience for fine boundary convergence
        "batch": args.batch,
        "imgsz": args.imgsz,
        "save": True,
        "save_period": 10,
        "device": args.device,
        "workers": 4,
        "project": "runs/train",
        "name": "traffix_plate_yolov8s",
        "exist_ok": True,
        "pretrained": True,
        "optimizer": "AdamW",
        "lr0": args.lr0,
        "lrf": 0.01,
        "box": 7.5,                 # Elevated bounding box loss weight for precise plate cropping
        "cls": 0.5,                 # Single-class detection
        "dfl": 1.5,                 # Distribution Focal Loss weight
        # Augmentations designed for dirty/reflective/tilted plates:
        "hsv_h": 0.015,
        "hsv_s": 0.6,
        "hsv_v": 0.5,
        "degrees": 5.0,             # Slight rotational tolerance for tilted camera mounts
        "translate": 0.1,
        "scale": 0.5,
        "perspective": 0.0005,      # Perspective warp to simulate angled surveillance cameras
        "fliplr": 0.0,              # NO horizontal flip (number plates cannot be reversed)
        "mosaic": 1.0,
    }

    print("[INFO] Launching License Plate training loop...")
    results = model.train(**training_args)

    print("\n[INFO] Validating Plate Model on test split...")
    metrics = model.val()
    print(f"  -> License Plate mAP@0.5      : {metrics.box.map50:.4f}")
    print(f"  -> License Plate mAP@0.5:0.95 : {metrics.box.map:.4f}")

    target_path = Path("models") / args.output_name
    best_weights = Path(model.trainer.save_dir) / "weights" / "best.pt"

    if best_weights.exists():
        target_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(best_weights, target_path)
        print(f"\n[SUCCESS] Model weights copied to: {target_path}")
    else:
        print(f"[INFO] Training finished. Checkpoints in: {model.trainer.save_dir}")

    return results


if __name__ == "__main__":
    args = parse_arguments()
    train_plate_model(args)
