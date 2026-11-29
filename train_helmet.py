"""
=============================================================================
TRAFFIX — Custom Helmet & Rider Safety Detection Model Training Pipeline
Model Backbone: YOLOv8 Small (yolov8s.pt) Transfer Learning
Target Output: models/best.pt
=============================================================================
Description:
    Fine-tunes a pretrained YOLOv8s backbone on the custom Helmet Dataset
    to classify and localize:
      Class 0: helmet
      Class 1: nohelmet
      Class 2: motorcyclist / driver

Usage:
    python train_helmet.py --epochs 100 --batch 16 --imgsz 640 --device 0
=============================================================================
"""

import os
import sys
import argparse
import yaml
from pathlib import Path

# Check ultralytics dependency
try:
    from ultralytics import YOLO
    import torch
except ImportError:
    print("[ERROR] Required libraries not found. Run: pip install ultralytics torch")
    sys.exit(1)


def parse_arguments():
    parser = argparse.ArgumentParser(description="TRAFFIX Helmet Model Training")
    parser.add_argument("--data", type=str, default="helmet dataset/data.yaml", help="Path to data.yaml")
    parser.add_argument("--base-model", type=str, default="models/yolov8s.pt", help="Pretrained backbone")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=16, help="Batch size (reduce to 8 if VRAM < 6GB)")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image resolution")
    parser.add_argument("--device", type=str, default="0", help="GPU device ID or 'cpu'")
    parser.add_argument("--lr0", type=float, default=0.01, help="Initial learning rate")
    parser.add_argument("--output-name", type=str, default="best.pt", help="Target model filename")
    return parser.parse_args()


def prepare_dataset_yaml(data_path: str) -> str:
    """
    Validates and updates dataset paths to ensure absolute path resolution
    compatible with Ultralytics trainer.
    """
    data_file = Path(data_path)
    if not data_file.exists():
        # Fallback search
        alt_path = Path("helmet dataset") / "data.yaml"
        if alt_path.exists():
            data_file = alt_path
        else:
            print(f"[WARN] data.yaml not found at {data_path}. Creating standard configuration.")

    abs_dataset_dir = Path("helmet dataset").resolve()
    configured_yaml = abs_dataset_dir / "traffix_helmet_train.yaml"

    yaml_content = {
        "path": str(abs_dataset_dir).replace("\\", "/"),
        "train": "train/images",
        "val": "valid/images",
        "test": "valid/images",
        "nc": 3,
        "names": ["helmet", "nohelmet", "motorcyclist"]
    }

    with open(configured_yaml, "w") as f:
        yaml.safe_dump(yaml_content, f, sort_keys=False)

    print(f"[INFO] Dataset config generated: {configured_yaml}")
    return str(configured_yaml)


def train_helmet_model(args):
    """
    Executes YOLOv8 fine-tuning with transfer learning, custom augmentations,
    and checkpoint saving.
    """
    print("\n" + "=" * 60)
    print("  TRAFFIX: HELMET DETECTION MODEL TRAINING PIPELINE")
    print("=" * 60)
    print(f"  • Pretrained Backbone : {args.base_model}")
    print(f"  • Dataset Config      : {args.data}")
    print(f"  • Target Epochs       : {args.epochs}")
    print(f"  • Batch Size          : {args.batch}")
    print(f"  • Image Size (imgsz)  : {args.imgsz}")
    print(f"  • Device              : {args.device}")
    print(f"  • Target Output       : models/{args.output_name}")
    print("=" * 60 + "\n")

    # Step 1: Prepare data configuration
    yaml_path = prepare_dataset_yaml(args.data)

    # Step 2: Initialize YOLO model with pretrained weights
    print(f"[INFO] Initializing backbone: {args.base_model}...")
    model = YOLO(args.base_model)

    # Step 3: Hyperparameter setup
    # Designed specifically for road-traffic safety & small-object helmet localization
    training_hyperparams = {
        "data": yaml_path,
        "epochs": args.epochs,
        "patience": 15,             # Early stopping if no improvement for 15 epochs
        "batch": args.batch,
        "imgsz": args.imgsz,
        "save": True,
        "save_period": 10,
        "cache": False,
        "device": args.device,
        "workers": 4,
        "project": "runs/train",
        "name": "traffix_helmet_yolov8s",
        "exist_ok": True,
        "pretrained": True,
        "optimizer": "AdamW",       # AdamW optimizer with weight decay
        "lr0": args.lr0,
        "lrf": 0.01,                # Final learning rate ratio
        "momentum": 0.937,
        "weight_decay": 0.0005,
        "warmup_epochs": 3.0,
        "warmup_momentum": 0.8,
        # Augmentation suited for variable Indian road lighting & weather:
        "hsv_h": 0.015,             # Hue augmentation
        "hsv_s": 0.7,               # Saturation augmentation
        "hsv_v": 0.4,               # Brightness/Value augmentation
        "degrees": 0.0,             # No heavy tilt (helmets stay vertical)
        "translate": 0.1,           # Translation
        "scale": 0.5,               # Scale jitter (distant vs close riders)
        "fliplr": 0.5,              # Horizontal flip
        "mosaic": 1.0,              # Mosaic 4-image tiling for multi-scale context
        "mixup": 0.1,               # Mild mixup for occlusion robustness
    }

    print("[INFO] Starting model training loop...")
    results = model.train(**training_hyperparams)

    # Step 4: Validate on test split
    print("\n[INFO] Evaluating model on validation split...")
    metrics = model.val()
    print(f"  -> Validation mAP@0.5      : {metrics.box.map50:.4f}")
    print(f"  -> Validation mAP@0.5:0.95 : {metrics.box.map:.4f}")

    # Step 5: Save best weights to models/best.pt
    target_path = Path("models") / args.output_name
    best_weights = Path(model.trainer.save_dir) / "weights" / "best.pt"

    if best_weights.exists():
        import shutil
        target_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(best_weights, target_path)
        print(f"\n[SUCCESS] Trained model saved directly to: {target_path}")
    else:
        print(f"[INFO] Model weights available in run directory: {model.trainer.save_dir}")

    return results


if __name__ == "__main__":
    args = parse_arguments()
    train_helmet_model(args)
