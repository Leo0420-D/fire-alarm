"""
Training entry point — train either the classifier (ConvNeXt) or detector (YOLOv8).

Usage:
    python train.py classifier --train_dir data/processed/classify/train ...
    python train.py detector --data config/fire_detection.yaml ...
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils.logging_config import logger


def main():
    parser = argparse.ArgumentParser(description="Train the fire alarm models")
    subparsers = parser.add_subparsers(dest="mode", help="Which model to train")

    # Classifier subcommand
    cls_parser = subparsers.add_parser("classifier", help="Train the ConvNeXt classifier")
    cls_parser.add_argument("--train_dir", type=str, default="data/processed/classify/train")
    cls_parser.add_argument("--val_dir", type=str, default="data/processed/classify/val")
    cls_parser.add_argument("--epochs", type=int, default=50)
    cls_parser.add_argument("--batch_size", type=int, default=16)
    cls_parser.add_argument("--lr", type=float, default=5e-5)
    cls_parser.add_argument("--resume", type=str, default=None)

    # Detector subcommand
    det_parser = subparsers.add_parser("detector", help="Fine-tune the YOLOv8 detector")
    det_parser.add_argument("--data", type=str, default="config/fire_detection.yaml")
    det_parser.add_argument("--epochs", type=int, default=100)
    det_parser.add_argument("--batch", type=int, default=16)
    det_parser.add_argument("--lr", type=float, default=0.01)
    det_parser.add_argument("--resume", type=str, default=None)

    args = parser.parse_args()

    if args.mode == "classifier":
        from training.train_classifier import train as train_cls
        logger.info("Training ConvNeXt fire classifier...")
        train_cls(
            train_dir=args.train_dir,
            val_dir=args.val_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            resume_from=args.resume,
        )
    elif args.mode == "detector":
        from training.train_detector import train_yolo
        logger.info("Training YOLO fire detector...")
        train_yolo(
            data_yaml=args.data,
            epochs=args.epochs,
            batch_size=args.batch,
            lr=args.lr,
            resume_from=args.resume,
        )
    else:
        parser.print_help()
        logger.error("Specify a training mode: classifier or detector")


if __name__ == "__main__":
    main()
