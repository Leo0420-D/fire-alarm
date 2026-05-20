"""
Training entry point for YOLOv8 fire detector.
Uses ultralytics' built-in training loop.
"""
import argparse
from pathlib import Path
from ultralytics import YOLO

from config.settings import (
    DETECTOR_NAME,
    DETECTOR_IMG_SIZE,
    DETECTOR_BATCH_SIZE,
    DETECTOR_EPOCHS,
    DETECTOR_LR,
    DEVICE,
    PROJECT_ROOT,
)
from utils.logging_config import logger


def train_yolo(
    data_yaml: str,
    epochs: int = DETECTOR_EPOCHS,
    batch_size: int = DETECTOR_BATCH_SIZE,
    img_size: int = DETECTOR_IMG_SIZE,
    lr: float = DETECTOR_LR,
    resume_from: str = None,
):
    data_path = Path(data_yaml)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset config not found: {data_yaml}")

    model_name = resume_from if resume_from else DETECTOR_NAME
    logger.info(f"Loading YOLO model: {model_name}")
    model = YOLO(model_name)

    device_id = 0 if DEVICE == "cuda" else "cpu"
    logger.info(f"Training on device: {device_id}")

    results = model.train(
        data=str(data_path.resolve()),
        epochs=epochs,
        imgsz=img_size,
        batch=batch_size,
        lr0=lr,
        lrf=0.01,
        cos_lr=True,
        warmup_epochs=3,
        weight_decay=0.0005,
        augment=True,
        hsv_h=0.015,
        hsv_s=0.3,
        hsv_v=0.2,
        fliplr=0.5,
        mosaic=0.5,
        mixup=0.1,
        device=device_id,
        workers=4,
        project=str(PROJECT_ROOT / "logs" / "detector"),
        name="fire_detect",
        exist_ok=True,
        pretrained=True,
        verbose=True,
    )

    logger.info("Training complete.")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train YOLO fire detector")
    parser.add_argument("--data", type=str, default="config/fire_detection.yaml")
    parser.add_argument("--epochs", type=int, default=DETECTOR_EPOCHS)
    parser.add_argument("--batch", type=int, default=DETECTOR_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=DETECTOR_LR)
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    train_yolo(
        data_yaml=args.data,
        epochs=args.epochs,
        batch_size=args.batch,
        lr=args.lr,
        resume_from=args.resume,
    )
