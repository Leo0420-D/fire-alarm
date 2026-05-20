"""
Fire Alarm — Laboratory Visual Large Model Recognition
Entry point for real-time fire detection.

Usage:
    python main.py                       # Webcam mode
    python main.py --source video.mp4    # Video file mode
    python main.py --source http://...   # IP camera
    python main.py --headless            # CLI-only, no GUI window
    python main.py --detector weights.pt --classifier weights.pt
"""
import argparse
import sys
from pathlib import Path

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config.settings import (
    CAMERA_SOURCE,
    DEVICE,
    CHECKPOINT_DIR,
)
from inference.pipeline import run_pipeline
from utils.logging_config import logger


def main():
    parser = argparse.ArgumentParser(
        description="Fire Alarm - Lab Visual Large Model Recognition"
    )
    parser.add_argument(
        "--source", "-s", type=str, default=str(CAMERA_SOURCE),
        help="Video source: 0 for webcam, path to video file, or RTSP URL",
    )
    parser.add_argument(
        "--detector", "-d", type=str, default=None,
        help="Path to YOLO detector weights (.pt)",
    )
    parser.add_argument(
        "--classifier", "-c", type=str, default=None,
        help="Path to ConvNeXt classifier weights (.pt)",
    )
    parser.add_argument(
        "--headless", action="store_true",
        help="Run without GUI window (CLI-only mode)",
    )

    args = parser.parse_args()

    # Determine source
    source = args.source
    if source.isdigit():
        source = int(source)
    elif not source.startswith(("rtsp://", "http://")):
        source = str(Path(source).resolve())

    # Auto-detect weights in checkpoints/
    detector_wt = args.detector
    classifier_wt = args.classifier
    if detector_wt is None:
        default_det = CHECKPOINT_DIR / "fire_detector.pt"
        if default_det.exists():
            detector_wt = str(default_det)
    if classifier_wt is None:
        default_cls = CHECKPOINT_DIR / "classifier_best.pt"
        if default_cls.exists():
            classifier_wt = str(default_cls)

    logger.info("=" * 60)
    logger.info("Fire Alarm - Visual Large Model Recognition System")
    logger.info(f"Device: {DEVICE}")
    logger.info(f"Source: {source}")
    logger.info(f"Detector weights: {detector_wt or 'yolov8s.pt (default)'}")
    logger.info(f"Classifier weights: {classifier_wt or 'convnext_tiny_22k (pretrained only, not fine-tuned!)'}")
    logger.info("=" * 60)

    if args.headless:
        logger.warning("Headless mode not yet implemented. Use GUI mode.")
        return

    run_pipeline(
        source=source,
        detector_weights=detector_wt,
        classifier_weights=classifier_wt,
    )


if __name__ == "__main__":
    main()
