"""
Quick fire detection on images — no webcam needed.
Usage:
    python detect_image.py <image_or_folder>
    python detect_image.py data/processed/detect/images/val/img\ \(7\).jpg
    python detect_image.py data/processed/detect/images/val/   # entire folder
"""
import sys
from pathlib import Path
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))

from models.fire_detector import FireDetector
from inference.visualizer import Visualizer
from utils.logging_config import logger


def detect_and_show(detector, visualizer, img_path, output_dir=None):
    frame = cv2.imread(str(img_path))
    if frame is None:
        logger.error(f"Cannot read: {img_path}")
        return

    detections = detector.detect(frame)
    classified = []  # No classifier for quick test
    vis = visualizer.draw_frame(frame, detections, classified, fps=0, alert_level=0)

    print(f"{img_path.name}: {len(detections)} detections")
    for d in detections:
        print(f"  {d['class']} conf={d['conf']:.3f} bbox={d['bbox']}")

    if output_dir:
        out_path = Path(output_dir) / f"detected_{img_path.name}"
        cv2.imwrite(str(out_path), vis)
        print(f"  -> saved to {out_path}")

    return vis


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python detect_image.py <image_or_folder>")
        print("Example: python detect_image.py data/processed/detect/images/val/")
        sys.exit(1)

    target = Path(sys.argv[1])
    detector = FireDetector(weights_path="checkpoints/fire_detector.pt")
    visualizer = Visualizer()
    output_dir = Path("alerts")

    if target.is_file():
        images = [target]
    elif target.is_dir():
        # Find all images
        images = sorted(
            p for p in target.rglob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        )[:10]  # Limit to 10
        print(f"Found {len(list(target.rglob('*')))} files, processing {len(images)}...")
    else:
        logger.error(f"Not found: {target}")
        sys.exit(1)

    output_dir.mkdir(exist_ok=True)

    for img_path in images:
        vis = detect_and_show(detector, visualizer, img_path, output_dir)

    print(f"\nDone. Results saved to {output_dir.resolve()}/")
    print("Open the 'alerts' folder to view the detection results.")
