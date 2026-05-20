"""
Download instructions for model weight files.
Run this script to see what to download and where to put them.

Due to HuggingFace / GitHub access issues in mainland China,
use hf-mirror.com and below direct links with Xunlei (迅雷).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import CHECKPOINT_DIR, CLASSIFIER_WEIGHTS, DETECTOR_NAME


def print_instructions():
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("  MODEL WEIGHT FILES — DOWNLOAD INSTRUCTIONS")
    print("=" * 70)
    print()
    print("Download the following files with 迅雷 and place them in:")
    print(f"  {CHECKPOINT_DIR}")
    print()

    # ---- ConvNeXt-Tiny ----
    print("─" * 70)
    print("1. ConvNeXt-Tiny (classifier backbone, ~110MB)")
    print("─" * 70)
    print()
    print("   Option A: HF Mirror (recommended)")
    print("   https://hf-mirror.com/timm/convnext_tiny.in12k_ft_in1k/resolve/main/pytorch_model.bin")
    print()
    print("   Option B: Original HuggingFace")
    print("   https://huggingface.co/timm/convnext_tiny.in12k_ft_in1k/resolve/main/pytorch_model.bin")
    print()
    print("   After downloading, rename the file to:")
    print(f"   {CHECKPOINT_DIR / 'convnext_tiny_22k_1k_384.pth'}")
    print()

    # ---- YOLOv8s ----
    print("─" * 70)
    print("2. YOLOv8s (detector, ~22MB)")
    print(f"   Already cached: {(CHECKPOINT_DIR / DETECTOR_NAME).exists()}")
    print("─" * 70)
    print()
    print("   Download URL:")
    print("   https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s.pt")
    print()
    print(f"   After downloading, place at:")
    print(f"   {CHECKPOINT_DIR / DETECTOR_NAME}")
    print()

    # ---- Alternative: YOLO nano (CPU fallback) ----
    print("─" * 70)
    print("3. YOLOv8n (nano, for CPU fallback, ~6MB)")
    print("─" * 70)
    print()
    print("   Download URL:")
    print("   https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt")
    print()
    print(f"   After downloading, place at:")
    print(f"   {CHECKPOINT_DIR / 'yolov8n.pt'}")
    print()

    print("=" * 70)
    print("  SUMMARY: Files to download")
    print("=" * 70)
    print()
    print(f"  [ ] convnext_tiny_22k_1k_384.pth  (~110MB)")
    print(f"       -> {CHECKPOINT_DIR}")
    print()
    print(f"  [ ] yolov8s.pt                        (~22MB)")
    print(f"       -> {CHECKPOINT_DIR}")
    print()
    print(f"  [ ] yolov8n.pt (optional, CPU)        (~6MB)")
    print(f"       -> {CHECKPOINT_DIR}")
    print()
    print("After downloading all files, run:")
    print("  python main.py")
    print("=" * 70)

    # Check existing files
    print()
    print("Current checkpoints/ contents:")
    for f in CHECKPOINT_DIR.iterdir():
        if f.is_file():
            size_mb = f.stat().st_size / (1024 * 1024)
            print(f"  {f.name} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    print_instructions()
