"""
Script to prepare raw downloaded datasets into the processed format
expected by FireClassificationDataset and YOLO detection training.

Usage:
    python -m data.dataset.data_prep --source data/raw/fire_smoke --task classify
    python -m data.dataset.data_prep --source data/raw/fire_smoke --task detect
"""
import argparse
import shutil
from pathlib import Path

from config.settings import PROCESSED_DIR, RAW_DIR


def prepare_classification(source_dir: str, class_mapping: dict = None):
    """
    Move/copy images into the ImageFolder layout under processed/classify/.

    class_mapping: dict mapping source subdir names -> target class names.
    Example: {"fire": "dangerous_fire", "neutral": "no_hazard"}
    """
    source = Path(source_dir)
    if not source.exists():
        raise FileNotFoundError(f"Source directory not found: {source}")

    if class_mapping is None:
        class_mapping = {
            "fire": "dangerous_fire",
            "flame": "dangerous_fire",
            "dangerous": "dangerous_fire",
            "bunsen": "safe_lab_equipment",
            "bunsen_burner": "safe_lab_equipment",
            "hot_plate": "safe_lab_equipment",
            "alcohol_lamp": "safe_lab_equipment",
            "smoke": "smoke_only",
            "normal": "no_hazard",
            "background": "no_hazard",
            "none": "no_hazard",
        }

    for split in ["train", "val"]:
        split_dir = PROCESSED_DIR / "classify" / split
        split_dir.mkdir(parents=True, exist_ok=True)

    print(f"Preparing classification data from: {source}")
    for subdir in source.iterdir():
        if not subdir.is_dir():
            continue
        target_class = class_mapping.get(subdir.name.lower(), subdir.name.lower())
        target_dir = PROCESSED_DIR / "classify" / "train" / target_class
        target_dir.mkdir(parents=True, exist_ok=True)

        for img_file in subdir.iterdir():
            if img_file.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                dest = target_dir / img_file.name
                if not dest.exists():
                    shutil.copy2(img_file, dest)

        print(f"  {subdir.name} -> {target_class}: copied images")

    # Create val split (20% random move from train to val)
    for class_dir in (PROCESSED_DIR / "classify" / "train").iterdir():
        if not class_dir.is_dir():
            continue
        val_dir = PROCESSED_DIR / "classify" / "val" / class_dir.name
        val_dir.mkdir(parents=True, exist_ok=True)
        images = list(class_dir.iterdir())
        split_idx = int(len(images) * 0.8)
        for img in images[split_idx:]:
            shutil.move(str(img), str(val_dir / img.name))
        print(f"  {class_dir.name}: {split_idx} train, {len(images) - split_idx} val")

    print("Done. Classification data prepared.")


def prepare_detection(source_dir: str):
    """
    Prepare YOLO-format detection data.
    Expects source_dir with 'images/' and 'labels/' subdirectories,
    where labels are .txt files in YOLO format (class x_center y_center w h).
    """
    source = Path(source_dir)
    if not source.exists():
        raise FileNotFoundError(f"Source directory not found: {source}")

    for split in ["train", "val"]:
        (PROCESSED_DIR / "detect" / "images" / split).mkdir(parents=True, exist_ok=True)
        (PROCESSED_DIR / "detect" / "labels" / split).mkdir(parents=True, exist_ok=True)

    images_src = source / "images"
    labels_src = source / "labels"

    if not images_src.exists():
        print(f"Warning: no 'images/' in {source}, checking for flat structure...")
        # Try flat structure: images in root, labels alongside
        images_src = source
        labels_src = source

    all_images = list(images_src.glob("*.jpg")) + list(images_src.glob("*.png")) + list(images_src.glob("*.jpeg"))
    split_idx = int(len(all_images) * 0.8)
    train_images = all_images[:split_idx]
    val_images = all_images[split_idx:]

    train_img_dir = PROCESSED_DIR / "detect" / "images" / "train"
    train_lbl_dir = PROCESSED_DIR / "detect" / "labels" / "train"
    val_img_dir = PROCESSED_DIR / "detect" / "images" / "val"
    val_lbl_dir = PROCESSED_DIR / "detect" / "labels" / "val"

    for img in train_images:
        shutil.copy2(img, train_img_dir / img.name)
        label_file = labels_src / f"{img.stem}.txt"
        if label_file.exists():
            shutil.copy2(label_file, train_lbl_dir / label_file.name)

    for img in val_images:
        shutil.copy2(img, val_img_dir / img.name)
        label_file = labels_src / f"{img.stem}.txt"
        if label_file.exists():
            shutil.copy2(label_file, val_lbl_dir / label_file.name)

    print(f"Detection data prepared: {len(train_images)} train, {len(val_images)} val")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare fire alarm dataset")
    parser.add_argument("--source", type=str, required=True, help="Path to raw dataset")
    parser.add_argument("--task", type=str, choices=["classify", "detect"], default="classify")
    args = parser.parse_args()

    if args.task == "classify":
        prepare_classification(args.source)
    else:
        prepare_detection(args.source)
