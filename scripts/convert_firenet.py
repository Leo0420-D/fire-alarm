"""Convert FireNet Pascal VOC annotations to YOLO format."""
import xml.etree.ElementTree as ET
import shutil
from pathlib import Path

# Paths
RAW = Path("data/raw/firenet/fire-dataset")
PROC = Path("data/processed/detect")

# Single class: fire
CLASS_MAP = {"fire": 0}


def voc_to_yolo(xml_path, img_w, img_h):
    """Parse a Pascal VOC XML and return list of YOLO lines."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    lines = []
    for obj in root.findall("object"):
        cls_name = obj.find("name").text
        if cls_name not in CLASS_MAP:
            continue
        cls_id = CLASS_MAP[cls_name]
        bbox = obj.find("bndbox")
        xmin = float(bbox.find("xmin").text)
        ymin = float(bbox.find("ymin").text)
        xmax = float(bbox.find("xmax").text)
        ymax = float(bbox.find("ymax").text)
        # Convert to YOLO normalized format
        x_center = ((xmin + xmax) / 2) / img_w
        y_center = ((ymin + ymax) / 2) / img_h
        w = (xmax - xmin) / img_w
        h = (ymax - ymin) / img_h
        lines.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}")
    return lines


def process_split(split_name):
    """Convert one split (train / validation)."""
    src_dir = RAW / split_name
    images_dir = src_dir / "images"
    ann_dir = src_dir / "annotations"

    if split_name == "validation":
        out_split = "val"
    else:
        out_split = "train"

    out_img = PROC / "images" / out_split
    out_lbl = PROC / "labels" / out_split
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    converted = 0
    for xml_file in sorted(ann_dir.glob("*.xml")):
        # Get image size from XML
        tree = ET.parse(xml_file)
        root = tree.getroot()
        size = root.find("size")
        img_w = int(size.find("width").text)
        img_h = int(size.find("height").text)
        filename = root.find("filename").text

        # Find matching image
        img_path = images_dir / filename
        if not img_path.exists():
            # Try without spaces
            for f in images_dir.iterdir():
                if f.stem == xml_file.stem:
                    img_path = f
                    filename = f.name
                    break

        if not img_path.exists():
            print(f"  WARNING: image not found for {xml_file.name}")
            continue

        # Convert annotations
        yolo_lines = voc_to_yolo(xml_file, img_w, img_h)

        # Copy image
        dest_img = out_img / filename
        shutil.copy2(img_path, dest_img)

        # Write YOLO label
        dest_lbl = out_lbl / f"{xml_file.stem}.txt"
        with open(dest_lbl, "w") as f:
            f.write("\n".join(yolo_lines))
        converted += 1

    print(f"  {split_name}: {converted} images converted -> {out_split}")
    return converted


if __name__ == "__main__":
    print("Converting FireNet dataset (VOC -> YOLO)...")
    total = 0
    for split in ["train", "validation"]:
        total += process_split(split)
    print(f"\nDone! Total: {total} images")
    print(f"Output: {PROC.resolve()}")
