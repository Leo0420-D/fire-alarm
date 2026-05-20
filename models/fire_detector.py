"""
YOLOv8 detector wrapper for fire/smoke/equipment detection.
Provides a clean interface over ultralytics YOLO.
"""
from pathlib import Path
import numpy as np
import torch
from ultralytics import YOLO

from config.settings import (
    DETECTOR_NAME,
    DETECTOR_IMG_SIZE,
    DETECTOR_CONF_THRESH,
    DETECTOR_IOU_THRESH,
    DEVICE,
    DETECTION_CLASS_NAMES,
    CHECKPOINT_DIR,
)


from utils.logging_config import logger


class FireDetector:
    def __init__(
        self,
        model_name: str = DETECTOR_NAME,
        weights_path: str = None,
    ):
        # 1. Explicit weights path
        if weights_path and Path(weights_path).exists():
            logger.info(f"Loading detector from {weights_path}")
            self.model = YOLO(weights_path)
        # 2. Check checkpoints/ dir for local file
        elif (CHECKPOINT_DIR / model_name).exists():
            local = str(CHECKPOINT_DIR / model_name)
            logger.info(f"Loading detector from {local}")
            self.model = YOLO(local)
        # 3. Default: download from ultralytics (may fail in China)
        else:
            logger.info(f"Loading detector: {model_name} (will download if needed)")
            self.model = YOLO(model_name)

        self.img_size = DETECTOR_IMG_SIZE
        self.conf_thresh = DETECTOR_CONF_THRESH
        self.iou_thresh = DETECTOR_IOU_THRESH
        self.class_names = DETECTION_CLASS_NAMES

    def detect(self, frame: np.ndarray):
        """
        Run detection on a single BGR frame.

        Returns:
            list of dicts: [{"bbox": [x1,y1,x2,y2], "class": str, "conf": float}, ...]
        """
        results = self.model(
            frame,
            imgsz=self.img_size,
            conf=self.conf_thresh,
            iou=self.iou_thresh,
            device=DEVICE,
            verbose=False,
        )

        detections = []
        if results and results[0].boxes is not None:
            boxes = results[0].boxes
            for i in range(len(boxes)):
                xyxy = boxes.xyxy[i].cpu().numpy().astype(int).tolist()
                cls_id = int(boxes.cls[i].item())
                conf = float(boxes.conf[i].item())
                cls_name = self.class_names[cls_id] if cls_id < len(self.class_names) else f"class_{cls_id}"
                detections.append({
                    "bbox": xyxy,
                    "class": cls_name,
                    "conf": conf,
                })

        return detections

    def detect_with_boxes(self, frame: np.ndarray):
        """Like detect(), but also returns the annotated frame."""
        results = self.model(
            frame,
            imgsz=self.img_size,
            conf=self.conf_thresh,
            iou=self.iou_thresh,
            device=DEVICE,
            verbose=False,
        )
        detections = self.detect(frame)
        annotated = results[0].plot() if results else frame
        return detections, annotated

    def export_onnx(self, output_path: str = None):
        """Export model to ONNX for CPU-optimized deployment."""
        if output_path is None:
            output_path = str(CHECKPOINT_DIR / "fire_detector.onnx")
        self.model.export(format="onnx", imgsz=self.img_size)
        return output_path


def build_detector(weights_path: str = None) -> FireDetector:
    return FireDetector(weights_path=weights_path)
