"""ConvNeXt classifier thread — only runs on flame/smoke candidate regions."""
import threading
from queue import Queue
import cv2
import numpy as np
import torch
from PIL import Image

from config.settings import (
    CLASSIFIER_IMG_SIZE,
    DEVICE,
    USE_AMP,
    CLASS_NAMES,
)
from models.fire_classifier import FireClassifier
from data.dataset.transforms import get_classification_transforms
from utils.logging_config import logger
from utils.helpers import FPSCounter


class ClassifierThread(threading.Thread):
    def __init__(
        self,
        classifier: FireClassifier,
        input_queue: Queue,
        output_queue: Queue,
        stop_event: threading.Event,
    ):
        super().__init__(daemon=True)
        self.classifier = classifier
        self.input_queue = input_queue
        self.output_queue = output_queue
        self.stop_event = stop_event
        self.transform = get_classification_transforms(CLASSIFIER_IMG_SIZE, is_train=False)
        self.fps = FPSCounter()

    def _crop_and_classify(self, frame: np.ndarray, detections: list) -> list:
        """Crop flame/smoke regions from frame and run the classifier on each."""
        results = []
        flame_smoke_classes = {"flame", "smoke", "bunsen_burner"}

        candidates = [d for d in detections if d["class"] in flame_smoke_classes]
        if not candidates:
            return results

        crops = []
        crop_info = []
        for det in candidates:
            x1, y1, x2, y2 = det["bbox"]
            h, w = frame.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 <= x1 or y2 <= y1:
                continue

            crop = frame[y1:y2, x1:x2]
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(crop_rgb)
            tensor = self.transform(image=np.array(pil_img))["image"]
            crops.append(tensor)
            crop_info.append(det)

        if not crops:
            return results

        batch = torch.stack(crops).to(DEVICE)
        with torch.autocast(DEVICE, enabled=USE_AMP):
            logits = self.classifier(batch)
        probs = logits.softmax(dim=1)
        preds = logits.argmax(dim=1)

        for i, det in enumerate(crop_info):
            det["classification"] = CLASS_NAMES[preds[i].item()]
            det["cls_confidence"] = probs[i][preds[i]].item()
            det["cls_probs"] = {CLASS_NAMES[j]: probs[i][j].item() for j in range(len(CLASS_NAMES))}
            results.append(det)

        return results

    def run(self):
        logger.info("Classifier thread started.")
        while not self.stop_event.is_set():
            try:
                frame, detections = self.input_queue.get(timeout=1.0)
            except:
                continue

            classified = self._crop_and_classify(frame, detections)
            self.fps.tick()

            if self.output_queue.full():
                try:
                    self.output_queue.get_nowait()
                except:
                    pass
            self.output_queue.put((frame, detections, classified))

        logger.info("Classifier thread stopped.")
