"""
Main pipeline orchestrator.
Coordinates all threads: Camera -> Detector -> Classifier -> Decision -> Alert.
"""
import threading
from queue import Queue
import cv2
import numpy as np
import torch
from PIL import Image

from config.settings import (
    DEVICE,
    USE_AMP,
    CLASSIFIER_IMG_SIZE,
    CLASS_NAMES,
)
from inference.camera import CameraManager
from inference.decision_engine import AlertDecisionEngine
from inference.alert import AlertSystem
from inference.visualizer import Visualizer
from models.fire_detector import FireDetector
from models.fire_classifier import FireClassifier
from data.dataset.transforms import get_classification_transforms
from utils.logging_config import logger
from utils.helpers import FPSCounter


class FireAlarmPipeline:
    def __init__(self, source=0, detector_weights=None, classifier_weights=None):
        self.source = source

        # Queues (bounded to prevent memory blowup)
        self.frame_queue = Queue(maxsize=30)
        self.detection_queue = Queue(maxsize=20)
        self.alert_queue = Queue(maxsize=20)

        self.stop_event = threading.Event()

        # Components
        self.camera = CameraManager(source=source)
        self.detector = FireDetector(weights_path=detector_weights)
        self.classifier = FireClassifier().to_device()
        if classifier_weights:
            state = torch.load(classifier_weights, map_location=DEVICE, weights_only=True)
            self.classifier.load_state_dict(state)
            logger.info(f"Loaded classifier weights from {classifier_weights}")
        self.classifier.eval()

        self.classify_transform = get_classification_transforms(CLASSIFIER_IMG_SIZE, is_train=False)

        self.decision_engine = AlertDecisionEngine()
        self.alert_system = AlertSystem()
        self.visualizer = Visualizer()
        self.display_fps = FPSCounter()

        self.threads = []

    def _crop_and_classify(self, frame: np.ndarray, detections: list) -> list:
        """Crop flame/smoke regions and run ConvNeXt classifier on each."""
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
            tensor = self.classify_transform(image=np.array(pil_img))["image"]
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
            det["cls_probs"] = {
                CLASS_NAMES[j]: probs[i][j].item() for j in range(len(CLASS_NAMES))
            }
            results.append(det)

        return results

    def _capture_loop(self):
        logger.info("Capture loop started.")
        while not self.stop_event.is_set():
            frame = self.camera.read()
            if frame is None:
                continue
            if self.frame_queue.full():
                try:
                    self.frame_queue.get_nowait()
                except:
                    pass
            self.frame_queue.put(frame)
        logger.info("Capture loop stopped.")

    def _detect_loop(self):
        logger.info("Detect loop started.")
        while not self.stop_event.is_set():
            try:
                frame = self.frame_queue.get(timeout=1.0)
            except:
                continue
            detections = self.detector.detect(frame)
            if self.detection_queue.full():
                try:
                    self.detection_queue.get_nowait()
                except:
                    pass
            self.detection_queue.put((frame, detections))
        logger.info("Detect loop stopped.")

    def _classify_loop(self):
        logger.info("Classify loop started.")
        while not self.stop_event.is_set():
            try:
                frame, detections = self.detection_queue.get(timeout=1.0)
            except:
                continue

            classified = self._crop_and_classify(frame, detections)

            if self.alert_queue.full():
                try:
                    self.alert_queue.get_nowait()
                except:
                    pass
            self.alert_queue.put((frame, detections, classified))
        logger.info("Classify loop stopped.")

    def _main_display_loop(self):
        logger.info("Display loop started. Press 'q' to quit, 'p' to pause, 's' to screenshot.")
        paused = False

        while not self.stop_event.is_set():
            if not paused:
                try:
                    frame, detections, classified = self.alert_queue.get(timeout=1.0)
                except:
                    continue

                self.decision_engine.update(classified)
                level, message = self.decision_engine.evaluate()

                if level > 0:
                    self.alert_system.trigger(level, message, frame)

                self.display_fps.tick()
                vis = self.visualizer.draw_frame(
                    frame, detections, classified,
                    fps=self.display_fps.fps,
                    alert_level=self.decision_engine.level,
                )

                cv2.imshow("Fire Alarm - Visual Large Model", vis)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('p'):
                paused = not paused
                logger.info("Paused" if paused else "Resumed")
            elif key == ord('s'):
                import time
                ts = int(time.time())
                cv2.imwrite(f"screenshot_{ts}.jpg", cv2.imread("Fire Alarm - Visual Large Model"))
                logger.info(f"Screenshot saved: screenshot_{ts}.jpg")

        logger.info("Display loop exited.")

    def start(self):
        self.camera.open()

        self.threads = [
            threading.Thread(target=self._capture_loop, daemon=True),
            threading.Thread(target=self._detect_loop, daemon=True),
            threading.Thread(target=self._classify_loop, daemon=True),
        ]
        for t in self.threads:
            t.start()

        self._main_display_loop()
        self.stop()

    def stop(self):
        self.stop_event.set()
        for t in self.threads:
            t.join(timeout=3.0)
        self.camera.release()
        cv2.destroyAllWindows()
        logger.info("Pipeline stopped.")


def run_pipeline(source=0, detector_weights=None, classifier_weights=None):
    pipeline = FireAlarmPipeline(
        source=source,
        detector_weights=detector_weights,
        classifier_weights=classifier_weights,
    )
    try:
        pipeline.start()
    except KeyboardInterrupt:
        pipeline.stop()
        logger.info("Interrupted by user.")
