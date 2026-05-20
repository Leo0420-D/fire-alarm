"""YOLO detector thread."""
import threading
from queue import Queue
import numpy as np

from models.fire_detector import FireDetector
from utils.logging_config import logger
from utils.helpers import FPSCounter


class DetectorThread(threading.Thread):
    def __init__(
        self,
        detector: FireDetector,
        input_queue: Queue,
        output_queue: Queue,
        stop_event: threading.Event,
    ):
        super().__init__(daemon=True)
        self.detector = detector
        self.input_queue = input_queue
        self.output_queue = output_queue
        self.stop_event = stop_event
        self.fps = FPSCounter()

    def run(self):
        logger.info("Detector thread started.")
        while not self.stop_event.is_set():
            try:
                frame = self.input_queue.get(timeout=1.0)
            except:
                continue

            detections = self.detector.detect(frame)
            self.fps.tick()

            if self.output_queue.full():
                try:
                    self.output_queue.get_nowait()
                except:
                    pass
            self.output_queue.put((frame, detections))

        logger.info("Detector thread stopped.")
