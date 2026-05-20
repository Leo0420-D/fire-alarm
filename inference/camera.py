"""Camera / video capture module."""
import threading
from queue import Queue
import cv2
import numpy as np

from config.settings import (
    CAMERA_SOURCE,
    CAMERA_WIDTH,
    CAMERA_HEIGHT,
    CAMERA_FPS_TARGET,
    FRAME_SKIP,
)
from utils.logging_config import logger


class CameraManager:
    def __init__(
        self,
        source=CAMERA_SOURCE,
        width=CAMERA_WIDTH,
        height=CAMERA_HEIGHT,
        target_fps=CAMERA_FPS_TARGET,
    ):
        self.source = source
        self.width = width
        self.height = height
        self.target_fps = target_fps
        self.cap = None
        self.frame_count = 0

    def open(self):
        self.cap = cv2.VideoCapture(self.source)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.target_fps)

        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open camera: {self.source}")

        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        logger.info(f"Camera opened: {self.width}x{self.height}")

    def read(self) -> np.ndarray | None:
        ret, frame = self.cap.read()
        if not ret:
            return None
        self.frame_count += 1

        if FRAME_SKIP > 0 and self.frame_count % (FRAME_SKIP + 1) != 0:
            return None

        return frame

    def release(self):
        if self.cap:
            self.cap.release()
        logger.info("Camera released.")


class CameraThread(threading.Thread):
    """Dedicated thread for frame capture, decoupled from inference."""

    def __init__(self, camera: CameraManager, output_queue: Queue, stop_event: threading.Event):
        super().__init__(daemon=True)
        self.camera = camera
        self.queue = output_queue
        self.stop_event = stop_event

    def run(self):
        logger.info("Camera thread started.")
        while not self.stop_event.is_set():
            frame = self.camera.read()
            if frame is None:
                continue
            if self.queue.full():
                try:
                    self.queue.get_nowait()
                except:
                    pass
            self.queue.put(frame)
        logger.info("Camera thread stopped.")
