"""Generic utility functions."""
import time
from collections import deque


class FPSCounter:
    """Rolling-window FPS counter."""

    def __init__(self, window_size: int = 30):
        self.timestamps = deque(maxlen=window_size)

    def tick(self):
        self.timestamps.append(time.time())

    @property
    def fps(self) -> float:
        if len(self.timestamps) < 2:
            return 0.0
        elapsed = self.timestamps[-1] - self.timestamps[0]
        return (len(self.timestamps) - 1) / elapsed if elapsed > 0 else 0.0


class Timer:
    """Context manager for timing blocks."""

    def __init__(self, name: str = ""):
        self.name = name
        self.elapsed = 0.0

    def __enter__(self):
        self.start = time.time()
        return self

    def __exit__(self, *args):
        self.elapsed = time.time() - self.start
