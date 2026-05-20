"""
Sliding-window decision engine for alarm logic.
Prevents false alarms by requiring temporal consistency:
multiple consecutive frames must show danger before triggering.
"""
import time
from collections import deque

from config.settings import (
    ALERT_WINDOW_SIZE,
    ALERT_CONFIRMATIONS_NEEDED,
    ALERT_WARNING_THRESHOLD,
    ALERT_COOLDOWN_SECONDS,
)
from utils.logging_config import logger


class AlertDecisionEngine:
    """
    Aggregates classifications over a sliding window.
    Only triggers an alarm when danger is persistent across frames,
    filtering out transient false positives.
    """

    def __init__(
        self,
        window_size: int = ALERT_WINDOW_SIZE,
        confirmations_needed: int = ALERT_CONFIRMATIONS_NEEDED,
        warning_threshold: int = ALERT_WARNING_THRESHOLD,
        cooldown_seconds: int = ALERT_COOLDOWN_SECONDS,
    ):
        self.window_size = window_size
        self.confirmations_needed = confirmations_needed
        self.warning_threshold = warning_threshold
        self.cooldown_seconds = cooldown_seconds

        self.history = deque(maxlen=window_size)
        self.last_critical_time = 0.0
        self.last_warning_time = 0.0
        self.current_level = 0  # 0 = normal, 1 = warning, 2 = critical

    def update(self, classified_detections: list):
        danger_count = sum(
            1 for d in classified_detections
            if d.get("classification") == "dangerous_fire"
        )
        smoke_count = sum(
            1 for d in classified_detections
            if d.get("classification") == "smoke_only"
        )

        self.history.append({
            "danger_count": danger_count,
            "smoke_count": smoke_count,
            "total_detections": len(classified_detections),
            "timestamp": time.time(),
        })

    def evaluate(self) -> tuple[int, str]:
        """
        Returns (level, message):
          level 0: no alert
          level 1: warning
          level 2: critical alarm
        """
        if len(self.history) < self.window_size // 2:
            return 0, ""

        recent = list(self.history)
        danger_frames = sum(1 for r in recent if r["danger_count"] > 0)
        now = time.time()

        if danger_frames >= self.confirmations_needed:
            if now - self.last_critical_time > self.cooldown_seconds:
                self.last_critical_time = now
                self.current_level = 2
                return 2, f"DANGER: Fire detected in {danger_frames}/{len(recent)} frames!"
            else:
                return 0, ""
        elif danger_frames >= self.warning_threshold:
            if now - self.last_warning_time > 10:
                self.last_warning_time = now
                self.current_level = 1
                return 1, f"WARNING: Possible fire ({danger_frames}/{len(recent)} frames)"
            else:
                return 0, ""

        # Downgrade level
        if self.current_level > 0 and danger_frames == 0:
            self.current_level = 0

        return 0, ""

    @property
    def level(self) -> int:
        return self.current_level

    @property
    def danger_ratio(self) -> float:
        if not self.history:
            return 0.0
        recent = list(self.history)
        return sum(1 for r in recent if r["danger_count"] > 0) / len(recent)
