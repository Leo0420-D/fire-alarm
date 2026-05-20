"""
Multi-channel alert dispatch:
- Log to file
- Save snapshot
- Windows toast notification
- HTTP webhook (optional for lab integration)
"""
import threading
import time
from datetime import datetime
import cv2
import numpy as np

from config.settings import (
    ALERTS_DIR,
    ALERT_SOUND_ENABLED,
    ALERT_SOUND_FILE,
    ALERT_WIN_TOAST_ENABLED,
    ALERT_WEBHOOK_ENABLED,
    ALERT_WEBHOOK_URL,
)
from utils.logging_config import logger


class AlertSystem:
    def __init__(self):
        self.alert_count = 0

    def trigger(self, level: int, message: str, frame: np.ndarray = None):
        self.alert_count += 1
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")

        # 1. Log
        if level >= 2:
            logger.critical(f"[ALERT L{level}] {message}")
        else:
            logger.warning(f"[WARNING L{level}] {message}")

        # 2. Save snapshot
        if frame is not None:
            snapshot_path = ALERTS_DIR / f"alert_l{level}_{ts}_{self.alert_count:04d}.jpg"
            cv2.imwrite(str(snapshot_path), frame)
            logger.info(f"Snapshot saved: {snapshot_path}")

        # 3. Sound
        if ALERT_SOUND_ENABLED and level >= 2:
            threading.Thread(target=self._play_sound, daemon=True).start()

        # 4. Windows toast
        if ALERT_WIN_TOAST_ENABLED:
            self._send_toast(level, message)

        # 5. Webhook (non-blocking)
        if ALERT_WEBHOOK_ENABLED and ALERT_WEBHOOK_URL:
            threading.Thread(target=self._send_webhook, args=(level, message, ts), daemon=True).start()

    def _play_sound(self):
        try:
            if ALERT_SOUND_FILE:
                import winsound
                winsound.PlaySound(ALERT_SOUND_FILE, winsound.SND_FILENAME)
            else:
                import winsound
                for _ in range(3):
                    winsound.Beep(2500, 500)
        except Exception as e:
            logger.warning(f"Sound playback failed: {e}")

    def _send_toast(self, level: int, message: str):
        try:
            from plyer import notification
            notification.notify(
                title="Fire Alarm" if level >= 2 else "Fire Warning",
                message=message,
                timeout=5,
            )
        except Exception as e:
            logger.debug(f"Toast notification failed: {e}")

    def _send_webhook(self, level: int, message: str, timestamp: str):
        try:
            import requests
            requests.post(ALERT_WEBHOOK_URL, json={
                "level": level,
                "message": message,
                "timestamp": timestamp,
                "source": "fire-alarm-vlm",
            }, timeout=3)
        except Exception as e:
            logger.warning(f"Webhook failed: {e}")
