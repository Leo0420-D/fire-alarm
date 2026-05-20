"""Real-time OpenCV visualization overlay."""
import cv2
import numpy as np

from config.settings import COLORS


class Visualizer:
    def __init__(self):
        self._alert_banner_text = ""
        self._alert_banner_level = 0

    def set_alert_banner(self, text: str, level: int):
        self._alert_banner_text = text
        self._alert_banner_level = level

    def draw_frame(
        self,
        frame: np.ndarray,
        detections: list,
        classified: list,
        fps: float,
        alert_level: int = 0,
    ) -> np.ndarray:
        """Draw bounding boxes, classification labels, FPS, and alert banner."""
        vis = frame.copy()

        # Convert classified list to dict keyed by bbox for lookup
        classified_map = {}
        for d in classified:
            bbox_key = tuple(d["bbox"])
            classified_map[bbox_key] = d

        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            cls_name = det["class"]
            conf = det["conf"]

            bbox_key = (x1, y1, x2, y2)
            class_result = classified_map.get(bbox_key, {})

            if class_result and class_result.get("classification"):
                label = class_result["classification"]
                box_color = COLORS.get(label, (200, 200, 200))
                display_text = f"{label} ({conf:.2f}|{class_result.get('cls_confidence', 0):.2f})"
            else:
                box_color = COLORS.get(cls_name, (200, 200, 200))
                display_text = f"{cls_name} ({conf:.2f})"

            # Bounding box
            cv2.rectangle(vis, (x1, y1), (x2, y2), box_color, 2)

            # Label background
            (tw, th), _ = cv2.getTextSize(display_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(vis, (x1, y1 - th - 6), (x1 + tw + 4, y1), box_color, -1)
            cv2.putText(vis, display_text, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # FPS counter
        fps_text = f"FPS: {fps:.1f}"
        cv2.putText(vis, fps_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Alert banner
        if alert_level >= 2:
            cv2.rectangle(vis, (0, vis.shape[0] - 50), (vis.shape[1], vis.shape[0]), (0, 0, 255), -1)
            cv2.putText(vis, f"FIRE ALARM!", (20, vis.shape[0] - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        elif alert_level == 1:
            cv2.rectangle(vis, (0, vis.shape[0] - 50), (vis.shape[1], vis.shape[0]), (0, 165, 255), -1)
            cv2.putText(vis, f"WARNING", (20, vis.shape[0] - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

        return vis
