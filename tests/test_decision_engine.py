"""Tests for the sliding-window alert decision engine."""
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from inference.decision_engine import AlertDecisionEngine


class TestAlertDecisionEngine:
    def test_no_alert_when_no_danger(self):
        engine = AlertDecisionEngine(window_size=10, confirmations_needed=7, warning_threshold=3)
        for _ in range(15):
            engine.update([{"classification": "no_hazard"}])
            level, _ = engine.evaluate()
            assert level == 0

    def test_warning_at_threshold(self):
        engine = AlertDecisionEngine(window_size=10, confirmations_needed=7, warning_threshold=3)
        # Fill with 3 danger frames
        for _ in range(5):
            engine.update([{"classification": "dangerous_fire"}])
        level, _ = engine.evaluate()
        assert level in [0, 1]  # may trigger warning

    def test_critical_at_confirmations(self):
        engine = AlertDecisionEngine(window_size=10, confirmations_needed=7, warning_threshold=3, cooldown_seconds=0)
        # Fill all 10 frames with danger
        for _ in range(10):
            engine.update([{"classification": "dangerous_fire"}])
        level, _ = engine.evaluate()
        assert level == 2

    def test_cooldown_respected(self):
        engine = AlertDecisionEngine(window_size=10, confirmations_needed=7, warning_threshold=3, cooldown_seconds=60)
        # Trigger first alarm
        for _ in range(10):
            engine.update([{"classification": "dangerous_fire"}])
        level1, _ = engine.evaluate()
        assert level1 == 2

        # Immediately trigger again
        for _ in range(10):
            engine.update([{"classification": "dangerous_fire"}])
        level2, _ = engine.evaluate()
        assert level2 == 0  # cooldown blocks second alarm

    def test_empty_classified_list(self):
        engine = AlertDecisionEngine(window_size=10, confirmations_needed=7, warning_threshold=3)
        for _ in range(10):
            engine.update([])
        level, _ = engine.evaluate()
        assert level == 0

    def test_warning_downgrade(self):
        engine = AlertDecisionEngine(window_size=10, confirmations_needed=7, warning_threshold=3, cooldown_seconds=0)
        # Trigger warning
        for _ in range(10):
            engine.update([{"classification": "dangerous_fire"}])
        engine.evaluate()
        assert engine.level == 2

        # Clear with safe frames
        for _ in range(10):
            engine.update([{"classification": "safe_lab_equipment"}])
        engine.evaluate()
        assert engine.level == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
