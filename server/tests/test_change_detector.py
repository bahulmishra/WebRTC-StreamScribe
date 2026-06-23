"""
server/tests/test_change_detector.py

Unit tests for SceneChangeDetector — Architecture §5.4.

Tests cover:
  - appeared rule (debounce)
  - moved rule (displacement threshold + debounce)
  - disappeared rule (missing frames threshold)
  - GC (garbage collection after GC limit)
  - reset() clears all state

No network, no GPU — pure Python dataclass manipulation.
"""
import unittest
from unittest.mock import patch

from server.shared.models import DetectedObject


# Patch config before importing the module under test.
class _MockConfig:
    DEBOUNCE_FRAMES = 3
    MISSING_FRAMES_TO_REMOVE = 5
    MOVEMENT_RATIO = 0.5


def _det(track_id: int, label: str = "dog", x=100, y=100, w=50, h=50, conf=0.9) -> DetectedObject:
    return DetectedObject(
        track_id=track_id,
        label=label,
        bbox={"x": x, "y": y, "w": w, "h": h},
        confidence=conf,
    )


with patch("server.stage_1_frame_ingestion.change_detector.config", _MockConfig()):
    from server.stage_1_frame_ingestion.change_detector import SceneChangeDetector


class TestAppearedRule(unittest.TestCase):
    def setUp(self):
        with patch("server.stage_1_frame_ingestion.change_detector.config", _MockConfig()):
            self.det = SceneChangeDetector()

    def test_no_event_before_debounce(self):
        """No 'appeared' before DEBOUNCE_FRAMES consecutive frames."""
        d = _det(1)
        for frame_id in range(1, _MockConfig.DEBOUNCE_FRAMES):  # 2 frames (< 3)
            changes = self.det.process([d], frame_id)
            self.assertEqual(len(changes), 0, f"Unexpected change on frame {frame_id}")

    def test_appeared_fires_on_debounce(self):
        """'appeared' fires exactly when appear_frames reaches DEBOUNCE_FRAMES."""
        d = _det(1)
        changes = []
        for frame_id in range(1, _MockConfig.DEBOUNCE_FRAMES + 1):
            changes = self.det.process([d], frame_id)
        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0].action, "appeared")
        self.assertEqual(changes[0].track_id, 1)

    def test_appeared_fires_only_once(self):
        """'appeared' fires exactly once — subsequent frames do not repeat it."""
        d = _det(1)
        appeared_count = 0
        for frame_id in range(1, _MockConfig.DEBOUNCE_FRAMES + 5):
            changes = self.det.process([d], frame_id)
            for c in changes:
                if c.action == "appeared":
                    appeared_count += 1
        self.assertEqual(appeared_count, 1)


class TestDisappearedRule(unittest.TestCase):
    def setUp(self):
        with patch("server.stage_1_frame_ingestion.change_detector.config", _MockConfig()):
            self.det = SceneChangeDetector()

    def _confirm_appeared(self, track_id=1):
        d = _det(track_id)
        for i in range(_MockConfig.DEBOUNCE_FRAMES):
            self.det.process([d], i)

    def test_disappeared_fires_at_threshold(self):
        self._confirm_appeared()
        changes_by_frame = []
        for i in range(_MockConfig.MISSING_FRAMES_TO_REMOVE):
            changes_by_frame.append(self.det.process([], i + 10))

        all_changes = [c for frame in changes_by_frame for c in frame]
        disappeared = [c for c in all_changes if c.action == "disappeared"]
        self.assertEqual(len(disappeared), 1)
        self.assertEqual(disappeared[0].track_id, 1)

    def test_disappeared_not_before_threshold(self):
        self._confirm_appeared()
        for i in range(_MockConfig.MISSING_FRAMES_TO_REMOVE - 1):
            changes = self.det.process([], i + 10)
            for c in changes:
                self.assertNotEqual(c.action, "disappeared")

    def test_gc_removes_track(self):
        self._confirm_appeared()
        gc_limit = _MockConfig.MISSING_FRAMES_TO_REMOVE + _MockConfig.DEBOUNCE_FRAMES
        for i in range(gc_limit + 2):
            self.det.process([], i + 10)
        # After GC, track should be gone from internal state.
        self.assertNotIn(1, self.det._track_state)


class TestMovedRule(unittest.TestCase):
    def setUp(self):
        with patch("server.stage_1_frame_ingestion.change_detector.config", _MockConfig()):
            self.det = SceneChangeDetector()

    def _confirm_appeared(self, track_id=1, x=100, y=100):
        d = _det(track_id, x=x, y=y)
        for i in range(_MockConfig.DEBOUNCE_FRAMES):
            self.det.process([d], i)

    def test_moved_fires_after_large_displacement(self):
        """Displacement > 0.5 × diagonal (50px diagonal → threshold 25px)."""
        self._confirm_appeared(x=100, y=100)
        # Move by 40px on x — should exceed threshold (diagonal=70.7, 0.5×70.7≈35).
        d_moved = _det(1, x=170, y=100)  # 70px movement > 35px threshold
        changed = []
        for i in range(_MockConfig.DEBOUNCE_FRAMES + 2):
            changes = self.det.process([d_moved], i + 10)
            changed.extend([c for c in changes if c.action == "changed"])
        self.assertGreater(len(changed), 0)

    def test_moved_does_not_fire_for_small_displacement(self):
        self._confirm_appeared(x=100, y=100)
        d_tiny = _det(1, x=101, y=100)  # 1px movement — well below threshold
        for i in range(_MockConfig.DEBOUNCE_FRAMES + 5):
            changes = self.det.process([d_tiny], i + 10)
            for c in changes:
                self.assertNotEqual(c.action, "changed")


class TestReset(unittest.TestCase):
    def test_reset_clears_state(self):
        with patch("server.stage_1_frame_ingestion.change_detector.config", _MockConfig()):
            det = SceneChangeDetector()
        d = _det(1)
        for i in range(_MockConfig.DEBOUNCE_FRAMES):
            det.process([d], i)
        det.reset()
        self.assertEqual(len(det._track_state), 0)
        self.assertEqual(len(det._missing_counts), 0)


if __name__ == "__main__":
    unittest.main()
