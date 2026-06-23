"""
server/tests/test_compressor.py

Unit tests for EventCompressor — Architecture §10.4.

Tests cover:
  - Empty input → empty output
  - Single event → unchanged
  - Two events within MERGE_WINDOW_S sharing a label → merged (1 output)
  - Two events outside MERGE_WINDOW_S → not merged (2 outputs)
  - Merge keeps earliest timestamp, latest caption
  - No shared labels → not merged
"""
import json
import unittest
from unittest.mock import patch


class _MockConfig:
    MERGE_WINDOW_S = 5.0


with patch("server.stage_3_offline_story.compressor.config", _MockConfig()):
    from server.stage_3_offline_story.compressor import EventCompressor


def _event(event_id: str, timestamp: str, label: str, caption: str) -> dict:
    return {
        "event_id": event_id,
        "session_id": "s1",
        "timestamp": timestamp,
        "duration_s": None,
        "objects_json": json.dumps([{"label": label, "action": "appeared", "confidence": 0.9}]),
        "caption": caption,
        "caption_source": "git-base",
        "image_path": None,
        "status": "pending",
    }


class TestEventCompressor(unittest.TestCase):
    def setUp(self):
        with patch("server.stage_3_offline_story.compressor.config", _MockConfig()):
            self.comp = EventCompressor()

    def test_empty_input(self):
        self.assertEqual(self.comp.compress([]), [])

    def test_single_event_unchanged(self):
        e = _event("e1", "2024-01-01T00:00:00Z", "dog", "A dog appeared.")
        result = self.comp.compress([e])
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["caption"], "A dog appeared.")

    def test_merge_within_window(self):
        """Two events 3s apart sharing 'dog' label → merged into 1."""
        e1 = _event("e1", "2024-01-01T00:00:00Z", "dog", "A dog appeared.")
        e2 = _event("e2", "2024-01-01T00:00:03Z", "dog", "The dog moved to the left.")
        result = self.comp.compress([e1, e2])
        self.assertEqual(len(result), 1)
        # Latest caption kept
        self.assertEqual(result[0]["caption"], "The dog moved to the left.")
        # Earliest timestamp kept
        self.assertEqual(result[0]["timestamp"], "2024-01-01T00:00:00Z")

    def test_no_merge_outside_window(self):
        """Two events 10s apart → not merged."""
        e1 = _event("e1", "2024-01-01T00:00:00Z", "dog", "A dog appeared.")
        e2 = _event("e2", "2024-01-01T00:00:10Z", "dog", "The dog moved.")
        result = self.comp.compress([e1, e2])
        self.assertEqual(len(result), 2)

    def test_no_merge_different_labels(self):
        """Events within window but different labels → not merged."""
        e1 = _event("e1", "2024-01-01T00:00:00Z", "dog", "A dog appeared.")
        e2 = _event("e2", "2024-01-01T00:00:02Z", "cat", "A cat appeared.")
        result = self.comp.compress([e1, e2])
        self.assertEqual(len(result), 2)


class TestPayloadSchemaBuilder(unittest.TestCase):
    def test_strips_internal_fields(self):
        from server.stage_3_offline_story.payload_builder import PayloadSchemaBuilder
        builder = PayloadSchemaBuilder()
        raw = _event("e1", "2024-01-01T00:00:00Z", "dog", "A dog appeared.")
        result = builder.build([[raw]])
        clean = result[0][0]
        # Must have LLM-relevant fields
        self.assertIn("timestamp", clean)
        self.assertIn("caption", clean)
        self.assertIn("objects", clean)
        # Must NOT have internal bookkeeping fields
        self.assertNotIn("event_id", clean)
        self.assertNotIn("image_path", clean)
        self.assertNotIn("caption_source", clean)
        self.assertNotIn("status", clean)


if __name__ == "__main__":
    unittest.main()
