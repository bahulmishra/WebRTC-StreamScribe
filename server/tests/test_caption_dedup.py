"""
server/tests/test_caption_dedup.py

Unit tests for CaptionDedupFilter — Architecture §7.2.

Tests cover:
  - First caption always accepted
  - Same caption + same track_ids → dropped
  - Same caption + new track_id → accepted
  - Different caption → always accepted
  - reset() clears state
"""
import unittest

from server.stage_2_live_captioning.dedup_filter import CaptionDedupFilter


class TestCaptionDedupFilter(unittest.TestCase):
    def setUp(self):
        self.f = CaptionDedupFilter()

    def test_first_caption_accepted(self):
        result = self.f.accept("A dog appeared.", {1})
        self.assertTrue(result)

    def test_same_caption_same_ids_dropped(self):
        self.f.accept("A dog appeared.", {1})
        result = self.f.accept("A dog appeared.", {1})
        self.assertFalse(result)

    def test_same_caption_subset_ids_dropped(self):
        """caption same, current ids ⊆ last ids → drop."""
        self.f.accept("A dog appeared.", {1, 2})
        result = self.f.accept("A dog appeared.", {1})  # subset
        self.assertFalse(result)

    def test_same_caption_new_id_accepted(self):
        """caption same but NEW track_id appeared → accept."""
        self.f.accept("A dog appeared.", {1})
        result = self.f.accept("A dog appeared.", {1, 2})  # {2} is new
        self.assertTrue(result)

    def test_different_caption_always_accepted(self):
        self.f.accept("A dog appeared.", {1})
        result = self.f.accept("The dog moved to the window.", {1})
        self.assertTrue(result)

    def test_reset_clears_state(self):
        self.f.accept("A dog appeared.", {1})
        self.f.reset()
        # After reset, the same caption should be accepted again.
        result = self.f.accept("A dog appeared.", {1})
        self.assertTrue(result)


if __name__ == "__main__":
    unittest.main()
