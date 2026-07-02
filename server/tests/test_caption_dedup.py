"""
server/tests/test_caption_dedup.py

Unit tests for CaptionDedupFilter (Semantic) — Architecture §7.2.

Tests cover:
  - First embedding always accepted
  - Similar embedding (high cosine sim) → dropped
  - Divergent embedding (low cosine sim) → accepted
  - reset() clears state
"""
import unittest
import torch

from server.stage_2_live_captioning.dedup_filter import CaptionDedupFilter


class TestCaptionDedupFilter(unittest.TestCase):
    def setUp(self):
        self.f = CaptionDedupFilter(threshold=0.95)
        # Create a base embedding
        self.base_emb = torch.ones(768)
        
        # Create a highly similar embedding (cosine sim ~ 1.0)
        self.sim_emb = self.base_emb.clone()
        self.sim_emb[0] = 1.0001
        
        # Create a divergent embedding (cosine sim ~ 0.0)
        self.diff_emb = torch.zeros(768)
        self.diff_emb[0] = 1.0

    def test_first_embedding_accepted(self):
        result = self.f.accept(self.base_emb)
        self.assertTrue(result)

    def test_similar_embedding_dropped(self):
        self.f.accept(self.base_emb)
        result = self.f.accept(self.sim_emb)
        self.assertFalse(result)

    def test_different_embedding_accepted(self):
        self.f.accept(self.base_emb)
        result = self.f.accept(self.diff_emb)
        self.assertTrue(result)

    def test_reset_clears_state(self):
        self.f.accept(self.base_emb)
        self.f.reset()
        # After reset, the same embedding should be accepted again.
        result = self.f.accept(self.base_emb)
        self.assertTrue(result)


if __name__ == "__main__":
    unittest.main()

