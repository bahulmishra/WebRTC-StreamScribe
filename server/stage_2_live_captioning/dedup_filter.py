"""
server/stage_2_live_captioning/dedup_filter.py

Architecture §7.2 — Caption Dedup Filter (Semantic).

Prevents UI flooding and duplicate DB records when the visual scene has not
meaningfully changed.

Rule: DROP if the Cosine Similarity between the new visual embedding and the
last accepted visual embedding exceeds a high threshold (e.g., 0.95). This
allows us to skip the expensive text generation step on identical scenes.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)


class CaptionDedupFilter:
    """
    Architecture §7.2 — Stage 2 caption-level dedup via Embeddings.

    Stateful — _last_embedding is updated on every accept.
    """

    def __init__(self, threshold: float = 0.95) -> None:
        self._last_embedding: Optional[Any] = None
        self._threshold = threshold

    def accept(self, embedding: Any) -> bool:
        """
        Decide whether the scene should be accepted or dropped based on visual similarity.

        Args:
            embedding: 1D torch.Tensor from GITCaptioner.

        Returns:
            True  → accept (run text generation + broadcast + save)
            False → drop (skip text generation, do nothing)
        """
        import torch.nn.functional as F

        if self._last_embedding is None:
            self._last_embedding = embedding.detach()
            logger.debug("CaptionDedupFilter: ACCEPT (first embedding)")
            return True

        similarity = F.cosine_similarity(embedding.unsqueeze(0), self._last_embedding.unsqueeze(0)).item()
        
        if similarity < self._threshold:
            self._last_embedding = embedding.detach()
            logger.debug("CaptionDedupFilter: ACCEPT (similarity=%.3f < %.3f)", similarity, self._threshold)
            return True

        logger.debug("CaptionDedupFilter: DROP (similarity=%.3f >= %.3f)", similarity, self._threshold)
        return False

    def reset(self) -> None:
        """Clear state — call between sessions."""
        self._last_embedding = None
