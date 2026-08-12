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
import numpy as np

logger = logging.getLogger(__name__)


class CaptionDedupFilter:
    """
    Architecture §7.2 — Stage 2 caption-level dedup via Embeddings.

    Stateful — _last_embedding is updated on every accept.
    """

    def __init__(self, threshold: float = 0.985) -> None:
        self._last_embedding: Optional[Any] = None
        self._threshold = threshold

    def accept(self, embedding: np.ndarray) -> bool:
        """
        Decide whether the scene should be accepted or dropped based on visual similarity.

        Args:
            embedding: 1D NumPy array from Stage 1 extraction.

        Returns:
            True  → accept (run text generation + broadcast + save)
            False → drop (skip text generation, do nothing)
        """
        if self._last_embedding is None:
            self._last_embedding = embedding.copy()
            logger.debug("CaptionDedupFilter: ACCEPT (first embedding)")
            return True

        # Native numpy cosine similarity
        norm_a = np.linalg.norm(embedding)
        norm_b = np.linalg.norm(self._last_embedding)
        
        if norm_a == 0 or norm_b == 0:
            similarity = 0.0
        else:
            similarity = float(np.dot(embedding, self._last_embedding) / (norm_a * norm_b))
        
        if similarity < self._threshold:
            self._last_embedding = embedding.copy()
            logger.debug("CaptionDedupFilter: ACCEPT (similarity=%.3f < %.3f)", similarity, self._threshold)
            return True

        logger.debug("CaptionDedupFilter: DROP (similarity=%.3f >= %.3f)", similarity, self._threshold)
        return False

    def reset(self) -> None:
        """Clear state — call between sessions."""
        self._last_embedding = None
