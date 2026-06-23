"""
server/stage_3_offline_story/chunker.py

Architecture §10.5 — Payload Chunker.

Splits the compressed event list into chunks of at most MAX_EVENTS_PER_CHUNK
(default 80) events. At ~80 tokens per event in JSON form, 80 events ≈ 6,400
tokens — safely within the context window of Gemini 1.5 Flash or GPT-4o-mini.
A typical session under an hour produces a single chunk.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List

from server.shared.env import config

logger = logging.getLogger(__name__)


class PayloadChunker:
    """
    Architecture §10.5 — splits event list into LLM-safe chunks.
    """

    def __init__(self) -> None:
        self._max_per_chunk: int = config.MAX_EVENTS_PER_CHUNK

    def chunk(self, events: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
        """
        Split events into chunks of at most MAX_EVENTS_PER_CHUNK items.

        Args:
            events: Compressed list of SceneEvent dicts.

        Returns:
            List of lists. Single-element list for short sessions.
        """
        if not events:
            return []

        chunks = [
            events[i: i + self._max_per_chunk]
            for i in range(0, len(events), self._max_per_chunk)
        ]
        logger.info(
            "PayloadChunker: %d events → %d chunk(s) (max %d/chunk).",
            len(events),
            len(chunks),
            self._max_per_chunk,
        )
        return chunks
