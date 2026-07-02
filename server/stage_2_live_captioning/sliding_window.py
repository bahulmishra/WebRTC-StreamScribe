"""
server/stage_2_live_captioning/sliding_window.py

Architecture §8 — Hot Memory / Sliding Window Buffer.

In-process, in-RAM only. Never persisted to disk. Cleared on session end.
Used by CaptionDedupFilter and SchemaFormatter inside Stage 2.

WHY NOT STORE FRAMES:
GIT-base is a strictly single-image model. Its vision encoder expects a 4D
tensor (batch, C, H, W). Passing past frames would cause a tensor shape
error. Temporal reasoning is cleanly delegated to Stage 3's cloud LLM.
"""
from __future__ import annotations

import collections
import logging
import time
from typing import Any, Deque, Dict, Optional

from server.shared.env import config

logger = logging.getLogger(__name__)


class SlidingWindowBuffer:
    """
    Architecture §8 — in-process caption history for Stage 2.

    Each slot (SlidingWindowSlot) stores:
        event_id  : str          — UUID of the ChangeEvent
        timestamp : float        — Unix epoch of YOLO trigger
        caption   : str          — accepted caption string
        embedding : torch.Tensor — visual embedding (1D)

    Uses:
        1. Context for Stage 3 — Stage 3 LLM reads chronological history to 
           deduce narrative state and scene continuity.
    """

    def __init__(self) -> None:
        self._window: Deque[Dict] = collections.deque(maxlen=config.HOT_WINDOW_SIZE)

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def push(
        self,
        event_id: str,
        timestamp: float,
        caption: str,
        embedding: Any,
    ) -> None:
        """Add an accepted caption event to the window."""
        self._window.append(
            {
                "event_id": event_id,
                "timestamp": timestamp,
                "caption": caption,
                "embedding": embedding,
            }
        )

    # ------------------------------------------------------------------
    # Read helpers
    # ------------------------------------------------------------------

    @property
    def last(self) -> Optional[Dict]:
        """Return the most recently accepted slot, or None if empty."""
        return self._window[-1] if self._window else None

    def clear(self) -> None:
        """Clear all state — called on session end."""
        self._window.clear()

    def __len__(self) -> int:
        return len(self._window)
