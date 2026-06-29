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
from typing import Deque, Dict, Optional, Set

from server.shared.env import config

logger = logging.getLogger(__name__)


class SlidingWindowBuffer:
    """
    Architecture §8 — in-process caption history for Stage 2.

    Each slot (SlidingWindowSlot) stores:
        event_id  : str          — UUID of the ChangeEvent
        timestamp : float        — Unix epoch of YOLO trigger
        caption   : str          — accepted caption string
        track_ids : Set[int]     — track_ids that triggered this event

    Uses:
        1. Dedup check   — CaptionDedupFilter reads last slot
        2. Dwell time    — SchemaFormatter reads from first appearance of
                           a track_id in the window to now
        3. Recent history — SchemaFormatter uses window to annotate whether
                           an object is genuinely new or briefly absent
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
        track_ids: Set[int],
    ) -> None:
        """Add an accepted caption event to the window."""
        self._window.append(
            {
                "event_id": event_id,
                "timestamp": timestamp,
                "caption": caption,
                "track_ids": frozenset(track_ids),
            }
        )

    # ------------------------------------------------------------------
    # Read helpers
    # ------------------------------------------------------------------

    @property
    def last(self) -> Optional[Dict]:
        """Return the most recently accepted slot, or None if empty."""
        return self._window[-1] if self._window else None

    def estimate_dwell_s(self, track_ids: Set[int]) -> Optional[float]:
        """
        Estimate how long any of the given track_ids have been continuously
        present in the window.

        Walks backward through the window and returns the time delta from the
        earliest slot that still contains at least one of the given track_ids
        to now. Returns None if the window is empty or no match found.
        """
        if not self._window or not track_ids:
            return None

        # The deque is ordered oldest→newest, so the FIRST matching slot is the
        # earliest appearance. Stop there — overwriting on every match would
        # leave us with the most-recent timestamp and a dwell time of ~0.
        earliest_ts: Optional[float] = None
        for slot in self._window:
            if track_ids & slot["track_ids"]:   # any overlap
                earliest_ts = slot["timestamp"]
                break

        if earliest_ts is None:
            return None
        return time.time() - earliest_ts

    def clear(self) -> None:
        """Clear all state — called on session end."""
        self._window.clear()

    def __len__(self) -> int:
        return len(self._window)
