"""
server/stage_2_live_captioning/dedup_filter.py

Architecture §7.2 — Caption Dedup Filter.

Prevents UI flooding and duplicate DB records when GIT produces the same
caption for consecutive events on the same objects.

Rule: DROP if caption == last accepted caption AND current track_ids ⊆ last
accepted track_ids. The subset condition ensures the same caption string
still passes through if a NEW object has entered the scene.
"""
from __future__ import annotations

import logging
from typing import Set

logger = logging.getLogger(__name__)


class CaptionDedupFilter:
    """
    Architecture §7.2 — Stage 2 caption-level dedup.

    Stateful — _last_caption and _last_track_ids are updated on every accept.
    """

    def __init__(self) -> None:
        self._last_caption: str = ""
        self._last_track_ids: Set[int] = set()

    def accept(self, caption: str, current_track_ids: Set[int]) -> bool:
        """
        Decide whether the caption should be accepted or dropped.

        Args:
            caption:           Raw caption string from GITCaptioner.
            current_track_ids: Set of track_ids that triggered this event.

        Returns:
            True  → accept (broadcast + save to DB)
            False → drop (do nothing)
        """
        # Accept if caption is different OR new track_id appeared.
        if caption != self._last_caption or not (current_track_ids <= self._last_track_ids):
            self._last_caption = caption
            self._last_track_ids = set(current_track_ids)
            logger.debug("CaptionDedupFilter: ACCEPT caption=%r", caption[:60])
            return True

        logger.debug(
            "CaptionDedupFilter: DROP — same caption=%r for same/subset track_ids=%s",
            caption[:60],
            current_track_ids,
        )
        return False

    def reset(self) -> None:
        """Clear state — call between sessions."""
        self._last_caption = ""
        self._last_track_ids = set()
