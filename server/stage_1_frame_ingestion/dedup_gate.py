"""
server/stage_1_frame_ingestion/dedup_gate.py

Architecture §5.5 — Dedup Gate.

Prevents Stage 2 from being flooded with redundant triggers when the same
objects keep generating confirmation events (e.g. sustained slow movement
that repeatedly crosses the debounce threshold on the same track_ids).

Rule: if the set of triggering track_ids is a SUBSET of the last accepted
set — i.e. no new track_ids have appeared — drop the event.
"""
from __future__ import annotations

import logging
from typing import List, Optional, Set

from server.shared.models import ObjectChange

logger = logging.getLogger(__name__)


class DedupGate:
    """
    Architecture §5.5 — Dedup Gate.

    Stateful — _last_track_ids is updated on every accepted event.
    """

    def __init__(self) -> None:
        self._last_track_ids: Set[int] = set()

    def filter(self, changes: List[ObjectChange]) -> Optional[List[ObjectChange]]:
        """
        Accept or drop a list of changes.

        Args:
            changes: Confirmed changes from SceneChangeDetector.

        Returns:
            The same ``changes`` list if accepted, or None if dropped.
        """
        if not changes:
            return None

        current_ids: Set[int] = {c.track_id for c in changes}

        # 'changed' / 'disappeared' are always meaningful state transitions and
        # must pass. Only redundant appeared-only re-triggers on already-known
        # tracks (the debounce firing repeatedly with no new object) are dropped.
        all_appeared = all(c.action == "appeared" for c in changes)

        if all_appeared and current_ids <= self._last_track_ids:
            logger.debug(
                "DedupGate: dropped — appeared-only current_ids=%s <= last_ids=%s",
                current_ids,
                self._last_track_ids,
            )
            return None

        # Accept and remember every track seen. Union (never overwrite with a
        # smaller set) so a later 'changed'/'disappeared' event carrying fewer
        # track_ids can't erase knowledge of other in-scene tracks and thereby
        # let a stale appeared-only re-trigger slip through.
        self._last_track_ids = self._last_track_ids | current_ids
        return changes

    def reset(self) -> None:
        """Clear state — call between sessions."""
        self._last_track_ids = set()
