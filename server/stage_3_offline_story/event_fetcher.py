"""
server/stage_3_offline_story/event_fetcher.py

Architecture §10.3 — Event Fetcher.

Reads ALL scene_events for a session from the database, ordered by timestamp.
Returns rows regardless of status (pending or enriched) — the caption field
always contains the best available caption.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List

from server.shared.storage.event_repository import EventRepository

logger = logging.getLogger(__name__)


class EventFetcher:
    """
    Architecture §10.3 — fetches the full ordered event list for Stage 3.
    """

    def __init__(self, repo: EventRepository) -> None:
        self._repo = repo

    def fetch(self, session_id: str) -> List[Dict[str, Any]]:
        """
        Fetch all SceneEvent rows for the session, ordered by timestamp ASC.

        Args:
            session_id: Session to fetch events for.

        Returns:
            List of dicts representing SceneEvent rows. May be empty if no
            events were captured in the session.
        """
        events = self._repo.get_all_events(session_id)
        logger.info(
            "EventFetcher: fetched %d events for session %s", len(events), session_id
        )
        return events
