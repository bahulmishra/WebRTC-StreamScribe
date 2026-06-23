"""
server/stage_3_offline_story/story_writer.py

Architecture §10.8 — Story Writer.

Terminal write step of the pipeline. Saves the final narrative to the
sessions table and sets sessions.status = 'story_generated'.
This is the TERMINAL STATE — the pipeline is complete.
"""
from __future__ import annotations

import logging
from typing import Any, List

from server.shared.storage.event_repository import EventRepository

logger = logging.getLogger(__name__)


class StoryWriter:
    """
    Architecture §10.8 — writes the final narrative to the database.
    Terminal step: sets sessions.status = 'story_generated'.
    """

    def __init__(self, repo: EventRepository) -> None:
        self._repo = repo

    def write(
        self,
        session_id: str,
        narrative: str,
        key_moments: Optional[List[Any]] = None,
    ) -> None:
        """
        Persist the narrative and mark the session as complete.

        Args:
            session_id:  Session to update.
            narrative:   Final narrative string from LLMOrchestrator.
            key_moments: Optional list of key moment dicts (may be empty).
        """
        try:
            self._repo.save_summary(
                session_id=session_id,
                narrative=narrative,
                key_moments=key_moments or [],
            )
            logger.info(
                "StoryWriter: narrative saved for session %s — PIPELINE COMPLETE.",
                session_id,
            )
        except Exception as exc:
            logger.error(
                "StoryWriter: failed to save narrative for session %s: %s",
                session_id,
                exc,
            )
            raise


# Fix missing import in function signature.
from typing import Optional  # noqa: E402  (placed after class for readability)
