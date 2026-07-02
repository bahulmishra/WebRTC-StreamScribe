"""
server/stage_1_frame_ingestion/event_builder.py

Architecture §5.7 — ChangeEvent Builder.

Assembles the ChangeEvent payload that crosses Boundary 1 (Event Bus)
from Stage 1 to Stage 2. Critical: frame.copy() is called here so Stage 1
can release its reference, and NO overlays or bounding boxes are drawn.
"""
from __future__ import annotations

import logging
import time
import uuid
from typing import List

import numpy as np

from server.shared.models import ChangeEvent, ObjectChange

logger = logging.getLogger(__name__)


class ChangeEventBuilder:
    """
    Architecture §5.7 — ChangeEvent Builder.

    The only responsibility of this class is to take Stage 1 outputs and
    package them into the ChangeEvent dataclass that Stage 2 consumes.
    """

    def build(
        self,
        frames: List[np.ndarray],
        changes: List[ObjectChange],
        prefix: str,
        session_id: str,
        embedding: object,
    ) -> ChangeEvent:
        """
        Build a ChangeEvent from Stage 1 outputs.

        Args:
            frames:     List of BGR numpy frames representing a continuous video clip.
                        IMPORTANT: frame.copy() is called for each frame — the original
                        buffers may be reused by Stage 1 after this call.
            changes:    Confirmed ObjectChange list from DedupGate.
            prefix:     Natural-language prefix from TextPrefixBuilder.
            session_id: Active session identifier.

        Returns:
            A fully populated ChangeEvent ready to push onto the Event Bus.
        """
        event = ChangeEvent(
            event_id=str(uuid.uuid4()),
            session_id=session_id,
            timestamp=time.time(),          # Unix epoch — time of YOLO trigger
            frames=[f.copy() for f in frames], # CLEAN copy — no overlays, no bboxes
            embedding=embedding,
            changes=changes,
            prefix=prefix,
        )
        logger.debug(
            "ChangeEventBuilder: event_id=%s changes=%d prefix=%r",
            event.event_id,
            len(changes),
            prefix,
        )
        return event
