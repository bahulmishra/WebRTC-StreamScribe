"""
server/stage_2_live_captioning/broadcaster.py

Architecture §7.3 — Caption Broadcaster.

Pure notification component — never touches the database.
Takes an accepted caption + the originating ChangeEvent and puts a
CaptionEvent dict onto the broadcast_queue consumed by captions_ws.py.
"""
from __future__ import annotations

import logging
import queue
from typing import Any, Dict

from server.shared.models import ChangeEvent
# Reuse the millisecond-precision formatter so WS timestamps match the DB and
# two captions in the same second don't collapse to an identical timestamp.
from server.shared.storage.event_repository import _utc_iso

logger = logging.getLogger(__name__)


class CaptionBroadcaster:
    """
    Architecture §7.3 — builds and queues CaptionEvent JSON for the WebSocket layer.

    WebSocket schema (§3.4):
        {
          "type":      "caption",
          "event_id":  "<uuid>",
          "timestamp": "<ISO8601>",
          "caption":   "<str>",
          "objects":   [{"track_id": int, "label": str,
                         "action": str, "confidence": float}]
        }

    Note: caption_source is a DB-only field and is intentionally excluded.
    """

    def __init__(self, broadcast_queue: "queue.Queue[Dict[str, Any]]") -> None:
        """
        Args:
            broadcast_queue: threading.Queue consumed by captions_ws.py.
                             Typically maxsize=50.
        """
        self._queue = broadcast_queue

    def emit(self, caption: str, change_event: ChangeEvent) -> None:
        """
        Build a CaptionEvent dict and put it on the broadcast queue.

        If the queue is full (unlikely — WebSocket consumer is fast), the
        oldest message is evicted to make room (freshness-first policy).

        Args:
            caption:      Accepted caption string.
            change_event: The originating ChangeEvent from Stage 1.
        """
        objects = [
            {
                "track_id": c.track_id,
                "label": c.label,
                "action": c.action,
                "confidence": c.confidence,
            }
            for c in change_event.changes
        ]

        payload: Dict[str, Any] = {
            "type": "caption",
            "event_id": change_event.event_id,
            "timestamp": _utc_iso(change_event.timestamp),
            "caption": caption,
            "objects": objects,
        }

        # Non-blocking try; drop oldest if full.
        try:
            self._queue.put_nowait(payload)
        except queue.Full:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(payload)
            except queue.Full:
                logger.warning("CaptionBroadcaster: broadcast_queue full, caption dropped")
                return

        logger.debug(
            "CaptionBroadcaster: emitted event_id=%s caption=%r",
            change_event.event_id,
            caption[:60],
        )
