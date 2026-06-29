"""
server/stage_2_live_captioning/schema_formatter.py

Architecture §7.4 — Schema Formatter.

The ONLY Stage 2 module that writes to the database.
Builds a SceneEvent record and persists it via EventRepository.

Key decisions (redundancy fixes applied):
  - objects_json: LEAN format [{label, action, confidence}] — track_id and
    bbox are NOT stored here (redundancy fix #3).
  - image_path:   NULL when ENABLE_ENRICHMENT=False (redundancy fix #1).
  - JPEG save:    Only when ENABLE_ENRICHMENT=True.
  - caption_source: always 'git-base' at this stage.
  - status:       always 'pending' at this stage.
"""
from __future__ import annotations

import logging
import os
from typing import Optional

from server.shared.env import config
from server.shared.models import ChangeEvent
# Reuse the repository's millisecond-precision formatter so real-mode events
# keep sub-second timestamps (whole-second stamps collapse duration_s to 0).
from server.shared.storage.event_repository import EventRepository, _utc_iso
from server.stage_2_live_captioning.sliding_window import SlidingWindowBuffer

logger = logging.getLogger(__name__)


class SchemaFormatter:
    """
    Architecture §7.4 — builds and persists SceneEvent records.

    The JPEG save is gated on ENABLE_ENRICHMENT so that when enrichment is
    disabled no frames are ever written to disk — only text data persists.
    """

    def __init__(self, repo: EventRepository) -> None:
        self._repo = repo

    def format_and_save(
        self,
        caption: str,
        change_event: ChangeEvent,
        window: SlidingWindowBuffer,
    ) -> None:
        """
        Persist a SceneEvent row to SQLite.

        Args:
            caption:       Accepted caption string from CaptionDedupFilter.
            change_event:  Originating ChangeEvent from Stage 1.
            window:        Current SlidingWindowBuffer (for dwell estimation).
        """
        event_id = change_event.event_id
        session_id = change_event.session_id
        timestamp_iso = _utc_iso(change_event.timestamp)

        # ── Lean objects (redundancy fix #3) ──────────────────────────
        lean_objects = [
            {"label": c.label, "action": c.action, "confidence": c.confidence}
            for c in change_event.changes
        ]

        # ── JPEG save + image_path (redundancy fix #1) ─────────────────
        image_path: Optional[str] = None
        if config.ENABLE_ENRICHMENT:
            import cv2  # deferred — only needed when enrichment writes JPEGs

            image_path = os.path.join(config.FRAMES_DIR, f"{event_id}.jpg")
            try:
                os.makedirs(config.FRAMES_DIR, exist_ok=True)
                cv2.imwrite(image_path, change_event.frame)
            except Exception as exc:
                logger.error("JPEG save failed for event_id=%s: %s", event_id, exc)
                image_path = None  # don't reference a file that wasn't saved

            # Full detections (track_id + bbox) saved to event_detections table.
            full_objects = [
                {
                    "track_id": c.track_id,
                    "label": c.label,
                    "action": c.action,
                    "bbox": c.bbox,
                    "confidence": c.confidence,
                }
                for c in change_event.changes
            ]
            try:
                self._repo.save_detections(
                    event_id=event_id,
                    session_id=session_id,
                    detections_json=full_objects,
                )
            except Exception as exc:
                logger.error("save_detections failed: %s", exc)

        # ── Dwell time estimation from sliding window ──────────────────
        track_ids = {c.track_id for c in change_event.changes}
        dwell_s = window.estimate_dwell_s(track_ids)

        # ── Persist SceneEvent ─────────────────────────────────────────
        try:
            self._repo.save_scene_event(
                session_id=session_id,
                event_id=event_id,
                timestamp=timestamp_iso,
                objects_json=lean_objects,
                caption=caption,
                caption_source="git-base",
                image_path=image_path,
                status="pending",
                duration_s=dwell_s,   # approximate; SessionCloser will correct it
            )
            logger.debug(
                "SchemaFormatter: saved event_id=%s dwell_s=%s",
                event_id,
                f"{dwell_s:.2f}" if dwell_s is not None else "None",
            )
        except Exception as exc:
            logger.error("save_scene_event failed for event_id=%s: %s", event_id, exc)
