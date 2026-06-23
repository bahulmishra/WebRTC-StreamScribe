"""
server/stage_3_offline_story/payload_builder.py

Architecture §10.6 — Payload Schema Builder.

Serializes SceneEvent dicts into the clean LLM-facing format, stripping all
internal bookkeeping fields that are irrelevant to narrative generation.

Privacy note: image_path is explicitly stripped here — the LLM payload
contains zero reference to any image file or visual data.

Strips:  event_id, image_path, caption_source, status
Keeps:   timestamp, duration_s, objects (parsed from objects_json), caption
"""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, List

logger = logging.getLogger(__name__)


class PayloadSchemaBuilder:
    """
    Architecture §10.6 — serializes events to LLM-facing dicts.
    """

    def build(
        self, chunks: List[List[Dict[str, Any]]]
    ) -> List[List[Dict[str, Any]]]:
        """
        Convert each chunk of raw SceneEvent dicts to clean LLM-facing dicts.

        Args:
            chunks: List of chunks from PayloadChunker, each chunk being a list
                    of raw SceneEvent dicts (as returned by EventRepository).

        Returns:
            Same structure — list of chunks — but each event dict is cleaned.
        """
        return [[self._clean(e) for e in chunk] for chunk in chunks]

    @staticmethod
    def _clean(event: Dict[str, Any]) -> Dict[str, Any]:
        """Strip internal fields, parse objects_json, keep LLM-relevant fields."""
        objects = event.get("objects_json", "[]")
        if isinstance(objects, str):
            try:
                objects = json.loads(objects)
            except json.JSONDecodeError:
                objects = []

        return {
            "timestamp": event.get("timestamp"),
            "duration_s": event.get("duration_s"),
            "objects": objects,   # [{label, action, confidence}]
            "caption": event.get("caption", ""),
            # Stripped: event_id, image_path, caption_source, status, session_id
        }
