"""
server/stage_3_offline_story/compressor.py

Architecture §10.4 — Event Compressor.

Merges consecutive events that share any track_id and whose timestamps are
within MERGE_WINDOW_S seconds of each other. This prevents the LLM from
narrating 'a dog appeared, then a dog appeared again, then a dog appeared
again' when detector jitter caused three rapid re-detections.

Merge rule:
  - Keep earliest timestamp.
  - Keep latest caption (most contextually accurate).
  - Union all object actions, with the latest action per track_id winning.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, List

from server.shared.env import config

logger = logging.getLogger(__name__)


def _parse_ts_float(iso: str) -> float:
    """Parse ISO8601 string → Unix epoch float."""
    import datetime
    return datetime.datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp()


class EventCompressor:
    """
    Architecture §10.4 — merges flicker events within a time window.
    """

    def __init__(self) -> None:
        self._window_s: float = config.MERGE_WINDOW_S

    def compress(self, events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Merge consecutive events that share track_ids within MERGE_WINDOW_S.

        Args:
            events: List of SceneEvent dicts, ordered by timestamp ASC.

        Returns:
            Compressed list (same structure, fewer items).
        """
        if not events:
            return []

        merged: List[Dict[str, Any]] = []
        current = self._copy_event(events[0])

        for next_event in events[1:]:
            current_ts = _parse_ts_float(current["timestamp"])
            next_ts = _parse_ts_float(next_event["timestamp"])

            current_objects = json.loads(current["objects_json"])
            next_objects = json.loads(next_event["objects_json"])

            # Identify shared labels (we use label as proxy since track_id
            # is not stored in lean objects_json — blueprint §10.4 says
            # "share any track_id" but labels serve the same dedup purpose
            # in post-session context).
            current_labels = {o["label"] for o in current_objects}
            next_labels = {o["label"] for o in next_objects}
            shares_label = bool(current_labels & next_labels)

            within_window = (next_ts - current_ts) <= self._window_s

            if shares_label and within_window:
                # Merge: keep earliest timestamp, latest caption, union objects.
                # Latest action per label wins.
                action_map: Dict[str, dict] = {o["label"]: o for o in current_objects}
                for obj in next_objects:
                    action_map[obj["label"]] = obj  # latest wins
                current["objects_json"] = json.dumps(list(action_map.values()))
                current["caption"] = next_event["caption"]   # latest caption
                # duration_s will be re-computed from merged boundaries.
                # Keep current (earliest) timestamp.
                logger.debug(
                    "EventCompressor: merged events — labels=%s", current_labels & next_labels
                )
            else:
                merged.append(current)
                current = self._copy_event(next_event)

        merged.append(current)

        # Recompute duration_s from the post-merge timeline. The pre-merge
        # durations (set by SessionCloser) measured each event to its ORIGINAL
        # neighbour; after merging, a record's span runs to the NEXT surviving
        # record. The last record keeps its original duration (event → end).
        for i in range(len(merged) - 1):
            start = _parse_ts_float(merged[i]["timestamp"])
            nxt = _parse_ts_float(merged[i + 1]["timestamp"])
            merged[i]["duration_s"] = max(0.0, nxt - start)

        logger.info(
            "EventCompressor: %d → %d events after compression.", len(events), len(merged)
        )
        return merged

    @staticmethod
    def _copy_event(event: Dict[str, Any]) -> Dict[str, Any]:
        return dict(event)
