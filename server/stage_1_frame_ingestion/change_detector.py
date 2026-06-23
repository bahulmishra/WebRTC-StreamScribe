"""
server/stage_1_frame_ingestion/change_detector.py

Architecture §5.4 — Scene Change Detection Module.

Tracks every confirmed object across frames and emits an ObjectChange
whenever an object appears, moves significantly, or leaves the scene.

All thresholds are read from config at __init__ time (§15).
"""
from __future__ import annotations

import logging
import math
from typing import Dict, List

from server.shared.models import DetectedObject, ObjectChange
from server.shared.env import config

logger = logging.getLogger(__name__)


class SceneChangeDetector:
    """
    State machine that converts per-frame List[DetectedObject] into
    List[ObjectChange] describing only the changes that matter.

    State per track_id (stored in _track_state):
        confirmed:     bool   — True once debounce completed for 'appeared'
        bbox:          dict   — last known bounding box (used for move delta)
        appear_frames: int    — consecutive frames seen (counts toward debounce)
        move_frames:   int    — consecutive frames with significant movement

    _missing_counts maps track_id → consecutive frames absent (for 'left').
    """

    def __init__(self) -> None:
        self._debounce: int = config.DEBOUNCE_FRAMES
        self._missing_limit: int = config.MISSING_FRAMES_TO_REMOVE
        self._gc_limit: int = config.MISSING_FRAMES_TO_REMOVE + config.DEBOUNCE_FRAMES
        self._movement_ratio: float = config.MOVEMENT_RATIO

        # Per-track state.
        self._track_state: Dict[int, dict] = {}
        # Consecutive-missing counters — separate dict to simplify GC.
        self._missing_counts: Dict[int, int] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process(self, detections: List[DetectedObject], frame_id: int) -> List[ObjectChange]:
        """
        Process one frame's detections and return a (possibly empty) list of
        confirmed ObjectChange events.

        Args:
            detections: List[DetectedObject] from YOLODetector for this frame.
            frame_id:   Monotonic integer frame counter (unused internally
                        but kept for API consistency with blueprint §5.4).

        Returns:
            List[ObjectChange] — empty if nothing meaningful changed.
        """
        changes: List[ObjectChange] = []
        current_ids = {d.track_id for d in detections}

        # 1. Process every detection seen this frame.
        for det in detections:
            tid = det.track_id

            # Reset missing counter whenever the track is present.
            self._missing_counts.pop(tid, None)

            if tid not in self._track_state:
                # Brand-new track_id — start debounce for 'appeared'.
                self._track_state[tid] = {
                    "confirmed": False,
                    "bbox": det.bbox,
                    "label": det.label,
                    "confidence": det.confidence,
                    "appear_frames": 1,
                    "move_frames": 0,
                }
            else:
                state = self._track_state[tid]
                state["label"] = det.label
                state["confidence"] = det.confidence

                if not state["confirmed"]:
                    # Still counting toward debounce for 'appeared'.
                    state["appear_frames"] += 1
                    if state["appear_frames"] >= self._debounce:
                        state["confirmed"] = True
                        state["bbox"] = det.bbox
                        changes.append(
                            ObjectChange(
                                track_id=tid,
                                label=det.label,
                                action="appeared",
                                bbox=det.bbox,
                                confidence=det.confidence,
                            )
                        )
                        logger.debug("appeared: track_id=%d label=%s", tid, det.label)
                else:
                    # Already confirmed — check for movement.
                    if self._has_moved(det.bbox, state["bbox"]):
                        state["move_frames"] += 1
                        if state["move_frames"] >= self._debounce:
                            changes.append(
                                ObjectChange(
                                    track_id=tid,
                                    label=det.label,
                                    action="changed",
                                    bbox=det.bbox,
                                    confidence=det.confidence,
                                )
                            )
                            logger.debug("moved: track_id=%d label=%s", tid, det.label)
                            # Reset move counter and update stored bbox.
                            state["move_frames"] = 0
                            state["bbox"] = det.bbox
                    else:
                        # Movement sub-threshold — reset counter.
                        state["move_frames"] = 0

        # 2. Increment missing counters for tracks not seen this frame.
        for tid in list(self._track_state.keys()):
            if tid not in current_ids:
                self._missing_counts[tid] = self._missing_counts.get(tid, 0) + 1
                miss = self._missing_counts[tid]

                # Emit 'disappeared' exactly when the threshold is first reached.
                if miss == self._missing_limit and self._track_state[tid]["confirmed"]:
                    state = self._track_state[tid]
                    changes.append(
                        ObjectChange(
                            track_id=tid,
                            label=state["label"],
                            action="disappeared",
                            bbox=state["bbox"],
                            confidence=state["confidence"],
                        )
                    )
                    logger.debug("disappeared: track_id=%d label=%s", tid, state["label"])

                # Garbage-collect track after GC limit.
                if miss >= self._gc_limit:
                    del self._track_state[tid]
                    del self._missing_counts[tid]
                    logger.debug("gc: removed track_id=%d", tid)

        return changes

    def reset(self) -> None:
        """Clear all state — call between sessions."""
        self._track_state.clear()
        self._missing_counts.clear()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _has_moved(self, new_bbox: dict, old_bbox: dict) -> bool:
        """
        True if the centre-point displacement exceeds MOVEMENT_RATIO × diagonal
        of the previous bounding box (§5.4 moved rule).

        Using the previous bbox diagonal as a scale-relative unit means a large
        object must move more pixels than a small object before it counts.
        """
        cx_new = new_bbox["x"] + new_bbox["w"] / 2
        cy_new = new_bbox["y"] + new_bbox["h"] / 2
        cx_old = old_bbox["x"] + old_bbox["w"] / 2
        cy_old = old_bbox["y"] + old_bbox["h"] / 2

        displacement = math.sqrt((cx_new - cx_old) ** 2 + (cy_new - cy_old) ** 2)
        diagonal = math.sqrt(old_bbox["w"] ** 2 + old_bbox["h"] ** 2)

        if diagonal == 0:
            return False

        return displacement > self._movement_ratio * diagonal
