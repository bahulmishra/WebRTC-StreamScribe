"""
server/stage_1_frame_ingestion/stage1_pipeline.py

Architecture §5 — Stage 1 Orchestration Thread.

Owns the full Stage 1 loop:
  raw_frame_queue → YOLO → ChangeDetector → DedupGate →
  PrefixBuilder → ChangeEventBuilder → Event Bus

Runs in a single background thread started by SessionManager.
Never calls Stage 2 directly — all inter-stage communication goes
through the Event Bus (queue.Queue — BOUNDARY 1).
"""
from __future__ import annotations

import logging
import queue
import threading
import collections
from typing import Any, Dict, Optional

import numpy as np

from server.shared.env import config
from server.shared.models import ChangeEvent
from server.stage_1_frame_ingestion.yolo_detector import YOLODetector
from server.stage_1_frame_ingestion.change_detector import SceneChangeDetector
from server.stage_1_frame_ingestion.dedup_gate import DedupGate
from server.stage_1_frame_ingestion.prefix_builder import TextPrefixBuilder
from server.stage_1_frame_ingestion.event_builder import ChangeEventBuilder

logger = logging.getLogger(__name__)


class Stage1Pipeline:
    """
    Architecture §5 — Stage 1 background thread.

    The pipeline thread reads BGR frames from raw_frame_queue, runs all
    Stage 1 modules in sequence, and pushes ChangeEvent objects onto the
    Event Bus for Stage 2 consumption.

    Backpressure: if the Event Bus fills (maxsize=20), put() blocks briefly
    — this is natural backpressure on Stage 1, not an error.
    """

    def __init__(
        self,
        session_id: str,
        event_bus: "queue.Queue[ChangeEvent]",
        raw_frame_queue: "queue.Queue[np.ndarray]",
        broadcast_queue: "Optional[queue.Queue[Dict[str, Any]]]" = None,
        captioner: Optional[Any] = None,
    ) -> None:
        """
        Args:
            session_id: Active session ID attached to every ChangeEvent.
            event_bus:  threading.Queue(maxsize=20) shared with Stage 2.
            raw_frame_queue: this session's input frame queue (fed by consume_track).
            broadcast_queue: threading.Queue for live detections to WebSocket.
            captioner:  Shared GITCaptioner instance for upstream vision extraction.
        """
        self._session_id = session_id
        self._event_bus = event_bus
        self._raw_frame_queue = raw_frame_queue
        self._broadcast_queue = broadcast_queue
        self._captioner = captioner
        self._rolling_buffer = collections.deque(maxlen=6)
        self._stop = threading.Event()

        # Instantiate Stage 1 modules (YOLO is instantiated inside _run)
        self._yolo = None
        self._change_detector = SceneChangeDetector()
        self._dedup_gate = DedupGate()
        self._prefix_builder = TextPrefixBuilder()
        self._event_builder = ChangeEventBuilder()

        self._thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start the Stage 1 background thread."""
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._change_detector.reset()
        self._dedup_gate.reset()
        self._rolling_buffer.clear()
        self._thread = threading.Thread(
            target=self._run,
            name=f"stage1-{self._session_id[:8]}",
            daemon=True,
        )
        self._thread.start()
        logger.info("Stage1Pipeline started for session %s", self._session_id)

    def stop(self) -> None:
        """Signal the thread to stop and wait for it to exit."""
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5.0)
        # Drain any leftover frames so they can't leak into a future session.
        while True:
            try:
                self._raw_frame_queue.get_nowait()
            except queue.Empty:
                break
        logger.info("Stage1Pipeline stopped for session %s", self._session_id)

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def _run(self) -> None:
        """
        Stage 1 main loop — runs until stop() is called.

        Frame pacing: at TARGET_FPS (default 10) we have 100ms per frame.
        YOLO-nano on CPU takes 80–120ms, so one YOLO call per frame is the
        natural pacing — no explicit sleep needed.
        """
        if not self._yolo:
            self._yolo = YOLODetector(
                weights_path=config.YOLO_WEIGHTS,
                conf_threshold=config.YOLO_CONF_THRESHOLD,
                imgsz=config.YOLO_IMGSZ,
            )

        frame_id: int = 0

        while not self._stop.is_set():
            # ── 1. Fetch frame (blocking with timeout so stop() is responsive) ──
            # FPS pacing happens at ingestion (consume_track) and is naturally
            # bounded by YOLO latency (~80-120ms/frame). We do NOT re-throttle
            # here: dequeuing a frame and then dropping it on a timing check
            # would discard already-buffered valid frames.
            try:
                frame: np.ndarray = self._raw_frame_queue.get(timeout=1.0)
            except queue.Empty:
                continue

            frame_id += 1
            
            # ── 2. Add to rolling buffer ──────────────────────────────────
            self._rolling_buffer.append(frame)

            # ── 3. YOLO detection ─────────────────────────────────────────
            detections = self._yolo.detect(frame)

            # Send live bounding boxes to the frontend
            if self._broadcast_queue:
                boxes_payload = {
                    "type": "detections",
                    "boxes": [{"label": d.label, "confidence": d.confidence, "bbox": d.bbox} for d in detections]
                }
                try:
                    self._broadcast_queue.put_nowait(boxes_payload)
                except queue.Full:
                    pass

            # ── 4. Scene change detection ─────────────────────────────────
            changes = self._change_detector.process(detections, frame_id)
            if not changes:
                continue

            # ── 5. Dedup gate ─────────────────────────────────────────────
            accepted = self._dedup_gate.filter(changes)
            if accepted is None:
                continue

            # ── 6. Build text prefix ──────────────────────────────────────
            prefix = self._prefix_builder.build(accepted)

            # ── 7. Prepare sequence of 6 frames ───────────────────────────
            frames_list = list(self._rolling_buffer)
            if not frames_list:
                continue  # Edge case: no frames in buffer
            # Padding rule: duplicate the earliest frame until we have 6 frames
            while len(frames_list) < 6:
                frames_list.insert(0, frames_list[0])
            
            # Verification check
            assert len(frames_list) == 6, "Stage 1 rolling buffer must contain exactly 6 frames"

            # ── 7.5 Upstream Vision Extraction (NumPy Boundary) ───────────
            # Run the vision encoder ONCE and detach to CPU numpy array.
            embedding_tensor = self._captioner.encode_image(frames_list)
            embedding_np = embedding_tensor.detach().cpu().numpy()

            # ── 8. Assemble ChangeEvent and push to Event Bus ─────────────
            event = self._event_builder.build(frames_list, accepted, prefix, self._session_id, embedding_np)
            try:
                # Blocking put — provides natural backpressure if Stage 2 is slow.
                self._event_bus.put(event, timeout=2.0)
                logger.debug("Stage1: pushed event_id=%s to Event Bus", event.event_id)
            except queue.Full:
                logger.warning(
                    "Stage1: Event Bus full — dropping event_id=%s", event.event_id
                )
