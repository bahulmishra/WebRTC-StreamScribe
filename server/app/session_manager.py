from __future__ import annotations

import os
import queue
import random
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, Optional

from server.shared.env import config
from server.shared.storage.event_repository import EventRepository, _utc_iso
from server.stage_1_frame_ingestion.webcam_capture import new_frame_queue


@dataclass(frozen=True)
class CaptionEvent:
    type: str
    event_id: str
    timestamp: str  # ISO8601
    caption: str
    objects: list


# ---------------------------------------------------------------------------
# Mock data pool — provides variety for frontend testing without real AI.
# Covers all three ObjectChange actions: appeared / disappeared / changed.
# Architecture §3.4 expects realistic caption messages during mock sessions.
# ---------------------------------------------------------------------------
_MOCK_SCENES: list[dict[str, Any]] = [
    {
        "label": "dog",
        "action": "appeared",
        "caption": "A dog appeared in the scene near the doorway.",
        "confidence": 0.91,
    },
    {
        "label": "person",
        "action": "appeared",
        "caption": "A person entered the frame from the left side.",
        "confidence": 0.88,
    },
    {
        "label": "cat",
        "action": "appeared",
        "caption": "A cat appeared on top of the sofa.",
        "confidence": 0.85,
    },
    {
        "label": "person",
        "action": "changed",
        "caption": "The person moved across the room toward the window.",
        "confidence": 0.82,
    },
    {
        "label": "dog",
        "action": "disappeared",
        "caption": "The dog left the scene through the back door.",
        "confidence": 0.79,
    },
    {
        "label": "car",
        "action": "appeared",
        "caption": "A car pulled into view on the right side of the frame.",
        "confidence": 0.93,
    },
    {
        "label": "bicycle",
        "action": "appeared",
        "caption": "A bicycle appeared parked against the wall.",
        "confidence": 0.76,
    },
    {
        "label": "person",
        "action": "disappeared",
        "caption": "The person exited the scene on the left.",
        "confidence": 0.84,
    },
]


class SessionManager:
    """
    SessionManager — Architecture §14.

    State machine:
        IDLE → CAPTURING → [ENRICHING] → GENERATING_STORY → COMPLETE

    MOCK_MODE (config.MOCK_MODE=True):
        - Stage 1 is NOT started (no WebRTC / YOLO).
        - Stage 2 is replaced by _mock_stage2_worker (random captions every 2s).
        - Stage 3 is NOT run (no story generated in mock mode).

    Real mode (config.MOCK_MODE=False):
        - Stage 1 pipeline starts on WebRTC track connect (via consume_track).
        - Stage 2 real GIT worker runs continuously.
        - stop() drains queues, runs SessionCloser + Stage 3 pipeline.
    """

    def __init__(self, session_id: str):
        self.session_id = session_id
        self._stop = threading.Event()
        self._has_stopped = False
        self._stop_lock = threading.Lock()

        # ── Queues (BOUNDARY 1 + broadcast) ────────────────────────────
        # Architecture §6: Event Bus — ChangeEvent queue Stage1→Stage2
        self._change_queue: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=20)
        # Architecture §4.3: broadcast_queue — Stage2→WebSocket server
        self._broadcast_queue: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=50)
        # Per-session raw frame queue (fed by consume_track, drained by Stage 1).
        # Owned here so frames never cross between concurrent sessions.
        self._raw_frame_queue = new_frame_queue()

        self._worker_thread: Optional[threading.Thread] = None
        self._stage1: Optional[Any] = None    # Stage1Pipeline (real mode)
        self._stage2: Optional[Any] = None    # Stage2Worker (real mode)

        self._repo = EventRepository(db_path=config.DB_PATH)
        self._repo.ensure_schema()

    # ------------------------------------------------------------------
    # Public lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        if self._worker_thread and self._worker_thread.is_alive():
            return

        # Explicit session lifecycle — architecture §10.1 / §13.
        self._repo.start_session(self.session_id)

        if config.MOCK_MODE:
            self._start_mock()
        else:
            self._start_real()

    def stop(self) -> None:
        """
        Signal stop and — in real mode — run the full Stage 3 pipeline
        (SessionCloser → optional enrichment → story generation).
        """
        with self._stop_lock:
            if self._has_stopped:
                return
            self._has_stopped = True

        self._stop.set()

        if config.MOCK_MODE:
            # Mock: just let the worker thread exit on next iteration.
            if self._worker_thread:
                self._worker_thread.join(timeout=3.0)
            return

        # Real mode: full teardown.
        if self._stage1:
            self._stage1.stop()

        if self._stage2 and self._worker_thread:
            self._run_stage3()

    def get_broadcast_queue(self) -> "queue.Queue[Dict[str, Any]]":
        """Return the broadcast queue consumed by captions_ws.py."""
        return self._broadcast_queue

    def get_raw_frame_queue(self) -> "queue.Queue":
        """Return this session's raw frame queue (fed by consume_track)."""
        return self._raw_frame_queue

    # ------------------------------------------------------------------
    # Mock mode
    # ------------------------------------------------------------------

    def _start_mock(self) -> None:
        self._worker_thread = threading.Thread(
            target=self._mock_stage2_worker,
            daemon=True,
            name=f"mock-s2-{self.session_id[:8]}",
        )
        self._worker_thread.start()

    def _mock_stage2_worker(self) -> None:
        """
        Mock Stage 2 worker — Architecture §7 (mock implementation).

        Emits CaptionEvent JSON every 2 seconds to simulate real GIT-base
        caption output. Each event is also persisted to SQLite using the
        lean objects format (redundancy fix #3) with image_path gated on
        ENABLE_ENRICHMENT (redundancy fix #1).
        """
        while not self._stop.is_set():
            event_id = str(uuid.uuid4())
            ts = _utc_iso()  # millisecond precision — distinct per event
            scene = random.choice(_MOCK_SCENES)
            track_id = random.randint(1, 99)

            ws_objects = [
                {
                    "track_id": track_id,
                    "label": scene["label"],
                    "action": scene["action"],
                    "confidence": scene["confidence"],
                }
            ]

            payload: Dict[str, Any] = {
                "type": "caption",
                "event_id": event_id,
                "timestamp": ts,
                "caption": scene["caption"],
                "objects": ws_objects,
            }

            # Put into broadcast queue; drop oldest message if full.
            try:
                self._broadcast_queue.put(payload, timeout=0.2)
            except queue.Full:
                try:
                    self._broadcast_queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self._broadcast_queue.put(payload, timeout=0.2)
                except queue.Full:
                    pass

            lean_objects = [
                {
                    "label": scene["label"],
                    "action": scene["action"],
                    "confidence": scene["confidence"],
                }
            ]
            image_path = (
                f"{config.FRAMES_DIR}/{event_id}.jpg" if config.ENABLE_ENRICHMENT else None
            )

            try:
                self._repo.save_scene_event(
                    session_id=self.session_id,
                    event_id=event_id,
                    timestamp=ts,
                    objects_json=lean_objects,
                    caption=scene["caption"],
                    caption_source="git-base",
                    image_path=image_path,
                    status="pending",
                )
            except Exception:
                pass

            time.sleep(2.0)

    # ------------------------------------------------------------------
    # Real mode
    # ------------------------------------------------------------------

    def _start_real(self) -> None:
        """Start Stage 1 + Stage 2 real pipeline threads."""
        from server.stage_1_frame_ingestion.stage1_pipeline import Stage1Pipeline
        from server.stage_2_live_captioning.stage2_worker import Stage2Worker
        from server.stage_2_live_captioning.git_captioner import GITCaptioner

        # Instantiate the shared model object — loading occurs asynchronously in background thread
        self._captioner = GITCaptioner(config.GIT_MODEL)
        
        # Asynchronously trigger model loading in background thread so HTTP signaling returns immediately
        threading.Thread(
            target=self._captioner.load,
            name=f"model-load-{self.session_id[:8]}",
            daemon=True,
        ).start()

        # Stage 2 starts first — it must be ready to consume before Stage 1 produces.
        self._stage2 = Stage2Worker(
            event_bus=self._change_queue,
            broadcast_queue=self._broadcast_queue,
            repo=self._repo,
            captioner=self._captioner,
        )
        self._stage2.start()
        self._worker_thread = self._stage2._thread  # for stop() join reference

        self._stage1 = Stage1Pipeline(
            session_id=self.session_id,
            event_bus=self._change_queue,
            raw_frame_queue=self._raw_frame_queue,
            broadcast_queue=self._broadcast_queue,
            captioner=self._captioner,
        )
        self._stage1.start()

    def _run_stage3(self) -> None:
        """
        Execute Stage 3 offline story generation pipeline.
        Architecture §10 — runs synchronously post-session.
        """
        from server.stage_3_offline_story.session_closer import SessionCloser
        from server.stage_3_offline_story.enricher import OfflineEnricher
        from server.stage_3_offline_story.event_fetcher import EventFetcher
        from server.stage_3_offline_story.compressor import EventCompressor
        from server.stage_3_offline_story.chunker import PayloadChunker
        from server.stage_3_offline_story.payload_builder import PayloadSchemaBuilder
        from server.stage_3_offline_story.llm_client import build_llm_client
        from server.stage_3_offline_story.llm_orchestrator import LLMOrchestrator
        from server.stage_3_offline_story.story_writer import StoryWriter

        # ── Session Closer ──────────────────────────────────────────────
        # Pass the worker's stop() so the closer drains the Event Bus first,
        # THEN stops Stage 2 — Stage 1 is already stopped (above), so no new
        # events are produced during the drain.
        closer = SessionCloser(
            repo=self._repo,
            change_queue=self._change_queue,
            worker_thread=self._worker_thread,
            stop_worker=self._stage2.stop if self._stage2 else None,
        )
        closer.close(self.session_id)

        # ── Optional Enrichment ─────────────────────────────────────────
        enricher = OfflineEnricher(self._repo)
        enricher.run(self.session_id)

        # ── Event Fetch → Compress → Chunk → Build Payload ───────────────
        events = EventFetcher(self._repo).fetch(self.session_id)
        if not events:
            return

        compressed = EventCompressor().compress(events)
        chunks = PayloadChunker().chunk(compressed)
        payload_chunks = PayloadSchemaBuilder().build(chunks)

        # ── LLM Story Generation ────────────────────────────────────────
        try:
            llm = build_llm_client()
            narrative = LLMOrchestrator(llm).generate(payload_chunks)
            StoryWriter(self._repo).write(self.session_id, narrative)
        except Exception as exc:
            import logging
            logging.getLogger(__name__).error(
                "SessionManager: Stage 3 story generation failed: %s", exc
            )
            # Surface the failure so the frontend stops polling and can show an
            # error instead of waiting forever for 'story_generated'.
            try:
                self._repo.set_session_status(self.session_id, "story_failed")
            except Exception:
                pass


class SessionManagerRegistry:
    """
    Singleton registry: session_id → SessionManager.
    Thread-safe via a single class-level lock (architecture §14).
    """

    _lock = threading.Lock()
    _sessions: Dict[str, SessionManager] = {}

    @classmethod
    def get_or_create(cls, session_id: str) -> SessionManager:
        # Create-and-register under the lock, but start() OUTSIDE the lock so a
        # slow start (DB I/O + thread spawn + model load) can't block registry
        # access for every other session.
        created = False
        with cls._lock:
            mgr = cls._sessions.get(session_id)
            if mgr is None:
                mgr = SessionManager(session_id=session_id)
                cls._sessions[session_id] = mgr
                created = True
        if created:
            mgr.start()
        return mgr
