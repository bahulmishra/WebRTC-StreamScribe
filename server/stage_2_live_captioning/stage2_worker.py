"""
server/stage_2_live_captioning/stage2_worker.py

Architecture §7 — Stage 2 Background Worker Thread.

Consumes ChangeEvent objects from the Event Bus, runs GIT-base inference,
deduplicates, broadcasts, and writes the canonical SceneEvent to the DB.

Never calls Stage 1 directly — only reads from the Event Bus (BOUNDARY 1).
Never calls Stage 3 directly — only writes to SQLite (BOUNDARY 2).
"""
from __future__ import annotations

import logging
import queue
import threading
from typing import Optional

from server.shared.env import config

from server.shared.models import ChangeEvent
from server.shared.storage.event_repository import EventRepository
from server.stage_2_live_captioning.git_captioner import GITCaptioner
from server.stage_2_live_captioning.sliding_window import SlidingWindowBuffer
from server.stage_2_live_captioning.dedup_filter import CaptionDedupFilter
from server.stage_2_live_captioning.broadcaster import CaptionBroadcaster
from server.stage_2_live_captioning.schema_formatter import SchemaFormatter

logger = logging.getLogger(__name__)


class Stage2Worker:
    """
    Architecture §7 — Stage 2 live captioning worker.

    Pipeline per event:
        Event Bus → GITCaptioner → SlidingWindowBuffer →
        CaptionDedupFilter → [CaptionBroadcaster, SchemaFormatter]

    Runs in a single dedicated background thread. GIT inference is the
    main latency source (~500–1000ms on CPU) — this is expected and
    acceptable given the 2–3s UX target.
    """

    def __init__(
        self,
        event_bus: "queue.Queue[ChangeEvent]",
        broadcast_queue: "queue.Queue",
        repo: EventRepository,
    ) -> None:
        """
        Args:
            event_bus:       threading.Queue(maxsize=20) — reads ChangeEvents.
            broadcast_queue: threading.Queue(maxsize=50) — pushes CaptionEvents.
            repo:            EventRepository — writes SceneEvents.
        """
        self._event_bus = event_bus
        self._repo = repo

        # Sub-module instances.
        self._captioner = GITCaptioner(model_name=config.GIT_MODEL)
        self._window = SlidingWindowBuffer()
        self._dedup = CaptionDedupFilter()
        self._broadcaster = CaptionBroadcaster(broadcast_queue)
        self._formatter = SchemaFormatter(repo)

        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start the Stage 2 background thread and preload GIT weights."""
        if self._thread and self._thread.is_alive():
            return

        self._stop.clear()
        self._window.clear()
        self._dedup.reset()

        # Model is now loaded inside _run() to avoid blocking the event loop

        self._thread = threading.Thread(
            target=self._run,
            name="stage2-worker",
            daemon=True,
        )
        self._thread.start()
        logger.info("Stage2Worker started.")

    def stop(self) -> None:
        """Signal the worker to stop and wait for it to finish."""
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5.0)  # allow up to one GIT inference to finish
        self._window.clear()
        logger.info("Stage2Worker stopped.")

    def join_until_empty(self) -> None:
        """
        Block until the Event Bus queue is empty.
        Called by SessionCloser before joining the thread.
        """
        self._event_bus.join()

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def _run(self) -> None:
        """Stage 2 event processing loop."""
        # Load model in the worker thread so the main asyncio event loop is not blocked
        try:
            self._captioner.load()
            # Warm up once so the FIRST real caption doesn't eat graph/CUDA init.
            self._captioner.warmup()
        except Exception as exc:
            logger.error("Stage2Worker failed to load GITCaptioner: %s", exc)
            self._stop.set()  # Prevent the loop from starting, let the thread exit cleanly.

        while not self._stop.is_set():
            # ── 1. Fetch ChangeEvent from Event Bus (blocking, 1s timeout) ──
            try:
                event: ChangeEvent = self._event_bus.get(timeout=1.0)
            except queue.Empty:
                continue

            try:
                self._process(event)
            except Exception as exc:
                logger.exception("Stage2Worker: unhandled error processing event_id=%s: %s",
                                 getattr(event, "event_id", "?"), exc)
            finally:
                # Allow SessionCloser's queue.join() to unblock.
                self._event_bus.task_done()

    def _process(self, event: ChangeEvent) -> None:
        """Process a single ChangeEvent through the full Stage 2 pipeline."""
        # ── 2a. Visual Embedding Extraction ───────────────────────────
        pixel_values, embedding = self._captioner.encode_image(event.frame)

        # ── 2b. Caption dedup filter (Semantic Gate) ──────────────────
        if not self._dedup.accept(embedding):
            return  # visually duplicate scene — skip text generation, nothing saved

        # ── 3. GIT-base inference ─────────────────────────────────────
        raw_caption = self._captioner.caption(event.frame, event.prefix, pixel_values)

        # ── 4. Push into sliding window ───────────────────────────────
        self._window.push(
            event_id=event.event_id,
            timestamp=event.timestamp,
            caption=raw_caption,
            embedding=embedding,
        )

        # ── 5a. Broadcast CaptionEvent to WebSocket clients ───────────
        self._broadcaster.emit(raw_caption, event)

        # ── 5b. Persist SceneEvent to SQLite ──────────────────────────
        self._formatter.format_and_save(raw_caption, event, self._window)

        logger.info(
            "Stage2Worker: processed event_id=%s caption=%r",
            event.event_id,
            raw_caption[:80],
        )
