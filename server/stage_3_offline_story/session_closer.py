"""
server/stage_3_offline_story/session_closer.py

Architecture §10.1 — Session Closer.

Cleanly terminates the live pipeline and prepares the database for Stage 3
post-session processing. Must run before EventFetcher.

Ordered shutdown:
  1. Set stop_flag → signals Stage 1 + Stage 2 to stop accepting work.
  2. change_queue.join() → drain all pending ChangeEvents from Stage 2.
  3. Join Stage 2 worker thread.
  4. repo.end_session() → sessions.status = 'ended'.
  5. Compute duration_s per event.
  6. repo.update_duration_s() → persists timings.
  7. Emit 'ended' signal (for SessionManager state machine).
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Dict, List

from server.shared.storage.event_repository import EventRepository

logger = logging.getLogger(__name__)


class SessionCloser:
    """
    Architecture §10.1 — orchestrates clean session shutdown.
    """

    # Max seconds to wait for Stage 2 to finish processing queued events.
    _DRAIN_TIMEOUT_S: float = 20.0

    def __init__(
        self,
        repo: EventRepository,
        change_queue: "queue.Queue",
        worker_thread: threading.Thread,
        stop_worker=None,
    ) -> None:
        """
        Args:
            repo:           EventRepository instance.
            change_queue:   The Event Bus queue (Stage 1 → Stage 2).
            worker_thread:  Stage 2 worker thread reference.
            stop_worker:    Optional callable that signals the Stage 2 worker to
                            stop and joins its thread. Called AFTER the queue is
                            drained so no in-flight events are lost.
        """
        self._repo = repo
        self._change_queue = change_queue
        self._worker_thread = worker_thread
        self._stop_worker = stop_worker

    def close(self, session_id: str) -> None:
        """
        Execute the full session shutdown sequence.

        Args:
            session_id: Active session to close.
        """
        logger.info("SessionCloser: closing session %s", session_id)

        # ── 2. Drain Event Bus with a bounded wait ─────────────────────
        # Stage 1 is already stopped, so no new events arrive. We wait (with a
        # deadline) for the still-running worker to process what's queued. We do
        # NOT use the un-timeout-able Queue.join() — if the worker had already
        # died with items pending, join() would block forever.
        worker_alive = bool(self._worker_thread and self._worker_thread.is_alive())
        if worker_alive:
            deadline = time.monotonic() + self._DRAIN_TIMEOUT_S
            while time.monotonic() < deadline:
                if self._change_queue.unfinished_tasks == 0:
                    break
                if not self._worker_thread.is_alive():
                    break  # worker died mid-drain — stop waiting, drain manually below
                time.sleep(0.05)
            else:
                logger.warning("SessionCloser: drain timed out after %.0fs.", self._DRAIN_TIMEOUT_S)

        # ── 3. Signal Stage 2 to stop and join its thread ─────────────
        if self._stop_worker:
            try:
                self._stop_worker()  # sets stop flag + joins worker thread
            except Exception as exc:
                logger.error("SessionCloser: stop_worker error: %s", exc)
        elif self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=15.0)
            if self._worker_thread.is_alive():
                logger.warning("SessionCloser: Stage 2 thread did not exit cleanly.")

        # ── 3b. Drain any leftover items so unfinished_tasks reaches 0 ──
        # (Only safe now that the worker is stopped — no concurrent consumer.)
        while not self._change_queue.empty():
            try:
                self._change_queue.get_nowait()
                self._change_queue.task_done()
            except queue.Empty:
                break
        logger.info("SessionCloser: Event Bus drained.")

        # ── 4. Mark session as ended in DB ─────────────────────────────
        try:
            self._repo.end_session(session_id)
            logger.info("SessionCloser: session %s marked ended.", session_id)
        except Exception as exc:
            logger.error("SessionCloser: end_session error: %s", exc)

        # ── 5–6. Compute and persist duration_s ────────────────────────
        try:
            self._compute_and_save_durations(session_id)
        except Exception as exc:
            logger.error("SessionCloser: duration computation error: %s", exc)

        logger.info("SessionCloser: session %s fully closed.", session_id)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _compute_and_save_durations(self, session_id: str) -> None:
        """
        duration_s[i] = timestamp[i+1] - timestamp[i]  for all events except last.
        duration_s[N] = session.ended_at - timestamp[N]

        Architecture §10.1 step 5.
        """
        events: List[Dict] = self._repo.get_all_events(session_id)
        if not events:
            return

        # Parse ISO8601 timestamps.
        def parse_ts(iso: str) -> float:
            import datetime
            return datetime.datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp()

        timestamps = [parse_ts(e["timestamp"]) for e in events]
        event_ids = [e["event_id"] for e in events]

        # Get session ended_at from DB.
        ended_at_ts = time.time()   # fallback to now if DB read fails
        try:
            from server.shared.storage.event_repository import _utc_iso
            row = self._repo.conn.execute(
                "SELECT ended_at FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            if row and row["ended_at"]:
                ended_at_ts = parse_ts(row["ended_at"])
        except Exception:
            pass

        duration_map: Dict[str, float] = {}
        for i, eid in enumerate(event_ids):
            if i < len(timestamps) - 1:
                duration_map[eid] = timestamps[i + 1] - timestamps[i]
            else:
                duration_map[eid] = ended_at_ts - timestamps[i]

        self._repo.update_duration_s(session_id, duration_map)
        logger.info(
            "SessionCloser: duration_s computed for %d events.", len(duration_map)
        )
