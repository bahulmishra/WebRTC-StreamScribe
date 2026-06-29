from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


def _utc_iso(ts: Optional[float] = None) -> str:
    """ISO8601 UTC timestamp with millisecond precision.

    Millisecond precision is required so two events captured within the same
    wall-clock second receive distinct timestamps — otherwise duration_s
    computation collapses to 0.0 and chronological ordering is undefined.
    """
    t = time.time() if ts is None else ts
    base = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t))
    millis = int((t - int(t)) * 1000)
    return f"{base}.{millis:03d}Z"


class EventRepository:
    """
    Single SQLite access point.
    Applies approved redundancy fixes:
    - caption_detail removed
    - event_detections table optional for enrichment
    - image_path nullable (NULL when ENABLE_ENRICHMENT=false)
    - finalized removed (scene_events.status only: pending|enriched)
    - session_summaries collapsed into sessions columns (narrative/key_moments/story_generated_at)
    """

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or os.getenv("DB_PATH", "server/session_data.sqlite")
        # Ensure parent dirs exist
        os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)

        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        # The single connection is shared across threads (Stage 2 worker writes
        # while SessionCloser/Stage 3 reads). check_same_thread=False only
        # silences Python's guard; it does NOT make sqlite3 thread-safe, so a
        # re-entrant lock serializes every execute()+commit() pair.
        self._lock = threading.RLock()
        # Guard flag — ensure_schema() executes DDL exactly once per connection.
        self._schema_ensured: bool = False

    def ensure_schema(self) -> None:
        """Create all tables and indexes if they do not exist.

        Called once at server startup (via lifespan) and guarded by
        _schema_ensured so it is never re-executed on every DB write.
        """
        if self._schema_ensured:
            return
        with self._lock:
            if self._schema_ensured:
                return
            self._ensure_schema_locked()

    def _ensure_schema_locked(self) -> None:
        cur = self.conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL;")
        cur.execute("PRAGMA foreign_keys=ON;")

        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id          TEXT PRIMARY KEY,
                started_at          TEXT NOT NULL,
                ended_at            TEXT,
                status              TEXT NOT NULL DEFAULT 'active',
                narrative           TEXT,
                key_moments_json    TEXT,
                story_generated_at  TEXT
            );
            """
        )

        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS scene_events (
                event_id        TEXT PRIMARY KEY,
                session_id      TEXT NOT NULL REFERENCES sessions(session_id),
                timestamp       TEXT NOT NULL,
                duration_s      REAL,
                objects_json    TEXT NOT NULL,
                caption         TEXT NOT NULL,
                caption_source  TEXT NOT NULL DEFAULT 'git-base',
                image_path      TEXT,
                status          TEXT NOT NULL DEFAULT 'pending'
            );
            """
        )

        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_scene_events_session_ts
            ON scene_events (session_id, timestamp);
            """
        )

        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS event_detections (
                event_id         TEXT PRIMARY KEY REFERENCES scene_events(event_id),
                session_id       TEXT NOT NULL,
                detections_json  TEXT NOT NULL
            );
            """
        )

        self.conn.commit()
        self._schema_ensured = True

    def start_session(self, session_id: str) -> None:
        self.ensure_schema()  # no-op after first call
        with self._lock:
            self.conn.execute(
                """
                INSERT OR IGNORE INTO sessions (session_id, started_at, status)
                VALUES (?, ?, 'active')
                """,
                (session_id, _utc_iso()),
            )
            self.conn.commit()

    def end_session(self, session_id: str) -> None:
        self.ensure_schema()
        with self._lock:
            self.conn.execute(
                """
                UPDATE sessions
                SET ended_at = ?, status = 'ended'
                WHERE session_id = ?
                """,
                (_utc_iso(), session_id),
            )
            self.conn.commit()

    def save_scene_event(
        self,
        *,
        session_id: str,
        event_id: str,
        timestamp: str,
        objects_json: List[Dict[str, Any]],
        caption: str,
        caption_source: str,
        image_path: Optional[str],
        status: str = "pending",
        duration_s: Optional[float] = None,
    ) -> None:
        # ensure_schema() is a no-op after first call — safe to leave here
        # but we do NOT call start_session() on every write: session lifecycle
        # is managed explicitly by SessionManager.start() → repo.start_session().
        self.ensure_schema()
        with self._lock:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO scene_events
                (event_id, session_id, timestamp, duration_s, objects_json, caption, caption_source, image_path, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    session_id,
                    timestamp,
                    duration_s,
                    json.dumps(objects_json),
                    caption,
                    caption_source,
                    image_path,
                    status,
                ),
            )
            self.conn.commit()

    def get_all_events(self, session_id: str) -> List[Dict[str, Any]]:
        self.ensure_schema()  # no-op after first call
        # rowid tie-break gives a deterministic order for events that share a
        # timestamp (insertion order) so the chronological array is stable.
        with self._lock:
            rows = self.conn.execute(
                """
                SELECT event_id, session_id, timestamp, duration_s, objects_json, caption, caption_source, image_path, status
                FROM scene_events
                WHERE session_id = ?
                ORDER BY timestamp ASC, rowid ASC
                """,
                (session_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_pending_events(self, session_id: str) -> List[Dict[str, Any]]:
        self.ensure_schema()  # no-op after first call
        with self._lock:
            rows = self.conn.execute(
                """
                SELECT event_id, session_id, timestamp, duration_s, objects_json, caption, caption_source, image_path, status
                FROM scene_events
                WHERE session_id = ? AND status = 'pending'
                ORDER BY timestamp ASC, rowid ASC
                """,
                (session_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def update_caption(
        self,
        *,
        event_id: str,
        caption: str,
        source: str,
        status: str = "enriched",
    ) -> None:
        self.ensure_schema()  # no-op after first call
        with self._lock:
            self.conn.execute(
                """
                UPDATE scene_events
                SET caption = ?, caption_source = ?, status = ?
                WHERE event_id = ?
                """,
                (caption, source, status, event_id),
            )
            self.conn.commit()

    def save_detections(
        self, *, event_id: str, session_id: str, detections_json: List[Dict[str, Any]]
    ) -> None:
        self.ensure_schema()  # no-op after first call
        with self._lock:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO event_detections (event_id, session_id, detections_json)
                VALUES (?, ?, ?)
                """,
                (event_id, session_id, json.dumps(detections_json)),
            )
            self.conn.commit()

    def update_duration_s(self, session_id: str, duration_s_by_event_id: Dict[str, float]) -> None:
        self.ensure_schema()  # no-op after first call
        # All updates committed atomically under one lock so a concurrent
        # commit can't flush a partial set.
        with self._lock:
            for event_id, ds in duration_s_by_event_id.items():
                self.conn.execute(
                    "UPDATE scene_events SET duration_s = ? WHERE event_id = ? AND session_id = ?",
                    (ds, event_id, session_id),
                )
            self.conn.commit()

    def save_summary(
        self, *, session_id: str, narrative: str, key_moments: List[Any]
    ) -> None:
        self.ensure_schema()  # no-op after first call
        with self._lock:
            self.conn.execute(
                """
                UPDATE sessions
                SET narrative = ?,
                    key_moments_json = ?,
                    story_generated_at = ?,
                    status = 'story_generated'
                WHERE session_id = ?
                """,
                (narrative, json.dumps(key_moments), _utc_iso(), session_id),
            )
            self.conn.commit()

    def set_session_status(self, session_id: str, status: str) -> None:
        """Update only the lifecycle status (e.g. 'story_failed')."""
        self.ensure_schema()  # no-op after first call
        with self._lock:
            self.conn.execute(
                "UPDATE sessions SET status = ? WHERE session_id = ?",
                (status, session_id),
            )
            self.conn.commit()

    def get_session_summary(self, session_id: str) -> Optional[Dict[str, Any]]:
        self.ensure_schema()
        with self._lock:
            row = self.conn.execute(
                """
                SELECT status, narrative, key_moments_json, story_generated_at
                FROM sessions
                WHERE session_id = ?
                """,
                (session_id,)
            ).fetchone()
        if not row:
            return None
        return dict(row)

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass
