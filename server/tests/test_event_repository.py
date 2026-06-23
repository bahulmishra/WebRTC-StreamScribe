"""
server/tests/test_event_repository.py

Unit tests for EventRepository — Architecture §4 (Database Schema).

Tests cover:
  - Schema creation (WAL mode, all tables)
  - Session lifecycle (start → end → story_generated)
  - SceneEvent CRUD (lean objects_json, nullable image_path)
  - update_duration_s
  - save_detections (event_detections table)
  - save_summary (terminal state)

No network, no GPU — sqlite3 in-memory via a temp file.
"""
import json
import os
import tempfile
import time
import unittest

from server.shared.storage.event_repository import EventRepository


def _make_repo() -> tuple[EventRepository, str]:
    """Create a temp-file repository and return (repo, path)."""
    fd, path = tempfile.mkstemp(suffix=".sqlite")
    os.close(fd)
    repo = EventRepository(db_path=path)
    repo.ensure_schema()
    return repo, path


class TestSchemaCreation(unittest.TestCase):
    def setUp(self):
        self.repo, self.path = _make_repo()

    def tearDown(self):
        self.repo.close()
        os.unlink(self.path)

    def test_wal_mode(self):
        row = self.repo.conn.execute("PRAGMA journal_mode;").fetchone()
        self.assertEqual(row[0], "wal")

    def test_sessions_table_exists(self):
        row = self.repo.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='sessions';"
        ).fetchone()
        self.assertIsNotNone(row)

    def test_scene_events_table_exists(self):
        row = self.repo.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='scene_events';"
        ).fetchone()
        self.assertIsNotNone(row)

    def test_event_detections_table_exists(self):
        row = self.repo.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='event_detections';"
        ).fetchone()
        self.assertIsNotNone(row)

    def test_caption_detail_column_absent(self):
        """Redundancy fix #2 — caption_detail must not exist."""
        cols = [
            row[1]
            for row in self.repo.conn.execute(
                "PRAGMA table_info(scene_events);"
            ).fetchall()
        ]
        self.assertNotIn("caption_detail", cols)

    def test_finalized_status_absent(self):
        """Redundancy fix #5 — 'finalized' status is not a valid column value
        (no DB constraint, but we verify no column named 'finalized' exists)."""
        cols = [
            row[1]
            for row in self.repo.conn.execute(
                "PRAGMA table_info(scene_events);"
            ).fetchall()
        ]
        self.assertNotIn("finalized", cols)


class TestSessionLifecycle(unittest.TestCase):
    def setUp(self):
        self.repo, self.path = _make_repo()
        self.sid = "test-session-001"

    def tearDown(self):
        self.repo.close()
        os.unlink(self.path)

    def test_start_session_creates_row(self):
        self.repo.start_session(self.sid)
        row = self.repo.conn.execute(
            "SELECT status FROM sessions WHERE session_id=?", (self.sid,)
        ).fetchone()
        self.assertIsNotNone(row)
        self.assertEqual(row["status"], "active")

    def test_start_session_idempotent(self):
        """INSERT OR IGNORE — calling twice must not raise."""
        self.repo.start_session(self.sid)
        self.repo.start_session(self.sid)  # should not fail

    def test_end_session(self):
        self.repo.start_session(self.sid)
        self.repo.end_session(self.sid)
        row = self.repo.conn.execute(
            "SELECT status, ended_at FROM sessions WHERE session_id=?", (self.sid,)
        ).fetchone()
        self.assertEqual(row["status"], "ended")
        self.assertIsNotNone(row["ended_at"])

    def test_save_summary_sets_story_generated(self):
        self.repo.start_session(self.sid)
        self.repo.save_summary(
            session_id=self.sid,
            narrative="Test narrative.",
            key_moments=[{"ts": "now", "caption": "a dog appeared"}],
        )
        row = self.repo.conn.execute(
            "SELECT status, narrative FROM sessions WHERE session_id=?", (self.sid,)
        ).fetchone()
        self.assertEqual(row["status"], "story_generated")
        self.assertEqual(row["narrative"], "Test narrative.")


class TestSceneEventCRUD(unittest.TestCase):
    def setUp(self):
        self.repo, self.path = _make_repo()
        self.sid = "test-session-002"
        self.repo.start_session(self.sid)

    def tearDown(self):
        self.repo.close()
        os.unlink(self.path)

    def _save_event(self, event_id="evt-001", image_path=None):
        lean_objects = [
            {"label": "dog", "action": "appeared", "confidence": 0.91}
        ]
        self.repo.save_scene_event(
            session_id=self.sid,
            event_id=event_id,
            timestamp="2024-01-01T00:00:00Z",
            objects_json=lean_objects,
            caption="A dog appeared.",
            caption_source="git-base",
            image_path=image_path,
            status="pending",
        )

    def test_save_and_get_event(self):
        self._save_event()
        events = self.repo.get_all_events(self.sid)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["caption"], "A dog appeared.")

    def test_lean_objects_json(self):
        """Redundancy fix #3 — track_id and bbox should NOT be stored here."""
        self._save_event()
        events = self.repo.get_all_events(self.sid)
        objects = json.loads(events[0]["objects_json"])
        self.assertEqual(objects[0]["label"], "dog")
        # Lean format: track_id must not be present
        self.assertNotIn("track_id", objects[0])
        self.assertNotIn("bbox", objects[0])

    def test_image_path_nullable(self):
        """Redundancy fix #1 — image_path should be NULL when not enriching."""
        self._save_event(image_path=None)
        events = self.repo.get_all_events(self.sid)
        self.assertIsNone(events[0]["image_path"])

    def test_get_pending_events(self):
        self._save_event("evt-a")
        self._save_event("evt-b")
        pending = self.repo.get_pending_events(self.sid)
        self.assertEqual(len(pending), 2)

    def test_update_caption(self):
        self._save_event()
        self.repo.update_caption(
            event_id="evt-001",
            caption="A dog appeared by the door.",
            source="florence-2",
            status="enriched",
        )
        events = self.repo.get_all_events(self.sid)
        self.assertEqual(events[0]["caption"], "A dog appeared by the door.")
        self.assertEqual(events[0]["caption_source"], "florence-2")
        self.assertEqual(events[0]["status"], "enriched")

    def test_update_duration_s(self):
        self._save_event()
        self.repo.update_duration_s(self.sid, {"evt-001": 3.14})
        events = self.repo.get_all_events(self.sid)
        self.assertAlmostEqual(events[0]["duration_s"], 3.14, places=2)

    def test_save_detections(self):
        self._save_event()
        full_objects = [
            {"track_id": 5, "label": "dog", "action": "appeared",
             "bbox": {"x": 10, "y": 20, "w": 50, "h": 60}, "confidence": 0.91}
        ]
        self.repo.save_detections(
            event_id="evt-001",
            session_id=self.sid,
            detections_json=full_objects,
        )
        row = self.repo.conn.execute(
            "SELECT detections_json FROM event_detections WHERE event_id=?",
            ("evt-001",),
        ).fetchone()
        self.assertIsNotNone(row)
        det = json.loads(row["detections_json"])
        self.assertEqual(det[0]["track_id"], 5)


if __name__ == "__main__":
    unittest.main()
