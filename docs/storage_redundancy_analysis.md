# Cold Storage Redundancy Analysis
### Smart Scene Captioning System — Blueprint 2.5

---

## Overview

This document identifies five concrete redundancies in the cold storage design (SQLite schema + disk storage) of the Smart Scene Captioning System. Each redundancy is described with the root cause, the exact columns or files affected, the downstream impact, and the recommended fix with corrected schema.

---

## Redundancy 1 — `image_path` and JPEG Files Written Unconditionally

### What is happening

`image_path` (the path to the saved trigger frame JPEG) is written into every `scene_events` row and the JPEG itself is saved to `frames/{event_id}.jpg` by `SchemaFormatter` in Stage 2, regardless of whether `ENABLE_ENRICHMENT` is `True` or `False`.

### Why it is redundant

`image_path` has exactly one consumer in the entire pipeline: `OfflineEnricher` in Stage 3, which reads the JPEG to run Florence-2 or BLIP-2. When enrichment is disabled:

- `PayloadSchemaBuilder` explicitly strips `image_path` before building the LLM payload
- `LLMOrchestrator` never reads it
- `StoryWriter` never reads it
- The JPEG file sits on disk indefinitely consuming storage with no reader

Every JPEG saved when enrichment is off is wasted I/O and wasted disk. In a long session with hundreds of events, this adds up to hundreds of images that serve no purpose.

### Columns / files affected

| Affected | Location |
|---|---|
| `image_path TEXT NOT NULL` | `scene_events` table |
| `frames/{event_id}.jpg` | local disk |

### Fix

Gate both the JPEG save and the `image_path` write inside `SchemaFormatter` on the `ENABLE_ENRICHMENT` flag. When enrichment is disabled, `image_path` is stored as `NULL` and no file is written.

```python
# SchemaFormatter — corrected logic
image_path = None
if config.ENABLE_ENRICHMENT:
    image_path = f"frames/{event.event_id}.jpg"
    cv2.imwrite(image_path, frame)
```

```sql
-- Corrected column definition
image_path  TEXT  -- NULL when ENABLE_ENRICHMENT = False
```

---

## Redundancy 2 — `caption_detail` Duplicates Information Already in `caption_source`

### What is happening

Two columns track caption provenance on every `scene_events` row:

- `caption_source`: `'git-base'` | `'florence-2'` | `'blip-2'`
- `caption_detail`: `'basic'` | `'rich'`

### Why it is redundant

`caption_detail` is fully derivable from `caption_source`:

| `caption_source` | `caption_detail` |
|---|---|
| `git-base` | always `basic` |
| `florence-2` | always `rich` |
| `blip-2` | always `rich` |

There is no combination in the pipeline where `caption_source = 'git-base'` and `caption_detail = 'rich'`, or where `caption_source = 'florence-2'` and `caption_detail = 'basic'`. The mapping is deterministic and one-to-one. Storing both columns means every row carries a byte that encodes zero additional information beyond what `caption_source` already encodes.

### Columns affected

| Affected | Location |
|---|---|
| `caption_detail TEXT NOT NULL DEFAULT 'basic'` | `scene_events` table |

### Fix

Drop `caption_detail` entirely. Any query that previously filtered on `caption_detail = 'rich'` is rewritten to filter on `caption_source != 'git-base'`.

```sql
-- Before (redundant)
SELECT * FROM scene_events
WHERE caption_detail = 'rich';

-- After (equivalent, no extra column)
SELECT * FROM scene_events
WHERE caption_source IN ('florence-2', 'blip-2');
```

If provenance detail is important for ablation experiments, `caption_source` alone is sufficient — it encodes both the model identity and the quality tier.

---

## Redundancy 3 — `objects_json` Stores `track_id` and `bbox` That Are Never Used Post-Session

### What is happening

`objects_json` in `scene_events` stores the full `ObjectChange` payload per event:

```json
[
  {
    "track_id": 12,
    "label": "dog",
    "action": "appeared",
    "bbox": { "x": 120, "y": 80, "w": 200, "h": 180 },
    "confidence": 0.91
  }
]
```

### Why it is redundant

`track_id` and `bbox` are consumed in exactly one place each:

- `track_id` is used by `CaptionDedupFilter` — but this check happens in Stage 2's Hot Memory (in-process, before the DB write). By the time `SchemaFormatter` writes to the DB, the dedup check is already complete.
- `bbox` is used by `OfflineEnricher` to optionally ground Florence-2/BLIP-2's attention — but only when `ENABLE_ENRICHMENT=True`.

After the session ends, `PayloadSchemaBuilder` explicitly strips both `track_id` and `bbox` before sending to the LLM. They are stored permanently in every row but contribute nothing to the narrative pipeline.

In a session with 200 events, storing full bbox coordinates on every row adds ~2–3 KB of JSON per row that is never read again.

### Columns affected

| Affected | Location |
|---|---|
| `track_id` field inside `objects_json` | `scene_events` table |
| `bbox` field inside `objects_json` | `scene_events` table |

### Fix

Store only the LLM-facing subset in the main `scene_events` table. When `ENABLE_ENRICHMENT=True`, store the full detection payload in a separate `event_detections` table that only `OfflineEnricher` reads.

```sql
-- Lean objects_json stored in scene_events (always)
-- [{"label":"dog","action":"appeared","confidence":0.91}]

-- Full detections stored separately (only when ENABLE_ENRICHMENT=True)
CREATE TABLE IF NOT EXISTS event_detections (
    event_id    TEXT PRIMARY KEY REFERENCES scene_events(event_id),
    session_id  TEXT NOT NULL,
    detections_json TEXT NOT NULL
    -- [{"track_id":12,"label":"dog","action":"appeared",
    --   "bbox":{"x":120,"y":80,"w":200,"h":180},"confidence":0.91}]
);
```

```python
# SchemaFormatter — corrected objects serialization
lean_objects = [
    {"label": c.label, "action": c.action, "confidence": c.confidence}
    for c in event.changes
]

full_objects = [asdict(c) for c in event.changes]  # includes track_id + bbox

scene_event = SceneEvent(
    ...
    objects=lean_objects,  # only lean version in main table
    ...
)
repo.save_event(scene_event)

if config.ENABLE_ENRICHMENT:
    repo.save_detections(event.event_id, event.session_id, full_objects)
```

---

## Redundancy 4 — `session_summaries` Is a Redundant One-to-One Table

### What is happening

The current schema has two tables that are always in a strict one-to-one relationship:

```sql
CREATE TABLE sessions (
    session_id  TEXT PRIMARY KEY,
    started_at  TEXT NOT NULL,
    ended_at    TEXT,
    status      TEXT NOT NULL DEFAULT 'active'
);

CREATE TABLE session_summaries (
    session_id       TEXT PRIMARY KEY REFERENCES sessions(session_id),
    narrative        TEXT NOT NULL,
    key_moments_json TEXT,
    generated_at     TEXT NOT NULL
);
```

### Why it is redundant

A separate table for a one-to-one relationship adds a join with zero normalisation benefit. Normalisation splits tables to eliminate repeating groups or many-to-one relationships — neither applies here. One session always has at most one narrative. `session_summaries.generated_at` is also redundant because `sessions.status = 'story_generated'` already encodes that the narrative exists, and `sessions.ended_at` already provides a temporal anchor for the session.

Every query that reads the narrative must now join two tables where a nullable column on `sessions` would suffice.

### Tables affected

| Affected | Location |
|---|---|
| Entire `session_summaries` table | SQLite schema |
| `StoryWriter` — calls `repo.save_summary()` which does a two-table write | Stage 3 |
| Any read query — must `JOIN sessions ON session_summaries.session_id` | All narrative reads |

### Fix

Collapse `session_summaries` into `sessions` as nullable columns. The relationship is structurally enforced by the schema rather than assumed by convention.

```sql
-- Corrected: single sessions table
CREATE TABLE sessions (
    session_id          TEXT PRIMARY KEY,
    started_at          TEXT NOT NULL,
    ended_at            TEXT,
    status              TEXT NOT NULL DEFAULT 'active',
    -- active | ended | story_generated
    narrative           TEXT,           -- NULL until story generated
    key_moments_json    TEXT,           -- NULL until story generated
    story_generated_at  TEXT            -- NULL until story generated
);
```

```python
# EventRepository — corrected save_summary
def save_summary(self, session_id: str, narrative: str,
                 key_moments: list) -> None:
    self.conn.execute(
        """UPDATE sessions
           SET narrative = ?,
               key_moments_json = ?,
               story_generated_at = ?,
               status = 'story_generated'
           WHERE session_id = ?""",
        (narrative, json.dumps(key_moments),
         to_iso(time.time()), session_id)
    )
    self.conn.commit()

# EventRepository — corrected get_summary
def get_summary(self, session_id: str) -> Optional[dict]:
    row = self.conn.execute(
        "SELECT narrative, key_moments_json, story_generated_at "
        "FROM sessions WHERE session_id = ?",
        (session_id,)
    ).fetchone()
    return dict(row) if row and row["narrative"] else None
```

This eliminates one table, one join, one `INSERT`, and one implicit foreign key constraint — with no loss of information.

---

## Redundancy 5 — `finalized` Status Value Is Never Written

### What is happening

The `status` column on `scene_events` is defined with three allowed values:

```sql
status TEXT NOT NULL DEFAULT 'pending'
-- 'pending' | 'enriched' | 'finalized'
```

### Why it is redundant

Tracing every write path in the pipeline:

| Module | Writes status |
|---|---|
| `SchemaFormatter` | `'pending'` |
| `OfflineEnricher` | `'enriched'` |
| `StoryWriter` | Updates `sessions.status` only — never touches `scene_events.status` |
| `SessionCloser` | Updates `sessions.status` only — never touches `scene_events.status` |

`'finalized'` is never written by any module. It is dead schema. Its presence in the codebase implies a transition that does not exist, which is misleading to any developer reading the schema for the first time.

The terminal state of the pipeline is already represented on `sessions.status = 'story_generated'`. There is no need to propagate a terminal status down to every individual event row.

### Columns affected

| Affected | Location |
|---|---|
| `'finalized'` enum value in `scene_events.status` | `scene_events` table |
| `Literal["pending", "enriched", "finalized"]` type hint | `SceneEvent` dataclass |

### Fix

Remove `'finalized'` from the allowed values. `scene_events.status` tracks captioning provenance only: `'pending'` (GIT caption, enrichment not yet run) or `'enriched'` (Florence-2/BLIP-2 caption written). Pipeline terminal state lives exclusively on `sessions.status`.

```python
# Corrected SceneEvent dataclass
@dataclass
class SceneEvent:
    ...
    status: Literal["pending", "enriched"]
    # 'pending'  = written by SchemaFormatter (GIT-base caption)
    # 'enriched' = overwritten by OfflineEnricher (Florence-2/BLIP-2)
    # Terminal pipeline state lives on sessions.status, not here
```

```sql
-- Documentation comment on scene_events.status
status TEXT NOT NULL DEFAULT 'pending'
-- 'pending'  = GIT-base caption, enrichment not yet run
-- 'enriched' = Florence-2 / BLIP-2 caption written
-- NOTE: pipeline terminal state is on sessions.status = 'story_generated'
```

---

## Consolidated Fix — Corrected Schema

Applying all five fixes produces the following clean schema:

```sql
CREATE TABLE sessions (
    session_id          TEXT PRIMARY KEY,
    started_at          TEXT NOT NULL,
    ended_at            TEXT,
    status              TEXT NOT NULL DEFAULT 'active',
    -- active | ended | story_generated
    narrative           TEXT,           -- NULL until story_generated
    key_moments_json    TEXT,           -- NULL until story_generated
    story_generated_at  TEXT            -- NULL until story_generated
);

CREATE TABLE scene_events (
    event_id        TEXT PRIMARY KEY,
    session_id      TEXT NOT NULL REFERENCES sessions(session_id),
    timestamp       TEXT NOT NULL,
    duration_s      REAL,
    objects_json    TEXT NOT NULL,
    -- lean format: [{"label","action","confidence"}]
    -- track_id and bbox moved to event_detections (enrichment only)
    caption         TEXT NOT NULL,
    caption_source  TEXT NOT NULL DEFAULT 'git-base',
    -- 'git-base' | 'florence-2' | 'blip-2'
    -- caption_detail removed: derivable from caption_source
    image_path      TEXT,
    -- NULL when ENABLE_ENRICHMENT = False
    status          TEXT NOT NULL DEFAULT 'pending'
    -- 'pending' | 'enriched'
    -- 'finalized' removed: terminal state on sessions.status
);

CREATE INDEX idx_scene_events_session_ts
    ON scene_events (session_id, timestamp);

CREATE TABLE event_detections (
    -- Only populated when ENABLE_ENRICHMENT = True
    -- Stores full ObjectChange payload for OfflineEnricher grounding
    event_id         TEXT PRIMARY KEY REFERENCES scene_events(event_id),
    session_id       TEXT NOT NULL,
    detections_json  TEXT NOT NULL
    -- full format: [{"track_id","label","action","bbox":{"x","y","w","h"},"confidence"}]
);
```

---

## Summary Table

| # | Redundancy | Columns / Files | Root Cause | Fix |
|---|---|---|---|---|
| 1 | JPEG + `image_path` written when enrichment off | `image_path` column + `frames/` dir | Unconditional write regardless of feature flag | Gate on `ENABLE_ENRICHMENT` |
| 2 | `caption_detail` duplicates `caption_source` | `caption_detail` column | Deterministic mapping between the two fields | Drop `caption_detail` |
| 3 | `track_id` + `bbox` in `objects_json` unused post-session | `objects_json` full payload | LLM payload strips them; dedup uses hot memory | Lean main table; full payload in `event_detections` only if enrichment on |
| 4 | `session_summaries` is a redundant one-to-one table | Entire `session_summaries` table | One-to-one split adds join with no normalisation benefit | Collapse into nullable columns on `sessions` |
| 5 | `finalized` status never written | `scene_events.status` enum | Planned transition that was never implemented | Remove `finalized`; terminal state lives on `sessions.status` |
