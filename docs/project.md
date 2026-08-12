# Smart Scene Captioning System — Project Truth Document
### Blueprint 2.5 · Hybrid Local + Cloud Pipeline

> This file is the **absolute source of truth** for the entire pipeline.  
> All inputs, outputs, schemas, DB layout, config values, and per-module logic are defined here.  
> When code and this file disagree, **fix the code**.
>
> **Blueprint reference:** `arch_doc_text.txt` (plain-text extraction of `Architecture_Document.docx` — both contain identical content).  
> **Storage optimisation layer:** `storage_redundancy_analysis.md` — 5 approved fixes that supersede the original blueprint's DB schema (§12 of the blueprint is outdated; §4 of this document is the truth).

---

## Table of Contents
1. [System Overview](#1-system-overview)
2. [Technology Stack](#2-technology-stack)
3. [All Data Schemas](#3-all-data-schemas)
4. [Database Schema](#4-database-schema)
5. [Configuration Reference](#5-configuration-reference)
6. [Stage 1 — Frame Ingestion & Scene Trigger](#6-stage-1)
7. [Stage 2 — Live Captioning](#7-stage-2)
8. [Stage 3 — Offline Story Generation](#8-stage-3)
9. [Network Layer](#9-network-layer)
10. [SessionManager State Machine](#10-sessionmanager)
11. [Privacy Model](#11-privacy-model)
12. [Implementation Status](#12-implementation-status)

---

## 1. System Overview

A real-time, privacy-preserving pipeline that:
1. Watches a webcam or screen-share feed via WebRTC
2. Detects meaningful scene changes (YOLO + ByteTrack)
3. Generates a short caption for every change (GIT-base, locally)
4. After the session, produces a rich timestamped narrative (cloud LLM, text-only)

**Design principles:**
- **Stage decoupling** — stages communicate only via queues or DB, never by direct call
- **Single data contract** — every captioning module writes to `SceneEvent` schema
- **One DB access point** — all reads/writes go through `EventRepository`
- **Config as truth** — all thresholds/flags live in `env.py` / `.env`
- **Privacy by architecture** — raw frames never leave the server; cloud LLM receives text only

---

## 2. Technology Stack

| Concern | Library / Service |
|---|---|
| Video transport | WebRTC · aiortc · PyAV |
| Signaling | FastAPI · HTTPS POST |
| Caption return | FastAPI WebSocket |
| Object detection | YOLOv8-nano (ultralytics) + ByteTrack |
| Live captioning | microsoft/git-base (HuggingFace Transformers) |
| Optional enrichment | Florence-2 or BLIP-2 |
| Persistent storage | SQLite · WAL mode |
| Web server | FastAPI + Uvicorn |
| Cloud LLM | Gemini 1.5 Flash / GPT-4o-mini |
| Image processing | OpenCV (cv2) |
| Concurrency | Python threading + queue.Queue |

---

## 3. All Data Schemas

### 3.1 DetectedObject
Produced by `YOLODetector`. Ground-truth detection for one object in one frame.
```python
@dataclass
class DetectedObject:
    track_id:   int         # ByteTrack persistent ID
    label:      str         # YOLO class name e.g. "dog", "person"
    bbox:       dict        # {"x": int, "y": int, "w": int, "h": int}  top-left origin
    confidence: float       # YOLO confidence score 0.0–1.0
```

### 3.2 ObjectChange
Produced by `SceneChangeDetector`. One confirmed scene change event.
```python
@dataclass
class ObjectChange:
    track_id:   int
    label:      str
    action:     Literal["appeared", "disappeared", "changed"]
    bbox:       dict        # {"x": int, "y": int, "w": int, "h": int}
    confidence: float
```

### 3.3 ChangeEvent  ← crosses Boundary 1 (Event Bus)
Produced by `ChangeEventBuilder`. Payload that Stage 1 pushes to the Event Bus.
```python
@dataclass
class ChangeEvent:
    event_id:   str         # uuid4 string
    session_id: str
    timestamp:  float       # Unix epoch (time of YOLO trigger, not GIT completion)
    frame:      np.ndarray  # clean BGR copy — NO overlays, NO bounding boxes
    changes:    List[ObjectChange]
    prefix:     str         # text prefix for GIT e.g. "A dog" / "The person"
```

### 3.4 CaptionEvent  ← broadcast over WebSocket
Produced by `CaptionBroadcaster`. Sent to all connected browser clients.
```json
{
  "type":      "caption",
  "event_id":  "<uuid>",
  "timestamp": "<ISO8601>",
  "caption":   "<str>",
  "objects": [
    {"track_id": 12, "label": "dog", "action": "appeared", "confidence": 0.91}
  ]
}
```
> `caption_source` is a **DB-only field**. It is never included in the WebSocket payload.

### 3.5 SceneEvent  ← stored in SQLite (cold memory)
Produced by `SchemaFormatter`. Canonical record for one confirmed scene change.
```python
@dataclass
class SceneEvent:
    event_id:       str                             # UUID, primary key
    session_id:     str                             # FK to sessions table
    timestamp:      str                             # ISO8601 of YOLO trigger
    duration_s:     Optional[float]                 # None until SessionCloser runs
    objects:        List[dict]                      # LEAN: [{label, action, confidence}]
                                                    # track_id and bbox stripped
    caption:        str                             # GIT-base initially; overwritten by enricher
    caption_source: Literal["git-base","florence-2","blip-2"]
    image_path:     Optional[str]                   # NULL when ENABLE_ENRICHMENT=False
    status:         Literal["pending","enriched"]   # "finalized" does NOT exist
```

### 3.6 SlidingWindowSlot  ← hot memory only (never persisted)
One slot in the Stage 2 sliding window buffer.
```python
{
    "event_id":  str,
    "timestamp": float,
    "caption":   str,
    "track_ids": Set[int]
}
```

---

## 4. Database Schema

> Applied after all 5 redundancy fixes from `storage_redundancy_analysis.md`.  
> The Architecture Document §12 shows the **pre-fix** schema (outdated).  
> **This section is the truth.**

```sql
-- ─────────────────────────────────────────────────
-- sessions
-- ─────────────────────────────────────────────────
CREATE TABLE sessions (
    session_id          TEXT PRIMARY KEY,
    started_at          TEXT NOT NULL,          -- ISO8601
    ended_at            TEXT,                   -- NULL while active
    status              TEXT NOT NULL DEFAULT 'active',
    -- 'active' | 'ended' | 'story_generated'
    narrative           TEXT,                   -- NULL until story_generated
    key_moments_json    TEXT,                   -- NULL until story_generated
    story_generated_at  TEXT                    -- NULL until story_generated
);

-- ─────────────────────────────────────────────────
-- scene_events
-- ─────────────────────────────────────────────────
CREATE TABLE scene_events (
    event_id        TEXT PRIMARY KEY,
    session_id      TEXT NOT NULL REFERENCES sessions(session_id),
    timestamp       TEXT NOT NULL,              -- ISO8601 of YOLO trigger
    duration_s      REAL,                       -- NULL until SessionCloser computes it
    objects_json    TEXT NOT NULL,
    -- LEAN format: [{"label","action","confidence"}]
    -- track_id and bbox are NOT stored here (redundancy fix #3)
    caption         TEXT NOT NULL,              -- best available caption
    caption_source  TEXT NOT NULL DEFAULT 'git-base',
    -- 'git-base' | 'florence-2' | 'blip-2'
    -- caption_detail REMOVED (redundancy fix #2)
    image_path      TEXT,
    -- NULL when ENABLE_ENRICHMENT=False (redundancy fix #1)
    status          TEXT NOT NULL DEFAULT 'pending'
    -- 'pending' | 'enriched'
    -- 'finalized' REMOVED (redundancy fix #5)
);

CREATE INDEX idx_scene_events_session_ts
    ON scene_events (session_id, timestamp);

-- ─────────────────────────────────────────────────
-- event_detections  (only populated when ENABLE_ENRICHMENT=True)
-- ─────────────────────────────────────────────────
CREATE TABLE event_detections (
    event_id         TEXT PRIMARY KEY REFERENCES scene_events(event_id),
    session_id       TEXT NOT NULL,
    detections_json  TEXT NOT NULL
    -- FULL format: [{"track_id","label","action","bbox":{x,y,w,h},"confidence"}]
);

-- session_summaries table REMOVED (redundancy fix #4)
-- narrative fields now live as nullable columns on sessions
```

---

## 5. Configuration Reference

All values live in `.env` and are loaded into `EnvConfig` via `server/shared/env.py`.

| Key | Type | Default | Architecture §15 | Purpose |
|---|---|---|---|---|
| `APP_ENV` | str | `development` | — | Environment tag |
| `SERVER_BASE_URL` | str | `http://localhost:8000` | — | Frontend → server URL |
| `DB_PATH` | str | **required** | — | SQLite file path |
| `FRAMES_DIR` | str | **required** | — | JPEG save directory |
| `TARGET_FPS` | int | `10` | §5.1 | Frame decimation rate |
| `YOLO_WEIGHTS` | str | **required** | §5.3 | YOLOv8 weights path |
| `YOLO_CONF_THRESHOLD` | float | `0.4` | §5.3 | YOLO min confidence |
| `MOVEMENT_RATIO` | float | `0.5` | §5.4 | Fraction of bbox diagonal for move detection |
| `DEBOUNCE_FRAMES` | int | `3` | §5.4 | Consecutive frames to confirm event |
| `MISSING_FRAMES_TO_REMOVE` | int | `5` | §5.4 | Missing frames to confirm 'left' |
| `HOT_WINDOW_SIZE` | int | `10` | §8 | Sliding window caption history size |
| `MERGE_WINDOW_S` | float | `5.0` | §10.4 | Event compression window (seconds) |
| `MAX_EVENTS_PER_CHUNK` | int | `80` | §10.5 | Max events per LLM chunk |
| `ENABLE_ENRICHMENT` | bool | `False` | §10.2 | Toggle Florence-2/BLIP-2 stage |
| `ENRICHMENT_MODEL` | str | `florence-2` | §10.2 | `florence-2` or `blip-2` |
| `MOCK_MODE` | bool | `True` | — | Run without real WebRTC/GPU |
| `WEBSOCKET_CAPTIONS_PATH` | str | `/captions` | — | WS endpoint path |
| `WEBRTC_STUN_SERVER` | str | `stun:stun.l.google.com:19302` | — | STUN server URI |
| `CLOUD_LLM_PROVIDER` | str | **required** | — | `gemini` or `openai` |
| `CLOUD_LLM_MODEL` | str | **required** | — | e.g. `gemini-1.5-flash` |
| `GEMINI_API_KEY` | str | `""` | — | Gemini API key |
| `OPENAI_API_KEY` | str | `""` | — | OpenAI API key |
| `FASTAPI_HOST` | str | **required** | — | Uvicorn bind host |
| `FASTAPI_PORT` | int | **required** | — | Uvicorn bind port |

---

## 6. Stage 1 — Frame Ingestion & Scene Trigger

**Runs on:** background thread (YOLO + change detection)  
**Starts when:** `MOCK_MODE=False` and WebRTC track connects  
**Boundary in:** `raw_frame_queue` (threading.Queue, frames from aiortc decoder)  
**Boundary out:** Event Bus (threading.Queue, ChangeEvent objects → Stage 2)

```
WebRTC Track (aiortc)
       │  async consume_track()
       ▼
raw_frame_queue  [threading.Queue, maxsize=5]
       │  Stage 1 thread
       ▼
YOLODetector.detect(frame) → List[DetectedObject]
       │
       ▼
SceneChangeDetector.process(detections, frame_id) → List[ObjectChange]
       │  (may be empty — no change this frame)
       ▼
DedupGate.filter(changes) → List[ObjectChange] | None
       │  (None = drop; identical trigger already sent)
       ▼
TextPrefixBuilder.build(changes) → str
       │
       ▼
ChangeEventBuilder.build(frame, changes, prefix, session_id) → ChangeEvent
       │
       ▼
Event Bus  [threading.Queue, maxsize=20]  ← BOUNDARY 1
```

### 6.1 RTP Frame Decoder (`webcam_capture.py`)
- **Input:** aiortc VideoStreamTrack (RTP packets)
- **Output:** BGR numpy arrays → `raw_frame_queue` (threading.Queue, maxsize=5)
- **Drop policy:** `put_nowait` — drops incoming frame when queue full (favours freshness)
- **Frame rate:** decimated to `TARGET_FPS` (default 10) by dropping between intervals

### 6.2 Frame Queue
- Type: `threading.Queue(maxsize=5)`
- Holds ~0.5s of frames at 10 FPS before drop occurs
- Consumed by Stage 1 background thread via blocking `get(timeout=1.0)`

### 6.3 YOLO Detector (`yolo_detector.py`)
- **Model:** YOLOv8-nano (`yolov8n.pt`) + ByteTrack (`persist=True`)
- **Input:** `np.ndarray` BGR frame
- **Output:** `List[DetectedObject]`
- **Config:** `YOLO_CONF_THRESHOLD=0.4`
- ByteTrack assigns persistent `track_id` across frames via Kalman filter + IoU matching
- Returns empty list on inference failure (never crashes Stage 1 thread)

### 6.4 Scene Change Detector (`change_detector.py`)
- **Input:** `List[DetectedObject]` + `frame_id: int`
- **Output:** `List[ObjectChange]` (may be empty)
- **State:** `_track_state: Dict[int, dict]`, `_missing_counts: Dict[int, int]`

**Appeared rule:**
1. New `track_id` → add to `_track_state` with `appear_frames=1`
2. Each subsequent frame: increment `appear_frames`
3. When `appear_frames == DEBOUNCE_FRAMES` → emit `ObjectChange(action="appeared")`

**Moved rule:**
1. Track already confirmed appeared
2. Compute displacement: `sqrt((cx_new−cx_old)² + (cy_new−cy_old)²)`
3. Compute threshold: `MOVEMENT_RATIO × sqrt(prev_w² + prev_h²)`
4. If `displacement > threshold` → increment `move_frames`
5. When `move_frames == DEBOUNCE_FRAMES` → emit `ObjectChange(action="changed")`
6. Reset `move_frames` and update stored bbox on emit

**Left rule:**
1. `track_id` absent from current detections → increment `_missing_counts[track_id]`
2. When `missing_count == MISSING_FRAMES_TO_REMOVE` → emit `ObjectChange(action="disappeared")`
3. When `missing_count == MISSING_FRAMES_TO_REMOVE + DEBOUNCE_FRAMES` → garbage collect track

### 6.5 Dedup Gate (`dedup_gate.py`)
- **Input:** `List[ObjectChange]`
- **Output:** `List[ObjectChange]` or `None` (dropped)
- **State:** `_last_track_ids: Set[int]`
- **Rule:** if `{c.track_id for c in changes} ⊆ _last_track_ids` AND no new track_ids → DROP
- Updates `_last_track_ids` on every accepted event

### 6.6 Text Prefix Builder (`prefix_builder.py`)
- **Input:** `List[ObjectChange]`
- **Output:** `str` prefix for GIT text injection
- **Rules:**

| Condition | Output |
|---|---|
| 1 appeared | `"A {label}"` |
| 2 appeared | `"A {label1} and a {label2}"` |
| 1 moved | `"The {label}"` |
| 2 moved | `"The {label1} and the {label2}"` |
| 1 left | `"The {label} just left"` |
| 2 left | `"The {label1} and the {label2} just left"` |
| mixed | Appeared takes priority over moved; all left appended |

### 6.7 ChangeEvent Builder (`event_builder.py`)
- **Input:** `frame: np.ndarray`, `changes: List[ObjectChange]`, `prefix: str`, `session_id: str`
- **Output:** `ChangeEvent` pushed onto Event Bus
- **Critical:** calls `frame.copy()` — no overlays, no bounding boxes on the frame

### 6.8 Event Bus  ← BOUNDARY 1
- Type: `threading.Queue(maxsize=20)`
- At maxsize=20 with 1 event/2s: ~40s buffer before Stage 1 blocks
- Producer: Stage 1 `ChangeEventBuilder`
- Consumer: Stage 2 `GITCaptioner` background worker

---

## 7. Stage 2 — Live Captioning

**Runs on:** single background worker thread  
**Starts when:** SessionManager.start()  
**Boundary in:** Event Bus (ChangeEvent from Stage 1)  
**Boundary out:** broadcast_queue (CaptionEvent → WebSocket) + SQLite (SceneEvent)

```
Event Bus  [threading.Queue]
       │  Stage 2 worker thread (blocking get)
       ▼
GITCaptioner.caption(change_event) → raw_caption: str
       │  ~500–1000ms on CPU
       ▼
SlidingWindowBuffer.push(event_id, ts, raw_caption, track_ids)
       │
       ▼
CaptionDedupFilter.accept(raw_caption, track_ids) → bool
       │
    [accepted]──────────────────────────────────────────┐
       │                                                 │
       ▼                                                 ▼
CaptionBroadcaster                             SchemaFormatter
.emit(caption, change_event)               .format_and_save(caption, change_event, window)
       │                                                 │
       ▼                                                 ▼
broadcast_queue                              EventRepository.save_scene_event()
[threading.Queue → WS]                       SQLite scene_events row (status='pending')
```

### 7.1 GIT-base Captioner (`git_captioner.py`)
- **Model:** `microsoft/git-base` (HuggingFace)
- **Input:** `ChangeEvent` (uses `.frame` as PIL Image + `.prefix` as text)
- **Output:** `raw_caption: str`
- **Prefix injection:** `processor(images=pil, text=prefix, return_tensors='pt')` → `model.generate(pixel_values, input_ids=...)`
- **Latency:** ~500–1000ms CPU — runs off the main thread
- **Max tokens:** 40 new tokens per caption

### 7.2 Sliding Window Buffer (`sliding_window.py`)
- **Type:** `collections.deque(maxlen=HOT_WINDOW_SIZE)`  — in-process RAM only
- **Each slot:** `{event_id, timestamp, caption, track_ids: Set[int]}`
- **Uses:** (1) dedup check, (2) dwell time estimation, (3) recent history for SchemaFormatter
- **Never** persisted to disk; cleared on session end

### 7.3 Caption Dedup Filter (`dedup_filter.py`)
- **Input:** `raw_caption: str`, `current_track_ids: Set[int]`
- **Output:** `bool` (True = accepted, False = drop)
- **State:** `_last_caption: str`, `_last_track_ids: Set[int]`
- **Rule:** DROP if `raw_caption == _last_caption` AND `current_track_ids ⊆ _last_track_ids`
- Subset condition: identical caption string still passes if a **new** object entered the scene

### 7.4 Caption Broadcaster (`broadcaster.py`)
- **Input:** accepted `caption: str` + originating `ChangeEvent`
- **Output:** `CaptionEvent` dict on `broadcast_queue`
- **Schema emitted:** `{type, event_id, timestamp(ISO8601), caption, objects[{track_id,label,action,confidence}]}`
- Never touches the database — pure notification component

### 7.5 Schema Formatter (`schema_formatter.py`)
- **Input:** accepted `caption: str` + `ChangeEvent` + `SlidingWindowBuffer` context
- **Output:** `SceneEvent` written to SQLite via `EventRepository.save_scene_event()`
- **JPEG save:** `cv2.imwrite(f"{FRAMES_DIR}/{event_id}.jpg", frame)` ONLY when `ENABLE_ENRICHMENT=True`
- **image_path:** `f"{FRAMES_DIR}/{event_id}.jpg"` if enrichment enabled, else `None`
- **objects_json:** LEAN format only — `[{label, action, confidence}]`, no `track_id`, no `bbox`
- **caption_source:** always `"git-base"` at this stage
- **status:** always `"pending"` at this stage
- **Dwell time:** estimated from SlidingWindow (delta from first appearance of track_ids to now)

---

## 8. Stage 3 — Offline Story Generation

**Runs after:** session ends (triggered by `SessionManager.stop()`)  
**Boundary in:** SQLite (all `scene_events` for the session)  
**Boundary out:** SQLite (`sessions.narrative` + `sessions.status = 'story_generated'`)  
**Constraint:** only plain text ever leaves the server

```
SessionManager.stop()
       │
       ▼
SessionCloser.close(session_id)
  → drain change_queue, join Stage 2 thread
  → repo.end_session()
  → compute duration_s for all events
  → repo.update_duration_s()
       │
       ▼ [if ENABLE_ENRICHMENT=True]
OfflineEnricher.run(session_id)
  → get_pending_events() WHERE status='pending'
  → load JPEG from image_path
  → Florence-2 / BLIP-2 inference
  → repo.update_caption(event_id, caption, source='florence-2', status='enriched')
       │
       ▼
EventFetcher.fetch(session_id) → List[SceneEvent]
  → repo.get_all_events() ORDER BY timestamp
       │
       ▼
EventCompressor.compress(events) → List[EventRecord]
  → merge consecutive events sharing track_ids within MERGE_WINDOW_S (5.0s)
  → keep earliest timestamp, latest caption, union of actions
       │
       ▼
PayloadChunker.chunk(events) → List[List[EventRecord]]
  → split into chunks of ≤ MAX_EVENTS_PER_CHUNK (80) events
       │
       ▼
PayloadSchemaBuilder.build(chunks) → List[List[dict]]
  → serialize each event to LLM-facing dict
  → STRIP: event_id, image_path, caption_source, status
  → KEEP:  timestamp, duration_s, objects[{label,action,confidence}], caption
       │
       ▼
LLMOrchestrator.generate(chunks) → final_narrative: str
  Single chunk: one MAP call
  Multi chunk:  N parallel MAP calls → one REDUCE call
  Retry: exponential backoff, max_retries=3, base_delay=2s
  Privacy: text only — no images, no image paths
       │
       ▼
StoryWriter.write(session_id, narrative)
  → repo.save_summary(session_id, narrative, key_moments=[])
  → sessions.status = 'story_generated'  ← TERMINAL STATE
```

### 8.1 Session Closer (`session_closer.py`)
- Sets stop flag → signals Stage 1 + Stage 2 to stop
- `change_queue.join()` → waits until all ChangeEvents processed
- Joins captioner thread
- `repo.end_session(session_id)` → sets `sessions.status='ended'`
- Computes `duration_s[i] = timestamp[i+1] − timestamp[i]` (last = `ended_at − last_ts`)
- `repo.update_duration_s(session_id, {event_id: float})`

### 8.2 Offline Enricher (`enricher.py`) [OPTIONAL]
- Skipped entirely when `ENABLE_ENRICHMENT=False`
- Reads pending events: `repo.get_pending_events(session_id)`
- Loads JPEG: `cv2.imread(event["image_path"])`
- Runs Florence-2 or BLIP-2 with YOLO `objects_json` as grounding context
- Writes: `repo.update_caption(event_id, rich_caption, source="florence-2", status="enriched")`
- Idempotent: `WHERE status='pending'` — safe to re-run

### 8.3 Event Fetcher (`event_fetcher.py`)
- `repo.get_all_events(session_id)` — returns ALL rows regardless of status
- Result has best available caption in `.caption` field

### 8.4 Event Compressor (`compressor.py`)
- Merge window: `MERGE_WINDOW_S = 5.0` seconds
- Rule: consecutive events sharing any `track_id`, timestamps within window → merge
- Merged record: earliest timestamp, latest caption, union of object actions

### 8.5 Payload Chunker (`chunker.py`)
- Split into chunks of ≤ `MAX_EVENTS_PER_CHUNK` (80) events
- ~80 tokens/event → 80 events ≈ 6,400 tokens — within Gemini 1.5 Flash / GPT-4o-mini context

### 8.6 Payload Schema Builder (`payload_builder.py`)
- Strips: `event_id`, `image_path`, `caption_source`, `status`
- Keeps: `timestamp`, `duration_s`, `objects [{label,action,confidence}]`, `caption`

### 8.7 LLM Orchestrator (`llm_orchestrator.py`)
- **Single chunk:** one MAP call → narrative paragraph
- **Multi chunk:** N parallel MAP calls (ThreadPoolExecutor) → one REDUCE call
- **MAP prompt:** "Chronological JSON scene events. Ground truth = objects. Descriptive = captions. Write one coherent paragraph. Don't invent details."
- **REDUCE prompt:** "Ordered segment summaries. Combine into single flowing narrative. Preserve chronological order. Remove redundant transitions."
- **Retry:** exponential backoff, `max_retries=3`, `base_delay=2.0s`

### 8.8 Story Writer (`story_writer.py`)
- `repo.save_summary(session_id, narrative, key_moments=[])`
- `sessions.status = 'story_generated'` ← pipeline terminal state

---

## 9. Network Layer

### 9.1 `POST /signaling/offer`
- **Input:** `{session_id, sdp, type, ice_candidates}`
- **Output:** `{session_id, sdp, type, ice_candidates}`
- **Mock:** returns placeholder SDP; starts mock Stage 2 worker
- **Real:** aiortc PeerConnection, track callbacks feed Stage 1 FrameQueue

### 9.2 `WS /captions`
- **Subscribe message (first):** `{"session_id": "<uuid>"}`
- **Stream messages:** CaptionEvent JSON (see §3.4)
- **Error message:** `{"type": "error", "message": "..."}`
- **Implementation:** `run_in_executor(None, broadcast_queue.get)` — non-blocking on event loop

---

## 10. SessionManager State Machine

```
IDLE
  │ start()
  ▼
CAPTURING  ← Stage 1 + Stage 2 running
  │ stop()
  ▼
ENRICHING  (only if ENABLE_ENRICHMENT=True)
  │ enrichment complete
  ▼
GENERATING_STORY  ← LLM Orchestrator running
  │ story written
  ▼
COMPLETE  ← sessions.status = 'story_generated'
```

**Thread ownership:**

| Thread | Owner | Lifetime |
|---|---|---|
| Stage 1 pipeline thread | SessionManager | Entire session |
| Stage 2 captioner thread | SessionManager | Entire session |
| WS broadcast thread | FastAPI event loop | Per WS connection |
| Stage 3 (blocking) | SessionManager | Post-session |

---

## 11. Privacy Model

| Data | Where it goes | Privacy |
|---|---|---|
| Raw video frames | Server RAM only | Never written to disk, never to network |
| Trigger frame JPEGs | Local disk only (`frames/`) | Only when `ENABLE_ENRICHMENT=True`; never sent to cloud |
| GIT captions (text) | SQLite → Cloud LLM | Text only; `image_path` stripped before cloud call |
| YOLO object labels | SQLite → Cloud LLM | Class names only (e.g. "dog"); no biometrics |
| Session narrative | SQLite only | Generated by cloud from text; stored locally |

---

## 12. Implementation Status

> **Status key:** ✅ Built & wired · 🔧 Scaffold/partial · ⬜ Not started  
> **"Blueprint-aligned"** = implementation matches `arch_doc_text.txt` + redundancy fixes.  
> **"Divergence"** = deliberate deviation noted inline.

### Root Scaffolding

| Item | Status | Notes |
|---|---|---|
| `/server` and `/frontend` folder structure | ✅ Built | Matches blueprint directory layout |
| `.gitignore` | ✅ Built | Covers venv, node_modules, secrets |
| `.env` | ✅ Built | All env vars present; loaded by `env.py` |
| `server/requirements.txt` | ✅ Built | FastAPI, aiortc, ultralytics, transformers, etc. |

### Server — Shared Infrastructure

| File | Status | Notes |
|---|---|---|
| `server/main.py` | ✅ Built | FastAPI app entry-point; lifespan wired; routes registered |
| `server/shared/env.py` | ✅ Built | `EnvConfig` dataclass; all §15 config keys; `MOCK_MODE` added (not in blueprint — intentional dev convenience flag) |
| `server/shared/models.py` | ✅ Built | `ObjectChange`, `ChangeEvent` (with `prefix`), `DetectedObject` |
| `server/shared/storage/event_repository.py` | ✅ Built | All 5 redundancy fixes applied; `_schema_ensured` guard; WAL mode; lean `objects_json`; `event_detections` table; narrative on `sessions` |
| `server/app/lifespan.py` | ✅ Built | Calls `ensure_schema()` at startup |
| `server/app/api.py` | ✅ Built | `POST /signaling/offer`; mock path returns placeholder SDP; real path wires aiortc |
| `server/app/captions_ws.py` | ✅ Built | `WS /captions`; `run_in_executor` for non-blocking queue read; `get_or_create` session registry |
| `server/app/session_manager.py` | ✅ Built | `SessionManager` + `SessionManagerRegistry` present; Real Stage 1/2/3 pipeline wired; mock mode support |

### Server — Stage 1 (Frame Ingestion & Scene Trigger)

| File | Status | Notes |
|---|---|---|
| `server/stage_1_frame_ingestion/webcam_capture.py` | ✅ Built | `consume_track()` coroutine; `raw_frame_queue`; non-blocking put; MediaStreamError handling |
| `server/stage_1_frame_ingestion/yolo_detector.py` | ✅ Built | YOLOv8-nano + ByteTrack |
| `server/stage_1_frame_ingestion/change_detector.py` | ✅ Built | appeared/moved/left + debounce logic |
| `server/stage_1_frame_ingestion/dedup_gate.py` | ✅ Built | subset dedup rule |
| `server/stage_1_frame_ingestion/prefix_builder.py` | ✅ Built | GIT prefix rules |
| `server/stage_1_frame_ingestion/event_builder.py` | ✅ Built | ChangeEvent assembly |
| `server/stage_1_frame_ingestion/stage1_pipeline.py` | ✅ Built | full Stage 1 orchestration thread |

### Server — Stage 2 (Live Captioning)

| File | Status | Notes |
|---|---|---|
| `server/stage_2_live_captioning/sliding_window.py` | ✅ Built | deque-based hot memory; stores visual embeddings |
| `server/stage_2_live_captioning/git_captioner.py` | ✅ Built | GIT-base + prefix injection; extracts visual embeddings |
| `server/stage_2_live_captioning/dedup_filter.py` | ✅ Built | semantic dedup filter using cosine similarity |
| `server/stage_2_live_captioning/broadcaster.py` | ✅ Built | CaptionEvent → broadcast_queue |
| `server/stage_2_live_captioning/schema_formatter.py` | ✅ Built | SceneEvent write + JPEG gating |
| `server/stage_2_live_captioning/stage2_worker.py` | ✅ Built | full Stage 2 background thread |

### Server — Stage 3 (Offline Story Generation)

| File | Status | Notes |
|---|---|---|
| `server/stage_3_offline_story/session_closer.py` | ✅ Built | queue drain + duration_s |
| `server/stage_3_offline_story/event_fetcher.py` | ✅ Built | reads all events |
| `server/stage_3_offline_story/compressor.py` | ✅ Built | 5s merge window |
| `server/stage_3_offline_story/chunker.py` | ✅ Built | ≤80 events/chunk |
| `server/stage_3_offline_story/payload_builder.py` | ✅ Built | strips internal fields |
| `server/stage_3_offline_story/llm_client.py` | ✅ Built | Gemini + OpenAI wrappers |
| `server/stage_3_offline_story/llm_orchestrator.py` | ✅ Built | MAP+REDUCE + retry |
| `server/stage_3_offline_story/story_writer.py` | ✅ Built | terminal DB write |
| `server/stage_3_offline_story/enricher.py` | ✅ Built | optional Florence-2/BLIP-2 |

### Frontend — TypeScript/React (Vite)

| File | Status | Notes |
|---|---|---|
| `frontend/src/App.tsx` | ✅ Built | Full UI wired; webcam/screen capture; WebRTC signaling; CaptionOverlay; session start/stop/new controls |
| `frontend/stage_4_app_shell/types.ts` | ✅ Built | `SceneEvent`, `LeanObject`, `AppStatus` TypeScript types |
| `frontend/stage_1_capture/WebcamSource.ts` | ✅ Built | `getUserMedia`; camera enumeration; stop() |
| `frontend/stage_1_capture/ScreenSource.ts` | ✅ Built | `getDisplayMedia`; onEnded callback for browser stop-sharing button |
| `frontend/stage_1_capture/SourceSelector.tsx` | ✅ Built | Webcam / Screen toggle button group; disabled while session active |
| `frontend/stage_2_webrtc_signaling/peerConnection.ts` | ✅ Built | RTCPeerConnection; H.264 preference (SDP rewrite); ICE gathering with 5s timeout |
| `frontend/stage_2_webrtc_signaling/signalingClient.ts` | ✅ Built | `POST /signaling/offer`; apply SDP answer; add ICE candidates |
| `frontend/stage_3_caption_ui/CaptionOverlay.tsx` | ✅ Built | Caption overlay component; CSS opacity fade; reconnect badge |
| `frontend/stage_3_caption_ui/useCaptionWebSocket.ts` | ✅ Built | WebSocket hook; subscribe on open; auto-reconnect; userStopped guard |

---

### Phase 6 — Verification & Hardening

| Item | Status | Notes |
|---|---|---|
| `README.md` | ✅ Built | Quick-start, architecture overview, directory structure, config reference, privacy |
| `server/tests/test_event_repository.py` | ✅ Built | Schema, session lifecycle, SceneEvent CRUD, lean objects, 5 redundancy fixes |
| `server/tests/test_change_detector.py` | ✅ Built | appeared/moved/disappeared, debounce, GC, reset |
| `server/tests/test_caption_dedup.py` | ✅ Built | semantic dedup using cosine similarity |
| `server/tests/test_compressor.py` | ✅ Built | 5s merge window, field stripping (PayloadSchemaBuilder) |
| Server smoke test (live captions → browser) | ✅ Built | Executed with live Uvicorn backend + WebSocket listener |
| Frontend smoke test (npm run dev) | ✅ Built | Verified Vite App shell with live caption overlay and controls |
| Integration test (real webcam → pipeline) | ✅ Built | WebRTC + YOLOv8 + GIT-base-vatex pipeline operating end-to-end |

### Divergences Table

| # | What | Blueprint says | Actual implementation | Reason |
|---|---|---|---|---|
| D1 | Config module | `config.py` (plain module) | `env.py` with `EnvConfig` dataclass + `.env` file | Cleaner separation of env loading from config definition |
| D2 | `MOCK_MODE` flag | Not in blueprint | Added to `env.py` and `session_manager.py` | Allows server to run without GPU/WebRTC for frontend dev |
| D3 | `session_summaries` table | Separate table per blueprint §12 | Collapsed into nullable columns on `sessions` per redundancy fix #4 | Eliminates redundant join |
| D4 | `caption_detail` column | Present in blueprint §12 | Removed per redundancy fix #2 | Fully derivable from `caption_source` |
| D5 | `finalized` status | Present in blueprint §11 | Removed per redundancy fix #5 | Never written by any module |
| D6 | `objects_json` content | Full payload with `track_id`+`bbox` | Lean format only; full in `event_detections` when enrichment on | Redundancy fix #3 |
| D7 | `image_path` always set | Blueprint implies unconditional | `NULL` when `ENABLE_ENRICHMENT=False` | Redundancy fix #1 |
| D8 | Stage 2 Deduplication | YOLO track_id subset rule | GIT visual embeddings (Cosine Similarity) | Solves tracking inaccuracies and limits redundant text generation |
| D9 | Caption Prefix Injection | Force YOLO text strings into `input_ids` | Pure Visual Captioning on video keyframes | Eliminates prompt poisoning and false object hallucinations |
| D10 | LLM Summary Failure Path | Set `story_failed` on LLM error | Local Chronological Fallback Summarizer | Ensures session story is generated even when cloud LLM key is unauthenticated |

