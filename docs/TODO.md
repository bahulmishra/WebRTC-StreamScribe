# TODO — Smart Scene Captioning System (Blueprint 2.5)

> **Status key:** `[x]` Done · `[ ]` Not started  
> Source of truth for build state: `project.md §12`

---

## ⚡ LLM Session-Start Context Prompt

You are a Senior Software Engineer working on the Smart Scene Captioning System.
I am giving you four context files. Read them in this order before doing anything:

  1. arch_doc_text.txt      — Full original blueprint (pipeline logic, module specs, data flow)
  2. storage_redundancy_analysis.md — 5 approved DB schema changes that OVERRIDE the blueprint
  3. project.md             — Source of truth for schemas, config, stage logic, and build status
  4. TODO.md                — Phase-by-phase task checklist showing exactly what is done vs. pending

Rules you must follow:
  1. Use arch_doc_text.txt for all pipeline logic, module responsibilities, and data flow.
  2. For the database schema, use project.md §4 as truth — NOT the blueprint §12 (it is outdated).
  3. project.md §12 (Implementation Status) is accurate. Files marked ⬜ Not started do NOT exist
     on disk — do not assume they do or reference them as if they are available.
  4. Build the next phase in the order shown in TODO.md. Do not skip phases.
  5. The Divergences table in project.md §12 lists intentional deviations from the blueprint.
     Do NOT revert these back to the original blueprint behaviour.
  6. Config comes from server/shared/env.py (EnvConfig dataclass + .env file), NOT config.py.
  7. At the end of our session, when I say "update docs", rewrite TODO.md and project.md §12
     to reflect everything we built or changed during this session.
---

## Phase 0 — Root Scaffolding

- [x] Create `/frontend` and `/server` folder structure
- [x] Create root `.gitignore` (covers venv, node_modules, secrets, `*.sqlite`, `frames/`)
- [x] Create `.env` with all required environment variables (see `project.md §5`)
- [x] Create `server/requirements.txt`

---

## Phase 1 — Shared Infrastructure & API Shell

- [x] `server/shared/env.py` — `EnvConfig` dataclass; loads `.env`; all §15 config keys + `MOCK_MODE`
- [x] `server/shared/models.py` — `DetectedObject`, `ObjectChange`, `ChangeEvent` dataclasses
- [x] `server/shared/storage/event_repository.py` — All 5 redundancy fixes applied; WAL mode; lean objects; `event_detections` table; narrative on `sessions`
- [x] `server/app/lifespan.py` — Calls `ensure_schema()` at startup
- [x] `server/app/api.py` — `POST /signaling/offer` (mock + real paths)
- [x] `server/app/captions_ws.py` — `WS /captions`; `run_in_executor`; session registry
- [x] `server/app/session_manager.py` — `SessionManager` + `SessionManagerRegistry`; **mock Stage 2 worker** (random captions every 2s); DB writes with lean objects
- [x] `server/main.py` — FastAPI app; lifespan; routes registered

---

## Phase 2 — Stage 1: Frame Ingestion & Scene Trigger

- [x] `server/stage_1_frame_ingestion/webcam_capture.py` — `consume_track()`; `raw_frame_queue`; non-blocking put; MediaStreamError handling
- [x] `server/stage_1_frame_ingestion/yolo_detector.py` — YOLOv8-nano + ByteTrack; `List[DetectedObject]` output; graceful failure
- [x] `server/stage_1_frame_ingestion/change_detector.py` — appeared/moved/left rules; debounce (`DEBOUNCE_FRAMES=3`); missing track GC (`MISSING_FRAMES_TO_REMOVE=5`)
- [x] `server/stage_1_frame_ingestion/dedup_gate.py` — subset dedup rule; `_last_track_ids` state
- [x] `server/stage_1_frame_ingestion/prefix_builder.py` — GIT prefix rules (appeared/moved/left, 1 or 2 objects, mixed)
- [x] `server/stage_1_frame_ingestion/event_builder.py` — assembles `ChangeEvent`; `frame.copy()` (no overlays)
- [x] `server/stage_1_frame_ingestion/stage1_pipeline.py` — background thread orchestrating all Stage 1 modules
- [x] Wire Stage 1 into `SessionManager` (replace/augment mock worker; connect `raw_frame_queue` → Event Bus)

---

## Phase 3 — Stage 2: Live Captioning

- [x] `server/stage_2_live_captioning/sliding_window.py` — `collections.deque(maxlen=HOT_WINDOW_SIZE)`; `{event_id, timestamp, caption, track_ids}` slots
- [x] `server/stage_2_live_captioning/git_captioner.py` — `microsoft/git-base`; prefix injection; `max_new_tokens=40`; ~500–1000ms CPU
- [x] `server/stage_2_live_captioning/dedup_filter.py` — caption dedup; subset rule; `_last_caption` + `_last_track_ids` state
- [x] `server/stage_2_live_captioning/broadcaster.py` — `CaptionEvent` dict → `broadcast_queue`; no DB touch
- [x] `server/stage_2_live_captioning/schema_formatter.py` — `SceneEvent` write; JPEG gated on `ENABLE_ENRICHMENT`; lean `objects_json`; dwell time from window
- [x] `server/stage_2_live_captioning/stage2_worker.py` — background thread consuming Event Bus; orchestrates all Stage 2 modules
- [x] Wire Stage 2 into `SessionManager` (replace mock worker with real Stage 2 thread)

---

## Phase 4 — Stage 3: Offline Story Generation

- [x] `server/stage_3_offline_story/session_closer.py` — drain `change_queue`; join Stage 2 thread; `repo.end_session()`; compute + write `duration_s`
- [x] `server/stage_3_offline_story/event_fetcher.py` — `repo.get_all_events(session_id)` ordered by timestamp
- [x] `server/stage_3_offline_story/compressor.py` — 5s merge window; merge by shared `track_id`; keep earliest ts, latest caption
- [x] `server/stage_3_offline_story/chunker.py` — split into ≤80-event chunks
- [x] `server/stage_3_offline_story/payload_builder.py` — strip `event_id`, `image_path`, `caption_source`, `status`; keep `timestamp`, `duration_s`, `objects`, `caption`
- [x] `server/stage_3_offline_story/llm_client.py` — Gemini + OpenAI wrappers; selectable via `CLOUD_LLM_PROVIDER`
- [x] `server/stage_3_offline_story/llm_orchestrator.py` — single-chunk MAP; multi-chunk MAP+REDUCE (ThreadPoolExecutor); exponential backoff retry
- [x] `server/stage_3_offline_story/story_writer.py` — `repo.save_summary()`; `sessions.status = 'story_generated'` (terminal state)
- [x] `server/stage_3_offline_story/enricher.py` — optional Florence-2/BLIP-2; `WHERE status='pending'`; idempotent; gated on `ENABLE_ENRICHMENT`
- [x] Wire Stage 3 into `SessionManager.stop()` (session closer → optional enricher → story pipeline)

---

## Phase 5 — Frontend

- [x] `frontend/stage_4_app_shell/types.ts` — `SceneEvent`, `LeanObject`, `AppStatus` TypeScript types
- [x] `frontend/src/App.tsx` — Full UI wired; webcam/screen capture; WebRTC signaling; live caption overlay; session start/stop controls
- [x] `frontend/stage_1_capture/WebcamSource.ts` — `getUserMedia`; camera enumeration; stop()
- [x] `frontend/stage_1_capture/ScreenSource.ts` — `getDisplayMedia`; onEnded callback
- [x] `frontend/stage_1_capture/SourceSelector.tsx` — webcam/screen toggle button group
- [x] `frontend/stage_2_webrtc_signaling/peerConnection.ts` — `RTCPeerConnection`; H.264 codec preference; ICE gathering
- [x] `frontend/stage_2_webrtc_signaling/signalingClient.ts` — `POST /signaling/offer`; apply SDP answer
- [x] `frontend/stage_3_caption_ui/CaptionOverlay.tsx` — caption overlay component; 5s fade animation; reconnect badge
- [x] `frontend/stage_3_caption_ui/useCaptionWebSocket.ts` — WebSocket hook; auto-reconnect on drop
- [x] Wire all frontend stages into `App.tsx`; session start/stop controls

---

## Phase 6 — Verification & Hardening

- [x] Add `README.md` with run instructions (server + frontend)
- [x] Minimal smoke tests / mocks (usable without model weights):
  - [x] `EventRepository` unit tests (CRUD, WAL, lean objects, redundancy fixes)
  - [x] `SceneChangeDetector` unit tests (debounce, appeared/left/moved rules)
  - [x] `CaptionDedupFilter` unit tests (subset rule)
  - [x] `EventCompressor` unit tests (5s merge window)
  - [x] `PayloadSchemaBuilder` unit tests (field stripping)
- [x] Run server: `uvicorn server.main:app --reload` — confirmed live captions reach browser
- [x] Run frontend dev server: `npm run dev` — confirmed WebSocket overlay works end-to-end
- [x] Integration test: real webcam → YOLO → GIT → WebSocket → browser caption overlay
  - Resolved `microsoft/git-base-vatex` 5D video tensor shape mismatch `(1, 6, 3, 224, 224)` vs 4D batch inputs.
  - Fixed WebRTC signaling stalls by initializing models asynchronously (`SessionManager.start()` in 0.004s).
  - Fixed YOLO untracked box drops using fallback track IDs (`1000 + i`) and setting `YOLO_CONF_THRESHOLD=0.25`.
  - Calibrated `CaptionDedupFilter` threshold to `0.985` with structural change bypass (`appeared`/`disappeared`).

---

## Phase 9 — Anti-Hallucination Gating & Local Fallback Engine

- [x] Switched `GITCaptioner` to pure visual keyframe captioning, eliminating forced text prefix prompt poisoning and false object hallucinations.
- [x] Configured anti-hallucination beam search parameters (`num_beams=2`, `repetition_penalty=1.3`, `no_repeat_ngram_size=2`, `length_penalty=1.0`).
- [x] Added local chronological narrative summary fallback to `LLMOrchestrator` when Cloud LLMs return HTTP 401 authentication errors or network timeouts.
- [x] Installed `openai` and `google-generativeai` packages in `.venv` and updated `server/requirements.txt`.
- [x] Created system-wide `verify_invigilator_all.py` audit runner — 36/36 unit tests and 6/6 system audits passing 100%.

---

## Phase 7 — Architectural Refactor (Semantic Deduplication)

- [x] Shift deduplication to GIT visual embeddings (Cosine Similarity) instead of YOLO track IDs.
- [x] Keep `PrefixBuilder` for YOLO object injection, but use embeddings for temporal gating.
- [x] Refactor `Stage2Worker` to compute embeddings *before* text generation to skip generation on duplicate scenes.
- [x] Offload "dwell time" calculation to Stage 3; remove temporal logic from `SlidingWindowBuffer` and `SchemaFormatter`.

---

## Phase 8 — Video-Native Vatex Upgrade (Action Recognition)

- [x] Upgrade model to `microsoft/git-base-vatex` for continuous motion and action inference.
- [x] Add a 6-frame rolling buffer `collections.deque(maxlen=6)` to Stage 1.
- [x] Modify `ChangeEvent` schema to accept a sequence of frames instead of a single static frame.
- [x] Enforce 5D tensor structure `(1, 6, 3, 224, 224)` within `GITCaptioner`.
- [x] Implement global spatial-temporal average pooling across patches and time for Semantic Deduplication.
- [x] Implement Warmup Bypass for the first 2 events to combat padding-induced deduplication loops.
- [x] Implement Secondary Text Deduplication Fallback using `SlidingWindowBuffer` to catch pixel-drift.

---

## 🔄 End-of-Session Update Prompt

> When you are done working in a session, say **"update docs"** and the LLM will run this automatically.
> Or paste the block below manually if needed.

```
We have finished work for this session. Please now update the two living documents:

1. TODO.md
   - Mark every task we completed this session as [x].
   - If we created any new files or tasks not already listed, add them under the correct phase.
   - If any task was partially done, add a note in parentheses after the checkbox, e.g.:
     [x] filename.py — (partial: class skeleton only, logic pending)
   - Do not remove or reorder any existing tasks.

2. project.md — Section 12 (Implementation Status)
   - Update the status of every file we touched (⬜ → 🔧 or ✅, or 🔧 → ✅).
   - Update the Notes column with a one-line description of what was built / what is still pending.
   - If we made any intentional deviation from the blueprint, add a row to the Divergences table.
   - Do not change any other section of project.md.

After updating both files, give me a one-paragraph summary of what was completed
and what the next recommended task is (refer to the TODO.md phase order).
```
