# Smart Scene Captioning System

Blueprint 2.5 — Hybrid Local + Cloud Pipeline

A real-time, privacy-preserving pipeline that watches a webcam or screen-share feed,
detects meaningful scene changes using YOLO + ByteTrack, generates short captions
locally with GIT-base, and after the session produces a rich narrative via a cloud LLM.

---

## Quick Start

### Prerequisites

- Python 3.10+
- Node.js 18+
- `yolov8n.pt` weights (downloaded automatically by `ultralytics` on first run, or place manually)
- Gemini API key **or** OpenAI API key

---

### 1. Configure the server

Copy the template and fill in your values:

```bash
cp .env.example .env
```

Required keys:

```
DB_PATH=server/session_data.sqlite
FRAMES_DIR=server/frames
YOLO_WEIGHTS=yolov8n.pt
GIT_MODEL=microsoft/git-base
CLOUD_LLM_PROVIDER=gemini          # or openai
CLOUD_LLM_MODEL=gemini-1.5-flash   # or gpt-4o-mini
GEMINI_API_KEY=your-key-here
FASTAPI_HOST=0.0.0.0
FASTAPI_PORT=8000
```

Optional — set `MOCK_MODE=false` to enable real WebRTC + YOLO + GIT pipeline
(requires a CUDA GPU or patience with CPU inference):

```
MOCK_MODE=false
```

---

### 2. Install server dependencies

```bash
cd server
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

---

### 3. Run the server (Terminal 1)

Open a terminal in the project root, activate your virtual environment, and run the FastAPI server:

```bash
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# Run the server
uvicorn server.main:app --reload --host 0.0.0.0 --port 8000
```

The server starts in **MOCK_MODE=true** by default — random captions are emitted every
2 seconds without needing a GPU or camera, which is ideal for frontend development.

---

### 4. Install and run the frontend (Terminal 2)

Open a **new separate terminal**, navigate to the frontend folder, and start the development server:

```bash
cd frontend
npm install
npm run dev
```

Open [http://localhost:5173](http://localhost:5173).

- In **MOCK_MODE** click **Start** → captions appear immediately via WebSocket.
- In **real mode** select Webcam or Screen, click **Start**, grant browser permissions.

---

## Architecture Overview

```
Browser                          Server (FastAPI)
──────                          ────────────────
SourceSelector (webcam|screen)
  ↓
getUserMedia / getDisplayMedia
  ↓
RTCPeerConnection (H.264)  ──── POST /signaling/offer ──→ aiortc PeerConnection
  ↓ ICE negotiated                                              ↓
                                                    raw_frame_queue (Stage 1)
                                                              ↓
                                                    YOLO + ByteTrack
                                                              ↓
                                                    SceneChangeDetector
                                                              ↓
                                                    GIT-base Captioner (Stage 2)
                                                              ↓
WebSocket /captions  ←──────────────────────────── broadcast_queue
  ↓
CaptionOverlay (5s fade)
```

**After session ends** (click Stop):

```
SessionCloser → EventCompressor → PayloadChunker →
LLMOrchestrator (Gemini/OpenAI MAP+REDUCE) → sessions.narrative (SQLite)
```

---

## Directory Structure

```
Live_Cam/
├── .env                         # Secret config (gitignored)
├── server/
│   ├── main.py                  # FastAPI entrypoint
│   ├── requirements.txt
│   ├── shared/
│   │   ├── env.py               # EnvConfig dataclass
│   │   ├── models.py            # DetectedObject, ObjectChange, ChangeEvent
│   │   └── storage/
│   │       └── event_repository.py
│   ├── app/
│   │   ├── api.py               # POST /signaling/offer
│   │   ├── captions_ws.py       # WS /captions
│   │   ├── lifespan.py
│   │   └── session_manager.py
│   ├── stage_1_frame_ingestion/
│   │   ├── webcam_capture.py    # aiortc RTP → raw_frame_queue
│   │   ├── yolo_detector.py     # YOLOv8-nano + ByteTrack
│   │   ├── change_detector.py   # appeared/moved/left + debounce
│   │   ├── dedup_gate.py
│   │   ├── prefix_builder.py    # GIT text prefix injection
│   │   ├── event_builder.py
│   │   └── stage1_pipeline.py
│   ├── stage_2_live_captioning/
│   │   ├── sliding_window.py    # hot memory buffer
│   │   ├── git_captioner.py     # microsoft/git-base
│   │   ├── dedup_filter.py
│   │   ├── broadcaster.py       # → broadcast_queue → WS
│   │   ├── schema_formatter.py  # → SQLite
│   │   └── stage2_worker.py
│   └── stage_3_offline_story/
│       ├── session_closer.py
│       ├── event_fetcher.py
│       ├── compressor.py
│       ├── chunker.py
│       ├── payload_builder.py
│       ├── llm_client.py        # Gemini + OpenAI wrappers
│       ├── llm_orchestrator.py  # MAP + REDUCE
│       ├── story_writer.py
│       └── enricher.py          # optional Florence-2/BLIP-2
└── frontend/
    ├── src/App.tsx              # main application
    ├── stage_1_capture/
    │   ├── WebcamSource.ts
    │   ├── ScreenSource.ts
    │   └── SourceSelector.tsx
    ├── stage_2_webrtc_signaling/
    │   ├── peerConnection.ts    # RTCPeerConnection + H.264 preference
    │   └── signalingClient.ts   # POST /signaling/offer
    ├── stage_3_caption_ui/
    │   ├── CaptionOverlay.tsx   # fade overlay component
    │   └── useCaptionWebSocket.ts
    └── stage_4_app_shell/
        └── types.ts
```

---

## Configuration Reference

| Key | Default | Description |
|---|---|---|
| `MOCK_MODE` | `true` | Run without GPU/WebRTC — ideal for UI dev |
| `TARGET_FPS` | `10` | Frame decimation rate |
| `YOLO_CONF_THRESHOLD` | `0.4` | Min YOLO confidence |
| `GIT_MODEL` | `microsoft/git-base` | HuggingFace model path for GIT |
| `DEBOUNCE_FRAMES` | `3` | Frames before confirming appeared/moved |
| `MISSING_FRAMES_TO_REMOVE` | `5` | Frames absent before 'left' fires |
| `HOT_WINDOW_SIZE` | `10` | Sliding window caption history size |
| `MERGE_WINDOW_S` | `5.0` | Event compression window (seconds) |
| `MAX_EVENTS_PER_CHUNK` | `80` | Max events per LLM chunk |
| `ENABLE_ENRICHMENT` | `false` | Enable Florence-2/BLIP-2 post-session |
| `CLOUD_LLM_PROVIDER` | required | `gemini` or `openai` |

---

## Privacy

- Raw video frames **never leave the server** — no cloud video calls.
- JPEG frames are only saved to disk when `ENABLE_ENRICHMENT=true`.
- Cloud LLM receives **text only** (captions + object labels).
- `image_path` is stripped before any LLM payload is built.

---

## Running Tests

```bash
# From project root, with venv active:
python -m pytest server/tests/ -v
```
