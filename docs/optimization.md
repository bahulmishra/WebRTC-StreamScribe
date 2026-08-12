# Optimization & Code Deletion Audit

Based on the YAGNI (You Aren't Gonna Need It) principle, we've identified significant portions of the codebase that are currently over-engineered. Building for "future scope features" that aren't actively being used or strictly necessary *right now* incurs hidden costs:
1. **Maintenance Burden:** Every line of code has to be read, tested, and maintained by developers forever.
2. **Complexity:** Wrapping single function calls into elaborate classes makes the codebase harder to navigate.
3. **Bloat:** Extra dependencies (like `torch`, `transformers`) drastically increase container sizes, deployment times, and security vulnerabilities.

If a feature is truly needed in the future, it should be built *in the future* when exact requirements are known. Building it now forces the team to maintain a guess indefinitely.

## Audit Findings (Ranked Biggest Cut First)

### 1. Speculative Features (`delete`)
- **OfflineEnricher** (server/stage_3_offline_story/enricher.py)
  - *What to cut:* The entire file and all references.
  - *Why it's waste:* Brings in massive dependencies (`transformers`, `torch`, `Pillow`) for an "optional" feature that runs a heavier model post-session. Speculative features that aren't core to the current critical path weigh down the whole project.
- **LLM Orchestrator MAP/REDUCE** (server/stage_3_offline_story/llm_orchestrator.py)
  - *What to cut:* Map/Reduce `ThreadPoolExecutor` logic for multi-chunk LLM orchestration. Keep a simple single-chunk path.
  - *Why it's waste:* Built to handle sessions spanning many hours. However, the comments admit that single-chunk (under 1 hour) is the common path. Building a multi-threaded Map/Reduce architecture for an edge case that might never happen is classic over-engineering.

### 2. Abstractions with One Implementation (`yagni`)
These files take a single, simple action (like formatting a string, calling a database insert, or filtering a list) and wrap them inside entire object-oriented classes. Replacing a 50-line class with a 5-line function makes the code immediately readable without jumping through layers of abstraction.

- **SchemaFormatter class** (server/stage_2_live_captioning/schema_formatter.py)
  - *Replacement:* Inline logic directly into the single Stage 2 worker caller.
- **TextPrefixBuilder class** (server/stage_1_frame_ingestion/prefix_builder.py)
  - *Replacement:* Replace with a pure module-level function.
- **DedupGate class** (server/stage_1_frame_ingestion/dedup_gate.py)
  - *Replacement:* Replace with a module-level function or inline.
- **CaptionDedupFilter class** (server/stage_2_live_captioning/dedup_filter.py)
  - *Replacement:* Replace with a module-level function or inline.
- **PayloadSchemaBuilder class** (server/stage_3_offline_story/payload_builder.py)
  - *Replacement:* Replace with a simple list comprehension.
- **EventFetcher class** (server/stage_3_offline_story/event_fetcher.py)
  - *Replacement:* Inline `repo.get_all_events(session_id)` call directly.

### 3. Reinventing the Wheel (`stdlib` / `native`)
- **PayloadChunker class** (server/stage_3_offline_story/chunker.py)
  - *Replacement:* Replace with `itertools.batched` or standard Python list chunking.
  - *Why it's waste:* Python's standard library provides this natively. Writing custom code for something the language already does introduces unnecessary bugs and maintenance.
- **preferH264 manual SDP string munging** (frontend/stage_2_webrtc_signaling/peerConnection.ts)
  - *Replacement:* Use WebRTC's native `RTCRtpTransceiver.setCodecPreferences()`.
  - *Why it's waste:* Manually parsing and manipulating SDP strings is famously fragile across different browsers. Modern WebRTC handles this natively at the platform level.

---

**Net lines removable:** ~800 lines.
**Dependencies removable:** `transformers`, `torch`, `Pillow`.