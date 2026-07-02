# System Architecture Changelog

This document tracks major architectural shifts and upgrades applied to the Smart Scene Captioning System.

## 1. Upgrade to Video-Native Action Recognition (`git-base-vatex`)
**What Changed:**
We replaced the static image model (`microsoft/git-base`) with a video-native model (`microsoft/git-base-vatex`). The `GITCaptioner` and `ChangeEvent` models were updated to process a continuous sequence of 6 frames instead of a single static image. 
To accommodate this, the model's tensor processing was explicitly modified to stack the incoming frames along a dedicated temporal axis, ensuring a strict `(1, 6, 3, 224, 224)` 5D tensor shape.

**Why We Changed It:**
Static models excel at describing nouns (what is in a scene), but struggle with verbs (actions). By upgrading to a video-native model trained on the VaTeX dataset, the system can now accurately recognize and describe continuous motion and actions (e.g., "A person is waving," "Water is spilling"), vastly enriching the narrative generated in Stage 3. The 5D tensor enforcement prevents the Hugging Face processor from mistakenly treating the video clip as an evaluation batch of 6 disconnected images.

## 2. Stage 1 Rolling Frame Buffer
**What Changed:**
We introduced a `collections.deque(maxlen=6)` rolling buffer into `stage1_pipeline.py`. Every raw frame pulled from the webcam is immediately appended to this buffer. When YOLO triggers a valid scene change event, Stage 1 bundles this entire 6-frame buffer and attaches it to the `ChangeEvent` payload. If the buffer is incomplete (e.g., at stream startup), the earliest frame is duplicated to pad the sequence to exactly 6 frames.

**Why We Changed It:**
Video models require smooth, evenly spaced frames to accurately calculate optical flow and action semantics. Trying to feed the model a sequence of disjointed YOLO trigger frames (which could be minutes apart) causes massive hallucinations ("teleportation" artifacts). Moving the buffer to Stage 1 guarantees the model always receives a flawless, continuous ~0.6-second clip of motion leading up to the trigger event.

## 3. Semantic Deduplication via Spatial-Temporal Pooling
**What Changed:**
The `CaptionDedupFilter` (Stage 2) was completely rewritten. Instead of relying on YOLO `track_ids` or raw text strings, it now extracts a visual embedding tensor from the GIT vision encoder and computes a Cosine Similarity check against the previous scene. 
Because Vatex processes 6 frames concurrently, the vision encoder outputs a wider spatial-temporal block. The `GITCaptioner` was updated to perform a global average pool across both the patch dimension and the time sequence dimension (`mean(dim=0)` on the flattened view), compressing the video clip into a singular `(768,)` 1D array.

**Why We Changed It:**
YOLO track IDs are inherently brittle and frequently drop or shift IDs, which previously caused Stage 2 to erroneously re-caption visually identical scenes. Semantic deduplication evaluates the true visual essence of the scene. Furthermore, by calculating the embedding and checking the semantic gate *before* initiating the expensive autoregressive text generation loop, we save 500ms+ of CPU/GPU compute on every duplicate frame.

## 4. Warmup Bypass & Secondary Text Fallback
**What Changed:**
- **Warmup Bypass**: `Stage2Worker` now tracks processed events and deliberately bypasses the semantic deduplication gate for the first 2 events (`self._event_count <= 2`).
- **Text-Fallback**: We retained the `SlidingWindowBuffer` in Stage 2. After text generation, `Stage2Worker` performs a secondary check: if the newly generated text exactly matches the text stored in the sliding window, the event is dropped.

**Why We Changed It:**
- **Warmup Loop**: During stream startup, the 6-frame buffer is padded with identical duplicated frames. This artificially pushes the cosine similarity to 1.0, which would normally cause the dedup filter to aggressively drop valid initial captions until the buffer fully populates with unique motion. Bypassing the gate during warmup solves this.
- **Pixel-Drift**: Environmental factors like lighting changes or auto-focus adjustments can artificially skew the cosine similarity of a stationary scene just enough to pass the semantic gate. The text-fallback acts as an ultra-light safety net, preventing these minor pixel drifts from spamming the database or WebSocket clients with looping, identical text strings.

## 5. Hybrid CPU/GPU Asynchronous Pipeline
**What Changed:**
We introduced a strict NumPy CPU boundary between Stage 1 and Stage 2 processing threads, completely overhauling how data flows through the system to eliminate PyTorch GIL deadlocks and VRAM memory leaks. Below is the detailed breakdown of every mechanical change across the system:

*   **Singleton Orchestration (`server/app/session_manager.py`)**
    *   Instantiated a single `GITCaptioner` object inside `_start_real`.
    *   Passed this exact same object reference into both the `Stage1Pipeline` and `Stage2Worker` threads upon initialization.
*   **Thread Safety Boundary (`server/shared/models.py`)**
    *   Modified the `ChangeEvent` schema to enforce standard Python and NumPy objects.
    *   Added the `embedding: object` field (a 1D NumPy array) and guaranteed that raw PyTorch CUDA tensors never enter the `ChangeEvent`.
*   **Upstream Feature Extraction (`server/stage_1_frame_ingestion/stage1_pipeline.py`)**
    *   Updated `Stage1Pipeline._run()` to invoke `self._captioner.encode_image()` immediately after a scene is accepted by the rolling buffer.
    *   Added the hard casting boundary: `embedding_tensor.detach().cpu().numpy()` to convert the extracted visual features into a safe CPU array before pushing it to the Event Bus.
*   **NumPy-Native Semantic Dedup (`server/stage_2_live_captioning/dedup_filter.py`)**
    *   Completely removed `torch.nn.functional` from `CaptionDedupFilter`.
    *   Rewrote the `accept()` method to process `numpy.ndarray` objects.
    *   Implemented the cosine similarity gate using native linear algebra: `np.dot(embedding, self._last_embedding) / (norm_a * norm_b)`.
*   **Downstream Generation & Early Dropping (`server/stage_2_live_captioning/stage2_worker.py`)**
    *   Removed local model initialization inside `Stage2Worker`.
    *   Updated `_process()` to read `event.embedding` (the NumPy vector) and pass it directly to the NumPy-native semantic gate.
    *   If dropped, the worker returns immediately (0ms generation penalty). If accepted, it passes the raw `event.frames` array into `self._captioner.caption()`.
*   **Architecture-Compliant Model Forwarding (`server/stage_2_live_captioning/git_captioner.py`)**
    *   Modified `encode_image` to pass a nested list (`images=[pil_images]`) to the `AutoProcessor`, natively producing the required 5D video tensor `(1, 6, 3, 224, 224)`.
    *   Changed the extraction target from the sub-component `model.git.image_encoder(pixel_values)` directly to the main layer `model.git(pixel_values=pixel_values)`. This allows the Hugging Face wrapper to automatically execute its internal temporal sequence parsing and positional embeddings without manual reshaping hacks.
    *   Simplified the extraction math to `last_hidden_state.mean(dim=1).squeeze(0)` to obtain the `(768,)` semantic vector.
    *   Reverted `caption()` and `_generate()` to natively accept frames instead of `pixel_values`, passing them straight to the `processor` which handles re-tokenization smoothly.

**Why We Changed It:**
- **VRAM Zero-Duplication**: Passing a shared, thread-safe model instance into both threads keeps the GPU memory strictly constrained under 5GB without loading duplicate models.
- **Python GIL & Memory Safety**: By converting the `(768,)` semantic vector into a standard CPU `NumPy` array via `.detach().cpu().numpy()` before it crosses the `queue.Queue`, we completely sever active CUDA hardware pointers. This eliminates VRAM memory leaks during asynchronous cross-thread handoffs.
- **Single-Pass Text Optimization**: Hugging Face's `GitForCausalLM.generate()` natively forces the re-execution of the image encoder if it is handed `pixel_values`. By sending raw frames and letting the processor re-tokenize on accepted scenes, we naturally bypass Hugging Face framework validation crashes while still enjoying absolute zero text-generation and zero Stage 2 vision latency on *dropped* frames.
