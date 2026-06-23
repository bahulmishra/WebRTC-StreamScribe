"""
server/stage_1_frame_ingestion/webcam_capture.py

Architecture §5.1 — RTP Frame Decoder.

Receives aiortc VideoFrame objects from the WebRTC track callback,
converts each frame to a BGR numpy array via PyAV, and places it on
the bounded raw_frame_queue (threading.Queue, maxsize=5).

Using threading.Queue (not asyncio.Queue) so Stage 1's background thread
can do a plain blocking get() without bridging asyncio/threading.
Frames are dropped (non-blocking put_nowait) when the queue is full to
prevent memory growth during slow downstream YOLO processing.
"""
from __future__ import annotations

import logging
import queue

import numpy as np

logger = logging.getLogger(__name__)

# Bounded threading.Queue — prevents memory growth if Stage 1 YOLO is slow.
# maxsize=5 at 10 FPS → ~0.5s buffer before frame drops begin.
# Consumed by stage1_pipeline.py (Stage 1 background thread).
raw_frame_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=5)


async def consume_track(track) -> None:
    """Read VideoFrames from an aiortc track, convert to BGR numpy, enqueue.

    Loops calling ``await track.recv()`` until the track ends.  Each decoded
    ``VideoFrame`` is converted to a BGR24 numpy array via the ``av``
    ``to_ndarray`` helper and placed onto ``raw_frame_queue`` with a
    non-blocking put_nowait.  When the queue is full the incoming frame is
    silently dropped — the pipeline always favours freshness over completeness.

    Args:
        track: An aiortc ``VideoStreamTrack`` (or any object implementing
               ``await track.recv() -> VideoFrame``).
    """
    from aiortc.mediastreams import MediaStreamError  # local import — aiortc optional

    while True:
        try:
            frame = await track.recv()
        except MediaStreamError:
            # Track ended or peer disconnected — exit cleanly.
            logger.info("webcam track ended (MediaStreamError), stopping consume_track")
            break
        except Exception:
            logger.exception("Unexpected error reading from webcam track; stopping")
            break

        # Convert aiortc VideoFrame → BGR numpy via PyAV.
        # format="bgr24" matches OpenCV's channel order expected by YOLO.
        try:
            img: np.ndarray = frame.to_ndarray(format="bgr24")
        except Exception as exc:
            logger.error("Failed to convert VideoFrame to BGR: %s", exc)
            continue

        # Non-blocking put — drop the frame when the queue is full.
        # threading.Queue.put_nowait() is thread-safe and can be called
        # from a coroutine running in the asyncio event loop.
        try:
            raw_frame_queue.put_nowait(img)
        except queue.Full:
            logger.debug("raw_frame_queue full — dropping incoming frame")
