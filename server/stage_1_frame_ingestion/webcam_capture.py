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


def new_frame_queue() -> "queue.Queue[np.ndarray]":
    """Create a fresh bounded frame queue for one session.

    maxsize=5 at 10 FPS → ~0.5s buffer before frame drops begin. Each session
    owns its own queue (created by SessionManager) so frames from one session
    can never be dequeued by another session's Stage 1 pipeline.
    """
    return queue.Queue(maxsize=5)


async def consume_track(track, target_queue: "queue.Queue[np.ndarray]") -> None:
    """Read VideoFrames from an aiortc track, convert to BGR numpy, enqueue.

    Loops calling ``await track.recv()`` until the track ends.  Each decoded
    ``VideoFrame`` is converted to a BGR24 numpy array via the ``av``
    ``to_ndarray`` helper and placed onto ``target_queue`` with a
    non-blocking put_nowait.  When the queue is full the incoming frame is
    silently dropped — the pipeline always favours freshness over completeness.

    Args:
        track:        An aiortc ``VideoStreamTrack`` (or any object implementing
                      ``await track.recv() -> VideoFrame``).
        target_queue: The session's raw frame queue (owned by SessionManager).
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
        # to_ndarray() may return a view backed by PyAV's internal plane buffer,
        # which can be recycled once `frame` is garbage-collected. Copy into an
        # owned, contiguous array so the frame stays valid across the thread
        # boundary (the Stage 1 thread dequeues it later).
        try:
            img: np.ndarray = np.ascontiguousarray(frame.to_ndarray(format="bgr24"))
        except Exception as exc:
            logger.error("Failed to convert VideoFrame to BGR: %s", exc)
            continue

        # Non-blocking put — drop the frame when the queue is full.
        # threading.Queue.put_nowait() is thread-safe and can be called
        # from a coroutine running in the asyncio event loop.
        try:
            target_queue.put_nowait(img)
        except queue.Full:
            logger.debug("raw_frame_queue full — dropping incoming frame")
