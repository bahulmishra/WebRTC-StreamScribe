"""
server/stage_1_frame_ingestion/yolo_detector.py

Architecture §5.3 — YOLO Detection Module.

Wraps YOLOv8-nano (ultralytics) with ByteTrack (persist=True) to assign
persistent track_ids across frames. Returns an empty list on inference
failure — never crashes the Stage 1 thread.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, List

import numpy as np

from server.shared.models import DetectedObject

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


class YOLODetector:
    """
    YOLOv8-nano + ByteTrack wrapper — Architecture §5.3.

    ByteTrack assigns stable track_ids via Kalman-filter prediction + IoU
    matching. Without persist=True the same physical object gets a new id on
    every frame, making appeared/left/moved detection impossible.
    """

    def __init__(self, weights_path: str, conf_threshold: float = 0.4, imgsz: int = 640) -> None:
        """
        Args:
            weights_path:    Path to .pt weights file (e.g. 'yolov8n.pt').
            conf_threshold:  Minimum YOLO confidence (§15 default 0.4).
            imgsz:           Inference resolution. Lower (480/320) is faster on
                             CPU at some accuracy cost; ultralytics auto-uses GPU
                             when available.
        """
        from ultralytics import YOLO  # deferred — heavy import

        self._model = YOLO(weights_path)
        self._conf = conf_threshold
        self._imgsz = imgsz
        logger.info(
            "YOLODetector loaded weights=%s conf=%.2f imgsz=%d",
            weights_path, conf_threshold, imgsz,
        )

    def detect(self, frame: np.ndarray) -> List[DetectedObject]:
        """
        Run YOLO + ByteTrack on one BGR numpy frame.

        Args:
            frame: np.ndarray, shape (H, W, 3), dtype uint8, BGR channel order.

        Returns:
            List[DetectedObject] — may be empty on a clean frame or on error.
        """
        try:
            # persist=True enables ByteTrack state across calls.
            # verbose=False suppresses per-frame console output.
            results = self._model.track(
                frame,
                persist=True,
                conf=self._conf,
                imgsz=self._imgsz,
                verbose=False,
            )
        except Exception as exc:
            logger.error("YOLO inference error: %s", exc)
            return []

        detections: List[DetectedObject] = []
        for result in results:
            if result.boxes is None:
                continue
            boxes = result.boxes
            for i in range(len(boxes)):
                try:
                    # track_id is None when ByteTrack has not confirmed the track yet.
                    tid = boxes.id
                    if tid is None:
                        continue
                    track_id = int(tid[i].item())

                    # Bounding box in xywh format (top-left origin).
                    xywh = boxes.xywh[i].cpu().numpy()
                    x = int(xywh[0] - xywh[2] / 2)   # top-left x
                    y = int(xywh[1] - xywh[3] / 2)   # top-left y
                    w = int(xywh[2])
                    h = int(xywh[3])

                    label = result.names[int(boxes.cls[i].item())]
                    conf = float(boxes.conf[i].item())

                    detections.append(
                        DetectedObject(
                            track_id=track_id,
                            label=label,
                            bbox={"x": x, "y": y, "w": w, "h": h},
                            confidence=conf,
                        )
                    )
                except Exception as exc:
                    logger.debug("Skipping malformed detection box: %s", exc)
                    continue

        return detections
