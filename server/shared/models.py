# server/shared/models.py
from dataclasses import dataclass, field
from typing import List, Literal


@dataclass
class DetectedObject:
    """
    One YOLO+ByteTrack detection for a single object in a single frame.
    Produced by YOLODetector (Stage 1, §5.3).
    """
    track_id:   int
    label:      str
    bbox:       dict    # {"x": int, "y": int, "w": int, "h": int}  top-left origin
    confidence: float


@dataclass
class ObjectChange:
    """
    One confirmed scene-change event for a single object.
    Produced by SceneChangeDetector (Stage 1, §5.4).
    """
    track_id:   int
    label:      str
    action:     Literal["appeared", "disappeared", "changed"]
    bbox:       dict    # {"x": int, "y": int, "w": int, "h": int}
    confidence: float


@dataclass
class ChangeEvent:
    """
    Payload that crosses Boundary 1 (Event Bus) from Stage 1 to Stage 2.
    Architecture §5.7 / §6.
    """
    event_id:   str         # uuid4 string
    session_id: str
    timestamp:  float       # Unix epoch — time of YOLO trigger (not GIT completion)
    frames:     List[object] # List of np.ndarray BGR frames (e.g. 6 frames for Vatex)
    embedding:  object      # 1D NumPy array (cpu)
    changes:    List[ObjectChange]
    prefix:     str         # Text prefix for GIT autoregressive injection e.g. "A dog"
