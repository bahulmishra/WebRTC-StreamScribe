# stage_1_frame_ingestion/__init__.py
from .webcam_capture import consume_track, new_frame_queue

__all__ = ["consume_track", "new_frame_queue"]
