import numpy as np
import torch
from server.shared.models import ChangeEvent, ObjectChange
from server.stage_2_live_captioning.stage2_worker import Stage2Worker
from server.stage_2_live_captioning.dedup_filter import CaptionDedupFilter
from server.stage_2_live_captioning.sliding_window import SlidingWindowBuffer
import queue
import time
from unittest.mock import Mock

def test_flow():
    print("Testing flow...")
    broadcaster = Mock()
    formatter = Mock()
    dedup = CaptionDedupFilter()
    window = SlidingWindowBuffer()
    captioner = Mock()
    
    # Mock captioner returns
    mock_embedding = np.ones(768, dtype=np.float32)
    captioner.encode_image.return_value = mock_embedding
    captioner.caption.return_value = "mock caption"
    
    worker = Stage2Worker(queue.Queue(), queue.Queue(), Mock(), captioner=captioner)
    worker._broadcaster = broadcaster
    worker._formatter = formatter
    worker._dedup = dedup
    worker._window = window
    
    # Create a mock ChangeEvent
    frame1 = np.zeros((224, 224, 3), dtype=np.uint8)
    frame2 = np.zeros((224, 224, 3), dtype=np.uint8)
    event = ChangeEvent(
        session_id="test",
        event_id="test-1",
        timestamp=time.time(),
        frames=[frame1, frame2, frame1, frame2, frame1, frame2],
        embedding=mock_embedding,
        changes=[ObjectChange(1, "dog", "appeared", {"x":0,"y":0,"w":10,"h":10}, 0.9)],
        prefix="A dog appeared."
    )
    
    try:
        worker._process(event)
        print("Event 1 processed.")
        worker._process(event)
        print("Event 2 processed.")
        
        # for event 3, we expect the dedup gate to drop it
        worker._process(event)
        print("Event 3 processed. Did captioner run?", captioner.caption.call_count)
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_flow()
