from __future__ import annotations

import asyncio
import json
import logging
import queue
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from server.app.session_manager import SessionManagerRegistry

logger = logging.getLogger(__name__)

captions_ws_router = APIRouter()

@captions_ws_router.websocket("/captions")
async def websocket_captions(ws: WebSocket):
    """
    Architecture §7.4 — WebSocket endpoint for live captions and detections.
    """
    await ws.accept()

    try:
        subscribe = await ws.receive_text()
        msg = json.loads(subscribe)
        session_id = msg.get("session_id")
    except Exception:
        session_id = None

    if not session_id:
        await ws.send_text(json.dumps({"type": "error", "message": "Missing session_id"}))
        await ws.close(code=1008)
        return

    manager = SessionManagerRegistry.get_or_create(session_id=session_id)
    broadcast_queue = manager.get_broadcast_queue()
    loop = asyncio.get_event_loop()

    # Dedicated single-thread executor for the blocking queue.get() so polling
    # this socket never starves the shared default executor, and so it can be
    # shut down cleanly when the socket closes.
    poll_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"ws-{session_id[:8]}")

    async def send_events():
        while True:
            try:
                event: Any = await loop.run_in_executor(
                    poll_executor, broadcast_queue.get, True, 0.5
                )
                await ws.send_text(json.dumps(event))
            except queue.Empty:
                await asyncio.sleep(0.01)
                continue

    async def receive_disconnect():
        try:
            while True:
                await ws.receive()
        except WebSocketDisconnect:
            pass

    receive_task = asyncio.create_task(receive_disconnect())
    send_task = asyncio.create_task(send_events())

    try:
        await asyncio.wait(
            [receive_task, send_task],
            return_when=asyncio.FIRST_COMPLETED
        )
    finally:
        receive_task.cancel()
        send_task.cancel()
        # Stop accepting new poll work; the in-flight get() has a 0.5s timeout
        # so the worker thread frees itself promptly. Don't wait on it here.
        poll_executor.shutdown(wait=False)

        # When WebSocket disconnects, stop the manager automatically (runs the
        # blocking Stage 3 pipeline in real mode — keep it off the event loop).
        await loop.run_in_executor(None, manager.stop)
