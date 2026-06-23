from __future__ import annotations

import asyncio
import json
import logging
import queue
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

    async def send_events():
        while True:
            try:
                event: Any = await loop.run_in_executor(None, broadcast_queue.get, True, 0.5)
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
        
        # When WebSocket disconnects, stop the manager automatically
        await loop.run_in_executor(None, manager.stop)
