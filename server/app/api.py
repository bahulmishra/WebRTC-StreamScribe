from __future__ import annotations

import asyncio
from typing import Set, Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from server.shared.storage.event_repository import EventRepository
from server.shared.env import config
from server.app.session_manager import SessionManagerRegistry
from server.stage_1_frame_ingestion.webcam_capture import consume_track

router = APIRouter()

# Keep active peer connections alive (avoid garbage collection)
_peer_connections: Set[Any] = set()


class SignalingOfferIn(BaseModel):
    session_id: str
    sdp: str
    type: str
    ice_candidates: list


class SignalingOfferOut(BaseModel):
    session_id: str
    sdp: str
    type: str
    ice_candidates: list


@router.post("/signaling/offer", response_model=SignalingOfferOut)
async def signaling_offer(payload: SignalingOfferIn) -> SignalingOfferOut:
    """
    Signaling endpoint — Architecture §4.1.

    In MOCK_MODE (default True):
      - Returns a deterministic placeholder SDP answer.
      - Stage 2 mock worker emits captions over WebSocket without real WebRTC.

    In real mode (MOCK_MODE=False):
      - aiortc PeerConnection is created here.
      - SDP offer is processed; SDP answer is returned.
      - Track callbacks feed frames into Stage 1 FrameQueue via consume_track.
    """
    session_id = payload.session_id

    # Start session manager (initialises DB + starts mock/real Stage 2 worker).
    manager = SessionManagerRegistry.get_or_create(session_id=session_id)
    if manager._has_stopped:
        raise HTTPException(status_code=400, detail="SESSION_ENDED")

    if config.MOCK_MODE:
        # Placeholder answer; frontend mock pipeline receives captions via WebSocket.
        return SignalingOfferOut(
            session_id=session_id,
            sdp="v=0\nmock-answer\n",
            type="answer",
            ice_candidates=[],
        )

    # Real WebRTC integration (Phase 3 — aiortc PeerConnection + track callbacks).
    # Imported lazily so MOCK_MODE can run without aiortc installed (the server
    # is meant to boot for frontend dev without GPU/WebRTC dependencies).
    from aiortc import RTCPeerConnection, RTCSessionDescription, RTCConfiguration, RTCIceServer

    offer = RTCSessionDescription(sdp=payload.sdp, type=payload.type)
    stun_url = getattr(config, "WEBRTC_STUN_SERVER", "")
    ice_servers = [RTCIceServer(urls=stun_url)] if stun_url and not stun_url.startswith("stun:stun.l.google.com") else []
    pc = RTCPeerConnection(configuration=RTCConfiguration(iceServers=ice_servers))
    _peer_connections.add(pc)

    @pc.on("connectionstatechange")
    async def on_connectionstatechange():
        if pc.connectionState in ["failed", "closed"]:
            _peer_connections.discard(pc)

    @pc.on("track")
    def on_track(track):
        if track.kind == "video":
            # Consume track in background, feeding THIS session's frame queue.
            asyncio.create_task(consume_track(track, manager.get_raw_frame_queue()))

    await pc.setRemoteDescription(offer)
    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)

    return SignalingOfferOut(
        session_id=session_id,
        sdp=pc.localDescription.sdp,
        type=pc.localDescription.type,
        ice_candidates=[],
    )

@router.get("/sessions/{session_id}/summary")
def get_session_summary(session_id: str):
    """Fetch the offline story generated in Stage 3."""
    repo = EventRepository(db_path=config.DB_PATH)
    try:
        summary = repo.get_session_summary(session_id)
        if not summary:
            raise HTTPException(status_code=404, detail="Session not found")
        
        # Parse JSON for frontend
        import json
        key_moments = []
        if summary.get("key_moments_json"):
            try:
                key_moments = json.loads(summary["key_moments_json"])
            except:
                pass
                
        return {
            "session_id": session_id,
            "status": summary["status"],
            "narrative": summary["narrative"],
            "key_moments": key_moments,
            "story_generated_at": summary["story_generated_at"]
        }
    finally:
        repo.close()
