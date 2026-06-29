/**
 * frontend/stage_2_webrtc_signaling/signalingClient.ts
 *
 * Architecture §4.1 — Signaling HTTP client.
 *
 * Sends the WebRTC SDP offer to POST /signaling/offer and applies the
 * SDP answer returned by the server to the RTCPeerConnection.
 *
 * In MOCK_MODE (server default) the server returns a placeholder answer
 * without real aiortc negotiation — the PeerConnection will not actually
 * deliver media frames in that case, but the WebSocket caption stream
 * works normally.
 */

import type { SignalingPayload } from "./peerConnection";

export interface SignalingAnswer {
  session_id: string;
  sdp: string;
  type: string;
  ice_candidates: RTCIceCandidateInit[];
}

export type SignalingError =
  | "SERVER_UNREACHABLE"
  | "SERVER_ERROR"
  | "BAD_RESPONSE";

/**
 * POST the SDP offer to the server signaling endpoint and return the answer.
 *
 * @param serverBaseUrl  e.g. "http://localhost:8000"
 * @param payload        SignalingPayload built by buildOffer()
 * @throws {SignalingError} string literal on failure
 */
export async function sendOffer(
  serverBaseUrl: string,
  payload: SignalingPayload
): Promise<SignalingAnswer> {
  let response: Response;
  try {
    response = await fetch(`${serverBaseUrl}/signaling/offer`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(payload),
    });
  } catch {
    throw "SERVER_UNREACHABLE" as SignalingError;
  }

  if (!response.ok) {
    if (response.status === 400) {
      const text = await response.text();
      if (text.includes("SESSION_ENDED")) {
        throw "SESSION_ENDED" as SignalingError;
      }
    }
    throw "SERVER_ERROR" as SignalingError;
  }

  let answer: SignalingAnswer;
  try {
    answer = (await response.json()) as SignalingAnswer;
  } catch {
    throw "BAD_RESPONSE" as SignalingError;
  }

  return answer;
}

/**
 * Apply the server's SDP answer to an RTCPeerConnection.
 *
 * @param pc      The same RTCPeerConnection passed to buildOffer().
 * @param answer  Server's SignalingAnswer from sendOffer().
 */
export async function applyAnswer(
  pc: RTCPeerConnection,
  answer: SignalingAnswer
): Promise<void> {
  // MOCK_MODE returns a placeholder answer ("v=0\nmock-answer\n") with no media
  // ("m=") line. Skip applying it — setRemoteDescription would reject on the
  // malformed SDP, and there is no real peer to negotiate with anyway.
  const validType = answer.type === "answer" || answer.type === "pranswer";
  if (!validType || !answer.sdp || !answer.sdp.includes("m=")) {
    return;
  }

  await pc.setRemoteDescription({
    type: answer.type as RTCSdpType,
    sdp: answer.sdp,
  });

  // Add any ICE candidates the server included in the answer.
  for (const candidate of answer.ice_candidates ?? []) {
    try {
      await pc.addIceCandidate(candidate);
    } catch {
      // Non-fatal — some candidates may be stale.
    }
  }
}
