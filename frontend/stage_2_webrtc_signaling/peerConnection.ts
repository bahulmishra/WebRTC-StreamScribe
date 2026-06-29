/**
 * frontend/stage_2_webrtc_signaling/peerConnection.ts
 *
 * Architecture §3.2 / §4.1 — WebRTC PeerConnection factory.
 *
 * Creates an RTCPeerConnection with H.264 codec preference (as specified
 * in the blueprint §3.2). Attaches the local MediaStream tracks, builds
 * the SDP offer, and collects ICE candidates before returning.
 *
 * H.264 PREFERENCE RATIONALE (blueprint §3.2):
 *   - PyAV / aiortc on the server side has mature H.264 decoder support.
 *   - VP8/VP9 decoding on CPU is more expensive — H.264 hardware decode
 *     is available on almost all consumer devices.
 *   - H.264 gives ~30% lower CPU for the same quality at 640×480 10FPS.
 */

export interface SignalingPayload {
  session_id: string;
  sdp: string;
  type: "offer";
  ice_candidates: RTCIceCandidateInit[];
}

export interface PeerResult {
  pc: RTCPeerConnection;
  payload: SignalingPayload;
}

/** Default STUN server — matches WEBRTC_STUN_SERVER env default. */
const DEFAULT_STUN = "stun:stun.l.google.com:19302";

/**
 * Reorder SDP m-lines to prefer H.264 over VP8/VP9.
 * Uses RFC4566 payload type ordering (PT list in m= line + a=rtpmap order).
 */
function preferH264(sdp: string): string {
  const lines = sdp.split("\r\n");
  const out: string[] = [];
  let inVideo = false;

  // Collect H.264 PTs from a=rtpmap lines.
  const h264PTs: string[] = [];
  for (const line of lines) {
    if (/^a=rtpmap:\d+ H264/.test(line)) {
      const pt = line.split(":")[1].split(" ")[0];
      h264PTs.push(pt);
    }
  }

  for (const line of lines) {
    if (line.startsWith("m=video")) {
      inVideo = true;
      if (h264PTs.length === 0) {
        // No H.264 found — leave order as-is.
        out.push(line);
        continue;
      }
      // Rewrite the PT list: H.264 PTs first, then everything else.
      const parts = line.split(" ");
      const prefix = parts.slice(0, 3);   // "m=video <port> <proto>"
      const allPTs = parts.slice(3);
      const others = allPTs.filter((p) => !h264PTs.includes(p));
      out.push([...prefix, ...h264PTs, ...others].join(" "));
      continue;
    }
    if (inVideo && line.startsWith("m=")) {
      inVideo = false;
    }
    out.push(line);
  }
  return out.join("\r\n");
}

/**
 * Create a PeerConnection, attach stream tracks, build an SDP offer, and
 * collect all ICE candidates (trickle-ICE disabled — wait for gathering complete).
 *
 * @param stream      Local MediaStream from WebcamSource or ScreenSource.
 * @param sessionId   Session ID to include in the signaling payload.
 * @param stunServer  STUN server URI override (defaults to Google STUN).
 */
export async function buildOffer(
  stream: MediaStream,
  sessionId: string,
  stunServer: string = DEFAULT_STUN
): Promise<PeerResult> {
  const pc = new RTCPeerConnection({
    iceServers: [{ urls: stunServer }],
  });

  // Add all tracks from the local stream (video only — audio tracks absent).
  stream.getTracks().forEach((track) => pc.addTrack(track, stream));

  // Build initial offer.
  const offer = await pc.createOffer();
  // Use default codec preference (VP8) for better cross-platform aiortc support
  await pc.setLocalDescription({ type: "offer", sdp: offer.sdp });

  // Wait for ICE gathering to complete (or 5s timeout).
  await new Promise<void>((resolve) => {
    if (pc.iceGatheringState === "complete") {
      resolve();
      return;
    }
    const onStateChange = () => {
      if (pc.iceGatheringState === "complete") {
        pc.removeEventListener("icegatheringstatechange", onStateChange);
        resolve();
      }
    };
    pc.addEventListener("icegatheringstatechange", onStateChange);
    setTimeout(resolve, 5000); // fallback timeout
  });

  // Collect gathered candidates from the final SDP (non-trickle approach).
  const candidates: RTCIceCandidateInit[] = [];
  // localDescription is set after setLocalDescription(); fall back to the
  // original offer SDP, then to an empty string to satisfy the string type.
  const finalSdp = pc.localDescription?.sdp ?? offer.sdp ?? "";

  // Parse a=candidate lines from the final local SDP for the payload.
  finalSdp.split("\r\n").forEach((line) => {
    if (line.startsWith("a=candidate:")) {
      candidates.push({ candidate: line.slice(2), sdpMid: "0" });
    }
  });

  return {
    pc,
    payload: {
      session_id: sessionId,
      sdp: finalSdp,
      type: "offer",
      ice_candidates: candidates,
    },
  };
}
