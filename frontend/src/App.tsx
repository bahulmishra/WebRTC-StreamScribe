/**
 * frontend/src/App.tsx
 *
 * Smart Scene Captioning System — Main Application
 * Blueprint 2.5 — Architecture §3.1–§4.3
 *
 * Wires together all frontend stages:
 *   Stage 1: SourceSelector → WebcamSource / ScreenSource
 *   Stage 2: WebRTC PeerConnection + Signaling → server
 *   Stage 3: WebSocket caption stream → CaptionOverlay
 *
 * MOCK_MODE (server default):
 *   - Webcam/screen capture and WebRTC offer are attempted normally.
 *   - Server returns a placeholder SDP answer (no real aiortc negotiation).
 *   - Caption stream works fully via the mock Stage 2 worker.
 *
 * REAL MODE (MOCK_MODE=false on server):
 *   - Full WebRTC negotiation; aiortc decodes frames; YOLO runs; GIT captions.
 */

import React, {
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";

// Stage 1 — Capture
import { startWebcam } from "../stage_1_capture/WebcamSource";
import { startScreenShare } from "../stage_1_capture/ScreenSource";
import { SourceSelector } from "../stage_1_capture/SourceSelector";
import type { CaptureSource } from "../stage_1_capture/SourceSelector";
import type { CaptureResult } from "../stage_1_capture/WebcamSource";

// Stage 2 — WebRTC + Signaling
import { buildOffer } from "../stage_2_webrtc_signaling/peerConnection";
import { sendOffer, applyAnswer } from "../stage_2_webrtc_signaling/signalingClient";

import { CaptionOverlay } from "../stage_3_caption_ui/CaptionOverlay";
import { BoundingBoxOverlay } from "../stage_3_caption_ui/BoundingBoxOverlay";
import { SessionSummarySidebar } from "../stage_3_caption_ui/SessionSummarySidebar";
import { useCaptionWebSocket } from "../stage_3_caption_ui/useCaptionWebSocket";
import type { WsObject } from "../stage_3_caption_ui/CaptionOverlay";
import type { WsStatus, DetectionBox } from "../stage_3_caption_ui/useCaptionWebSocket";

// ──────────────────────────────────────────────────────────────────────
// Constants
// ──────────────────────────────────────────────────────────────────────

const SERVER_BASE_URL =
  (import.meta.env as Record<string, string>).VITE_SERVER_BASE_URL ??
  "http://localhost:8000";

const STUN_SERVER =
  (import.meta.env as Record<string, string>).VITE_STUN_SERVER ??
  "stun:stun.l.google.com:19302";

const CAPTION_FADE_MS = 5000;    // §3.4
const CAPTION_FADE_TRANSITION = CAPTION_FADE_MS / 4;  // CSS opacity transition

type AppStatus =
  | "idle"
  | "requesting-source"
  | "signaling"
  | "listening"
  | "stopping"
  | "stopped"
  | "error";

// ──────────────────────────────────────────────────────────────────────
// Status badge map
// ──────────────────────────────────────────────────────────────────────
const STATUS_LABEL: Record<AppStatus, string> = {
  idle: "Idle",
  "requesting-source": "Requesting camera access…",
  signaling: "Connecting to server…",
  listening: "Live",
  stopping: "Stopping…",
  stopped: "Stopped",
  error: "Error",
};

const STATUS_COLOR: Record<AppStatus, string> = {
  idle: "#888",
  "requesting-source": "#f5a623",
  signaling: "#f5a623",
  listening: "#27ae60",
  stopping: "#888",
  stopped: "#888",
  error: "#e74c3c",
};

// ──────────────────────────────────────────────────────────────────────
// Main App component
// ──────────────────────────────────────────────────────────────────────
export default function App() {
  // Session ID — persisted to localStorage so page refreshes resume the session.
  const [sessionId] = useState<string>(() => {
    const stored = localStorage.getItem("session_id");
    if (stored) return stored;
    const fresh = crypto.randomUUID();
    localStorage.setItem("session_id", fresh);
    return fresh;
  });

  const [status, setStatus] = useState<AppStatus>("idle");
  const [error, setError] = useState<string>("");
  const [source, setSource] = useState<CaptureSource>("webcam");

  // Caption state
  const [caption, setCaption] = useState<string>("");
  const [captionObjects, setCaptionObjects] = useState<WsObject[]>([]);
  const [captionVisible, setCaptionVisible] = useState<boolean>(false);
  const [liveBoxes, setLiveBoxes] = useState<DetectionBox[]>([]);
  const [wsStatus, setWsStatus] = useState<WsStatus>("stopped");

  // WebRTC + stream refs
  const pcRef = useRef<RTCPeerConnection | null>(null);
  const captureRef = useRef<CaptureResult | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const fadeTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  // WebSocket enabled flag — drives useCaptionWebSocket.
  const [wsEnabled, setWsEnabled] = useState<boolean>(false);

  // ── Caption fade ─────────────────────────────────────────────────────
  const showCaption = useCallback((text: string, objects: WsObject[]) => {
    setCaption(text);
    setCaptionObjects(objects);
    setCaptionVisible(true);
    if (fadeTimerRef.current) clearTimeout(fadeTimerRef.current);
    fadeTimerRef.current = setTimeout(() => {
      setCaptionVisible(false);
    }, CAPTION_FADE_MS);
  }, []);

  // ── WebSocket hook ───────────────────────────────────────────────────
  const { disconnect: disconnectWs } = useCaptionWebSocket({
    serverBaseUrl: SERVER_BASE_URL,
    sessionId,
    enabled: wsEnabled,
    onCaption: showCaption,
    onDetections: setLiveBoxes,
    onStatusChange: setWsStatus,
  });

  // ── Capture cleanup helper ───────────────────────────────────────────
  const releaseCapture = useCallback(() => {
    captureRef.current?.stop();
    captureRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    pcRef.current?.close();
    pcRef.current = null;
  }, []);

  // ── Stop session ─────────────────────────────────────────────────────
  // Defined before start() so start() can list it as a dependency (it calls
  // stop() from the screen-share onEnded callback).
  const stop = useCallback(() => {
    setStatus("stopping");
    setWsEnabled(false);
    disconnectWs();
    releaseCapture();
    if (fadeTimerRef.current) clearTimeout(fadeTimerRef.current);
    setCaptionVisible(false);
    setStatus("stopped");
  }, [disconnectWs, releaseCapture]);

  // ── Start session ────────────────────────────────────────────────────
  const start = useCallback(async () => {
    setError("");
    setStatus("requesting-source");

    // Stage 1: acquire MediaStream.
    let capture: CaptureResult;
    try {
      if (source === "webcam") {
        capture = await startWebcam();
      } else {
        capture = await startScreenShare(() => {
          // Browser stop-sharing button — treat as user stopping session.
          stop();
        });
      }
    } catch (err) {
      setError(`Could not access ${source}: ${String(err)}`);
      setStatus("error");
      return;
    }

    captureRef.current = capture;

    // Show local preview.
    if (videoRef.current) {
      videoRef.current.srcObject = capture.stream;
      videoRef.current.play().catch(() => {/* autoplay policy — not fatal */});
    }

    // Stage 2: build WebRTC offer + signaling.
    setStatus("signaling");
    try {
      const { pc, payload } = await buildOffer(
        capture.stream,
        sessionId,
        STUN_SERVER
      );
      pcRef.current = pc;

      const answer = await sendOffer(SERVER_BASE_URL, payload);
      await applyAnswer(pc, answer);
    } catch (err) {
      if (err === "SESSION_ENDED") {
        console.log("Session already ended on server. Generating new session...");
        const fresh = crypto.randomUUID();
        localStorage.setItem("session_id", fresh);
        window.location.reload();
        return;
      }
      // Non-fatal in MOCK_MODE — captions still work over WebSocket.
      console.warn("WebRTC signaling error (acceptable in MOCK_MODE):", err);
    }

    // Stage 3: start WebSocket caption stream.
    setWsEnabled(true);
    setStatus("listening");
  }, [source, sessionId, stop]);

  // ── New session ──────────────────────────────────────────────────────
  const newSession = useCallback(() => {
    stop();
    const fresh = crypto.randomUUID();
    localStorage.setItem("session_id", fresh);
    // Reload page to reset all state with new session_id.
    window.location.reload();
  }, [stop]);

  // Cleanup on unmount.
  useEffect(() => {
    return () => {
      releaseCapture();
      if (fadeTimerRef.current) clearTimeout(fadeTimerRef.current);
    };
  }, [releaseCapture]);

  // ── Derived display values ────────────────────────────────────────────
  const isActive = status === "listening";
  const isBusy = status === "requesting-source" || status === "signaling" || status === "stopping";
  const reconnecting = wsStatus === "reconnecting";

  // ──────────────────────────────────────────────────────────────────────
  // Render
  // ──────────────────────────────────────────────────────────────────────
  return (
    <div
      style={{
        fontFamily: "'Inter', system-ui, -apple-system, sans-serif",
        minHeight: "100vh",
        background: "#0f1117",
        color: "#e8e8e8",
        display: "flex",
      }}
    >
      <div style={{ flex: 1, padding: "24px 20px", boxSizing: "border-box", overflowY: "auto" }}>
        {/* ── Header ─────────────────────────────────────────────────── */}
        <header style={{ maxWidth: 860, margin: "0 auto 24px" }}>
        <h1
          style={{
            margin: 0,
            fontSize: 22,
            fontWeight: 700,
            letterSpacing: "-0.02em",
          }}
        >
          🎬 Smart Scene Captioning
        </h1>
        <p style={{ margin: "4px 0 0", fontSize: 13, color: "#666" }}>
          Blueprint 2.5 · Local GIT-base + Cloud LLM narrative
        </p>
      </header>

      <main style={{ maxWidth: 860, margin: "0 auto" }}>
        {/* ── Control bar ──────────────────────────────────────────── */}
        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            gap: 12,
            alignItems: "center",
            marginBottom: 20,
          }}
        >
          {/* Source toggle */}
          <SourceSelector
            value={source}
            onChange={setSource}
            disabled={isActive || isBusy}
          />

          {/* Action buttons */}
          <div style={{ display: "flex", gap: 8, marginLeft: "auto" }}>
            <button
              id="btn-start"
              onClick={start}
              disabled={isActive || isBusy}
              style={btnStyle(isActive || isBusy, "#1a73e8")}
            >
              ▶ Start
            </button>
            <button
              id="btn-stop"
              onClick={stop}
              disabled={!isActive && !isBusy}
              style={btnStyle(!isActive && !isBusy, "#e8433a")}
            >
              ■ Stop
            </button>
            <button
              id="btn-new-session"
              onClick={newSession}
              title="Start a new session (new session_id)"
              style={btnStyle(false, "#555")}
            >
              ↺ New
            </button>
          </div>
        </div>

        {/* ── Status row ───────────────────────────────────────────── */}
        <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 16 }}>
          <span
            id="status-dot"
            style={{
              display: "inline-block",
              width: 10,
              height: 10,
              borderRadius: "50%",
              background: STATUS_COLOR[status],
              flexShrink: 0,
              boxShadow: isActive ? `0 0 6px ${STATUS_COLOR[status]}` : "none",
              transition: "background 0.3s ease",
            }}
          />
          <span id="status-label" style={{ fontSize: 13, color: "#aaa" }}>
            {STATUS_LABEL[status]}
            {reconnecting && (
              <span style={{ color: "#f5a623", marginLeft: 8 }}>
                (WebSocket reconnecting…)
              </span>
            )}
          </span>

          {/* Session ID badge */}
          <span
            title="Session ID"
            style={{
              marginLeft: "auto",
              fontFamily: "monospace",
              fontSize: 11,
              color: "#444",
              maxWidth: 220,
              overflow: "hidden",
              textOverflow: "ellipsis",
              whiteSpace: "nowrap",
            }}
          >
            {sessionId}
          </span>
        </div>

        {/* ── Error message ─────────────────────────────────────────── */}
        {status === "error" && error && (
          <div
            id="error-banner"
            style={{
              background: "#2d1315",
              border: "1px solid #5c1e22",
              borderRadius: 8,
              padding: "10px 16px",
              marginBottom: 16,
              fontSize: 13,
              color: "#f08080",
            }}
          >
            ⚠ {error}
          </div>
        )}

        {/* ── Video + Caption ───────────────────────────────────────── */}
        <div
          id="video-container"
          style={{
            position: "relative",
            width: "100%",
            aspectRatio: "16/9",
            background: "#1a1d24",
            borderRadius: 16,
            overflow: "hidden",
            border: "1px solid #2a2d35",
            boxShadow: "0 4px 32px rgba(0,0,0,0.5)",
          }}
        >
          {/* Local video preview */}
          <video
            id="local-video"
            ref={videoRef}
            muted
            playsInline
            autoPlay
            style={{
              width: "100%",
              height: "100%",
              objectFit: "cover",
              display: "block",
              transform: source === "webcam" ? "scaleX(-1)" : "none",
            }}
          />

          {/* Idle / stopped placeholder */}
          {!isActive && !isBusy && (
            <div
              style={{
                position: "absolute",
                inset: 0,
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                justifyContent: "center",
                color: "#444",
                gap: 8,
              }}
            >
              <span style={{ fontSize: 40 }}>📷</span>
              <span style={{ fontSize: 14 }}>
                Select a source and click Start
              </span>
            </div>
          )}

          {/* Live YOLO Bounding Boxes */}
          <BoundingBoxOverlay
            boxes={liveBoxes}
            videoRef={videoRef}
            mirrored={source === "webcam"}
          />

          {/* Caption overlay */}
          <CaptionOverlay
            caption={caption}
            objects={captionObjects}
            visible={captionVisible}
            fadeDurationMs={CAPTION_FADE_TRANSITION}
            reconnecting={reconnecting}
          />
        </div>

        {/* ── Footer info ───────────────────────────────────────────── */}
        <p style={{ fontSize: 11, color: "#444", marginTop: 12 }}>
          Captions from <code>microsoft/git-base</code> · Fades after{" "}
          {CAPTION_FADE_MS / 1000}s · Auto-reconnects on WS drop
        </p>
      </main>
      </div>

      {/* ── Sidebar ───────────────────────────────────────────────── */}
      {status === "stopped" && (
        <SessionSummarySidebar
          sessionId={sessionId}
          serverBaseUrl={SERVER_BASE_URL}
        />
      )}
    </div>
  );
}

// ── Button style helper ────────────────────────────────────────────────
function btnStyle(disabled: boolean, color: string): React.CSSProperties {
  return {
    padding: "8px 18px",
    background: disabled ? "#222" : color,
    color: disabled ? "#555" : "#fff",
    border: "none",
    borderRadius: 8,
    cursor: disabled ? "not-allowed" : "pointer",
    fontWeight: 600,
    fontSize: 13,
    transition: "background 0.15s ease, opacity 0.15s ease",
    opacity: disabled ? 0.6 : 1,
  };
}
