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

type CaptionLog = { timestamp: string, source: string, text: string };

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
  const [captionHistory, setCaptionHistory] = useState<CaptionLog[]>([]);
  const [sidebarOpen, setSidebarOpen] = useState<boolean>(true);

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
    
    setCaptionHistory(prev => [{
      timestamp: new Date().toLocaleTimeString('en-US', { hour12: false }),
      source: source === "webcam" ? "CAM_01" : "SCREEN",
      text
    }, ...prev]);

    if (fadeTimerRef.current) clearTimeout(fadeTimerRef.current);
    fadeTimerRef.current = setTimeout(() => {
      setCaptionVisible(false);
    }, CAPTION_FADE_MS);
  }, [source]);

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
        display: "flex",
        flexDirection: "column",
        height: "100vh",
        background: "var(--bg-workspace)",
        color: "var(--text-primary)",
        overflow: "hidden"
      }}
    >
      {/* ── Global Top Header ── */}
      <header
        style={{
          display: "flex",
          alignItems: "center",
          height: 56,
          padding: "0 16px",
          background: "var(--bg-panel)",
          borderBottom: "1px solid var(--border-grid)",
          flexShrink: 0,
        }}
      >
        <button
          onClick={() => setSidebarOpen(!sidebarOpen)}
          style={{
            background: "transparent",
            border: "1px solid var(--border-grid)",
            borderRadius: 6,
            width: 36,
            height: 36,
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            cursor: "pointer",
            marginRight: 16
          }}
        >
          <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
            <div style={{ width: 16, height: 2, background: "var(--text-primary)" }} />
            <div style={{ width: 16, height: 2, background: "var(--text-primary)" }} />
            <div style={{ width: 16, height: 2, background: "var(--text-primary)" }} />
          </div>
        </button>
        <h1 style={{ margin: 0, fontSize: 16, fontWeight: 700 }}>
          👁️ WebRTC Vision Captioner Dashboard
        </h1>
        <div style={{ flex: 1 }} />
        <div
          style={{
            display: "flex",
            alignItems: "center",
            background: "rgba(34, 197, 94, 0.1)",
            padding: "4px 12px",
            borderRadius: 999,
            gap: 8,
          }}
        >
          <div
            style={{
              width: 8,
              height: 8,
              borderRadius: "50%",
              background: "var(--color-emerald)",
              boxShadow: "0 0 8px var(--color-emerald)",
              animation: "pulse 2s infinite"
            }}
          />
          <span style={{ fontFamily: "monospace", fontSize: 12, fontWeight: 700, color: "var(--color-emerald)", letterSpacing: "0.05em" }}>
            MODEL: ACTIVE
          </span>
        </div>
      </header>

      {/* ── Main Layout Body ── */}
      <div style={{ display: "flex", flex: 1, overflow: "hidden" }}>
        {/* Left Sidebar */}
        {sidebarOpen && (
          <aside
            style={{
              width: "18rem",
              background: "var(--bg-panel)",
              borderRight: "1px solid var(--border-grid)",
              display: "flex",
              flexDirection: "column",
              padding: 20,
              flexShrink: 0,
            }}
          >
            <div style={{ fontSize: 11, fontWeight: 700, color: "var(--text-secondary)", marginBottom: 12 }}>
              ACTIVE STREAMS
            </div>
            <div
              onClick={() => { if(!isActive && !isBusy) setSource("webcam"); }}
              style={{
                padding: "10px 12px",
                background: source === "webcam" ? "rgba(79, 70, 229, 0.08)" : "transparent",
                borderLeft: source === "webcam" ? "4px solid var(--color-indigo)" : "4px solid transparent",
                color: source === "webcam" ? "var(--color-indigo)" : "var(--text-primary)",
                fontWeight: source === "webcam" ? 600 : 400,
                cursor: isActive || isBusy ? "not-allowed" : "pointer",
                borderRadius: "0 6px 6px 0",
                marginBottom: 4,
                fontSize: 14
              }}
            >
              📹 Camera Feed 01 (Webcam)
            </div>
            <div
              onClick={() => { if(!isActive && !isBusy) setSource("screen"); }}
              style={{
                padding: "10px 12px",
                background: source === "screen" ? "rgba(79, 70, 229, 0.08)" : "transparent",
                borderLeft: source === "screen" ? "4px solid var(--color-indigo)" : "4px solid transparent",
                color: source === "screen" ? "var(--color-indigo)" : "var(--text-primary)",
                fontWeight: source === "screen" ? 600 : 400,
                cursor: isActive || isBusy ? "not-allowed" : "pointer",
                borderRadius: "0 6px 6px 0",
                fontSize: 14
              }}
            >
              🖥️ Web Browser Capture
            </div>

            <div style={{ flex: 1 }} />
            <button
              style={{
                background: "var(--bg-panel)",
                border: "1px solid var(--border-grid)",
                color: "var(--text-primary)",
                padding: "10px 16px",
                borderRadius: 8,
                fontWeight: 600,
                fontSize: 13,
                cursor: "pointer"
              }}
            >
              📥 Download Action Logs (.json)
            </button>
          </aside>
        )}

        {/* Right Content Area */}
        <div style={{ flex: 1, display: "flex", flexDirection: "column", padding: 24, overflowY: "auto", gap: 24 }}>
          
          {/* Central Video Theater */}
          <div style={{ display: "flex", flexDirection: "column", alignItems: "center" }}>
            <div
              id="video-container"
              style={{
                position: "relative",
                width: "100%",
                maxWidth: 960,
                aspectRatio: "16/9",
                background: "#0F172A",
                borderRadius: 16,
                overflow: "hidden",
                boxShadow: "0 4px 24px rgba(0,0,0,0.08)",
              }}
            >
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
              {!isActive && !isBusy && (
                <div
                  style={{
                    position: "absolute",
                    inset: 0,
                    display: "flex",
                    flexDirection: "column",
                    alignItems: "center",
                    justifyContent: "center",
                    color: "rgba(255,255,255,0.3)",
                    gap: 12,
                  }}
                >
                  <span style={{ fontSize: 48 }}>📹</span>
                  <span style={{ fontSize: 15, fontWeight: 500 }}>
                    Stream offline. Select a source and start feed.
                  </span>
                </div>
              )}
              <BoundingBoxOverlay boxes={liveBoxes} videoRef={videoRef} mirrored={source === "webcam"} />
              <CaptionOverlay caption={caption} objects={captionObjects} visible={captionVisible} fadeDurationMs={CAPTION_FADE_TRANSITION} reconnecting={reconnecting} />
            </div>

            {/* Controls Strip */}
            <div style={{ display: "flex", gap: 12, marginTop: 20 }}>
              <button
                onClick={start}
                disabled={isActive || isBusy}
                style={{
                  background: isActive || isBusy ? "#E2E8F0" : "var(--color-indigo)",
                  color: isActive || isBusy ? "#94A3B8" : "#fff",
                  border: "none",
                  padding: "10px 24px",
                  borderRadius: 8,
                  fontWeight: 600,
                  fontSize: 14,
                  cursor: isActive || isBusy ? "not-allowed" : "pointer",
                  transition: "background 0.2s"
                }}
              >
                Start Stream Feed
              </button>
              <button
                onClick={stop}
                disabled={!isActive && !isBusy}
                style={{
                  background: "var(--bg-panel)",
                  color: !isActive && !isBusy ? "#94A3B8" : "var(--text-primary)",
                  border: "1px solid",
                  borderColor: !isActive && !isBusy ? "#E2E8F0" : "#CBD5E1",
                  padding: "10px 24px",
                  borderRadius: 8,
                  fontWeight: 600,
                  fontSize: 14,
                  cursor: !isActive && !isBusy ? "not-allowed" : "pointer"
                }}
              >
                Pause Capture
              </button>
            </div>
          </div>

          {/* Historical Event Chronology */}
          <div
            style={{
              background: "var(--bg-panel)",
              borderRadius: 12,
              border: "1px solid var(--border-grid)",
              overflow: "hidden",
              display: "flex",
              flexDirection: "column",
              flex: 1,
              minHeight: 250
            }}
          >
            <div
              style={{
                background: "#F1F5F9",
                padding: "12px 20px",
                borderBottom: "1px solid var(--border-grid)",
                fontSize: 13,
                fontWeight: 700,
                color: "var(--text-primary)"
              }}
            >
              Real-Time Event Chronology
            </div>
            <div style={{ overflowY: "auto", flex: 1 }}>
              {captionHistory.length === 0 ? (
                <div style={{ padding: 32, textAlign: "center", color: "var(--text-secondary)", fontSize: 14 }}>
                  No historical events recorded yet.
                </div>
              ) : (
                captionHistory.map((log, i) => (
                  <div
                    key={i}
                    style={{
                      display: "flex",
                      alignItems: "center",
                      padding: "12px 20px",
                      background: i % 2 === 0 ? "var(--bg-panel)" : "var(--bg-workspace)",
                      borderBottom: "1px solid var(--border-grid)",
                      gap: 16
                    }}
                  >
                    <div
                      style={{
                        background: "#F1F5F9",
                        padding: "4px 10px",
                        borderRadius: 999,
                        fontFamily: "monospace",
                        fontSize: 12,
                        color: "var(--text-secondary)"
                      }}
                    >
                      [ {log.timestamp} ]
                    </div>
                    <div
                      style={{
                        fontFamily: "monospace",
                        fontSize: 12,
                        color: "var(--text-secondary)",
                        width: 60
                      }}
                    >
                      {log.source}
                    </div>
                    <div style={{ fontSize: 14, color: "var(--text-primary)", fontWeight: 500 }}>
                      {log.text}
                    </div>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>

        {/* Right Sidebar for Session Summary */}
        {status === "stopped" && (
          <SessionSummarySidebar
            sessionId={sessionId}
            serverBaseUrl={SERVER_BASE_URL}
          />
        )}
      </div>
      
      {/* Include the global pulse animation for the active badge */}
      <style>{`
        @keyframes pulse {
          0% { opacity: 1; transform: scale(1); }
          50% { opacity: 0.5; transform: scale(0.9); }
          100% { opacity: 1; transform: scale(1); }
        }
      `}</style>
    </div>
  );
}
