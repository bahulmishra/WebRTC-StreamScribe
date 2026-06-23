/**
 * frontend/stage_3_caption_ui/CaptionOverlay.tsx
 *
 * Architecture §3.4 — Caption overlay component.
 *
 * Displays the latest caption from Stage 2 over a video preview element.
 * Behaviour spec (§3.4):
 *   - Caption appears instantly on new message.
 *   - CSS opacity transition fades it out over CAPTION_FADE_MS milliseconds.
 *   - Object labels shown in a secondary line while caption is visible.
 *   - "Reconnecting…" badge shown during WS reconnect attempts.
 */

import React from "react";

export type WsObject = {
  track_id: number;
  label: string;
  action: "appeared" | "disappeared" | "changed";
  confidence: number;
};

interface CaptionOverlayProps {
  caption: string;
  objects: WsObject[];
  visible: boolean;         // opacity: 1 when true, 0 when false
  fadeDurationMs?: number;  // default 1250ms (¼ of CAPTION_FADE_MS=5000)
  reconnecting?: boolean;   // show reconnect badge
}

export function CaptionOverlay({
  caption,
  objects,
  visible,
  fadeDurationMs = 1250,
  reconnecting = false,
}: CaptionOverlayProps) {
  const objectSummary = objects.length
    ? objects.map((o) => `${o.label} (${o.action})`).join("  ·  ")
    : null;

  return (
    <div
      id="caption-overlay"
      style={{
        position: "absolute",
        bottom: 0,
        left: 0,
        right: 0,
        padding: "20px 24px 16px",
        background:
          "linear-gradient(to top, rgba(0,0,0,0.72) 60%, transparent)",
        pointerEvents: "none",
        userSelect: "none",
      }}
    >
      {/* Reconnecting badge */}
      {reconnecting && (
        <div
          id="reconnect-badge"
          style={{
            display: "inline-block",
            marginBottom: 10,
            background: "#f5a623",
            color: "#000",
            fontSize: 11,
            fontWeight: 700,
            padding: "2px 10px",
            borderRadius: 999,
            letterSpacing: "0.06em",
            textTransform: "uppercase",
          }}
        >
          Reconnecting…
        </div>
      )}

      {/* Caption text */}
      <div
        id="caption-text"
        style={{
          fontSize: 20,
          fontWeight: 600,
          color: "#fff",
          lineHeight: 1.35,
          textShadow: "0 1px 4px rgba(0,0,0,0.8)",
          transition: `opacity ${fadeDurationMs}ms ease-out`,
          opacity: visible ? 1 : 0.5,
        }}
      >
        {caption || (
          <span style={{ color: "rgba(255,255,255,0.35)", fontWeight: 400 }}>
            Waiting for captions…
          </span>
        )}
      </div>

      {/* Detected objects line */}
      {objectSummary && (
        <div
          id="objects-line"
          style={{
            marginTop: 6,
            fontSize: 12,
            color: "rgba(255,255,255,0.65)",
            fontFamily: "monospace",
            transition: `opacity ${fadeDurationMs}ms ease-out`,
            opacity: visible ? 1 : 0.5,
          }}
        >
          {objectSummary}
        </div>
      )}
    </div>
  );
}
