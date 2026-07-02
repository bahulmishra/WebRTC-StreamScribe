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
        bottom: "8%",
        left: 0,
        right: 0,
        display: "flex",
        justifyContent: "center",
        pointerEvents: "none",
        userSelect: "none",
      }}
    >
      <div
        style={{
          background: "rgba(255, 255, 255, 0.7)",
          backdropFilter: "blur(12px)",
          WebkitBackdropFilter: "blur(12px)",
          padding: "12px 24px",
          borderRadius: 9999,
          display: "flex",
          alignItems: "center",
          gap: 12,
          boxShadow: "0 4px 12px rgba(0,0,0,0.1)",
          transition: `opacity ${fadeDurationMs}ms ease-out`,
          opacity: visible ? 1 : 0.5,
          maxWidth: "80%",
        }}
      >
        {/* Frame Tick */}
        <div
          style={{
            width: 8,
            height: 8,
            borderRadius: "50%",
            backgroundColor: "var(--color-indigo)",
            flexShrink: 0,
          }}
        />

        {/* AI LOG Label */}
        <div
          style={{
            fontSize: 10,
            fontWeight: 700,
            color: "var(--text-secondary)",
            backgroundColor: "rgba(0,0,0,0.05)",
            padding: "2px 6px",
            borderRadius: 4,
            textTransform: "uppercase",
            letterSpacing: "0.05em",
            flexShrink: 0,
          }}
        >
          AI LOG
        </div>

        {/* Caption text */}
        <div
          id="caption-text"
          style={{
            fontSize: 16,
            fontWeight: 700,
            color: "var(--text-primary)",
            lineHeight: 1.2,
            whiteSpace: "nowrap",
            overflow: "hidden",
            textOverflow: "ellipsis",
          }}
        >
          {caption || "Waiting for captions…"}
        </div>
      </div>
      
      {/* Reconnecting badge */}
      {reconnecting && (
        <div
          style={{
            position: "absolute",
            top: -30,
            background: "#f5a623",
            color: "#000",
            fontSize: 11,
            fontWeight: 700,
            padding: "2px 10px",
            borderRadius: 999,
            textTransform: "uppercase",
          }}
        >
          Reconnecting…
        </div>
      )}
    </div>
  );
}
