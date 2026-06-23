/**
 * frontend/stage_1_capture/SourceSelector.tsx
 *
 * Architecture §3.1 — Source selection toggle component.
 *
 * Renders a two-button toggle (Webcam | Screen) that lets the user choose
 * the capture source before starting a session. Disabled while a session
 * is active (source cannot be changed mid-session).
 */

import React from "react";

export type CaptureSource = "webcam" | "screen";

interface SourceSelectorProps {
  value: CaptureSource;
  onChange: (source: CaptureSource) => void;
  disabled?: boolean;
}

export function SourceSelector({ value, onChange, disabled }: SourceSelectorProps) {
  const base: React.CSSProperties = {
    padding: "8px 20px",
    border: "1.5px solid #ccc",
    borderRadius: 8,
    cursor: disabled ? "not-allowed" : "pointer",
    fontWeight: 500,
    fontSize: 14,
    transition: "all 0.15s ease",
    outline: "none",
    opacity: disabled ? 0.55 : 1,
  };

  const active: React.CSSProperties = {
    ...base,
    background: "#1a73e8",
    color: "#fff",
    borderColor: "#1a73e8",
  };

  const inactive: React.CSSProperties = {
    ...base,
    background: "#fff",
    color: "#333",
  };

  return (
    <div
      id="source-selector"
      role="group"
      aria-label="Capture source"
      style={{ display: "flex", gap: 8 }}
    >
      <button
        id="btn-source-webcam"
        type="button"
        disabled={disabled}
        style={value === "webcam" ? active : inactive}
        onClick={() => onChange("webcam")}
        aria-pressed={value === "webcam"}
      >
        📷 Webcam
      </button>

      <button
        id="btn-source-screen"
        type="button"
        disabled={disabled}
        style={value === "screen" ? active : inactive}
        onClick={() => onChange("screen")}
        aria-pressed={value === "screen"}
      >
        🖥 Screen
      </button>
    </div>
  );
}
