import React, { useEffect, useState } from "react";

interface SummaryData {
  status: string;
  narrative: string | null;
  key_moments: any[];
  story_generated_at: string | null;
}

interface SessionSummarySidebarProps {
  sessionId: string;
  serverBaseUrl: string;
  onClose?: () => void;
}

export function SessionSummarySidebar({ sessionId, serverBaseUrl, onClose }: SessionSummarySidebarProps) {
  const [data, setData] = useState<SummaryData | null>(null);
  const [error, setError] = useState<string | null>(null);
  
  useEffect(() => {
    let active = true;
    let timer: ReturnType<typeof setTimeout>;

    const poll = async () => {
      try {
        const res = await fetch(`${serverBaseUrl}/sessions/${sessionId}/summary`);
        if (!res.ok) {
          // 404 = not saved yet; any other non-ok is treated as transient and
          // retried rather than permanently stopping the poll.
          if (active) timer = setTimeout(poll, res.status === 404 ? 2000 : 3000);
          return;
        }

        const json: SummaryData = await res.json();
        if (active) setData(json);

        if (json.status === "story_failed") {
          if (active) setError("Story generation failed on the server.");
          return; // terminal — stop polling
        }

        // If story is not ready, keep polling.
        if (json.status !== "story_generated" && active) {
          timer = setTimeout(poll, 2500);
        }
      } catch (err) {
        // Transient network error — retry instead of giving up forever.
        if (active) timer = setTimeout(poll, 3000);
      }
    };

    poll();

    return () => {
      active = false;
      clearTimeout(timer);
    };
  }, [sessionId, serverBaseUrl]);

  return (
    <div
      style={{
        width: 320,
        minWidth: 320,
        background: "var(--bg-panel)",
        borderLeft: "1px solid var(--border-grid)",
        padding: 20,
        display: "flex",
        flexDirection: "column",
        height: "100%",
        boxSizing: "border-box",
        overflowY: "auto",
      }}
    >
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 20 }}>
        <h2 style={{ margin: 0, fontSize: 16, color: "var(--text-primary)" }}>Session Summary</h2>
        {onClose && (
          <button
            onClick={onClose}
            style={{
              background: "transparent",
              border: "none",
              color: "var(--text-secondary)",
              cursor: "pointer",
              fontSize: 18,
            }}
          >
            ×
          </button>
        )}
      </div>

      <div style={{ fontSize: 11, color: "#666", marginBottom: 16, fontFamily: "monospace" }}>
        {sessionId}
      </div>

      {error ? (
        <div style={{ color: "#e74c3c", fontSize: 13 }}>{error}</div>
      ) : !data || data.status !== "story_generated" ? (
        <div style={{ display: "flex", flexDirection: "column", gap: 12, alignItems: "center", marginTop: 40, color: "#888" }}>
          <div className="spinner" style={{
            width: 24, height: 24, border: "3px solid #333", borderTopColor: "#1a73e8", borderRadius: "50%", animation: "spin 1s linear infinite"
          }} />
          <span style={{ fontSize: 13 }}>Generating story via LLM...</span>
          <style>{`@keyframes spin { 100% { transform: rotate(360deg); } }`}</style>
        </div>
      ) : (
        <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
          {data.story_generated_at && (
            <div style={{ fontSize: 12, color: "#aaa" }}>
              <strong>Generated:</strong> {new Date(data.story_generated_at).toLocaleString()}
            </div>
          )}

          <div>
            <h3 style={{ fontSize: 13, color: "var(--color-indigo)", marginBottom: 8, textTransform: "uppercase", letterSpacing: 1 }}>Narrative</h3>
            <p style={{ fontSize: 14, color: "var(--text-primary)", lineHeight: 1.6, margin: 0 }}>
              {data.narrative || "No narrative generated."}
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
