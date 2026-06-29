/**
 * frontend/stage_3_caption_ui/useCaptionWebSocket.ts
 *
 * Architecture §3.4 / §4.3 — WebSocket hook for caption streaming.
 *
 * Manages the full WS lifecycle:
 *   - Connect → subscribe with session_id → receive CaptionEvent JSON
 *   - Auto-reconnect with RECONNECT_DELAY_MS unless userStopped=true
 *   - Calls onCaption() on each accepted caption message
 *   - Exposes connection status to the parent component
 */

import { useCallback, useEffect, useRef } from "react";
import type { WsObject } from "./CaptionOverlay";

export type WsStatus = "connecting" | "connected" | "reconnecting" | "stopped" | "error";

export interface DetectionBox {
  label: string;
  confidence: number;
  bbox: { x: number; y: number; w: number; h: number };
}

interface UseCaptionWebSocketOptions {
  serverBaseUrl: string;
  sessionId: string;
  enabled: boolean;                         // start/stop externally
  reconnectDelayMs?: number;                // default 2500ms
  onCaption: (caption: string, objects: WsObject[]) => void;
  onDetections?: (boxes: DetectionBox[]) => void;
  onStatusChange: (status: WsStatus) => void;
}

/**
 * React hook that manages a persistent WebSocket connection to /captions.
 *
 * @param options See UseCaptionWebSocketOptions
 * @returns disconnect() function to close the socket imperatively
 */
export function useCaptionWebSocket(options: UseCaptionWebSocketOptions) {
  const {
    serverBaseUrl,
    sessionId,
    enabled,
    reconnectDelayMs = 2500,
    onCaption,
    onDetections,
    onStatusChange,
  } = options;

  const wsRef = useRef<WebSocket | null>(null);
  const reconnectTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const userStoppedRef = useRef<boolean>(false);

  const clearTimers = useCallback(() => {
    if (reconnectTimerRef.current) {
      clearTimeout(reconnectTimerRef.current);
      reconnectTimerRef.current = null;
    }
  }, []);

  const connect = useCallback(() => {
    // Close any existing connection cleanly before opening a new one.
    if (wsRef.current) {
      wsRef.current.onclose = null;
      wsRef.current.close();
      wsRef.current = null;
    }

    const wsUrl =
      serverBaseUrl.replace(/^http/, "ws") + "/captions";

    onStatusChange("connecting");
    const ws = new WebSocket(wsUrl);
    wsRef.current = ws;

    ws.onopen = () => {
      // Architecture §4.3: first message must subscribe to session_id.
      ws.send(JSON.stringify({ session_id: sessionId }));
      onStatusChange("connected");
    };

    ws.onmessage = (evt) => {
      try {
        const data = JSON.parse(String(evt.data));
        if (data.type === "caption" && data.caption) {
          onCaption(data.caption, data.objects ?? []);
        } else if (data.type === "detections" && data.boxes && onDetections) {
          onDetections(data.boxes);
        }
        // type === "error" are informational — ignore in UI.
      } catch {
        // Ignore malformed frames.
      }
    };

    ws.onerror = () => {
      onStatusChange("error");
    };

    ws.onclose = () => {
      wsRef.current = null;
      if (userStoppedRef.current) {
        onStatusChange("stopped");
        return;
      }
      // Auto-reconnect — architecture §3.4.
      onStatusChange("reconnecting");
      reconnectTimerRef.current = setTimeout(() => {
        if (!userStoppedRef.current) connect();
      }, reconnectDelayMs);
    };
  }, [serverBaseUrl, sessionId, reconnectDelayMs, onCaption, onStatusChange]);

  const disconnect = useCallback(() => {
    userStoppedRef.current = true;
    clearTimers();
    if (wsRef.current) {
      wsRef.current.onclose = null;
      wsRef.current.close();
      wsRef.current = null;
    }
    onStatusChange("stopped");
  }, [clearTimers, onStatusChange]);

  // React to enabled changes. connect/disconnect are memoized (useCallback),
  // so including them keeps the subscribe handshake bound to the current
  // sessionId/serverBaseUrl instead of a stale closure.
  useEffect(() => {
    if (enabled) {
      userStoppedRef.current = false;
      connect();
    } else {
      disconnect();
    }
  }, [enabled, connect, disconnect]);

  // Cleanup on unmount.
  useEffect(() => {
    return () => {
      userStoppedRef.current = true;
      clearTimers();
      wsRef.current?.close();
    };
  }, [clearTimers]);

  return { disconnect };
}
