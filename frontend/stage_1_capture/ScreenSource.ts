/**
 * frontend/stage_1_capture/ScreenSource.ts
 *
 * Architecture §3.1 — Screen share capture via getDisplayMedia.
 *
 * Returns a MediaStream whose video track carries the user's screen or
 * application window. The "ended" event fires automatically when the
 * browser's native stop-sharing button is clicked.
 */

import type { CaptureResult, CaptureError } from "./WebcamSource";

function mapError(err: unknown): CaptureError {
  if (!(err instanceof DOMException)) return "UNKNOWN";
  if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError")
    return "PERMISSION_DENIED";
  if (err.name === "NotFoundError") return "NOT_FOUND";
  return "UNKNOWN";
}

/**
 * Request screen-share access and return a live MediaStream.
 *
 * @param onEnded  Called when the user stops sharing via the browser UI.
 * @throws {CaptureError} string literal on failure.
 */
export async function startScreenShare(
  onEnded?: () => void
): Promise<CaptureResult> {
  const constraints: DisplayMediaStreamOptions = {
    video: { frameRate: 10 },   // match TARGET_FPS default
    audio: false,
  };

  let stream: MediaStream;
  try {
    stream = await navigator.mediaDevices.getDisplayMedia(constraints);
  } catch (err) {
    throw mapError(err);
  }

  // Browser fires "ended" on the video track when the user clicks
  // the native stop-sharing button — propagate to the caller.
  const videoTrack = stream.getVideoTracks()[0];
  if (videoTrack && onEnded) {
    videoTrack.addEventListener("ended", onEnded, { once: true });
  }

  return {
    stream,
    stop: () => stream.getTracks().forEach((t) => t.stop()),
  };
}
