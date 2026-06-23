/**
 * frontend/stage_1_capture/WebcamSource.ts
 *
 * Architecture §3.1 — Webcam capture via getUserMedia.
 *
 * Returns a MediaStream with a single video track (no audio — audio is
 * irrelevant to the visual scene captioning pipeline).
 *
 * Stops any previously active stream when stop() is called or when
 * the component unmounts.
 */

export type CaptureError =
  | "PERMISSION_DENIED"
  | "NOT_FOUND"
  | "NOT_READABLE"
  | "UNKNOWN";

export interface CaptureResult {
  stream: MediaStream;
  stop: () => void;
}

function mapError(err: unknown): CaptureError {
  if (!(err instanceof DOMException)) return "UNKNOWN";
  if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError")
    return "PERMISSION_DENIED";
  if (err.name === "NotFoundError" || err.name === "DevicesNotFoundError")
    return "NOT_FOUND";
  if (err.name === "NotReadableError" || err.name === "TrackStartError")
    return "NOT_READABLE";
  return "UNKNOWN";
}

/**
 * Request webcam access and return a live MediaStream.
 *
 * @param deviceId  Optional camera deviceId (for multi-camera devices).
 * @throws {CaptureError} string literal on failure.
 */
export async function startWebcam(deviceId?: string): Promise<CaptureResult> {
  const constraints: MediaStreamConstraints = {
    video: deviceId ? { deviceId: { exact: deviceId } } : true,
    audio: false,
  };

  let stream: MediaStream;
  try {
    stream = await navigator.mediaDevices.getUserMedia(constraints);
  } catch (err) {
    throw mapError(err);
  }

  return {
    stream,
    stop: () => stream.getTracks().forEach((t) => t.stop()),
  };
}

/**
 * Enumerate available video input devices.
 * Returns an empty array when the browser blocks enumeration.
 */
export async function listCameras(): Promise<MediaDeviceInfo[]> {
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    return devices.filter((d) => d.kind === "videoinput");
  } catch {
    return [];
  }
}
