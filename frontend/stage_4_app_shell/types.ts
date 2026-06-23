// frontend/stage_4_app_shell/types.ts
// Shared TypeScript types for the Smart Scene Captioning System

export type CaptionSource = "git-base" | "florence-2" | "blip-2";

export interface SceneEvent {
  event_id: string;
  session_id: string;
  timestamp: string;          // ISO-8601
  duration_s: number | null;
  caption: string;
  caption_source: CaptionSource;
  status: "pending" | "enriched";
  objects_json: string;       // serialised LeanObject[]
  image_path: string | null;
}

export interface LeanObject {
  label: string;
  action: "appeared" | "disappeared" | "changed";
  confidence: number;
}

export type AppStatus = "idle" | "starting" | "listening" | "stopped" | "error";
