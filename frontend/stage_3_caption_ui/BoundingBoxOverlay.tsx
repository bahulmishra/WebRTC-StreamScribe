import React, { useEffect, useState } from "react";
import type { DetectionBox } from "./useCaptionWebSocket";

interface BoundingBoxOverlayProps {
  boxes: DetectionBox[];
  // Accept a nullable ref — App creates useRef<HTMLVideoElement | null>(null),
  // and React 18 types treat RefObject<T | null> as distinct from RefObject<T>.
  videoRef: React.RefObject<HTMLVideoElement | null>;
  mirrored: boolean; // if the video is flipped (e.g. webcam)
}

export function BoundingBoxOverlay({ boxes, videoRef, mirrored }: BoundingBoxOverlayProps) {
  const [videoDim, setVideoDim] = useState({ width: 640, height: 480 });

  // Read native video dimensions periodically in case they change
  useEffect(() => {
    const checkDim = setInterval(() => {
      if (videoRef.current && videoRef.current.videoWidth) {
        setVideoDim({
          width: videoRef.current.videoWidth,
          height: videoRef.current.videoHeight,
        });
      }
    }, 1000);
    return () => clearInterval(checkDim);
  }, [videoRef]);

  // If no boxes, don't render anything
  if (!boxes || boxes.length === 0) {
    return null;
  }

  return (
    <div
      style={{
        position: "absolute",
        top: 0,
        left: 0,
        right: 0,
        bottom: 0,
        pointerEvents: "none",
        overflow: "hidden",
        zIndex: 10,
      }}
    >
      {boxes.map((box, i) => {
        // Calculate percentages based on native video resolution
        const pctX = (box.bbox.x / videoDim.width) * 100;
        const pctY = (box.bbox.y / videoDim.height) * 100;
        const pctW = (box.bbox.w / videoDim.width) * 100;
        const pctH = (box.bbox.h / videoDim.height) * 100;

        // If video is mirrored, we must invert the X coordinate!
        const left = mirrored ? `${100 - pctX - pctW}%` : `${pctX}%`;

        return (
          <div
            key={i}
            style={{
              position: "absolute",
              left,
              top: `${pctY}%`,
              width: `${pctW}%`,
              height: `${pctH}%`,
              border: "2px solid #00ffcc",
              boxShadow: "0 0 4px rgba(0,0,0,0.5)",
              boxSizing: "border-box",
              transition: "all 0.1s linear", // smooth interpolation
            }}
          >
            <span
              style={{
                position: "absolute",
                top: -24,
                left: -2,
                background: "#00ffcc",
                color: "#000",
                fontSize: 12,
                fontWeight: "bold",
                padding: "2px 6px",
                whiteSpace: "nowrap",
                borderTopLeftRadius: 4,
                borderTopRightRadius: 4,
              }}
            >
              {box.label} {Math.round(box.confidence * 100)}%
            </span>
          </div>
        );
      })}
    </div>
  );
}
