"""
server/stage_3_offline_story/llm_orchestrator.py

Architecture §10.7 — LLM Orchestrator.

Manages the cloud LLM call(s) that produce the final session narrative.

Single-chunk path (common — sessions under ~1 hour):
    One MAP call with the full event list → narrative paragraph.

Multi-chunk path (long sessions):
    N MAP calls in parallel (ThreadPoolExecutor) — one per chunk.
    One REDUCE call combining all segment summaries → final narrative.

Privacy guarantee: only plain text (captions + object labels) is sent.
No images, no image paths, no raw video data.
"""
from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List

from server.stage_3_offline_story.llm_client import BaseLLMClient

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────
# Prompt templates (architecture §10.7)
# ──────────────────────────────────────────────────────────────────────

_MAP_SYSTEM_PROMPT = (
    "You receive a chronological JSON array of scene events. "
    "Each event has a timestamp, duration_s, detected objects with actions "
    "(ground truth — do not contradict), and a caption (descriptive color — "
    "may be imprecise). Write one coherent paragraph narrating this segment. "
    "Do not invent details not supported by either source."
)

_REDUCE_SYSTEM_PROMPT = (
    "You receive ordered paragraph summaries of consecutive segments from "
    "the same camera session. Combine into a single flowing narrative. "
    "Preserve chronological order. Remove redundant transitions. "
    "Do not repeat information."
)


class LLMOrchestrator:
    """
    Architecture §10.7 — MAP / REDUCE narrative generation.
    """

    def __init__(self, llm_client: BaseLLMClient) -> None:
        self._llm = llm_client

    def generate(self, chunks: List[List[Dict[str, Any]]]) -> str:
        """
        Generate the final narrative from pre-built LLM-facing payload chunks.

        Args:
            chunks: Output of PayloadSchemaBuilder.build() — list of event
                    chunks, each a list of clean LLM-facing dicts.

        Returns:
            Final narrative string.
        """
        if not chunks or not any(chunks):
            return "No events were captured during this session."

        try:
            if len(chunks) == 1:
                return self._map_call(chunks[0])
            return self._map_reduce(chunks)
        except Exception as exc:
            logger.warning(
                "Cloud LLM generation failed (%s) — using local chronological narrative fallback.", exc
            )
            return self._generate_local_fallback(chunks)

    def _generate_local_fallback(self, chunks: List[List[Dict[str, Any]]]) -> str:
        """Fallback local narrative summarizer when Cloud LLM API is unavailable or unauthenticated."""
        all_events = [e for chunk in chunks for e in chunk]
        if not all_events:
            return "No events were captured during this session."

        sentences = []
        for e in all_events:
            cap = e.get("caption", "").rstrip(".")
            if cap:
                sentences.append(f"{cap}.")

        if not sentences:
            return f"Session captured {len(all_events)} events chronologically."

        narrative = " ".join(sentences)
        return f"Chronological Session Narrative: {narrative}"

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _map_call(self, events: List[Dict[str, Any]]) -> str:
        """Single MAP call for one chunk."""
        user_content = json.dumps(events, indent=2, default=str)
        result = self._llm.complete(
            system_prompt=_MAP_SYSTEM_PROMPT,
            user_content=user_content,
        )
        logger.info("LLMOrchestrator: MAP call complete (%d events).", len(events))
        return result

    def _map_reduce(self, chunks: List[List[Dict[str, Any]]]) -> str:
        """Parallel MAP → serial REDUCE for multi-chunk sessions."""
        segment_summaries: List[str] = [""] * len(chunks)

        # Parallel MAP calls — one per chunk.
        with ThreadPoolExecutor(max_workers=min(len(chunks), 4)) as executor:
            future_to_idx = {
                executor.submit(self._map_call, chunk): idx
                for idx, chunk in enumerate(chunks)
            }
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    segment_summaries[idx] = future.result()
                except Exception as exc:
                    logger.error("LLMOrchestrator: MAP chunk %d failed: %s", idx, exc)
                    segment_summaries[idx] = f"[Segment {idx + 1} unavailable]"

        logger.info(
            "LLMOrchestrator: all %d MAP calls complete. Running REDUCE.", len(chunks)
        )

        # REDUCE: combine ordered summaries into one narrative.
        reduce_input = "\n\n".join(
            f"Segment {i + 1}:\n{s}" for i, s in enumerate(segment_summaries)
        )
        narrative = self._llm.complete(
            system_prompt=_REDUCE_SYSTEM_PROMPT,
            user_content=reduce_input,
        )
        logger.info("LLMOrchestrator: REDUCE call complete.")
        return narrative
