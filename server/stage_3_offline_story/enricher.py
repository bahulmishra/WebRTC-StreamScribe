"""
server/stage_3_offline_story/enricher.py

Architecture §10.2 — Offline Enrichment Module [OPTIONAL].

Controlled by ENABLE_ENRICHMENT flag in env. When False, this module is
never instantiated and the pipeline goes directly:
    CAPTURING → GENERATING_STORY

When True, runs Florence-2 or BLIP-2 on the saved trigger-frame JPEGs to
produce richer captions than GIT-base. Overwrites caption fields in-place
(same SceneEvent schema — downstream reads event.caption regardless of
which model produced it).

Idempotency: queries WHERE status='pending' — safe to re-run if interrupted.
Already-enriched rows are automatically skipped.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List

from server.shared.env import config
from server.shared.storage.event_repository import EventRepository

logger = logging.getLogger(__name__)


class OfflineEnricher:
    """
    Architecture §10.2 — optional post-session caption enrichment.

    Florence-2 and BLIP-2 produce significantly more detailed descriptions
    than GIT-base (spatial relationships, attributes, context). Since
    enrichment runs post-session with no time pressure, CPU is acceptable.
    """

    def __init__(self, repo: EventRepository) -> None:
        self._repo = repo
        self._model_name: str = config.ENRICHMENT_MODEL.lower()
        self._processor = None
        self._model = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _load(self) -> None:
        """Lazy-load the enrichment model."""
        if self._model is not None:
            return

        from transformers import AutoProcessor, AutoModelForCausalLM   # deferred

        if self._model_name == "florence-2":
            hf_name = "microsoft/Florence-2-base"
        elif self._model_name == "blip-2":
            hf_name = "Salesforce/blip2-opt-2.7b"
        else:
            raise ValueError(f"Unknown ENRICHMENT_MODEL={self._model_name!r}")

        logger.info("OfflineEnricher: loading %s …", hf_name)
        self._processor = AutoProcessor.from_pretrained(hf_name, trust_remote_code=True)
        self._model = AutoModelForCausalLM.from_pretrained(
            hf_name, trust_remote_code=True
        )
        self._model.eval()
        logger.info("OfflineEnricher: %s loaded.", hf_name)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, session_id: str) -> None:
        """
        Enrich all pending events for the session.

        Args:
            session_id: Session to enrich.
        """
        if not config.ENABLE_ENRICHMENT:
            logger.info("OfflineEnricher: ENABLE_ENRICHMENT=False — skipping.")
            return

        import cv2  # deferred — only needed when enrichment actually runs

        events: List[Dict[str, Any]] = self._repo.get_pending_events(session_id)
        if not events:
            logger.info("OfflineEnricher: no pending events for session %s.", session_id)
            return

        self._load()

        enriched = 0
        for event in events:
            image_path = event.get("image_path")
            if not image_path:
                logger.debug(
                    "OfflineEnricher: skipping event %s — no image_path.", event["event_id"]
                )
                continue

            frame = cv2.imread(image_path)
            if frame is None:
                logger.warning(
                    "OfflineEnricher: cannot read JPEG at %s — skipping.", image_path
                )
                continue

            try:
                rich_caption = self._generate(frame, event.get("objects_json", "[]"))
            except Exception as exc:
                logger.error(
                    "OfflineEnricher: inference failed for event %s: %s",
                    event["event_id"],
                    exc,
                )
                continue

            self._repo.update_caption(
                event_id=event["event_id"],
                caption=rich_caption,
                source=self._model_name,
                status="enriched",
            )
            enriched += 1

        logger.info(
            "OfflineEnricher: enriched %d/%d events for session %s.",
            enriched,
            len(events),
            session_id,
        )

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _generate(self, frame, objects_json: str) -> str:
        """Run model inference on one BGR frame."""
        from PIL import Image
        import json

        pil = Image.fromarray(frame[:, :, ::-1])

        # Build a grounding prompt from YOLO objects.
        try:
            objects = json.loads(objects_json) if isinstance(objects_json, str) else objects_json
            labels = ", ".join(o["label"] for o in objects) if objects else ""
        except Exception:
            labels = ""

        prompt = f"Describe the scene in detail. Visible objects: {labels}." if labels else \
                 "Describe the scene in detail."

        inputs = self._processor(images=pil, text=prompt, return_tensors="pt")
        output_ids = self._model.generate(**inputs, max_new_tokens=60)
        text: str = self._processor.batch_decode(output_ids, skip_special_tokens=True)[0]
        return text.strip()
