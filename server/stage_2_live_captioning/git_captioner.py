"""
server/stage_2_live_captioning/git_captioner.py

Architecture §7.1 — GIT-base Captioner.

Wraps microsoft/git-base (HuggingFace Transformers) with prefix injection.
Single-image model — accepts exactly one image per inference call.

Prefix injection mechanism (§5.6):
    GIT generates text autoregressively. By providing the first tokens of the
    output sequence as input_ids to model.generate(), GIT is mathematically
    constrained to continue the sentence from that starting point.
    It CANNOT ignore the prefix.
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class GITCaptioner:
    """
    Architecture §7.1 — GIT-base captioner with text prefix injection.

    Lazy-loads the model on first use so the server starts fast even if
    model weights haven't been downloaded yet.
    """

    def __init__(self, model_name: str = "microsoft/git-base") -> None:
        self._model_name = model_name
        self._processor = None
        self._model = None
        self._loaded = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def load(self) -> None:
        """Download / load model weights. Call once before first caption."""
        if self._loaded:
            return

        from transformers import AutoProcessor, AutoModelForCausalLM  # deferred

        logger.info("Loading GIT-base from HuggingFace (%s) …", self._model_name)
        self._processor = AutoProcessor.from_pretrained(self._model_name)
        self._model = AutoModelForCausalLM.from_pretrained(self._model_name)
        self._model.eval()
        self._loaded = True
        logger.info("GIT-base loaded successfully.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def caption(self, frame: np.ndarray, prefix: str) -> str:
        """
        Generate a natural-language caption for one BGR numpy frame.

        Args:
            frame:  np.ndarray, shape (H, W, 3), BGR channel order.
            prefix: Natural-language prefix from TextPrefixBuilder.
                    Injected as forced start tokens — GIT continues from here.

        Returns:
            Caption string (never empty; falls back to YOLO-derived string
            if model fails).
        """
        if not self._loaded:
            self.load()

        try:
            return self._generate(frame, prefix)
        except Exception as exc:
            logger.error("GIT inference error: %s", exc)
            return f"{prefix}."   # graceful fallback — prefix itself is meaningful

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _generate(self, frame: np.ndarray, prefix: str) -> str:
        """Run the actual HuggingFace forward pass."""
        from PIL import Image  # deferred

        # Convert BGR numpy → RGB PIL (CLIP encoder expects RGB).
        pil_image = Image.fromarray(frame[:, :, ::-1])

        # Processor encodes both image pixels and prefix tokens.
        inputs = self._processor(
            images=pil_image,
            text=prefix,
            return_tensors="pt",
        )

        pixel_values = inputs["pixel_values"]
        input_ids = inputs.get("input_ids")

        # model.generate() with input_ids forces prefix as mandatory start.
        output_ids = self._model.generate(
            pixel_values=pixel_values,
            input_ids=input_ids,
            max_new_tokens=40,
        )

        # GIT returns the forced prefix tokens prepended to the generated
        # continuation. Slice them off so the caption isn't duplicated, then
        # re-attach the human-readable prefix once.
        prompt_len = input_ids.shape[1] if input_ids is not None else 0
        gen_ids = output_ids[:, prompt_len:]
        continuation: str = self._processor.batch_decode(
            gen_ids, skip_special_tokens=True
        )[0].strip()

        if continuation:
            caption = f"{prefix} {continuation}".strip() if prefix else continuation
        else:
            # Model produced nothing beyond the prefix — fall back to the
            # prefix itself so the caption is never empty (§7.1 contract).
            caption = f"{prefix}." if prefix else ""

        return caption
