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
from typing import Any, List, Optional

import numpy as np

from server.shared.env import config

logger = logging.getLogger(__name__)


class GITCaptioner:
    """
    Architecture §7.1 — GIT-base captioner with text prefix injection.

    Lazy-loads the model on first use so the server starts fast even if
    model weights haven't been downloaded yet.

    Runs on CUDA with fp16 when a GPU is available (≈10–20× faster than CPU),
    falling back to CPU fp32 otherwise — no config or behavioural change on CPU.
    """

    def __init__(self, model_name: str = "microsoft/git-base-vatex") -> None:
        self._model_name = model_name
        self._processor = None
        self._model = None
        self._loaded = False
        self._device = "cpu"
        self._fp16 = False
        self._max_new_tokens = max(1, int(getattr(config, "GIT_MAX_NEW_TOKENS", 40)))

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def load(self) -> None:
        """Download / load model weights. Call once before first caption."""
        if self._loaded:
            return

        import torch  # deferred
        from transformers import AutoProcessor, AutoModelForCausalLM  # deferred

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._fp16 = self._device == "cuda"  # fp16 helps on GPU, hurts on CPU

        logger.info(
            "Loading GIT-base (%s) on %s%s …",
            self._model_name, self._device, " fp16" if self._fp16 else "",
        )
        self._processor = AutoProcessor.from_pretrained(self._model_name)
        dtype = torch.float16 if self._fp16 else None
        self._model = AutoModelForCausalLM.from_pretrained(self._model_name, torch_dtype=dtype)
        self._model.to(self._device)
        self._model.eval()

        # CPU-only int8 dynamic quantization (opt-in). Quantizes Linear layers
        # → ~40% faster on CPU at a minor caption-quality cost. Pointless on GPU
        # (fp16 is already faster), so gated on CPU + GIT_QUANTIZE.
        if self._device == "cpu" and getattr(config, "GIT_QUANTIZE", False):
            import torch.nn as nn
            self._model = torch.quantization.quantize_dynamic(
                self._model, {nn.Linear}, dtype=torch.qint8
            )
            logger.info("GIT-base int8 dynamic-quantized for CPU inference.")

        self._loaded = True
        logger.info("GIT-base loaded successfully on %s.", self._device)

    def warmup(self) -> None:
        """Run one dummy inference so the FIRST real caption isn't slowed by
        graph allocation / lazy CUDA init. Safe to call after load()."""
        if not self._loaded:
            self.load()
        try:
            dummy_frames = [np.zeros((224, 224, 3), dtype=np.uint8)] * 6
            self._generate(dummy_frames, "A")
        except Exception as exc:
            logger.debug("GITCaptioner warmup skipped: %s", exc)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def encode_image(self, frames: List[np.ndarray]) -> Any:
        """
        Run the 6 frames through the vision encoder to get a 1D visual embedding.
        
        Returns:
            embedding: torch.Tensor shape (768,) mean-pooled from all patch embeddings.
        """
        if not self._loaded:
            self.load()

        import torch
        from PIL import Image

        pil_images = [Image.fromarray(f[:, :, ::-1]) for f in frames]
        # Native 5D batching by passing [pil_images]
        inputs = self._processor(images=[pil_images], return_tensors="pt")
        
        pixel_values = inputs["pixel_values"].to(self._device)
            
        if self._fp16:
            pixel_values = pixel_values.half()

        with torch.inference_mode():
            # Pass the native 5D pixel values directly into the main model's git layer
            outputs = self._model.git(pixel_values=pixel_values)
            # This automatically handles the internal temporal sequence parsing safely!
            last_hidden_state = outputs.last_hidden_state 
            # Now mean-pool across the sequence dimension for your (768,) vector
            embedding = last_hidden_state.mean(dim=1).squeeze(0)
            
        return embedding

    def caption(self, frames: List[np.ndarray], prefix: str) -> str:
        """
        Generate a natural-language caption for a sequence of frames.

        Args:
            frames: List of np.ndarray, each shape (H, W, 3), BGR channel order.
            prefix: Natural-language prefix from TextPrefixBuilder.
                    Injected as forced start tokens — GIT continues from here.

        Returns:
            Caption string (never empty; falls back to YOLO-derived string
            if model fails).
        """
        if not self._loaded:
            self.load()

        try:
            return self._generate(frames, prefix)
        except Exception as exc:
            logger.error("GIT inference error: %s", exc)
            return f"{prefix}."   # graceful fallback — prefix itself is meaningful

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _generate(self, frames: List[np.ndarray], prefix: str) -> str:
        """Run the actual HuggingFace forward pass."""
        import torch  # deferred
        from PIL import Image  # deferred

        pil_images = [Image.fromarray(f[:, :, ::-1]) for f in frames]
        inputs = self._processor(
            images=[pil_images],
            text=prefix,
            return_tensors="pt",
        )
        pixel_values = inputs["pixel_values"].to(self._device)
        
        if self._fp16:
            pixel_values = pixel_values.half()
            
        input_ids = inputs.get("input_ids")

        if input_ids is not None:
            input_ids = input_ids.to(self._device)

        # model.generate() with input_ids forces prefix as mandatory start.
        # inference_mode() skips autograd bookkeeping — cheaper than no_grad.
        with torch.inference_mode():
            output_ids = self._model.generate(
                pixel_values=pixel_values,
                input_ids=input_ids,
                max_new_tokens=self._max_new_tokens,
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
