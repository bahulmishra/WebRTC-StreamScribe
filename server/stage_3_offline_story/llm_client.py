"""
server/stage_3_offline_story/llm_client.py

Architecture §10.7 — Cloud LLM Client wrappers.

Provides thin, interchangeable wrappers for Gemini and OpenAI.
Selected at runtime by CLOUD_LLM_PROVIDER ('gemini' | 'openai').
Only plain text is ever sent — no images, no paths.
"""
from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from typing import Optional

from server.shared.env import config

logger = logging.getLogger(__name__)

# Retry configuration (§10.7).
_MAX_RETRIES = 3
_BASE_DELAY_S = 2.0


def _with_retry(fn, *args, **kwargs) -> str:
    """Exponential backoff retry for transient LLM API errors."""
    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            is_last = attempt == _MAX_RETRIES
            delay = _BASE_DELAY_S * (2 ** (attempt - 1))
            logger.warning(
                "LLM call failed (attempt %d/%d): %s%s",
                attempt,
                _MAX_RETRIES,
                exc,
                "" if is_last else f" — retrying in {delay:.1f}s",
            )
            if is_last:
                raise
            time.sleep(delay)
    raise RuntimeError("Unreachable")   # pragma: no cover


# ──────────────────────────────────────────────────────────────────────
# Base class
# ──────────────────────────────────────────────────────────────────────

class BaseLLMClient(ABC):
    """Common interface for all LLM provider wrappers."""

    @abstractmethod
    def complete(self, system_prompt: str, user_content: str) -> str:
        """Send a text-only request and return the response string."""


# ──────────────────────────────────────────────────────────────────────
# Gemini wrapper
# ──────────────────────────────────────────────────────────────────────

class GeminiClient(BaseLLMClient):
    """Wraps google-generativeai for Gemini Flash / Pro models."""

    def __init__(self, model: str, api_key: str) -> None:
        import google.generativeai as genai   # deferred
        genai.configure(api_key=api_key)
        self._model = genai.GenerativeModel(
            model_name=model,
            system_instruction=None,   # injected per-call via contents
        )
        self._model_name = model

    def complete(self, system_prompt: str, user_content: str) -> str:
        def _call() -> str:
            response = self._model.generate_content(
                [system_prompt, user_content]
            )
            return response.text.strip()

        return _with_retry(_call)


# ──────────────────────────────────────────────────────────────────────
# OpenAI wrapper
# ──────────────────────────────────────────────────────────────────────

class OpenAIClient(BaseLLMClient):
    """Wraps openai for GPT-4o-mini / GPT-4o models."""

    def __init__(self, model: str, api_key: str) -> None:
        from openai import OpenAI   # deferred
        self._client = OpenAI(api_key=api_key)
        self._model = model

    def complete(self, system_prompt: str, user_content: str) -> str:
        def _call() -> str:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                temperature=0.4,
            )
            return response.choices[0].message.content.strip()

        return _with_retry(_call)


# ──────────────────────────────────────────────────────────────────────
# Factory
# ──────────────────────────────────────────────────────────────────────

def build_llm_client() -> BaseLLMClient:
    """
    Create and return the correct LLM client based on CLOUD_LLM_PROVIDER.

    Raises:
        ValueError: if CLOUD_LLM_PROVIDER is not 'gemini' or 'openai'.
        RuntimeError: if the required API key is missing.
    """
    provider = config.CLOUD_LLM_PROVIDER.lower()
    model = config.CLOUD_LLM_MODEL

    if provider == "gemini":
        if not config.GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY is not set in .env")
        logger.info("LLM client: Gemini model=%s", model)
        return GeminiClient(model=model, api_key=config.GEMINI_API_KEY)

    if provider == "openai":
        if not config.OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY is not set in .env")
        logger.info("LLM client: OpenAI model=%s", model)
        return OpenAIClient(model=model, api_key=config.OPENAI_API_KEY)

    raise ValueError(
        f"Unknown CLOUD_LLM_PROVIDER={provider!r}. Must be 'gemini' or 'openai'."
    )
