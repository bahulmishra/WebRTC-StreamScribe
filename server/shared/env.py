from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable, Optional, TypeVar

T = TypeVar("T")


def _to_bool(v: str) -> bool:
    return v.strip().lower() in {"1", "true", "yes", "on"}


def get_setting(
    key: str,
    *,
    default: Any = None,
    cast: Optional[Callable[[Any], Any]] = None,
) -> Any:
    raw = os.getenv(key)
    if raw is None:
        value = default
    else:
        value = raw

    if cast is not None and value is not None:
        # Special-case bool from strings
        if cast is bool:
            return _to_bool(str(value))
        return cast(value)
    return value


@dataclass
class EnvConfig:
    APP_ENV: str
    SERVER_BASE_URL: str
    DB_PATH: str
    FRAMES_DIR: str
    # Stage 1 — Frame Ingestion (arch §5, §15)
    TARGET_FPS: int               # default 10  per §15
    YOLO_WEIGHTS: str
    GIT_MODEL: str
    YOLO_IMGSZ: int               # default 640; lower (e.g. 480/320) = faster YOLO on CPU
    GIT_MAX_NEW_TOKENS: int       # default 40; caption length cap
    GIT_QUANTIZE: bool            # default False; int8 dynamic-quant GIT on CPU (~40% faster, minor quality cost)
    YOLO_CONF_THRESHOLD: float    # default 0.4 per §5.3
    MOVEMENT_RATIO: float         # default 0.5 per §5.4
    DEBOUNCE_FRAMES: int          # default 3   per §5.4
    MISSING_FRAMES_TO_REMOVE: int # default 5   per §5.4
    # Stage 2 — Hot Memory (arch §8)
    HOT_WINDOW_SIZE: int          # default 10  per §8
    # Stage 3 — Offline Story (arch §10)
    MERGE_WINDOW_S: float         # default 5.0 per §10.4
    MAX_EVENTS_PER_CHUNK: int     # default 80  per §10.5
    # Feature flags
    ENABLE_ENRICHMENT: bool
    ENRICHMENT_MODEL: str
    # Development / mock flag
    MOCK_MODE: bool               # True → signaling returns placeholder; Stage 2 uses mock worker
    # Network
    WEBSOCKET_CAPTIONS_PATH: str
    WEBRTC_STUN_SERVER: str
    # Cloud LLM
    CLOUD_LLM_PROVIDER: str
    CLOUD_LLM_MODEL: str
    GEMINI_API_KEY: str
    OPENAI_API_KEY: str
    # Web server
    FASTAPI_HOST: str
    FASTAPI_PORT: int


_REQUIRED_KEYS = [
    "DB_PATH",
    "FRAMES_DIR",
    "YOLO_WEIGHTS",
    "CLOUD_LLM_PROVIDER",
    "CLOUD_LLM_MODEL",
    "FASTAPI_HOST",
    "FASTAPI_PORT",
]


def load_config() -> EnvConfig:
    """Load and validate all settings. Raises RuntimeError for missing required keys."""
    for key in _REQUIRED_KEYS:
        if os.getenv(key) is None:
            raise RuntimeError(f"Required environment variable '{key}' is not set.")
    return EnvConfig(
        APP_ENV=get_setting("APP_ENV", default="development"),
        SERVER_BASE_URL=get_setting("SERVER_BASE_URL", default="http://localhost:8000"),
        DB_PATH=get_setting("DB_PATH"),
        FRAMES_DIR=get_setting("FRAMES_DIR"),
        # Stage 1 — defaults match architecture §15 exactly
        TARGET_FPS=get_setting("TARGET_FPS", default=10, cast=int),
        YOLO_WEIGHTS=get_setting("YOLO_WEIGHTS"),
        GIT_MODEL=get_setting("GIT_MODEL", default="microsoft/git-base"),
        YOLO_IMGSZ=get_setting("YOLO_IMGSZ", default=640, cast=int),
        GIT_MAX_NEW_TOKENS=get_setting("GIT_MAX_NEW_TOKENS", default=40, cast=int),
        GIT_QUANTIZE=get_setting("GIT_QUANTIZE", default=False, cast=bool),
        YOLO_CONF_THRESHOLD=get_setting("YOLO_CONF_THRESHOLD", default=0.4, cast=float),
        MOVEMENT_RATIO=get_setting("MOVEMENT_RATIO", default=0.5, cast=float),
        DEBOUNCE_FRAMES=get_setting("DEBOUNCE_FRAMES", default=3, cast=int),
        MISSING_FRAMES_TO_REMOVE=get_setting("MISSING_FRAMES_TO_REMOVE", default=5, cast=int),
        # Stage 2 — defaults match architecture §8
        HOT_WINDOW_SIZE=get_setting("HOT_WINDOW_SIZE", default=10, cast=int),
        # Stage 3 — defaults match architecture §10
        MERGE_WINDOW_S=get_setting("MERGE_WINDOW_S", default=5.0, cast=float),
        MAX_EVENTS_PER_CHUNK=get_setting("MAX_EVENTS_PER_CHUNK", default=80, cast=int),
        # Feature flags
        ENABLE_ENRICHMENT=get_setting("ENABLE_ENRICHMENT", default=False, cast=bool),
        ENRICHMENT_MODEL=get_setting("ENRICHMENT_MODEL", default="florence-2"),
        # Development flag — True by default so the server runs without GPU/WebRTC
        MOCK_MODE=get_setting("MOCK_MODE", default=True, cast=bool),
        # Network
        WEBSOCKET_CAPTIONS_PATH=get_setting("WEBSOCKET_CAPTIONS_PATH", default="/captions"),
        WEBRTC_STUN_SERVER=get_setting(
            "WEBRTC_STUN_SERVER", default="stun:stun.l.google.com:19302"
        ),
        # Cloud LLM
        CLOUD_LLM_PROVIDER=get_setting("CLOUD_LLM_PROVIDER"),
        CLOUD_LLM_MODEL=get_setting("CLOUD_LLM_MODEL"),
        GEMINI_API_KEY=get_setting("GEMINI_API_KEY", default=""),
        OPENAI_API_KEY=get_setting("OPENAI_API_KEY", default=""),
        # Web server
        FASTAPI_HOST=get_setting("FASTAPI_HOST"),
        FASTAPI_PORT=get_setting("FASTAPI_PORT", cast=int),
    )


# Module-level singleton — populated at import time after loading .env
try:
    from dotenv import load_dotenv as _load_dotenv

    _load_dotenv()
except ImportError:
    pass

config: EnvConfig = load_config()
