from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI

from server.shared.storage.event_repository import EventRepository


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    # Ensure DB schema exists at startup.
    repo = EventRepository()
    repo.ensure_schema()
    yield
