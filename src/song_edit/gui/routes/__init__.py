"""song-edit Studio FastAPI 路由子包。"""
from __future__ import annotations

from . import agent, arrange, midi, models, songs, versions

ALL_ROUTERS = (
    songs.router,
    midi.router,
    arrange.router,
    versions.router,
    agent.router,
)

__all__ = [
    "ALL_ROUTERS",
    "agent",
    "arrange",
    "midi",
    "models",
    "songs",
    "versions",
]
