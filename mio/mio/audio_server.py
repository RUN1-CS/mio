"""Tiny HTTP server that hands generated speech clips to Home Assistant media players."""
from __future__ import annotations

import logging
import secrets
import time

from aiohttp import web

from .config import AudioServerConfig

log = logging.getLogger(__name__)


class ClipStore:
    def __init__(self, ttl_s: float) -> None:
        self._ttl = ttl_s
        self._clips: dict[str, tuple[float, bytes]] = {}

    def add(self, wav: bytes) -> str:
        self._purge()
        clip_id = secrets.token_urlsafe(16)
        self._clips[clip_id] = (time.monotonic() + self._ttl, wav)
        return clip_id

    def get(self, clip_id: str) -> bytes | None:
        item = self._clips.get(clip_id)
        if item is None or item[0] < time.monotonic():
            return None
        return item[1]

    def _purge(self) -> None:
        now = time.monotonic()
        for key in [k for k, (exp, _) in self._clips.items() if exp < now]:
            del self._clips[key]


async def start_audio_server(cfg: AudioServerConfig, store: ClipStore) -> web.AppRunner:
    async def health(_: web.Request) -> web.Response:
        return web.json_response({"status": "ok"})

    async def clip(request: web.Request) -> web.Response:
        data = store.get(request.match_info["clip_id"])
        if data is None:
            raise web.HTTPNotFound()
        return web.Response(
            body=data,
            content_type="audio/wav",
            headers={"Access-Control-Allow-Origin": "*", "Cache-Control": "no-store"},
        )

    app = web.Application()
    app.router.add_get("/health", health)
    app.router.add_get("/audio/{clip_id}.wav", clip)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    await web.TCPSite(runner, cfg.host, cfg.port).start()
    log.info("Audio server listening on %s:%s (public URL %s)", cfg.host, cfg.port, cfg.public_url)
    return runner