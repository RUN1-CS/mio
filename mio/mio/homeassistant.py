"""Home Assistant REST client: speaker discovery and media playback."""
from __future__ import annotations

import asyncio
import logging
from typing import Any

import aiohttp

from .config import HomeAssistantConfig

log = logging.getLogger(__name__)


class HomeAssistantError(Exception):
    pass


class HomeAssistant:
    def __init__(self, cfg: HomeAssistantConfig, http: aiohttp.ClientSession) -> None:
        self._http = http
        self._base = cfg.url.rstrip("/")
        self._headers = {"Authorization": f"Bearer {cfg.token}"}
        self._ssl: bool | None = None if cfg.verify_tls else False

    async def _call(self, method: str, path: str, body: Any = None) -> Any:
        try:
            async with self._http.request(
                method,
                f"{self._base}{path}",
                json=body,
                headers=self._headers,
                ssl=self._ssl,
                timeout=aiohttp.ClientTimeout(total=15),
            ) as r:
                if r.status >= 400:
                    raise HomeAssistantError(f"{method} {path} failed ({r.status}): {(await r.text())[:200]}")
                return await r.json(content_type=None)
        except (aiohttp.ClientError, TimeoutError) as exc:
            raise HomeAssistantError(f"Home Assistant request failed: {exc}") from exc

    async def states(self, domain: str | None = None) -> list[dict[str, Any]]:
        states = await self._call("GET", "/api/states")
        if domain:
            states = [s for s in states if s["entity_id"].startswith(f"{domain}.")]
        return states

    async def state(self, entity_id: str) -> str:
        return (await self._call("GET", f"/api/states/{entity_id}"))["state"]

    async def discover_speakers(self) -> list[dict[str, str]]:
        return [
            {
                "entity_id": s["entity_id"],
                "name": s.get("attributes", {}).get("friendly_name", s["entity_id"]),
                "state": s["state"],
            }
            for s in await self.states("media_player")
        ]

    async def play_media(self, entity_ids: list[str], url: str, enqueue: str | None = None) -> None:
        body: dict[str, Any] = {
            "entity_id": entity_ids,
            "media_content_id": url,
            "media_content_type": "music",
        }
        if enqueue:
            body["enqueue"] = enqueue
        await self._call("POST", "/api/services/media_player/play_media", body)

    async def wait_until_finished(self, entity_id: str, duration: float) -> None:
        """Wait until the player has started and then stopped playing; fall back to the clip length."""
        loop = asyncio.get_running_loop()
        started_at = loop.time()
        deadline = started_at + duration + 10
        seen_playing = False
        while loop.time() < deadline:
            state = await self.state(entity_id)
            if state in ("playing", "buffering"):
                seen_playing = True
            elif seen_playing:
                return
            elif loop.time() - started_at > 3:
                await asyncio.sleep(max(0.0, duration - 3))
                return
            await asyncio.sleep(0.2)