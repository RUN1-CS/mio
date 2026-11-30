"""Client for the Amadeus server: REST (auth, chats, account) and WebSocket (streamed chat)."""
from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from typing import Any

import aiohttp

from .config import AmadeusConfig

log = logging.getLogger(__name__)


class AmadeusError(Exception):
    pass


class _AuthExpired(Exception):
    pass


class AmadeusClient:
    def __init__(self, cfg: AmadeusConfig, http: aiohttp.ClientSession) -> None:
        self._cfg = cfg
        self._http = http
        self._base = cfg.base_url.rstrip("/")
        self._ws_url = self._base.replace("https://", "wss://", 1).replace("http://", "ws://", 1)
        self._token = ""
        self._model = cfg.model

    # ---- REST -------------------------------------------------------------

    async def wait_ready(self) -> None:
        """Poll GET /health until the server accepts requests."""
        deadline = asyncio.get_running_loop().time() + self._cfg.startup_timeout_s
        while True:
            try:
                async with self._http.get(f"{self._base}/health", timeout=aiohttp.ClientTimeout(total=5)) as r:
                    if r.status == 200:
                        return
            except (aiohttp.ClientError, TimeoutError):
                pass
            if asyncio.get_running_loop().time() > deadline:
                raise AmadeusError(f"Amadeus server not ready at {self._base}")
            await asyncio.sleep(2)

    async def login(self) -> dict[str, Any]:
        async with self._http.post(
            f"{self._base}/api/auth/login",
            json={"username": self._cfg.username, "password": self._cfg.password},
        ) as r:
            data = await r.json(content_type=None)
            if r.status != 200:
                raise AmadeusError(f"Login failed ({r.status}): {data.get('error', 'unknown error')}")
        self._token = data["token"]
        log.info("Logged in to Amadeus as %s", data["user"]["username"])
        return data["user"]

    async def _request(self, method: str, path: str, body: Any = None, retry: bool = True) -> Any:
        if not self._token:
            await self.login()
        async with self._http.request(
            method,
            f"{self._base}{path}",
            json=body,
            headers={"Authorization": f"Bearer {self._token}"},
        ) as r:
            if r.status == 401 and retry:
                self._token = ""
                return await self._request(method, path, body, retry=False)
            data = await r.json(content_type=None)
            if r.status >= 400:
                raise AmadeusError(f"{method} {path} failed ({r.status}): {data.get('error', 'unknown error')}")
            return data

    async def apply_voice_behavior(self) -> None:
        """Set the service account's customBehavior so replies suit speech. Keeps aboutMe."""
        me = (await self._request("GET", "/api/auth/me"))["user"]
        await self._request(
            "PATCH",
            "/api/auth/account",
            {
                "username": me["username"],
                "currentPassword": self._cfg.password,
                "aboutMe": me.get("aboutMe", ""),
                "customBehavior": self._cfg.voice_behavior,
            },
        )
        log.info("Applied voice behavior to Amadeus account")

    async def create_chat(self, title: str) -> int:
        data = await self._request("POST", "/api/chats", {"title": title})
        return int(data["chatId"])

    # ---- WebSocket --------------------------------------------------------

    async def _recv(self, ws: aiohttp.ClientWebSocketResponse) -> dict[str, Any]:
        try:
            msg = await ws.receive(timeout=self._cfg.request_timeout_s)
        except TimeoutError as exc:
            raise AmadeusError("Timed out waiting for Amadeus") from exc
        if msg.type == aiohttp.WSMsgType.TEXT:
            return json.loads(msg.data)
        raise AmadeusError("Amadeus WebSocket closed unexpectedly")

    async def _authenticate(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        if not self._token:
            await self.login()
        await ws.send_json({"type": "authenticate", "token": self._token})
        event = await self._recv(ws)
        if event.get("type") == "error":
            self._token = ""
            raise _AuthExpired
        if event.get("type") != "authenticated":
            raise AmadeusError(f"Unexpected reply to authenticate: {event.get('type')}")

    async def _resolve_model(self) -> str:
        if self._model:
            return self._model
        async with self._http.ws_connect(self._ws_url) as ws:
            await self._authenticate(ws)
            await ws.send_json({"type": "fetch_models"})
            while True:
                event = await self._recv(ws)
                if event.get("type") == "models":
                    models = event.get("models") or []
                    break
                if event.get("type") == "error":
                    raise AmadeusError(event.get("error", "Could not list models"))
        if not models:
            raise AmadeusError("Amadeus has no Ollama models available; set amadeus.model")
        self._model = models[0]
        log.info("Using Amadeus model %s", self._model)
        return self._model

    async def stream_reply(self, chat_id: int, prompt: str) -> AsyncIterator[str]:
        """Yield text deltas of Amadeus' reply. Re-authenticates once if the session expired."""
        for attempt in (1, 2):
            try:
                model = await self._resolve_model()
                async for delta in self._stream_once(chat_id, prompt, model):
                    yield delta
                return
            except _AuthExpired:
                if attempt == 2:
                    raise AmadeusError("Amadeus authentication failed") from None
                await self.login()

    async def _stream_once(self, chat_id: int, prompt: str, model: str) -> AsyncIterator[str]:
        async with self._http.ws_connect(self._ws_url, heartbeat=30) as ws:
            await self._authenticate(ws)
            await ws.send_json(
                {
                    "type": "message",
                    "chatId": chat_id,
                    "model": model,
                    "prompt": prompt,
                    "thinking": self._cfg.thinking,
                    "tsundere": self._cfg.tsundere,
                    "stream": True,
                }
            )
            streamed = ""
            while True:
                event = await self._recv(ws)
                kind = event.get("type")
                if kind == "message":
                    content = (event.get("message") or {}).get("content") or ""
                    if event.get("full"):
                        # The final event repeats the whole text; only speak what wasn't streamed.
                        rest = content[len(streamed):] if content.startswith(streamed) else ("" if streamed else content)
                        if rest:
                            yield rest
                    elif content:
                        streamed += content
                        yield content
                elif kind == "error":
                    raise AmadeusError(event.get("error", "Amadeus error"))
                elif kind == "done":
                    return