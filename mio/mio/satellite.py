"""Wyoming satellite link: receives microphone audio, detects end of speech, hands it to the orchestrator."""
from __future__ import annotations

import asyncio
import logging

from wyoming.asr import Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.client import AsyncTcpClient
from wyoming.pipeline import RunPipeline
from wyoming.satellite import RunSatellite

from .config import MicrophoneConfig, VadConfig
from .session import Orchestrator
from .vad import UtteranceCapture

log = logging.getLogger(__name__)


class Satellite:
    def __init__(self, mic: MicrophoneConfig, vad: VadConfig, orchestrator: Orchestrator) -> None:
        self._mic = mic
        self._vad = vad
        self._orch = orchestrator

    async def run(self) -> None:
        backoff = 1.0
        while True:
            try:
                async with AsyncTcpClient.from_uri(self._mic.uri) as client:
                    log.info("[%s] connected to satellite %s", self._mic.name, self._mic.uri)
                    backoff = 1.0
                    await client.write_event(RunSatellite().event())
                    await self._serve(client)
                log.warning("[%s] satellite disconnected", self._mic.name)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning("[%s] satellite connection failed: %s", self._mic.name, exc)
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 30.0)

    async def _serve(self, client: AsyncTcpClient) -> None:
        async def send_transcript(text: str) -> None:
            try:
                await client.write_event(Transcript(text=text).event())
            except OSError as exc:
                log.debug("[%s] could not send transcript: %s", self._mic.name, exc)

        armed = False  # we own the session gate and are waiting for / receiving audio
        capture: UtteranceCapture | None = None
        turn: asyncio.Task[None] | None = None

        def start_turn(capture_: UtteranceCapture, reason: str | None = None) -> None:
            nonlocal turn, armed, capture
            utterance = capture_.finish(reason) if reason else capture_.result or capture_.finish()
            armed, capture = False, None
            turn = asyncio.create_task(self._orch.handle(self._mic, utterance, send_transcript))

        try:
            while True:
                event = await client.read_event()
                if event is None:
                    return

                if RunPipeline.is_type(event.type):
                    turn_running = turn is not None and not turn.done()
                    if armed or turn_running or not self._orch.try_begin():
                        log.info("[%s] busy, ignoring wake-up", self._mic.name)
                        await send_transcript("")
                        continue
                    armed, capture = True, None
                    log.info("[%s] listening", self._mic.name)

                elif AudioStart.is_type(event.type) and armed:
                    start = AudioStart.from_event(event)
                    capture = self._new_capture(start.rate, start.width, start.channels)
                    if capture is None:
                        armed = False
                        self._orch.end()
                        await send_transcript("")

                elif AudioChunk.is_type(event.type) and armed:
                    chunk = AudioChunk.from_event(event)
                    if capture is None:
                        capture = self._new_capture(chunk.rate, chunk.width, chunk.channels)
                        if capture is None:
                            armed = False
                            self._orch.end()
                            await send_transcript("")
                            continue
                    if capture.feed(chunk.audio):
                        start_turn(capture)

                elif AudioStop.is_type(event.type) and armed and capture is not None:
                    start_turn(capture, "end")
                # Everything else (and audio arriving while a turn runs) is drained and ignored.
        finally:
            if armed:
                self._orch.end()
            if turn is not None and not turn.done():
                turn.cancel()

    def _new_capture(self, rate: int, width: int, channels: int) -> UtteranceCapture | None:
        try:
            return UtteranceCapture(self._vad, rate, width, channels)
        except ValueError as exc:
            log.error("[%s] %s", self._mic.name, exc)
            return None