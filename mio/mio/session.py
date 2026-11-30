"""Orchestration of one voice turn: STT -> Amadeus (streamed) -> sentence TTS -> speaker playback."""
from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from datetime import datetime

from .amadeus import AmadeusClient
from .audio_server import ClipStore
from .config import MicrophoneConfig, MioConfig
from .homeassistant import HomeAssistant
from .stt import WyomingSTT
from .text import SentenceSplitter
from .tts import Clip, WyomingTTS
from .vad import Utterance

log = logging.getLogger(__name__)

SendTranscript = Callable[[str], Awaitable[None]]


class Player:
    """Plays a sequence of clips on Home Assistant media players."""

    def __init__(self, ha: HomeAssistant, store: ClipStore, cfg: MioConfig, entities: list[str]) -> None:
        self._ha = ha
        self._store = store
        self._public = cfg.audio_server.public_url.rstrip("/")
        self._strategy = cfg.speakers.playback
        self._entities = entities
        self._first = True
        self._queued_s = 0.0
        self._t0 = 0.0

    async def play(self, clip: Clip) -> None:
        url = f"{self._public}/audio/{self._store.add(clip.to_wav())}.wav"
        if self._strategy == "sequential":
            await self._ha.play_media(self._entities, url)
            await self._ha.wait_until_finished(self._entities[0], clip.duration)
            return
        if self._first:
            self._t0 = time.monotonic()
        await self._ha.play_media(self._entities, url, enqueue="play" if self._first else "add")
        self._first = False
        self._queued_s += clip.duration

    async def finish(self) -> None:
        if self._strategy == "queue" and not self._first:
            remaining = max(0.0, self._queued_s - (time.monotonic() - self._t0))
            await self._ha.wait_until_finished(self._entities[0], remaining)


class Orchestrator:
    def __init__(
        self,
        cfg: MioConfig,
        stt: WyomingSTT,
        tts: WyomingTTS,
        amadeus: AmadeusClient,
        ha: HomeAssistant,
        store: ClipStore,
    ) -> None:
        self._cfg = cfg
        self._stt = stt
        self._tts = tts
        self._amadeus = amadeus
        self._ha = ha
        self._store = store
        self._busy = False
        self._chat_id: int | None = None
        self._last_activity = 0.0

    # ---- session gate: one voice turn at a time ---------------------------

    def try_begin(self) -> bool:
        if self._busy:
            return False
        self._busy = True
        return True

    def end(self) -> None:
        self._busy = False

    # ---- one turn ---------------------------------------------------------

    async def handle(self, mic: MicrophoneConfig, utt: Utterance, send_transcript: SendTranscript) -> None:
        speakers = mic.speaker or self._cfg.speakers.default
        try:
            if not utt.has_speech:
                log.info("[%s] no speech detected (%s)", mic.name, utt.reason)
                await send_transcript("")
                return
            text = await self._stt.transcribe(utt.pcm, utt.rate, utt.width, utt.channels)
            await send_transcript(text)
            if not text:
                log.info("[%s] empty transcript", mic.name)
                return
            log.info("[%s] heard: %s", mic.name, text)
            if not speakers:
                raise RuntimeError(f"No speaker configured for microphone {mic.name!r}")
            chat_id = await self._chat()
            await self._respond(chat_id, text, speakers)
            self._last_activity = time.monotonic()
        except asyncio.CancelledError:
            raise
        except BaseException as exc:  # includes ExceptionGroup from the task group
            log.error("[%s] turn failed: %r", mic.name, exc)
            await self._apologize(speakers)
        finally:
            self.end()

    async def _chat(self) -> int:
        idle = time.monotonic() - self._last_activity
        if self._chat_id is None or idle > self._cfg.session.idle_timeout_s:
            title = f"{self._cfg.session.chat_title} {datetime.now():%Y-%m-%d %H:%M}"
            self._chat_id = await self._amadeus.create_chat(title)
            log.info("Started Amadeus chat %s", self._chat_id)
        return self._chat_id

    async def _respond(self, chat_id: int, prompt: str, speakers: list[str]) -> None:
        sentences: asyncio.Queue[str | None] = asyncio.Queue()
        clips: asyncio.Queue[Clip | None] = asyncio.Queue()
        player = Player(self._ha, self._store, self._cfg, speakers)

        async def produce() -> None:
            splitter = SentenceSplitter(self._cfg.text)
            try:
                async for delta in self._amadeus.stream_reply(chat_id, prompt):
                    for sentence in splitter.feed(delta):
                        sentences.put_nowait(sentence)
                for sentence in splitter.flush():
                    sentences.put_nowait(sentence)
            finally:
                sentences.put_nowait(None)

        async def synthesize() -> None:
            try:
                while (sentence := await sentences.get()) is not None:
                    try:
                        clips.put_nowait(await self._tts.synthesize(sentence))
                    except Exception as exc:  # skip one bad sentence, keep talking
                        log.warning("TTS failed for %r: %s", sentence[:40], exc)
            finally:
                clips.put_nowait(None)

        async def play() -> None:
            while (clip := await clips.get()) is not None:
                await player.play(clip)
            await player.finish()

        async with asyncio.TaskGroup() as group:
            group.create_task(produce())
            group.create_task(synthesize())
            group.create_task(play())

    async def _apologize(self, speakers: list[str]) -> None:
        if not speakers:
            return
        try:
            clip = await self._tts.synthesize(self._cfg.session.error_message)
            player = Player(self._ha, self._store, self._cfg, speakers)
            await player.play(clip)
            await player.finish()
        except Exception as exc:
            log.warning("Could not speak the error message: %s", exc)