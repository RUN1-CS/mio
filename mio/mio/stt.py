"""Speech-to-text through a Wyoming server (faster-whisper)."""
from __future__ import annotations

import asyncio

from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.client import AsyncTcpClient
from wyoming.error import Error

from .config import SttConfig

_CHUNK_SAMPLES = 1024


class STTError(Exception):
    pass


class WyomingSTT:
    def __init__(self, cfg: SttConfig) -> None:
        self._cfg = cfg

    async def transcribe(self, pcm: bytes, rate: int = 16000, width: int = 2, channels: int = 1) -> str:
        try:
            async with asyncio.timeout(self._cfg.timeout_s):
                async with AsyncTcpClient.from_uri(self._cfg.uri) as client:
                    await client.write_event(Transcribe(language=self._cfg.language or None).event())
                    await client.write_event(AudioStart(rate=rate, width=width, channels=channels).event())
                    step = _CHUNK_SAMPLES * width * channels
                    for i in range(0, len(pcm), step):
                        chunk = AudioChunk(rate=rate, width=width, channels=channels, audio=pcm[i : i + step])
                        await client.write_event(chunk.event())
                    await client.write_event(AudioStop().event())
                    while True:
                        event = await client.read_event()
                        if event is None:
                            raise STTError("STT server closed the connection")
                        if Transcript.is_type(event.type):
                            return Transcript.from_event(event).text.strip()
                        if Error.is_type(event.type):
                            raise STTError(Error.from_event(event).text)
        except TimeoutError as exc:
            raise STTError("STT request timed out") from exc
        except OSError as exc:
            raise STTError(f"STT connection failed: {exc}") from exc