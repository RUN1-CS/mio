"""Text-to-speech through a Wyoming server (Piper)."""
from __future__ import annotations

import asyncio
import io
import wave
from dataclasses import dataclass

from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.client import AsyncTcpClient
from wyoming.error import Error
from wyoming.tts import Synthesize, SynthesizeVoice

from .config import TtsConfig


class TTSError(Exception):
    pass


@dataclass
class Clip:
    pcm: bytes
    rate: int
    width: int
    channels: int

    @property
    def duration(self) -> float:
        return len(self.pcm) / (self.rate * self.width * self.channels)

    def to_wav(self) -> bytes:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(self.channels)
            w.setsampwidth(self.width)
            w.setframerate(self.rate)
            w.writeframes(self.pcm)
        return buf.getvalue()


class WyomingTTS:
    def __init__(self, cfg: TtsConfig) -> None:
        self._cfg = cfg

    async def synthesize(self, text: str) -> Clip:
        voice = SynthesizeVoice(name=self._cfg.voice) if self._cfg.voice else None
        pcm = bytearray()
        fmt: tuple[int, int, int] | None = None
        try:
            async with asyncio.timeout(self._cfg.timeout_s):
                async with AsyncTcpClient.from_uri(self._cfg.uri) as client:
                    await client.write_event(Synthesize(text=text, voice=voice).event())
                    while True:
                        event = await client.read_event()
                        if event is None:
                            raise TTSError("TTS server closed the connection")
                        if AudioStart.is_type(event.type):
                            start = AudioStart.from_event(event)
                            fmt = (start.rate, start.width, start.channels)
                        elif AudioChunk.is_type(event.type):
                            chunk = AudioChunk.from_event(event)
                            fmt = fmt or (chunk.rate, chunk.width, chunk.channels)
                            pcm.extend(chunk.audio)
                        elif AudioStop.is_type(event.type):
                            break
                        elif Error.is_type(event.type):
                            raise TTSError(Error.from_event(event).text)
        except TimeoutError as exc:
            raise TTSError("TTS request timed out") from exc
        except OSError as exc:
            raise TTSError(f"TTS connection failed: {exc}") from exc
        if not pcm or fmt is None:
            raise TTSError("TTS returned no audio")
        return Clip(bytes(pcm), *fmt)