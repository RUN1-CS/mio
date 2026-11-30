"""End-of-speech detection on a stream of 16-bit mono PCM."""
from __future__ import annotations

from dataclasses import dataclass

import webrtcvad

from .config import VadConfig

_FRAME_MS = 30
_SUPPORTED_RATES = (8000, 16000, 32000, 48000)


@dataclass
class Utterance:
    pcm: bytes
    rate: int
    width: int
    channels: int
    has_speech: bool
    reason: str  # "end" | "timeout" | "max"


class UtteranceCapture:
    def __init__(self, cfg: VadConfig, rate: int, width: int = 2, channels: int = 1) -> None:
        if rate not in _SUPPORTED_RATES or width != 2 or channels != 1:
            raise ValueError(f"Unsupported microphone format: {rate} Hz, {width * 8}-bit, {channels} ch (need 16-bit mono)")
        self._cfg = cfg
        self._rate = rate
        self._vad = webrtcvad.Vad(cfg.aggressiveness)
        self._frame_bytes = rate * _FRAME_MS // 1000 * 2
        self._pending = bytearray()
        self._pcm = bytearray()
        self._total_ms = 0
        self._speech_ms = 0
        self._silence_ms = 0
        self._started = False
        self.result: Utterance | None = None

    @property
    def done(self) -> bool:
        return self.result is not None

    def feed(self, audio: bytes) -> bool:
        """Add audio; returns True once the utterance is complete."""
        self._pending.extend(audio)
        while len(self._pending) >= self._frame_bytes and not self.done:
            frame = bytes(self._pending[: self._frame_bytes])
            del self._pending[: self._frame_bytes]
            self._process(frame)
        return self.done

    def finish(self, reason: str = "end") -> Utterance:
        """Force completion (e.g. the satellite stopped streaming)."""
        if self.result is None:
            self.result = self._build(reason)
        return self.result

    def _process(self, frame: bytes) -> None:
        cfg = self._cfg
        self._pcm.extend(frame)
        self._total_ms += _FRAME_MS
        if self._vad.is_speech(frame, self._rate):
            self._speech_ms += _FRAME_MS
            self._silence_ms = 0
            if self._speech_ms >= cfg.min_speech_ms:
                self._started = True
        elif self._started:
            self._silence_ms += _FRAME_MS

        if self._started and self._silence_ms >= cfg.silence_ms:
            self.result = self._build("end")
        elif not self._started and self._total_ms >= cfg.no_speech_timeout_s * 1000:
            self.result = self._build("timeout")
        elif self._total_ms >= cfg.max_utterance_s * 1000:
            self.result = self._build("max")

    def _build(self, reason: str) -> Utterance:
        return Utterance(bytes(self._pcm), self._rate, 2, 1, self._started, reason)