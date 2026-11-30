"""Configuration loading: YAML with ${VAR} / ${VAR:-default} expansion, validated by pydantic."""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator

_ENV = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")


class ConfigError(Exception):
    pass


def _expand(value: Any) -> Any:
    """Docker-compose style expansion: unset or empty variables use the default (or '')."""
    if isinstance(value, str):

        def repl(match: re.Match[str]) -> str:
            name, default = match.group(1), match.group(2)
            return os.environ.get(name) or (default if default is not None else "")

        return _ENV.sub(repl, value)
    if isinstance(value, list):
        return [_expand(v) for v in value]
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    return value


def _as_list(value: Any) -> Any:
    if value is None or value == "":
        return []
    if isinstance(value, str):
        return [v.strip() for v in value.split(",") if v.strip()]
    return value


class HomeAssistantConfig(BaseModel):
    url: str = "http://host.docker.internal:8123"
    token: str = ""
    verify_tls: bool = True


class MicrophoneConfig(BaseModel):
    name: str
    uri: str  # Wyoming satellite, e.g. tcp://192.168.1.50:10700
    speaker: list[str] = Field(default_factory=list)  # overrides speakers.default

    _split = field_validator("speaker", mode="before")(_as_list)


class SpeakersConfig(BaseModel):
    default: list[str] = Field(default_factory=list)  # HA media_player entity ids
    playback: Literal["sequential", "queue"] = "sequential"

    _split = field_validator("default", mode="before")(_as_list)


class SttConfig(BaseModel):
    uri: str = "tcp://faster-whisper:10300"
    language: str = ""  # empty = let the engine decide
    timeout_s: float = 30


class TtsConfig(BaseModel):
    uri: str = "tcp://piper:10200"
    voice: str = ""  # empty = engine default
    timeout_s: float = 30


class AmadeusConfig(BaseModel):
    base_url: str = "http://server:8080"
    username: str = ""
    password: str = ""
    model: str = ""  # empty = first model returned by fetch_models
    thinking: bool = False
    tsundere: bool = False
    apply_voice_behavior: bool = True
    voice_behavior: str = (
        "You are speaking through a voice assistant. Reply in short, natural spoken "
        "sentences. Do not use markdown, lists, tables, emoji or code blocks."
    )
    request_timeout_s: float = 120
    startup_timeout_s: float = 300


class AudioServerConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8099
    public_url: str = ""  # URL Home Assistant / the speakers use to fetch audio
    clip_ttl_s: float = 180


class VadConfig(BaseModel):
    aggressiveness: int = Field(2, ge=0, le=3)
    silence_ms: int = 800
    min_speech_ms: int = 150
    no_speech_timeout_s: float = 6
    max_utterance_s: float = 20


class TextConfig(BaseModel):
    min_sentence_chars: int = 12
    max_sentence_chars: int = 280
    strip_emoji: bool = True


class SessionConfig(BaseModel):
    idle_timeout_s: float = 900
    chat_title: str = "Mio voice"
    error_message: str = "Sorry, something went wrong."


class MioConfig(BaseModel):
    log_level: str = "INFO"
    home_assistant: HomeAssistantConfig = HomeAssistantConfig()
    microphones: list[MicrophoneConfig] = Field(default_factory=list)
    speakers: SpeakersConfig = SpeakersConfig()
    stt: SttConfig = SttConfig()
    tts: TtsConfig = TtsConfig()
    amadeus: AmadeusConfig = AmadeusConfig()
    audio_server: AudioServerConfig = AudioServerConfig()
    vad: VadConfig = VadConfig()
    text: TextConfig = TextConfig()
    session: SessionConfig = SessionConfig()

    @field_validator("microphones", mode="before")
    @classmethod
    def _none_to_list(cls, v: Any) -> Any:
        return [] if v is None else v

    def validate_for_run(self) -> None:
        problems: list[str] = []
        if not self.home_assistant.token:
            problems.append("home_assistant.token is empty (set MIO_HA_TOKEN)")
        if not self.amadeus.username or not self.amadeus.password:
            problems.append("amadeus.username/password are empty (set MIO_AMADEUS_USERNAME / MIO_AMADEUS_PASSWORD)")
        if not self.audio_server.public_url:
            problems.append("audio_server.public_url is empty (set MIO_PUBLIC_URL, e.g. http://192.168.1.10:8099)")
        if problems:
            raise ConfigError("Invalid configuration:\n  - " + "\n  - ".join(problems))


def load_config(path: str | Path) -> MioConfig:
    p = Path(path)
    if not p.exists():
        raise ConfigError(f"Config file not found: {p}")
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ConfigError("Config root must be a mapping.")
    return MioConfig.model_validate(_expand(raw))