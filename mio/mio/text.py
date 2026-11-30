"""Turn streamed LLM text into clean, speakable sentences."""
from __future__ import annotations

import re

from .config import TextConfig

_CODE_BLOCK = re.compile(r"```.*?```", re.S)
_OPEN_CODE_BLOCK = re.compile(r"```.*", re.S)
_INLINE_CODE = re.compile(r"`([^`]*)`")
_IMAGE_OR_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_URL = re.compile(r"https?://\S+")
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s*", re.M)
_BULLET = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+", re.M)
_EMPHASIS = re.compile(r"\*\*|\*|~~")
_EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200d]")
_SPACES = re.compile(r"\s+")
_BOUNDARY = re.compile(r"[.!?…。！？]+[\"'”’)\]]*(?=\s)|\n+")


def clean_for_speech(text: str, strip_emoji: bool = True) -> str:
    text = _CODE_BLOCK.sub(" ", text)
    text = _OPEN_CODE_BLOCK.sub(" ", text)
    text = _INLINE_CODE.sub(r"\1", text)
    text = _IMAGE_OR_LINK.sub(r"\1", text)
    text = _URL.sub(" ", text)
    text = _HEADING.sub("", text)
    text = _BULLET.sub("", text)
    text = _EMPHASIS.sub("", text)
    if strip_emoji:
        text = _EMOJI.sub("", text)
    return _SPACES.sub(" ", text).strip()


class SentenceSplitter:
    """Incremental splitter: feed() deltas as they stream in, flush() at the end."""

    def __init__(self, cfg: TextConfig) -> None:
        self._cfg = cfg
        self._buf = ""
        self._pending = ""

    def feed(self, delta: str) -> list[str]:
        self._buf += delta
        return self._drain(final=False)

    def flush(self) -> list[str]:
        out = self._drain(final=True)
        if self._buf:
            out.extend(self._emit(self._buf, final=True))
            self._buf = ""
        if self._pending:
            out.append(self._pending)
            self._pending = ""
        return out

    def _drain(self, final: bool) -> list[str]:
        out: list[str] = []
        while (idx := self._find_boundary(self._buf)) is not None:
            raw, self._buf = self._buf[:idx], self._buf[idx:]
            out.extend(self._emit(raw, final=False))
        return out

    def _find_boundary(self, buf: str) -> int | None:
        fence = buf.find("```")
        head = buf if fence == -1 else buf[:fence]
        match = _BOUNDARY.search(head)
        if match:
            return match.end()
        if fence != -1:
            # Keep a fenced code block together: wait until it is closed (flush() handles leftovers).
            close = buf.find("```", fence + 3)
            return None if close == -1 else close + 3
        limit = self._cfg.max_sentence_chars
        if len(buf) > limit:
            cut = buf.rfind(" ", 0, limit)
            return cut if cut > 0 else limit
        return None

    def _emit(self, raw: str, final: bool) -> list[str]:
        cleaned = clean_for_speech(raw, self._cfg.strip_emoji)
        if not any(c.isalnum() for c in cleaned):
            return []
        self._pending = f"{self._pending} {cleaned}".strip()
        if final or len(self._pending) >= self._cfg.min_sentence_chars:
            sentence, self._pending = self._pending, ""
            return [sentence]
        return []