"""digest/handoff 的默认脱敏层。

full 只控制截断；只有显式 unsafe_raw 才允许跳过本模块。
"""
from __future__ import annotations

import re
from collections.abc import Callable


Replacement = str | Callable[[re.Match[str]], str]
_SENSITIVE_KEY = (
    r"api[_-]?key|access[_-]?token|auth[_-]?token|refresh[_-]?token|"
    r"client[_-]?secret|private[_-]?key|secret|password|passwd|pwd|token|"
    r"authorization|proxy[_-]?authorization|cookie"
)

# 顺序即优先级：先处理大块/带引号值，再处理宽松的未引号值。
_PATTERNS: list[tuple[re.Pattern[str], Replacement]] = [
    (
        re.compile(
            r"-----BEGIN ([A-Z ]*PRIVATE KEY)-----.*?-----END \1-----",
            re.DOTALL,
        ),
        lambda match: (
            f"-----BEGIN {match.group(1)}-----\n"
            "███ REDACTED ███\n"
            f"-----END {match.group(1)}-----"
        ),
    ),
    (
        re.compile(
            r"(?im)^((?:proxy-)?authorization|cookie|set-cookie|x-api-key)"
            r"(\s*:\s*)[^\r\n]+$"
        ),
        lambda match: match.group(1) + match.group(2) + "███",
    ),
    (
        re.compile(
            r"(?i)(\b[a-z][a-z0-9+.-]*://)[^/\s@]+@"
        ),
        lambda match: match.group(1) + "███@",
    ),
    (
        re.compile(
            r"(?i)(authorization\s*[:=]\s*)(bearer\s+)?[A-Za-z0-9._~+/=-]{8,}"
        ),
        lambda match: match.group(1) + (match.group(2) or "") + "███",
    ),
    (
        re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{16,}"),
        "Bearer ███",
    ),
    (
        re.compile(
            r"\b(?:sk-[A-Za-z0-9_-]{16,}|gh[op]_[A-Za-z0-9]{20,}|"
            r"AKIA[0-9A-Z]{16}|AIza[A-Za-z0-9_-]{30,})\b"
        ),
        "███",
    ),
    (
        re.compile(
            r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"
        ),
        "███",
    ),
    (
        re.compile(
            rf"(?i)([\"']?(?:{_SENSITIVE_KEY})[\"']?\s*[:=]\s*)([\"'])"
            rf"([^\"'\r\n]{{4,}})(\2)"
        ),
        lambda match: match.group(1) + match.group(2) + "███" + match.group(4),
    ),
    (
        re.compile(
            rf"(?i)\b({_SENSITIVE_KEY})\b(\s*[:=]\s*)"
            r"([^\s,;&\"'\x60)}\]]{4,})"
        ),
        lambda match: match.group(1) + match.group(2) + "███",
    ),
    (
        re.compile(
            r"(?i)([?&](?:token|key|api[_-]?key|access[_-]?token|sig|"
            r"signature|credential)s?=)([^&\s]+)"
        ),
        lambda match: match.group(1) + "███",
    ),
    (
        re.compile(
            r"\b([A-Z0-9_-]*(?:API[_-]?KEY|ACCESS[_-]?TOKEN|AUTH[_-]?TOKEN|"
            r"SECRET|PASSWORD|TOKEN|COOKIE)[A-Z0-9_-]*)=(\S{4,})"
        ),
        lambda match: match.group(1) + "=███",
    ),
]

_last_hits = 0


def redact(text: str) -> str:
    """返回脱敏文本，并累计本轮命中数。"""

    global _last_hits
    if not text:
        return text
    hits = 0
    for pattern, replacement in _PATTERNS:
        text, count = pattern.subn(replacement, text)
        hits += count
    _last_hits += hits
    return text


def reset_counter() -> None:
    global _last_hits
    _last_hits = 0


def last_hits() -> int:
    return _last_hits
