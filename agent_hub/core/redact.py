"""digest/handoff 的默认脱敏层。

full 只控制截断；只有显式 unsafe_raw 才允许跳过本模块。
"""
from __future__ import annotations

import re
import threading
from collections.abc import Callable

Replacement = str | Callable[[re.Match[str]], str]
_SENSITIVE_KEY = (
    r"api[_-]?key|access[_-]?token|auth[_-]?token|refresh[_-]?token|"
    r"client[_-]?secret|private[_-]?key|secret|password|passwd|token|"
    r"authorization|proxy[_-]?authorization|cookie"
)
_PEM_BEGIN_RE = re.compile(r"-----BEGIN ([A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?)-----")
_PEM_TRUNCATED_TAIL_RE = re.compile(
    r"(?:\\n|\r?\n|[ \t])*(?:[A-Za-z0-9+/=_-]{8,}(?:\\n|\r?\n|[ \t])*)+"
)

_ENV_ASSIGN_RE = re.compile(
    r"\b([A-Z][A-Z0-9_-]*)=(([\"'])([^\"'\r\n]{4,})\3|([^\s,;&\"'\x60)}\]]{4,}))"
)
_ENV_SENSITIVE_NAME_RE = re.compile(
    r"(?:API[_-]?KEY|ACCESS[_-]?TOKEN|AUTH[_-]?TOKEN|REFRESH[_-]?TOKEN|"
    r"CLIENT[_-]?SECRET|PRIVATE[_-]?KEY|SECRET|PASSWORD|PASSWD|TOKEN|COOKIE)"
)
_ENV_BENIGN_NAME_RE = re.compile(
    r"^(?:(?:MAX|MIN|PROMPT|COMPLETION|INPUT|OUTPUT|TOTAL|CONTEXT)_TOKENS?|"
    r"TOKEN_(?:COUNT|LIMIT|BUDGET|SIZE)|TOKENIZER_[A-Z0-9_-]*|"
    r"[A-Z0-9_-]*_TOKEN_(?:COUNT|LIMIT|BUDGET|SIZE))$"
)

# 顺序即优先级：先处理大块/带引号/转义值，再处理宽松的未引号值。
_PATTERNS: list[tuple[re.Pattern[str], Replacement]] = [
    # 1. 行级 HTTP 敏感头（兼容缩进与 curl -v 的 > / < 前缀）
    (
        re.compile(
            r"(?im)^([ \t]*[<>]?[ \t]*(?:(?:proxy-)?authorization|cookie|set-cookie|x-api-key)"
            r"\s*:\s*)[^\r\n]+$"
        ),
        lambda match: match.group(1) + "███",
    ),
    # 2. 行内带引号的 HTTP 敏感头（如 curl -H "Authorization: Basic ..." / "Cookie: ..."）
    (
        re.compile(
            r"(?i)([\"'])((?:(?:proxy-)?authorization|cookie|set-cookie|x-api-key)"
            r"\s*:\s*)([^\"'\r\n]+)\1"
        ),
        lambda match: match.group(1) + match.group(2) + "███" + match.group(1),
    ),
    # 3. URL 内嵌凭据（贪婪匹配至最后一个 @，避开 ?email=... 与相邻引号）
    (
        re.compile(r"(?i)(\b[a-z][a-z0-9+.-]*://)[^/\s?\"'<>]+@"),
        lambda match: match.group(1) + "███@",
    ),
    # 4. 行内未引号 Authorization（含 Basic/Bearer/Token/ApiKey/Digest/AWS4-HMAC-SHA256）
    (
        re.compile(
            r"(?i)((?:proxy-)?authorization\s*[:=]\s*)"
            r"(aws4-hmac-sha256\s+[^\r\n\"'\x60]+|"
            r"(?:bearer|basic|token|apikey|api-key|bot|digest)\s+[A-Za-z0-9._~+/=-]{8,}|"
            r"[A-Za-z0-9._~+/=-]{8,})"
        ),
        lambda match: match.group(1) + "███",
    ),
    # 5. 独立 Bearer / Basic 凭据
    (
        re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]{16,}"),
        lambda match: match.group(1) + " ███",
    ),
    # 6. 常见云与平台 API Key / Token 前缀
    (
        re.compile(
            r"\b(?:"
            r"sk-[A-Za-z0-9_-]{16,}|"
            r"(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}|"
            r"gh[opusr]_[A-Za-z0-9]{20,}|"
            r"github_pat_[A-Za-z0-9_]{22,}|"
            r"glpat-[A-Za-z0-9_-]{20,}|"
            r"xox[baprs]-[A-Za-z0-9-]{10,}|"
            r"A(?:KIA|SIA)[0-9A-Z]{16}|"
            r"AIza[A-Za-z0-9_-]{30,}|"
            r"ya29\.[A-Za-z0-9._-]{20,}|"
            r"hf_[A-Za-z0-9]{20,}|"
            r"npm_[A-Za-z0-9]{20,}"
            r")\b"
        ),
        "███",
    ),
    # 7. JWT
    (
        re.compile(
            r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"
        ),
        "███",
    ),
    # 8. 双重转义 JSON 字符串中的敏感键值对（如 tool_call.args 里的 \"api_key\":\"...\"）
    (
        re.compile(
            rf'(?i)(\\"[A-Za-z0-9_.-]*(?:{_SENSITIVE_KEY})\\"\s*[:=]\s*\\")'
            r'([^\\"\r\n]{4,})(\\")'
        ),
        lambda match: match.group(1) + "███" + match.group(3),
    ),
    # 9. 普通带引号的敏感键值对
    (
        re.compile(
            rf"(?i)([\"']?(?:{_SENSITIVE_KEY})[\"']?\s*[:=]\s*)([\"'])"
            rf"([^\"'\r\n]{{4,}})(\2)"
        ),
        lambda match: match.group(1) + match.group(2) + "███" + match.group(4),
    ),
    # 10. 未引号的敏感键值对
    (
        re.compile(
            rf"(?i)\b({_SENSITIVE_KEY})\b(\s*[:=]\s*)"
            r"([^\s,;&\"'\x60)}\]]{4,})"
        ),
        lambda match: match.group(1) + match.group(2) + "███",
    ),
    # 11. 空格分隔的敏感 CLI 选项（如 --password secret / --token ... / curl -u user:pass）
    (
        re.compile(
            r"(?i)(--(?:api[_-]?key|access[_-]?token|auth[_-]?token|"
            r"client[_-]?secret|secret|password|passwd|token)\s+)"
            r"(?:([\"'])([^\"'\r\n]{4,})\2|([^\s\"'\x60;|&)\]-][^\s\"'\x60;|&)\]]{3,}))"
        ),
        lambda match: (
            match.group(1) + match.group(2) + "███" + match.group(2)
            if match.group(2)
            else match.group(1) + "███"
        ),
    ),
    (
        re.compile(
            r"(?i)(\bcurl\b[^\r\n]{0,200}?\s(?:-u|--user)\s+)"
            r"(?:([\"'])([^\"'\r\n:]+:[^\"'\r\n]+)\2|([^\s\"'\x60:]+:[^\s\"'\x60]+))"
        ),
        lambda match: (
            match.group(1) + match.group(2) + "███" + match.group(2)
            if match.group(2)
            else match.group(1) + "███"
        ),
    ),
    # 12. URL 查询参数中的凭据（不吞并闭合引号/括号）
    (
        re.compile(
            r"(?i)([?&](?:token|key|api[_-]?key|access[_-]?token|sig|"
            r"signature|credential)s?=)([^&\s\"'\x60)\]>]+)"
        ),
        lambda match: match.group(1) + "███",
    ),
]

_STATE = threading.local()


def _redact_pem_blocks(text: str) -> tuple[str, int]:
    """线性时间 O(N) 脱敏闭合与截断的 PEM / PGP 私钥块，避免回溯。"""
    if "-----BEGIN " not in text:
        return text, 0
    out: list[str] = []
    pos = 0
    hits = 0
    while True:
        match = _PEM_BEGIN_RE.search(text, pos)
        if match is None:
            out.append(text[pos:])
            break
        out.append(text[pos : match.start()])
        label = match.group(1)
        end_marker = f"-----END {label}-----"
        end_idx = text.find(end_marker, match.end())
        next_begin = text.find("-----BEGIN ", match.end())
        if end_idx != -1 and (next_begin == -1 or end_idx < next_begin):
            out.append(
                f"-----BEGIN {label}-----\n"
                "███ REDACTED ███\n"
                f"{end_marker}"
            )
            pos = end_idx + len(end_marker)
            hits += 1
        else:
            limit = next_begin if next_begin != -1 else len(text)
            tail_match = _PEM_TRUNCATED_TAIL_RE.match(text, match.end(), limit)
            if tail_match:
                out.append(
                    f"-----BEGIN {label}-----\n"
                    "███ REDACTED (TRUNCATED) ███"
                )
                pos = tail_match.end()
                hits += 1
            else:
                out.append(match.group(0))
                pos = match.end()
    return "".join(out), hits


def _redact_env_assignments(text: str) -> tuple[str, int]:
    """线性时间 O(N) 脱敏环境变量赋值，支持带空格引号值并排除常见无害计数变量。"""
    if "=" not in text:
        return text, 0
    hits = 0

    def _replace(match: re.Match[str]) -> str:
        nonlocal hits
        name = match.group(1)
        if not _ENV_SENSITIVE_NAME_RE.search(name) or _ENV_BENIGN_NAME_RE.match(name):
            return match.group(0)
        hits += 1
        quote = match.group(3)
        if quote:
            return f"{name}={quote}███{quote}"
        return f"{name}=███"

    return _ENV_ASSIGN_RE.sub(_replace, text), hits


def redact(text: str) -> str:
    """返回脱敏文本，并累计当前线程本轮命中数。"""
    if not text:
        return text
    hits = 0
    text, pem_hits = _redact_pem_blocks(text)
    hits += pem_hits
    for pattern, replacement in _PATTERNS:
        text, count = pattern.subn(replacement, text)
        hits += count
    text, env_hits = _redact_env_assignments(text)
    hits += env_hits
    _STATE.last_hits = getattr(_STATE, "last_hits", 0) + hits
    return text


def reset_counter() -> None:
    _STATE.last_hits = 0


def last_hits() -> int:
    return getattr(_STATE, "last_hits", 0)
