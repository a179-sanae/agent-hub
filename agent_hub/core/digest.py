"""归一化事件流到安全、可复核的 Markdown digest。"""
from __future__ import annotations

import contextlib
import json
import re
import urllib.parse
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from . import redact
from .events import Event, is_compaction_event, ref_text

_TICK = chr(96)
_EXTENSIONS = (
    "jsonl|json|ndjson|yaml|yml|toml|md|py|pyi|ts|tsx|js|jsx|mjs|cjs|mts|cts|"
    "txt|log|sh|bat|cmd|ps1|sql|html|css|pdf|png|jpg|jpeg|svg|csv|tsv|xlsx|"
    "docx|h|c|cpp|rs|go|java|kt|swift|cs|rb|php|lua|zig|vue|svelte|proto|"
    "ini|cfg|conf|env|lock|xml|tf|hcl|db|sqlite|zst|zstd|ml"
)
_KNOWN_BASENAME_RE_PART = (
    r"Dockerfile|Makefile|Gemfile|Procfile|"
    r"\.dockerignore|\.editorconfig|\.gitattributes|\.gitignore|"
    r"\.env(?:\.[A-Za-z0-9_.-]+)?"
)

# 无空格路径；带空格路径由 _QUOTED_PATH_RE 或结构化工具参数处理。
_PATH_RE = re.compile(
    rf"(?<![\w.():/\-])(?:"
    rf"[A-Za-z]:(?:[\\/][^\\/\s\"'\x60|<>,;)\[\]]*)+|"
    rf"/(?:[^\s\"'\x60|<>,;)(\[\]\\]+/)+[^\s\"'\x60|<>,;)(\[\]\\]+|"
    rf"(?:[^\s\"'\x60|<>,;)(\[\]\\]+[\\/])?(?:{_KNOWN_BASENAME_RE_PART})(?![A-Za-z0-9_./\\\-])|"
    rf"[^\s\"'\x60|<>,;)(\[\]\\]+\.(?:{_EXTENSIONS})(?![A-Za-z0-9_./\\\-])"
    rf")",
    re.IGNORECASE,
)
_QUOTED_PATH_RE = re.compile(
    rf"(?P<q>[\"'])(?P<path>(?:[A-Za-z]:[\\/]|/[A-Za-z]/|\.?\.?[\\/])"
    rf"[^\"'\r\n]+?(?:\.(?:{_EXTENSIONS})|[\\/](?:{_KNOWN_BASENAME_RE_PART})))(?P=q)",
    re.IGNORECASE,
)
_FILE_URL_RE = re.compile(r"file://[^\s\"'\x60|<>;,\)\]]+", re.IGNORECASE)
_KNOWN_BASENAMES = {
    ".dockerignore",
    ".editorconfig",
    ".env",
    ".gitattributes",
    ".gitignore",
    "dockerfile",
    "gemfile",
    "makefile",
    "procfile",
}


def _normalize_path(path: str) -> str:
    """统一 file URL、盘符与斜杠，仅用于展示和去重。"""

    path = path.strip().strip("\"'")
    lowered = path.lower()
    if lowered.startswith("file://localhost/"):
        path = urllib.parse.unquote(path[len("file://localhost") :])
    elif lowered.startswith("file://"):
        path = urllib.parse.unquote(path[7:])
    path = path.replace("\\", "/")
    match = re.match(r"^/([A-Za-z]:/.*)$", path)
    if match:
        path = match.group(1)
    path = re.sub(r"/{2,}", "/", path)
    while path.startswith("./"):
        path = path[2:]
    path = path.rstrip(".,;:)\"'/" + _TICK)
    path = re.sub(r"#L\d+(?:-L?\d+)?$", "", path, flags=re.IGNORECASE)
    return re.sub(r"(\.[A-Za-z0-9]{1,10}):\d+(?::\d+)?$", r"\1", path)


def _is_plausible_file(path: str) -> bool:
    if len(path) < 3 or len(path) > 4096:
        return False
    base = path.rsplit("/", 1)[-1]
    if base.lower() in _KNOWN_BASENAMES or base.lower().startswith(".env."):
        return True
    if "." not in base:
        return False
    extension = base.rsplit(".", 1)[-1].lower()
    if not re.fullmatch(r"[a-z0-9]{1,10}", extension):
        return False
    if re.fullmatch(r"\d{1,4}\.\w{1,10}", base):
        return False
    return not ("%" in base and len(base) < 15)


def _is_junk_path(path: str) -> bool:
    """过滤 URL、变量、模板片段与工具框架内部落盘文件，保留合法 Windows 盘符冒号。"""

    lowered = path.lower()
    if path.startswith("#") or lowered.startswith(("http://", "https://", "file://")):
        return True
    if "/.system_generated/steps/" in lowered:
        return True
    drive = re.match(r"^[A-Za-z]:(/.*)$", path, re.DOTALL)
    body = drive.group(1) if drive else path
    if any(char in body for char in "$*{}=<>%、\"（）" + _TICK):
        return True
    # 非盘符位置的冒号多半是 URL、时间或模板语法。
    return ":" in body


_INTERPRETER_BINARIES = frozenset(
    {
        "python.exe",
        "python3.exe",
        "pwsh.exe",
        "powershell.exe",
        "cmd.exe",
        "bash.exe",
        "node.exe",
        "git.exe",
    }
)


def _is_interpreter_binary(path: str) -> bool:
    base = path.replace("\\", "/").rsplit("/", 1)[-1].lower()
    return base in _INTERPRETER_BINARIES


@dataclass(frozen=True)
class FileRef:
    """一条文件引用及其最强可观察动作。"""

    path: str
    action: str  # edit | read | mention
    confidence: str = "medium"  # high | medium | low
    source_ref: str = ""


_FAILED_STATUS = frozenset({"error", "failed"})

_ACTION_RANK = {"edit": 0, "read": 1, "mention": 2}
_CONFIDENCE_RANK = {"high": 0, "medium": 1, "low": 2}
_WRITE_TOOL_RE = re.compile(
    r"(?i)(?:^|[._-])(write|edit|multiedit|multi_edit|apply_patch|patch|str_replace|"
    r"replace|create_file|save_file|write_file|insert|move|rename)(?:$|[._-])"
)
_READ_TOOL_RE = re.compile(
    r"(?i)(?:^|[._-])(read|cat|grep|rg|glob|ls|list|view|open|find|head|tail|"
    r"search|show|tree|files|read_file)(?:$|[._-])"
)
_SHELL_TOOL_RE = re.compile(r"(?i)(bash|exec|shell|command|terminal|pwsh|powershell)")
_SHELL_WRITE_RE = re.compile(
    r"(?:^|[;&|]\s*|\s)(?:set-content|add-content|out-file|copy-item|move-item|"
    r"remove-item|new-item|rm|mv|cp|touch|tee|sed\s+-i|git\s+apply)\b|(?<![<=\-])>{1,2}(?![>=])",
    re.IGNORECASE,
)
_PATH_KEYS = {
    "path",
    "file",
    "file_path",
    "filepath",
    "filename",
    "source",
    "target",
    "destination",
    "workdir",
    "cwd",
    "out",
    "output_path",
}
_COMMAND_KEYS = {"cmd", "command", "commandline", "script", "input"}
_PATCH_PATH_RE = re.compile(r"(?m)^\*\*\* (?:Add|Update|Delete|Move to) File: (.+?)\s*$")
_SHELL_TARGET_RE = re.compile(
    r"(?i)(?:(?<![<=\-])>{1,2}|-o|--output|--out|--destination|--target|"
    r"-literalpath|-path)\s*[\"']?$"
)


def _classify(tool: str, args: str = "") -> str:
    if _WRITE_TOOL_RE.search(tool or ""):
        return "edit"
    if _SHELL_TOOL_RE.search(tool or ""):
        return "edit" if _SHELL_WRITE_RE.search(args or "") else "read"
    if _READ_TOOL_RE.search(tool or ""):
        return "read"
    return "mention"


def _command_path_action(command: str, raw_path: str) -> str:
    """Shell 命令可能同时读输入、写输出；扫描全部出现位置，edit 优先于 read。"""
    if not raw_path:
        return "read"
    start = 0
    while True:
        position = command.find(raw_path, start)
        if position < 0:
            break
        prefix = command[max(0, position - 120) : position]
        segment = re.split(r"[;&|]", prefix)[-1]
        if _SHELL_TARGET_RE.search(prefix):
            return "edit"
        if re.search(
            r"\b(?:set-content|add-content|out-file|remove-item|move-item|"
            r"copy-item|new-item|rm|mv|cp|touch|tee|sed\s+-i)\b",
            segment,
            re.IGNORECASE,
        ):
            return "edit"
        start = position + len(raw_path)
    return "read"


def _scan_paths(text: str) -> list[str]:
    """从任意文本中抽取路径；file URL 不再被第二遍重复匹配。"""

    found: list[str] = []
    for match in _FILE_URL_RE.finditer(text):
        found.append(match.group(0))
    without_urls = _FILE_URL_RE.sub(" ", text)
    for match in _QUOTED_PATH_RE.finditer(without_urls):
        found.append(match.group("path"))
    without_quoted = _QUOTED_PATH_RE.sub(" ", without_urls)
    found.extend(match.group(0) for match in _PATH_RE.finditer(without_quoted))
    return found


def _walk_json_strings(value, key: str = "") -> Iterable[tuple[str, str]]:
    """产出 (字段名, 字符串值)，供结构化工具参数优先提取。"""

    if isinstance(value, dict):
        for child_key, child in value.items():
            yield from _walk_json_strings(child, str(child_key).lower())
    elif isinstance(value, list):
        for child in value:
            yield from _walk_json_strings(child, key)
    elif isinstance(value, str):
        yield key, value


def extract_file_refs(events: list[Event], *, include_reasoning: bool = False) -> list[FileRef]:
    """提取文件并区分 edit/read/mention；工具参数优先于自由文本。

    thinking 事件默认不参与（reasoning 是显式 opt-in）；失败的工具调用
    降级为 mention，避免把“尝试过”当成“已修改”。
    """

    best: dict[str, FileRef] = {}

    def add(raw: str, action: str, confidence: str, source: str) -> None:
        normalized = _normalize_path(raw)
        if not _is_plausible_file(normalized) or _is_junk_path(normalized):
            return
        key = normalized.casefold()
        candidate = FileRef(normalized, action, confidence, source)
        old = best.get(key)
        if old is None or (
            _ACTION_RANK[action], _CONFIDENCE_RANK[confidence]
        ) < (
            _ACTION_RANK[old.action], _CONFIDENCE_RANK[old.confidence]
        ):
            best[key] = candidate

    for event in events:
        if event.kind == "thinking" and not include_reasoning:
            continue
        source = ref_text(event.ref)
        if event.kind == "tool_call":
            failed = (event.status or "").lower() in _FAILED_STATUS
            action = "mention" if failed else _classify(event.tool, event.args)
            high_conf = "low" if failed else "high"
            medium_conf = "low" if failed else "medium"
            patch_paths = _PATCH_PATH_RE.findall(event.args or "")
            for path in patch_paths:
                add(path, action, high_conf, source)

            parsed = None
            with contextlib.suppress(json.JSONDecodeError, TypeError):
                parsed = json.loads(event.args)
            structured = False
            if parsed is not None:
                for key, value in _walk_json_strings(parsed):
                    if key in _PATH_KEYS:
                        key_action = action
                        if key in {"source", "workdir", "cwd"} and not failed:
                            key_action = "read"
                        add(value, key_action, high_conf, source)
                        structured = True
                    elif key in _COMMAND_KEYS:
                        for path in _scan_paths(value):
                            if _is_interpreter_binary(path):
                                continue
                            command_action = action
                            if not failed:
                                command_action = (
                                    _command_path_action(value, path)
                                    if _SHELL_TOOL_RE.search(event.tool or "")
                                    else action
                                )
                            add(path, command_action, medium_conf, source)
                        structured = True
            # Patch 正文包含大量代码；只信任 patch header，避免把代码 token 当文件。
            if not patch_paths and not structured:
                for path in _scan_paths(event.args or ""):
                    add(path, action, medium_conf, source)
        elif event.kind in {"user", "assistant", "meta"} or (
            event.kind == "thinking" and include_reasoning
        ):
            for path in _scan_paths(event.text or ""):
                add(path, "mention", "low", source)
        # tool_result 常包含 rg/构建的海量路径，不能据此声称文件被触碰。

    refs = list(best.values())
    if len(refs) > 1:
        def _ref_rank(ref: FileRef) -> tuple[int, int]:
            return (_ACTION_RANK[ref.action], _CONFIDENCE_RANK[ref.confidence])

        by_key = {ref.path.casefold(): ref for ref in refs}
        long_keys = [key for key, ref in by_key.items() if "/" in ref.path]
        drop_keys: set[str] = set()
        for key, ref in list(by_key.items()):
            if "/" not in ref.path:
                matches = [
                    lk for lk in long_keys if lk.rsplit("/", 1)[-1] == key
                ]
            else:
                matches = [
                    lk for lk in long_keys if lk != key and lk.endswith("/" + key)
                ]
            if not matches:
                continue
            if len(matches) == 1:
                target_key = matches[0]
                target = by_key[target_key]
                if _ref_rank(ref) < _ref_rank(target):
                    by_key[target_key] = FileRef(
                        path=target.path,
                        action=ref.action,
                        confidence=ref.confidence,
                        source_ref=ref.source_ref,
                    )
                drop_keys.add(key)
            elif ref.action == "mention":
                drop_keys.add(key)
        refs = [ref for key, ref in by_key.items() if key not in drop_keys]
    refs.sort(
        key=lambda ref: (
            _ACTION_RANK[ref.action],
            _CONFIDENCE_RANK[ref.confidence],
            ref.path.casefold(),
        )
    )
    return refs


def extract_files(events: list[Event], *, include_reasoning: bool = False) -> list[str]:
    """兼容旧接口：返回完整、未静默截断的路径列表。"""

    return [ref.path for ref in extract_file_refs(events, include_reasoning=include_reasoning)]


def _truncate(text: str, length: int = 400, *, full: bool = False) -> str:
    text = text.strip()
    if full or len(text) <= length:
        return text
    return text[:length] + f" …（截断，原文 {len(text)} 字符，--full 查看完整）"


def _head_tail(items: list[Event], limit: int | None) -> tuple[list[Event], int]:
    if limit is None or len(items) <= limit:
        return items, 0
    head = limit // 2
    return items[:head] + items[-(limit - head) :], len(items) - limit


def _dedupe_events(events: Iterable[Event]) -> list[Event]:
    seen: set[tuple[str, str]] = set()
    output: list[Event] = []
    for event in events:
        key = (event.kind, event.text.strip())
        if not key[1] or key in seen:
            continue
        seen.add(key)
        output.append(event)
    return output


_META_HIGHLIGHT_RE = re.compile(
    r"(?i)压缩摘要|checkpoint|compaction|context compact|计划摘要|handoff"
)


def _yaml_scalar(value: str) -> str:
    """JSON 字符串也是合法 YAML 标量，避免冒号、井号和引号破坏 frontmatter。"""

    return json.dumps(value, ensure_ascii=False)


def _short_heading_id(session_id: str, display_id: str | None = None) -> str:
    if display_id:
        return display_id
    if session_id.startswith(("session-", "sess_")) and len(session_id) > 12:
        return session_id[:12]
    if len(session_id) >= 8:
        return session_id[:8]
    return session_id or "sess"


def _head_tail_split(items: list[Event], head: int, tail: int) -> tuple[list[Event], int]:
    total = head + tail
    if len(items) <= total:
        return items, 0
    return items[:head] + items[-tail:], len(items) - total


def _strip_compaction_prefix(text: str) -> str:
    """剥离适配器添加的固定展示前缀，保留原始压缩摘要正文。"""
    cleaned = text.strip()
    for prefix in ("CHECKPOINT 截断摘要：", "压缩摘要："):
        if cleaned.startswith(prefix):
            return cleaned[len(prefix) :].lstrip("\r\n ")
    return cleaned


def _redact_events_copy(events: list[Event], *, unsafe_raw: bool) -> list[Event]:
    if unsafe_raw:
        return list(events)
    return [
        Event(
            kind=event.kind,
            text=redact.redact(event.text),
            tool=event.tool,
            args=redact.redact(event.args),
            ref=event.ref,
            ts=event.ts,
            status=event.status,
            error=redact.redact(event.error),
            subtype=event.subtype,
        )
        for event in events
    ]


def build_digest(
    *,
    source: str,
    session_id: str,
    title: str,
    date: str,
    events: list[Event],
    model: str | None = None,
    cwd: str | None = None,
    thread_id: str | None = None,
    full: bool = False,
    unsafe_raw: bool = False,
    include_reasoning: bool = False,
    compact: bool = False,
    display_id: str | None = None,
) -> str:
    """生成 digest；full 不取消脱敏，也不隐式公开 reasoning。

    compact=True 用于 show 默认输出：优先保留用户目标、助手最终结论、文件清单和失败项，
    将冗长工具调用与成功工具结果折叠为计数摘要，避免撞终端输出截断线。
    """

    compact = compact and not full
    redact.reset_counter()
    safe_events = _redact_events_copy(events, unsafe_raw=unsafe_raw)
    if unsafe_raw:
        safe_title, safe_model, safe_cwd = title, model, cwd
    else:
        safe_title = redact.redact(title)
        safe_model = redact.redact(model or "") or None
        safe_cwd = redact.redact(cwd or "") or None

    file_refs = extract_file_refs(safe_events, include_reasoning=include_reasoning)
    grouped = {
        action: [ref.path for ref in file_refs if ref.action == action]
        for action in ("edit", "read", "mention")
    }
    all_files = [ref.path for ref in file_refs]
    user_turns = sum(event.kind == "user" for event in safe_events)
    tool_calls = sum(event.kind == "tool_call" for event in safe_events)
    heading_id = _short_heading_id(session_id, display_id)

    frontmatter = [
        "---",
        "schema_version: 2",
        f"source: {_yaml_scalar(source)}",
        f"session_id: {_yaml_scalar(session_id)}",
    ]
    if thread_id:
        frontmatter.append(f"thread_id: {_yaml_scalar(thread_id)}")
        frontmatter.append(f"resume_uri: {_yaml_scalar('codex://threads/' + thread_id)}")
    frontmatter.extend(
        [
            f"title: {_yaml_scalar(safe_title or '(无)')}",
            f"date: {_yaml_scalar(date)}",
        ]
    )
    if safe_model:
        frontmatter.append(f"model: {_yaml_scalar(safe_model)}")
    if safe_cwd:
        frontmatter.append(f"cwd: {_yaml_scalar(safe_cwd)}")
    if compact:
        if grouped["edit"]:
            frontmatter.append(
                "files_edit: " + json.dumps(grouped["edit"][:30], ensure_ascii=False)
            )
    else:
        if all_files:
            # 兼容 v1；它是全部引用的聚合，不代表每项都被修改。
            frontmatter.append(
                "files_touched: " + json.dumps(all_files[:30], ensure_ascii=False)
            )
            if len(all_files) > 30:
                frontmatter.append(f"files_touched_omitted: {len(all_files) - 30}")
        for action in ("edit", "read", "mention"):
            if grouped[action]:
                frontmatter.append(
                    f"files_{action}: " + json.dumps(grouped[action][:30], ensure_ascii=False)
                )
    frontmatter.extend(
        [
            f"user_turns: {user_turns}",
            f"tool_calls: {tool_calls}",
            f"reasoning_included: {'true' if include_reasoning else 'false'}",
            f"redacted: {'false' if unsafe_raw else 'true'}",
            "---",
            "",
        ]
    )

    output = ["\n".join(frontmatter), f"# digest · {source} · {heading_id}", ""]

    output.append("## 1. 用户目标")
    users = [event for event in safe_events if event.kind == "user"]
    if compact:
        shown_users, user_gap = _head_tail_split(users, 3, 9)
        user_char_limit = 2000 if len(shown_users) <= 5 else 1200
    else:
        shown_users, user_gap = _head_tail(users, None if full else 20)
        user_char_limit = 2000
    for event in shown_users:
        output.append(
            f"- （{ref_text(event.ref)}）{_truncate(event.text, user_char_limit, full=full)}"
        )
    if user_gap:
        output.append(f"- …（中间省略 {user_gap} 个用户 turn）")
    if not users:
        output.append("- （无）")
    output.append("")

    output.append("## 2. 摘要与最终结论")
    highlights = _dedupe_events(
        event
        for event in safe_events
        if is_compaction_event(event)
        or (event.kind == "meta" and _META_HIGHLIGHT_RE.search(event.text or ""))
    )
    if compact and len(highlights) > 2:
        shown_highlights = highlights[-2:]
        meta_gap = len(highlights) - 2
    else:
        shown_highlights, meta_gap = _head_tail(highlights, None if full else 6)
    if compact and meta_gap:
        output.append(
            f"- …（更早的 {meta_gap} 条历史摘要已省略；可用 `ahub show {source} {heading_id} --checkpoint` 查看最新完整压缩摘要）"
        )
    for event in shown_highlights:
        output.append(
            f"- （{ref_text(event.ref)}）[摘要] {_truncate(event.text, 1000, full=full)}"
        )
    if not compact and meta_gap:
        output.append(f"- …（中间省略 {meta_gap} 条重复/历史摘要）")

    narrative_kinds = {"assistant"}
    if include_reasoning:
        narrative_kinds.add("thinking")
    narratives = [event for event in safe_events if event.kind in narrative_kinds]
    if compact:
        shown_narratives, narrative_gap = _head_tail_split(narratives, 2, 10)
    else:
        shown_narratives, narrative_gap = _head_tail(narratives, None if full else 40)
    tail_focus_start = max(0, len(shown_narratives) - 3)
    for idx, event in enumerate(shown_narratives):
        label = "思考" if event.kind == "thinking" else "正文"
        if event.kind == "thinking":
            limit = 500
        elif compact and len(shown_narratives) > 4 and idx < tail_focus_start:
            limit = 600
        else:
            limit = 4000
        output.append(
            f"- （{ref_text(event.ref)}）[{label}] "
            f"{_truncate(event.text, limit, full=full)}"
        )
    if narrative_gap:
        output.append(f"- …（中间省略 {narrative_gap} 条正文/思考）")
    if not shown_highlights and not narratives:
        output.append("- （无）")
    output.append("")

    output.append("## 3. 工具调用")
    calls = [event for event in safe_events if event.kind == "tool_call"]
    if compact:
        if calls:
            by_tool = Counter(event.tool or "?" for event in calls)
            summary = ", ".join(
                f"{tool}×{count}" for tool, count in by_tool.most_common(12)
            )
            if len(by_tool) > 12:
                summary += f" 等 {len(by_tool)} 种"
            output.append(
                f"- 共 {len(calls)} 次调用：{summary}（加 --with-tools 查看逐条调用）"
            )
            failed_calls = [
                event
                for event in calls
                if (event.status or "").lower() in _FAILED_STATUS
            ]
            for event in failed_calls[:10]:
                output.append(
                    f"- （{ref_text(event.ref)}）[失败] {_TICK}{event.tool}{_TICK} "
                    f"{_truncate(event.args, 300, full=False)}"
                )
        else:
            output.append("- （无）")
    else:
        shown_calls, call_gap = _head_tail(calls, None if full else 60)
        for event in shown_calls:
            output.append(
                f"- （{ref_text(event.ref)}）{_TICK}{event.tool}{_TICK} "
                f"{_truncate(event.args, 300, full=full)}"
            )
        if call_gap:
            output.append(f"- …（中间省略 {call_gap} 条工具调用）")
        if not calls:
            output.append("- （无）")
    output.append("")

    output.append("## 4. 工具结果与验证")
    results = [event for event in safe_events if event.kind == "tool_result"]
    if compact:
        failed_results = [
            event
            for event in results
            if (event.status or "").lower() in _FAILED_STATUS
        ]
        if failed_results:
            for event in failed_results[:10]:
                output.append(
                    f"- （{ref_text(event.ref)}）[失败] "
                    f"{_truncate(event.text, 800, full=False)}"
                )
            if len(failed_results) > 10:
                output.append(f"- …（另有 {len(failed_results) - 10} 条失败工具结果）")
            ok_count = len(results) - len(failed_results)
            if ok_count:
                output.append(
                    f"- （另有 {ok_count} 条正常工具结果已省略；加 --with-tools 查看）"
                )
        elif results:
            output.append(
                f"- 无失败记录（共 {len(results)} 条工具结果；加 --with-tools 查看，或用 source <ref> 按需回查）"
            )
        else:
            output.append("- （无）")
    else:
        shown_results, result_gap = _head_tail(results, None if full else 20)
        for event in shown_results:
            failed = (event.status or "").lower() in _FAILED_STATUS
            marker = "[失败] " if failed else ""
            output.append(
                f"- （{ref_text(event.ref)}）{marker}{_truncate(event.text, 800, full=full)}"
            )
        if result_gap:
            output.append(f"- …（中间省略 {result_gap} 条工具结果）")
        if not results:
            output.append("- （无）")
    output.append("")

    output.append("## 5. 涉及文件（✎修改 · ◉读取 · ·提及）")
    marks = {"edit": "✎", "read": "◉", "mention": "·"}
    file_limit = 40 if compact else 120
    shown_files = file_refs if full else file_refs[:file_limit]
    for file_ref in shown_files:
        output.append(f"- {marks[file_ref.action]} {_TICK}{file_ref.path}{_TICK}")
    if len(file_refs) > len(shown_files):
        output.append(
            f"- …（另有 {len(file_refs) - len(shown_files)} 个，使用 files 查看）"
        )
    if not file_refs:
        output.append("- （未识别到路径）")
    output.append("")

    output.append("## 6. 来源与复核")
    distribution = Counter(event.kind for event in safe_events)
    output.append(
        "- 事件总数：{}；类型分布：{}".format(
            len(safe_events),
            ", ".join(f"{kind}={count}" for kind, count in distribution.items()),
        )
    )
    output.append("- 使用 ahub source [agent] <session> <ref> 按 ref 复核。")
    if not unsafe_raw:
        output.append(f"- 默认脱敏已命中 {redact.last_hits()} 处；--full 不取消脱敏。")
    output.append("")

    return "\n".join(output)


def build_checkpoint_summary(
    *,
    source: str,
    session_id: str,
    title: str,
    date: str,
    events: list[Event],
    model: str | None = None,
    cwd: str | None = None,
    thread_id: str | None = None,
    all_checkpoints: bool = False,
    with_tail: bool = False,
    with_tools: bool = False,
    full: bool = False,
    unsafe_raw: bool = False,
    include_reasoning: bool = False,
    display_id: str | None = None,
) -> tuple[str, bool]:
    """只读提取会话压缩摘要（compact/checkpoint）视图，可选附带压缩点后增量尾部。

    返回 ``(rendered_markdown, has_checkpoints)``。
    当会话没有任何可读压缩摘要时，绝不静默倾倒全量日志，而是返回明确提示与改用常规
    ``ahub show`` 的引导命令。
    """

    redact.reset_counter()
    safe_events = _redact_events_copy(events, unsafe_raw=unsafe_raw)
    if unsafe_raw:
        safe_title, safe_model, safe_cwd = title, model, cwd
    else:
        safe_title = redact.redact(title)
        safe_model = redact.redact(model or "") or None
        safe_cwd = redact.redact(cwd or "") or None

    heading_id = _short_heading_id(session_id, display_id)
    # 收集全部带可读正文的压缩节点；相同正文连续/重复出现时保留较晚一条（使 tail 起点准确）。
    raw_cps: list[tuple[int, Event, str]] = []
    for idx, event in enumerate(safe_events):
        if not is_compaction_event(event):
            continue
        body = _strip_compaction_prefix(event.text or "")
        if not body:
            continue
        raw_cps.append((idx, event, body))

    deduped_rev: list[tuple[int, Event, str]] = []
    seen_bodies: set[str] = set()
    for item in reversed(raw_cps):
        if item[2] in seen_bodies:
            continue
        seen_bodies.add(item[2])
        deduped_rev.append(item)
    checkpoints = list(reversed(deduped_rev))

    if not checkpoints:
        encrypted_count = sum(
            event.subtype == "compaction_encrypted" for event in safe_events
        )
        boundary_count = sum(
            event.subtype == "compaction_boundary" for event in safe_events
        )
        user_turns = sum(event.kind == "user" for event in safe_events)
        tool_calls = sum(event.kind == "tool_call" for event in safe_events)
        show_cmd = f"ahub show {source} {heading_id}"
        if encrypted_count:
            notice = (
                f"（该会话检测到 {encrypted_count} 个压缩节点，但仅包含服务端加密压缩内容、"
                f"无可读明文摘要：{source} {heading_id}；共 {user_turns} 轮用户对话 / "
                f"{tool_calls} 次工具调用。请改用常规视图：`{show_cmd}`）"
            )
        elif boundary_count:
            notice = (
                f"（该会话检测到 {boundary_count} 个压缩边界标记，但源日志未保存可读摘要正文："
                f"{source} {heading_id}；共 {user_turns} 轮用户对话 / {tool_calls} 次工具调用。"
                f"请改用常规视图：`{show_cmd}`）"
            )
        else:
            notice = (
                f"（该会话无 compact/checkpoint 压缩摘要记录：{source} {heading_id}；"
                f"共 {user_turns} 轮用户对话 / {tool_calls} 次工具调用。"
                f"请改用常规视图：`{show_cmd}`）"
            )
        return notice, False

    last_idx = checkpoints[-1][0]
    tail_events = safe_events[last_idx + 1 :]
    tail_users = [event for event in tail_events if event.kind == "user"]
    tail_assistants = [event for event in tail_events if event.kind == "assistant"]
    tail_calls = [event for event in tail_events if event.kind == "tool_call"]
    tail_results = [event for event in tail_events if event.kind == "tool_result"]
    selected = checkpoints if all_checkpoints else [checkpoints[-1]]

    frontmatter = [
        "---",
        "schema_version: 2",
        'mode: "checkpoint"',
        f"source: {_yaml_scalar(source)}",
        f"session_id: {_yaml_scalar(session_id)}",
    ]
    if thread_id:
        frontmatter.append(f"thread_id: {_yaml_scalar(thread_id)}")
        frontmatter.append(f"resume_uri: {_yaml_scalar('codex://threads/' + thread_id)}")
    frontmatter.extend(
        [
            f"title: {_yaml_scalar(safe_title or '(无)')}",
            f"date: {_yaml_scalar(date)}",
        ]
    )
    if safe_model:
        frontmatter.append(f"model: {_yaml_scalar(safe_model)}")
    if safe_cwd:
        frontmatter.append(f"cwd: {_yaml_scalar(safe_cwd)}")
    frontmatter.extend(
        [
            f"checkpoints_total: {len(checkpoints)}",
            f"checkpoints_shown: {len(selected)}",
            f"tail_user_turns: {len(tail_users)}",
            f"tail_assistant_turns: {len(tail_assistants)}",
            f"tail_tool_calls: {len(tail_calls)}",
            f"tail_included: {'true' if with_tail else 'false'}",
            f"redacted: {'false' if unsafe_raw else 'true'}",
            "---",
            "",
        ]
    )

    output = ["\n".join(frontmatter), f"# checkpoint · {source} · {heading_id}", ""]
    total = len(checkpoints)
    for ordinal, (_, event, body) in enumerate(selected, 1):
        index_num = ordinal if all_checkpoints else total
        meta_bits = [ref_text(event.ref)]
        if event.ts:
            meta_bits.append(event.ts)
        meta_tag = " · ".join(meta_bits)
        if all_checkpoints:
            heading = f"## 压缩摘要 #{index_num} / {total}（{meta_tag}）"
        else:
            heading = f"## 最新压缩摘要（第 {index_num} / {total} 次 · {meta_tag}）"
        output.append(heading)
        output.append(body)
        output.append("")

    if with_tail:
        output.append("## 压缩点之后的新增进展")
        tail_dialogue_kinds = {"user", "assistant"}
        if include_reasoning:
            tail_dialogue_kinds.add("thinking")
        tail_dialogues = [
            event for event in tail_events if event.kind in tail_dialogue_kinds
        ]
        if not tail_dialogues and not tail_calls and not tail_results:
            output.append("- （最新压缩点之后无新增对话或工具调用）")
        else:
            if tail_dialogues:
                shown_tail, tail_gap = (
                    (tail_dialogues, 0)
                    if full or len(tail_dialogues) <= 20
                    else (tail_dialogues[-20:], len(tail_dialogues) - 20)
                )
                if tail_gap:
                    output.append(
                        f"- …（压缩点之后更早的 {tail_gap} 条对话已省略，加 --full 查看全部）"
                    )
                role_labels = {
                    "user": "用户",
                    "assistant": "助手",
                    "thinking": "思考",
                }
                for event in shown_tail:
                    limit = 500 if event.kind == "thinking" else (
                        2000 if event.kind == "user" else 4000
                    )
                    output.append(
                        f"- （{ref_text(event.ref)}）[{role_labels[event.kind]}] "
                        f"{_truncate(event.text, limit, full=full)}"
                    )
            if tail_calls or tail_results:
                if with_tools:
                    for event in tail_calls:
                        output.append(
                            f"- （{ref_text(event.ref)}）[工具] {_TICK}{event.tool}{_TICK} "
                            f"{_truncate(event.args, 300, full=full)}"
                        )
                    for event in tail_results:
                        failed = (event.status or "").lower() in _FAILED_STATUS
                        marker = "[失败结果] " if failed else "[结果] "
                        output.append(
                            f"- （{ref_text(event.ref)}）{marker}"
                            f"{_truncate(event.text, 800, full=full)}"
                        )
                else:
                    if tail_calls:
                        by_tool = Counter(event.tool or "?" for event in tail_calls)
                        summary = ", ".join(
                            f"{tool}×{count}" for tool, count in by_tool.most_common(8)
                        )
                        output.append(
                            f"- 压缩后工具调用：共 {len(tail_calls)} 次（{summary}；加 --with-tools 展开）"
                        )
                    failed_tail_calls = [
                        event
                        for event in tail_calls
                        if (event.status or "").lower() in _FAILED_STATUS
                    ]
                    failed_tail_results = [
                        event
                        for event in tail_results
                        if (event.status or "").lower() in _FAILED_STATUS
                    ]
                    for event in failed_tail_calls[:5]:
                        output.append(
                            f"- （{ref_text(event.ref)}）[失败] {_TICK}{event.tool}{_TICK} "
                            f"{_truncate(event.args, 300, full=False)}"
                        )
                    for event in failed_tail_results[:5]:
                        output.append(
                            f"- （{ref_text(event.ref)}）[失败结果] "
                            f"{_truncate(event.text, 600, full=False)}"
                        )
            tail_files = extract_file_refs(
                tail_events, include_reasoning=include_reasoning
            )
            if tail_files:
                marks = {"edit": "✎", "read": "◉", "mention": "·"}
                shown_tail_files = tail_files if full else tail_files[:20]
                file_items = ", ".join(
                    f"{marks[f.action]}{_TICK}{f.path}{_TICK}" for f in shown_tail_files
                )
                extra = (
                    f"（另有 {len(tail_files) - len(shown_tail_files)} 个）"
                    if len(tail_files) > len(shown_tail_files)
                    else ""
                )
                output.append(f"- 压缩后涉及文件：{file_items}{extra}")
        output.append("")
    else:
        if tail_users or tail_assistants or tail_calls:
            output.append(
                f"> 提示：最新压缩点之后还有 {len(tail_users)} 轮用户对话、"
                f"{len(tail_assistants)} 条助手回复、{len(tail_calls)} 次工具调用；"
                f"加 `--with-tail` 附带压缩后增量。"
            )
            output.append("")
        else:
            output.append("> 最新压缩点之后无新增对话，可直接按以上摘要续接。")
            output.append("")

    footer_bits = [f"复核：`ahub source {source} {heading_id} <ref>`"]
    if not all_checkpoints and total > 1:
        footer_bits.append(f"共 {total} 条压缩节点，加 `--all-checkpoints` 查看全部")
    if not unsafe_raw:
        footer_bits.append(f"默认脱敏命中 {redact.last_hits()} 处")
    output.append("- " + "；".join(footer_bits) + "。")
    output.append("")

    return "\n".join(output), True
