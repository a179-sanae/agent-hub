"""codex 适配器。

源：
  - ~/.codex/sessions/YYYY/MM/DD/rollout-<ts>-<uuid>.jsonl[.zst]
  - ~/.codex/archived_sessions/rollout-<ts>-<uuid>.jsonl[.zst]
行结构：{timestamp, type, payload}
会话 ID 使用 session_meta.payload.id 完整 UUID；fork 文件额外保留原 thread UUID。
所有事件以 JSONL line=N 作为精确回源入口。
  session_meta                            → meta（session_id / cwd / model_provider）
  response_item/message role=user         → user（真实用户 turn；resume 链的
                                            历史回放也走这里）
  response_item/message role=assistant    → assistant（模型正文）
  response_item/message role=developer    → meta（注入的 AGENTS.md/memory 上下文）
  response_item/user 以 <tag> 开头        → meta（注入上下文，非真实用户 turn）
  event_msg/user_message {message}        → user（旧版编码；与相邻 response_item
                                            同文时只记一条）
  event_msg/agent_message {message}       → assistant（同上）
  response_item/reasoning {summary}       → thinking（summary 非空时；否则多为加密）
  response_item/custom_tool_call {name, input}    → tool_call
  response_item/custom_tool_call_output {output}  → tool_result
  response_item/function_call / _output   → 同上
  其余（token_count/patch_apply/…）       → meta 简述
"""
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from agent_hub.core.events import Event, SourceRef
from agent_hub.core.resolve import resolve_session as _core_resolve
from agent_hub.core.session import SessionInfo, mtime_iso
from agent_hub.core.zstd_util import (
    ZST_SUFFIXES as _ZST_SUFFIXES,
    has_zstd,
    open_text_maybe_zstd as _open_session_text,
    read_zstd_bytes,
)


def _rollout_stem(p: Path) -> str:
    name = p.name
    for ext in (".jsonl.zst", ".jsonl.zstd", ".jsonl"):
        if name.endswith(ext):
            return name[: -len(ext)]
    return p.stem


def _is_rollout_file(p: Path) -> bool:
    return p.is_file() and p.name.startswith("rollout-") and (
        p.name.endswith(".jsonl")
        or p.name.endswith(".jsonl.zst")
        or p.name.endswith(".jsonl.zstd")
    )


_UUID_RE = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)

# 注入上下文统一包在 <tag>…</tag> 里（user_instructions / environment_context /
# recommended_plugins / turn_aborted / app-context 等），以及早期 Codex 以
# `# AGENTS.md instructions` 注入的规则文本；真实用户输入极少以此起头。
_INJECTED_RE = re.compile(
    r"^(?:<[A-Za-z_][A-Za-z0-9_.\-]{0,60}>|#\s*AGENTS\.md\s+instructions\b)",
    re.IGNORECASE,
)


def _load_session_index(data_dir: Path) -> dict[str, tuple[str, str]]:
    """读取 ~/.codex/session_index.jsonl（权威标题与最后活动时间）。"""
    if data_dir.name != "sessions":
        return {}
    idx_path = data_dir.parent / "session_index.jsonl"
    if not idx_path.is_file():
        return {}
    result: dict[str, tuple[str, str]] = {}
    try:
        with open(idx_path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                sid = str(d.get("id") or "").strip()
                if not sid:
                    continue
                name = str(d.get("thread_name") or "").strip()
                upd = str(d.get("updated_at") or "").strip()
                prev_name, prev_upd = result.get(sid, ("", ""))
                result[sid] = (name or prev_name, upd or prev_upd)
    except OSError:
        return {}
    return result


def _extract_subagent_info(payload: dict) -> tuple[bool, str]:
    """从 session_meta.payload 判定是否为子代理（如 guardian 审查器）并取标签。"""
    source = payload.get("source")
    if isinstance(source, dict) and "subagent" in source:
        sub = source.get("subagent")
        tag = ""
        if isinstance(sub, dict):
            tag = str(sub.get("other") or sub.get("role") or sub.get("name") or "")
        elif isinstance(sub, str):
            tag = sub
        return True, tag or str(payload.get("agent_role") or "subagent")
    if isinstance(source, str) and "subagent" in source.lower():
        return True, str(payload.get("agent_role") or source)
    if payload.get("parent_thread_id"):
        return True, str(payload.get("agent_role") or "subagent")
    return False, ""


def _scan_head(p: Path, limit: int = 262144) -> tuple[str, str, str, str, str, bool, str, str]:
    date, title, model, cwd, session_id = "", "", "", "", ""
    is_subagent, sub_tag, first_ts = False, "", ""
    try:
        with _open_session_text(p) as f:
            head = f.read(limit)
    except (OSError, RuntimeError, Exception):
        return date, title, model, cwd, session_id, is_subagent, sub_tag, first_ts
    for line in head.splitlines():
        if not line.strip():
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        ts = d.get("timestamp") or ""
        if ts and not first_ts:
            first_ts = ts
        if not date and ts:
            date = ts[:10]
        p_ = d.get("payload") or {}
        if d.get("type") == "session_meta":
            if not session_id and p_.get("id"):
                session_id = str(p_["id"])
            if not cwd and p_.get("cwd"):
                cwd = p_["cwd"]
            if not model and p_.get("model_provider"):
                model = f"provider={p_['model_provider']}"
            sub_flag, tag = _extract_subagent_info(p_)
            if sub_flag:
                is_subagent = True
                sub_tag = tag
        if d.get("type") == "event_msg" and p_.get("type") == "user_message" and not title:
            msg = (p_.get("message") or "").strip()
            if msg and not _INJECTED_RE.match(msg):
                title = msg.replace("\n", " ")[:80]
        if (
            d.get("type") == "response_item"
            and p_.get("type") == "message"
            and p_.get("role") == "user"
            and not title
        ):
            msg = _output_text(p_.get("content")).strip()
            if msg and not _INJECTED_RE.match(msg):
                title = msg.replace("\n", " ")[:80]
        if title and session_id:
            break
    return date, title, model, cwd, session_id, is_subagent, sub_tag, first_ts


def _tail_timestamp(p: Path, tail_bytes: int = 16384) -> str:
    """对未压缩 JSONL 快速从末尾提取最后一条事件的 timestamp（避免归档拷贝刷新 mtime 失真）。"""
    if p.suffix.lower() in _ZST_SUFFIXES:
        return ""
    try:
        size = p.stat().st_size
        with open(p, "rb") as f:
            if size > tail_bytes:
                f.seek(size - tail_bytes)
            chunk = f.read().decode("utf-8", errors="replace")
    except OSError:
        return ""
    for line in reversed(chunk.splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        ts = d.get("timestamp")
        if isinstance(ts, str) and ts:
            return ts
    return ""


def _build_session_info(
    p: Path,
    index_map: dict[str, tuple[str, str]],
    *,
    is_archived: bool = False,
) -> SessionInfo:
    date, title, model, cwd, meta_id, is_sub, sub_tag, first_ts = _scan_head(p)
    stem = _rollout_stem(p)
    filename_ids = _UUID_RE.findall(stem)
    sid = meta_id or (filename_ids[-1] if filename_ids else stem)
    thread_id = filename_ids[0] if filename_ids else sid
    idx_title, idx_updated = index_map.get(sid, ("", ""))
    final_title = idx_title or title
    if is_sub and sub_tag and not final_title.startswith("["):
        final_title = f"[{sub_tag}] {final_title}" if final_title else f"[{sub_tag}]"
    if idx_updated:
        updated_at = idx_updated
    elif is_archived:
        # 归档搬运会刷新文件 mtime，优先用文件内真实时间戳
        updated_at = _tail_timestamp(p) or first_ts or mtime_iso(p)
    else:
        updated_at = mtime_iso(p) or first_ts
    return SessionInfo(
        session_id=sid,
        path=p,
        date=date or p.name[8:18],
        title=final_title,
        model=model,
        cwd=cwd,
        thread_id=thread_id,
        updated_at=updated_at,
        is_subagent=is_sub,
    )


def _iter_rollout_paths(data_dir: Path) -> list[tuple[Path, bool]]:
    """收集 sessions/ 与同级 archived_sessions/ 下的 rollout 文件（含 .jsonl.zst）。"""
    found: list[tuple[Path, bool]] = []
    roots: list[tuple[Path, bool]] = []
    if data_dir.is_dir():
        roots.append((data_dir, False))
    archive_dir = data_dir.parent / "archived_sessions"
    if data_dir.name == "sessions" and archive_dir.is_dir():
        roots.append((archive_dir, True))

    for root, is_archived in roots:
        for pattern in ("rollout-*.jsonl", "rollout-*.jsonl.zst", "rollout-*.jsonl.zstd"):
            for p in root.rglob(pattern):
                if _is_rollout_file(p):
                    found.append((p, is_archived))
    return found


def find_sessions(data_dir: Path) -> list[SessionInfo]:
    items = _iter_rollout_paths(data_dir)
    if not items:
        return []
    index_map = _load_session_index(data_dir)
    archived_map = {p: is_arch for p, is_arch in items}
    if len(items) > 16:
        with ThreadPoolExecutor(max_workers=8) as pool:
            out = list(
                pool.map(
                    lambda item: _build_session_info(
                        item[0], index_map, is_archived=item[1]
                    ),
                    items,
                )
            )
    else:
        out = [
            _build_session_info(p, index_map, is_archived=is_arch)
            for p, is_arch in items
        ]

    def _sort_key(s: SessionInfo):
        try:
            mt = s.path.stat().st_mtime
        except OSError:
            mt = 0.0
        # 活跃会话优先于同 ID 归档副本；有索引时间时与文件时间协同排序
        return (0 if archived_map.get(s.path) else 1, s.updated_at or "", mt, s.path.name)

    out.sort(key=_sort_key, reverse=True)
    return out


def grep_raw_match(path: Path, needles: list[str]) -> bool:
    """grep 预筛：透明兼容 .jsonl 与 .jsonl.zst/.zstd，覆盖 sessions 与 archived_sessions。"""
    try:
        if path.suffix.lower() in _ZST_SUFFIXES:
            if not has_zstd():
                return True
            raw = read_zstd_bytes(path)
        else:
            raw = path.read_bytes()
    except OSError:
        return False
    raw = raw.lower()
    return any(needle.encode("utf-8") in raw for needle in needles)


def resolve_session(data_dir: Path, prefix: str) -> SessionInfo:
    return _core_resolve(find_sessions(data_dir), "codex", prefix)


def _output_text(output) -> str:
    if isinstance(output, str):
        return output
    if isinstance(output, list):
        parts = []
        for b in output:
            if isinstance(b, dict) and b.get("text"):
                parts.append(b["text"])
        return "\n".join(parts).strip()
    return "" if output is None else str(output)


def iter_events(path: Path, session_id: str | None = None) -> list[Event]:
    events: list[Event] = []

    def _push_message(kind: str, text: str, ref: SourceRef, ts: str) -> None:
        # 同一 turn 的 response_item 与 event_msg 两种编码相邻同文时只记一条；
        # 中间隔了其他事件后再次出现的同文消息（如再次输入“继续”）仍会保留。
        if events:
            last = events[-1]
            if last.kind == kind and " ".join(last.text.split()) == " ".join(text.split()):
                return
        events.append(Event(kind, text, ref=ref, ts=ts))

    with _open_session_text(path) as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                events.append(Event(
                    "meta",
                    f"（无法解析的行：{line[:80]}…）",
                    ref=SourceRef(line=line_no),
                ))
                continue
            ts = d.get("timestamp", "")
            p = d.get("payload") or {}
            pt = p.get("type", "") if isinstance(p, dict) else ""
            payload_id = str(p.get("id") or p.get("client_id") or "")
            ref = SourceRef(line=line_no, event_id=payload_id[:12])
            t = d.get("type", "?")
            if t == "session_meta":
                events.append(Event("meta", f"session cwd={p.get('cwd', '')} provider={p.get('model_provider', '')}", ref=ref, ts=ts))
            elif t == "event_msg":
                if pt == "user_message":
                    m = (p.get("message") or "").strip()
                    if m:
                        _push_message("user", m, ref, ts)
                elif pt == "agent_message":
                    m = (p.get("message") or "").strip()
                    if m:
                        _push_message("assistant", m, ref, ts)
                else:
                    events.append(Event("meta", f"event_msg/{pt} {str(p)[:80]}", ref=ref, ts=ts))
            elif t == "response_item":
                if pt == "message":
                    role = p.get("role")
                    text = _output_text(p.get("content")).strip()
                    if role == "user" and text:
                        if _INJECTED_RE.match(text):
                            events.append(Event("meta", f"注入上下文(user)：{text[:120]}", ref=ref, ts=ts))
                        else:
                            _push_message("user", text, ref, ts)
                    elif role == "assistant" and text:
                        _push_message("assistant", text, ref, ts)
                    elif role == "developer" and text:
                        events.append(Event("meta", f"注入上下文(developer)：{text[:120]}", ref=ref, ts=ts))
                elif pt == "reasoning":
                    summary = p.get("summary") or []
                    s = " ".join(x.get("text", "") if isinstance(x, dict) else str(x) for x in summary).strip()
                    if s:
                        events.append(Event("thinking", s, ref=ref, ts=ts))
                elif pt in ("custom_tool_call", "function_call"):
                    inp = p.get("input", p.get("arguments", ""))
                    if isinstance(inp, (dict, list)):
                        inp = json.dumps(inp, ensure_ascii=False)
                    events.append(Event("tool_call", tool=p.get("name", "?"), args=str(inp), ref=ref, ts=ts))
                elif pt in ("custom_tool_call_output", "function_call_output"):
                    text = _output_text(p.get("output"))
                    if text:
                        events.append(Event("tool_result", text, ref=ref, ts=ts))
                else:
                    events.append(Event("meta", f"response_item/{pt} {str(p)[:80]}", ref=ref, ts=ts))
            elif t == "turn_context":
                model = p.get("model") or p.get("model_provider") or ""
                events.append(Event(
                    "meta",
                    f"turn_context model={model} cwd={p.get('cwd', '')}",
                    ref=ref,
                    ts=ts,
                ))
            else:
                events.append(Event("meta", f"{t} {str(p)[:80]}", ref=ref, ts=ts))
    return events
