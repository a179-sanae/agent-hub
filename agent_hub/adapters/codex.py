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
  response_item/user 已知注入块           → meta（注入上下文，非真实用户 turn）
  event_msg/user_message {message}        → user（旧版编码；与相邻 response_item
                                            同文时只记一条）
  event_msg/agent_message {message}       → assistant（同上）
  response_item/reasoning {summary}       → thinking（summary 非空时；否则多为加密）
  response_item/custom_tool_call {name, input}    → tool_call
  response_item/custom_tool_call_output {output}  → tool_result
  response_item/function_call / _output   → 同上
  其余（token_count/patch_apply/…）       → meta 简述
"""
from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from agent_hub.core.events import Event, SourceRef
from agent_hub.core.resolve import resolve_session as _core_resolve
from agent_hub.core.session import SessionInfo, mtime_iso
from agent_hub.core.zstd_util import (
    ZST_SUFFIXES as _ZST_SUFFIXES,
)
from agent_hub.core.zstd_util import (
    ZSTD_ERRORS,
    grep_zstd_chunks,
    has_zstd,
)
from agent_hub.core.zstd_util import (
    open_text_maybe_zstd as _open_session_text,
)

_UUID_RE = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)
_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")

# Codex 已知的注入上下文标签白名单；避免误伤以 <div>/<svg>/<T>/<path> 等开头的真实用户输入。
_CODEX_INJECTED_TAGS = frozenset(
    {
        "user_instructions",
        "environment_context",
        "recommended_plugins",
        "turn_aborted",
        "app-context",
        "external_codex_apps_open_page",
        "permissions",
        "collaboration_mode",
        "system-reminder",
        "system_reminder",
        "system_message",
        "developer_instructions",
        "instructions",
        "skill",
        "skills_instructions",
        "memory",
        "memories",
        "turn_context",
        "subagent_notification",
        "local_shell_context",
        "tool_context",
        "agents_md",
        "project_instructions",
        "runtime_context",
    }
)
_LEADING_TAG_RE = re.compile(r"^<([A-Za-z_][A-Za-z0-9_.\-]{0,60})(?:\s[^>]*)?>")
_AGENTS_MD_INJECTED_RE = re.compile(
    r"^#\s*AGENTS\.md\s+instructions(?:\s+for\s+[^\r\n]+)?\s*\r?\n+\s*<INSTRUCTIONS>",
    re.IGNORECASE,
)


def _is_injected_user_text(text: str) -> bool:
    stripped = text.lstrip()
    if not stripped:
        return False
    if _AGENTS_MD_INJECTED_RE.match(stripped):
        return True
    match = _LEADING_TAG_RE.match(stripped)
    return bool(match and match.group(1).lower() in _CODEX_INJECTED_TAGS)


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


def _sibling_codex_root(data_dir: Path) -> Path | None:
    """定位可能存放 session_index.jsonl 与 archived_sessions/ 的父目录。"""
    try:
        resolved = data_dir.resolve()
    except OSError:
        resolved = data_dir
    if resolved.name == "sessions":
        return resolved.parent
    parent = resolved.parent
    if (parent / "session_index.jsonl").is_file() or (parent / "archived_sessions").is_dir():
        return parent
    return None


def _load_session_index(data_dir: Path) -> dict[str, tuple[str, str]]:
    """读取 ~/.codex/session_index.jsonl（权威标题与最后活动时间）。"""
    base = _sibling_codex_root(data_dir)
    if base is None:
        return {}
    idx_path = base / "session_index.jsonl"
    if not idx_path.is_file():
        return {}
    result: dict[str, tuple[str, str]] = {}
    try:
        with open(idx_path, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(d, dict):
                    continue
                sid = str(d.get("id") or "").strip()
                if not sid:
                    continue
                name = str(d.get("thread_name") or "").strip()
                upd = str(d.get("updated_at") or "").strip()
                prev_name, prev_upd = result.get(sid, ("", ""))
                best_upd = max(upd, prev_upd) if (upd and prev_upd) else (upd or prev_upd)
                result[sid] = (name or prev_name, best_upd)
    except OSError:
        return {}
    return result


def _extract_subagent_info(payload: dict) -> tuple[bool, str]:
    """从 session_meta.payload 判定是否为子代理（如 guardian / thread_spawn）并取标签。"""
    source = payload.get("source")
    if isinstance(source, dict) and "subagent" in source:
        sub = source.get("subagent")
        tag = ""
        if isinstance(sub, dict):
            tag = str(sub.get("other") or sub.get("role") or sub.get("name") or "")
            if not tag and isinstance(sub.get("thread_spawn"), dict):
                spawn = sub["thread_spawn"]
                tag = str(
                    spawn.get("agent_role")
                    or spawn.get("agent_nickname")
                    or spawn.get("role")
                    or spawn.get("name")
                    or ""
                )
        elif isinstance(sub, str):
            tag = sub
        return True, tag or str(payload.get("agent_role") or "subagent")
    if isinstance(source, str) and "subagent" in source.lower():
        return True, str(payload.get("agent_role") or source)
    if payload.get("parent_thread_id"):
        return True, str(payload.get("agent_role") or "subagent")
    return False, ""


def _content_blocks(content) -> list[str]:
    if isinstance(content, str):
        text = content.strip()
        return [text] if text else []
    if isinstance(content, list):
        parts: list[str] = []
        for b in content:
            if isinstance(b, dict):
                raw = b.get("text")
                if isinstance(raw, str) and raw.strip():
                    parts.append(raw.strip())
            elif isinstance(b, str) and b.strip():
                parts.append(b.strip())
        return parts
    return []


def _scan_head(p: Path, limit: int = 262144) -> tuple[str, str, str, str, str, bool, str, str]:
    date, title, model, cwd, session_id = "", "", "", "", ""
    is_subagent, sub_tag, first_ts = False, "", ""
    try:
        with _open_session_text(p) as f:
            head = f.read(limit)
    except (*ZSTD_ERRORS, ValueError):
        return date, title, model, cwd, session_id, is_subagent, sub_tag, first_ts
    for line in head.splitlines():
        if not line.strip():
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(d, dict):
            continue
        raw_ts = d.get("timestamp")
        ts = raw_ts if isinstance(raw_ts, str) else ""
        if ts and not first_ts:
            first_ts = ts
        if not date and ts:
            date = ts[:10]
        raw_payload = d.get("payload")
        p_ = raw_payload if isinstance(raw_payload, dict) else {}
        if d.get("type") == "session_meta":
            if not session_id and p_.get("id"):
                session_id = str(p_["id"])
            if not cwd and isinstance(p_.get("cwd"), str) and p_["cwd"]:
                cwd = p_["cwd"]
            if not model and isinstance(p_.get("model_provider"), str) and p_["model_provider"]:
                model = f"provider={p_['model_provider']}"
            sub_flag, tag = _extract_subagent_info(p_)
            if sub_flag:
                is_subagent = True
                sub_tag = tag
        if d.get("type") == "event_msg" and p_.get("type") == "user_message" and not title:
            raw_msg = p_.get("message")
            msg = raw_msg.strip() if isinstance(raw_msg, str) else ""
            if msg and not _is_injected_user_text(msg):
                title = msg.replace("\n", " ")[:80]
        if (
            d.get("type") == "response_item"
            and p_.get("type") == "message"
            and p_.get("role") == "user"
            and not title
        ):
            for block in _content_blocks(p_.get("content")):
                if not _is_injected_user_text(block):
                    title = block.replace("\n", " ")[:80]
                    break
        if title and session_id:
            break
    return date, title, model, cwd, session_id, is_subagent, sub_tag, first_ts


def _tail_timestamp(p: Path, tail_bytes: int = 131072) -> str:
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
        if not isinstance(d, dict):
            continue
        ts = d.get("timestamp")
        if isinstance(ts, str) and ts:
            return ts
    return ""


def _filename_date(name: str) -> str:
    m = _DATE_RE.search(name)
    return m.group(1) if m else ""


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
        date=date or _filename_date(p.name),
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
    base = _sibling_codex_root(data_dir)
    if base is not None:
        archive_dir = base / "archived_sessions"
        try:
            same_as_data = archive_dir.resolve() == data_dir.resolve()
        except OSError:
            same_as_data = False
        if archive_dir.is_dir() and not same_as_data:
            roots.append((archive_dir, True))

    for root, is_archived in roots:
        for pattern in ("rollout-*.jsonl", "rollout-*.jsonl.zst", "rollout-*.jsonl.zstd"):
            try:
                matched = list(root.rglob(pattern))
            except OSError:
                continue
            for p in matched:
                if _is_rollout_file(p):
                    found.append((p, is_archived))
    return found


def find_sessions(data_dir: Path) -> list[SessionInfo]:
    items = _iter_rollout_paths(data_dir)
    if not items:
        return []
    index_map = _load_session_index(data_dir)
    archived_map = dict(items)

    def _safe_build(item: tuple[Path, bool]) -> SessionInfo | None:
        p, is_arch = item
        try:
            return _build_session_info(p, index_map, is_archived=is_arch)
        except OSError:
            return None

    if len(items) > 16:
        with ThreadPoolExecutor(max_workers=8) as pool:
            built = list(pool.map(_safe_build, items))
    else:
        built = [_safe_build(item) for item in items]

    out = [s for s in built if s is not None]

    # 活跃 sessions/ 优先于同 ID 的 archived_sessions/ 副本，避免归档 mtime 覆盖活跃会话
    active_ids = {s.session_id for s in out if not archived_map.get(s.path)}
    out = [
        s
        for s in out
        if not (archived_map.get(s.path) and s.session_id in active_ids)
    ]

    def _sort_key(s: SessionInfo):
        try:
            mt = s.path.stat().st_mtime
        except OSError:
            mt = 0.0
        return (0 if archived_map.get(s.path) else 1, s.updated_at or "", mt, s.path.name)

    out.sort(key=_sort_key, reverse=True)
    return out


def grep_raw_match(path: Path, needles: list[str]) -> bool:
    """grep 预筛：流式分块兼容 .jsonl 与 .jsonl.zst/.zstd，单文件损坏不拖垮整次搜索。"""
    needle_bytes = [n.encode("utf-8") for n in needles if n]
    if not needle_bytes:
        return False
    if path.suffix.lower() in _ZST_SUFFIXES and not has_zstd():
        return True
    try:
        return grep_zstd_chunks(path, needle_bytes, fold_ascii=True)
    except ZSTD_ERRORS:
        return False


def resolve_session(data_dir: Path, prefix: str) -> SessionInfo:
    return _core_resolve(find_sessions(data_dir), "codex", prefix)


def _output_text(output) -> str:
    if isinstance(output, str):
        return output
    if isinstance(output, list):
        parts: list[str] = []
        for b in output:
            if isinstance(b, dict) and isinstance(b.get("text"), str) and b["text"]:
                parts.append(b["text"])
            elif isinstance(b, str) and b:
                parts.append(b)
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
                events.append(
                    Event(
                        "meta",
                        f"（无法解析的行：{line[:80]}…）",
                        ref=SourceRef(line=line_no),
                    )
                )
                continue
            if not isinstance(d, dict):
                events.append(
                    Event(
                        "meta",
                        f"（非对象 JSON 行：{line[:80]}…）",
                        ref=SourceRef(line=line_no),
                    )
                )
                continue
            raw_ts = d.get("timestamp")
            ts = raw_ts if isinstance(raw_ts, str) else ""
            raw_p = d.get("payload")
            p = raw_p if isinstance(raw_p, dict) else {}
            pt = p.get("type", "") if isinstance(p.get("type"), str) else ""
            payload_id = str(p.get("id") or p.get("client_id") or "")
            ref = SourceRef(line=line_no, event_id=payload_id[:12])
            t = d.get("type") or "?"
            if t == "session_meta":
                events.append(
                    Event(
                        "meta",
                        f"session cwd={p.get('cwd', '')} provider={p.get('model_provider', '')}",
                        ref=ref,
                        ts=ts,
                    )
                )
            elif t == "event_msg":
                if pt == "user_message":
                    raw_m = p.get("message")
                    m = raw_m.strip() if isinstance(raw_m, str) else ""
                    if m:
                        if _is_injected_user_text(m):
                            events.append(
                                Event("meta", f"注入上下文(user)：{m[:120]}", ref=ref, ts=ts)
                            )
                        else:
                            _push_message("user", m, ref, ts)
                elif pt == "agent_message":
                    raw_m = p.get("message")
                    m = raw_m.strip() if isinstance(raw_m, str) else ""
                    if m:
                        _push_message("assistant", m, ref, ts)
                elif pt == "context_compacted":
                    events.append(
                        Event(
                            "meta",
                            "event_msg/context_compacted",
                            ref=ref,
                            ts=ts,
                            subtype="compaction_boundary",
                        )
                    )
                else:
                    events.append(
                        Event("meta", f"event_msg/{pt} {str(p)[:80]}", ref=ref, ts=ts)
                    )
            elif t == "response_item":
                if pt == "message":
                    role = p.get("role")
                    if role == "user":
                        blocks = _content_blocks(p.get("content"))
                        injected_blocks: list[str] = []
                        user_blocks: list[str] = []
                        for blk in blocks:
                            if _is_injected_user_text(blk):
                                injected_blocks.append(blk)
                            else:
                                user_blocks.append(blk)
                        if injected_blocks:
                            inj = "\n".join(injected_blocks)
                            events.append(
                                Event("meta", f"注入上下文(user)：{inj[:120]}", ref=ref, ts=ts)
                            )
                        if user_blocks:
                            _push_message("user", "\n".join(user_blocks), ref, ts)
                    elif role == "assistant":
                        text = _output_text(p.get("content")).strip()
                        if text:
                            _push_message("assistant", text, ref, ts)
                    elif role == "developer":
                        text = _output_text(p.get("content")).strip()
                        if text:
                            events.append(
                                Event(
                                    "meta",
                                    f"注入上下文(developer)：{text[:120]}",
                                    ref=ref,
                                    ts=ts,
                                )
                            )
                elif pt == "reasoning":
                    summary = p.get("summary")
                    if isinstance(summary, str):
                        s = summary.strip()
                    elif isinstance(summary, list):
                        s = " ".join(
                            x.get("text", "") if isinstance(x, dict) else str(x)
                            for x in summary
                            if x is not None
                        ).strip()
                    else:
                        s = ""
                    if s:
                        events.append(Event("thinking", s, ref=ref, ts=ts))
                elif pt in ("custom_tool_call", "function_call"):
                    inp = p.get("input", p.get("arguments", ""))
                    if isinstance(inp, (dict, list)):
                        inp = json.dumps(inp, ensure_ascii=False)
                    raw_name = p.get("name")
                    tool_name = raw_name if isinstance(raw_name, str) and raw_name else "?"
                    events.append(
                        Event("tool_call", tool=tool_name, args=str(inp or ""), ref=ref, ts=ts)
                    )
                elif pt in ("custom_tool_call_output", "function_call_output"):
                    text = _output_text(p.get("output"))
                    if text:
                        events.append(Event("tool_result", text, ref=ref, ts=ts))
                else:
                    events.append(
                        Event("meta", f"response_item/{pt} {str(p)[:80]}", ref=ref, ts=ts)
                    )
            elif t == "compacted":
                raw_msg = p.get("message")
                msg = raw_msg.strip() if isinstance(raw_msg, str) else ""
                if msg:
                    events.append(
                        Event(
                            "meta",
                            "压缩摘要：\n" + msg,
                            ref=ref,
                            ts=ts,
                            subtype="compaction",
                        )
                    )
                else:
                    rh = p.get("replacement_history")
                    has_encrypted = isinstance(rh, list) and any(
                        isinstance(item, dict)
                        and item.get("type") == "compaction"
                        and bool(item.get("encrypted_content"))
                        for item in rh
                    )
                    if has_encrypted:
                        events.append(
                            Event(
                                "meta",
                                "压缩节点（仅含服务端加密压缩内容，无明文摘要）",
                                ref=ref,
                                ts=ts,
                                subtype="compaction_encrypted",
                            )
                        )
                    else:
                        events.append(
                            Event(
                                "meta",
                                "compacted（无明文摘要）",
                                ref=ref,
                                ts=ts,
                                subtype="compaction_boundary",
                            )
                        )
            elif t == "turn_context":
                model = p.get("model") or p.get("model_provider") or ""
                events.append(
                    Event(
                        "meta",
                        f"turn_context model={model} cwd={p.get('cwd', '')}",
                        ref=ref,
                        ts=ts,
                    )
                )
            else:
                events.append(Event("meta", f"{t} {str(raw_p)[:80]}", ref=ref, ts=ts))
    return events
