"""claude_code 适配器。

源：~/.claude/projects/<cwd-slug>/<uuid>.jsonl
    子代理：<cwd-slug>/<父 uuid>/subagents/agent-<id>.jsonl（session_id 取文件名，is_subagent）
行类型：
  user        message.content 块：text / tool_result → user / tool_result
  assistant   message.content 块：thinking / tool_use / text → thinking / tool_call / assistant
              message.model → 模型名；entry.cwd → 工作目录
  attachment / queue-operation / file-history-* / last-prompt → meta 简述
"""
from __future__ import annotations

import json
from pathlib import Path

from agent_hub.core.events import Event, SourceRef
from agent_hub.core.resolve import resolve_session as _core_resolve
from agent_hub.core.session import SessionInfo, mtime_iso


def _scan_head(p: Path, limit: int = 262144) -> tuple[str, str, str, str]:
    date, title, model, cwd = "", "", "", ""
    try:
        with open(p, encoding="utf-8", errors="replace") as f:
            head = f.read(limit)
    except OSError:
        return date, title, model, cwd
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
        if not date and isinstance(raw_ts, str) and raw_ts:
            date = raw_ts[:10]
        raw_cwd = d.get("cwd")
        if not cwd and isinstance(raw_cwd, str) and raw_cwd:
            cwd = raw_cwd
        t = d.get("type")
        msg = d.get("message")
        msg_dict = msg if isinstance(msg, dict) else {}
        if t == "user" and not title and not d.get("isCompactSummary"):
            content = msg_dict.get("content")
            if isinstance(content, str):
                if content.strip():
                    title = content.strip().replace("\n", " ")[:80]
            elif isinstance(content, list):
                for b in content:
                    if (
                        isinstance(b, dict)
                        and b.get("type") == "text"
                        and isinstance(b.get("text"), str)
                        and b["text"].strip()
                    ):
                        title = b["text"].strip().replace("\n", " ")[:80]
                        break
        if t == "assistant" and not model:
            m = msg_dict.get("model")
            if isinstance(m, str) and m:
                model = m
        if title and model:
            break
    return date, title, model, cwd


def _safe_mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def find_sessions(data_dir: Path) -> list[SessionInfo]:
    out: list[SessionInfo] = []
    if not data_dir.is_dir():
        return out
    # 子代理（Task/Agent 工具）落在 <cwd-slug>/<父 uuid>/subagents/agent-<id>.jsonl
    for p, is_sub in [
        *((p, False) for p in data_dir.glob("*/*.jsonl")),
        *((p, True) for p in data_dir.glob("*/*/subagents/*.jsonl")),
    ]:
        if not p.is_file():
            continue
        sid = p.stem
        date, title, model, cwd = _scan_head(p)
        out.append(
            SessionInfo(
                session_id=sid,
                path=p,
                date=date,
                title=title,
                model=model or None,
                cwd=cwd,
                updated_at=mtime_iso(p),
                is_subagent=is_sub,
            )
        )
    out.sort(key=lambda s: _safe_mtime(s.path), reverse=True)
    return out


def resolve_session(data_dir: Path, prefix: str) -> SessionInfo:
    return _core_resolve(find_sessions(data_dir), "claude_code", prefix)


def _text_of(content) -> str:
    if isinstance(content, str):
        return content
    parts: list[str] = []
    if isinstance(content, list):
        for b in content:
            if isinstance(b, dict) and b.get("type") == "text":
                raw = b.get("text")
                if isinstance(raw, str) and raw:
                    parts.append(raw)
    return "\n".join(parts).strip()


def iter_events(path: Path, session_id: str | None = None) -> list[Event]:
    events: list[Event] = []
    with open(path, encoding="utf-8", errors="replace") as f:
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
            t = d.get("type") or "?"
            event_id = str(d.get("uuid") or "")
            ref = SourceRef(line=line_no, event_id=event_id[:12])
            raw_ts = d.get("timestamp")
            ts = raw_ts if isinstance(raw_ts, str) else ""
            msg = d.get("message")
            msg_dict = msg if isinstance(msg, dict) else {}
            if t == "user" and bool(d.get("isCompactSummary")):
                text = _text_of(msg_dict.get("content"))
                if text:
                    events.append(
                        Event(
                            "meta",
                            "压缩摘要：\n" + text,
                            ref=ref,
                            ts=ts,
                            subtype="compaction",
                        )
                    )
                else:
                    events.append(
                        Event(
                            "meta",
                            "compact_summary（无正文）",
                            ref=ref,
                            ts=ts,
                            subtype="compaction_boundary",
                        )
                    )
            elif t == "user":
                content = msg_dict.get("content")
                if isinstance(content, str):
                    text = content.strip()
                    if text:
                        events.append(Event("user", text, ref=ref, ts=ts))
                elif isinstance(content, list):
                    for b in content:
                        if not isinstance(b, dict):
                            continue
                        bt = b.get("type")
                        if bt == "text":
                            raw_text = b.get("text")
                            if isinstance(raw_text, str) and raw_text.strip():
                                events.append(Event("user", raw_text.strip(), ref=ref, ts=ts))
                        elif bt == "tool_result":
                            c = b.get("content")
                            text = _text_of(c) if isinstance(c, (str, list)) else str(c or "")
                            is_err = bool(b.get("is_error"))
                            if text or is_err:
                                events.append(
                                    Event(
                                        "tool_result",
                                        text or "（工具失败）",
                                        ref=ref,
                                        ts=ts,
                                        status="error" if is_err else "",
                                        error=(text or "tool_result is_error") if is_err else "",
                                    )
                                )
            elif t == "assistant":
                content = msg_dict.get("content")
                if isinstance(content, str):
                    text = content.strip()
                    if text:
                        events.append(Event("assistant", text, ref=ref, ts=ts))
                elif isinstance(content, list):
                    for b in content:
                        if not isinstance(b, dict):
                            continue
                        bt = b.get("type")
                        if bt == "thinking":
                            thinking = b.get("thinking")
                            if isinstance(thinking, str) and thinking:
                                events.append(Event("thinking", thinking, ref=ref, ts=ts))
                        elif bt == "tool_use":
                            raw_name = b.get("name")
                            tool_name = raw_name if isinstance(raw_name, str) and raw_name else "?"
                            events.append(
                                Event(
                                    "tool_call",
                                    tool=tool_name,
                                    args=json.dumps(b.get("input", {}), ensure_ascii=False),
                                    ref=ref,
                                    ts=ts,
                                )
                            )
                        elif bt == "text":
                            raw_text = b.get("text")
                            if isinstance(raw_text, str) and raw_text.strip():
                                events.append(Event("assistant", raw_text.strip(), ref=ref, ts=ts))
            elif t == "system" and d.get("subtype") == "compact_boundary":
                raw_content = d.get("content")
                note = (
                    raw_content.strip()
                    if isinstance(raw_content, str) and raw_content.strip()
                    else "Conversation compacted"
                )
                events.append(
                    Event(
                        "meta",
                        f"compact_boundary: {note}",
                        ref=ref,
                        ts=ts,
                        subtype="compaction_boundary",
                    )
                )
            elif t == "system" and d.get("subtype") == "away_summary":
                raw_content = d.get("content")
                note = raw_content.strip() if isinstance(raw_content, str) else ""
                events.append(
                    Event(
                        "meta",
                        f"away_summary: {note}" if note else "system away_summary",
                        ref=ref,
                        ts=ts,
                    )
                )
            elif t == "summary" and isinstance(d.get("summary"), str) and d["summary"].strip():
                events.append(
                    Event("meta", f"会话摘要：{d['summary'].strip()}", ref=ref, ts=ts)
                )
            else:
                brief = {k: d[k] for k in ("operation", "customType", "attachment") if k in d}
                events.append(Event("meta", f"{t} {str(brief)[:100]}", ref=ref, ts=ts))
    return events
