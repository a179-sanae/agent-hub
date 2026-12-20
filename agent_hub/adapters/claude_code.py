"""claude_code 适配器。

源：~/.claude/projects/<cwd-slug>/<uuid>.jsonl
    子代理：<cwd-slug>/<父 uuid>/subagents/agent-<id>.jsonl（session_id 取文件名，is_subagent）
行类型：
  user        message.content 块：text / tool_result → user / tool_result
  assistant   message.content 块：thinking / tool_use / text → thinking / tool_call / assistant
              message.model → 模型名；entry.cwd → 工作目录
  attachment / queue-operation / file-history-* / last-prompt → meta 简述
"""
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
        if not date and d.get("timestamp"):
            date = d["timestamp"][:10]
        if not cwd and d.get("cwd"):
            cwd = d["cwd"]
        t = d.get("type")
        if t == "user" and not title:
            content = d.get("message", {}).get("content")
            if isinstance(content, str):
                if content.strip():
                    title = content.strip().replace("\n", " ")[:80]
            else:
                for b in content or []:
                    if isinstance(b, dict) and b.get("type") == "text" and b.get("text", "").strip():
                        title = b["text"].strip().replace("\n", " ")[:80]
                        break
        if t == "assistant" and not model:
            m = d.get("message", {}).get("model")
            if m:
                model = m
        if title and model:
            break
    return date, title, model, cwd


def find_sessions(data_dir: Path) -> list[SessionInfo]:
    out: list[SessionInfo] = []
    if not data_dir.is_dir():
        return out
    # 子代理（Task/Agent 工具）落在 <cwd-slug>/<父 uuid>/subagents/agent-<id>.jsonl
    for p, is_sub in [
        *((p, False) for p in data_dir.glob("*/*.jsonl")),
        *((p, True) for p in data_dir.glob("*/*/subagents/*.jsonl")),
    ]:
        sid = p.stem
        date, title, model, cwd = _scan_head(p)
        out.append(SessionInfo(
            session_id=sid,
            path=p,
            date=date,
            title=title,
            model=model or None,
            cwd=cwd,
            updated_at=mtime_iso(p),
            is_subagent=is_sub,
        ))
    out.sort(key=lambda s: s.path.stat().st_mtime, reverse=True)
    return out


def resolve_session(data_dir: Path, prefix: str) -> SessionInfo:
    return _core_resolve(find_sessions(data_dir), "claude_code", prefix)


def _text_of(content) -> str:
    if isinstance(content, str):
        return content
    parts = []
    if isinstance(content, list):
        for b in content:
            if isinstance(b, dict) and b.get("type") == "text" and b.get("text"):
                parts.append(b["text"])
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
                events.append(Event(
                    "meta",
                    f"（无法解析的行：{line[:80]}…）",
                    ref=SourceRef(line=line_no),
                ))
                continue
            t = d.get("type", "?")
            event_id = str(d.get("uuid") or "")
            ref = SourceRef(line=line_no, event_id=event_id[:12])
            ts = d.get("timestamp", "")
            if t == "user":
                content = d.get("message", {}).get("content")
                if isinstance(content, str):
                    text = content.strip()
                    if text:
                        events.append(Event("user", text, ref=ref, ts=ts))
                else:
                    for b in content or []:
                        if isinstance(b, dict):
                            if b.get("type") == "text" and b.get("text", "").strip():
                                events.append(Event("user", b["text"].strip(), ref=ref, ts=ts))
                            elif b.get("type") == "tool_result":
                                c = b.get("content")
                                text = _text_of(c) if isinstance(c, (str, list)) else str(c or "")
                                if text:
                                    events.append(Event("tool_result", text, ref=ref, ts=ts))
            elif t == "assistant":
                content = d.get("message", {}).get("content")
                if isinstance(content, str):
                    text = content.strip()
                    if text:
                        events.append(Event("assistant", text, ref=ref, ts=ts))
                else:
                    for b in content or []:
                        if not isinstance(b, dict):
                            continue
                        bt = b.get("type")
                        if bt == "thinking" and b.get("thinking"):
                            events.append(Event("thinking", b["thinking"], ref=ref, ts=ts))
                        elif bt == "tool_use":
                            events.append(Event(
                                "tool_call", tool=b.get("name", "?"),
                                args=json.dumps(b.get("input", {}), ensure_ascii=False), ref=ref, ts=ts))
                        elif bt == "text" and b.get("text", "").strip():
                            events.append(Event("assistant", b["text"].strip(), ref=ref, ts=ts))
            else:
                brief = {k: d[k] for k in ("operation", "customType", "attachment") if k in d}
                events.append(Event("meta", f"{t} {str(brief)[:100]}", ref=ref, ts=ts))
    return events
