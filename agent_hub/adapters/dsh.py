"""dsh 适配器（DeepSeek Harness 会话读取）。

源：~/.dsh/sessions/<cwd-slug>/<session-id>/session.v4.jsonl.zstd（或 v3/无压缩 jsonl）
结构：
  session         首行：id, createdAt, cwd, delegationDepth, agentPreset
  session/title   会话标题
  request/header  模型信息（config.model）
  request/context 模型与上下文信息
  user/message    用户输入（需提纯去除 <system-reminder> / runtime-context 等注入）
  assistant/message 模型回复：thinking / text / tool-call
  tool/call       工具调用（name, arguments）
  tool/result     工具返回证据（message.content）
"""
from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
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

FILE_CANDIDATES = (
    "session.v4.jsonl.zstd",
    "session.v3.jsonl.zstd",
    "session.jsonl.zstd",
    "session.v4.jsonl",
    "session.v3.jsonl",
    "session.jsonl",
)

SYSTEM_PREFIXES = (
    "<system-reminder>",
    "<project_instructions>",
    "<environment_context>",
    "Current runtime context",
    "Time sampled while",
    "[MNEMON]",
    "MNEMON RUNTIME MEMORY",
)


def _extract_user_text(raw_text: str) -> tuple[str, bool]:
    """提取真实用户输入。返回 (清洗后的文本, 是否为纯系统注入)。"""
    trimmed = raw_text.strip()
    if "<USER_REQUEST>" in trimmed:
        matches = re.findall(r"<USER_REQUEST>(.*?)</USER_REQUEST>", trimmed, re.DOTALL)
        if matches:
            return matches[-1].strip(), False
    if any(trimmed.startswith(p) for p in SYSTEM_PREFIXES):
        return trimmed, True
    return trimmed, False


def _scan_head(p: Path, max_lines: int = 50) -> tuple[str, str, str, str, str, bool]:
    sid = p.parent.name
    date = ""
    title = ""
    model = ""
    cwd = ""
    is_subagent = False
    try:
        with _open_session_text(p) as f:
            for _ in range(max_lines):
                line = f.readline()
                if not line:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                t = d.get("type")
                if t == "session":
                    sid = d.get("id") or sid
                    ca = d.get("createdAt")
                    if ca:
                        date = datetime.fromtimestamp(ca / 1000.0, timezone.utc).strftime("%Y-%m-%d")
                    cwd = d.get("cwd") or cwd
                    is_subagent = d.get("delegationDepth", 0) > 0
                elif t == "session/title" and not title:
                    title = d.get("data", {}).get("title", "")
                elif t in ("request/header", "request/context") and not model:
                    data = d.get("data", {})
                    model = data.get("model") or data.get("header", {}).get("config", {}).get("model") or ""
                elif t == "user/message" and not title:
                    content = d.get("data", {}).get("content", [])
                    if isinstance(content, list):
                        txt = "".join(c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text")
                    else:
                        txt = str(content)
                    cleaned, is_sys = _extract_user_text(txt)
                    if not is_sys and cleaned:
                        title = cleaned.replace("\n", " ")[:80]
                if title and model and cwd and date:
                    break
    except Exception:
        pass
    return sid, date, title, model, cwd, is_subagent


def _build_session_info(chosen_file: Path) -> SessionInfo:
    sid, date, title, model, cwd, is_sub = _scan_head(chosen_file)
    return SessionInfo(
        session_id=sid,
        path=chosen_file,
        date=date,
        title=title,
        model=model or None,
        cwd=cwd,
        updated_at=mtime_iso(chosen_file),
        is_subagent=is_sub,
    )


def find_sessions(data_dir: Path) -> list[SessionInfo]:
    if not data_dir.is_dir():
        return []

    files: list[Path] = []
    # DSH 目录结构为 data_dir / <cwd-slug> / <session-id> / session.*
    for ws_dir in data_dir.iterdir():
        if not ws_dir.is_dir():
            continue
        for sess_dir in ws_dir.iterdir():
            if not sess_dir.is_dir():
                continue
            for fname in FILE_CANDIDATES:
                target = sess_dir / fname
                if target.is_file():
                    files.append(target)
                    break

    if len(files) > 16:
        with ThreadPoolExecutor(max_workers=8) as pool:
            out = list(pool.map(_build_session_info, files))
    else:
        out = [_build_session_info(f) for f in files]

    out.sort(key=lambda s: s.path.stat().st_mtime, reverse=True)
    return out


def resolve_session(data_dir: Path, prefix: str) -> SessionInfo:
    return _core_resolve(find_sessions(data_dir), "dsh", prefix)


def grep_raw_match(path: Path, needles: list[str]) -> bool:
    """grep 预筛：解压后的原始字节（ASCII 小写化）含任一 needle。

    rg -z 在 Windows 上与 zstd 管道配合会失败，所以在进程内解压；
    只做字节查找，比 iter_events 完整解析快约 2.5 倍。
    """
    if path.suffix.lower() in _ZST_SUFFIXES:
        if not has_zstd():
            return True
        raw = read_zstd_bytes(path)
    else:
        raw = path.read_bytes()
    raw = raw.lower()
    return any(needle.encode("utf-8") in raw for needle in needles)


def iter_events(path: Path, session_id: str | None = None) -> list[Event]:
    events: list[Event] = []
    with _open_session_text(path) as f:
        for line_no, raw_line in enumerate(f, 1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except Exception:
                events.append(
                    Event(
                        "meta",
                        f"（无法解析的行：{line[:80]}…）",
                        ref=SourceRef(line=line_no),
                    )
                )
                continue

            t = d.get("type", "?")
            seq = d.get("seq")
            ref = SourceRef(line=line_no, step=str(seq) if seq is not None else "")
            raw_time = d.get("time") or d.get("createdAt")
            ts = ""
            if raw_time:
                try:
                    ts = datetime.fromtimestamp(raw_time / 1000.0, timezone.utc).isoformat()
                except Exception:
                    pass

            if t == "session":
                events.append(Event("meta", f"session started id={d.get('id')} cwd={d.get('cwd')}", ref=ref, ts=ts))
            elif t == "session/title":
                title_val = d.get("data", {}).get("title", "")
                events.append(Event("meta", f"title: {title_val}", ref=ref, ts=ts))
            elif t == "user/message":
                data = d.get("data", {})
                content = data.get("content", [])
                if isinstance(content, list):
                    txt = "".join(c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text")
                else:
                    txt = str(content)
                cleaned, is_sys = _extract_user_text(txt)
                if is_sys:
                    events.append(Event("meta", f"system context / reminder ({len(txt)} chars)", ref=ref, ts=ts))
                elif cleaned:
                    events.append(Event("user", cleaned, ref=ref, ts=ts))
            elif t == "assistant/message":
                data = d.get("data", {})
                msg = data.get("message", {})
                content = msg.get("content", [])
                if isinstance(content, str):
                    text = content.strip()
                    if text:
                        events.append(Event("assistant", text, ref=ref, ts=ts))
                elif isinstance(content, list):
                    for b in content:
                        if not isinstance(b, dict):
                            continue
                        bt = b.get("type")
                        if bt == "reasoning" and b.get("text"):
                            events.append(Event("thinking", b["text"], ref=ref, ts=ts))
                        elif bt == "text" and b.get("text", "").strip():
                            events.append(Event("assistant", b["text"].strip(), ref=ref, ts=ts))
                        elif bt in ("tool-call", "tool_use"):
                            tool_name = b.get("name", "?")
                            args = b.get("arguments") or b.get("input") or {}
                            args_str = json.dumps(args, ensure_ascii=False) if isinstance(args, (dict, list)) else str(args)
                            events.append(Event("tool_call", tool=tool_name, args=args_str, ref=ref, ts=ts))
            elif t == "tool/call":
                data = d.get("data", {})
                tool_name = data.get("name", "?")
                args = data.get("arguments", "")
                args_str = json.dumps(args, ensure_ascii=False) if isinstance(args, (dict, list)) else str(args)
                events.append(Event("tool_call", tool=tool_name, args=args_str, ref=ref, ts=ts))
            elif t == "tool/result":
                data = d.get("data", {})
                msg = data.get("message", {})
                content = msg.get("content", [])
                if isinstance(content, list):
                    parts = []
                    for c in content:
                        if isinstance(c, dict) and c.get("type") == "text":
                            parts.append(c.get("text", ""))
                        elif isinstance(c, str):
                            parts.append(c)
                    res_text = "\n".join(parts).strip()
                elif isinstance(content, str):
                    res_text = content.strip()
                else:
                    res_text = str(content or "")
                events.append(Event("tool_result", text=res_text, ref=ref, ts=ts))
            else:
                # 其它控制/状态事件作为简短 meta 保留行号引用
                events.append(Event("meta", f"{t}", ref=ref, ts=ts))

    return events
