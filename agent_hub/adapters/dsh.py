"""dsh 适配器（DeepSeek Harness 会话读取）。

源：~/.dsh/sessions/<cwd-slug>/<session-id>/session.v4.jsonl.zstd（或 v3/无压缩 jsonl）
结构：
  session         首行：id, createdAt, cwd, delegationDepth, agentPreset
  session/title   会话标题
  request/header  模型信息（config.model）
  request/context 模型与上下文信息
  user/message    用户输入（需提纯去除 <system-reminder> / runtime-context 等注入）
  assistant/message 模型回复：thinking / text / tool-call
  tool/call       工具调用（name, arguments；与相邻 assistant/message 内嵌 tool-call 去重）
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
)
from agent_hub.core.zstd_util import (
    ZSTD_ERRORS,
    grep_zstd_chunks,
    has_zstd,
)
from agent_hub.core.zstd_util import (
    open_text_maybe_zstd as _open_session_text,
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


def _format_ts(raw_time: object) -> str:
    if isinstance(raw_time, str):
        return raw_time.strip()
    if isinstance(raw_time, (int, float)) and not isinstance(raw_time, bool) and raw_time:
        try:
            return datetime.fromtimestamp(raw_time / 1000.0, timezone.utc).isoformat()
        except (OSError, OverflowError, ValueError):
            return ""
    return ""


def _canonical_args(args_str: str) -> str:
    stripped = args_str.strip()
    if not stripped:
        return ""
    try:
        parsed = json.loads(stripped)
        return json.dumps(parsed, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    except (json.JSONDecodeError, TypeError):
        return stripped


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
                except json.JSONDecodeError:
                    continue
                if not isinstance(d, dict):
                    continue
                t = d.get("type")
                if t == "session":
                    if isinstance(d.get("id"), str) and d["id"]:
                        sid = d["id"]
                    ts_iso = _format_ts(d.get("createdAt"))
                    if ts_iso:
                        date = ts_iso[:10]
                    if isinstance(d.get("cwd"), str) and d["cwd"]:
                        cwd = d["cwd"]
                    depth = d.get("delegationDepth", 0)
                    if isinstance(depth, (int, float)) and not isinstance(depth, bool):
                        is_subagent = depth > 0
                elif t == "session/title" and not title:
                    data = d.get("data")
                    if isinstance(data, dict) and isinstance(data.get("title"), str):
                        title = data["title"]
                elif t in ("request/header", "request/context") and not model:
                    data = d.get("data")
                    if isinstance(data, dict):
                        header = data.get("header")
                        cfg = header.get("config") if isinstance(header, dict) else None
                        raw_model = data.get("model") or (
                            cfg.get("model") if isinstance(cfg, dict) else ""
                        )
                        if isinstance(raw_model, str) and raw_model:
                            model = raw_model
                elif t == "user/message" and not title:
                    data = d.get("data")
                    content = data.get("content", []) if isinstance(data, dict) else []
                    if isinstance(content, list):
                        txt = "".join(
                            c["text"]
                            for c in content
                            if isinstance(c, dict)
                            and c.get("type") == "text"
                            and isinstance(c.get("text"), str)
                        )
                    elif isinstance(content, str):
                        txt = content
                    else:
                        txt = ""
                    cleaned, is_sys = _extract_user_text(txt)
                    if not is_sys and cleaned:
                        title = cleaned.replace("\n", " ")[:80]
                if title and model and cwd and date:
                    break
    except (*ZSTD_ERRORS, ValueError):
        return sid, date, title, model, cwd, is_subagent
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


def _safe_mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def find_sessions(data_dir: Path) -> list[SessionInfo]:
    if not data_dir.is_dir():
        return []

    files: list[Path] = []
    # DSH 目录结构为 data_dir / <cwd-slug> / <session-id> / session.*
    try:
        ws_dirs = list(data_dir.iterdir())
    except OSError:
        return []
    for ws_dir in ws_dirs:
        if not ws_dir.is_dir():
            continue
        try:
            sess_dirs = list(ws_dir.iterdir())
        except OSError:
            continue
        for sess_dir in sess_dirs:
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

    out.sort(key=lambda s: _safe_mtime(s.path), reverse=True)
    return out


def resolve_session(data_dir: Path, prefix: str) -> SessionInfo:
    return _core_resolve(find_sessions(data_dir), "dsh", prefix)


def grep_raw_match(path: Path, needles: list[str]) -> bool:
    """grep 预筛：流式分块解压并查找任一 needle，单文件损坏不拖垮整次搜索。"""
    needle_bytes = [n.encode("utf-8") for n in needles if n]
    if not needle_bytes:
        return False
    if path.suffix.lower() in _ZST_SUFFIXES and not has_zstd():
        return True
    try:
        return grep_zstd_chunks(path, needle_bytes, fold_ascii=True)
    except ZSTD_ERRORS:
        return False


def iter_events(path: Path, session_id: str | None = None) -> list[Event]:
    events: list[Event] = []
    pending_embedded_calls: list[tuple[str, str]] = []
    with _open_session_text(path) as f:
        for line_no, raw_line in enumerate(f, 1):
            line = raw_line.strip()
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
            seq = d.get("seq")
            ref = SourceRef(line=line_no, step=str(seq) if seq is not None else "")
            ts = _format_ts(d.get("time") or d.get("createdAt"))

            if t == "session":
                events.append(
                    Event(
                        "meta",
                        f"session started id={d.get('id')} cwd={d.get('cwd')}",
                        ref=ref,
                        ts=ts,
                    )
                )
            elif t == "session/title":
                data = d.get("data")
                title_val = data.get("title", "") if isinstance(data, dict) else ""
                events.append(Event("meta", f"title: {title_val}", ref=ref, ts=ts))
            elif t == "user/message":
                pending_embedded_calls.clear()
                data = d.get("data")
                content = data.get("content", []) if isinstance(data, dict) else []
                if isinstance(content, list):
                    txt = "".join(
                        c["text"]
                        for c in content
                        if isinstance(c, dict)
                        and c.get("type") == "text"
                        and isinstance(c.get("text"), str)
                    )
                elif isinstance(content, str):
                    txt = content
                else:
                    txt = ""
                cleaned, is_sys = _extract_user_text(txt)
                if is_sys:
                    events.append(
                        Event(
                            "meta",
                            f"system context / reminder ({len(txt)} chars)",
                            ref=ref,
                            ts=ts,
                        )
                    )
                elif cleaned:
                    events.append(Event("user", cleaned, ref=ref, ts=ts))
            elif t == "assistant/message":
                pending_embedded_calls.clear()
                data = d.get("data")
                msg = data.get("message") if isinstance(data, dict) else None
                content = msg.get("content", []) if isinstance(msg, dict) else []
                if isinstance(content, str):
                    text = content.strip()
                    if text:
                        events.append(Event("assistant", text, ref=ref, ts=ts))
                elif isinstance(content, list):
                    for b in content:
                        if not isinstance(b, dict):
                            continue
                        bt = b.get("type")
                        raw_text = b.get("text")
                        if bt == "reasoning" and isinstance(raw_text, str) and raw_text:
                            events.append(Event("thinking", raw_text, ref=ref, ts=ts))
                        elif bt == "text" and isinstance(raw_text, str) and raw_text.strip():
                            events.append(Event("assistant", raw_text.strip(), ref=ref, ts=ts))
                        elif bt in ("tool-call", "tool_use"):
                            raw_name = b.get("name")
                            tool_name = raw_name if isinstance(raw_name, str) and raw_name else "?"
                            args = b.get("arguments")
                            if args is None:
                                args = b.get("input")
                            if args is None:
                                args = {}
                            args_str = (
                                json.dumps(args, ensure_ascii=False)
                                if isinstance(args, (dict, list))
                                else str(args)
                            )
                            events.append(
                                Event("tool_call", tool=tool_name, args=args_str, ref=ref, ts=ts)
                            )
                            pending_embedded_calls.append(
                                (tool_name, _canonical_args(args_str))
                            )
            elif t == "tool/call":
                data = d.get("data")
                raw_name = data.get("name") if isinstance(data, dict) else None
                tool_name = raw_name if isinstance(raw_name, str) and raw_name else "?"
                args = data.get("arguments", "") if isinstance(data, dict) else ""
                args_str = (
                    json.dumps(args, ensure_ascii=False)
                    if isinstance(args, (dict, list))
                    else str(args or "")
                )
                sig = (tool_name, _canonical_args(args_str))
                if sig in pending_embedded_calls:
                    pending_embedded_calls.remove(sig)
                    continue
                events.append(Event("tool_call", tool=tool_name, args=args_str, ref=ref, ts=ts))
            elif t == "tool/result":
                data = d.get("data")
                msg = data.get("message") if isinstance(data, dict) else None
                content = msg.get("content", []) if isinstance(msg, dict) else []
                if isinstance(content, list):
                    parts: list[str] = []
                    for c in content:
                        if isinstance(c, dict) and c.get("type") == "text":
                            val = c.get("text")
                            if isinstance(val, str):
                                parts.append(val)
                        elif isinstance(c, str):
                            parts.append(c)
                    res_text = "\n".join(parts).strip()
                elif isinstance(content, str):
                    res_text = content.strip()
                else:
                    res_text = str(content or "")
                events.append(Event("tool_result", text=res_text, ref=ref, ts=ts))
            elif t == "compaction/summary":
                data = d.get("data")
                raw_summary = data.get("summary") if isinstance(data, dict) else None
                if isinstance(raw_summary, str):
                    summary_text = raw_summary.strip()
                elif isinstance(raw_summary, list):
                    parts = []
                    for item in raw_summary:
                        if isinstance(item, dict) and isinstance(item.get("text"), str):
                            parts.append(item["text"])
                        elif isinstance(item, str):
                            parts.append(item)
                    summary_text = "\n".join(parts).strip()
                else:
                    summary_text = ""
                if summary_text:
                    events.append(
                        Event(
                            "meta",
                            "压缩摘要：\n" + summary_text,
                            ref=ref,
                            ts=ts,
                            subtype="compaction",
                        )
                    )
                else:
                    events.append(
                        Event(
                            "meta",
                            "compaction/summary（无正文）",
                            ref=ref,
                            ts=ts,
                            subtype="compaction_boundary",
                        )
                    )
            elif t in ("compaction/start", "compaction/end"):
                events.append(
                    Event("meta", f"{t}", ref=ref, ts=ts, subtype="compaction_boundary")
                )
            else:
                # 其它控制/状态事件作为简短 meta 保留行号引用
                events.append(Event("meta", f"{t}", ref=ref, ts=ts))

    return events
