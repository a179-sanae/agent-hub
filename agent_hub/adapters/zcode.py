"""zcode 适配器。

主数据源：~/.zcode/cli/db/db.sqlite（主会话 + 子代理会话）
  session / message / part 三表，part.type = text|reasoning|tool|compaction|...
  tool part: {tool, state:{status, input, output, title}}
兜底：~/.zcode/cli/rollout/model-io-sess_<sid>.jsonl（每行=一次模型调用）

会话 id 形如 sess_<uuid>；子代理会话 id 前缀 sess_subagent_agent_。
SQLite 事件使用完整 part id，model-io 兜底使用 line/msg 回源。
"""
from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from agent_hub.core.events import Event, SourceRef
from agent_hub.core.resolve import resolve_session as _core_resolve
from agent_hub.core.session import SessionInfo, mtime_iso
from agent_hub.core.sqlgrep import candidate_ids, open_sqlite_ro

_NOISE_RE = re.compile(
    r"<system-reminder>.*?</system-reminder>|<task-notification>.*?</task-notification>",
    re.DOTALL,
)
_TODOWRITE_NUDGE_RE = re.compile(
    r"^(?:The\s+)?TodoWrite tool hasn't been used recently\b",
    re.IGNORECASE,
)


def _db(data_dir: Path) -> Path | None:
    for cand in (data_dir / "db" / "db.sqlite", data_dir / "db.sqlite"):
        if cand.is_file():
            return cand
    return None


def _ms_to_iso(ms: object) -> str:
    if isinstance(ms, str):
        text = ms.strip()
        if "-" in text and ("T" in text or " " in text or len(text) == 10):
            return text
    try:
        return datetime.fromtimestamp(int(ms) / 1000, tz=timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
    except (TypeError, ValueError, OSError, OverflowError):
        return ""


def _ms_to_date(ms: object) -> str:
    return _ms_to_iso(ms)[:10]


def _safe_mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def find_sessions(data_dir: Path) -> list[SessionInfo]:
    db = _db(data_dir)
    if db is not None:
        try:
            con = open_sqlite_ro(db)
            try:
                tables = {
                    row[0]
                    for row in con.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
                if "session" not in tables:
                    return []
                columns = {
                    row[1] for row in con.execute("PRAGMA table_info(session)").fetchall()
                }
                updated_col = (
                    "time_updated" if "time_updated" in columns else "time_created"
                )
                rows = con.execute(
                    f"SELECT id, title, directory, time_created, {updated_col} "
                    f"FROM session ORDER BY {updated_col} DESC"
                ).fetchall()
            finally:
                con.close()
        except sqlite3.Error:
            return []
        out: list[SessionInfo] = []
        for sid, title, directory, created, updated in rows:
            sid_str = str(sid)
            out.append(
                SessionInfo(
                    session_id=sid_str,
                    path=db,
                    date=_ms_to_date(created),
                    updated_at=_ms_to_iso(updated or created),
                    title=(str(title) if title is not None else "").replace("\n", " ")[:80],
                    model=None,
                    cwd=str(directory) if directory else "",
                    is_subagent=sid_str.startswith("sess_subagent_agent_"),
                )
            )
        return out
    # 兜底：rollout model-io 文件
    d = data_dir / "rollout" if (data_dir / "rollout").is_dir() else data_dir
    out = []
    if d.is_dir():
        for p in sorted(d.glob("model-io-sess_*.jsonl"), key=_safe_mtime, reverse=True):
            if not p.is_file():
                continue
            sid = p.stem.removeprefix("model-io-")
            out.append(
                SessionInfo(
                    session_id=sid,
                    path=p,
                    is_subagent="subagent" in sid,
                    updated_at=mtime_iso(p),
                )
            )
    return out


def resolve_session(data_dir: Path, prefix: str) -> SessionInfo:
    return _core_resolve(find_sessions(data_dir), "zcode", prefix)


def grep_candidates(data_dir: Path, needles: list[str]) -> set[str] | None:
    """grep SQL 预筛；无主库或库异常时返回 None，由 hub 回退预筛/全量解析。"""
    db = _db(data_dir)
    if db is None:
        return None
    try:
        return candidate_ids(
            db,
            [("session_id", "part", ("data",)), ("session_id", "message", ("data",))],
            needles,
        )
    except sqlite3.Error:
        return None


def _iter_db(db: Path, session_id: str) -> list[Event]:
    try:
        con = open_sqlite_ro(db)
    except sqlite3.Error:
        return []
    try:
        tables = {
            row[0]
            for row in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        if "message" not in tables or "part" not in tables:
            return []
        part_cols = {row[1] for row in con.execute("PRAGMA table_info(part)").fetchall()}
        order_clause = (
            "ORDER BY m.time_created, p.sequence, p.time_created"
            if "sequence" in part_cols
            else "ORDER BY m.time_created, p.time_created"
        )
        rows = con.execute(
            "SELECT m.id, m.data, p.id, p.data, p.time_created FROM message m "
            "LEFT JOIN part p ON p.message_id = m.id AND p.session_id = m.session_id "
            f"WHERE m.session_id = ? {order_clause}",
            (session_id,),
        ).fetchall()
    except sqlite3.Error:
        return []
    finally:
        con.close()

    events: list[Event] = []
    summary_emitted_mids: set[str] = set()
    pending_summary: tuple[str, str, str] | None = None  # (mid, body, ts)

    def _flush_pending_summary(current_mid: str | None = None) -> None:
        nonlocal pending_summary
        if pending_summary is None:
            return
        pmid, body, pts = pending_summary
        if current_mid is not None and pmid == current_mid:
            return
        if pmid not in summary_emitted_mids and body:
            events.append(
                Event(
                    "meta",
                    "压缩摘要：\n" + body,
                    ref=SourceRef(event_id=pmid, part_id=f"{pmid}:summary"),
                    ts=pts,
                    subtype="compaction",
                )
            )
            summary_emitted_mids.add(pmid)
        pending_summary = None

    for mid, mdata, part_id, pdata, ptime in rows:
        mid_str = str(mid or "")
        _flush_pending_summary(mid_str)
        try:
            m = json.loads(mdata) if isinstance(mdata, str) and mdata else {}
        except json.JSONDecodeError:
            m = {}
        if not isinstance(m, dict):
            m = {}
        role = m.get("role")
        raw_mtime = m.get("time")
        if isinstance(raw_mtime, dict):
            raw_mtime = raw_mtime.get("created") or raw_mtime.get("updated")
        ts = _ms_to_date(ptime) if ptime else _ms_to_date(raw_mtime)
        raw_summary = m.get("summary")
        is_summary_msg = False
        summary_body = ""
        if raw_summary is True:
            is_summary_msg = True
        elif isinstance(raw_summary, dict):
            raw_body = raw_summary.get("body")
            if isinstance(raw_body, str) and raw_body.strip():
                is_summary_msg = True
                summary_body = raw_body.strip()
            else:
                raw_stitle = raw_summary.get("title")
                if isinstance(raw_stitle, str) and (
                    "compact" in raw_stitle.lower() or "summary" in raw_stitle.lower()
                ):
                    is_summary_msg = True
        if is_summary_msg and summary_body and pending_summary is None:
            pending_summary = (mid_str, summary_body, ts)
        ref = SourceRef(
            event_id=mid_str,
            part_id=str(part_id or ""),
        )
        if not isinstance(pdata, str) or not pdata:
            continue
        try:
            p = json.loads(pdata)
        except json.JSONDecodeError:
            continue
        if not isinstance(p, dict):
            continue
        pt = p.get("type")
        if pt == "text":
            raw_text = p.get("text")
            t = raw_text.strip() if isinstance(raw_text, str) else ""
            if t:
                if is_summary_msg:
                    events.append(
                        Event(
                            "meta",
                            "压缩摘要：\n" + t,
                            ref=ref,
                            ts=ts,
                            subtype="compaction",
                        )
                    )
                    summary_emitted_mids.add(mid_str)
                    continue
                if role == "user":
                    t = _NOISE_RE.sub("", t).strip()  # 去 task-notification / system-reminder 注入
                    if not t or _TODOWRITE_NUDGE_RE.match(t):
                        continue
                    kind = "user"
                elif role == "assistant":
                    kind = "assistant"
                else:
                    kind = "meta"
                events.append(Event(kind, t, ref=ref, ts=ts))
        elif pt == "reasoning":
            raw_text = p.get("text")
            if isinstance(raw_text, str) and raw_text.strip():
                events.append(Event("thinking", raw_text.strip(), ref=ref, ts=ts))
        elif pt == "compaction":
            raw_text = p.get("text")
            if isinstance(raw_text, str) and raw_text.strip():
                events.append(
                    Event(
                        "meta",
                        "压缩摘要：\n" + raw_text.strip(),
                        ref=ref,
                        ts=ts,
                        subtype="compaction",
                    )
                )
                summary_emitted_mids.add(mid_str)
            else:
                events.append(
                    Event(
                        "meta",
                        "compaction_boundary",
                        ref=ref,
                        ts=ts,
                        subtype="compaction_boundary",
                    )
                )
        elif pt == "tool":
            raw_st = p.get("state")
            st = raw_st if isinstance(raw_st, dict) else {}
            raw_name = p.get("tool")
            name = raw_name if isinstance(raw_name, str) and raw_name else "?"
            inp = st.get("input")
            status = str(st.get("status") or p.get("status") or "")
            error = str(st.get("error") or p.get("error") or "")
            events.append(
                Event(
                    "tool_call",
                    tool=name,
                    args=json.dumps(inp, ensure_ascii=False) if inp is not None else "",
                    ref=ref,
                    ts=ts,
                    status=status,
                    error=error,
                )
            )
            out = st.get("output")
            if status.lower() in ("error", "failed") or error:
                detail = error or (
                    out
                    if isinstance(out, str)
                    else json.dumps(out, ensure_ascii=False)
                    if out is not None
                    else ""
                )
                events.append(
                    Event(
                        "tool_result",
                        f"（工具失败 {status or '?'}）{detail}".strip(),
                        ref=ref,
                        ts=ts,
                        status=status,
                        error=error,
                    )
                )
            elif isinstance(out, str):
                if out.strip():
                    events.append(Event("tool_result", out.strip(), ref=ref, ts=ts))
            elif out is not None:
                rendered = json.dumps(out, ensure_ascii=False).strip()
                if rendered:
                    events.append(Event("tool_result", rendered, ref=ref, ts=ts))
    _flush_pending_summary(None)
    # 模型信息（取最后一条 assistant 消息）
    for _mid, mdata, _part_id, _pdata, _ptime in reversed(rows):
        try:
            m = json.loads(mdata) if isinstance(mdata, str) and mdata else {}
        except json.JSONDecodeError:
            m = {}
        if not isinstance(m, dict):
            continue
        if m.get("role") == "assistant" and (m.get("modelID") or m.get("providerID")):
            events.insert(
                0,
                Event(
                    "meta",
                    f"model: {m.get('providerID', '')}/{m.get('modelID', '')}".rstrip("/"),
                    ref=SourceRef(part_id="meta:model"),
                ),
            )
            break
    return events


def _iter_modelio(path: Path) -> list[Event]:
    """兜底：rollout model-io 日志（每行=一次模型调用）。"""
    events: list[Event] = []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if not lines:
        return events

    parsed_lines: list[tuple[int, dict]] = []
    parse_errors: list[Event] = []
    for line_no, raw_ln in enumerate(lines, 1):
        ln = raw_ln.strip()
        if not ln:
            continue
        try:
            d = json.loads(ln)
        except json.JSONDecodeError:
            parse_errors.append(
                Event(
                    "meta",
                    f"（无法解析的行：{ln[:80]}…）",
                    ref=SourceRef(line=line_no),
                )
            )
            continue
        if not isinstance(d, dict):
            parse_errors.append(
                Event(
                    "meta",
                    f"（非对象 JSON 行：{ln[:80]}…）",
                    ref=SourceRef(line=line_no),
                )
            )
            continue
        parsed_lines.append((line_no, d))

    if not parsed_lines:
        return parse_errors

    last_line_no, last = parsed_lines[-1]
    raw_completed = last.get("completedAt")
    ts = raw_completed[:10] if isinstance(raw_completed, str) else ""

    # 用户请求：扫全部有效行（早期上下文可能被裁剪），去重
    user_texts: dict[str, int] = {}
    for line_no, d in parsed_lines:
        req = d.get("request")
        msgs = req.get("messages") if isinstance(req, dict) else None
        if not isinstance(msgs, list):
            continue
        for m in msgs:
            if not isinstance(m, dict) or m.get("role") != "user":
                continue
            c = m.get("content")
            if isinstance(c, list):
                c = " ".join(
                    b["text"]
                    for b in c
                    if isinstance(b, dict) and isinstance(b.get("text"), str)
                )
            if not isinstance(c, str):
                continue
            clean = _NOISE_RE.sub("", c).strip()
            if clean and not _TODOWRITE_NUDGE_RE.match(clean) and clean not in user_texts:
                user_texts[clean] = line_no
    for i, (user_text, line_no) in enumerate(user_texts.items()):
        events.append(
            Event(
                "user",
                user_text,
                ref=SourceRef(line=line_no, message=f"user-{i}"),
                ts=ts,
            )
        )
    # 最后一次有效调用的上下文与输出
    last_req = last.get("request")
    msgs = last_req.get("messages") if isinstance(last_req, dict) else None
    for i, m in enumerate(msgs if isinstance(msgs, list) else []):
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        ref = SourceRef(line=last_line_no, message=str(i))
        c = m.get("content")
        if role == "assistant":
            if isinstance(c, list):
                for b in c:
                    if not isinstance(b, dict):
                        continue
                    bt = b.get("type")
                    raw_text = b.get("text")
                    if bt == "reasoning" and isinstance(raw_text, str) and raw_text:
                        events.append(Event("thinking", raw_text, ref=ref, ts=ts))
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
                    elif bt == "text" and isinstance(raw_text, str) and raw_text.strip():
                        events.append(Event("assistant", raw_text.strip(), ref=ref, ts=ts))
            elif isinstance(c, str) and c.strip():
                events.append(Event("assistant", c.strip(), ref=ref, ts=ts))
        elif role == "tool" and isinstance(c, str) and c.strip():
            events.append(Event("tool_result", c.strip(), ref=ref, ts=ts))

    raw_resp = last.get("response")
    resp = raw_resp if isinstance(raw_resp, dict) else {}
    ref = SourceRef(line=last_line_no, message="response")
    reasoning_text = resp.get("reasoningText")
    if isinstance(reasoning_text, str) and reasoning_text.strip():
        events.append(Event("thinking", reasoning_text.strip(), ref=ref, ts=ts))
    tool_calls = resp.get("toolCalls")
    for tc in tool_calls if isinstance(tool_calls, list) else []:
        if not isinstance(tc, dict):
            continue
        raw_name = tc.get("name")
        tool_name = raw_name if isinstance(raw_name, str) and raw_name else "?"
        events.append(
            Event(
                "tool_call",
                tool=tool_name,
                args=json.dumps(tc.get("input", {}), ensure_ascii=False),
                ref=ref,
                ts=ts,
            )
        )
    resp_text = resp.get("text")
    if isinstance(resp_text, str) and resp_text.strip():
        events.append(Event("assistant", resp_text.strip(), ref=ref, ts=ts))

    raw_model = last.get("model")
    model = raw_model.get("modelId") if isinstance(raw_model, dict) else None
    if isinstance(model, str) and model:
        events.insert(
            0,
            Event(
                "meta",
                f"model: {model}",
                ref=SourceRef(line=last_line_no, message="model"),
            ),
        )
    events.extend(parse_errors)
    return events


def iter_events(path: Path, session_id: str | None = None) -> list[Event]:
    if path.suffix == ".sqlite" or path.name == "db.sqlite":
        if not session_id:
            raise ValueError("zcode: SQLite 源需要 session_id")
        return _iter_db(path, session_id)
    return _iter_modelio(path)
