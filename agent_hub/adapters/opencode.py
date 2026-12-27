"""opencode 适配器。

源：~/.local/share/opencode/opencode.db（SQLite）
表：
  session  {id, slug, directory, title, time_created, ...}
  message  {id, session_id, time_created, data: {role, model: {providerID, modelID}}}
  part     {id, message_id, session_id, time_created, data: {type: text|reasoning|tool|...}}
           text → text；reasoning → text；tool → {tool, state: {input, output}}
读取只走 sqlite3（只读模式），不写库。
事件使用完整 part id 精确回源。
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from agent_hub.core.events import Event, SourceRef
from agent_hub.core.resolve import resolve_session as _core_resolve
from agent_hub.core.session import SessionInfo
from agent_hub.core.sqlgrep import candidate_ids, open_sqlite_ro

DB_NAME = "opencode.db"


def _db(data_dir: Path) -> Path:
    return data_dir / DB_NAME


def _to_int_ms(value: object) -> int:
    if isinstance(value, bool) or value is None:
        return 0
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            return 0
    return 0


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


def find_sessions(data_dir: Path, limit: int | None = None) -> list[SessionInfo]:
    db = _db(data_dir)
    if not db.is_file():
        return []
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
        if "session" not in tables:
            return []
        has_parts = "part" in tables and "message" in tables
        first_user_sql = (
            "("
            "SELECT p.data FROM part p JOIN message m ON p.message_id = m.id "
            "WHERE m.session_id = s.id "
            "AND json_valid(m.data) AND json_valid(p.data) "
            "AND json_extract(m.data, '$.role') = 'user' "
            "AND json_extract(p.data, '$.type') = 'text' "
            "ORDER BY m.time_created, p.time_created LIMIT 1"
            ")"
            if has_parts
            else "NULL"
        )
        sql = (
            f"SELECT s.id, s.slug, s.directory, s.title, s.time_created, "
            f"s.time_updated, {first_user_sql} AS first_user_data "
            f"FROM session s ORDER BY s.time_updated DESC"
        )
        params: tuple[int, ...] = ()
        if limit is not None:
            sql += " LIMIT ?"
            params = (limit * 3,)
        rows = con.execute(sql, params).fetchall()
    except sqlite3.Error:
        return []
    finally:
        con.close()

    out: list[SessionInfo] = []
    for sid, slug, directory, title, created, updated, first_user_data in rows:
        created_ms = _to_int_ms(created)
        updated_ms = _to_int_ms(updated)
        ts_val: object = max(created_ms, updated_ms) if (created_ms or updated_ms) else (updated or created)
        date = _ms_to_date(created or ts_val)
        t = (str(title) if title is not None else "").replace("\n", " ")[:80] or (
            str(slug) if slug is not None else ""
        )
        if t.startswith("New session") and isinstance(first_user_data, str) and first_user_data:
            try:
                parsed = json.loads(first_user_data)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, dict) and isinstance(parsed.get("text"), str):
                candidate = parsed["text"].strip().replace("\n", " ")[:80]
                if candidate:
                    t = candidate
        out.append(
            SessionInfo(
                session_id=str(sid),
                path=db,
                date=date,
                updated_at=_ms_to_iso(ts_val),
                title=t,
                model=None,
                cwd=str(directory) if directory else "",
            )
        )
        if limit is not None and len(out) >= limit:
            break
    return out


def resolve_session(data_dir: Path, prefix: str) -> SessionInfo:
    return _core_resolve(find_sessions(data_dir), "opencode", prefix)


def grep_candidates(data_dir: Path, needles: list[str]) -> set[str] | None:
    """grep SQL 预筛：part/message 的 JSON 原文。"""
    db = _db(data_dir)
    if not db.is_file():
        return None
    try:
        return candidate_ids(
            db,
            [("session_id", "part", ("data",)), ("session_id", "message", ("data",))],
            needles,
        )
    except sqlite3.Error:
        return None


def iter_events(path: Path, session_id: str | None = None) -> list[Event]:
    """注意：opencode 是单库多会话，需要 session_id 过滤（cli.py 调用时透传）。"""
    if not session_id:
        raise ValueError("opencode: SQLite 源需要 session_id")
    try:
        con = open_sqlite_ro(path)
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
        rows = con.execute(
            "SELECT m.id, m.data, p.id, p.data, p.time_created FROM message m "
            "LEFT JOIN part p ON p.message_id = m.id AND p.session_id = m.session_id "
            "WHERE m.session_id = ? ORDER BY m.time_created, p.time_created",
            (session_id,),
        ).fetchall()
    except sqlite3.Error:
        return []
    finally:
        con.close()

    events: list[Event] = []
    last_model_name = None
    summary_emitted_mids: set[str] = set()
    pending_summary: tuple[str, str, str] | None = None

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
        raw_model = m.get("model")
        model = raw_model if isinstance(raw_model, dict) else {}
        model_id = model.get("modelID")
        provider_id = model.get("providerID") or ""
        model_name = f"{provider_id}/{model_id}" if model_id else None
        ts = _ms_to_date(ptime) if ptime else ""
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
            text = raw_text.strip() if isinstance(raw_text, str) else ""
            if text:
                if is_summary_msg:
                    events.append(
                        Event(
                            "meta",
                            "压缩摘要：\n" + text,
                            ref=ref,
                            ts=ts,
                            subtype="compaction",
                        )
                    )
                    summary_emitted_mids.add(mid_str)
                    continue
                if role == "user":
                    kind = "user"
                elif role == "assistant":
                    kind = "assistant"
                else:
                    kind = "meta"
                events.append(Event(kind, text, ref=ref, ts=ts))
        elif pt == "reasoning":
            raw_text = p.get("text")
            if isinstance(raw_text, str) and raw_text.strip():
                events.append(Event("thinking", raw_text.strip(), ref=ref, ts=ts))
        elif pt == "tool":
            raw_state = p.get("state")
            state = raw_state if isinstance(raw_state, dict) else {}
            status = str(state.get("status") or p.get("status") or "")
            error = str(state.get("error") or p.get("error") or "")
            raw_tool = p.get("tool")
            tool_name = raw_tool if isinstance(raw_tool, str) and raw_tool else "?"
            events.append(
                Event(
                    "tool_call",
                    tool=tool_name,
                    args=json.dumps(state.get("input", {}), ensure_ascii=False),
                    ref=ref,
                    ts=ts,
                    status=status,
                    error=error,
                )
            )
            out = state.get("output")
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
        # step-start/step-finish/patch/file：meta 略（v1 不展开）
        if role == "assistant" and model_name:
            last_model_name = model_name
    _flush_pending_summary(None)
    # 补模型信息
    if last_model_name and events:
        events.insert(
            0,
            Event(
                "meta",
                f"model: {last_model_name}",
                ref=SourceRef(part_id="meta:model"),
            ),
        )
    return events
