"""Alma 适配器。

源：~/AppData/Roaming/alma/chat_threads.db（SQLite）
表：
  chat_threads   {id, title, model, workspace_id, created_at, updated_at, ...}
  chat_messages  {id, thread_id, parent_id, message, metadata, created_at, ...}
  workspaces     {id, path, name, ...}

message 存 JSON，形如：
  {"role": "user"|"assistant", "parts": [{"type": "text"|"reasoning"|"tool-*"|"step-start", ...}]}

读取只走 sqlite3（只读模式），不写库。
事件使用 msg=<id> part=<id> 精确回源。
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

DB_NAME = "chat_threads.db"


def _db(data_dir: Path) -> Path:
    return data_dir / DB_NAME


def _norm_ts(value: object) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value:
        sec = value / 1000.0 if abs(value) > 1e11 else float(value)
        try:
            return datetime.fromtimestamp(sec, tz=timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            )
        except (OSError, OverflowError, ValueError):
            return ""
    return ""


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
        if "chat_threads" not in tables:
            return []
        has_ws = "workspaces" in tables
        has_msgs = "chat_messages" in tables
        ws_select = "w.path" if has_ws else "''"
        ws_join = "LEFT JOIN workspaces w ON t.workspace_id = w.id" if has_ws else ""
        first_msg_select = (
            "("
            "  SELECT m.message FROM chat_messages m "
            "  WHERE m.thread_id = t.id "
            "  ORDER BY m.created_at ASC LIMIT 1"
            ")"
            if has_msgs
            else "NULL"
        )
        sql = (
            f"SELECT t.id, t.title, t.model, t.created_at, t.updated_at, "
            f"{ws_select}, {first_msg_select} AS first_msg_data "
            f"FROM chat_threads t {ws_join} "
            f"ORDER BY t.updated_at DESC"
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
    for sid, title, model, created_at, updated_at, ws_path, first_msg_data in rows:
        created_iso = _norm_ts(created_at)
        updated_iso = _norm_ts(updated_at)
        raw_date = created_iso or updated_iso
        date = raw_date[:10] if len(raw_date) >= 10 else ""
        t = (str(title) if title is not None else "").replace("\n", " ").strip()[:80]
        if (
            not t or t.lower() in ("new chat", "starting a new conversation")
        ) and isinstance(first_msg_data, str) and first_msg_data:
            try:
                fmsg = json.loads(first_msg_data)
            except json.JSONDecodeError:
                fmsg = None
            if isinstance(fmsg, dict):
                parts = fmsg.get("parts")
                if isinstance(parts, list):
                    for p in parts:
                        if (
                            isinstance(p, dict)
                            and p.get("type") == "text"
                            and isinstance(p.get("text"), str)
                            and p["text"].strip()
                        ):
                            t = p["text"].replace("\n", " ").strip()[:80]
                            break
        sid_str = str(sid)
        t = t or sid_str
        out.append(
            SessionInfo(
                session_id=sid_str,
                path=db,
                date=date,
                title=t,
                model=str(model) if model else None,
                cwd=str(ws_path) if ws_path else "",
                updated_at=updated_iso or created_iso,
            )
        )
        if limit is not None and len(out) >= limit:
            break
    return out


def resolve_session(data_dir: Path, prefix: str) -> SessionInfo:
    return _core_resolve(find_sessions(data_dir), "alma", prefix)


def grep_candidates(data_dir: Path, needles: list[str]) -> set[str] | None:
    """grep SQL 预筛：消息原文/metadata，以及 meta=model 事件来自的 thread.model。"""
    db = _db(data_dir)
    if not db.is_file():
        return None
    try:
        return candidate_ids(
            db,
            [
                ("thread_id", "chat_messages", ("message", "metadata")),
                ("id", "chat_threads", ("model",)),
            ],
            needles,
        )
    except sqlite3.Error:
        return None


def iter_events(path: Path, session_id: str | None = None) -> list[Event]:
    """读取并归一化指定会话的全部事件。"""
    if not session_id:
        raise ValueError("alma: SQLite 源需要 session_id")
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
        thread_model = None
        if "chat_threads" in tables:
            thread_row = con.execute(
                "SELECT model FROM chat_threads WHERE id = ?",
                (session_id,),
            ).fetchone()
            thread_model = thread_row[0] if thread_row else None

        if "chat_messages" not in tables:
            msg_rows = []
        else:
            msg_rows = con.execute(
                "SELECT id, message, metadata, created_at FROM chat_messages "
                "WHERE thread_id = ? ORDER BY created_at ASC",
                (session_id,),
            ).fetchall()
    except sqlite3.Error:
        return []
    finally:
        con.close()

    events: list[Event] = []
    if thread_model:
        events.append(
            Event("meta", f"model: {thread_model}", ref=SourceRef(part_id="meta:model"))
        )

    for mid, mdata, meta_raw, mtime in msg_rows:
        meta_dict: dict[str, object] = {}
        if isinstance(meta_raw, str) and meta_raw:
            try:
                parsed_meta = json.loads(meta_raw)
                if isinstance(parsed_meta, dict):
                    meta_dict = parsed_meta
            except json.JSONDecodeError:
                meta_dict = {}

        ts = _norm_ts(mtime)
        mid_str = str(mid)
        is_compaction_indicator = bool(meta_dict.get("isCompactionIndicator"))
        raw_compaction_summary = meta_dict.get("compactionSummary")
        compaction_summary = (
            raw_compaction_summary.strip()
            if isinstance(raw_compaction_summary, str)
            else ""
        )
        if is_compaction_indicator or compaction_summary:
            comp_ref = SourceRef(message=mid_str, part_id=f"{mid_str}:compaction")
            if compaction_summary:
                events.append(
                    Event(
                        "meta",
                        "压缩摘要：\n" + compaction_summary,
                        ref=comp_ref,
                        ts=ts,
                        subtype="compaction",
                    )
                )
            else:
                events.append(
                    Event(
                        "meta",
                        "Context Compacted（无摘要正文）",
                        ref=comp_ref,
                        ts=ts,
                        subtype="compaction_boundary",
                    )
                )
            if is_compaction_indicator:
                continue

        if not isinstance(mdata, str) or not mdata:
            continue
        try:
            m = json.loads(mdata)
        except json.JSONDecodeError:
            continue
        if not isinstance(m, dict):
            continue

        role = m.get("role", "unknown")
        raw_parts = m.get("parts")
        parts = raw_parts if isinstance(raw_parts, list) else []

        for idx, p in enumerate(parts):
            if not isinstance(p, dict):
                continue
            raw_pt = p.get("type")
            pt = raw_pt if isinstance(raw_pt, str) else ""

            if pt == "text":
                raw_text = p.get("text")
                text = raw_text.strip() if isinstance(raw_text, str) else ""
                if text:
                    if role == "user":
                        kind = "user"
                    elif role == "assistant":
                        kind = "assistant"
                    else:
                        kind = "meta"
                    ref = SourceRef(message=mid_str, part_id=f"{mid_str}:text_{idx}")
                    events.append(Event(kind, text, ref=ref, ts=ts))

            elif pt == "reasoning":
                raw_text = p.get("text")
                text = raw_text.strip() if isinstance(raw_text, str) else ""
                if text:
                    ref = SourceRef(message=mid_str, part_id=f"{mid_str}:reasoning_{idx}")
                    events.append(Event("thinking", text, ref=ref, ts=ts))

            elif pt.startswith("tool-"):
                tool_name = pt[5:] or "tool"
                call_id = str(p.get("toolCallId") or f"{mid_str}:call_{idx}")
                ref_call = SourceRef(message=mid_str, part_id=call_id)

                input_val = p.get("input")
                args_str = (
                    json.dumps(input_val, ensure_ascii=False)
                    if isinstance(input_val, (dict, list))
                    else str(input_val or "")
                )

                state = str(p.get("state") or "")
                status = (
                    "error"
                    if state == "error"
                    else ("success" if state == "output-available" else state)
                )
                events.append(
                    Event(
                        "tool_call",
                        tool=tool_name,
                        args=args_str,
                        ref=ref_call,
                        ts=ts,
                        status=status,
                    )
                )

                output_val = p.get("output")
                if output_val is not None:
                    ref_res = SourceRef(message=mid_str, part_id=f"{call_id}:result")
                    if isinstance(output_val, dict):
                        stdout = str(output_val.get("stdout") or "")
                        stderr = str(output_val.get("stderr") or "")
                        exit_code = output_val.get("exitCode")
                        err_field = output_val.get("error")

                        is_failure = (
                            exit_code not in (0, None)
                            or bool(err_field)
                            or state == "error"
                            or (
                                exit_code is None
                                and bool(stderr.strip())
                                and not stdout.strip()
                            )
                        )
                        if is_failure:
                            err_msg = stderr.strip() or str(err_field or "").strip()
                            prefix = (
                                f"（工具失败 exitCode={exit_code}）"
                                if exit_code is not None
                                else "（工具失败）"
                            )
                            detail_parts = [p_txt for p_txt in (err_msg, stdout.strip()) if p_txt]
                            fail_text = f"{prefix}{chr(10).join(detail_parts)}".strip()
                            events.append(
                                Event(
                                    "tool_result",
                                    fail_text,
                                    ref=ref_res,
                                    ts=ts,
                                    status="error",
                                    error=err_msg,
                                )
                            )
                        elif stdout.strip():
                            body = stdout.strip()
                            if stderr.strip():
                                body = f"{body}\n[stderr]\n{stderr.strip()}"
                            events.append(
                                Event(
                                    "tool_result",
                                    body,
                                    ref=ref_res,
                                    ts=ts,
                                    status="success",
                                )
                            )
                        elif stderr.strip():
                            events.append(
                                Event(
                                    "tool_result",
                                    stderr.strip(),
                                    ref=ref_res,
                                    ts=ts,
                                    status="success",
                                )
                            )
                        else:
                            rendered = json.dumps(output_val, ensure_ascii=False).strip()
                            if rendered and rendered != "{}":
                                events.append(
                                    Event(
                                        "tool_result",
                                        rendered,
                                        ref=ref_res,
                                        ts=ts,
                                        status=status,
                                    )
                                )
                    elif isinstance(output_val, str):
                        if output_val.strip():
                            events.append(
                                Event(
                                    "tool_result",
                                    output_val.strip(),
                                    ref=ref_res,
                                    ts=ts,
                                    status=status,
                                )
                            )
                    else:
                        rendered = json.dumps(output_val, ensure_ascii=False).strip()
                        if rendered:
                            events.append(
                                Event(
                                    "tool_result",
                                    rendered,
                                    ref=ref_res,
                                    ts=ts,
                                    status=status,
                                )
                            )

    return events
