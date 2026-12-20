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
from pathlib import Path

from agent_hub.core.events import Event, SourceRef
from agent_hub.core.resolve import resolve_session as _core_resolve
from agent_hub.core.session import SessionInfo
from agent_hub.core.sqlgrep import candidate_ids

DB_NAME = "chat_threads.db"


def _db(data_dir: Path) -> Path:
    return data_dir / DB_NAME


def find_sessions(data_dir: Path, limit: int | None = None) -> list[SessionInfo]:
    db = _db(data_dir)
    if not db.is_file():
        return []
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        sql = (
            "SELECT t.id, t.title, t.model, t.created_at, t.updated_at, w.path, ("
            "  SELECT m.message FROM chat_messages m "
            "  WHERE m.thread_id = t.id "
            "  ORDER BY m.created_at ASC LIMIT 1"
            ") AS first_msg_data "
            "FROM chat_threads t "
            "LEFT JOIN workspaces w ON t.workspace_id = w.id "
            "ORDER BY t.updated_at DESC"
        )
        params: tuple[int, ...] = ()
        if limit is not None:
            sql += " LIMIT ?"
            params = (limit * 3,)
        rows = con.execute(sql, params).fetchall()
    finally:
        con.close()

    out: list[SessionInfo] = []
    for sid, title, model, created_at, updated_at, ws_path, first_msg_data in rows:
        raw_date = created_at or updated_at or ""
        date = raw_date[:10] if len(raw_date) >= 10 else ""
        t = (title or "").replace("\n", " ").strip()[:80]
        if not t or t.lower() in ("new chat", "starting a new conversation"):
            if first_msg_data:
                try:
                    fmsg = json.loads(first_msg_data)
                    for p in fmsg.get("parts", []):
                        if p.get("type") == "text" and p.get("text", "").strip():
                            t = p["text"].replace("\n", " ").strip()[:80]
                            break
                except (json.JSONDecodeError, TypeError):
                    pass
        t = t or sid
        out.append(
            SessionInfo(
                session_id=sid,
                path=db,
                date=date,
                title=t,
                model=model or None,
                cwd=ws_path or "",
                updated_at=updated_at or created_at or "",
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
    return candidate_ids(
        db,
        [
            ("thread_id", "chat_messages", ("message", "metadata")),
            ("id", "chat_threads", ("model",)),
        ],
        needles,
    )


def iter_events(path: Path, session_id: str) -> list[Event]:
    """读取并归一化指定会话的全部事件。"""
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        # 获取 thread 的 model 信息
        thread_row = con.execute(
            "SELECT model FROM chat_threads WHERE id = ?",
            (session_id,),
        ).fetchone()
        thread_model = thread_row[0] if thread_row else None

        # 获取当前会话所有消息
        msg_rows = con.execute(
            "SELECT id, message, metadata, created_at FROM chat_messages "
            "WHERE thread_id = ? ORDER BY created_at ASC",
            (session_id,),
        ).fetchall()
    finally:
        con.close()

    events: list[Event] = []
    if thread_model:
        events.append(Event("meta", f"model: {thread_model}", ref="meta=model"))

    for mid, mdata, _meta_raw, mtime in msg_rows:
        try:
            m = json.loads(mdata) if mdata else {}
        except json.JSONDecodeError:
            continue

        role = m.get("role", "unknown")
        parts = m.get("parts", [])
        ts = str(mtime or "")

        for idx, p in enumerate(parts):
            if not isinstance(p, dict):
                continue
            pt = p.get("type", "")

            if pt == "text":
                text = p.get("text", "").strip()
                if text:
                    kind = "user" if role == "user" else "assistant"
                    ref = SourceRef(message=str(mid), part_id=f"text_{idx}")
                    events.append(Event(kind, text, ref=ref, ts=ts))

            elif pt == "reasoning":
                text = p.get("text", "").strip()
                if text:
                    ref = SourceRef(message=str(mid), part_id=f"reasoning_{idx}")
                    events.append(Event("thinking", text, ref=ref, ts=ts))

            elif pt.startswith("tool-"):
                tool_name = pt[5:] or "tool"
                call_id = str(p.get("toolCallId") or f"call_{idx}")
                ref_call = SourceRef(message=str(mid), part_id=call_id)

                input_val = p.get("input")
                args_str = (
                    json.dumps(input_val, ensure_ascii=False)
                    if isinstance(input_val, (dict, list))
                    else str(input_val or "")
                )

                state = str(p.get("state") or "")
                status = "error" if state == "error" else ("success" if state == "output-available" else state)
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
                    ref_res = SourceRef(message=str(mid), part_id=f"{call_id}:result")
                    if isinstance(output_val, dict):
                        stdout = str(output_val.get("stdout") or "")
                        stderr = str(output_val.get("stderr") or "")
                        exit_code = output_val.get("exitCode")
                        err_field = output_val.get("error")

                        if exit_code not in (0, None) or stderr.strip() or err_field:
                            err_msg = stderr.strip() or str(err_field or "").strip()
                            fail_text = f"（工具失败 exitCode={exit_code}）{err_msg}".strip() if exit_code is not None else f"（工具失败）{err_msg}".strip()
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
                            events.append(
                                Event(
                                    "tool_result",
                                    stdout.strip(),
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
                    elif isinstance(output_val, str) and output_val.strip():
                        events.append(
                            Event(
                                "tool_result",
                                output_val.strip(),
                                ref=ref_res,
                                ts=ts,
                                status=status,
                            )
                        )

    return events
