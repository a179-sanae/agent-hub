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
import json
import sqlite3
from pathlib import Path

from agent_hub.core.events import Event, SourceRef
from agent_hub.core.resolve import resolve_session as _core_resolve
from agent_hub.core.session import SessionInfo
from agent_hub.core.sqlgrep import candidate_ids

DB_NAME = "opencode.db"


def _db(data_dir: Path) -> Path:
    return data_dir / DB_NAME


def find_sessions(data_dir: Path, limit: int | None = None) -> list[SessionInfo]:
    db = _db(data_dir)
    if not db.is_file():
        return []
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        sql = (
            "SELECT s.id, s.slug, s.directory, s.title, s.time_created, "
            "s.time_updated, ("
            "SELECT p.data FROM part p JOIN message m ON p.message_id = m.id "
            "WHERE m.session_id = s.id "
            "AND json_extract(m.data, '$.role') = 'user' "
            "AND json_extract(p.data, '$.type') = 'text' "
            "ORDER BY m.time_created, p.time_created LIMIT 1"
            ") AS first_user_data "
            "FROM session s ORDER BY s.time_updated DESC"
        )
        params: tuple[int, ...] = ()
        if limit is not None:
            sql += " LIMIT ?"
            params = (limit * 3,)
        rows = con.execute(sql, params).fetchall()
    finally:
        con.close()
    out: list[SessionInfo] = []
    for sid, slug, directory, title, created, updated, first_user_data in rows:
        ts = max(created or 0, updated or 0)
        date = _ms_to_date(created or ts)
        t = (title or "").replace("\n", " ")[:80] or slug or ""
        if t.startswith("New session"):
            try:
                t = (
                    json.loads(first_user_data)["text"]
                    .strip()
                    .replace("\n", " ")[:80]
                ) or t
            except (json.JSONDecodeError, KeyError, TypeError):
                pass
        out.append(SessionInfo(
            session_id=sid, path=db, date=date, updated_at=_ms_to_iso(ts),
            title=t, model=None, cwd=directory or "",
        ))
        if limit is not None and len(out) >= limit:
            break
    return out


def _ms_to_iso(ms) -> str:
    try:
        from datetime import datetime, timezone
        return datetime.fromtimestamp(int(ms) / 1000, tz=timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%S"
        )
    except (TypeError, ValueError, OSError):
        return ""


def _ms_to_date(ms) -> str:
    return _ms_to_iso(ms)[:10]


def resolve_session(data_dir: Path, prefix: str) -> SessionInfo:
    return _core_resolve(find_sessions(data_dir), "opencode", prefix)


def grep_candidates(data_dir: Path, needles: list[str]) -> set[str] | None:
    """grep SQL 预筛：part/message 的 JSON 原文。"""
    db = _db(data_dir)
    if not db.is_file():
        return None
    return candidate_ids(
        db, [("session_id", "part", ("data",)), ("session_id", "message", ("data",))], needles
    )


def iter_events(path: Path, session_id: str) -> list[Event]:
    """注意：opencode 是单库多会话，需要 session_id 过滤（hub.py 调用时透传）。"""
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT m.id, m.data, p.id, p.data, p.time_created FROM message m "
            "LEFT JOIN part p ON p.message_id = m.id AND p.session_id = m.session_id "
            "WHERE m.session_id = ? ORDER BY m.time_created, p.time_created",
            (session_id,),
        ).fetchall()
    finally:
        con.close()
    events: list[Event] = []
    last_model_name = None
    for mid, mdata, part_id, pdata, ptime in rows:
        try:
            m = json.loads(mdata) if mdata else {}
        except json.JSONDecodeError:
            m = {}
        role = m.get("role")
        model = (m.get("model") or {})
        model_name = f"{model.get('providerID', '')}/{model.get('modelID', '')}" if model.get("modelID") else None
        ref = SourceRef(
            event_id=str(mid or ""),
            part_id=str(part_id or ""),
        )
        if not pdata:
            if role == "user":
                pass  # 无 part 的 user 消息（如压缩占位）
            continue
        try:
            p = json.loads(pdata)
        except json.JSONDecodeError:
            continue
        pt = p.get("type")
        ts = _ms_to_date(ptime) if ptime else ""
        if pt == "text" and p.get("text", "").strip():
            kind = "user" if role == "user" else "assistant"
            events.append(Event(kind, p["text"].strip(), ref=ref, ts=ts))
        elif pt == "reasoning" and p.get("text", "").strip():
            events.append(Event("thinking", p["text"].strip(), ref=ref, ts=ts))
        elif pt == "tool":
            state = p.get("state") or {}
            status = str(state.get("status") or p.get("status") or "")
            error = state.get("error") or p.get("error") or ""
            events.append(Event(
                "tool_call", tool=p.get("tool", "?"),
                args=json.dumps(state.get("input", {}), ensure_ascii=False),
                ref=ref, ts=ts, status=status, error=error,
            ))
            out = state.get("output")
            if status.lower() in ("error", "failed") or error:
                detail = error or (
                    out
                    if isinstance(out, str)
                    else json.dumps(out, ensure_ascii=False) if out else ""
                )
                events.append(Event(
                    "tool_result",
                    f"（工具失败 {status or '?'}）{detail}".strip(),
                    ref=ref, ts=ts, status=status, error=error,
                ))
            elif isinstance(out, str) and out.strip():
                events.append(Event("tool_result", out.strip(), ref=ref, ts=ts))
        elif pt == "compaction" and p.get("text"):
            events.append(Event("meta", "压缩摘要：\n" + p["text"].strip(), ref=ref, ts=ts))
        # step-start/step-finish/patch/file：meta 略（v1 不展开）
        if role == "assistant" and model_name:
            last_model_name = model_name
    # 补模型信息
    if last_model_name and events:
        events.insert(0, Event("meta", f"model: {last_model_name}", ref="meta=model"))
    return events
