"""zcode 适配器。

主数据源：~/.zcode/cli/db/db.sqlite（主会话 + 子代理会话）
  session / message / part 三表，part.type = text|reasoning|tool|compaction|...
  tool part: {tool, state:{status, input, output, title}}
兜底：~/.zcode/cli/rollout/model-io-sess_<sid>.jsonl（每行=一次模型调用）

会话 id 形如 sess_<uuid>；子代理会话 id 前缀 sess_subagent_agent_。
SQLite 事件使用完整 part id，model-io 兜底使用 line/msg 回源。
"""
import json
import re
import sqlite3
from pathlib import Path

from agent_hub.core.events import Event, SourceRef
from agent_hub.core.resolve import resolve_session as _core_resolve
from agent_hub.core.session import SessionInfo, mtime_iso
from agent_hub.core.sqlgrep import candidate_ids


def _db(data_dir: Path) -> Path | None:
    for cand in (data_dir / "db" / "db.sqlite", data_dir / "db.sqlite"):
        if cand.is_file():
            return cand
    return None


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


def find_sessions(data_dir: Path) -> list[SessionInfo]:
    db = _db(data_dir)
    if db is not None:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            columns = {row[1] for row in con.execute("PRAGMA table_info(session)")}
            updated_col = "time_updated" if "time_updated" in columns else "time_created"
            rows = con.execute(
                f"SELECT id, title, directory, time_created, {updated_col} "
                f"FROM session ORDER BY {updated_col} DESC"
            ).fetchall()
        finally:
            con.close()
        out = []
        for sid, title, directory, created, updated in rows:
            out.append(SessionInfo(
                session_id=sid, path=db, date=_ms_to_date(created),
                updated_at=_ms_to_iso(updated or created),
                title=(title or "").replace("\n", " ")[:80],
                model=None, cwd=directory or "",
                is_subagent=str(sid).startswith("sess_subagent_agent_"),
            ))
        return out
    # 兜底：rollout model-io 文件
    d = data_dir / "rollout" if (data_dir / "rollout").is_dir() else data_dir
    out = []
    if d.is_dir():
        for p in sorted(d.glob("model-io-sess_*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True):
            sid = p.stem.removeprefix("model-io-")
            out.append(SessionInfo(
                session_id=sid,
                path=p,
                is_subagent="subagent" in sid,
                updated_at=mtime_iso(p),
            ))
    return out


def resolve_session(data_dir: Path, prefix: str) -> SessionInfo:
    return _core_resolve(find_sessions(data_dir), "zcode", prefix)


def grep_candidates(data_dir: Path, needles: list[str]) -> set[str] | None:
    """grep SQL 预筛；无主库（走 model-io 兜底）时返回 None，由 hub 用 rg 预筛。"""
    db = _db(data_dir)
    if db is None:
        return None
    return candidate_ids(
        db, [("session_id", "part", ("data",)), ("session_id", "message", ("data",))], needles
    )


def _iter_db(db: Path, session_id: str) -> list[Event]:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT m.id, m.data, p.id, p.data, p.time_created FROM message m "
            "LEFT JOIN part p ON p.message_id = m.id AND p.session_id = m.session_id "
            "WHERE m.session_id = ? ORDER BY m.time_created, p.sequence, p.time_created",
            (session_id,),
        ).fetchall()
    finally:
        con.close()
    events: list[Event] = []
    for mid, mdata, part_id, pdata, ptime in rows:
        try:
            m = json.loads(mdata) if mdata else {}
        except json.JSONDecodeError:
            m = {}
        role = m.get("role")
        ts = _ms_to_date(ptime) if ptime else _ms_to_date(m.get("time"))
        ref = SourceRef(
            event_id=str(mid or ""),
            part_id=str(part_id or ""),
        )
        if not pdata:
            continue
        try:
            p = json.loads(pdata)
        except json.JSONDecodeError:
            continue
        pt = p.get("type")
        if pt == "text" and p.get("text", "").strip():
            t = p["text"].strip()
            kind = "user" if role == "user" else "assistant"
            if kind == "user":
                t = _NOISE_RE.sub("", t).strip()  # 去 task-notification / system-reminder 注入
                if not t or re.search(r"TodoWrite tool hasn't been used", t):
                    continue
            events.append(Event(kind, t, ref=ref, ts=ts))
        elif pt == "reasoning" and p.get("text", "").strip():
            events.append(Event("thinking", p["text"].strip(), ref=ref, ts=ts))
        elif pt == "compaction" and p.get("text", "").strip():
            events.append(Event("meta", f"压缩摘要：{p['text'].strip()[:300]}", ref=ref, ts=ts))
        elif pt == "tool":
            st = p.get("state") or {}
            name = p.get("tool") or "?"
            inp = st.get("input")
            status = str(st.get("status") or p.get("status") or "")
            error = st.get("error") or p.get("error") or ""
            events.append(Event(
                "tool_call", tool=name,
                args=json.dumps(inp, ensure_ascii=False) if inp is not None else "",
                ref=ref, ts=ts, status=status, error=error,
            ))
            out = st.get("output")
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
            elif out:
                events.append(Event("tool_result", json.dumps(out, ensure_ascii=False), ref=ref, ts=ts))
    # 模型信息（取最后一条 assistant 消息）
    for mid, mdata, part_id, pdata, ptime in reversed(rows):
        try:
            m = json.loads(mdata) if mdata else {}
        except json.JSONDecodeError:
            m = {}
        if m.get("role") == "assistant" and (m.get("modelID") or m.get("providerID")):
            events.insert(0, Event(
                "meta",
                f"model: {m.get('providerID', '')}/{m.get('modelID', '')}".rstrip("/"),
                ref="meta=model",
            ))
            break
    return events


_NOISE_RE = re.compile(r"<system-reminder>.*?</system-reminder>|<task-notification>.*?</task-notification>", re.S)


def _iter_modelio(path: Path) -> list[Event]:
    """兜底：rollout model-io 日志（每行=一次模型调用）。"""
    events: list[Event] = []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if not lines:
        return events
    try:
        last = json.loads(lines[-1])
    except json.JSONDecodeError:
        return events
    ts = (last.get("completedAt") or "")[:10]
    # 用户请求：扫全部行（早期上下文可能被裁剪），去重
    user_texts: dict[str, int] = {}
    for line_no, ln in enumerate(lines, 1):
        try:
            d = json.loads(ln)
        except json.JSONDecodeError:
            continue
        msgs = (d.get("request") or {}).get("messages") or []
        for m in msgs:
            if m.get("role") != "user":
                continue
            c = m.get("content")
            if isinstance(c, list):
                c = " ".join(b.get("text", "") for b in c if isinstance(b, dict))
            if not isinstance(c, str):
                continue
            clean = _NOISE_RE.sub("", c).strip()
            if clean and clean not in user_texts:
                user_texts[clean] = line_no
    for i, (user_text, line_no) in enumerate(user_texts.items()):
        events.append(Event(
            "user",
            user_text,
            ref=SourceRef(line=line_no, message=f"user-{i}"),
            ts=ts,
        ))
    # 最后一次调用的上下文与输出
    msgs = (last.get("request") or {}).get("messages") or []
    for i, m in enumerate(msgs):
        role = m.get("role")
        ref = SourceRef(line=len(lines), message=str(i))
        c = m.get("content")
        if role == "assistant":
            if isinstance(c, list):
                for b in c:
                    if not isinstance(b, dict):
                        continue
                    bt = b.get("type")
                    if bt == "reasoning" and b.get("text"):
                        events.append(Event("thinking", b["text"], ref=ref, ts=ts))
                    elif bt == "tool_use":
                        events.append(Event(
                            "tool_call", tool=b.get("name", "?"),
                            args=json.dumps(b.get("input", {}), ensure_ascii=False), ref=ref, ts=ts))
                    elif bt == "text" and b.get("text", "").strip():
                        events.append(Event("assistant", b["text"].strip(), ref=ref, ts=ts))
        elif role == "tool":
            if isinstance(c, str) and c.strip():
                events.append(Event("tool_result", c.strip(), ref=ref, ts=ts))
    resp = last.get("response") or {}
    ref = SourceRef(line=len(lines), message="response")
    if (resp.get("reasoningText") or "").strip():
        events.append(Event("thinking", resp["reasoningText"].strip(), ref=ref, ts=ts))
    for tc in resp.get("toolCalls") or []:
        events.append(Event(
            "tool_call", tool=tc.get("name", "?"),
            args=json.dumps(tc.get("input", {}), ensure_ascii=False), ref=ref, ts=ts))
    if (resp.get("text") or "").strip():
        events.append(Event("assistant", resp["text"].strip(), ref=ref, ts=ts))
    model = (last.get("model") or {}).get("modelId")
    if model:
        events.insert(0, Event("meta", f"model: {model}", ref="meta=model"))
    return events


def iter_events(path: Path, session_id: str | None = None) -> list[Event]:
    if path.suffix == ".sqlite" or path.name == "db.sqlite":
        if not session_id:
            raise ValueError("zcode: SQLite 源需要 session_id")
        return _iter_db(path, session_id)
    return _iter_modelio(path)
