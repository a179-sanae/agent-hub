"""Antigravity 适配器。

主源（近期完整会话）：~/.gemini/antigravity/brain/<uuid>/.system_generated/logs/transcript_full.jsonl
  事件类型（registry.json 有完整映射）：
    USER_INPUT        → user        （提纯后的用户输入，去除系统包裹与注入元数据）
    PLANNER_RESPONSE  → thinking / tool_call（thinking、tool_calls[{name,args}]；content 若有则 assistant）
    GENERIC           → tool_result （去除重复时间头后的工具返回）
    CHECKPOINT        → meta        （截断上下文摘要，内容有价值）

兜底源与元数据增强：~/.gemini/antigravity/conversation_summaries.db
  - conversation_summaries 表：补充所有会话的 cwd、子代理标识（nesting_depth / parent_conversation_id / agent_name）与标题兜底；
  - conversations_fts 表：为早期已被清理/未生成 transcript_full.jsonl 的会话提供按 step 字节偏移切分的 user/assistant 完整对话正文（ref 使用 step=N part=fts:<chunk>:<u|a>:<step>）。
"""
from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime
from pathlib import Path
from urllib.parse import unquote

from agent_hub.core.events import Event, SourceRef
from agent_hub.core.resolve import resolve_session as _core_resolve
from agent_hub.core.session import SessionInfo, mtime_iso
from agent_hub.core.sqlgrep import candidate_ids, open_sqlite_ro

GREP_GLOB = "transcript_full.jsonl"

_MODEL_RE = re.compile(r"Model Selection`? from [^ ]* to (.+?)(?=\.\s|\.$|\n)")
_USER_REQ_RE = re.compile(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.DOTALL)
_INJECTED_BLOCK_RE = re.compile(
    r"<(?:ADDITIONAL_METADATA|USER_SETTINGS_CHANGE|SYSTEM_MESSAGE)>.*?"
    r"</(?:ADDITIONAL_METADATA|USER_SETTINGS_CHANGE|SYSTEM_MESSAGE)>",
    re.DOTALL,
)
_TS_HEADER_LINE_RE = re.compile(
    r"^(?:Created|Completed) At:\s+\d{4}-\d{2}-\d{2}T[^\r\n]*$"
)


def _summary_db_path(data_dir: Path) -> Path:
    return data_dir.parent / "conversation_summaries.db"


def _open_ro(db: Path) -> sqlite3.Connection:
    return open_sqlite_ro(db, timeout=2.0)


def _clean_user_input(raw: str) -> str:
    """提纯 Antigravity USER_INPUT，去掉系统包裹标签与时间/模型注入块。"""
    matches = [m.strip() for m in _USER_REQ_RE.findall(raw) if m.strip()]
    if matches:
        return "\n\n".join(matches)
    cleaned = _INJECTED_BLOCK_RE.sub("", raw).strip()
    return cleaned or raw.strip()


def _clean_tool_result(raw: str) -> str:
    """去掉 Antigravity 工具结果开头重复注入的 Created/Completed At 样板行。"""
    lines = raw.splitlines()
    idx = 0
    while idx < len(lines) and (
        not lines[idx].strip() or _TS_HEADER_LINE_RE.match(lines[idx].strip())
    ):
        idx += 1
    body = "\n".join(lines[idx:]).strip()
    return body or raw.strip()


def _clean_ts(ts_str: str) -> str:
    text = (ts_str or "").strip()
    if not text or text.startswith("0001-01-01"):
        return ""
    return text


def _parse_ts(ts_str: str) -> float:
    cleaned = _clean_ts(ts_str)
    if not cleaned:
        return 0.0
    try:
        dt = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
        return dt.timestamp()
    except (ValueError, OSError, OverflowError):
        return 0.0


def _local_date(ts_str: str) -> str:
    cleaned = _clean_ts(ts_str)
    if not cleaned:
        return ""
    try:
        dt = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
        if dt.tzinfo is not None:
            dt = dt.astimezone()
        return dt.strftime("%Y-%m-%d")
    except (ValueError, OSError, OverflowError):
        return cleaned[:10]


def _parse_workspace_uris(raw: str) -> str:
    """从 workspace_uris JSON 列表提取首个本地路径。"""
    if not raw:
        return ""
    try:
        uris = json.loads(raw)
    except (TypeError, ValueError):
        return ""
    if not isinstance(uris, list):
        return ""
    for item in uris:
        if not isinstance(item, str) or not item.strip():
            continue
        uri = item.strip()
        if uri.lower().startswith("file:///"):
            path_part = unquote(uri[8:])
            if len(path_part) >= 2 and path_part[1] == ":":
                return path_part[0].upper() + path_part[1:]
            return "/" + path_part.lstrip("/")
        return unquote(uri)
    return ""


def _format_title(base_title: str, agent_name: str, is_subagent: bool) -> str:
    title = " ".join((base_title or "").split())
    if title == "(无标题)":
        title = ""
    if is_subagent:
        tag = f"[{agent_name}]" if agent_name else "[subagent]"
        if not title:
            return tag
        if title.startswith("["):
            return title[:80]
        return f"{tag} {title}"[:80]
    return title[:80] or "(无标题)"


def _table_columns(con: sqlite3.Connection, table: str) -> set[str]:
    try:
        return {row[1] for row in con.execute(f"PRAGMA table_info({table})").fetchall()}
    except sqlite3.Error:
        return set()


def _load_summary_index(
    data_dir: Path,
) -> tuple[
    Path | None,
    dict[str, dict[str, object]],
    set[str],
    dict[str, str],
    dict[str, str],
]:
    """只读加载 conversation_summaries.db 元数据与 FTS 覆盖集合；DB 异常时优雅降级。"""
    db = _summary_db_path(data_dir)
    if not db.is_file():
        return None, {}, set(), {}, {}
    summaries: dict[str, dict[str, object]] = {}
    fts_ids: set[str] = set()
    fts_titles: dict[str, str] = {}
    fts_updated: dict[str, str] = {}
    try:
        con = _open_ro(db)
    except sqlite3.Error:
        return None, {}, set(), {}, {}
    try:
        tables = {
            row[0]
            for row in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        if "conversation_summaries" in tables:
            cols = _table_columns(con, "conversation_summaries")
            needed = {"conversation_id", "title", "preview", "last_modified_time"}
            if needed.issubset(cols):
                ws_expr = "workspace_uris" if "workspace_uris" in cols else "''"
                ag_expr = "agent_name" if "agent_name" in cols else "''"
                par_expr = "parent_conversation_id" if "parent_conversation_id" in cols else "''"
                dep_expr = "nesting_depth" if "nesting_depth" in cols else "0"
                for (
                    cid,
                    title,
                    preview,
                    last_mod,
                    ws_uris,
                    agent_name,
                    parent_id,
                    depth,
                ) in con.execute(
                    f"SELECT conversation_id, title, preview, last_modified_time, "
                    f"{ws_expr}, {ag_expr}, {par_expr}, {dep_expr} "
                    f"FROM conversation_summaries"
                ).fetchall():
                    summaries[str(cid)] = {
                        "title": str(title or ""),
                        "preview": str(preview or ""),
                        "updated_at": _clean_ts(str(last_mod or "")),
                        "cwd": _parse_workspace_uris(str(ws_uris or "")),
                        "agent_name": str(agent_name or "").strip(),
                        "is_subagent": bool(
                            (depth or 0) > 0 or str(parent_id or "").strip()
                        ),
                    }
        if "conversations_fts" in tables:
            fts_cols = _table_columns(con, "conversations_fts")
            if {"conversation_id", "chunk_index"}.issubset(fts_cols):
                ts_expr = (
                    "COALESCE(NULLIF(last_modified_time, ''), last_step_created_at)"
                    if {"last_modified_time", "last_step_created_at"}.issubset(fts_cols)
                    else (
                        "last_modified_time"
                        if "last_modified_time" in fts_cols
                        else (
                            "last_step_created_at"
                            if "last_step_created_at" in fts_cols
                            else "''"
                        )
                    )
                )
                for cid, ts_raw in con.execute(
                    f"SELECT conversation_id, MAX({ts_expr}) FROM conversations_fts "
                    f"WHERE chunk_index >= 0 GROUP BY conversation_id"
                ).fetchall():
                    if cid:
                        cid_str = str(cid)
                        fts_ids.add(cid_str)
                        cleaned_ts = _clean_ts(str(ts_raw or ""))
                        if cleaned_ts:
                            fts_updated[cid_str] = cleaned_ts
                if "title" in fts_cols:
                    for cid, title in con.execute(
                        "SELECT conversation_id, title FROM conversations_fts "
                        "WHERE chunk_index = -1 AND title != ''"
                    ).fetchall():
                        if cid and title:
                            fts_titles[str(cid)] = str(title)
    except sqlite3.Error:
        return None, {}, set(), {}, {}
    finally:
        con.close()
    return db, summaries, fts_ids, fts_titles, fts_updated


def _load_single_summary(
    db: Path, session_id: str
) -> tuple[dict[str, object] | None, bool, str, str]:
    """O(1) 单条元数据查询，用于精确 UUID 快路径；DB 异常时返回空结果。"""
    if not db.is_file():
        return None, False, "", ""
    try:
        con = _open_ro(db)
    except sqlite3.Error:
        return None, False, "", ""
    try:
        tables = {
            row[0]
            for row in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        meta = None
        if "conversation_summaries" in tables:
            cols = _table_columns(con, "conversation_summaries")
            if {"conversation_id", "title", "preview", "last_modified_time"}.issubset(cols):
                ws_expr = "workspace_uris" if "workspace_uris" in cols else "''"
                ag_expr = "agent_name" if "agent_name" in cols else "''"
                par_expr = "parent_conversation_id" if "parent_conversation_id" in cols else "''"
                dep_expr = "nesting_depth" if "nesting_depth" in cols else "0"
                row = con.execute(
                    f"SELECT title, preview, last_modified_time, {ws_expr}, "
                    f"{ag_expr}, {par_expr}, {dep_expr} "
                    f"FROM conversation_summaries WHERE conversation_id = ?",
                    (session_id,),
                ).fetchone()
                if row:
                    title, preview, last_mod, ws_uris, agent_name, parent_id, depth = row
                    meta = {
                        "title": str(title or ""),
                        "preview": str(preview or ""),
                        "updated_at": _clean_ts(str(last_mod or "")),
                        "cwd": _parse_workspace_uris(str(ws_uris or "")),
                        "agent_name": str(agent_name or "").strip(),
                        "is_subagent": bool(
                            (depth or 0) > 0 or str(parent_id or "").strip()
                        ),
                    }
        has_fts = False
        fts_title = ""
        fts_updated = ""
        if "conversations_fts" in tables:
            fts_cols = _table_columns(con, "conversations_fts")
            if {"conversation_id", "chunk_index"}.issubset(fts_cols):
                has_fts = (
                    con.execute(
                        "SELECT 1 FROM conversations_fts "
                        "WHERE conversation_id = ? AND chunk_index >= 0 LIMIT 1",
                        (session_id,),
                    ).fetchone()
                    is not None
                )
                if has_fts:
                    ts_expr = (
                        "COALESCE(NULLIF(last_modified_time, ''), last_step_created_at)"
                        if {"last_modified_time", "last_step_created_at"}.issubset(fts_cols)
                        else (
                            "last_modified_time"
                            if "last_modified_time" in fts_cols
                            else (
                                "last_step_created_at"
                                if "last_step_created_at" in fts_cols
                                else ""
                            )
                        )
                    )
                    if ts_expr:
                        urow = con.execute(
                            f"SELECT MAX({ts_expr}) FROM conversations_fts "
                            f"WHERE conversation_id = ? AND chunk_index >= 0",
                            (session_id,),
                        ).fetchone()
                        if urow and urow[0]:
                            fts_updated = _clean_ts(str(urow[0]))
                if "title" in fts_cols:
                    trow = con.execute(
                        "SELECT title FROM conversations_fts "
                        "WHERE conversation_id = ? AND chunk_index = -1 AND title != '' LIMIT 1",
                        (session_id,),
                    ).fetchone()
                    if trow:
                        fts_title = str(trow[0])
        return meta, has_fts, fts_title, fts_updated
    except sqlite3.Error:
        return None, False, "", ""
    finally:
        con.close()


def _has_other_fts_prefix(db: Path, prefix: str) -> bool:
    """检查 conversations_fts 中是否存在以 prefix 开头的其他会话 ID。"""
    if not db.is_file():
        return False
    try:
        con = _open_ro(db)
    except sqlite3.Error:
        return False
    try:
        has_tbl = (
            con.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='conversations_fts'"
            ).fetchone()
            is not None
        )
        if not has_tbl:
            return False
        escaped = prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        row = con.execute(
            "SELECT 1 FROM conversations_fts "
            "WHERE chunk_index >= 0 AND conversation_id != ? "
            "AND conversation_id LIKE ? ESCAPE '\\' LIMIT 1",
            (prefix, f"{escaped}%"),
        ).fetchone()
        return row is not None
    except sqlite3.Error:
        return False
    finally:
        con.close()


def _is_safe_id_segment(cleaned: str) -> bool:
    return bool(
        cleaned
        and cleaned not in (".", "..")
        and "/" not in cleaned
        and "\\" not in cleaned
    )


def _scan_session_dir(
    uuid_dir: Path,
    meta: dict[str, object] | None = None,
    fts_title: str = "",
) -> SessionInfo | None:
    p = uuid_dir / ".system_generated" / "logs" / "transcript_full.jsonl"
    if not p.is_file():
        return None
    date, title, model = "", "", None
    first_ts = ""
    last_ts = ""
    has_user_input = False
    first_type = ""
    first_source = ""
    try:
        with open(p, encoding="utf-8", errors="replace") as f:
            head = f.read(262144)
    except OSError:
        return None
    for line in head.splitlines():
        if not line.strip():
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(d, dict):
            continue
        if not first_type:
            first_type = str(d.get("type") or "")
            first_source = str(d.get("source") or "")
        raw_created = d.get("created_at")
        created = raw_created if isinstance(raw_created, str) else ""
        if created:
            if not first_ts:
                first_ts = created
            last_ts = created
            if not date:
                date = _local_date(created)
        if d.get("type") == "USER_INPUT":
            has_user_input = True
            raw_content = d.get("content")
            raw = raw_content if isinstance(raw_content, str) else ""
            if not title and raw:
                cleaned = _clean_user_input(raw)
                if cleaned == raw.strip() and "<" in cleaned:
                    cleaned = re.sub(r"<[^>]+>.*?</[^>]+>", "", raw, flags=re.DOTALL)
                    cleaned = re.sub(r"<[^>]+>", "", cleaned).strip()
                title = (cleaned or raw.strip()).replace("\n", " ")[:80]
            if not model and raw:
                mm = _MODEL_RE.search(raw)
                if mm:
                    model = mm.group(1).strip()
        if title and model and date:
            break
    if not date and last_ts:
        date = _local_date(last_ts)
    updated_at = mtime_iso(p) or last_ts or first_ts or ""
    if date:
        date_str = date
    elif updated_at:
        date_str = updated_at[:10]
    else:
        try:
            date_str = datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d")
        except OSError:
            date_str = ""

    is_subagent = False
    agent_name = ""
    cwd = ""
    if meta:
        is_subagent = bool(meta.get("is_subagent"))
        agent_name = str(meta.get("agent_name") or "")
        cwd = str(meta.get("cwd") or "")
        if not title:
            title = str(meta.get("title") or meta.get("preview") or "")
    elif (
        not has_user_input
        and first_type == "SYSTEM_MESSAGE"
        and first_source in ("SYSTEM_SDK", "SYSTEM")
    ):
        is_subagent = True
    if not title and fts_title:
        title = fts_title

    return SessionInfo(
        session_id=uuid_dir.name,
        path=p,
        date=date_str,
        title=_format_title(title, agent_name, is_subagent),
        model=model,
        cwd=cwd,
        updated_at=updated_at,
        is_subagent=is_subagent,
    )


def _fts_session_info(
    db: Path,
    session_id: str,
    meta: dict[str, object] | None,
    fts_title: str = "",
    fts_updated: str = "",
) -> SessionInfo:
    meta_updated = str(meta.get("updated_at") or "") if meta else ""
    updated_at = meta_updated or fts_updated
    date_str = _local_date(updated_at) if updated_at else ""
    is_subagent = bool(meta.get("is_subagent")) if meta else False
    agent_name = str(meta.get("agent_name") or "") if meta else ""
    cwd = str(meta.get("cwd") or "") if meta else ""
    raw_title = (
        (str(meta.get("title") or "") or str(meta.get("preview") or ""))
        if meta
        else ""
    ) or fts_title
    return SessionInfo(
        session_id=session_id,
        path=db,
        date=date_str,
        title=_format_title(raw_title, agent_name, is_subagent),
        model=None,
        cwd=cwd,
        updated_at=updated_at,
        is_subagent=is_subagent,
    )


def find_sessions(data_dir: Path) -> list[SessionInfo]:
    """扫描 brain 目录并融合 conversation_summaries.db 早期 FTS 会话，按时间倒序返回。"""
    out: list[SessionInfo] = []
    seen_ids: set[str] = set()
    db, summaries, fts_ids, fts_titles, fts_updated = _load_summary_index(data_dir)

    if data_dir.is_dir():
        try:
            entries = list(data_dir.iterdir())
        except OSError:
            entries = []
        for uuid_dir in entries:
            if not uuid_dir.is_dir():
                continue
            cid = uuid_dir.name
            info = _scan_session_dir(
                uuid_dir,
                meta=summaries.get(cid),
                fts_title=fts_titles.get(cid, ""),
            )
            if info is not None:
                out.append(info)
                seen_ids.add(cid)

    if db is not None:
        for cid in fts_ids:
            if cid in seen_ids:
                continue
            out.append(
                _fts_session_info(
                    db,
                    cid,
                    meta=summaries.get(cid),
                    fts_title=fts_titles.get(cid, ""),
                    fts_updated=fts_updated.get(cid, ""),
                )
            )
            seen_ids.add(cid)

    def _sort_key(s: SessionInfo) -> float:
        ts_val = _parse_ts(s.updated_at) if s.updated_at else 0.0
        if ts_val:
            return ts_val
        # 共享 .db 文件的 mtime 不代表单条老会话的时间
        if s.path.suffix == ".db":
            return 0.0
        try:
            return s.path.stat().st_mtime
        except OSError:
            return 0.0

    out.sort(key=_sort_key, reverse=True)
    return out


def has_exact_session(data_dir: Path, session_id: str) -> bool:
    """O(1) 检查完整 UUID 是否属于 Antigravity（新版 JSONL 或早期 FTS 库）。"""
    cleaned = session_id.strip()
    if not _is_safe_id_segment(cleaned):
        return False
    if (
        data_dir / cleaned / ".system_generated" / "logs" / "transcript_full.jsonl"
    ).is_file():
        return True
    db = _summary_db_path(data_dir)
    if db.is_file():
        _, has_fts, _, _ = _load_single_summary(db, cleaned)
        return has_fts
    return False


def resolve_session(data_dir: Path, prefix: str) -> SessionInfo:
    """按 session_id 前缀/尾部定位会话；精确 UUID 命中时走 O(1) 快路径。"""
    cleaned = prefix.strip()
    if _is_safe_id_segment(cleaned):
        db = _summary_db_path(data_dir)
        if data_dir.is_dir():
            direct = data_dir / cleaned
            if (direct / ".system_generated" / "logs" / "transcript_full.jsonl").is_file():
                try:
                    dirs = list(data_dir.iterdir())
                except OSError:
                    dirs = []
                has_other_prefix = any(
                    d.name != cleaned
                    and d.name.startswith(cleaned)
                    and (
                        d / ".system_generated" / "logs" / "transcript_full.jsonl"
                    ).is_file()
                    for d in dirs
                ) or _has_other_fts_prefix(db, cleaned)
                if not has_other_prefix:
                    meta, _, fts_title, _ = _load_single_summary(db, cleaned)
                    info = _scan_session_dir(direct, meta=meta, fts_title=fts_title)
                    if info is not None:
                        return info
        # 完整 UUID 直接查 FTS 索引兜底，免扫全盘
        if len(cleaned) >= 32 and db.is_file():
            meta, has_fts, fts_title, fts_updated = _load_single_summary(db, cleaned)
            if has_fts and not _has_other_fts_prefix(db, cleaned):
                return _fts_session_info(
                    db,
                    cleaned,
                    meta=meta,
                    fts_title=fts_title,
                    fts_updated=fts_updated,
                )
    return _core_resolve(find_sessions(data_dir), "antigravity", prefix)


def grep_db_candidates(data_dir: Path, needles: list[str]) -> set[str] | None:
    """对 conversation_summaries.db 中仅存于 FTS 的早期会话做 SQLite 预筛。"""
    db = _summary_db_path(data_dir)
    if not db.is_file():
        return None
    try:
        con = _open_ro(db)
        try:
            has_fts = (
                con.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='conversations_fts'"
                ).fetchone()
                is not None
            )
        finally:
            con.close()
        if not has_fts:
            return None
        return candidate_ids(
            db,
            [("conversation_id", "conversations_fts", ("user_body", "agent_body", "title"))],
            needles,
        )
    except sqlite3.Error:
        return None


def _snap_utf8_boundary(raw_bytes: bytes, pos: int) -> int:
    """将字节偏移对齐到 UTF-8 字符起始边界（跳过续字节 0x80..0xBF），避免劈开多字节字符。"""
    total = len(raw_bytes)
    pos = max(0, min(pos, total))
    while pos < total and 0x80 <= raw_bytes[pos] <= 0xBF:
        pos += 1
    return pos


def _slice_fts_steps(
    body: str,
    raw_offsets: object,
    chunk_index: int,
    kind: str,
    *,
    ts: str = "",
) -> list[tuple[int, int, int, Event]]:
    """按 conversations_fts 记录的 UTF-8 字节偏移将拼接正文还原为逐 step 事件。"""
    if not body or not body.strip():
        return []
    tag = "u" if kind == "user" else "a"
    role_rank = 0 if kind == "user" else 1
    parsed: list[tuple[int, int, int]] = []
    if raw_offsets:
        try:
            text_off = (
                raw_offsets.decode("utf-8", "replace")
                if isinstance(raw_offsets, (bytes, bytearray))
                else str(raw_offsets)
            )
            items = json.loads(text_off)
            if isinstance(items, list):
                for orig_idx, entry in enumerate(items):
                    if isinstance(entry, list) and len(entry) == 2:
                        parsed.append((int(entry[0]), int(entry[1]), orig_idx))
        except (TypeError, ValueError):
            parsed = []

    if not parsed:
        return [
            (
                chunk_index * 100000,
                chunk_index,
                role_rank,
                Event(
                    kind,
                    body.strip(),
                    ref=SourceRef(part_id=f"fts:{chunk_index}:{tag}:all"),
                    ts=ts,
                ),
            )
        ]

    # 按字节偏移升序整理，兼容乱序记录
    parsed.sort(key=lambda item: (item[1], item[2]))
    raw_bytes = body.encode("utf-8", errors="replace")
    total_len = len(raw_bytes)
    out: list[tuple[int, int, int, Event]] = []
    seen_steps: dict[int, int] = {}

    first_snapped = _snap_utf8_boundary(raw_bytes, parsed[0][1])
    if first_snapped > 0:
        lead = raw_bytes[:first_snapped].decode("utf-8", "replace").strip()
        if lead:
            lead_step = min(item[0] for item in parsed) - 1
            out.append(
                (
                    lead_step,
                    chunk_index,
                    role_rank,
                    Event(
                        kind,
                        lead,
                        ref=SourceRef(part_id=f"fts:{chunk_index}:{tag}:head"),
                        ts=ts,
                    ),
                )
            )

    for idx, (step_idx, raw_start, _orig_idx) in enumerate(parsed):
        if raw_start >= total_len:
            continue
        start = _snap_utf8_boundary(raw_bytes, raw_start)
        raw_end = parsed[idx + 1][1] if idx + 1 < len(parsed) else total_len
        end = _snap_utf8_boundary(raw_bytes, raw_end)
        if end <= start:
            continue
        seg = raw_bytes[start:end].decode("utf-8", "replace").strip()
        if not seg:
            continue
        count = seen_steps.get(step_idx, 0) + 1
        seen_steps[step_idx] = count
        part_id = (
            f"fts:{chunk_index}:{tag}:{step_idx}"
            if count == 1
            else f"fts:{chunk_index}:{tag}:{step_idx}:{count}"
        )
        out.append(
            (
                step_idx,
                chunk_index,
                role_rank,
                Event(
                    kind,
                    seg,
                    ref=SourceRef(step=str(step_idx), part_id=part_id),
                    ts=ts,
                ),
            )
        )
    return out


def _iter_fts_events(db: Path, session_id: str | None) -> list[Event]:
    if not session_id:
        raise ValueError("解析 Antigravity SQLite 历史索引需要提供 session_id")
    try:
        con = _open_ro(db)
    except sqlite3.Error:
        return []
    try:
        fts_cols = _table_columns(con, "conversations_fts")
        if not {
            "conversation_id",
            "chunk_index",
            "user_step_byte_offsets",
            "agent_step_byte_offsets",
            "user_body",
            "agent_body",
        }.issubset(fts_cols):
            return []
        ts_expr = (
            "COALESCE(NULLIF(last_step_created_at, ''), last_modified_time)"
            if {"last_step_created_at", "last_modified_time"}.issubset(fts_cols)
            else (
                "last_step_created_at"
                if "last_step_created_at" in fts_cols
                else (
                    "last_modified_time" if "last_modified_time" in fts_cols else "''"
                )
            )
        )
        rows = con.execute(
            f"SELECT chunk_index, user_step_byte_offsets, agent_step_byte_offsets, "
            f"user_body, agent_body, {ts_expr} "
            f"FROM conversations_fts "
            f"WHERE conversation_id = ? AND chunk_index >= 0 "
            f"ORDER BY chunk_index ASC",
            (session_id,),
        ).fetchall()
    except sqlite3.Error:
        return []
    finally:
        con.close()

    ordered: list[tuple[int, int, int, Event]] = []
    for chunk_index, u_off, a_off, u_body, a_body, chunk_ts in rows:
        cidx = int(chunk_index)
        ts = _clean_ts(str(chunk_ts or ""))
        u_str = (
            u_body.decode("utf-8", "replace")
            if isinstance(u_body, (bytes, bytearray))
            else str(u_body or "")
        )
        a_str = (
            a_body.decode("utf-8", "replace")
            if isinstance(a_body, (bytes, bytearray))
            else str(a_body or "")
        )
        ordered.extend(_slice_fts_steps(u_str, u_off, cidx, "user", ts=ts))
        ordered.extend(_slice_fts_steps(a_str, a_off, cidx, "assistant", ts=ts))

    ordered.sort(key=lambda item: (item[0], item[1], item[2]))
    events = [
        Event(
            "meta",
            "（来源：Antigravity FTS 历史索引；早期会话无 transcript_full.jsonl，仅保留完整用户与助手正文，不含工具调用与思考明细）",
            ref=SourceRef(part_id="fts:meta"),
        )
    ]
    events.extend(item[3] for item in ordered)
    return events


def iter_events(path: Path, session_id: str | None = None) -> list[Event]:
    if path.suffix == ".db":
        return _iter_fts_events(path, session_id)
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
            ref = SourceRef(
                line=line_no,
                step=str(d.get("step_index", ""))
                if d.get("step_index") is not None
                else "",
            )
            raw_ts = d.get("created_at")
            ts = raw_ts if isinstance(raw_ts, str) else ""
            raw_content = d.get("content")
            content_str = raw_content if isinstance(raw_content, str) else ""
            if t == "USER_INPUT":
                events.append(
                    Event("user", _clean_user_input(content_str), ref=ref, ts=ts)
                )
            elif t == "PLANNER_RESPONSE":
                if d.get("thinking"):
                    events.append(
                        Event("thinking", str(d["thinking"]), ref=ref, ts=ts)
                    )
                if d.get("content"):
                    events.append(
                        Event("assistant", str(d["content"]), ref=ref, ts=ts)
                    )
                tool_calls = d.get("tool_calls")
                for tc in tool_calls if isinstance(tool_calls, list) else []:
                    if not isinstance(tc, dict):
                        continue
                    raw_name = tc.get("name")
                    tool_name = raw_name if isinstance(raw_name, str) and raw_name else "?"
                    events.append(
                        Event(
                            "tool_call",
                            tool=tool_name,
                            args=json.dumps(tc.get("args", {}), ensure_ascii=False),
                            ref=ref,
                            ts=ts,
                        )
                    )
            elif t == "GENERIC":
                events.append(
                    Event(
                        "tool_result",
                        _clean_tool_result(content_str),
                        ref=ref,
                        ts=ts,
                    )
                )
            elif t == "CHECKPOINT":
                body = content_str.strip()
                if body:
                    events.append(
                        Event(
                            "meta",
                            "CHECKPOINT 截断摘要：\n" + body,
                            ref=ref,
                            ts=ts,
                            subtype="compaction",
                        )
                    )
                else:
                    events.append(
                        Event(
                            "meta",
                            "CHECKPOINT 截断边界（无正文）",
                            ref=ref,
                            ts=ts,
                            subtype="compaction_boundary",
                        )
                    )
            else:
                events.append(
                    Event("meta", f"未知类型 {t}：{str(d)[:120]}", ref=ref, ts=ts)
                )
    return events
