"""workbuddy 适配器（WorkBuddy AI / CodeBuddy，腾讯，桌面+CLI）。

源：~/.workbuddy-ai/projects/<cwd-slug>/<session-uuid>.jsonl
  旁文件：<uuid>.meta.json（hostKind/acpConnectionId）、<uuid>.file-rollback.ndjson（改前备份）

行类型：
  message               role=user/assistant；content 为 list（input_text/output_text/
                        image_blob_ref）或 str（<user_query> 包裹的用户输入）
  reasoning             rawContent[].reasoning_text → thinking；providerData.model → 模型名
  function_call         name + arguments(JSON str) → tool_call；id 与结果的 parentId 对齐
  function_call_result  name + status + output{type,text} → tool_result（保留 status/error）
  ai-title              aiTitle → 会话标题（可能多条，取最新）
  file-history-snapshot / resend-fork-notice → meta 简述

分支说明：事件以 id/parentId 成链，编辑回退会产生侧支（resend-fork-notice
标记 editedUserItemId）。与 pi 相同：选择文件中最后写入的叶节点回溯主干，
废弃侧支不进 digest。根 message 通常无 parentId，作为主干起点。
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

from agent_hub.core.events import Event, SourceRef
from agent_hub.core.resolve import resolve_session as _core_resolve
from agent_hub.core.session import SessionInfo, mtime_iso

_DROP_TAGS = (
    "system-reminder",
    "additional_data",
    "identity_context",
    "user_info",
    "user-context",
)

_USER_QUERY_RE = re.compile(r"<user_query[^>]*>(.*?)</user_query>", re.DOTALL)
_INJECTED_RE = re.compile(r"^<[A-Za-z_][A-Za-z0-9_.\-]{0,60}(?:\s[^>]*)?>")
_ERROR_STATUSES = frozenset({"error", "failed", "incomplete", "cancelled", "canceled", "timeout"})


def _clean_user_text(raw: str) -> tuple[str, bool]:
    """提取完整真实用户输入，返回 (清洗后全文, 是否为纯注入上下文)。

    <user_query> 包裹的是完整真实输入（可能紧跟在 <system-reminder> 之后），
    保留全部多行正文而不截断；无 <user_query> 时剔除已知注入块。
    """
    trimmed = raw.strip()
    if not trimmed:
        return "", False
    queries = [m.strip() for m in _USER_QUERY_RE.findall(trimmed) if m.strip()]
    if queries:
        return "\n\n".join(queries), False

    cleaned = trimmed
    for tag in _DROP_TAGS:
        cleaned = re.sub(
            rf"<{tag}\b[^>]*>.*?</{tag}>", "", cleaned, flags=re.DOTALL
        )
    cleaned = cleaned.strip()
    if not cleaned:
        return trimmed, True
    if _INJECTED_RE.match(trimmed) and _INJECTED_RE.match(cleaned):
        return trimmed, True
    return cleaned, False


def _first_user_line(text: str) -> str:
    """仅用于列表标题摘要：提取清洗后用户输入的首个非空行（≤80 字符）。"""
    cleaned, is_injected = _clean_user_text(text)
    if is_injected:
        return ""
    for raw in cleaned.splitlines():
        line = raw.strip()
        if line and not line.startswith("<"):
            return line[:80]
    return ""


def _iso(ms) -> str:
    if isinstance(ms, str):
        text = ms.strip()
        if not text:
            return ""
        if "-" in text and ("T" in text or " " in text or len(text) == 10):
            return text
        ms = text
    try:
        return datetime.fromtimestamp(int(ms) / 1000).isoformat(timespec="seconds")
    except (TypeError, ValueError, OSError, OverflowError):
        return ""


def _content_text(content) -> tuple[str, int]:
    """提取 message.content 文本；返回 (text, 附带的图片/其他块数)。"""
    if isinstance(content, str):
        return content.strip(), 0
    if not isinstance(content, list):
        return "", 0
    texts: list[str] = []
    extras = 0
    for block in content:
        if not isinstance(block, dict):
            continue
        bt = block.get("type")
        raw_text = block.get("text")
        if bt in ("input_text", "output_text", "text") and isinstance(raw_text, str) and raw_text:
            texts.append(raw_text)
        elif bt:
            extras += 1
    return "\n".join(texts).strip(), extras


def _scan_head(p: Path, limit: int = 131072) -> tuple[str, str, str, str]:
    """有界扫描：(date, title, model, cwd)。ai-title 不在头部时也由首个用户文本兜底。"""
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
        if not isinstance(d, dict):
            continue
        t = d.get("type")
        if not date and d.get("timestamp") is not None:
            iso = _iso(d.get("timestamp"))
            if iso:
                date = iso[:10]
        raw_cwd = d.get("cwd")
        if not cwd and isinstance(raw_cwd, str) and raw_cwd:
            cwd = raw_cwd
        if t == "ai-title" and isinstance(d.get("aiTitle"), str) and d["aiTitle"].strip():
            title = d["aiTitle"].strip().replace("\n", " ")[:80]
        elif t == "reasoning" and not model:
            pdata = d.get("providerData")
            if isinstance(pdata, dict):
                m = pdata.get("requestModelName") or pdata.get("model")
                if isinstance(m, str) and m:
                    model = m
        elif t == "message" and not title and d.get("role") == "user":
            text, _ = _content_text(d.get("content"))
            title = _first_user_line(text)
    return date, title, model, cwd


def _safe_mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def find_sessions(data_dir: Path) -> list[SessionInfo]:
    out: list[SessionInfo] = []
    if not data_dir.is_dir():
        return out
    for p in data_dir.glob("*/*.jsonl"):
        if not p.is_file():
            continue
        sid = p.stem
        date, title, model, cwd = _scan_head(p)
        out.append(
            SessionInfo(
                session_id=sid,
                path=p,
                date=date,
                title=title,
                model=model or None,
                cwd=cwd,
                updated_at=mtime_iso(p),
            )
        )
    out.sort(key=lambda s: _safe_mtime(s.path), reverse=True)
    return out


def resolve_session(data_dir: Path, prefix: str) -> SessionInfo:
    return _core_resolve(find_sessions(data_dir), "workbuddy", prefix)


def _select_mainline(
    records: list[tuple[int, dict]],
) -> tuple[list[tuple[int, dict]], int, int | None]:
    """选择最后活动叶节点对应的 parentId 链（与 pi 适配器同规则）。

    无 parentId 的节点（根 message、ai-title、file-history-snapshot 等）
    始终保留；返回 (主干记录, 丢弃侧支数, 选中叶节点行号)。"""
    nodes = [
        (index, line_no, record)
        for index, (line_no, record) in enumerate(records)
        if isinstance(record.get("id"), (str, int))
        and record.get("id") != ""
        and "parentId" in record
    ]
    if not nodes:
        return records, 0, None
    by_id = {record["id"]: record for _, _, record in nodes}
    used_as_parent = {
        record.get("parentId")
        for _, _, record in nodes
        if isinstance(record.get("parentId"), (str, int))
        and record.get("parentId") in by_id
    }
    leaves = [node for node in nodes if node[2]["id"] not in used_as_parent]
    if not leaves:
        return records, 0, None
    chosen_leaf = max(leaves, key=lambda node: node[0])
    leaf_line_no = chosen_leaf[1]
    current: dict | None = chosen_leaf[2]
    active_ids: set[str | int] = set()
    while current and current.get("id") not in active_ids:
        active_ids.add(current["id"])
        parent_id = current.get("parentId")
        current = by_id.get(parent_id) if isinstance(parent_id, (str, int)) else None

    selected = [
        (line_no, record)
        for line_no, record in records
        if not (
            isinstance(record.get("id"), (str, int))
            and record.get("id") != ""
            and "parentId" in record
        )
        or record["id"] in active_ids
    ]
    return selected, len(nodes) - len(active_ids), leaf_line_no


def iter_events(path: Path, session_id: str | None = None) -> list[Event]:
    events: list[Event] = []
    records: list[tuple[int, dict]] = []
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
            records.append((line_no, d))

    selected, dropped, leaf_line_no = _select_mainline(records)
    if dropped:
        events.append(
            Event(
                "meta",
                f"已按 parentId 选择最后活动主干，忽略 {dropped} 条侧支事件",
                ref=SourceRef(line=leaf_line_no, part_id="branch:main"),
            )
        )
    for line_no, d in selected:
        t = d.get("type") or "?"
        event_id = str(d.get("id") or "")
        ref = SourceRef(line=line_no, event_id=event_id[:12])
        ts = _iso(d.get("timestamp"))
        if t == "message":
            role = d.get("role")
            raw_text, extras = _content_text(d.get("content"))
            extra_note = f"（另含 {extras} 个非文本块）" if extras else ""
            if bool(d.get("isCompactSummary")) and raw_text:
                events.append(
                    Event(
                        "meta",
                        "压缩摘要：\n" + raw_text,
                        ref=ref,
                        ts=ts,
                        subtype="compaction",
                    )
                )
                continue
            if role == "user":
                if not raw_text and not extra_note:
                    continue
                if raw_text:
                    cleaned, is_injected = _clean_user_text(raw_text)
                    if is_injected:
                        meta_body = f"注入上下文(user)：{raw_text[:120]}"
                        if extra_note:
                            meta_body = f"{meta_body}\n{extra_note}"
                        events.append(Event("meta", meta_body, ref=ref, ts=ts))
                    else:
                        user_body = (
                            f"{cleaned}\n{extra_note}".strip()
                            if extra_note
                            else cleaned
                        )
                        events.append(Event("user", user_body, ref=ref, ts=ts))
                else:
                    events.append(Event("user", extra_note, ref=ref, ts=ts))
            elif role == "assistant":
                body = f"{raw_text}\n{extra_note}".strip() if extra_note else raw_text
                if body:
                    events.append(Event("assistant", body, ref=ref, ts=ts))
            else:
                body = f"{raw_text}\n{extra_note}".strip() if extra_note else raw_text
                if body:
                    events.append(Event("meta", f"{role} 消息：{body[:120]}", ref=ref, ts=ts))
        elif t == "reasoning":
            raw_content = d.get("rawContent")
            parts = [
                b["text"]
                for b in (raw_content if isinstance(raw_content, list) else [])
                if isinstance(b, dict)
                and b.get("type") == "reasoning_text"
                and isinstance(b.get("text"), str)
                and b["text"]
            ]
            if parts:
                events.append(Event("thinking", "\n".join(parts).strip(), ref=ref, ts=ts))
        elif t == "function_call":
            args = d.get("arguments")
            if not isinstance(args, str):
                args = json.dumps(args, ensure_ascii=False)
            tool_name = d.get("name")
            events.append(
                Event(
                    "tool_call",
                    tool=tool_name if isinstance(tool_name, str) and tool_name else "?",
                    args=args,
                    ref=ref,
                    ts=ts,
                )
            )
        elif t == "function_call_result":
            output = d.get("output")
            text = (
                str(output.get("text") or "")
                if isinstance(output, dict)
                else str(output or "")
            )
            raw_status = d.get("status")
            status = str(raw_status or "")
            is_err = status.lower() in _ERROR_STATUSES
            tool_name = d.get("name")
            events.append(
                Event(
                    "tool_result",
                    text,
                    tool=tool_name if isinstance(tool_name, str) else "",
                    ref=ref,
                    ts=ts,
                    status=status,
                    error=text if is_err else "",
                )
            )
        elif t == "ai-title":
            events.append(
                Event("meta", f"会话标题: {d.get('aiTitle') or ''}", ref=ref, ts=ts)
            )
        elif t == "file-history-snapshot":
            snap = d.get("snapshot")
            backups = snap.get("trackedFileBackups") if isinstance(snap, dict) else None
            count = len(backups) if isinstance(backups, dict) else 0
            events.append(
                Event(
                    "meta",
                    f"file-history-snapshot（{count} 个文件备份）",
                    ref=ref,
                    ts=ts,
                )
            )
        elif t == "resend-fork-notice":
            edited_id = str(d.get("editedUserItemId") or "")[:12]
            events.append(
                Event(
                    "meta",
                    f"会话分叉：编辑重发了消息 {edited_id}",
                    ref=ref,
                    ts=ts,
                )
            )
        elif t == "compaction":
            raw_summary = d.get("summary") or d.get("text")
            summary_text = (
                raw_summary.strip()
                if isinstance(raw_summary, str)
                else _content_text(d.get("content"))[0]
            )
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
                        "compaction_boundary",
                        ref=ref,
                        ts=ts,
                        subtype="compaction_boundary",
                    )
                )
        else:
            events.append(Event("meta", f"{t}: {str(d)[:120]}", ref=ref, ts=ts))
    return events
