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


def _first_user_line(text: str) -> str:
    """取首个真实用户行。<user_query> 包裹的是真输入，保留其内文；
    其余注入块（system-reminder/user_info 等）整体剔除。"""
    text = re.sub(r"<user_query[^>]*>(.*?)</user_query>", r"\1", text, flags=re.S)
    for tag in _DROP_TAGS:
        text = re.sub(rf"<{tag}\b[^>]*>.*?</{tag}>", "", text, flags=re.S)
    for raw in text.splitlines():
        line = raw.strip()
        if line and not line.startswith("<"):
            return line[:80]
    return ""


_INJECTED_RE = re.compile(r"^<[A-Za-z_][A-Za-z0-9_.\-]{0,60}(?:\s[^>]*)?>")


def _iso(ms) -> str:
    try:
        return datetime.fromtimestamp(int(ms) / 1000).isoformat(timespec="seconds")
    except (TypeError, ValueError, OSError):
        return ""


def _content_text(content) -> tuple[str, int]:
    """提取 message.content 文本；返回 (text, 附带的图片/其他块数)。"""
    if isinstance(content, str):
        return content.strip(), 0
    texts: list[str] = []
    extras = 0
    for block in content or []:
        if not isinstance(block, dict):
            continue
        bt = block.get("type")
        if bt in ("input_text", "output_text", "text") and block.get("text"):
            texts.append(block["text"])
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
        t = d.get("type")
        if not date and d.get("timestamp"):
            date = _iso(d["timestamp"])[:10]
        if not cwd and d.get("cwd"):
            cwd = d["cwd"]
        if t == "ai-title" and d.get("aiTitle"):
            title = d["aiTitle"].strip().replace("\n", " ")[:80]
        elif t == "reasoning" and not model:
            m = (d.get("providerData") or {}).get("requestModelName") or (
                d.get("providerData") or {}
            ).get("model")
            if m:
                model = m
        elif t == "message" and not title and d.get("role") == "user":
            text, _ = _content_text(d.get("content"))
            # 剔除 <system-reminder>/<user_query> 等成对注入块后，取首个非空行
            title = _first_user_line(text)
    return date, title, model, cwd


def find_sessions(data_dir: Path) -> list[SessionInfo]:
    out: list[SessionInfo] = []
    if not data_dir.is_dir():
        return out
    for p in data_dir.glob("*/*.jsonl"):
        if p.name.endswith(".file-rollback.ndjson"):
            continue
        sid = p.stem
        date, title, model, cwd = _scan_head(p)
        out.append(SessionInfo(
            session_id=sid,
            path=p,
            date=date,
            title=title,
            model=model or None,
            cwd=cwd,
            updated_at=mtime_iso(p),
        ))
    out.sort(key=lambda s: s.path.stat().st_mtime, reverse=True)
    return out


def resolve_session(data_dir: Path, prefix: str) -> SessionInfo:
    return _core_resolve(find_sessions(data_dir), "workbuddy", prefix)


def _select_mainline(records: list[tuple[int, dict]]) -> tuple[list[tuple[int, dict]], int]:
    """选择最后活动叶节点对应的 parentId 链（与 pi 适配器同规则）。

    无 parentId 的节点（根 message、ai-title、file-history-snapshot 等）
    始终保留；返回丢弃的侧支节点数。"""
    nodes = [
        (index, line_no, record)
        for index, (line_no, record) in enumerate(records)
        if record.get("id") and "parentId" in record
    ]
    if not nodes:
        return records, 0
    by_id = {record["id"]: record for _, _, record in nodes}
    used_as_parent = {
        record.get("parentId")
        for _, _, record in nodes
        if record.get("parentId") in by_id
    }
    leaves = [node for node in nodes if node[2]["id"] not in used_as_parent]
    if not leaves:
        return records, 0
    current = max(leaves, key=lambda node: node[0])[2]
    active_ids: set[str] = set()
    while current and current.get("id") not in active_ids:
        active_ids.add(current["id"])
        current = by_id.get(current.get("parentId"))

    selected = [
        (line_no, record)
        for line_no, record in records
        if not (record.get("id") and "parentId" in record)
        or record["id"] in active_ids
    ]
    return selected, len(nodes) - len(active_ids)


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
                events.append(Event(
                    "meta",
                    f"（无法解析的行：{line[:80]}…）",
                    ref=SourceRef(line=line_no),
                ))
                continue
            records.append((line_no, d))

    selected, dropped = _select_mainline(records)
    if dropped:
        events.append(Event(
            "meta",
            f"已按 parentId 选择最后活动主干，忽略 {dropped} 条侧支事件",
            ref="branch=main",
        ))
    for line_no, d in selected:
        t = d.get("type", "?")
        event_id = str(d.get("id") or "")
        ref = SourceRef(line=line_no, event_id=event_id[:12])
        ts = _iso(d.get("timestamp"))
        if t == "message":
            role = d.get("role")
            text, extras = _content_text(d.get("content"))
            if extras:
                text = (text + f"\n（另含 {extras} 个非文本块）").strip()
            if role == "user":
                if not text:
                    continue
                # <user_query>包裹的文本属于真实输入；其余 <tag> 开头均为注入上下文
                if text.startswith("<user_query"):
                    inner = re.sub(r"^<user_query[^>]*>|</user_query>$", "", text, flags=re.S).strip()
                    events.append(Event("user", inner, ref=ref, ts=ts))
                elif _INJECTED_RE.match(text):
                    real = _first_user_line(text)
                    if real and not real.startswith("<"):
                        events.append(Event("user", real, ref=ref, ts=ts))
                    else:
                        events.append(Event("meta", f"注入上下文(user)：{text[:120]}", ref=ref, ts=ts))
                else:
                    events.append(Event("user", text, ref=ref, ts=ts))
            elif role == "assistant":
                if text:
                    events.append(Event("assistant", text, ref=ref, ts=ts))
            elif text:
                events.append(Event("meta", f"{role} 消息：{text[:120]}", ref=ref, ts=ts))
        elif t == "reasoning":
            parts = [
                b["text"]
                for b in d.get("rawContent") or []
                if isinstance(b, dict) and b.get("type") == "reasoning_text" and b.get("text")
            ]
            if parts:
                events.append(Event("thinking", "\n".join(parts).strip(), ref=ref, ts=ts))
        elif t == "function_call":
            args = d.get("arguments")
            if not isinstance(args, str):
                args = json.dumps(args, ensure_ascii=False)
            events.append(Event(
                "tool_call",
                tool=d.get("name") or "?",
                args=args,
                ref=ref,
                ts=ts,
            ))
        elif t == "function_call_result":
            output = d.get("output")
            if isinstance(output, dict):
                text = str(output.get("text") or "")
            else:
                text = str(output or "")
            status = d.get("status") or ""
            events.append(Event(
                "tool_result",
                text,
                tool=d.get("name") or "",
                ref=ref,
                ts=ts,
                status=status,
                error=text if status not in ("", "completed") else "",
            ))
        elif t == "ai-title":
            events.append(Event(
                "meta", f"会话标题: {d.get('aiTitle', '')}", ref=ref, ts=ts
            ))
        elif t == "file-history-snapshot":
            backups = (d.get("snapshot") or {}).get("trackedFileBackups") or {}
            events.append(Event(
                "meta", f"file-history-snapshot（{len(backups)} 个文件备份）", ref=ref, ts=ts
            ))
        elif t == "resend-fork-notice":
            events.append(Event(
                "meta",
                f"会话分叉：编辑重发了消息 {d.get('editedUserItemId', '')[:12]}",
                ref=ref,
                ts=ts,
            ))
        else:
            events.append(Event("meta", f"{t}: {str(d)[:120]}", ref=ref, ts=ts))
    return events
