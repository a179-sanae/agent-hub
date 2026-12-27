"""pi 适配器。

源：~/.pi/agent/sessions/<cwd-slug>/<timestamp>_<uuid>.jsonl（v3）
行类型：
  session    {id, version, timestamp, cwd}          → meta
  model_change {provider, modelId}                  → meta
  message    message.role ∈ user/assistant/toolResult → user / thinking+tool_call+assistant / tool_result
             content 块：text / thinking / toolCall{name, arguments}
  compaction {summary}                              → meta（压缩摘要，内容有价值）
  其余（session_info/custom/thinking_level_change） → meta 简述

分支说明：v3 用 parentId 链成树；选择文件中最后写入的叶节点并回溯主干，
废弃侧支不进入 digest。
"""
from __future__ import annotations

import json
from pathlib import Path

from agent_hub.core.events import Event, SourceRef
from agent_hub.core.resolve import resolve_session as _core_resolve
from agent_hub.core.session import SessionInfo, mtime_iso


def _scan_head(p: Path, limit: int = 131072) -> tuple[str, str, str, str]:
    """有界扫描：(date, title, model, cwd)。"""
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
        raw_ts = d.get("timestamp")
        if not date and isinstance(raw_ts, str) and raw_ts:
            date = raw_ts[:10]
        t = d.get("type")
        if t == "session" and isinstance(d.get("cwd"), str):
            cwd = d["cwd"]
        if t == "model_change" and isinstance(d.get("modelId"), str) and d["modelId"]:
            provider = d.get("provider") if isinstance(d.get("provider"), str) else ""
            model = f"{provider}/{d['modelId']}"
        if t == "message" and not title:
            msg = d.get("message")
            if isinstance(msg, dict) and msg.get("role") == "user":
                content = msg.get("content")
                if isinstance(content, str) and content.strip():
                    title = content.strip().replace("\n", " ")[:80]
                elif isinstance(content, list):
                    for b in content:
                        if (
                            isinstance(b, dict)
                            and b.get("type") == "text"
                            and isinstance(b.get("text"), str)
                            and b["text"].strip()
                        ):
                            title = b["text"].strip().replace("\n", " ")[:80]
                            break
    return date, title, model, cwd


def _safe_mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def find_sessions(data_dir: Path, cwd: str | None = None) -> list[SessionInfo]:
    """列出会话（按文件 mtime 倒序）；cwd 给定时按 slug 目录过滤。"""
    out: list[SessionInfo] = []
    if not data_dir.is_dir():
        return out
    try:
        slug_dirs = list(data_dir.iterdir())
    except OSError:
        return out
    for slug_dir in slug_dirs:
        if not slug_dir.is_dir():
            continue
        if (
            cwd
            and cwd.replace("\\", "/").lower().rstrip("/").replace(" ", "-")
            not in slug_dir.name.lower()
            and slug_dir.name.lower().replace("--", "").replace("-", "")
            not in cwd.replace("\\", "/").lower().replace(" ", "").replace("/", "")
        ):
            continue
        for p in slug_dir.glob("*.jsonl"):
            if not p.is_file():
                continue
            sid = p.name.rsplit("_", 1)[-1].removesuffix(".jsonl")
            date, title, model, cw = _scan_head(p)
            out.append(
                SessionInfo(
                    session_id=sid,
                    path=p,
                    date=date or "",
                    title=title,
                    model=model or None,
                    cwd=cw,
                    updated_at=mtime_iso(p),
                )
            )
    out.sort(key=lambda s: _safe_mtime(s.path), reverse=True)
    return out


def resolve_session(data_dir: Path, prefix: str, cwd: str | None = None) -> SessionInfo:
    return _core_resolve(find_sessions(data_dir, cwd), "pi", prefix)


def _select_mainline(
    records: list[tuple[int, dict]],
) -> tuple[list[tuple[int, dict]], int, int | None]:
    """选择最后活动叶节点对应的 parentId 链，并返回 (主干记录, 丢弃侧支数, 叶节点行号)。"""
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
        raw_ts = d.get("timestamp")
        ts = raw_ts if isinstance(raw_ts, str) else ""
        if t == "session":
            events.append(
                Event(
                    "meta",
                    f"session v{d.get('version')} cwd={d.get('cwd', '')}",
                    ref=ref,
                    ts=ts,
                )
            )
        elif t == "model_change":
            events.append(
                Event(
                    "meta",
                    f"模型切换: {d.get('provider', '')}/{d.get('modelId', '')}",
                    ref=ref,
                    ts=ts,
                )
            )
        elif t == "compaction":
            summary = d.get("summary")
            summary_text = summary.strip() if isinstance(summary, str) else str(summary or "").strip()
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
                        "compaction（无摘要正文）",
                        ref=ref,
                        ts=ts,
                        subtype="compaction_boundary",
                    )
                )
        elif t == "custom" and d.get("customType") in {
            "om.observations.recorded",
            "om.reflections.recorded",
        }:
            custom_type = d["customType"]
            data = d.get("data") or {}
            key = (
                "observations"
                if custom_type == "om.observations.recorded"
                else "reflections"
            )
            value = data.get(key, data) if isinstance(data, dict) else data
            if not isinstance(value, str):
                value = json.dumps(value, ensure_ascii=False)
            events.append(
                Event(
                    "meta",
                    f"压缩摘要（{custom_type}）：\n{value}",
                    ref=ref,
                    ts=ts,
                    subtype="observation",
                )
            )
        elif t == "message":
            msg = d.get("message")
            if not isinstance(msg, dict):
                events.append(Event("meta", f"message 格式异常：{str(msg)[:80]}", ref=ref, ts=ts))
                continue
            role = msg.get("role")
            content = msg.get("content")
            text_blocks: list[str] = []
            emitted_rich = False
            if isinstance(content, str):
                if content:
                    text_blocks.append(content)
            elif isinstance(content, list):
                for b in content:
                    if not isinstance(b, dict):
                        continue
                    bt = b.get("type")
                    if bt == "text":
                        raw_text = b.get("text")
                        if isinstance(raw_text, str) and raw_text:
                            text_blocks.append(raw_text)
                    elif bt == "thinking":
                        thinking = b.get("thinking")
                        if isinstance(thinking, str) and thinking:
                            events.append(Event("thinking", thinking, ref=ref, ts=ts))
                            emitted_rich = True
                    elif bt == "toolCall":
                        raw_name = b.get("name")
                        tool_name = raw_name if isinstance(raw_name, str) and raw_name else "?"
                        events.append(
                            Event(
                                "tool_call",
                                tool=tool_name,
                                args=json.dumps(b.get("arguments", {}), ensure_ascii=False),
                                ref=ref,
                                ts=ts,
                            )
                        )
                        emitted_rich = True
            text = "\n".join(text_blocks).strip()
            if role == "user":
                events.append(Event("user", text, ref=ref, ts=ts))
            elif role == "assistant" and text:
                events.append(Event("assistant", text, ref=ref, ts=ts))
            elif role == "toolResult":
                is_err = bool(msg.get("isError"))
                raw_tool = msg.get("toolName")
                tool_name = raw_tool if isinstance(raw_tool, str) else ""
                if text or is_err:
                    events.append(
                        Event(
                            "tool_result",
                            text or "（工具失败）",
                            tool=tool_name,
                            ref=ref,
                            ts=ts,
                            status="error" if is_err else "",
                            error=(text or "toolResult isError") if is_err else "",
                        )
                    )
                elif not emitted_rich:
                    events.append(Event("meta", f"{role} 空消息", ref=ref, ts=ts))
            elif not text and not emitted_rich:
                events.append(Event("meta", f"{role} 空消息", ref=ref, ts=ts))
            elif text:
                events.append(Event("meta", f"{role}: {text[:120]}", ref=ref, ts=ts))
        else:
            events.append(Event("meta", f"{t}: {str(d)[:120]}", ref=ref, ts=ts))
    return events
