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
        if not date and d.get("timestamp"):
            date = d["timestamp"][:10]
        if d.get("type") == "session":
            cwd = d.get("cwd", "")
        if d.get("type") == "model_change" and d.get("modelId"):
            model = f"{d.get('provider', '')}/{d['modelId']}"
        if d.get("type") == "message" and not title:
            msg = d.get("message", {})
            if msg.get("role") == "user":
                for b in msg.get("content") or []:
                    if b.get("type") == "text" and b.get("text", "").strip():
                        title = b["text"].strip().replace("\n", " ")[:80]
                        break
    return date, title, model, cwd


def find_sessions(data_dir: Path, cwd: str | None = None) -> list[SessionInfo]:
    """列出会话（按文件 mtime 倒序）；cwd 给定时按 slug 目录过滤。"""
    out: list[SessionInfo] = []
    if not data_dir.is_dir():
        return out
    for slug_dir in data_dir.iterdir():
        if not slug_dir.is_dir():
            continue
        if cwd and cwd.replace("\\", "/").lower().rstrip("/").replace(" ", "-") not in slug_dir.name.lower():
            # slug 规则不保证精确匹配，宽松包含即可
            if slug_dir.name.lower().replace("--", "").replace("-", "") not in \
               cwd.replace("\\", "/").lower().replace(" ", "").replace("/", ""):
                continue
        for p in slug_dir.glob("*.jsonl"):
            sid = p.name.rsplit("_", 1)[-1].removesuffix(".jsonl")
            date, title, model, cw = _scan_head(p)
            out.append(SessionInfo(
                session_id=sid,
                path=p,
                date=date or "",
                title=title,
                model=model or None,
                cwd=cw,
                updated_at=mtime_iso(p),
            ))
    out.sort(key=lambda s: s.path.stat().st_mtime, reverse=True)
    return out


def resolve_session(data_dir: Path, prefix: str, cwd: str | None = None) -> SessionInfo:
    return _core_resolve(find_sessions(data_dir, cwd), "pi", prefix)


def _select_mainline(
    records: list[tuple[int, dict]],
) -> tuple[list[tuple[int, dict]], int]:
    """选择最后活动叶节点对应的 parentId 链，并返回丢弃的侧支数。"""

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
            ts = d.get("timestamp", "")
            if t == "session":
                events.append(Event("meta", f"session v{d.get('version')} cwd={d.get('cwd', '')}", ref=ref, ts=ts))
            elif t == "model_change":
                events.append(Event("meta", f"模型切换: {d.get('provider', '')}/{d.get('modelId', '')}", ref=ref, ts=ts))
            elif t == "compaction":
                events.append(Event("meta", "压缩摘要：\n" + (d.get("summary") or "").strip(), ref=ref, ts=ts))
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
                events.append(Event(
                    "meta",
                    f"压缩摘要（{custom_type}）：\n{value}",
                    ref=ref,
                    ts=ts,
                ))
            elif t == "message":
                msg = d.get("message", {})
                role = msg.get("role")
                text_blocks: list[str] = []
                for b in msg.get("content") or []:
                    bt = b.get("type")
                    if bt == "text" and b.get("text"):
                        text_blocks.append(b["text"])
                    elif bt == "thinking" and b.get("thinking"):
                        events.append(Event("thinking", b["thinking"], ref=ref, ts=ts))
                    elif bt == "toolCall":
                        events.append(Event(
                            "tool_call",
                            tool=b.get("name", "?"),
                            args=json.dumps(b.get("arguments", {}), ensure_ascii=False),
                            ref=ref, ts=ts,
                        ))
                text = "\n".join(text_blocks).strip()
                if role == "user":
                    events.append(Event("user", text, ref=ref, ts=ts))
                elif role == "assistant" and text:
                    events.append(Event("assistant", text, ref=ref, ts=ts))
                elif role == "toolResult" and text:
                    events.append(Event("tool_result", text, ref=ref, ts=ts))
                elif not text and not any(b.get("type") in ("thinking", "toolCall") for b in msg.get("content") or []):
                    events.append(Event("meta", f"{role} 空消息", ref=ref, ts=ts))
            else:
                events.append(Event("meta", f"{t}: {str(d)[:120]}", ref=ref, ts=ts))
    return events
