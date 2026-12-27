"""归一化事件模型：所有 agent 适配器统一输出 Event。"""
from dataclasses import dataclass


@dataclass(frozen=True)
class SourceRef:
    """可机器复核的源定位。

    JSONL 优先使用 ``line``；SQLite 使用完整 ``part_id``。其他字段用于人工
    辨认，但不替代精确定位字段。
    """

    line: int | None = None
    step: str = ""
    event_id: str = ""
    message: str = ""
    part_id: str = ""

    def __str__(self) -> str:
        bits: list[str] = []
        if self.line is not None:
            bits.append(f"line={self.line}")
        if self.step:
            bits.append(f"step={self.step}")
        if self.event_id:
            bits.append(f"id={self.event_id}")
        if self.message:
            bits.append(f"msg={self.message}")
        if self.part_id:
            bits.append(f"part={self.part_id}")
        return " ".join(bits) or "ref=?"


def ref_text(ref: SourceRef | str) -> str:
    """兼容旧适配器/旧测试，把引用统一渲染成字符串。"""

    return str(ref) if ref else "ref=?"


def ref_matches(ref: SourceRef | str, query: str) -> bool:
    """查询可传完整 ref，也可只传其中一个 token（如 ``line=42``）。"""

    rendered = ref_text(ref)
    query = query.strip()
    if not query:
        return False
    if rendered == query:
        return True
    wanted = set(query.split())
    return wanted.issubset(set(rendered.split()))


@dataclass
class Event:
    """一条归一化事件。

    kind:
      user        用户请求（text=全文）
      assistant   模型正文（text）
      thinking    模型 reasoning（默认不进 digest，需显式 opt-in）
      tool_call   工具调用（tool=名称, args=参数摘要）
      tool_result 工具结果/验证证据（text）
      meta        会话元信息（CHECKPOINT / 模型切换等）

    ref:   精确源定位；JSONL 至少含 line，SQLite 至少含 part
    ts:    ISO 时间戳（源提供才有）
    """
    kind: str
    text: str = ""
    tool: str = ""
    args: str = ""
    ref: SourceRef | str = ""
    ts: str = ""
    # 工具执行状态与错误信息（源提供才有；opencode/zcode 的 state.status/state.error）
    status: str = ""
    error: str = ""
    # 结构化子类型（如 meta 事件的 compaction / compaction_boundary / compaction_encrypted / observation）
    subtype: str = ""


KINDS = ("user", "assistant", "thinking", "tool_call", "tool_result", "meta")

_LEGACY_COMPACTION_PREFIXES = (
    "CHECKPOINT 截断摘要：",
    "CHECKPOINT ",
    "压缩摘要：",
)


def is_compaction_event(event: Event) -> bool:
    """判断事件是否为携带可读正文的压缩摘要节点（结构化 subtype 优先）。"""

    if event.subtype == "compaction":
        return True
    if event.subtype:
        return False
    if event.kind != "meta":
        return False
    text = (event.text or "").lstrip()
    return text.startswith(_LEGACY_COMPACTION_PREFIXES)
