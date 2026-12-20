"""所有适配器共享的会话元数据模型。

字段口径（所有适配器统一）：
- ``date``       会话开始日期 YYYY-MM-DD（首条记录的时间）
- ``updated_at`` 最后互动时间（ISO 文本，可含时区后缀）；list 的排序、
                 显示与 --since/--until 过滤以此为准，缺失时回退 date/mtime
"""
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass
class SessionInfo:
    session_id: str
    path: Path
    date: str = ""
    title: str = ""
    model: str | None = None
    cwd: str = ""
    updated_at: str = ""
    thread_id: str = ""
    is_subagent: bool = False


def mtime_iso(path: Path) -> str:
    """文件 mtime → 本地 ISO 秒级时间。

    JSONL 会话文件是追加写，mtime ≈ 最后一次互动；作为 updated_at 的
    零成本口径（find_sessions 已在做 stat 排序）。
    """
    try:
        return datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds")
    except OSError:
        return ""
