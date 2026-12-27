"""SQLite 适配器共用的只读打开与 grep 预筛。

只做“可能命中”的超集判断：JSON 原文 lower() 后含任一 needle 的会话 id。
事件级命中仍由 hub 对 iter_events 结果判定。SQLite lower() 只折叠 ASCII，
含非 ASCII 大小写字母的查询由 hub 跳过本预筛。
"""
from __future__ import annotations

import sqlite3
from pathlib import Path


def open_sqlite_ro(db: Path, *, timeout: float = 2.0) -> sqlite3.Connection:
    """安全只读打开 SQLite：URI 编码路径，无 WAL 时 immutable 防副作用。"""
    if not db.is_file():
        raise sqlite3.OperationalError(f"SQLite 数据库不存在: {db}")
    resolved = db.resolve()
    uri = resolved.as_uri() + "?mode=ro"
    has_wal = Path(f"{resolved}-wal").exists() or Path(f"{resolved}-shm").exists()
    if not has_wal:
        return sqlite3.connect(uri + "&immutable=1", uri=True, timeout=timeout)
    con = sqlite3.connect(uri, uri=True, timeout=timeout)
    try:
        con.execute("PRAGMA query_only = ON")
    except sqlite3.Error:
        con.close()
        raise
    return con


def candidate_ids(
    db: Path,
    sources: list[tuple[str, str, tuple[str, ...]]],
    needles: list[str],
) -> set[str] | None:
    """sources 为 (id 列, 表名, 文本列...)；只读打开，返回各表命中 id 的并集。

    数据库缺失、锁定或表结构异常时返回 None，由调用方安全回退到全量扫描。
    """
    if not sources or not needles:
        return set()
    try:
        con = open_sqlite_ro(db)
    except sqlite3.Error:
        return None
    try:
        selects: list[str] = []
        params: list[str] = []
        for id_col, table, columns in sources:
            if not columns:
                continue
            cond = " OR ".join(
                f"instr(lower({column}), ?) > 0" for column in columns for _ in needles
            )
            selects.append(f"SELECT {id_col} FROM {table} WHERE {cond}")
            params += [needle for _ in columns for needle in needles]
        if not selects:
            return set()
        rows = con.execute(" UNION ".join(selects), params).fetchall()
    except sqlite3.Error:
        return None
    finally:
        con.close()
    return {str(row[0]) for row in rows if row[0] is not None}
