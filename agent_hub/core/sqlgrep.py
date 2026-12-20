"""SQLite 适配器共用的 grep 预筛。

只做“可能命中”的超集判断：JSON 原文 lower() 后含任一 needle 的会话 id。
事件级命中仍由 hub 对 iter_events 结果判定。SQLite lower() 只折叠 ASCII，
含非 ASCII 大小写字母的查询由 hub 跳过本预筛。
"""
from __future__ import annotations

import sqlite3
from pathlib import Path


def candidate_ids(
    db: Path,
    sources: list[tuple[str, str, tuple[str, ...]]],
    needles: list[str],
) -> set[str]:
    """sources 为 (id 列, 表名, 文本列...)；只读打开，返回各表命中 id 的并集。"""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        selects: list[str] = []
        params: list[str] = []
        for id_col, table, columns in sources:
            cond = " OR ".join(
                f"instr(lower({column}), ?) > 0" for column in columns for _ in needles
            )
            selects.append(f"SELECT {id_col} FROM {table} WHERE {cond}")
            params += [needle for _ in columns for needle in needles]
        rows = con.execute(" UNION ".join(selects), params).fetchall()
    finally:
        con.close()
    return {str(row[0]) for row in rows if row[0] is not None}
