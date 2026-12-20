"""会话定位与显示 id：所有适配器共用。

id 口径约定（三处统一）：
- list 显示「唯一最短前缀」（≥8 位），照抄即可唯一定位；同 session_id 的
  续传文件（Codex resume/fork 每次产生一个新 rollout 文件）先按最新去重；
- resolve 先按前缀匹配（含精确命中），无命中再按**尾部**匹配——
  digest 文件名存的是 session_id 的尾 8 位，尾部回退保证按文件名可回查；
- 命中先按 session_id 去重：只剩一个 id 时直接取 mtime 最新的文件（resume
  链的最新文件即该线程当前状态），不会因同 ID 多文件而误报歧义；
- 歧义报错列出各候选 id 的唯一前缀，直接可复制重试。
"""
from __future__ import annotations


def unique_prefixes(session_ids: list[str], min_len: int = 8) -> list[str]:
    """每个 id 的唯一最短前缀（≥min_len；同库内不与其他 id 前缀相撞）。"""
    out: list[str] = []
    for i, sid in enumerate(session_ids):
        n = min_len
        while n < len(sid) and any(
            other.startswith(sid[:n]) for j, other in enumerate(session_ids) if j != i
        ):
            n += 1
        out.append(sid[:n])
    return out


def _mtime(session) -> float:
    try:
        return session.path.stat().st_mtime
    except OSError:
        return 0.0


def dedupe_by_id(sessions: list) -> tuple[list, int]:
    """按 session_id 去重，保留 mtime 最新的会话文件。

    返回 (去重后的列表[保持首次出现顺序], 被合并的重复文件数)。
    mtime 相同（如测试用的假路径）时保留先出现的。
    """
    newest: dict[str, object] = {}
    order: list[str] = []
    for session in sessions:
        sid = session.session_id
        if sid not in newest:
            newest[sid] = session
            order.append(sid)
        elif _mtime(session) > _mtime(newest[sid]):
            newest[sid] = session
    return [newest[sid] for sid in order], len(sessions) - len(order)


def _pick_unique(hits: list, agent: str, label: str):
    """命中集合里定位唯一 id：同 ID 多文件取最新；多个不同 id 报可复制歧义。"""
    unique, _duplicates = dedupe_by_id(hits)
    if len(unique) == 1:
        return unique[0]
    ups = unique_prefixes([session.session_id for session in unique])
    raise ValueError(
        f"{agent}: {label}命中 {len(unique)} 个会话，请改用其一: " + " / ".join(ups)
    )


def resolve_session(sessions: list, agent: str, prefix: str):
    """在 sessions（find_sessions 结果）里定位会话；命中歧义/未命中抛 ValueError。"""
    prefix = prefix.strip()
    if prefix.startswith("codex://threads/"):
        prefix = prefix.removeprefix("codex://threads/").rstrip("/")
    if not prefix:
        raise ValueError(f"{agent}: 会话前缀为空")
    hits = [s for s in sessions if s.session_id.startswith(prefix)]
    if hits:
        return _pick_unique(hits, agent, f"前缀 {prefix!r}")
    # 尾部回退：digest 文件名 = session_id 尾 8 位，允许按文件名回查
    tail_hits = [s for s in sessions if s.session_id.endswith(prefix)]
    if tail_hits:
        return _pick_unique(tail_hits, agent, f"{prefix!r} 作为前缀无命中，作尾部匹配")
    # M5 的 Codex list 曾只显示 UUID 最后一段的前 8 位；保留唯一片段
    # 回查兼容，但短于 8 位不做模糊匹配。
    fragment_hits = [
        s for s in sessions if len(prefix) >= 8 and prefix in s.session_id
    ]
    if fragment_hits:
        return _pick_unique(fragment_hits, agent, f"片段 {prefix!r}")
    raise ValueError(f"{agent}: 无会话匹配 {prefix!r}（前缀、尾部或唯一片段）")
