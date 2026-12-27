"""会话定位与显示 id：所有适配器共用。

id 口径约定（三处统一）：
- list 显示「唯一最短前缀」（≥8 位），照抄即可唯一定位；同 session_id 的
  续传文件（Codex resume/fork 每次产生一个新 rollout 文件）先按最新去重；
- resolve 先按精确 ID 匹配，再按前缀匹配，无命中再按**尾部**匹配——
  digest 文件名存的是 session_id 的尾 8 位，尾部回退保证按文件名可回查；
- 命中先按 session_id 去重：只剩一个 id 时优先保留活跃目录、较新 updated_at
  或 mtime 最新的文件，不会因同 ID 多文件而误报歧义；
- 歧义报错列出各候选 id 的唯一前缀，直接可复制重试。
"""
from __future__ import annotations

from datetime import datetime


def _lcp_len(a: str, b: str) -> int:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


def unique_prefixes(session_ids: list[str], min_len: int = 8) -> list[str]:
    """每个 id 的唯一最短前缀（≥min_len；同库内不与其他 id 前缀相撞），O(N log N)。"""
    n_ids = len(session_ids)
    if n_ids == 0:
        return []
    if n_ids == 1:
        sid = session_ids[0]
        return [sid[: min(len(sid), min_len)]]

    indexed = sorted(enumerate(session_ids), key=lambda pair: pair[1])
    out = [""] * n_ids
    for pos, (orig_idx, sid) in enumerate(indexed):
        need = min_len
        if pos > 0:
            prev_sid = indexed[pos - 1][1]
            lcp = _lcp_len(sid, prev_sid)
            need = max(need, len(sid) if lcp == len(sid) else lcp + 1)
        if pos + 1 < n_ids:
            next_sid = indexed[pos + 1][1]
            lcp = _lcp_len(sid, next_sid)
            need = max(need, len(sid) if lcp == len(sid) else lcp + 1)
        out[orig_idx] = sid[: min(len(sid), need)]
    return out


def _mtime(session) -> float:
    try:
        return session.path.stat().st_mtime
    except OSError:
        return 0.0


def _updated_ts(session) -> float:
    raw = getattr(session, "updated_at", "") or ""
    if not raw:
        return 0.0
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()
    except (ValueError, OSError, OverflowError):
        return 0.0


def _session_priority(session) -> tuple[int, float, float]:
    """活跃目录优先于 archived_sessions，其后按 updated_at → mtime 比较。"""
    parts = getattr(session.path, "parts", ())
    is_active = 0 if any(part.lower() == "archived_sessions" for part in parts) else 1
    return (is_active, _updated_ts(session), _mtime(session))


def dedupe_by_id(sessions: list) -> tuple[list, int]:
    """按 session_id 去重，优先保留活跃目录且 updated_at / mtime 最新的会话文件。

    返回 (去重后的列表[保持首次出现顺序], 被合并的重复文件数)。
    优先级相同时保留先出现的。
    """
    newest: dict[str, object] = {}
    newest_rank: dict[str, tuple[int, float, float]] = {}
    order: list[str] = []
    for session in sessions:
        sid = session.session_id
        rank = _session_priority(session)
        if sid not in newest:
            newest[sid] = session
            newest_rank[sid] = rank
            order.append(sid)
        elif rank > newest_rank[sid]:
            newest[sid] = session
            newest_rank[sid] = rank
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
    exact_hits = [s for s in sessions if s.session_id == prefix]
    if exact_hits:
        return _pick_unique(exact_hits, agent, f"精确 ID {prefix!r}")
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
