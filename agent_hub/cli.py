"""agent-hub 命令行入口。"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from agent_hub import __version__
from agent_hub.core import redact
from agent_hub.core.digest import (
    build_checkpoint_summary,
    build_digest,
    extract_file_refs,
)
from agent_hub.core.events import Event, ref_matches, ref_text
from agent_hub.core.registry import (
    agent_dir,
    agent_keys,
    canonical_skill_path,
    default_installed_skill_path,
    out_dirs,
    workspace_root,
)
from agent_hub.core.resolve import dedupe_by_id, unique_prefixes
from agent_hub.core.resolve import resolve_session as core_resolve_session
from agent_hub.core.zstd_util import ZST_SUFFIXES, has_zstd

_INITIAL_HUB_ROOT = workspace_root()
HUB_ROOT = _INITIAL_HUB_ROOT
_INITIAL_INSTALLED_SKILL = default_installed_skill_path()
INSTALLED_SKILL = _INITIAL_INSTALLED_SKILL
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _hub_root() -> Path:
    if HUB_ROOT != _INITIAL_HUB_ROOT:
        return HUB_ROOT
    return workspace_root()


def _installed_skill_path() -> Path:
    if INSTALLED_SKILL != _INITIAL_INSTALLED_SKILL:
        return INSTALLED_SKILL
    return default_installed_skill_path()
_REF_TOKEN_RE = re.compile(r"\b(?:line|step|id|msg|part)=[A-Za-z0-9_.:/-]+")
_CHARS_PER_TOKEN = 3
_AGENT_ALIASES = {
    "claude": "claude_code",
    "cc": "claude_code",
    "claudecode": "claude_code",
    "claude-code": "claude_code",
    "agy": "antigravity",
    "ag": "antigravity",
    "pi_agent": "pi",
    "pi-agent": "pi",
    "wb": "workbuddy",
    "codebuddy": "workbuddy",
    "deepseek": "dsh",
}
_SUBCOMMAND_EXAMPLES = {
    "list": "ahub list [agent] -n 10 [--cwd <词>] [--compact]",
    "grep": "ahub grep '<词>' [agent] [--text-only] [--and '<词2>'] [--compact]",
    "show": "ahub show [agent] <session_id> [--checkpoint] [--with-tail] [--max-tokens 2000]",
    "digest": "ahub digest [agent] <session_id> [--full]",
    "files": "ahub files [agent] <session_id> [--actions]",
    "handoff": "ahub handoff [agent] <session_id> [--goal '<目标>']",
    "source": "ahub source [agent] <session_id> <ref...>（如 line=42 或 part=<id>）",
    "verify": "ahub verify <handoff.md>",
    "finalize": "ahub finalize <draft.md>",
    "doctor": "ahub doctor [agent] --live",
}


def _suggest_agent(raw: str) -> str | None:
    cleaned = raw.strip().lower()
    valid = agent_keys()
    if cleaned in _AGENT_ALIASES and _AGENT_ALIASES[cleaned] in valid:
        return _AGENT_ALIASES[cleaned]
    matches = difflib.get_close_matches(cleaned, valid, n=1, cutoff=0.5)
    return matches[0] if matches else None


def _resolve_char_budget(args) -> int | None:
    """将 --max-chars / --max-tokens 合并为字符预算上限（1 token ≈ 3 chars）。"""
    max_chars = getattr(args, "max_chars", None)
    max_tokens = getattr(args, "max_tokens", None)
    limits: list[int] = []
    if max_chars is not None:
        limits.append(int(max_chars))
    if max_tokens is not None:
        limits.append(int(max_tokens) * _CHARS_PER_TOKEN)
    return min(limits) if limits else None


def _safe_slice_line(line: str, max_chars: int) -> str:
    """对超出预算的首行做截断，绝不把 _REF_TOKEN_RE 坐标切残。"""
    if len(line) <= max_chars:
        return line
    cut = max(1, max_chars - 1)
    for match in _REF_TOKEN_RE.finditer(line):
        if match.start() < cut < match.end():
            cut = match.start() if match.start() > 0 else match.end()
            break
    if cut >= len(line):
        return line
    return line[:cut] + "…"


def _apply_char_budget(
    text: str,
    max_chars: int | None,
    *,
    hint: str = "可加大 --max-chars/--max-tokens，或用 ahub source <id> <ref> 按需回查",
) -> str:
    """按行边界安全裁剪输出文本，避免把单条 ref 截断成残缺坐标。"""
    if max_chars is None:
        return text
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    if len(normalized) <= max_chars:
        return text
    lines = normalized.splitlines()
    kept: list[str] = []
    used = 0
    truncated = False
    for line in lines:
        add = len(line) + (1 if kept else 0)
        if kept and used + add > max_chars:
            truncated = True
            break
        if not kept and len(line) > max_chars:
            sliced = _safe_slice_line(line, max_chars)
            kept.append(sliced)
            used = len(sliced)
            truncated = len(sliced) < len(line) or len(lines) > 1
            break
        kept.append(line)
        used += add
    if not truncated and len(kept) == len(lines):
        return text
    notice = f"… [已按预算截断：输出 {used} / 总计 {len(normalized)} 字符；{hint}]"
    return ("\n".join(kept) + "\n" + notice) if kept else notice


def _tsv_cell(text: str) -> str:
    return " ".join(str(text or "").replace("\t", " ").split())


def _error_hint(error: Exception, argv: list[str] | None = None) -> str:
    """根据异常类型和内容生成下一步可执行引导。"""
    msg = str(error)
    argv = argv or []
    if "未知 agent" in msg:
        m = re.search(r"未知 agent:\s*'([^']+)'", msg)
        if m:
            sug = _suggest_agent(m.group(1))
            if sug:
                return f"你是想用 {sug!r} 吗？可选平台: {', '.join(agent_keys())}"
        return f"可用平台: {', '.join(agent_keys())}；也可省略平台名让 ahub 自动跨平台定位"
    if "均无会话匹配" in msg or "无会话匹配" in msg:
        return "先运行 `ahub list -n 20` 查看最近会话，或 `ahub grep '<关键词>' --text-only` 按正文搜索"
    if "跨平台匹配不唯一" in msg or "命中多个" in msg or "命中 " in msg:
        return "请补全平台名并加长会话 ID 前缀，例如 `ahub show <agent> <更长前缀>`"
    if "ref 命中的均为 thinking" in msg:
        return "在原命令末尾加 `--include-reasoning` 即可查看 reasoning 原文"
    if "ref 未命中" in msg:
        return "先运行 `ahub show <session_id> --with-tools` 查看该会话全部可回源的 ref 坐标"
    if "draft 已存在" in msg:
        return "确认覆盖请加 `--force`，或用 `-o <新文件路径>` 输出到其他位置"
    if "无效正则表达式" in msg:
        return "若只需搜普通文本请去掉 `--regex`；正则中特殊字符需转义"
    if "--text-only 与 --role 不能同时使用" in msg:
        return "去掉其中一个参数：只要问答正文用 `--text-only`，自定义角色组合用 `--role user,tool_result`"
    if "用法:" in msg:
        return "运行 `ahub <子命令> --help` 查看完整参数说明"
    if "finalize" in msg or "未完成标记" in msg or "Evidence" in msg:
        return "先补全 draft 中的待填写项并勾选 ✓，再运行 `ahub verify <draft.md>` 核验后 finalize"
    if isinstance(error, FileNotFoundError):
        return "检查文件路径是否存在；可用 `ahub doctor` 排查各平台数据目录状态"
    return ""


class _HubArgumentParser(argparse.ArgumentParser):
    """带纠错与下一步命令引导的 ArgumentParser。"""

    def error(self, message: str):
        self.print_usage(sys.stderr)
        print(f"错误: {message}", file=sys.stderr)
        hint = self._build_parse_hint(message)
        if hint:
            print(f"提示: {hint}", file=sys.stderr)
        self.exit(2)

    def _build_parse_hint(self, message: str) -> str:
        # 1. 未知 agent 或子命令（invalid choice: 'xxx'）
        m = re.search(r"invalid choice:\s*'([^']+)'", message)
        if m:
            bad = m.group(1)
            is_agent_arg = "argument agent:" in message or (
                "choose from" in message and any(ag in message for ag in agent_keys())
            )
            if is_agent_arg:
                sug_agent = _suggest_agent(bad)
                if sug_agent:
                    return f"平台名应为 {sug_agent!r}（不是 {bad!r}）；全部平台: {', '.join(agent_keys())}"
                return f"未知平台 {bad!r}；全部平台: {', '.join(agent_keys())}"
            sub_names = list(_SUBCOMMAND_EXAMPLES.keys())
            sug_cmd = difflib.get_close_matches(bad.lower(), sub_names, n=1, cutoff=0.5)
            if sug_cmd:
                return f"你是不是想运行 `ahub {sug_cmd[0]}`？用法: {_SUBCOMMAND_EXAMPLES[sug_cmd[0]]}"
            return f"常用子命令: {', '.join(sub_names)}；运行 `ahub --help` 查看全部"

        # 2. 缺失必填参数
        prog_parts = self.prog.split()
        sub = prog_parts[-1] if len(prog_parts) >= 2 and prog_parts[-1] in _SUBCOMMAND_EXAMPLES else ""
        if sub:
            return f"标准用法: {_SUBCOMMAND_EXAMPLES[sub]}（详情: `ahub {sub} --help`）"
        if "the following arguments are required: cmd" in message:
            return "请指定子命令，例如 `ahub list -n 10` 或 `ahub grep '<关键词>' --text-only`"
        return "运行 `ahub --help` 查看子命令与参数说明"


def _load_adapter(agent: str):
    module = importlib.import_module(f"agent_hub.adapters.{agent}")
    for name in ("find_sessions", "resolve_session", "iter_events"):
        if not hasattr(module, name):
            raise ValueError(f"适配器 agent_hub/adapters/{agent}.py 缺少 {name}")
    return module


def _session_events(agent: str, prefix: str):
    adapter = _load_adapter(agent)
    session = adapter.resolve_session(agent_dir(agent), prefix)
    events = adapter.iter_events(session.path, session.session_id)
    return adapter, session, events


def _resolve_across_agents(prefix: str):
    """未指定 agent 时，自动跨所有平台定位唯一会话。"""
    cleaned = prefix.strip()
    if not cleaned:
        raise ValueError("会话 ID 不能为空")
    if cleaned.startswith("codex://threads/"):
        adapter, session, events = _session_events("codex", cleaned)
        return "codex", adapter, session, events

    # 精确长 UUID 快路径：优先直查 Antigravity（含早期 FTS 库），避免无谓全盘扫描
    if (
        len(cleaned) >= 32
        and "/" not in cleaned
        and "\\" not in cleaned
        and "antigravity" in agent_keys()
    ):
        ag_dir = agent_dir("antigravity")
        ag_adapter = _load_adapter("antigravity")
        has_exact = getattr(ag_adapter, "has_exact_session", None)
        if (
            (has_exact and has_exact(ag_dir, cleaned))
            or (
                ag_dir / cleaned / ".system_generated" / "logs" / "transcript_full.jsonl"
            ).is_file()
        ):
            adapter, session, events = _session_events("antigravity", cleaned)
            return "antigravity", adapter, session, events

    agents = agent_keys()

    def _probe(agent: str):
        data_dir = agent_dir(agent)
        if not data_dir.exists():
            return agent, None, None, None
        adapter = _load_adapter(agent)
        sessions, _ = dedupe_by_id(adapter.find_sessions(data_dir))
        try:
            session = core_resolve_session(sessions, agent, cleaned)
            return agent, adapter, session, None
        except ValueError as err:
            if "命中" in str(err):
                return agent, adapter, None, str(err)
            return agent, None, None, None

    matches = []
    ambiguities = []
    with ThreadPoolExecutor(max_workers=min(len(agents), 8)) as pool:
        for agent, adapter, session, err in pool.map(_probe, agents):
            if session is not None:
                matches.append((agent, adapter, session))
            elif err:
                ambiguities.append(err)

    if len(matches) == 1 and not ambiguities:
        agent, adapter, session = matches[0]
        events = adapter.iter_events(session.path, session.session_id)
        return agent, adapter, session, events
    if not matches and not ambiguities:
        raise ValueError(f"所有 agent 均无会话匹配 {cleaned!r}")
    parts = [f"{ag} {sess.session_id[:12]}" for ag, _, sess in matches]
    parts.extend(ambiguities)
    raise ValueError(
        f"跨平台匹配不唯一（{cleaned!r}），请指定 agent 与前缀：" + " ; ".join(parts)
    )


def _unpack_target(args, *, with_ref: bool = False) -> tuple[str | None, str, list[str]]:
    """兼容单元测试直传 agent/prefix 与 CLI 可选 agent 的 target 参数。"""
    if getattr(args, "prefix", None) is not None:
        return getattr(args, "agent", None), args.prefix, list(getattr(args, "ref", []))
    target = list(getattr(args, "target", []))
    valid = set(agent_keys())
    if with_ref:
        if len(target) >= 3 and target[0] in valid:
            return target[0], target[1], target[2:]
        if len(target) >= 2 and target[0] not in valid:
            return None, target[0], target[1:]
        raise ValueError("用法: ahub source [agent] <session_id> <ref...>")
    if len(target) == 1:
        return None, target[0], []
    if len(target) == 2:
        if target[0] not in valid:
            raise ValueError(
                f"未知 agent: {target[0]!r}（可选: {', '.join(agent_keys())}）"
            )
        return target[0], target[1], []
    raise ValueError("参数过多，用法: [agent] <session_id>")


def _resolve_session_events(agent: str | None, prefix: str):
    if agent is None:
        return _resolve_across_agents(prefix)
    adapter, session, events = _session_events(agent, prefix)
    return agent, adapter, session, events


def _tail(session_id: str) -> str:
    return "".join(char for char in session_id if char.isalnum())[-8:] or "sess"


def _activity_ts(session) -> float:
    """最后互动时间（epoch 秒）：updated_at → date → 文件 mtime 依次兜底。"""
    raw = session.updated_at or session.date or ""
    if raw:
        try:
            return datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()
        except (ValueError, OSError, OverflowError):
            pass
    try:
        return session.path.stat().st_mtime
    except OSError:
        return 0.0


def _activity_stamp(session) -> str:
    """list 展示与 --since/--until 共用的最后活动时间（本地 YYYY-MM-DD HH:MM）。"""
    raw = session.updated_at or session.date or ""
    if not raw:
        return ""
    if "T" in raw or " " in raw:
        try:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            if dt.tzinfo is not None:
                dt = dt.astimezone()
            return dt.strftime("%Y-%m-%d %H:%M")
        except ValueError:
            pass
    return raw.replace("T", " ")[:16]


def _digest_path(
    agent: str,
    session_id: str,
    full: bool,
    *,
    unsafe_raw: bool = False,
    include_reasoning: bool = False,
) -> Path:
    suffix = ""
    if full:
        suffix += "-full"
    if include_reasoning:
        suffix += "-reasoning"
    if unsafe_raw:
        suffix += "-unsafe-raw"
    return out_dirs()["digests"] / f"{agent}-{_tail(session_id)}{suffix}.md"


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
        text=True,
    )
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        temp_path.write_text(text, encoding="utf-8")
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def _safe(text: str, unsafe_raw: bool = False) -> str:
    return text if unsafe_raw else redact.redact(text)


def _digest_for(
    agent: str | None,
    prefix: str,
    *,
    full: bool = False,
    unsafe_raw: bool = False,
    include_reasoning: bool = False,
    compact: bool = False,
):
    resolved_agent, _, session, events = _resolve_session_events(agent, prefix)
    text = build_digest(
        source=resolved_agent,
        session_id=session.session_id,
        title=session.title,
        date=session.date,
        events=events,
        model=session.model,
        cwd=session.cwd,
        thread_id=session.thread_id or None,
        full=full,
        unsafe_raw=unsafe_raw,
        include_reasoning=include_reasoning,
        compact=compact,
    )
    return resolved_agent, text, session, events


def _filter_rows(rows: list, args) -> tuple[list, int]:
    """list/grep 共用：--cwd/--since/--until/--all 过滤，按最后互动时间倒序。

    rows 为 (display_prefix, session)；返回 (过滤后的 rows, 被隐藏的子代理数)。
    """
    if args.cwd:
        cwd_query = args.cwd.replace("\\", "/").casefold().rstrip("/")
        rows = [
            row
            for row in rows
            if cwd_query in row[1].cwd.replace("\\", "/").casefold()
        ]
    if args.since:
        rows = [row for row in rows if _activity_stamp(row[1])[:10] >= args.since]
    if args.until:
        rows = [row for row in rows if _activity_stamp(row[1])[:10] <= args.until]

    hidden = 0
    if not args.all:
        hidden = sum(session.is_subagent for _, session in rows)
        rows = [row for row in rows if not row[1].is_subagent]

    # 按最后互动时间排序（updated_at → date → mtime 兜底）
    rows.sort(key=lambda row: _activity_ts(row[1]), reverse=True)
    return rows, hidden


def _scan_agent_list(agent: str):
    try:
        adapter = _load_adapter(agent)
        all_sessions = adapter.find_sessions(agent_dir(agent))
        # Codex resume/fork 会为同一 session_id 落多个 rollout 文件；
        # 列表按 id 合并取最新文件，避免同一条线程刷屏且短前缀失效。
        all_sessions, duplicate_files = dedupe_by_id(all_sessions)
        return agent, all_sessions, duplicate_files, None
    except Exception as error:
        return agent, [], 0, error


def cmd_list(args) -> int:
    agents = [args.agent] if args.agent else agent_keys()
    failures = 0
    json_output: list[dict] = []
    compact = bool(getattr(args, "compact", False))
    budget = _resolve_char_budget(args)
    out_lines: list[str] = []
    if compact and not args.json:
        out_lines.append("agent\tupdated\tid\ttitle\tcwd")
    redact.reset_counter()

    if len(agents) > 1:
        with ThreadPoolExecutor(max_workers=min(len(agents), 8)) as pool:
            scanned = list(pool.map(_scan_agent_list, agents))
    else:
        scanned = [_scan_agent_list(agents[0])]

    for agent, all_sessions, duplicate_files, error in scanned:
        if error is not None:
            failures += 1
            if args.json:
                json_output.append({"agent": agent, "error": str(error), "sessions": []})
            elif compact:
                out_lines.append(f"{agent}\tERR\t-\t{_tsv_cell(error)}\t-")
            else:
                out_lines.append(f"## {agent}\n  （扫描失败: {error}）\n")
            continue

        prefixes = unique_prefixes([session.session_id for session in all_sessions])
        rows = list(zip(prefixes, all_sessions, strict=True))
        total = len(rows)

        if args.query:
            query = args.query.casefold()
            rows = [
                row
                for row in rows
                if query
                in " ".join(
                    [
                        row[1].title,
                        row[1].session_id,
                        row[1].thread_id,
                        row[1].cwd,
                    ]
                ).casefold()
            ]
        rows, hidden = _filter_rows(rows, args)
        visible = rows[: args.limit]
        if args.json:
            json_output.append(
                {
                    "agent": agent,
                    "total": total,
                    "matched": len(rows),
                    "duplicate_files": duplicate_files,
                    "hidden_subagents": hidden,
                    "sessions": [
                        {
                            "id": session.session_id,
                            "display_id": prefix,
                            "thread_id": session.thread_id or None,
                            "date": session.date or None,
                            "title": _safe(session.title, args.unsafe_raw),
                            "updated_at": session.updated_at or None,
                            "model": _safe(session.model, args.unsafe_raw) if session.model else None,
                            "cwd": _safe(session.cwd, args.unsafe_raw),
                            "is_subagent": session.is_subagent,
                        }
                        for prefix, session in visible
                    ],
                }
            )
            continue

        if compact:
            for prefix, session in visible:
                title = _tsv_cell(_safe(session.title, args.unsafe_raw))[:60]
                cwd_val = _tsv_cell(_safe(session.cwd, args.unsafe_raw))
                out_lines.append(
                    f"{agent}\t{_activity_stamp(session) or '?'}\t{prefix}\t{title}\t{cwd_val or '-'}"
                )
            continue

        out_lines.append(f"## {agent}（匹配 {len(rows)} / 全部 {total}）")
        if duplicate_files:
            out_lines.append(
                f"  （另有 {duplicate_files} 份同 ID 续传文件已按最新合并；"
                "show/digest 均定位到最新一份）"
            )
        for prefix, session in visible:
            safe_model = _safe(session.model, args.unsafe_raw) if session.model else ""
            model = f" [{safe_model}]" if safe_model else ""
            thread = (
                f" thread={session.thread_id[:8]}"
                if session.thread_id and session.thread_id != session.session_id
                else ""
            )
            title = _safe(session.title, args.unsafe_raw)
            out_lines.append(
                f"  {_activity_stamp(session) or '?'}  {prefix}  {title[:60]}{model}{thread}"
            )
        if len(rows) > args.limit:
            out_lines.append(f"  … 还有 {len(rows) - args.limit} 条（使用 -n 调整）")
        if hidden:
            out_lines.append(f"  （另有 {hidden} 个已识别子代理会话，--all 查看）")
        out_lines.append("")

    if args.json:
        if budget is not None:
            print("提示: --max-chars/--max-tokens 仅作用于文本或 --compact 输出（保留合法 JSON）", file=sys.stderr)
        print(json.dumps(json_output, ensure_ascii=False, indent=2))
    else:
        rendered = _apply_char_budget(
            "\n".join(out_lines),
            budget,
            hint="可加 -n 缩小条数、加 --cwd/--since 过滤，或加大 --max-chars/--max-tokens",
        )
        print(rendered)
    return 1 if failures else 0


def cmd_show(args) -> int:
    agent, prefix, _ = _unpack_target(args)
    with_tools = bool(getattr(args, "with_tools", False))
    checkpoint_mode = bool(
        getattr(args, "checkpoint", False)
        or getattr(args, "all_checkpoints", False)
        or getattr(args, "with_tail", False)
    )
    budget = _resolve_char_budget(args)
    if checkpoint_mode:
        resolved_agent, _, session, events = _resolve_session_events(agent, prefix)
        text, _ = build_checkpoint_summary(
            source=resolved_agent,
            session_id=session.session_id,
            title=session.title,
            date=session.date,
            events=events,
            model=session.model,
            cwd=session.cwd,
            thread_id=session.thread_id or None,
            all_checkpoints=bool(getattr(args, "all_checkpoints", False)),
            with_tail=bool(getattr(args, "with_tail", False)),
            with_tools=with_tools,
            full=bool(getattr(args, "full", False)),
            unsafe_raw=bool(getattr(args, "unsafe_raw", False)),
            include_reasoning=bool(getattr(args, "include_reasoning", False)),
        )
    else:
        _, text, session, _ = _digest_for(
            agent,
            prefix,
            full=args.full,
            unsafe_raw=args.unsafe_raw,
            include_reasoning=args.include_reasoning,
            compact=not args.full and not with_tools,
        )
    rendered = _apply_char_budget(
        text,
        budget,
        hint=f"可加大 --max-chars/--max-tokens，或用 `ahub source {session.session_id[:12]} <ref>` 按需展开",
    )
    print(rendered)
    print(f"\n（源: {session.path}）", file=sys.stderr)
    return 0


def cmd_digest(args) -> int:
    agent, prefix, _ = _unpack_target(args)
    resolved_agent, text, session, _ = _digest_for(
        agent,
        prefix,
        full=args.full,
        unsafe_raw=args.unsafe_raw,
        include_reasoning=args.include_reasoning,
    )
    output = _digest_path(
        resolved_agent,
        session.session_id,
        args.full,
        unsafe_raw=args.unsafe_raw,
        include_reasoning=args.include_reasoning,
    )
    _atomic_write(output, text)
    print(output)
    return 0


def _redact_events(events: list[Event]) -> list[Event]:
    return [
        Event(
            kind=event.kind,
            text=redact.redact(event.text),
            tool=event.tool,
            args=redact.redact(event.args),
            ref=event.ref,
            ts=event.ts,
            status=event.status,
            error=redact.redact(event.error),
            subtype=event.subtype,
        )
        for event in events
    ]


def cmd_files(args) -> int:
    agent, prefix, _ = _unpack_target(args)
    _, _, _, events = _resolve_session_events(agent, prefix)
    unsafe_raw = bool(getattr(args, "unsafe_raw", False))
    if unsafe_raw:
        target_events = events
    else:
        redact.reset_counter()
        target_events = _redact_events(events)
    refs = extract_file_refs(target_events, include_reasoning=args.include_reasoning)
    if args.json:
        print(
            json.dumps(
                [
                    {
                        "path": _safe(ref.path, unsafe_raw),
                        "action": ref.action,
                        "confidence": ref.confidence,
                        "source_ref": ref.source_ref,
                    }
                    for ref in refs
                ],
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        for ref in refs:
            shown_path = _safe(ref.path, unsafe_raw)
            if args.actions:
                print(f"{ref.action}\t{ref.confidence}\t{shown_path}")
            else:
                print(shown_path)
    return 0


def _excerpt(text: str, length: int = 500) -> str:
    text = " ".join(text.strip().split())
    return text if len(text) <= length else text[:length] + " …"


def _snippet(text: str, length: int, *, unsafe_raw: bool = False) -> str:
    """先整体脱敏再截断：长 PEM/密钥截掉结束标记后正则将无法识别。"""

    return _excerpt(_safe(text, unsafe_raw), length)
def _table_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", "<br>")


def _handoff_fragments(events: list[Event], file_refs) -> dict[str, str]:
    users = [event for event in events if event.kind == "user" and event.text.strip()]
    assistants = [
        event for event in events if event.kind == "assistant" and event.text.strip()
    ]

    context_rows = [
        f"- {_snippet(event.text, 800)}"
        for event in users[-5:]
    ] or ["- （未识别到用户目标，需人工补充）"]

    completed_rows = [
        f"- {_snippet(event.text, 1000)}（session:{ref_text(event.ref)}）"
        for event in assistants[-3:]
    ] or ["- （未识别到助手结论，需人工补充）"]

    file_rows = []
    action_labels = {"edit": "修改", "read": "读取", "mention": "提及"}
    for file_ref in file_refs[:50]:
        file_rows.append(
            f"| {_table_cell(_safe(file_ref.path))} | {action_labels[file_ref.action]} | "
            f"{file_ref.confidence} | "
            f"session:{_table_cell(file_ref.source_ref)} |"
        )
    if not file_rows:
        file_rows.append("| （未识别到） | - | uncertain | （待填写） |")

    evidence_rows = []
    for event in assistants[-3:]:
        evidence_rows.append(
            "| {} | {} | ☐ |".format(
                _table_cell(_snippet(event.text, 160)),
                _table_cell("session:" + ref_text(event.ref)),
            )
        )
    if not evidence_rows:
        evidence_rows.append("| （待填写） | （待填写） | ☐ |")

    return {
        "context": "\n".join(context_rows),
        "completed": "\n".join(completed_rows),
        "files_table": "\n".join(file_rows),
        "evidence_table": "\n".join(evidence_rows),
    }


def cmd_handoff(args) -> int:
    agent, prefix, _ = _unpack_target(args)
    resolved_agent, digest, session, events = _digest_for(
        agent,
        prefix,
        full=args.full,
        unsafe_raw=False,
        include_reasoning=args.include_reasoning,
    )
    digest_path = _digest_path(
        resolved_agent,
        session.session_id,
        args.full,
        include_reasoning=args.include_reasoning,
    )
    suffix = ""
    if args.full:
        suffix += "-full"
    if args.include_reasoning:
        suffix += "-reasoning"
    safe_date = session.date if _DATE_RE.fullmatch(session.date or "") else "handover"
    default_name = (
        f"{safe_date}-{resolved_agent}-{_tail(session.session_id)}"
        f"{suffix}.md"
    )
    hub_root = _hub_root()
    if args.out:
        output = Path(args.out).expanduser()
        if not output.is_absolute():
            output = hub_root / output
    else:
        drafts_dir = (out_dirs()["handoff"] / "drafts").resolve()
        output = (drafts_dir / default_name).resolve()
        if not output.is_relative_to(drafts_dir):
            raise ValueError(f"draft 输出路径越界: {output}")
    if output.exists() and not args.force:
        raise ValueError(f"draft 已存在: {output}（人工填写内容不会被覆盖；确认覆盖请加 --force）")

    # 以内存中的规范文本计算 hash，并随 handoff 内嵌同一份不可变脱敏摘要；
    # digests/ 仅是可选缓存，删除/重建不影响历史 final 的可复核性。
    # 统一换行后再 hash/内嵌：事件原文若含 \r\n，text 模式落盘会变成 \r\r\n，
    # 回读后字节与 hash 时不一致，导致 verify 误报不匹配。
    canonical_digest = re.sub(r"\r\n?", "\n", digest).strip()
    digest_hash = hashlib.sha256(canonical_digest.encode("utf-8")).hexdigest()
    _atomic_write(digest_path, digest)

    safe_events = _redact_events(events)
    file_refs = extract_file_refs(safe_events, include_reasoning=args.include_reasoning)
    fragments = _handoff_fragments(events, file_refs)
    template = (out_dirs()["templates"] / "handoff.md").read_text(encoding="utf-8")
    goal = _snippet(args.goal or session.title or f"{resolved_agent} 会话交接", 160)
    generated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        source_path = session.path.resolve().relative_to(hub_root.resolve()).as_posix()
    except (ValueError, OSError):
        source_path = session.path.resolve().as_posix()
    try:
        digest_rel = digest_path.resolve().relative_to(hub_root.resolve()).as_posix()
    except (ValueError, OSError):
        digest_rel = digest_path.resolve().as_posix()
    replacements = {
        "{{goal}}": goal,
        "{{agent}}": json.dumps(resolved_agent, ensure_ascii=False),
        "{{session_id}}": json.dumps(session.session_id, ensure_ascii=False),
        "{{thread_id}}": json.dumps(session.thread_id or "", ensure_ascii=False),
        "{{date}}": session.date or "",
        "{{model}}": _safe(session.model or ""),
        "{{cwd}}": _safe(session.cwd or ""),
        "{{digest}}": json.dumps(digest_rel, ensure_ascii=False),
        "{{digest_sha256}}": json.dumps(digest_hash, ensure_ascii=False),
        "{{source_path}}": json.dumps(source_path, ensure_ascii=False),
        "{{source_event_count}}": str(len(events)),
        "{{digest_body}}": canonical_digest,
        "{{generated_at}}": json.dumps(generated_at, ensure_ascii=False),
        "{{context}}": fragments["context"],
        "{{completed}}": fragments["completed"],
        "{{files_table}}": fragments["files_table"],
        "{{evidence_table}}": fragments["evidence_table"],
    }
    body = re.sub(
        r"\{\{[^{}]+\}\}",
        lambda match: replacements.get(match.group(0), "（待填写）"),
        template,
    )

    _atomic_write(output, body)
    if not digest_path.is_file():
        raise OSError(f"handoff 已写入但 digest 不存在: {digest_path}")

    print(output)
    print(digest_path)
    print("状态: draft；填写待办/验证并勾选 Evidence 后运行 verify/finalize。", file=sys.stderr)
    return 0


def cmd_source(args) -> int:
    agent, prefix, ref_tokens = _unpack_target(args, with_ref=True)
    resolved_agent, _, session, events = _resolve_session_events(agent, prefix)
    query = " ".join(ref_tokens)
    matches = [event for event in events if ref_matches(event.ref, query)]
    if not matches:
        raise ValueError(f"{resolved_agent}: ref 未命中: {query}")
    if not args.include_reasoning:
        matches = [event for event in matches if event.kind != "thinking"]
        if not matches:
            raise ValueError(
                f"{resolved_agent}: ref 命中的均为 thinking（默认不回显 reasoning，"
                f"加 --include-reasoning 查看）: {query}"
            )

    redact.reset_counter()
    payload = [
        {
            "ref": ref_text(event.ref),
            "kind": event.kind,
            **({"subtype": event.subtype} if event.subtype else {}),
            "tool": event.tool or None,
            "args": _safe(event.args, args.unsafe_raw) or None,
            "text": _safe(event.text, args.unsafe_raw) or None,
            "status": event.status or None,
            "error": _safe(event.error, args.unsafe_raw) or None,
            "timestamp": event.ts or None,
        }
        for event in matches
    ]
    budget = _resolve_char_budget(args)
    if args.json:
        if budget is not None:
            print("提示: --max-chars/--max-tokens 仅作用于文本输出（保留合法 JSON）", file=sys.stderr)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        out_lines: list[str] = []
        for event in payload:
            kind_label = (
                f"{event['kind']}:{event['subtype']}"
                if event.get("subtype")
                else event["kind"]
            )
            out_lines.append(f"## {event['ref']} [{kind_label}]")
            if event["tool"]:
                out_lines.append(f"tool: {event['tool']}")
            if event["status"]:
                out_lines.append(f"status: {event['status']}")
            if event["args"]:
                out_lines.append(event["args"])
            if event["text"]:
                out_lines.append(event["text"])
            if event["error"]:
                out_lines.append(f"error: {event['error']}")
            out_lines.append("")
        rendered = _apply_char_budget(
            "\n".join(out_lines),
            budget,
            hint="可加大 --max-chars/--max-tokens 或去掉预算上限查看完整源事件",
        )
        print(rendered)
    print(f"（源: {session.path}）", file=sys.stderr)
    return 0


def _grep_needles(query: str) -> list[str]:
    """预筛用的字面量：原文 + 各家 JSON 序列化后的形态（全部小写）。

    源文件里的文本是 JSON 转义过的：引号/反斜杠/换行会变，Python 默认把非
    ASCII 转成 \\uXXXX，Go 会把 < > & 转成 \\u003c 等，部分实现还会把 / 转成 \\/。
    预筛只需是超集。
    """
    plain = json.dumps(query, ensure_ascii=False)[1:-1]
    ascii_esc = json.dumps(query)[1:-1]
    variants = {
        query,
        plain,
        plain.replace("/", "\\/"),
        ascii_esc,
        ascii_esc.replace("/", "\\/"),
        plain.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026"),
        ascii_esc.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026"),
    }
    return sorted(variant.lower() for variant in variants if variant)


def _unicode_cased(query: str) -> bool:
    """含非 ASCII 的大小写字母：SQLite lower() 与 JSON \\uXXXX 均无法跨大小写折叠。"""
    return any(ord(char) > 127 and char.lower() != char.upper() for char in query)


def _rg_candidates(root: Path, needles: list[str], glob: str = "*.jsonl") -> set[str] | None:
    """rg 预筛 root 下的匹配 JSONL，返回命中文件（normcase 路径）；不可用返回 None。

    --hidden：Antigravity 会话在 .system_generated/ 下；--no-ignore：数据目录里
    的 .gitignore 不应影响搜索；--text：含 NUL 字节的 JSONL 仍按文本匹配；
    --follow：兼容软链接目录。rg 出错（返回码 2）时整体回退全量解析。
    """
    rg = shutil.which("rg")
    if not rg or not root.is_dir():
        return None
    command = [
        rg, "--files-with-matches", "--fixed-strings", "--ignore-case",
        "--no-messages", "--hidden", "--no-ignore", "--text", "--follow",
        "--null", "--glob", glob,
    ]
    for needle in needles:
        command += ["-e", needle]
    command += ["--", str(root)]
    try:
        proc = subprocess.run(command, capture_output=True, timeout=300, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode not in (0, 1):
        return None
    return {
        os.path.normcase(os.path.abspath(name))
        for name in proc.stdout.decode("utf-8", "replace").split("\0")
        if name
    }


_VALID_ROLES = ("user", "assistant", "tool_call", "tool_result", "meta", "thinking")


def _parse_grep_roles(args) -> set[str] | None:
    text_only = bool(getattr(args, "text_only", False))
    raw_role = getattr(args, "role", None)
    if text_only and raw_role:
        raise ValueError("--text-only 与 --role 不能同时使用")
    if text_only:
        return {"user", "assistant"}
    if not raw_role:
        return None
    roles = {item.strip().lower() for item in str(raw_role).split(",") if item.strip()}
    invalid = sorted(roles - set(_VALID_ROLES))
    if invalid:
        raise ValueError(
            f"未知事件类型: {', '.join(invalid)}（可选: {', '.join(_VALID_ROLES)}）"
        )
    if not roles:
        raise ValueError("--role 不能为空")
    return roles


def _compile_matcher(pattern: str, is_regex: bool):
    if is_regex:
        try:
            compiled = re.compile(pattern, re.IGNORECASE)
        except re.error as err:
            raise ValueError(f"无效正则表达式 {pattern!r}: {err}") from err
        return lambda text: compiled.search(text)
    wanted = pattern.lower()

    def _literal(text: str):
        idx = text.lower().find(wanted)
        if idx < 0:
            return None
        return (idx, idx + len(pattern))

    return _literal


def _is_under_dir(path: Path, root: Path) -> bool:
    try:
        return path.resolve().is_relative_to(root.resolve())
    except (OSError, ValueError):
        return False


def _prefilter_clause(
    adapter,
    agent: str,
    sessions: list,
    terms: list[str],
    needles: list[str],
) -> tuple[list, str]:
    """对单条子句（可为多词 OR 并集）做超集预筛。只缩小、不判定命中。"""
    if not sessions:
        return sessions, "none"
    ascii_fold_ok = not any(_unicode_cased(term) for term in terms)
    if not ascii_fold_ok:
        # 含非 ASCII 大小写字母时，SQLite/bytes/rg(\\uXXXX) 均可能漏检，统一回退全量解析。
        return sessions, "none"
    root = agent_dir(agent)
    if getattr(adapter, "grep_candidates", None):
        ids = adapter.grep_candidates(root, needles)
        if ids is not None:
            return [session for session in sessions if session.session_id in ids], "sql"
    if getattr(adapter, "grep_raw_match", None):
        if len(sessions) > 16:
            with ThreadPoolExecutor(max_workers=8) as pool:
                flags = list(
                    pool.map(lambda s: adapter.grep_raw_match(s.path, needles), sessions)
                )
            return [s for s, ok in zip(sessions, flags, strict=True) if ok], "raw"
        return [
            session for session in sessions if adapter.grep_raw_match(session.path, needles)
        ], "raw"

    plain_under_root = [
        session
        for session in sessions
        if session.path.suffix == ".jsonl" and _is_under_dir(session.path, root)
    ]
    db_sessions = [session for session in sessions if session.path.suffix == ".db"]
    rg_hits: set[str] | None = None
    db_hits: set[str] | None = None
    methods: list[str] = []

    if plain_under_root:
        glob = getattr(adapter, "GREP_GLOB", "*.jsonl")
        rg_hits = _rg_candidates(root, needles, glob=glob)
        if rg_hits is not None:
            methods.append("rg")
    if db_sessions and getattr(adapter, "grep_db_candidates", None):
        db_hits = adapter.grep_db_candidates(root, needles)
        if db_hits is not None:
            methods.append("sql")

    if methods:
        kept = []
        for session in sessions:
            if (
                session.path.suffix == ".jsonl"
                and rg_hits is not None
                and _is_under_dir(session.path, root)
            ):
                if os.path.normcase(os.path.abspath(session.path)) in rg_hits:
                    kept.append(session)
            elif session.path.suffix == ".db" and db_hits is not None:
                if session.session_id in db_hits:
                    kept.append(session)
            else:
                kept.append(session)
        return kept, "+".join(methods)
    return sessions, "none"


def _prefilter(adapter, agent: str, sessions: list, query: str, needles: list[str]):
    """兼容旧单词入口的预筛包装。"""
    return _prefilter_clause(adapter, agent, sessions, [query], needles)


def _grep_snippet(
    text: str,
    query: str,
    context: int,
    unsafe_raw: bool,
    *,
    is_regex: bool = False,
) -> str:
    """先整体脱敏再截取命中附近；命中落在被脱敏的值里时取开头。"""
    shown = " ".join(_safe(text, unsafe_raw).split())
    start_idx = 0
    match_len = len(query)
    if is_regex:
        m = re.search(query, shown, re.IGNORECASE)
        if m:
            start_idx = m.start()
            match_len = max(1, m.end() - m.start())
    else:
        idx = shown.lower().find(query.lower())
        if idx >= 0:
            start_idx = idx
    start = max(0, start_idx - context)
    end = min(len(shown), start_idx + match_len + context)
    return ("…" if start else "") + shown[start:end] + ("…" if end < len(shown) else "")


def _grep_events(
    events: list[Event],
    query: str,
    include_reasoning: bool,
    *,
    roles: set[str] | None = None,
    is_regex: bool = False,
    or_terms: list[str] | None = None,
    and_terms: list[str] | None = None,
) -> list[tuple[Event, str, str, frozenset[str]]]:
    """事件级匹配（大小写不敏感）。

    返回 (event, matched_field, primary_pattern, matched_patterns) 列表。
    支持：
    - base 子句（query 或任一 or_terms）
    - 每个 and_term 必须在同一会话的过滤后事件中全部出现
    - roles 事件类型过滤（指定 --include-reasoning 时同时纳入 thinking）
    """
    base_patterns = [query, *(t for t in (or_terms or []) if t.strip())]
    req_patterns = [t for t in (and_terms or []) if t.strip()]
    base_matchers = [(pat, _compile_matcher(pat, is_regex)) for pat in base_patterns]
    req_matchers = [(pat, _compile_matcher(pat, is_regex)) for pat in req_patterns]

    effective_roles = (roles | {"thinking"}) if (roles is not None and include_reasoning) else roles

    base_matched = False
    req_matched = [False] * len(req_matchers)
    hits: list[tuple[Event, str, str, frozenset[str]]] = []

    for event in events:
        if effective_roles is not None:
            if event.kind not in effective_roles:
                continue
        elif event.kind == "thinking" and not include_reasoning:
            continue
        fields = [f for f in (event.text, event.args, event.error, event.tool) if f]
        if not fields:
            continue

        chosen: tuple[str, str] | None = None
        matched_pats: set[str] = set()
        for pat, matcher in base_matchers:
            for field in fields:
                if matcher(field) is not None:
                    base_matched = True
                    matched_pats.add(pat)
                    if chosen is None:
                        chosen = (field, pat)
                    break
            if chosen is not None and not req_matchers:
                break

        for idx, (pat, matcher) in enumerate(req_matchers):
            for field in fields:
                if matcher(field) is not None:
                    req_matched[idx] = True
                    matched_pats.add(pat)
                    if chosen is None:
                        chosen = (field, pat)
                    break

        if chosen is not None:
            hits.append((event, chosen[0], chosen[1], frozenset(matched_pats)))

    if not base_matched or not all(req_matched):
        return []
    return hits


def _select_preview_hits(
    hits: list,
    max_hits: int,
    and_terms: list[str],
) -> list:
    """在超过 max_hits 时优先保留正文（user/assistant）及各 AND 条件代表命中，再恢复时间序。"""
    if len(hits) <= max_hits:
        return hits

    selected_idx: list[int] = []
    seen: set[int] = set()

    def _pick(idx: int) -> None:
        if idx not in seen and len(selected_idx) < max_hits:
            seen.add(idx)
            selected_idx.append(idx)

    # 先确保每个 --and 条件尽量展示 1 条代表命中（优先 user/assistant）
    for term in and_terms:
        for prefer_text in (True, False):
            found = False
            for idx, hit in enumerate(hits):
                ev = hit[0]
                pat = hit[2]
                pats = hit[3] if len(hit) > 3 else {pat}
                if term in pats and (not prefer_text or ev.kind in ("user", "assistant")):
                    _pick(idx)
                    found = True
                    break
            if found:
                break

    # 再优先挑选 user/assistant 正文命中，最后回填工具/其他命中
    for idx, hit in enumerate(hits):
        if hit[0].kind in ("user", "assistant"):
            _pick(idx)
    for idx in range(len(hits)):
        _pick(idx)

    selected_idx.sort()
    return [hits[i] for i in selected_idx]


def _grep_one_agent(agent: str, args, query: str, needles: list[str]) -> dict:
    parse_errors: list[str] = []
    warnings: list[str] = []
    is_regex = bool(getattr(args, "regex", False))
    or_terms = [t for t in (getattr(args, "or_terms", None) or []) if str(t).strip()]
    and_terms = [t for t in (getattr(args, "and_terms", None) or []) if str(t).strip()]
    excludes = [e.strip().lower() for e in (getattr(args, "exclude", None) or []) if str(e).strip()]
    roles = _parse_grep_roles(args)
    base_terms = [query, *or_terms]

    try:
        adapter = _load_adapter(agent)
        all_sessions, _ = dedupe_by_id(adapter.find_sessions(agent_dir(agent)))
        prefixes = unique_prefixes([session.session_id for session in all_sessions])
        rows, hidden = _filter_rows(list(zip(prefixes, all_sessions, strict=True)), args)
        if excludes:
            rows = [
                row
                for row in rows
                if not any(
                    row[1].session_id.lower().startswith(ex)
                    or row[0].lower() == ex
                    for ex in excludes
                )
            ]
        if not has_zstd():
            zst_count = sum(
                1 for _, sess in rows if sess.path.suffix.lower() in ZST_SUFFIXES
            )
            if zst_count:
                rows = [
                    row for row in rows if row[1].path.suffix.lower() not in ZST_SUFFIXES
                ]
                warnings.append(
                    f"  （{agent}: 已跳过 {zst_count} 个 .zst/.zstd 压缩会话；"
                    '缺少 zstandard，请运行 pip install "agent-hub[zstd]"）'
                )
        scoped = len(rows)
        if args.no_prefilter or is_regex:
            method = "none"
        else:
            base_needles = sorted(
                {n for term in base_terms for n in _grep_needles(term)}
            )
            kept, method = _prefilter_clause(
                adapter, agent, [session for _, session in rows], base_terms, base_needles
            )
            for term in and_terms:
                kept, sub_method = _prefilter_clause(
                    adapter, agent, kept, [term], _grep_needles(term)
                )
                if method == "none" and sub_method != "none":
                    method = sub_method
            kept_ids = {id(session) for session in kept}
            rows = [row for row in rows if id(row[1]) in kept_ids]
    except Exception as error:
        return {"agent": agent, "error": error}

    matched = []
    for prefix, session in rows:
        try:
            events = adapter.iter_events(session.path, session.session_id)
        except Exception as error:
            parse_errors.append(f"  （{agent} {prefix} 解析失败: {error}）")
            continue
        hits = _grep_events(
            events,
            query,
            args.include_reasoning,
            roles=roles,
            is_regex=is_regex,
            or_terms=or_terms,
            and_terms=and_terms,
        )
        if hits:
            matched.append((prefix, session, hits))

    return {
        "agent": agent,
        "error": None,
        "parse_errors": parse_errors,
        "warnings": warnings,
        "scoped": scoped,
        "parsed": len(rows),
        "method": method,
        "hidden": hidden,
        "matched": matched,
    }


def cmd_grep(args) -> int:
    query = args.query
    if not query.strip():
        raise ValueError("搜索词为空")
    is_regex = bool(getattr(args, "regex", False))
    or_terms = [t for t in (getattr(args, "or_terms", None) or []) if str(t).strip()]
    and_terms = [t for t in (getattr(args, "and_terms", None) or []) if str(t).strip()]
    # 参数合法性前置校验（避免在线程池内才报错）
    _parse_grep_roles(args)
    if is_regex:
        for pat in [query, *or_terms, *and_terms]:
            _compile_matcher(pat, True)

    agents = [args.agent] if args.agent else agent_keys()
    needles = _grep_needles(query)
    failures = 0
    printed = 0
    json_output: list[dict] = []
    compact = bool(getattr(args, "compact", False))
    budget = _resolve_char_budget(args)
    out_lines: list[str] = []
    if compact and not args.json:
        out_lines.append("agent\tid\tupdated\tref\tkind\tsnippet")
    total_hidden = 0
    redact.reset_counter()

    if len(agents) > 1:
        with ThreadPoolExecutor(max_workers=min(len(agents), 8)) as pool:
            results = list(
                pool.map(lambda ag: _grep_one_agent(ag, args, query, needles), agents)
            )
    else:
        results = [_grep_one_agent(agents[0], args, query, needles)]

    for item in results:
        agent = item["agent"]
        if item["error"] is not None:
            failures += 1
            if args.json:
                json_output.append({"agent": agent, "error": str(item["error"]), "sessions": []})
            elif compact:
                out_lines.append(f"{agent}\tERR\t-\t-\t-\t{_tsv_cell(item['error'])}")
            else:
                out_lines.append(f"## {agent}\n  （扫描失败: {item['error']}）\n")
            continue

        for warn_msg in item.get("warnings", ()):
            print(warn_msg, file=sys.stderr)
        for err_msg in item["parse_errors"]:
            failures += 1
            print(err_msg, file=sys.stderr)

        matched = item["matched"]
        scoped = item["scoped"]
        parsed = item["parsed"]
        method = item["method"]
        hidden = item["hidden"]
        total_hidden += hidden
        visible = matched[: args.limit]
        if args.json:
            json_output.append(
                {
                    "agent": agent,
                    "scoped": scoped,
                    "parsed": parsed,
                    "prefilter": method,
                    "matched": len(matched),
                    "hidden_subagents": hidden,
                    "sessions": [
                        {
                            "id": session.session_id,
                            "display_id": prefix,
                            "title": _safe(session.title, args.unsafe_raw),
                            "updated_at": session.updated_at or session.date or None,
                            "hit_count": len(hits),
                            "hits": [
                                {
                                    "ref": ref_text(event.ref),
                                    "kind": event.kind,
                                    "tool": event.tool or None,
                                    "timestamp": event.ts or None,
                                    "snippet": _grep_snippet(
                                        field,
                                        matched_pat,
                                        args.context,
                                        args.unsafe_raw,
                                        is_regex=is_regex,
                                    ),
                                }
                                for event, field, matched_pat, *_ in _select_preview_hits(
                                    hits, args.max_hits, and_terms
                                )
                            ],
                        }
                        for prefix, session, hits in visible
                    ],
                }
            )
            continue

        if not matched and args.agent is None:
            continue
        printed += 1
        if compact:
            for prefix, session, hits in visible:
                stamp = _activity_stamp(session) or "?"
                for event, field, matched_pat, *_ in _select_preview_hits(
                    hits, args.max_hits, and_terms
                ):
                    kind = f"{event.kind}:{event.tool}" if event.tool else event.kind
                    snippet = _tsv_cell(
                        _grep_snippet(
                            field,
                            matched_pat,
                            args.context,
                            args.unsafe_raw,
                            is_regex=is_regex,
                        )
                    )
                    out_lines.append(
                        f"{agent}\t{prefix}\t{stamp}\t{ref_text(event.ref)}\t{kind}\t{snippet}"
                    )
            continue

        out_lines.append(
            f"## {agent}（命中 {len(matched)} 会话；解析 {parsed} / 范围内 {scoped}，预筛 {method}）"
        )
        for prefix, session, hits in visible:
            title = _safe(session.title, args.unsafe_raw)
            out_lines.append(
                f"  {_activity_stamp(session) or '?'}  {prefix}  {title[:60]}  （{len(hits)} 处）"
            )
            for event, field, matched_pat, *_ in _select_preview_hits(
                hits, args.max_hits, and_terms
            ):
                kind = f"{event.kind}:{event.tool}" if event.tool else event.kind
                snippet = _grep_snippet(
                    field,
                    matched_pat,
                    args.context,
                    args.unsafe_raw,
                    is_regex=is_regex,
                )
                out_lines.append(f"    [{kind} {ref_text(event.ref)}] {snippet}")
        if len(matched) > args.limit:
            out_lines.append(f"  … 还有 {len(matched) - args.limit} 个会话（使用 -n 调整）")
        if hidden:
            out_lines.append(f"  （另有 {hidden} 个子代理会话未搜索，--all 包含）")
        out_lines.append("")

    if args.json:
        if budget is not None:
            print("提示: --max-chars/--max-tokens 仅作用于文本或 --compact 输出（保留合法 JSON）", file=sys.stderr)
        print(json.dumps(json_output, ensure_ascii=False, indent=2))
    elif not printed:
        print(f"（所有 agent 均无命中: {query!r}）")
        relax: list[str] = []
        if getattr(args, "text_only", False) or getattr(args, "role", None):
            relax.append("去掉 --text-only/--role 搜索工具输出")
        if and_terms:
            relax.append("减少 --and 条件")
        if args.cwd or args.since or args.until:
            relax.append("放宽 --cwd/--since/--until 范围")
        if total_hidden and not args.all:
            relax.append(f"加 --all 覆盖 {total_hidden} 个子代理会话")
        if not args.no_prefilter and not is_regex:
            relax.append("怀疑编码转义漏检时加 --no-prefilter")
        if relax:
            print("提示: 可尝试 " + "；".join(relax), file=sys.stderr)
    else:
        rendered = _apply_char_budget(
            "\n".join(out_lines),
            budget,
            hint="可加 --compact / -n / --max-hits 精简，或加大 --max-chars/--max-tokens",
        )
        print(rendered)
    return 1 if failures else 0


def _frontmatter(text: str) -> dict[str, object]:
    lines = text.splitlines()
    if len(lines) < 3 or lines[0].strip() != "---":
        raise ValueError("handoff 缺少 YAML frontmatter")
    try:
        end = lines.index("---", 1)
    except ValueError as error:
        raise ValueError("handoff frontmatter 未闭合") from error
    result: dict[str, object] = {}
    for line in lines[1:end]:
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        value = value.strip()
        try:
            result[key.strip()] = json.loads(value)
        except json.JSONDecodeError:
            result[key.strip()] = value
    return result


_DIGEST_BEGIN = "<!-- agent-hub-digest-begin -->"
_DIGEST_END = "<!-- agent-hub-digest-end -->"
_REF_INLINE_RE = re.compile(r"(?:line|step|id|msg|part)=[A-Za-z0-9_.:/-]+")


def _events_at(agent: str, session_id: str, path: Path) -> list[Event]:
    """按生成 handoff 时记录的真实文件读取事件（不重新解析最新 rollout）。"""

    adapter = _load_adapter(agent)
    return adapter.iter_events(path, session_id)


def _extract_digest_checked(text: str) -> tuple[str | None, str | None]:
    """提取内嵌不可变脱敏摘要并校验块结构；返回 (body, error)。"""
    has_begin = _DIGEST_BEGIN in text
    has_end = _DIGEST_END in text
    if not has_begin and not has_end:
        return None, None
    if not has_begin or not has_end:
        return None, "内嵌 digest 标记不完整（begin/end 成对缺失）"
    if text.count(_DIGEST_BEGIN) > 1:
        return None, "handoff 包含多个 digest 块（禁止重复声明）"
    after = text.split(_DIGEST_BEGIN, 1)[1]
    if _DIGEST_END not in after:
        return None, "内嵌 digest 标记顺序错误（end 出现在 begin 之前）"
    body = after.rsplit(_DIGEST_END, 1)[0]
    return body.strip(), None


def _extract_digest(text: str) -> str | None:
    """取内嵌的不可变脱敏摘要；没有内嵌段则返回 None（兼容旧 handoff）。"""
    body, err = _extract_digest_checked(text)
    return None if err else body


def _without_embedded_digest(text: str) -> str:
    """移除附录 A 内嵌 digest 段，避免原始会话正文触发 ref/未完成标记误报。"""
    if _DIGEST_BEGIN in text and _DIGEST_END in text:
        head, rest = text.split(_DIGEST_BEGIN, 1)
        if _DIGEST_END in rest:
            return head + rest.rsplit(_DIGEST_END, 1)[1]
    return text


def _collect_refs(text: str) -> list[str]:
    """按“整个引用属于同一事件”收集 session: 后的完整 ref 串。"""

    refs: list[str] = []
    for line in text.splitlines():
        if "session:" not in line:
            continue
        for rest in line.split("session:")[1:]:
            stripped = rest.lstrip(" \t")
            match = _REF_INLINE_RE.match(stripped)
            if not match:
                continue
            end = match.end()
            while True:
                more = _REF_INLINE_RE.search(stripped, end)
                if more and more.start() - end <= 1:
                    end = more.end()
                else:
                    break
            tokens = [tok.rstrip(".:/") for tok in stripped[:end].split()]
            cleaned = " ".join(tok for tok in tokens if tok)
            if cleaned:
                refs.append(cleaned)
    return refs


def _handoff_events(
    agent: str,
    session_id: str,
    metadata: dict[str, object],
    issues: list[str],
    *,
    handoff_path: Path | None = None,
):
    """定位 handoff 的源事件：优先使用记录的真实文件，旧 handoff 回退到重新解析。"""

    pinned = str(metadata.get("source_path") or "")
    if pinned:
        raw_path = Path(pinned)
        hub_root = _hub_root().resolve()
        if ".." in raw_path.parts:
            issues.append(f"source_path 含越界路径段 '..': {pinned}")
            return None
        source_path = raw_path if raw_path.is_absolute() else (hub_root / raw_path)
        resolved = source_path.resolve()
        allowed_roots = [hub_root]
        try:
            ag_root = agent_dir(agent).resolve()
            allowed_roots.append(ag_root)
            if ag_root.parent != ag_root:
                allowed_roots.append(ag_root.parent)
        except (KeyError, OSError):
            pass
        if handoff_path is not None:
            allowed_roots.append(handoff_path.resolve().parent)
        if not any(_is_under_dir(resolved, root) for root in allowed_roots):
            issues.append(f"source_path 超出允许目录范围: {source_path}")
            return None
        if not source_path.is_file():
            issues.append(f"pinned source 文件不存在: {source_path}（无法复核 session refs）")
            return None
        try:
            return _events_at(agent, session_id, source_path)
        except Exception as error:
            issues.append(f"源文件解析失败: {error}")
            return None
    try:
        _, _, events = _session_events(agent, session_id)
        return events
    except Exception as error:
        issues.append(f"源会话无法读取: {error}")
        return None


def _verify_handoff(path: Path) -> tuple[list[str], dict[str, object]]:
    text = path.read_text(encoding="utf-8")
    metadata = _frontmatter(text)
    issues: list[str] = []
    redact.reset_counter()
    if redact.redact(text) != text:
        issues.append(
            f"handoff 命中 {redact.last_hits()} 处敏感模式，请脱敏后再 finalize"
        )

    agent = str(metadata.get("source_agent") or "")
    session_id = str(metadata.get("source_session_id") or "")
    if agent not in agent_keys():
        issues.append(f"source_agent 无效: {agent or '(空)'}")
        return issues, metadata
    if not session_id:
        issues.append("source_session_id 为空")
        return issues, metadata

    expected_hash = str(metadata.get("source_digest_sha256") or "")
    embedded, embed_error = _extract_digest_checked(text)
    if embed_error:
        issues.append(embed_error)
    elif embedded is not None:
        # 新 handoff 以内嵌摘要为准：digests/ 只是可清理缓存。
        actual_hash = hashlib.sha256(embedded.encode("utf-8")).hexdigest()
        if not expected_hash:
            issues.append("source_digest_sha256 缺失（无法校验内嵌 digest）")
        elif actual_hash != expected_hash:
            issues.append("内嵌 digest SHA256 不匹配（摘要疑似被改动）")
    else:
        digest_value = str(metadata.get("source_digest") or "")
        raw_digest = Path(digest_value)
        hub_root = _hub_root().resolve()
        digests_dir = out_dirs()["digests"].resolve()
        if not digest_value or ".." in raw_digest.parts:
            issues.append(f"source_digest 路径无效或含越界段: {digest_value or '(空)'}")
        else:
            digest_path = raw_digest if raw_digest.is_absolute() else (hub_root / raw_digest)
            if not (
                _is_under_dir(digest_path, digests_dir)
                or _is_under_dir(digest_path, hub_root)
            ):
                issues.append(f"source_digest 超出允许目录范围: {digest_path}")
            elif not digest_path.is_file():
                issues.append(f"digest 不存在: {digest_path}")
            else:
                actual_hash = hashlib.sha256(digest_path.read_bytes()).hexdigest()
                if not expected_hash:
                    issues.append("source_digest_sha256 缺失")
                elif actual_hash != expected_hash:
                    issues.append("digest SHA256 不匹配")

    events = _handoff_events(agent, session_id, metadata, issues, handoff_path=path)
    if events is None:
        return issues, metadata

    expected_count = metadata.get("source_event_count")
    if expected_count is not None:
        if isinstance(expected_count, bool):
            issues.append(f"source_event_count 不是有效整数: {expected_count!r}")
        else:
            try:
                expected_int = int(expected_count)
            except (TypeError, ValueError):
                issues.append(f"source_event_count 不是有效整数: {expected_count!r}")
            else:
                if expected_int != len(events):
                    issues.append(
                        f"源事件数不匹配（handoff {expected_int} / 源 {len(events)}；"
                        f"源可能已变化，refs 可能指向不同内容）"
                    )

    refs = _collect_refs(_without_embedded_digest(text))
    if not refs:
        issues.append("未找到任何可机器复核的 session ref")
    for ref in refs:
        # 整体校验：同一 ref 的所有 token 必须命中同一个事件。
        if not any(ref_matches(event.ref, ref) for event in events):
            issues.append(f"ref 未命中: {ref}")
    return issues, metadata


def _resolve_input_path(raw: str) -> Path:
    path = Path(raw).expanduser()
    if path.is_absolute():
        return path
    if path.exists():
        return path.resolve()
    return _hub_root() / path


def cmd_verify(args) -> int:
    path = _resolve_input_path(args.path)
    issues, metadata = _verify_handoff(path)
    result = {
        "path": str(path),
        "status": metadata.get("status"),
        "ok": not issues,
        "issues": issues,
    }
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif issues:
        print("验证失败:")
        for issue in issues:
            print(f"- {issue}")
    else:
        print("验证通过：内嵌 digest/hash 与 session refs 均可复核。")
    return 1 if issues else 0


def cmd_finalize(args) -> int:
    path = _resolve_input_path(args.path)
    text = path.read_text(encoding="utf-8")
    issues, metadata = _verify_handoff(path)
    body_without_digest = _without_embedded_digest(text)
    pending = [
        marker
        for marker in ("（待填写）", "{{", "☐")
        if marker in body_without_digest
    ]
    if pending:
        issues.append("仍含未完成标记: " + ", ".join(pending))
    evidence_section = ""
    if "## 6. Evidence" in body_without_digest:
        evidence_section = body_without_digest.split("## 6. Evidence", 1)[1].split("\n## ", 1)[0]
    if "✓" not in evidence_section:
        issues.append("Evidence 区没有任何已复核标记 ✓")
    if not _collect_refs(evidence_section):
        issues.append("Evidence 区没有可机器复核的 session ref")
    if str(metadata.get("status")) != "draft":
        issues.append("仅能 finalize status=draft 的 handoff")
    if issues:
        raise ValueError("；".join(issues))

    finalized_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    text = re.sub(
        r"(?m)^status:\s*(?:\"draft\"|draft)\s*$",
        f"status: \"final\"\nfinalized_at: {json.dumps(finalized_at)}",
        text,
        count=1,
    )
    drafts_dir = (out_dirs()["handoff"] / "drafts").resolve()
    target = path
    if path.resolve().parent == drafts_dir:
        target = out_dirs()["handoff"] / path.name
        if target.exists():
            raise FileExistsError(f"final handoff 已存在: {target}")
        _atomic_write(target, text)
        # 只移除刚刚验证且位于 handoff/drafts 的精确文件。
        path.unlink()
    else:
        _atomic_write(path, text)
    print(target)
    return 0


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cmd_doctor(args) -> int:
    agents = [args.agent] if args.agent else agent_keys()
    rows: list[dict] = []
    failed = False
    for agent in agents:
        row = {"agent": agent, "path": str(agent_dir(agent))}
        if not agent_dir(agent).exists():
            # 本机未安装该 agent：不算失败，但要显式列出
            row.update(path_exists=False, skipped=True, ok=True, sessions=0)
            rows.append(row)
            continue
        try:
            adapter = _load_adapter(agent)
            sessions = adapter.find_sessions(agent_dir(agent))
            row["sessions"] = len(sessions)
            row["path_exists"] = agent_dir(agent).exists()
            if args.live and sessions:
                sample = sessions[0]
                if sample.path.suffix.lower() in ZST_SUFFIXES and not has_zstd():
                    row["zstd_missing"] = True
                    row["warning"] = (
                        '样本为压缩会话但缺少 zstandard，请运行 pip install "agent-hub[zstd]"'
                    )
                    row["ok"] = True
                else:
                    events = adapter.iter_events(sample.path, sample.session_id)
                    row["sample_events"] = len(events)
                    row["unknown_refs"] = sum(
                        ref_text(event.ref) == "ref=?" for event in events
                    )
                    row["ok"] = bool(row["path_exists"]) and row.get("unknown_refs", 0) == 0
            else:
                row["ok"] = bool(row["path_exists"]) and row.get("unknown_refs", 0) == 0
        except Exception as error:
            row["ok"] = False
            row["error"] = str(error)
        failed = failed or not row["ok"]
        rows.append(row)

    canonical = canonical_skill_path()
    installed_skill = _installed_skill_path()
    installed_exists = installed_skill.is_file()
    if installed_exists:
        skill_ok = canonical.is_file() and _sha256(canonical) == _sha256(installed_skill)
        skill_skipped = False
    else:
        # 未安装 skill 时跳过而不视为 CLI 故障（用户可能仅使用命令行）
        skill_ok = True
        skill_skipped = True
    skill_sync = {
        "canonical": str(canonical),
        "installed": str(installed_skill),
        "installed_exists": installed_exists,
        "skipped": skill_skipped,
        "ok": skill_ok,
    }
    failed = failed or not skill_sync["ok"]

    result = {"agents": rows, "skill_sync": skill_sync, "ok": not failed}
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        for row in rows:
            if row.get("skipped"):
                print(f"SKIP  {row['agent']}: 数据目录不存在 {row['path']}")
                continue
            detail = f"sessions={row.get('sessions', 0)}"
            if row.get("warning"):
                detail += f" warning={row['warning']}"
            elif args.live:
                detail += (
                    f" events={row.get('sample_events', 0)}"
                    f" unknown_refs={row.get('unknown_refs', 0)}"
                )
            if row.get("error"):
                detail += f" error={row['error']}"
            label = "WARN" if row.get("warning") else ("OK" if row["ok"] else "FAIL")
            print(f"{label:4s}  {row['agent']}: {detail}")
        if skill_sync["skipped"]:
            print(f"SKIP  skill sync (未安装到 {installed_skill}，可用 ahub-sync-skill --install 安装)")
        else:
            print(f"{'OK' if skill_sync['ok'] else 'FAIL'}  skill sync")
    return 1 if failed else 0


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("必须大于 0")
    return number


def _add_render_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--full", action="store_true", help="不截断所选内容")
    parser.add_argument(
        "--include-reasoning",
        action="store_true",
        help="显式包含 reasoning/thinking；默认不输出",
    )
    parser.add_argument(
        "--unsafe-raw",
        action="store_true",
        help="危险：关闭默认脱敏；--full 本身不会关闭脱敏",
    )


def _add_budget_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--max-chars",
        type=_positive_int,
        help="输出字符预算上限（按行安全截断，保护 ref 完整）",
    )
    parser.add_argument(
        "--max-tokens",
        type=_positive_int,
        help="输出 token 软预算上限（按 1 token ≈ 3 字符估算，按行安全截断）",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = _HubArgumentParser(prog="ahub", description=__doc__)
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    agents = agent_keys()

    command = sub.add_parser("list", help="列出会话")
    command.add_argument("agent", nargs="?", choices=agents)
    command.add_argument("-n", "--limit", type=_positive_int, default=10)
    command.add_argument("--query", help="按标题/id/thread/cwd 过滤")
    command.add_argument("--cwd", help="按工作目录过滤")
    command.add_argument("--since", help="最后活动日期下限 YYYY-MM-DD")
    command.add_argument("--until", help="最后活动日期上限 YYYY-MM-DD")
    command.add_argument("--all", action="store_true", help="包含已识别子代理会话")
    command.add_argument("--compact", action="store_true", help="极简紧凑 TSV 表格输出（省上下文）")
    _add_budget_flags(command)
    command.add_argument("--json", action="store_true")
    command.add_argument("--unsafe-raw", action="store_true", help="关闭标题/cwd 脱敏")
    command.set_defaults(fn=cmd_list)

    command = sub.add_parser("grep", help="按正文搜索会话（事件级命中 + ref）")
    command.add_argument("query", help="搜索词（默认大小写不敏感字面量；加 --regex 启用正则）")
    command.add_argument("agent", nargs="?", choices=agents)
    command.add_argument(
        "--or",
        dest="or_terms",
        action="append",
        default=[],
        metavar="TERM",
        help="附加 OR 搜索词（可重复，与主词构成并集）",
    )
    command.add_argument(
        "--and",
        dest="and_terms",
        action="append",
        default=[],
        metavar="TERM",
        help="附加 AND 必含词（可重复，要求同一会话同时命中）",
    )
    command.add_argument(
        "-e",
        "--regex",
        action="store_true",
        help="将搜索词按正则表达式（忽略大小写）匹配",
    )
    command.add_argument(
        "--text-only",
        action="store_true",
        help="仅搜索用户与助手正文（跳过 tool_call/tool_result/meta/thinking，大幅降噪）",
    )
    command.add_argument(
        "--role",
        help="仅搜索指定事件类型（逗号分隔: user,assistant,tool_call,tool_result,meta,thinking）",
    )
    command.add_argument(
        "--exclude",
        action="append",
        default=[],
        metavar="SESSION_ID",
        help="排除指定会话 ID 前缀（可重复，如跳过当前会话）",
    )
    command.add_argument("-n", "--limit", type=_positive_int, default=10, help="每个 agent 最多显示的会话数")
    command.add_argument("--max-hits", type=_positive_int, default=3, help="每个会话最多显示的命中数")
    command.add_argument("--context", type=_positive_int, default=80, help="命中两侧保留的字符数")
    command.add_argument("--cwd", help="按工作目录过滤")
    command.add_argument("--since", help="最后活动日期下限 YYYY-MM-DD")
    command.add_argument("--until", help="最后活动日期上限 YYYY-MM-DD")
    command.add_argument("--all", action="store_true", help="包含已识别子代理会话")
    command.add_argument("--include-reasoning", action="store_true", help="同时搜索 thinking（默认不搜不显示）")
    command.add_argument(
        "--no-prefilter",
        action="store_true",
        help="跳过 rg/SQL 预筛逐会话全量解析（怀疑预筛漏检时用）",
    )
    command.add_argument("--compact", action="store_true", help="极简紧凑 TSV 表格输出（每条命中单行，省上下文）")
    _add_budget_flags(command)
    command.add_argument("--json", action="store_true")
    command.add_argument("--unsafe-raw", action="store_true", help="关闭片段脱敏")
    command.set_defaults(fn=cmd_grep)

    for name, function in (("show", cmd_show), ("digest", cmd_digest)):
        command = sub.add_parser(name, help=f"{name} 会话")
        command.add_argument(
            "target",
            nargs="+",
            metavar="[agent] prefix",
            help="[agent] <会话 ID>（省略 agent 时自动跨平台定位）",
        )
        if name == "show":
            command.add_argument(
                "--checkpoint",
                "--compact-summary",
                dest="checkpoint",
                action="store_true",
                help="只读压缩摘要模式：默认精准提取最新一条 compact/checkpoint 摘要正文（适合刚压缩会话低 token 续接）",
            )
            command.add_argument(
                "--all-checkpoints",
                action="store_true",
                help="输出全部历史 compact/checkpoint 压缩摘要节点（自动启用 --checkpoint 模式）",
            )
            command.add_argument(
                "--with-tail",
                action="store_true",
                help="在最新压缩摘要后附带压缩点之后的新增对话、失败项与涉及文件（自动启用 --checkpoint 模式）",
            )
            command.add_argument(
                "--with-tools",
                action="store_true",
                help="展开逐条工具调用与工具结果（默认精简模式折叠成功工具记录）",
            )
            command.add_argument(
                "--compact",
                action="store_true",
                help="精简模式（show 默认已启用，显式传入用于语义对齐）",
            )
            _add_budget_flags(command)
        _add_render_flags(command)
        command.set_defaults(fn=function)

    command = sub.add_parser("files", help="列出会话涉及文件")
    command.add_argument(
        "target",
        nargs="+",
        metavar="[agent] prefix",
        help="[agent] <会话 ID>（省略 agent 时自动跨平台定位）",
    )
    command.add_argument("--actions", action="store_true", help="同时显示动作和置信度")
    command.add_argument("--include-reasoning", action="store_true", help="显式包含 reasoning 来源的文件")
    command.add_argument("--unsafe-raw", action="store_true", help="关闭路径脱敏")
    command.add_argument("--json", action="store_true")
    command.set_defaults(fn=cmd_files)

    command = sub.add_parser("handoff", help="原子生成 digest + draft handoff")
    command.add_argument(
        "target",
        nargs="+",
        metavar="[agent] prefix",
        help="[agent] <会话 ID>（省略 agent 时自动跨平台定位）",
    )
    command.add_argument("-o", "--out")
    command.add_argument("--goal")
    command.add_argument("--force", action="store_true", help="覆盖已存在的 draft（默认禁止，保护人工填写）")
    command.add_argument("--full", action="store_true", help="digest 不截断")
    command.add_argument("--include-reasoning", action="store_true")
    command.set_defaults(fn=cmd_handoff)

    command = sub.add_parser("source", help="按 ref 回查归一化源事件")
    command.add_argument(
        "target",
        nargs="+",
        metavar="[agent] prefix ref",
        help="[agent] <会话 ID> <ref...>（如 line=42 或 part=<id>）",
    )
    command.add_argument("--include-reasoning", action="store_true", help="默认不回显 thinking；显式包含才输出")
    command.add_argument("--unsafe-raw", action="store_true")
    _add_budget_flags(command)
    command.add_argument("--json", action="store_true")
    command.set_defaults(fn=cmd_source)

    command = sub.add_parser("verify", help="验证 handoff 的 digest/hash/session refs")
    command.add_argument("path")
    command.add_argument("--json", action="store_true")
    command.set_defaults(fn=cmd_verify)

    command = sub.add_parser("finalize", help="验证并把完整 draft 标记为 final")
    command.add_argument("path")
    command.set_defaults(fn=cmd_finalize)

    command = sub.add_parser("doctor", help="检查数据源、适配器和 skill 同步状态")
    command.add_argument("agent", nargs="?", choices=agents)
    command.add_argument("--live", action="store_true", help="解析每个 agent 最近一条会话")
    command.add_argument("--json", action="store_true")
    command.set_defaults(fn=cmd_doctor)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        return int(args.fn(args) or 0)
    except (KeyboardInterrupt, BrokenPipeError):
        return 130
    except Exception as error:
        print(f"错误: {type(error).__name__}: {error}", file=sys.stderr)
        hint = _error_hint(error, sys.argv[1:])
        if hint:
            print(f"提示: {hint}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
