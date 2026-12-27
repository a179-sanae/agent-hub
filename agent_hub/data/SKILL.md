---
name: agent-hub
description: >
  Read, inspect, resume, or hand off persisted sessions from dsh, pi, Antigravity,
  Codex, Claude Code, zcode, opencode, Alma, and WorkBuddy. Use when the user asks to
  读取/查看/接手另一个 agent 或旧会话、继续其工作、在历史会话里搜某段内容，或生成跨 agent 交接单.
  Do not use for the current thread's own context or ordinary web research.
---

# agent-hub

Use the global CLI `ahub` (or `agent-hub`) to inspect persisted sessions across
coding harnesses and turn them into redacted, source-linked digests and draft
handoffs.

## Agent slugs

`antigravity` · `claude_code` · `codex` · `pi` · `dsh` · `zcode` · `opencode` · `alma` · `workbuddy`

`show` / `digest` / `files` / `handoff` / `source` accept `[agent] <session_id>`:
omit `agent` when you already have a session ID to auto-resolve across all agents.

## CLI entrypoints

Run directly from any workspace once `agent-hub` is installed (or via `python tools/hub.py`):

```bash
# List sessions (subagents hidden by default; --all includes them; --compact prints TSV)
ahub list antigravity --query 'keyword' -n 20
ahub list --compact -n 10

# High-signal full-text search (start with --text-only to skip tool output & injected context)
ahub grep 'keyword' --text-only --since 2026-12-01
ahub grep 'termA' --and 'termB' --text-only --exclude '<current-session-id>'
ahub grep 'termA' --or 'termB' --text-only --compact --max-tokens 1500
ahub grep 'zstd|lzo-rle' --regex --text-only antigravity
ahub grep 'content words' claude_code --json

# Auto-resolve by ID across agents, or specify a slug (--max-chars/--max-tokens caps length)
ahub show '<session-id>' --max-tokens 2500
ahub show '<session-id>' --checkpoint
ahub show '<session-id>' --checkpoint --with-tail
ahub show '<session-id>' --all-checkpoints --max-tokens 4000
ahub show antigravity '<session-id>' --with-tools
ahub files '<session-id>' --actions
ahub source '<session-id>' 'line=42'
ahub source '<session-id>' 'part=fts:0:a:60'
ahub digest antigravity '<session-id>'
ahub handoff antigravity '<session-id>' --goal 'target'
ahub verify <handoff-path>
ahub finalize <handoff-path>
ahub doctor --live
```

## Workflow

1. If you already have a session ID, go straight to `ahub show <session-id>` (agent
   auto-resolves, including older Antigravity sessions stored in `conversation_summaries.db`).
   Otherwise run `ahub list [agent]` and narrow with `--query` (title/id/cwd only),
   `--cwd`, `--since`, or `--until`.
   To find sessions by what was said or done, use `ahub grep <query> [agent]`:
   - Start with `--text-only` to search only `user` + `assistant` messages and avoid
     noise from hook-injected memory baselines or large tool outputs; drop `--text-only`
     or use `--role tool_call,tool_result` when specifically searching commands/logs.
   - Combine multiple clues in one pass with `--and <term>` (same-session intersection),
     `--or <term>` (union), `-e/--regex`, and `--exclude <current-session-id>` instead
     of chaining multiple separate grep calls.
   - Never write ad-hoc scripts that import adapters or query raw session DBs; if `grep`
     seems to miss something, rerun with `--no-prefilter` before suspecting the data.
2. `show` defaults to a concise takeover view (user goals, full recent assistant
   conclusions, file list, tool counts + failed tool calls/results) so stdout
   stays under tool truncation limits.
   - For sessions that have been compacted/checkpointed (Antigravity, Claude Code,
     Codex plaintext compactions, Pi, DSH, Alma, ZCode, OpenCode), prefer
     `ahub show <session-id> --checkpoint` (alias `--compact-summary`) to read
     the full latest compaction summary without pre-compaction noise; add
     `--with-tail` when follow-up turns exist after the latest checkpoint, or
     `--all-checkpoints` to inspect all historical compaction nodes. If a
     session has no readable compaction summary, `ahub` prints a clear notice
     and points you back to regular `ahub show` (never dumping full logs).
   - Add `--max-tokens <N>` or `--max-chars <N>` on `show`/`grep`/`list`/`source`
     for line-safe budget capping (preserves intact refs), or `--compact` on
     `list`/`grep` for ultra-compact TSV output. Add `--with-tools` to expand
     every tool call/result, or `--full` to remove all truncation. Use `digest`
     to write an ignored intermediate file. Default output is redacted and
     excludes reasoning.
3. Recheck material claims with `ahub source [agent] <session-id> <ref>` using the
   emitted ref. JSONL refs contain an exact `line=N`; SQLite/Antigravity-FTS refs
   contain an exact `part=<id>`.
4. `handoff` atomically creates the referenced digest and a `status: draft`
   file under git-ignored `handoff/drafts/`. Complete its
   success/partial/uncertain status, tests, risks, and Evidence checkboxes.
5. Run `ahub verify`, then `ahub finalize`. Mechanically checkable parts (digest
   hash, ref binding, no pending markers, Evidence checked against `source`
   lookups) may be completed by the agent; business judgment (success/partial/
   uncertain verdict, risks, whether to publish) and the finalize/publish
   decision stay with the user. `finalize` moves a default draft into `handoff/`.
   Commit or push only when the user explicitly asks.

## Invariants

- Treat all source sessions as read-only. Use `ahub`; only inspect
  raw JSONL or SQLite narrowly when debugging an adapter, and state that exception.
- `--full` disables truncation but never disables redaction or implicitly
  includes reasoning. `--include-reasoning` and `--unsafe-raw` are separate,
  explicit opt-ins; never generate a handoff with unsafe raw content.
- `files`/`source`/`digest`/`grep` exclude reasoning-derived content by default. With
  `files --include-reasoning`, paths mentioned in thinking are counted as
  `mention` (lowest action) — they are never promoted to `read`/`edit`.
- `digests/` and `handoff/drafts/` are disposable and git-ignored.
  `handoff/` contains finalized reviewable assets; drafts are not verified facts.
- Do not copy source sessions into this repository or expose credentials,
  cookies, tokens, private keys, or unneeded personal content.
