# agent-hub

[中文文档 (Chinese)](./README.zh-CN.md)

A personal CLI tool for sharing, searching, and handing off local sessions across AI coding harnesses.

I switch between several coding agents every day and got tired of losing context whenever I moved a task from one harness to another. `agent-hub` (`ahub`) reads local session files in **read-only** mode, normalizes them into redacted, source-linked digests, and generates verifiable draft handoffs so another agent (or future me) can pick up right where the last one stopped.

## Supported Harnesses

| Slug | Harness | Storage Format | Default Path |
| :--- | :--- | :--- | :--- |
| `antigravity` | Google Antigravity | Event JSONL + SQLite FTS fallback for older cleaned sessions | `~/.gemini/antigravity/brain` |
| `claude_code` | Claude Code | Event JSONL (main + `subagents/`) | `~/.claude/projects` |
| `codex` | OpenAI Codex CLI | Rollout JSONL & `.jsonl.zst` (`sessions/` + `archived_sessions/`) | `~/.codex/sessions` |
| `pi` | pi (earendil-works) | v3 tree JSONL (follows latest leaf via `parentId`) | `~/.pi/agent/sessions` |
| `dsh` | DeepSeek Harness | v4 `.jsonl.zstd` / plain JSONL | `~/.dsh/sessions` |
| `zcode` | ZCode (ZAI) | SQLite (`db/db.sqlite`, main + subagents) + JSONL fallback | `~/.zcode/cli` |
| `opencode` | opencode | SQLite (`opencode.db`) | `~/.local/share/opencode` |
| `alma` | Alma (Electron) | SQLite (`chat_threads.db`) | Windows: `~/AppData/Roaming/alma`<br>macOS: `~/Library/Application Support/alma`<br>Linux: `~/.config/alma` |
| `workbuddy` | WorkBuddy / CodeBuddy | Tree JSONL (follows latest leaf via `parentId`) | `~/.workbuddy-ai/projects` |

Any harness path can be overridden with an environment variable: `AGENT_HUB_<SLUG>_DIR` (for example, `AGENT_HUB_CODEX_DIR` or `AGENT_HUB_ALMA_DIR`).

## Install

Requires Python 3.10+. The core uses only the Python standard library; reading `.zst` / `.zstd` compressed sessions (`codex` archives and `dsh`) requires `zstandard` on Python < 3.14 (Python 3.14+ uses stdlib `compression.zstd`).

```bash
# Install with uv (recommended)
uv tool install "agent-hub[zstd] @ git+https://github.com/a179-sanae/agent-hub.git"

# Or install with pip
pip install "agent-hub[zstd] @ git+https://github.com/a179-sanae/agent-hub.git"

# Or editable install from a local clone
git clone https://github.com/a179-sanae/agent-hub.git
cd agent-hub
pip install -e ".[zstd]"
```

If you do not use compressed `codex` or `dsh` sessions, drop `[zstd]` for a zero-dependency install. Installing `ripgrep` (`rg`) is optional and speeds up `grep` prefiltering on JSONL stores; without it, `ahub` falls back to pure Python scanning.

### Install as an Agent Skill

`SKILL.md` teaches your coding agent when and how to call `ahub` instead of writing ad-hoc parsers against raw session files.

```bash
# Check sync status
ahub-sync-skill

# Install to ~/.agents/skills/agent-hub/SKILL.md
ahub-sync-skill --install

# Or specify a custom skill path (also supports AGENT_HUB_SKILL_PATH)
ahub-sync-skill --install --destination ~/.claude/skills/agent-hub/SKILL.md
```

## Quick Start

```bash
# Check which harnesses are present on this machine
ahub doctor --live

# List recent sessions (subagents hidden by default; add --all to show them)
ahub list -n 10
ahub list antigravity --query "migration" --compact

# Search session contents across all harnesses
# Start with --text-only to skip tool output and injected prompt noise
ahub grep "zstd" --text-only --since 2026-12-01
ahub grep "zstd" --and "lzo-rle" --text-only
ahub grep "termA" --or "termB" --exclude "<current-session-id>" --max-tokens 1500

# Read a concise takeover digest (agent slug is optional when passing an ID)
ahub show 01a06eed --max-tokens 2500
ahub show pi 01a06eed --with-tools

# Low-token takeover for a compacted/checkpointed session (latest summary + optional tail)
ahub show 67d30d15 --checkpoint
ahub show 67d30d15 --checkpoint --with-tail
ahub show 67d30d15 --all-checkpoints --max-tokens 4000

# Inspect touched files with inferred actions (edit / read / mention)
ahub files 01a06eed --actions

# Verify a specific quote or event by its exact ref
ahub source 01a06eed "line=42"
```

## Commands

| Command | What it does |
| :--- | :--- |
| `list [agent]` | List sessions ordered by last activity. Supports `-n/--limit`, `--query`, `--cwd`, `--since`, `--until`, `--all`, `--compact`, `--max-chars`, `--max-tokens`, `--json`, `--unsafe-raw`. |
| `grep query [agent]` | Parallel event-level content search. Supports `--text-only`, `--role`, `--and`, `--or`, `-e/--regex`, `--exclude`, `-n/--limit`, `--max-hits`, `--context`, `--cwd`, `--since`, `--until`, `--all`, `--include-reasoning`, `--no-prefilter`, `--compact`, `--max-chars`, `--max-tokens`, `--json`, `--unsafe-raw`. |
| `show [agent] id` | Print a redacted takeover view to stdout (auto-resolves agent if omitted). Supports `--checkpoint`/`--compact-summary` (read-only latest compaction summary), `--all-checkpoints`, `--with-tail` (post-compaction incremental turns/files), `--with-tools`, `--compact`, `--full`, `--include-reasoning`, `--unsafe-raw`, `--max-chars`, `--max-tokens`. |
| `digest [agent] id` | Write a digest markdown file into `digests/`. Supports `--full`, `--include-reasoning`, `--unsafe-raw`. |
| `files [agent] id` | List files referenced in the session (`--actions` adds `edit`/`read`/`mention` and confidence). Supports `--include-reasoning`, `--unsafe-raw`, `--json`. |
| `source [agent] id ref...` | Look up normalized source events by exact ref (`line=N` for JSONL, `part=<id>` for SQLite/FTS). Supports `--include-reasoning`, `--unsafe-raw`, `--max-chars`, `--max-tokens`, `--json`. |
| `handoff [agent] id` | Generate a draft handoff in `handoff/drafts/` with an embedded SHA256-pinned digest. Supports `-o/--out`, `--goal`, `--force` (required to overwrite), `--full`, `--include-reasoning`. |
| `verify path` | Verify embedded digest SHA256, redaction safety, and that every `session:` ref resolves to the pinned source file. Supports `--json`. |
| `finalize path` | After verification passes and no pending markers (`☐` / placeholders) remain, mark as `final` and move from `handoff/drafts/` to `handoff/`. |
| `doctor [agent]` | Check local data directories and skill sync. Add `--live` to parse the latest session per installed harness and verify zero `ref=?` entries; supports `--json`. |

Pass `--version` to print the installed `agent-hub` version. When installed as a package outside a git checkout, generated `digests/` and `handoff/` files are written under `~/.agent-hub` (override with `AGENT_HUB_HOME`). Inside a source checkout, they are written to the repo's `digests/` and `handoff/` directories.

## Safety Defaults

- **Read-only on source stores**: `ahub` never modifies any harness database or JSONL log.
- **Redacted by default**: `agent_hub/core/redact.py` masks common API keys, Bearer/Basic headers, tokens, cookies, passwords, URL credentials, and PEM private keys before truncation. Redaction is a guardrail, not a substitute for reviewing files before sharing.
- **No reasoning by default**: `thinking` / reasoning blocks are excluded from `show`, `grep`, `files`, and `source` unless `--include-reasoning` is explicitly passed.
- **Explicit opt-ins**: `--full` only removes length truncation; it never turns off redaction (`--unsafe-raw`) or enables reasoning. `handoff` never allows `--unsafe-raw`.

## Caveats & Scope

- This started as a personal tool and has been verified primarily on **Windows 10/11**. macOS and Linux default paths follow standard locations and can be overridden with `AGENT_HUB_<SLUG>_DIR`, but not every desktop harness has been live-tested on macOS/Linux.
- Upstream harnesses change their local storage formats without notice. If an adapter stops matching a newer version, `ahub doctor --live` will catch it quickly.

## Development

```bash
python -m unittest discover -s tests -v
python -m agent_hub doctor --live
```

## License

MIT
