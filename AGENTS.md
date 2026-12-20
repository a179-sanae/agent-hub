# agent-hub

Development rules for working inside this repository.

## Invariants

1. `agent_hub/registry.json` is the authoritative inventory of supported harnesses, data paths, and storage formats.
2. Always treat session stores as read-only. Use `ahub` / `python -m agent_hub` instead of ad-hoc scripts that parse raw JSONL or SQLite files directly (narrow schema inspection while debugging an adapter is the only exception).
3. `digests/` and `handoff/drafts/` are disposable git-ignored intermediates. Never commit private sessions, transcripts, or personal handoffs into the repository.
4. Every JSONL event must emit an exact `line=N` ref; every SQLite or FTS event must emit an exact `part=<id>` ref.
5. `--full` removes truncation only; it never disables redaction or enables reasoning output. Never generate a handoff with `--unsafe-raw`.
6. Keep `SKILL.md` and `agent_hub/data/SKILL.md` byte-identical (guarded by `tests/test_core.py`).

## Commands

```bash
python -m unittest discover -s tests -v
python -m agent_hub doctor --live
python -m agent_hub.sync_skill
```

## Layout

| Path | Role |
| :--- | :--- |
| `agent_hub/registry.json` | Harness data paths, schemas, and verification notes |
| `agent_hub/core/` | Unified session/event/ref model, digest, redaction, resolver, SQL/zstd helpers |
| `agent_hub/adapters/` | Nine read-only harness adapters |
| `agent_hub/cli.py` | CLI entrypoint (`ahub`, `agent-hub`) |
| `agent_hub/sync_skill.py` | Skill SHA256 checker and installer (`ahub-sync-skill`) |
| `agent_hub/templates/handoff.md` | Handoff v2 draft template |
| `tools/` | Thin compatibility wrappers for running directly from a repo checkout |
| `tests/` | Anonymous fixture and regression suite (`unittest`) |

When changing adapters, refs, redaction, or handoff contracts, add anonymous fixture tests and run the full `unittest` suite plus `doctor --live` before finishing.
