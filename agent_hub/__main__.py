"""Allow running via `python -m agent_hub`."""
from __future__ import annotations

from agent_hub.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
