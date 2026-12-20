"""兼容入口：直接运行 `python tools/hub.py` 时转发到 `agent_hub.cli`."""
from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from agent_hub.cli import *  # noqa: E402, F401, F403
from agent_hub.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
