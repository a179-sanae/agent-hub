"""检查或显式安装 agent-hub 的 SKILL.md 到 Agent 技能目录。"""
from __future__ import annotations

import argparse
import hashlib
import os
import tempfile
from pathlib import Path

from agent_hub.core.registry import canonical_skill_path, default_installed_skill_path


SOURCE = canonical_skill_path()
DEFAULT_DESTINATION = default_installed_skill_path()


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _install(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
    )
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        temp_path.write_bytes(source.read_bytes())
        os.replace(temp_path, destination)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", action="store_true", help="显式覆盖安装 Skill 副本")
    parser.add_argument(
        "--destination",
        type=Path,
        default=DEFAULT_DESTINATION,
        help="安装目标路径（默认 ~/.agents/skills/agent-hub/SKILL.md，可用 AGENT_HUB_SKILL_PATH 覆盖）",
    )
    args = parser.parse_args()

    source = canonical_skill_path()
    if not source.is_file():
        parser.error(f"canonical skill 不存在: {source}")
    if args.install:
        _install(source, args.destination)
    if not args.destination.is_file():
        print(f"FAIL: 安装副本不存在: {args.destination}")
        return 1
    same = _hash(source) == _hash(args.destination)
    print(f"{'OK' if same else 'FAIL'}: {source} -> {args.destination}")
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())
