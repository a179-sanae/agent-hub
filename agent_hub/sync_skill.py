"""检查或显式安装 agent-hub 的 SKILL.md 到 Agent 技能目录。"""
from __future__ import annotations

import argparse
import hashlib
import os
import tempfile
from pathlib import Path

from agent_hub.core.registry import canonical_skill_path, default_installed_skill_path


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _install(source: Path, destination: Path) -> None:
    destination = destination.expanduser()
    if destination.is_symlink():
        try:
            if destination.resolve(strict=True) == source.resolve(strict=True):
                return
        except OSError:
            pass
        raise ValueError(f"安装目标为符号链接，拒绝覆盖: {destination}")
    if destination.exists() and destination.is_dir():
        raise IsADirectoryError(f"安装目标为目录，请指定具体文件路径: {destination}")
    if destination.exists():
        try:
            if destination.resolve(strict=True) == source.resolve(strict=True):
                return
        except OSError:
            pass

    destination.parent.mkdir(parents=True, exist_ok=True)
    data = source.read_bytes()
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        if os.name != "nt":
            os.chmod(temp_path, 0o644)
        os.replace(temp_path, destination)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", action="store_true", help="显式覆盖安装 Skill 副本")
    parser.add_argument(
        "--destination",
        type=Path,
        default=None,
        help="安装目标路径（默认 ~/.agents/skills/agent-hub/SKILL.md，可用 AGENT_HUB_SKILL_PATH 覆盖）",
    )
    args = parser.parse_args(argv)

    source = canonical_skill_path()
    if not source.is_file():
        parser.error(f"canonical skill 不存在: {source}")

    destination = (
        args.destination.expanduser()
        if args.destination is not None
        else default_installed_skill_path()
    )
    if args.install:
        try:
            _install(source, destination)
        except (ValueError, OSError) as error:
            print(f"FAIL: {error}")
            return 1
    if destination.is_dir():
        print(f"FAIL: 安装目标为目录而非文件: {destination}")
        return 1
    if not destination.is_file():
        print(f"FAIL: 安装副本不存在: {destination}")
        return 1
    same = _hash(source) == _hash(destination)
    print(f"{'OK' if same else 'FAIL'}: {source} -> {destination}")
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())
