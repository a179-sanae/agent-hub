"""registry.json 加载与跨平台路径解析（唯一事实源）。"""
from __future__ import annotations

import functools
import json
import os
import sys
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PKG_ROOT.parent
HOME = Path.home()


def _platform_key() -> str:
    if sys.platform == "win32":
        return "windows"
    if sys.platform == "darwin":
        return "darwin"
    return "linux"


def is_repo_checkout() -> bool:
    """判断当前是否运行在源码仓库目录中（而非只读 site-packages 安装目录）。"""
    return (
        (REPO_ROOT / "pyproject.toml").is_file()
        and (REPO_ROOT / "agent_hub" / "registry.json").is_file()
    )


def workspace_root() -> Path:
    """可写工作目录：环境变量 AGENT_HUB_HOME > 源码仓库根 > ~/.agent-hub。"""
    override = os.environ.get("AGENT_HUB_HOME", "").strip()
    if override:
        return Path(override).expanduser()
    if is_repo_checkout():
        return REPO_ROOT
    return Path.home() / ".agent-hub"


# 兼容旧引用名 HUB_ROOT
HUB_ROOT = workspace_root()


@functools.lru_cache(maxsize=1)
def _load_registry_cached() -> dict:
    with open(PKG_ROOT / "registry.json", encoding="utf-8") as f:
        return json.load(f)


def load_registry() -> dict:
    return _load_registry_cached()


def agent_keys() -> list[str]:
    return list(load_registry()["agents"].keys())


def agent_dir(agent: str) -> Path:
    """agent 的数据根目录（支持环境变量覆盖与按操作系统解析）。"""
    reg = load_registry()["agents"]
    if agent not in reg:
        raise KeyError(f"未知 agent: {agent}（可用: {', '.join(reg)}）")

    env_key = f"AGENT_HUB_{agent.upper()}_DIR"
    override = os.environ.get(env_key, "").strip()
    if override:
        return Path(override).expanduser()

    entry = reg[agent]
    platform_dirs = entry.get("data_dirs")
    if isinstance(platform_dirs, dict):
        plat = _platform_key()
        if platform_dirs.get(plat):
            return Path(platform_dirs[plat]).expanduser()

    return Path(entry["data_dir"]).expanduser()


def out_dirs() -> dict[str, Path]:
    ws = workspace_root()
    return {
        "digests": ws / "digests",
        "handoff": ws / "handoff",
        "templates": PKG_ROOT / "templates",
    }


def canonical_skill_path() -> Path:
    """优先使用仓库根目录的 SKILL.md，打包安装后回退到内置副本。"""
    repo_skill = REPO_ROOT / "SKILL.md"
    if is_repo_checkout() and repo_skill.is_file():
        return repo_skill
    return PKG_ROOT / "data" / "SKILL.md"


def default_installed_skill_path() -> Path:
    """已安装 Skill 的目标路径，支持 AGENT_HUB_SKILL_PATH 覆盖。"""
    override = os.environ.get("AGENT_HUB_SKILL_PATH", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".agents" / "skills" / "agent-hub" / "SKILL.md"
