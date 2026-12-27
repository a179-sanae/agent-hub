# agent-hub

[English README](./README.md)

个人自用的跨 harness 会话共享与检索工具。

平时会在好几个 AI 编程工具之间切来切去，换工具后经常找不到之前聊过什么、改过哪些文件，或者想让另一个 Agent 接着干。`agent-hub`（命令简写 `ahub`）以**只读**方式解析本地落盘的会话记录，把它们整理成默认脱敏、带精确出处定位的摘要，也可以生成可校验的交接单，方便跨工具接手。

## 支持的 9 个 Harness

| 代号 | 工具 | 存储格式 | 默认数据目录 |
| :--- | :--- | :--- | :--- |
| `antigravity` | Google Antigravity | 事件 JSONL + 老会话 SQLite FTS 兜底 | `~/.gemini/antigravity/brain` |
| `claude_code` | Claude Code | 事件 JSONL（含 `subagents/` 子代理） | `~/.claude/projects` |
| `codex` | OpenAI Codex CLI | Rollout JSONL 与 `.jsonl.zst`（覆盖 `sessions/` 和 `archived_sessions/`） | `~/.codex/sessions` |
| `pi` | pi (earendil-works) | v3 树状 JSONL（按 `parentId` 回溯最新主干） | `~/.pi/agent/sessions` |
| `dsh` | DeepSeek Harness | v4 `.jsonl.zstd` 或明文 JSONL | `~/.dsh/sessions` |
| `zcode` | ZCode (ZAI) | SQLite（`db/db.sqlite`，主会话与子代理）+ JSONL 兜底 | `~/.zcode/cli` |
| `opencode` | opencode | SQLite（`opencode.db`） | `~/.local/share/opencode` |
| `alma` | Alma (Electron) | SQLite（`chat_threads.db`） | Windows: `~/AppData/Roaming/alma`<br>macOS: `~/Library/Application Support/alma`<br>Linux: `~/.config/alma` |
| `workbuddy` | WorkBuddy / CodeBuddy | 树状 JSONL（按 `parentId` 走主干，剔除编辑重发侧支） | `~/.workbuddy-ai/projects` |

如果某个工具的数据目录不在默认位置，可以用环境变量覆盖：`AGENT_HUB_<代号大写>_DIR`（例如 `AGENT_HUB_CODEX_DIR`、`AGENT_HUB_ALMA_DIR`）。

## 安装

需要 Python 3.10 及以上。核心功能只依赖 Python 标准库；如果本地有压缩过的 `codex` 归档或 `dsh` 会话（`.zst` / `.zstd`），在 Python 3.14 以下需要额外装可选依赖 `zstandard`（Python 3.14+ 自动走标准库）。

```bash
# 用 uv 安装全局命令（推荐）
uv tool install "agent-hub[zstd] @ git+https://github.com/a179-sanae/agent-hub.git"

# 或者用 pip 安装
pip install "agent-hub[zstd] @ git+https://github.com/a179-sanae/agent-hub.git"

# 本地拉源码开发安装
git clone https://github.com/a179-sanae/agent-hub.git
cd agent-hub
pip install -e ".[zstd]"
```

如果不读压缩会话，去掉 `[zstd]` 就是零第三方依赖安装。本机装有 `ripgrep`（`rg`）时会自动用来加速 JSONL 正文搜索，没装会自动回退到纯 Python 扫描。

### 作为 Agent Skill 接入

仓库自带 `SKILL.md`，安装后可以让支持 Skill 的 Agent 知道什么时候直接调 `ahub`，不用自己写临时脚本翻原始日志。

```bash
# 检查同步状态
ahub-sync-skill

# 安装到默认目录 ~/.agents/skills/agent-hub/SKILL.md
ahub-sync-skill --install

# 或指定自定义路径（也可设环境变量 AGENT_HUB_SKILL_PATH）
ahub-sync-skill --install --destination ~/.claude/skills/agent-hub/SKILL.md
```

## 常用用法

```bash
# 检查本机装了哪些 harness，并对每个实测解析最新一条会话
ahub doctor --live

# 列出最近会话（默认折叠子代理，加 --all 展开；--compact 输出单行 TSV 省上下文）
ahub list -n 10
ahub list antigravity --query "关键词" --compact

# 跨平台搜正文（建议先加 --text-only，只搜用户和助手正文，避开大段工具输出和系统注入噪音）
ahub grep "关键词" --text-only --since 2026-12-01
ahub grep "词A" --and "词B" --text-only
ahub grep "词A" --or "词B" --exclude "<当前会话ID>" --max-tokens 1500

# 看某条会话的精简接手摘要（已知 ID 时可省略平台名，自动跨平台定位）
ahub show 01a06eed --max-tokens 2500
ahub show pi 01a06eed --with-tools

# 接手刚刚压缩过（compact/checkpoint）的会话：只读提取最新完整压缩摘要，可选附带压缩后增量
ahub show 67d30d15 --checkpoint
ahub show 67d30d15 --checkpoint --with-tail
ahub show 67d30d15 --all-checkpoints --max-tokens 4000

# 看会话涉及了哪些文件，以及是修改、读取还是仅提及
ahub files 01a06eed --actions

# 按摘要里的出处标记回查原始事件（核对细节防幻觉）
ahub source 01a06eed "line=42"
```

## 全部子命令

| 命令 | 作用 |
| :--- | :--- |
| `list [agent]` | 按最后活跃时间倒序列会话，支持 `-n/--limit` / `--query` / `--cwd` / `--since` / `--until` / `--all` / `--compact` / `--max-chars` / `--max-tokens` / `--json` / `--unsafe-raw` |
| `grep query [agent]` | 并行搜会话正文，支持 `--text-only` / `--role` / `--and` / `--or` / `-e/--regex` / `--exclude` / `-n/--limit` / `--max-hits` / `--context` / `--cwd` / `--since` / `--until` / `--all` / `--include-reasoning` / `--no-prefilter` / `--compact` / `--max-chars` / `--max-tokens` / `--json` / `--unsafe-raw` |
| `show [agent] id` | 输出精简接手视图（目标、近期结论、文件清单、工具次数与失败项），支持 `--checkpoint`/`--compact-summary`（只读最新压缩摘要）/ `--all-checkpoints` / `--with-tail`（附带压缩点后新增对话与文件）/ `--with-tools` / `--compact` / `--full` / `--include-reasoning` / `--unsafe-raw` / `--max-chars` / `--max-tokens` |
| `digest [agent] id` | 把摘要落盘到 `digests/` 作为本地缓存，支持 `--full` / `--include-reasoning` / `--unsafe-raw` |
| `files [agent] id` | 提取会话涉及的文件清单，`--actions` 标注 `edit` / `read` / `mention` 及置信度；支持 `--include-reasoning` / `--unsafe-raw` / `--json` |
| `source [agent] id ref...` | 按精确出处回查单条事件（JSONL 用 `line=N`，SQLite/FTS 用 `part=<id>`），支持 `--include-reasoning` / `--unsafe-raw` / `--max-chars` / `--max-tokens` / `--json` |
| `handoff [agent] id` | 在 `handoff/drafts/` 生成交接单草稿，内嵌带 SHA256 校验的脱敏摘要；支持 `-o/--out` / `--goal` / `--force`（覆盖已有草稿）/ `--full` / `--include-reasoning` |
| `verify path` | 校验交接单里的摘要哈希、敏感词残留，以及所有 `session:` 引用是否真实命中源会话；支持 `--json` |
| `finalize path` | 校验通过且没有待填项和未勾选证据后，标记为 `final` 并移入 `handoff/` |
| `doctor [agent]` | 检查本地数据源与 Skill 同步状态；加 `--live` 解析最近一条会话并校验无未知引用（`ref=?`），支持 `--json` |

全局支持 `--version` 查看当前版本号。通过 `pip` / `uv` 安装到全局后，`digests/` 和 `handoff/` 默认写到 `~/.agent-hub`（可用 `AGENT_HUB_HOME` 覆盖）；在源码仓库内直接运行时，写到仓库自身的 `digests/` 和 `handoff/`。

## 安全默认项

- **源数据只读**：绝不修改任何 harness 自己的数据库或日志文件。
- **默认先脱敏再截断**：输出边界自动遮蔽常见 API Key、Bearer/Basic 鉴权头、Token、Cookie、密码、URL 凭据和 PEM 私钥块。脱敏只是防手滑护栏，分享前仍应人工看一遍。
- **默认不输出思考过程**：`show` / `grep` / `files` / `source` 默认跳过 reasoning/thinking，需要时显式加 `--include-reasoning`。
- **边界不串味**：`--full` 只取消长度截断，不会关闭脱敏，也不会隐式打开 reasoning；生成 `handoff` 时不允许 `--unsafe-raw`。

## 已知边界

- 这是按我个人日常工作流写出来的自用工具，目前主要在 **Windows 10/11** 上长期实测；macOS 和 Linux 路径按常见目录做了适配，也支持环境变量覆盖，但没有在 macOS/Linux 上把 9 个工具逐一跑过。
- 各个上游 harness 的本地存储格式随时可能改版；遇到解析异常时先跑一遍 `ahub doctor --live` 就能定位到具体哪一个适配器变了。

## 本地测试

```bash
python -m unittest discover -s tests -v
python -m agent_hub doctor --live
```

## 许可

MIT
