---
handoff_schema: 2
status: "draft"
source_agent: "{{agent}}"
source_session_id: "{{session_id}}"
source_thread_id: "{{thread_id}}"
source_digest: "{{digest}}"
source_digest_sha256: "{{digest_sha256}}"
source_path: "{{source_path}}"
source_event_count: {{source_event_count}}
generated_at: "{{generated_at}}"
---

# 交接单：{{goal}}

- 来源日期：{{date}}；模型：{{model}}
- 原工作目录：{{cwd}}
- 状态口径：success = 已实测通过；partial = 部分完成；uncertain = 尚未验证。

## 1. 目标与范围

{{context}}

## 2. 已完成与决定

{{completed}}

## 3. 涉及文件

| 文件 | 动作 | 置信度 | 会话证据 |
| :--- | :--- | :--- | :--- |
{{files_table}}

## 4. 验证结果

| 状态 | 检查 | 结果或证据 |
| :--- | :--- | :--- |
| uncertain | （待填写） | （待填写） |

## 5. 待办、风险与建议下一步

- [ ] （待填写）
- 已知风险或假设：（待填写）

## 6. Evidence

| 断言 | 会话 ref 或文件:行 | 已复核 |
| :--- | :--- | :-: |
{{evidence_table}}

## 环境备注

- 依赖、代理、工具版本：（待填写）
- 接收方应先运行 `ahub verify`，再逐条勾选 Evidence；完成后运行 `ahub finalize`。

## 附录 A · 源 digest（不可变脱敏快照）

以下为生成时的脱敏摘要，与 frontmatter 的 SHA256 绑定；digests/ 目录只是可选缓存，
删除后本交接单仍可独立复核。

<!-- agent-hub-digest-begin -->
{{digest_body}}
<!-- agent-hub-digest-end -->
