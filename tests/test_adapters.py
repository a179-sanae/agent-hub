import json
import os
import sqlite3
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from agent_hub.adapters import (
    alma,
    antigravity,
    claude_code,
    codex,
    dsh,
    opencode,
    pi,
    workbuddy,
    zcode,
)
from agent_hub.core import zstd_util
from agent_hub.core.digest import build_digest, extract_file_refs
from agent_hub.core.events import ref_matches, ref_text


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n",
        encoding="utf-8",
    )


class JsonlAdapterTests(unittest.TestCase):
    def test_codex_full_session_id_thread_and_line_refs(self):
        session_id = "01a06ec9-10c3-7090-85c3-06e6e2892b57"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "2026" / "09" / "05" / (
                "rollout-2026-09-05T07-37-46-" + session_id + ".jsonl"
            )
            write_jsonl(
                path,
                [
                    {
                        "timestamp": "2026-09-05T07:37:46Z",
                        "type": "session_meta",
                        "payload": {
                            "id": session_id,
                            "cwd": "F:/workspace/demo",
                            "model_provider": "openai",
                        },
                    },
                    {
                        "timestamp": "2026-09-05T07:38:00Z",
                        "type": "event_msg",
                        "payload": {"type": "user_message", "message": "hello"},
                    },
                    {
                        "timestamp": "2026-09-05T07:38:01Z",
                        "type": "event_msg",
                        "payload": {"type": "agent_message", "message": "done"},
                    },
                ],
            )
            sessions = codex.find_sessions(root)
            self.assertEqual(sessions[0].session_id, session_id)
            self.assertEqual(sessions[0].thread_id, session_id)
            events = codex.iter_events(path, session_id)
            self.assertEqual(ref_text(events[1].ref), "line=2")
            self.assertEqual(ref_text(events[2].ref), "line=3")
            self.assertNotIn("ref=?", [ref_text(event.ref) for event in events])

    def test_dsh_session_scan_and_line_refs(self):
        session_id = "session-12345678-abcd-1111-2222-333344445555"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            sess_dir = root / "--F-workspace-demo--" / session_id
            path = sess_dir / "session.v4.jsonl"
            write_jsonl(
                path,
                [
                    {
                        "type": "session",
                        "id": session_id,
                        "createdAt": 1794145487000,
                        "cwd": "F:/workspace/demo",
                        "delegationDepth": 0,
                    },
                    {
                        "type": "session/title",
                        "seq": 1,
                        "time": 1794145488000,
                        "data": {"title": "测试 DSH 标题"},
                    },
                    {
                        "type": "request/header",
                        "seq": 2,
                        "time": 1794145488500,
                        "data": {"header": {"config": {"model": "gemini-3.8-flash"}}},
                    },
                    {
                        "type": "user/message",
                        "seq": 3,
                        "time": 1794145489000,
                        "data": {
                            "content": [
                                {"type": "text", "text": "<system-reminder>sys prompt</system-reminder>"}
                            ]
                        },
                    },
                    {
                        "type": "user/message",
                        "seq": 4,
                        "time": 1794145490000,
                        "data": {
                            "content": [
                                {
                                    "type": "text",
                                    "text": "<USER_REQUEST>\n请帮我处理这个任务\n</USER_REQUEST>",
                                }
                            ]
                        },
                    },
                    {
                        "type": "assistant/message",
                        "seq": 5,
                        "time": 1794145495000,
                        "data": {
                            "message": {
                                "content": [
                                    {"type": "reasoning", "text": "思考中"},
                                    {"type": "text", "text": "好的，我已经完成。"},
                                ]
                            }
                        },
                    },
                    {
                        "type": "tool/call",
                        "seq": 6,
                        "time": 1794145496000,
                        "data": {"name": "pwsh", "arguments": "{\"command\":\"Get-Item\"}"},
                    },
                    {
                        "type": "tool/result",
                        "seq": 7,
                        "time": 1794145497000,
                        "data": {
                            "message": {
                                "content": [{"type": "text", "text": "file.txt"}]
                            }
                        },
                    },
                ],
            )
            sessions = dsh.find_sessions(root)
            self.assertEqual(len(sessions), 1)
            self.assertEqual(sessions[0].session_id, session_id)
            self.assertEqual(sessions[0].title, "测试 DSH 标题")
            self.assertEqual(sessions[0].model, "gemini-3.8-flash")
            self.assertEqual(sessions[0].cwd, "F:/workspace/demo")
            self.assertFalse(sessions[0].is_subagent)

            self.assertTrue(dsh.grep_raw_match(sessions[0].path, ["get-item"]))
            self.assertFalse(dsh.grep_raw_match(sessions[0].path, ["不存在的词"]))

            resolved = dsh.resolve_session(root, "session-12345678")
            self.assertEqual(resolved.session_id, session_id)

            events = dsh.iter_events(path, session_id)
            self.assertEqual(events[0].kind, "meta")
            self.assertEqual(events[3].kind, "meta")  # system prompt
            self.assertEqual(events[4].kind, "user")
            self.assertEqual(events[4].text, "请帮我处理这个任务")
            self.assertEqual(events[5].kind, "thinking")
            self.assertEqual(events[6].kind, "assistant")
            self.assertEqual(events[7].kind, "tool_call")
            self.assertEqual(events[8].kind, "tool_result")
            self.assertEqual(ref_text(events[4].ref), "line=5 step=4")
            self.assertNotIn("ref=?", [ref_text(event.ref) for event in events])

    def test_codex_fork_keeps_origin_thread(self):
        thread_id = "01a06cd3-2b32-7171-8c79-d37ff42ba21d"
        session_id = "01a06cf9-aca9-7163-8840-c0f972c6e18a"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "2026" / "09" / "05" / (
                "rollout-2026-09-05T07-37-46-"
                + thread_id
                + "_"
                + session_id
                + ".jsonl"
            )
            write_jsonl(
                path,
                [
                    {
                        "timestamp": "2026-09-05T07:37:46Z",
                        "type": "session_meta",
                        "payload": {"id": session_id},
                    }
                ],
            )
            session = codex.find_sessions(root)[0]
            self.assertEqual(session.session_id, session_id)
            self.assertEqual(session.thread_id, thread_id)

    def test_codex_resume_history_messages_and_duplicate_encoding(self):
        session_id = "01a07481-15cc-7ac1-841f-9117d8b428c7"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "2026" / "09" / "06" / (
                "rollout-2026-09-06T10-36-40-"
                + session_id
                + "_"
                + session_id
                + ".jsonl"
            )
            write_jsonl(
                path,
                [
                    {
                        "timestamp": "2026-09-06T02:36:40Z",
                        "type": "session_meta",
                        "payload": {"id": session_id},
                    },
                    {
                        "timestamp": "2026-09-06T02:36:41Z",
                        "type": "response_item",
                        "payload": {
                            "type": "message",
                            "role": "user",
                            "content": [
                                {"type": "input_text", "text": "<user_instructions>\n注入"}
                            ],
                        },
                    },
                    {
                        "timestamp": "2026-09-06T02:36:42Z",
                        "type": "response_item",
                        "payload": {
                            "type": "message",
                            "role": "developer",
                            "content": [
                                {"type": "input_text", "text": "<app-context>注入</app-context>"}
                            ],
                        },
                    },
                    {
                        "timestamp": "2026-09-06T02:36:43Z",
                        "type": "response_item",
                        "payload": {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "继续"}],
                        },
                    },
                    {
                        "timestamp": "2026-09-06T02:36:44Z",
                        "type": "event_msg",
                        "payload": {"type": "user_message", "message": "继续"},
                    },
                    {
                        "timestamp": "2026-09-06T02:36:45Z",
                        "type": "response_item",
                        "payload": {
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": "我会先核对交付物"}],
                        },
                    },
                    {
                        "timestamp": "2026-09-06T02:36:46Z",
                        "type": "response_item",
                        "payload": {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "继续"}],
                        },
                    },
                ],
            )
            events = codex.iter_events(path, session_id)
            self.assertEqual(
                [event.kind for event in events],
                ["meta", "meta", "meta", "user", "assistant", "user"],
            )
            self.assertTrue(events[1].text.startswith("注入上下文(user)"))
            self.assertEqual(events[3].text, "继续")
            self.assertEqual(events[4].text, "我会先核对交付物")
            digest = build_digest(
                source="codex",
                session_id=session_id,
                title="resume",
                date="2026-09-06",
                events=events,
            )
            self.assertIn("user_turns: 2", digest)
            self.assertIn("我会先核对交付物", digest)

    def test_codex_resume_files_resolve_to_newest(self):
        session_id = "01a07481-15cc-7ac1-841f-9117d8b428c7"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            day = root / "2026" / "09" / "06"
            older = day / ("rollout-2026-09-06T10-16-51-" + session_id + ".jsonl")
            newer = day / (
                "rollout-2026-09-06T10-36-40-"
                + session_id
                + "_"
                + session_id
                + ".jsonl"
            )
            for path in (older, newer):
                write_jsonl(
                    path,
                    [
                        {
                            "timestamp": "2026-09-06T02:00:00Z",
                            "type": "session_meta",
                            "payload": {"id": session_id},
                        }
                    ],
                )
            os.utime(older, (1_000, 1_000))
            os.utime(newer, (2_000, 2_000))
            self.assertEqual(codex.resolve_session(root, session_id).path, newer)

    def test_pi_selects_last_leaf_mainline_and_keeps_compaction(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "session.jsonl"
            write_jsonl(
                path,
                [
                    {
                        "type": "session",
                        "version": 3,
                        "id": "session",
                        "timestamp": "2026-09-05T00:00:00Z",
                        "cwd": "F:/workspace/demo",
                    },
                    {
                        "type": "message",
                        "id": "a",
                        "parentId": None,
                        "timestamp": "2026-09-05T00:00:01Z",
                        "message": {
                            "role": "user",
                            "content": [{"type": "text", "text": "root"}],
                        },
                    },
                    {
                        "type": "message",
                        "id": "discarded",
                        "parentId": "a",
                        "message": {
                            "role": "assistant",
                            "content": [{"type": "text", "text": "discard me"}],
                        },
                    },
                    {
                        "type": "message",
                        "id": "active",
                        "parentId": "a",
                        "message": {
                            "role": "assistant",
                            "content": [{"type": "text", "text": "keep me"}],
                        },
                    },
                    {
                        "type": "compaction",
                        "id": "compact",
                        "parentId": "active",
                        "summary": "mainline summary",
                    },
                    {
                        "type": "custom",
                        "customType": "om.observations.recorded",
                        "id": "observation",
                        "parentId": "compact",
                        "data": {"observations": ["observed summary"]},
                    },
                ],
            )
            events = pi.iter_events(path)
            texts = "\n".join(event.text for event in events)
            self.assertIn("keep me", texts)
            self.assertIn("mainline summary", texts)
            self.assertIn("observed summary", texts)
            self.assertNotIn("discard me", texts)
            self.assertIn("忽略 1 条侧支", texts)


    def test_pi_updated_at_uses_file_mtime(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "proj" / "2026-09-05_abcd1234.jsonl"
            write_jsonl(
                path,
                [{
                    "type": "session", "version": 3, "id": "abcd1234",
                    "timestamp": "2026-09-05T00:00:00Z", "cwd": "F:/demo",
                }],
            )
            os.utime(path, (1_700_000_000, 1_700_000_000))
            session = pi.find_sessions(Path(temp))[0]
            self.assertEqual(session.date, "2026-09-05")
            self.assertEqual(
                session.updated_at,
                datetime.fromtimestamp(1_700_000_000).isoformat(timespec="seconds"),
            )
    def test_antigravity_and_claude_have_line_refs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            ag_path = root / "ag.jsonl"
            write_jsonl(
                ag_path,
                [
                    {
                        "type": "USER_INPUT",
                        "step_index": 1,
                        "content": "question",
                    },
                    {
                        "type": "PLANNER_RESPONSE",
                        "step_index": 2,
                        "content": "answer",
                    },
                ],
            )
            ag_events = antigravity.iter_events(ag_path)
            self.assertEqual(ref_text(ag_events[0].ref), "line=1 step=1")

            ag_wrapped = root / "ca3a53e1-0ce3-4b26-b3a4-0f97fabfb637" / ".system_generated" / "logs" / "transcript_full.jsonl"
            write_jsonl(
                ag_wrapped,
                [
                    {
                        "type": "USER_INPUT",
                        "step_index": 0,
                        "created_at": "2026-11-24T15:18:05Z",
                        "content": (
                            "<USER_REQUEST>\n帮我比对脚本\n</USER_REQUEST>\n"
                            "<ADDITIONAL_METADATA>\nThe current local time is: 2026-11-24T23:18:05+08:00.\n</ADDITIONAL_METADATA>\n"
                            "<USER_SETTINGS_CHANGE>\nModel Selection from None to Gemini 4.\n</USER_SETTINGS_CHANGE>"
                        ),
                    },
                    {
                        "type": "GENERIC",
                        "step_index": 1,
                        "content": (
                            "Created At: 2026-11-24T23:18:14+08:00\n"
                            "Completed At: 2026-11-24T23:18:15+08:00\n"
                            "Created At: 2026-11-24T23:18:14+08:00\n"
                            "Completed At: 2026-11-24T23:18:15+08:00\n"
                            "real output"
                        ),
                    },
                ],
            )
            cleaned_events = antigravity.iter_events(ag_wrapped)
            self.assertEqual(cleaned_events[0].text, "帮我比对脚本")
            self.assertEqual(cleaned_events[1].text, "real output")
            fast_resolved = antigravity.resolve_session(root, "ca3a53e1-0ce3-4b26-b3a4-0f97fabfb637")
            self.assertEqual(fast_resolved.session_id, "ca3a53e1-0ce3-4b26-b3a4-0f97fabfb637")
            self.assertEqual(fast_resolved.title, "帮我比对脚本")

            claude_path = root / "claude.jsonl"
            write_jsonl(
                claude_path,
                [
                    {
                        "type": "user",
                        "uuid": "user-event-id",
                        "message": {
                            "content": [{"type": "text", "text": "question"}]
                        },
                    },
                    {
                        "type": "assistant",
                        "uuid": "assistant-event-id",
                        "message": {
                            "content": [{"type": "text", "text": "answer"}]
                        },
                    },
                ],
            )
            claude_events = claude_code.iter_events(claude_path)
            self.assertTrue(ref_text(claude_events[0].ref).startswith("line=1 id="))
            self.assertTrue(ref_text(claude_events[1].ref).startswith("line=2 id="))


    def test_workbuddy_events_mainline_and_refs(self):
        session_id = "89ad003e-3f20-41c4-9856-352fd76e7808"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "f-workspace"
            path = root / (session_id + ".jsonl")
            write_jsonl(
                path,
                [
                    {
                        "id": "root-user",
                        "timestamp": 1789482258588,
                        "type": "message",
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": "帮我查一下日志"}
                        ],
                        "cwd": "f:\\workspace",
                    },
                    {
                        "id": "title-1",
                        "timestamp": 1789482270007,
                        "type": "ai-title",
                        "aiTitle": "排查启动失败",
                        "sessionId": session_id,
                        "cwd": "f:\\workspace",
                    },
                    {
                        "id": "r1",
                        "parentId": "root-user",
                        "timestamp": 1789482272862,
                        "type": "reasoning",
                        "providerData": {"requestModelName": "Deepseek-V4.1-Flash"},
                        "rawContent": [{"type": "reasoning_text", "text": "先看日志"}],
                    },
                    {
                        "id": "fc1",
                        "parentId": "r1",
                        "timestamp": 1789482272876,
                        "type": "function_call",
                        "name": "Bash",
                        "arguments": json.dumps({"command": "tail -20 app.log"}),
                        "callId": "call_00_x",
                    },
                    {
                        "id": "fcr1",
                        "parentId": "fc1",
                        "timestamp": 1789482280390,
                        "type": "function_call_result",
                        "name": "Bash",
                        "callId": "call_00_x",
                        "status": "completed",
                        "output": {"type": "text", "text": "OOM at line 9"},
                    },
                    {
                        "id": "dead-side",
                        "parentId": "fcr1",
                        "timestamp": 1789482281000,
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "废弃分支回答"}],
                    },
                    {
                        "id": "a1",
                        "parentId": "fcr1",
                        "timestamp": 1789482282000,
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "日志里是 OOM"}],
                    },
                    {
                        "id": "notice-1",
                        "parentId": "a1",
                        "timestamp": 1789482283000,
                        "type": "resend-fork-notice",
                        "editedUserItemId": "root-user",
                    },
                    {
                        "id": "u2",
                        "parentId": "notice-1",
                        "timestamp": 1789482284000,
                        "type": "message",
                        "role": "user",
                        "content": "<user_query>再确认一下</user_query>",
                    },
                ],
            )

            sessions = workbuddy.find_sessions(Path(temp))
            self.assertEqual(sessions[0].session_id, session_id)
            self.assertEqual(sessions[0].title, "排查启动失败")
            self.assertEqual(sessions[0].cwd, "f:\\workspace")
            self.assertTrue(sessions[0].date.startswith("2026-09-"))

            events = workbuddy.iter_events(path, session_id)
            kinds = [e.kind for e in events]
            self.assertEqual(
                kinds,
                ["meta", "user", "meta", "thinking", "tool_call", "tool_result", "assistant", "meta", "user"],
            )
            texts = "\n".join(e.text for e in events)
            self.assertIn("日志里是 OOM", texts)
            self.assertIn("会话分叉", texts)
            self.assertNotIn("废弃分支回答", texts)
            call = next(e for e in events if e.kind == "tool_call")
            self.assertEqual(call.tool, "Bash")
            self.assertIn("tail -20 app.log", call.args)
            result = next(e for e in events if e.kind == "tool_result")
            self.assertEqual(result.status, "completed")
            self.assertTrue(ref_text(events[1].ref).startswith("line=1 id="))
            self.assertNotIn("ref=?", [ref_text(e.ref) for e in events])

class AdapterFidelityTests(unittest.TestCase):
    def test_claude_code_string_content_is_not_dropped(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "claude.jsonl"
            write_jsonl(
                path,
                [
                    {"type": "user", "uuid": "u1", "message": {"content": "string question"}},
                    {"type": "assistant", "uuid": "a1", "message": {"content": "string answer"}},
                    {"type": "user", "uuid": "u2", "message": {"content": [{"type": "text", "text": "block question"}]}},
                ],
            )
            events = claude_code.iter_events(path)
            self.assertEqual(
                [(event.kind, event.text) for event in events],
                [
                    ("user", "string question"),
                    ("assistant", "string answer"),
                    ("user", "block question"),
                ],
            )
            self.assertEqual(claude_code._scan_head(path)[1], "string question")

    def test_claude_code_discovers_subagent_transcripts(self):
        parent = "27f80b24-52e5-46bf-9ae2-4785a27b38ce"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write_jsonl(
                root / "slug" / f"{parent}.jsonl",
                [{"type": "user", "uuid": "u1", "message": {"content": "main"}}],
            )
            write_jsonl(
                root / "slug" / parent / "subagents" / "agent-a1bf3626520d516ea.jsonl",
                [{
                    "type": "user", "uuid": "u2", "isSidechain": True,
                    "sessionId": parent, "message": {"content": "sub task"},
                }],
            )
            flags = {s.session_id: (s.is_subagent, s.title) for s in claude_code.find_sessions(root)}
            self.assertEqual(flags[parent], (False, "main"))
            self.assertEqual(flags["agent-a1bf3626520d516ea"], (True, "sub task"))

    def test_sqlite_grep_candidates_filter_by_raw_json(self):
        with tempfile.TemporaryDirectory() as temp:
            db = Path(temp) / "opencode.db"
            connection = sqlite3.connect(db)
            connection.executescript(
                "CREATE TABLE message (id TEXT, session_id TEXT, data TEXT);"
                "CREATE TABLE part (id TEXT, message_id TEXT, session_id TEXT, data TEXT);"
            )
            connection.executemany(
                "INSERT INTO part VALUES (?, ?, ?, ?)",
                [
                    ("p1", "m1", "ses_hit", json.dumps({"type": "text", "text": "检查运行状态 OK"}, ensure_ascii=False)),
                    ("p2", "m2", "ses_miss", json.dumps({"type": "text", "text": "无关"}, ensure_ascii=False)),
                ],
            )
            connection.execute(
                "INSERT INTO message VALUES ('m3', 'ses_model', ?)",
                (json.dumps({"role": "assistant", "model": {"modelID": "GLM-X"}}),),
            )
            connection.commit()
            connection.close()
            self.assertEqual(opencode.grep_candidates(Path(temp), ["运行状态"]), {"ses_hit"})
            # lower() 后比对：大小写不敏感（ASCII）
            self.assertEqual(opencode.grep_candidates(Path(temp), ["glm-x", "ok"]), {"ses_hit", "ses_model"})
            self.assertIsNone(opencode.grep_candidates(Path(temp) / "missing", ["x"]))

    def test_antigravity_summary_db_fallback_subagent_and_fts_steps(self):
        with tempfile.TemporaryDirectory() as temp:
            ag_root = Path(temp)
            brain = ag_root / "brain"
            live_id = "11111111-1111-1111-1111-111111111111"
            sub_id = "22222222-2222-2222-2222-222222222222"
            legacy_id = "33333333-3333-3333-3333-333333333333"

            write_jsonl(
                brain / live_id / ".system_generated" / "logs" / "transcript_full.jsonl",
                [
                    {"type": "USER_INPUT", "step_index": 0, "created_at": "2026-12-18T01:00:00Z", "content": "实时会话"},
                    {"type": "PLANNER_RESPONSE", "step_index": 1, "created_at": "2026-12-18T01:00:05Z", "content": "实时结论"},
                ],
            )
            write_jsonl(
                brain / sub_id / ".system_generated" / "logs" / "transcript_full.jsonl",
                [
                    {"type": "SYSTEM_MESSAGE", "source": "SYSTEM_SDK", "step_index": 0, "created_at": "2026-12-18T01:01:00Z", "content": "subagent task"},
                ],
            )

            u0 = "检查 ZRAM 参数"
            u1 = "切换到 zstd 吧"
            u_body = f"{u0}\n{u1}"
            u_offsets = json.dumps([[0, 0], [3, len((u0 + "\n").encode("utf-8"))]]).encode("utf-8")

            a0 = "当前为 lzo-rle"
            a1 = " "
            a2 = "已切换为 zstd"
            a_body = f"{a0}\n{a1}\n{a2}"
            off_a1 = len((a0 + "\n").encode("utf-8"))
            off_a2 = len((a0 + "\n" + a1 + "\n").encode("utf-8"))
            a_offsets = json.dumps([[2, 0], [4, off_a1], [6, off_a2]]).encode("utf-8")

            db = ag_root / "conversation_summaries.db"
            con = sqlite3.connect(db)
            con.executescript(
                """
                CREATE TABLE conversation_summaries (
                    conversation_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL DEFAULT '',
                    preview TEXT NOT NULL DEFAULT '',
                    last_modified_time TEXT NOT NULL DEFAULT '',
                    workspace_uris TEXT NOT NULL DEFAULT '[]',
                    agent_name TEXT NOT NULL DEFAULT '',
                    parent_conversation_id TEXT NOT NULL DEFAULT '',
                    nesting_depth INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE conversations_fts (
                    conversation_id TEXT,
                    chunk_index INTEGER,
                    user_step_byte_offsets BLOB,
                    agent_step_byte_offsets BLOB,
                    title TEXT,
                    user_body TEXT,
                    agent_body TEXT
                );
                """
            )
            con.executemany(
                "INSERT INTO conversation_summaries VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (live_id, "", "Live Session", "2026-12-18 01:00:05+00:00", '["file:///f%3A/workspace/demo"]', "", "", 0),
                    (sub_id, "", "", "2026-12-18 01:01:00+00:00", '["file:///f%3A/workspace/demo"]', "research", live_id, 1),
                    (legacy_id, "", "早期 ZRAM 调优", "2026-12-10 11:21:34.941634+00:00", '["file:///f%3A/workspace/demo-app"]', "", "", 0),
                ],
            )
            con.executemany(
                "INSERT INTO conversations_fts VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    (legacy_id, -1, b"", b"", "早期 ZRAM 调优", "", ""),
                    (legacy_id, 0, u_offsets, a_offsets, "", u_body, a_body),
                ],
            )
            con.commit()
            con.close()

            sessions = {s.session_id: s for s in antigravity.find_sessions(brain)}
            self.assertEqual(set(sessions), {live_id, sub_id, legacy_id})
            self.assertEqual(sessions[live_id].cwd, "F:/workspace/demo")
            self.assertFalse(sessions[live_id].is_subagent)
            self.assertTrue(sessions[sub_id].is_subagent)
            self.assertEqual(sessions[sub_id].title, "[research]")
            self.assertEqual(sessions[legacy_id].path, db)
            self.assertEqual(sessions[legacy_id].title, "早期 ZRAM 调优")
            self.assertEqual(sessions[legacy_id].cwd, "F:/workspace/demo-app")
            self.assertTrue(antigravity.has_exact_session(brain, legacy_id))
            self.assertEqual(antigravity.resolve_session(brain, legacy_id).session_id, legacy_id)

            events = antigravity.iter_events(db, legacy_id)
            kinds_and_refs = [(e.kind, ref_text(e.ref), e.text) for e in events]
            self.assertEqual(kinds_and_refs[0][0], "meta")
            self.assertEqual(kinds_and_refs[0][1], "part=fts:meta")
            self.assertEqual(
                kinds_and_refs[1:],
                [
                    ("user", "step=0 part=fts:0:u:0", u0),
                    ("assistant", "step=2 part=fts:0:a:2", a0),
                    ("user", "step=3 part=fts:0:u:3", u1),
                    ("assistant", "step=6 part=fts:0:a:6", a2),
                ],
            )
            self.assertEqual(antigravity.grep_db_candidates(brain, ["lzo-rle"]), {legacy_id})
            self.assertEqual(antigravity.grep_db_candidates(brain, ["不存在"]), set())

    def _sqlite_tool_db(self, db: Path, part_data: dict, *, with_sequence: bool = True) -> None:
        db.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(db)
        connection.executescript(
            """
            CREATE TABLE session (
                id TEXT, title TEXT, directory TEXT, time_created INTEGER
            );
            CREATE TABLE message (
                id TEXT, session_id TEXT, time_created INTEGER, data TEXT
            );
            """
        )
        if with_sequence:
            connection.executescript(
                "CREATE TABLE part (id TEXT, message_id TEXT, session_id TEXT, "
                "time_created INTEGER, sequence INTEGER, data TEXT);"
            )
            part_row = "('part-1', 'msg-1', 'sess-1', 2, 1, '"
        else:
            connection.executescript(
                "CREATE TABLE part (id TEXT, message_id TEXT, session_id TEXT, "
                "time_created INTEGER, data TEXT);"
            )
            part_row = "('part-1', 'msg-1', 'sess-1', 2, '"
        connection.execute("INSERT INTO session VALUES ('sess-1', 't', 'd', 1)")
        connection.execute(
            "INSERT INTO message VALUES ('msg-1', 'sess-1', 1, '"
            + json.dumps({"role": "assistant"}).replace("'", "''")
            + "')"
        )
        connection.execute(
            "INSERT INTO part VALUES " + part_row
            + json.dumps(part_data).replace("'", "''")
            + "')"
        )
        connection.commit()
        connection.close()

    def test_zcode_failed_tool_keeps_status_and_error(self):
        with tempfile.TemporaryDirectory() as temp:
            db = Path(temp) / "db" / "db.sqlite"
            self._sqlite_tool_db(
                db,
                {
                    "type": "tool",
                    "tool": "write",
                    "state": {
                        "status": "error",
                        "error": "permission denied",
                        "input": {"path": "F:/workspace/project/failed.py"},
                    },
                },
            )
            events = zcode.iter_events(db, "sess-1")
            call = next(event for event in events if event.kind == "tool_call")
            result = next(event for event in events if event.kind == "tool_result")
            self.assertEqual(call.status, "error")
            self.assertEqual(call.error, "permission denied")
            self.assertIn("（工具失败 error）permission denied", result.text)
            digest = build_digest(
                source="zcode",
                session_id="sess-1",
                title="t",
                date="2026-09-05",
                events=events,
            )
            self.assertIn("[失败]", digest)
            files = {ref.path: ref.action for ref in extract_file_refs(events)}
            self.assertEqual(files["F:/workspace/project/failed.py"], "mention")

    def test_opencode_failed_tool_keeps_status_and_error(self):
        with tempfile.TemporaryDirectory() as temp:
            db = Path(temp) / "opencode.db"
            self._sqlite_tool_db(
                db,
                {
                    "type": "tool",
                    "tool": "write",
                    "state": {
                        "status": "error",
                        "error": "permission denied",
                        "input": {"path": "F:/workspace/project/failed.py"},
                    },
                },
                with_sequence=False,
            )
            events = opencode.iter_events(db, "sess-1")
            call = next(event for event in events if event.kind == "tool_call")
            result = next(event for event in events if event.kind == "tool_result")
            self.assertEqual(call.status, "error")
            self.assertEqual(call.error, "permission denied")
            self.assertIn("（工具失败 error）permission denied", result.text)
class SqliteAdapterTests(unittest.TestCase):
    def test_opencode_unbounded_list_title_and_part_ref(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            db = root / "opencode.db"
            connection = sqlite3.connect(db)
            connection.executescript(
                """
                CREATE TABLE session (
                    id TEXT, slug TEXT, directory TEXT, title TEXT,
                    time_created INTEGER, time_updated INTEGER
                );
                CREATE TABLE message (
                    id TEXT, session_id TEXT, time_created INTEGER, data TEXT
                );
                CREATE TABLE part (
                    id TEXT, message_id TEXT, session_id TEXT,
                    time_created INTEGER, data TEXT
                );
                """
            )
            connection.execute(
                "INSERT INTO session VALUES (?, ?, ?, ?, ?, ?)",
                ("sess-1", "slug", "F:/demo", "New session", 1_757_000_000_000, 1_757_500_000_000),
            )
            connection.execute(
                "INSERT INTO message VALUES (?, ?, ?, ?)",
                (
                    "msg-user",
                    "sess-1",
                    1,
                    json.dumps({"role": "user"}),
                ),
            )
            connection.execute(
                "INSERT INTO part VALUES (?, ?, ?, ?, ?)",
                (
                    "part-user",
                    "msg-user",
                    "sess-1",
                    1,
                    json.dumps({"type": "text", "text": "real title"}),
                ),
            )
            connection.commit()
            connection.close()

            sessions = opencode.find_sessions(root)
            self.assertEqual(sessions[0].title, "real title")
            # date=开始日，updated_at=最后互动（time_updated 优先，带 Z）
            self.assertEqual(sessions[0].date, "2025-09-04")
            self.assertEqual(sessions[0].updated_at, "2025-09-10T10:26:40Z")
            events = opencode.iter_events(db, "sess-1")
            self.assertIn("part=part-user", ref_text(events[0].ref))

    def test_zcode_subagent_metadata_and_part_ref(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            db = root / "db" / "db.sqlite"
            db.parent.mkdir()
            connection = sqlite3.connect(db)
            connection.executescript(
                """
                CREATE TABLE session (
                    id TEXT, title TEXT, directory TEXT, time_created INTEGER
                );
                CREATE TABLE message (
                    id TEXT, session_id TEXT, time_created INTEGER, data TEXT
                );
                CREATE TABLE part (
                    id TEXT, message_id TEXT, session_id TEXT,
                    time_created INTEGER, sequence INTEGER, data TEXT
                );
                """
            )
            connection.executemany(
                "INSERT INTO session VALUES (?, ?, ?, ?)",
                [
                    ("sess-main", "main", "F:/demo", 1),
                    ("sess_subagent_agent_child", "child", "F:/demo", 2),
                ],
            )
            connection.execute(
                "INSERT INTO message VALUES (?, ?, ?, ?)",
                (
                    "msg-1",
                    "sess-main",
                    1,
                    json.dumps(
                        {
                            "role": "assistant",
                            "providerID": "test",
                            "modelID": "model",
                        }
                    ),
                ),
            )
            connection.execute(
                "INSERT INTO part VALUES (?, ?, ?, ?, ?, ?)",
                (
                    "part-1",
                    "msg-1",
                    "sess-main",
                    1,
                    1,
                    json.dumps({"type": "text", "text": "answer"}),
                ),
            )
            connection.commit()
            connection.close()

            sessions = zcode.find_sessions(root)
            flags = {session.session_id: session.is_subagent for session in sessions}
            self.assertFalse(flags["sess-main"])
            self.assertTrue(flags["sess_subagent_agent_child"])
            events = zcode.iter_events(db, "sess-main")
            self.assertTrue(
                any("part=part-1" in ref_text(event.ref) for event in events)
            )

    def test_zcode_updated_at_prefers_time_updated(self):
        with tempfile.TemporaryDirectory() as temp:
            db = Path(temp) / "db" / "db.sqlite"
            db.parent.mkdir(parents=True)
            connection = sqlite3.connect(db)
            connection.execute(
                "CREATE TABLE session (id TEXT, title TEXT, directory TEXT, "
                "time_created INTEGER, time_updated INTEGER)"
            )
            connection.execute(
                "INSERT INTO session VALUES ('sess-1', 't', 'd', ?, ?)",
                (1_757_000_000_000, 1_757_500_000_000),
            )
            connection.commit()
            connection.close()
            sessions = zcode.find_sessions(Path(temp))
            self.assertEqual(sessions[0].date, "2025-09-04")
            self.assertEqual(sessions[0].updated_at, "2025-09-10T10:26:40Z")

    def test_alma_find_sessions_and_part_refs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            db = root / "chat_threads.db"
            connection = sqlite3.connect(db)
            connection.executescript(
                """
                CREATE TABLE chat_threads (
                    id TEXT, title TEXT, model TEXT, workspace_id TEXT,
                    created_at TEXT, updated_at TEXT
                );
                CREATE TABLE workspaces (
                    id TEXT, path TEXT, name TEXT
                );
                CREATE TABLE chat_messages (
                    id TEXT, thread_id TEXT, parent_id TEXT,
                    message TEXT, metadata TEXT, created_at TEXT
                );
                """
            )
            connection.execute(
                "INSERT INTO workspaces VALUES (?, ?, ?)",
                ("ws-1", "F:/demo/alma", "AlmaProject"),
            )
            connection.execute(
                "INSERT INTO chat_threads VALUES (?, ?, ?, ?, ?, ?)",
                ("thread-1", "New Chat", "custom:test-model", "ws-1", "2026-09-12T10:00:00.000Z", "2026-09-13T10:05:00.000Z"),
            )
            user_msg = {
                "role": "user",
                "parts": [{"type": "text", "text": "Hello Alma first message"}]
            }
            assistant_msg = {
                "role": "assistant",
                "parts": [
                    {"type": "reasoning", "text": "thinking step"},
                    {"type": "text", "text": "Hello user, I am ready."},
                    {
                        "type": "tool-Bash",
                        "toolCallId": "call_1",
                        "state": "output-available",
                        "input": {"command": "ls -la"},
                        "output": {"stdout": "file1.txt\nfile2.txt", "exitCode": 0}
                    },
                    {
                        "type": "tool-Edit",
                        "toolCallId": "call_2",
                        "state": "error",
                        "input": {"path": "file1.txt"},
                        "output": {"stderr": "permission denied", "exitCode": 1}
                    }
                ]
            }
            connection.execute(
                "INSERT INTO chat_messages VALUES (?, ?, ?, ?, ?, ?)",
                ("msg-1", "thread-1", None, json.dumps(user_msg), None, "2026-09-12T10:00:01.000Z"),
            )
            connection.execute(
                "INSERT INTO chat_messages VALUES (?, ?, ?, ?, ?, ?)",
                ("msg-2", "thread-1", "msg-1", json.dumps(assistant_msg), None, "2026-09-12T10:00:05.000Z"),
            )
            connection.commit()
            connection.close()

            sessions = alma.find_sessions(root)
            self.assertEqual(len(sessions), 1)
            self.assertEqual(sessions[0].title, "Hello Alma first message")
            self.assertEqual(sessions[0].model, "custom:test-model")
            self.assertEqual(sessions[0].cwd, "F:/demo/alma")

            # date=开始日，updated_at=最后互动（updated_at 列优先）
            self.assertEqual(sessions[0].date, "2026-09-12")
            self.assertEqual(sessions[0].updated_at, "2026-09-13T10:05:00.000Z")
            resolved = alma.resolve_session(root, "thread-1")
            self.assertEqual(resolved.session_id, "thread-1")

            events = alma.iter_events(db, "thread-1")
            self.assertTrue(any(e.kind == "meta" and "test-model" in e.text for e in events))
            self.assertTrue(any(e.kind == "user" and "Hello Alma" in e.text for e in events))
            self.assertTrue(any(e.kind == "thinking" and "thinking step" in e.text for e in events))

            call2 = next(e for e in events if e.kind == "tool_call" and e.tool == "Edit")
            self.assertEqual(call2.status, "error")

            res2 = next(e for e in events if e.kind == "tool_result" and "permission denied" in e.text)
            self.assertEqual(res2.status, "error")
            self.assertIn("msg=msg-2", ref_text(res2.ref))
            self.assertIn("part=call_2:result", ref_text(res2.ref))

    def test_codex_archived_zst_session_index_and_guardian_subagent(self):
        if not zstd_util.has_zstd():
            self.skipTest("需要 zstandard 或 Python 3.14 compression.zstd")

        def _compress(payload: bytes) -> bytes:
            if zstd_util._zstandard is not None:
                return zstd_util._zstandard.ZstdCompressor().compress(payload)
            return zstd_util._stdlib_zstd.compress(payload)

        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            sessions_dir = base / "sessions"
            archived_dir = base / "archived_sessions"
            (sessions_dir / "2026" / "11" / "17").mkdir(parents=True)
            archived_dir.mkdir(parents=True)

            # 1. 活跃目录中的 .jsonl.zst 会话，并在 session_index.jsonl 提供官方标题与更新时间
            sid_zst = "01a1e979-e968-7150-8c5f-1d5879db1a64"
            zst_lines = [
                {
                    "timestamp": "2026-11-17T10:00:00Z",
                    "type": "session_meta",
                    "payload": {"id": sid_zst, "cwd": "F:/workspace/paper", "model_provider": "custom"},
                },
                {
                    "timestamp": "2026-11-17T10:00:01Z",
                    "type": "response_item",
                    "payload": {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "# AGENTS.md instructions\n<INSTRUCTIONS>rules</INSTRUCTIONS>"}],
                    },
                },
                {
                    "timestamp": "2026-11-17T10:00:02Z",
                    "type": "response_item",
                    "payload": {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "帮我核查论文返修意见里的 zstd 参数"}],
                    },
                },
            ]
            zst_path = sessions_dir / "2026" / "11" / "17" / f"rollout-2026-11-17T10-00-00-{sid_zst}.jsonl.zst"
            raw_bytes = ("\n".join(json.dumps(x, ensure_ascii=False) for x in zst_lines) + "\n").encode("utf-8")
            zst_path.write_bytes(_compress(raw_bytes))

            (base / "session_index.jsonl").write_text(
                json.dumps(
                    {
                        "id": sid_zst,
                        "thread_name": "核查论文返修意见与改动",
                        "updated_at": "2026-11-17T12:27:42Z",
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )

            # 2. archived_sessions 中的普通归档主会话（使用真实尾时间戳而非归档 mtime）
            sid_arch = "019bdbc5-c050-70f0-a753-14c42c7ecbcb"
            arch_path = archived_dir / f"rollout-2026-01-20T22-18-48-{sid_arch}.jsonl"
            write_jsonl(
                arch_path,
                [
                    {
                        "timestamp": "2026-01-20T14:18:48Z",
                        "type": "session_meta",
                        "payload": {"id": sid_arch, "cwd": "F:/workspace/old", "model_provider": "openai"},
                    },
                    {
                        "timestamp": "2026-01-20T14:20:00Z",
                        "type": "response_item",
                        "payload": {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "旧归档会话正文"}],
                        },
                    },
                ],
            )

            # 3. archived_sessions 中的 guardian 子代理会话
            sid_guard = "01a10693-25e8-79a1-afdc-c75d04d3ee3e"
            guard_path = archived_dir / f"rollout-2026-10-04T19-01-09-{sid_guard}.jsonl"
            write_jsonl(
                guard_path,
                [
                    {
                        "timestamp": "2026-10-04T11:01:09Z",
                        "type": "session_meta",
                        "payload": {
                            "id": sid_guard,
                            "source": {"subagent": {"other": "guardian"}},
                            "parent_thread_id": sid_arch,
                            "model_provider": "openai",
                        },
                    },
                    {
                        "timestamp": "2026-10-04T11:01:10Z",
                        "type": "response_item",
                        "payload": {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "# AGENTS.md instructions\n<INSTRUCTIONS>ignored</INSTRUCTIONS>"}],
                        },
                    },
                ],
            )

            found = codex.find_sessions(sessions_dir)
            by_id = {s.session_id: s for s in found}
            self.assertEqual(set(by_id.keys()), {sid_zst, sid_arch, sid_guard})
            self.assertEqual(by_id[sid_zst].title, "核查论文返修意见与改动")
            self.assertEqual(by_id[sid_zst].updated_at, "2026-11-17T12:27:42Z")
            self.assertFalse(by_id[sid_zst].is_subagent)

            self.assertEqual(by_id[sid_arch].title, "旧归档会话正文")
            self.assertEqual(by_id[sid_arch].updated_at, "2026-01-20T14:20:00Z")
            self.assertFalse(by_id[sid_arch].is_subagent)

            self.assertTrue(by_id[sid_guard].is_subagent)
            self.assertEqual(by_id[sid_guard].title, "[guardian]")

            # 压缩文件透明解析与 grep_raw_match 预筛
            events = codex.iter_events(zst_path, sid_zst)
            self.assertEqual([e.kind for e in events], ["meta", "meta", "user"])
            self.assertIn("zstd 参数", events[2].text)
            self.assertEqual(ref_text(events[2].ref), "line=3")
            self.assertTrue(codex.grep_raw_match(zst_path, ["zstd"]))
            self.assertFalse(codex.grep_raw_match(zst_path, ["nonexistent_token_xyz"]))


class AdapterHardeningRegressionTests(unittest.TestCase):
    def test_workbuddy_multiline_user_query_branch_ref_and_error_status(self):
        sid = "89ad003e-3f20-41c4-9856-352fd76e7809"
        long_prompt = "第一行很长的真实需求 " + ("内容" * 60) + "\n第二行继续补充关键约束\n第三行验收口径"
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "proj" / f"{sid}.jsonl"
            write_jsonl(
                path,
                [
                    {
                        "id": "u1",
                        "timestamp": 1789482258588,
                        "type": "message",
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": f"<system-reminder>sys</system-reminder>\n<user_query>\n{long_prompt}\n</user_query>"},
                            {"type": "input_image", "image_url": "data:image/png;base64,xxx"},
                        ],
                    },
                    {
                        "id": "dead",
                        "parentId": "u1",
                        "timestamp": 1789482259000,
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "side"}],
                    },
                    {
                        "id": "fcr",
                        "parentId": "u1",
                        "timestamp": 1789482260000,
                        "type": "function_call_result",
                        "name": "Bash",
                        "status": "completed",
                        "output": {"type": "text", "text": "all ok"},
                    },
                ],
            )
            events = workbuddy.iter_events(path, sid)
            branch_meta = next(e for e in events if "忽略" in e.text)
            self.assertNotEqual(ref_text(branch_meta.ref), "branch=main")
            self.assertIn("line=", ref_text(branch_meta.ref))
            self.assertIn("part=branch:main", ref_text(branch_meta.ref))
            user_ev = next(e for e in events if e.kind == "user")
            self.assertIn("第二行继续补充关键约束", user_ev.text)
            self.assertIn("第三行验收口径", user_ev.text)
            self.assertIn("非文本块", user_ev.text)
            res_ev = next(e for e in events if e.kind == "tool_result")
            self.assertEqual(res_ev.error, "")

    def test_dsh_deduplicates_embedded_and_standalone_tool_calls(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "session.v4.jsonl"
            write_jsonl(
                path,
                [
                    {
                        "type": "assistant/message",
                        "seq": 1,
                        "data": {
                            "message": {
                                "content": [
                                    {"type": "tool-call", "name": "pwsh", "arguments": {"command": "ls", "a": 1}},
                                ]
                            }
                        },
                    },
                    {
                        "type": "tool/call",
                        "seq": 2,
                        "data": {"name": "pwsh", "arguments": json.dumps({"a": 1, "command": "ls"})},
                    },
                    {
                        "type": "tool/call",
                        "seq": 3,
                        "data": {"name": "pwsh", "arguments": json.dumps({"command": "pwd"})},
                    },
                ],
            )
            calls = [e for e in dsh.iter_events(path) if e.kind == "tool_call"]
            self.assertEqual(len(calls), 2)
            self.assertIn("ls", calls[0].args)
            self.assertIn("pwd", calls[1].args)

    def test_alma_exit_zero_stderr_warning_keeps_stdout_and_unique_part_refs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            db = root / "chat_threads.db"
            con = sqlite3.connect(db)
            con.executescript(
                "CREATE TABLE chat_threads (id TEXT, title TEXT, model TEXT, workspace_id TEXT, created_at TEXT, updated_at TEXT);"
                "CREATE TABLE chat_messages (id TEXT, thread_id TEXT, parent_id TEXT, message TEXT, metadata TEXT, created_at TEXT);"
            )
            con.execute("INSERT INTO chat_threads VALUES ('t1', 'T', 'gpt-x', '', '2026-12-01T00:00:00Z', '2026-12-01T00:01:00Z')")
            msg = {
                "role": "assistant",
                "parts": [
                    {"type": "text", "text": "part one"},
                    {"type": "text", "text": "part two"},
                    {
                        "type": "tool-Bash",
                        "toolCallId": "c1",
                        "state": "output-available",
                        "input": {"command": "run"},
                        "output": {"stdout": "REAL_STDOUT", "stderr": "DeprecationWarning", "exitCode": 0},
                    },
                    {
                        "type": "tool-List",
                        "toolCallId": "c2",
                        "state": "output-available",
                        "input": {},
                        "output": ["item1", "item2"],
                    },
                ],
            }
            con.execute("INSERT INTO chat_messages VALUES ('m1', 't1', NULL, ?, NULL, '2026-12-01T00:00:05Z')", (json.dumps(msg),))
            con.commit()
            con.close()

            events = alma.iter_events(db, "t1")
            meta_ev = next(e for e in events if e.kind == "meta")
            self.assertEqual(ref_text(meta_ev.ref), "part=meta:model")
            res1 = next(e for e in events if e.kind == "tool_result" and "REAL_STDOUT" in e.text)
            self.assertNotEqual(res1.status, "error")
            self.assertIn("DeprecationWarning", res1.text)
            res2 = next(e for e in events if e.kind == "tool_result" and "item1" in e.text)
            self.assertIn("item2", res2.text)
            text_events = [e for e in events if e.kind == "assistant"]
            self.assertEqual(len(text_events), 2)
            self.assertNotEqual(ref_text(text_events[0].ref), ref_text(text_events[1].ref))
            self.assertTrue(ref_matches(text_events[1].ref, f"part={text_events[1].ref.part_id}"))
            self.assertFalse(ref_matches(text_events[0].ref, f"part={text_events[1].ref.part_id}"))

    def test_opencode_bad_json_row_and_non_str_tool_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            db = root / "opencode.db"
            con = sqlite3.connect(db)
            con.executescript(
                "CREATE TABLE session (id TEXT, slug TEXT, directory TEXT, title TEXT, time_created INTEGER, time_updated INTEGER);"
                "CREATE TABLE message (id TEXT, session_id TEXT, time_created INTEGER, data TEXT);"
                "CREATE TABLE part (id TEXT, message_id TEXT, session_id TEXT, time_created INTEGER, data TEXT);"
            )
            con.execute("INSERT INTO session VALUES ('s1', 'sl', 'F:/d', 'New session', 1000, 2000)")
            con.execute("INSERT INTO message VALUES ('m_bad', 's1', 1, '{bad json')")
            con.execute("INSERT INTO part VALUES ('p_bad', 'm_bad', 's1', 1, '{bad json')")
            con.execute("INSERT INTO message VALUES ('m_ok', 's1', 2, ?)", (json.dumps({"role": "assistant"}),))
            con.execute(
                "INSERT INTO part VALUES ('p_tool', 'm_ok', 's1', 2, ?)",
                (json.dumps({"type": "tool", "tool": "fetch", "state": {"status": "completed", "input": {}, "output": {"k": 1}}}),),
            )
            con.commit()
            con.close()

            sessions = opencode.find_sessions(root)
            self.assertEqual(len(sessions), 1)
            events = opencode.iter_events(db, "s1")
            res = next(e for e in events if e.kind == "tool_result")
            self.assertIn('"k": 1', res.text)

    def test_zcode_modelio_trailing_corrupt_line_and_todowrite_preservation(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model-io-sess1.jsonl"
            valid_line = json.dumps(
                {
                    "request": {
                        "model": "glm-x",
                        "messages": [
                            {"role": "user", "content": "请帮我检查 TodoWrite 工具为什么报错"},
                            {"role": "assistant", "content": [{"type": "text", "text": "好的"}]},
                        ],
                    },
                    "response": {"content": [{"type": "text", "text": "已完成"}]},
                },
                ensure_ascii=False,
            )
            path.write_text(valid_line + "\n{truncated_corrupt_line\n\n", encoding="utf-8")
            events = zcode.iter_events(path, "sess1")
            self.assertTrue(any(e.kind == "user" and "TodoWrite" in e.text for e in events))
            self.assertTrue(any(e.kind == "meta" and "line=2" in ref_text(e.ref) for e in events))

    def test_antigravity_corrupt_db_degrades_and_fts_utf8_offset_hardening(self):
        with tempfile.TemporaryDirectory() as temp:
            ag_root = Path(temp)
            brain = ag_root / "brain"
            live_id = "11111111-1111-1111-1111-111111111111"
            write_jsonl(
                brain / live_id / ".system_generated" / "logs" / "transcript_full.jsonl",
                [{"type": "USER_INPUT", "step_index": 0, "content": "ok live"}],
            )
            # Corrupt DB should not break JSONL discovery or exact lookup
            (ag_root / "conversation_summaries.db").write_bytes(b"corrupt sqlite bytes")
            sessions = antigravity.find_sessions(brain)
            self.assertEqual([s.session_id for s in sessions], [live_id])
            self.assertTrue(antigravity.has_exact_session(brain, live_id))
            self.assertFalse(antigravity.has_exact_session(brain, ".."))
            self.assertIsNone(antigravity.grep_db_candidates(brain, ["ok"]))

            # FTS UTF-8 mid-character byte offset snapping & leading non-zero slice & duplicate steps
            body = "你好世界\n第二段"
            # Byte 1 is inside the 3-byte UTF-8 sequence of '你'; duplicate step 0 must get distinct part_ids
            sliced = antigravity._slice_fts_steps(
                body,
                json.dumps([[0, 4], [0, 10]]).encode("utf-8"),
                0,
                "user",
            )
            self.assertGreaterEqual(len(sliced), 3)
            part_ids = [ev.ref.part_id for _, _, _, ev in sliced]
            self.assertEqual(len(part_ids), len(set(part_ids)))
            self.assertTrue(any(":head" in pid for pid in part_ids))
            for _, _, _, ev in sliced:
                self.assertNotIn("\ufffd", ev.text)

    def test_corrupt_zst_and_nondict_jsonl_resilience_across_adapters(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            # Corrupt zst in codex & dsh grep_raw_match must return False (not crash agent grep)
            bad_zst = root / "bad.jsonl.zst"
            bad_zst.write_bytes(b"NOT_A_VALID_ZSTD_FRAME")
            self.assertFalse(codex.grep_raw_match(bad_zst, ["hello"]))
            self.assertFalse(dsh.grep_raw_match(bad_zst, ["hello"]))

            # Non-dict JSONL lines must not crash any JSONL adapter
            nondict = root / "nondict.jsonl"
            nondict.write_text('[]\nnull\n"just-a-string"\n123\n{bad\n', encoding="utf-8")
            for adapter in (antigravity, codex, claude_code, pi, workbuddy, dsh):
                events = adapter.iter_events(nondict, "sid-1")
                self.assertIsInstance(events, list)

            # Codex: active session deduplicates archived duplicate & plain '# AGENTS.md instructions' kept
            c_base = root / "codex_base"
            s_dir = c_base / "sessions" / "2026" / "12" / "01"
            a_dir = c_base / "archived_sessions"
            s_dir.mkdir(parents=True)
            a_dir.mkdir(parents=True)
            sid = "01a1e979-e968-7150-8c5f-1d5879db9999"
            active_f = s_dir / f"rollout-2026-12-01T10-00-00-{sid}.jsonl"
            arch_f = a_dir / f"rollout-2026-12-01T10-00-00-{sid}.jsonl"
            rec = [
                {"timestamp": "2026-12-01T10:00:00Z", "type": "session_meta", "payload": {"id": sid}},
                {
                    "timestamp": "2026-12-01T10:00:01Z",
                    "type": "response_item",
                    "payload": {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "# AGENTS.md instructions explain this heading"}],
                    },
                },
            ]
            write_jsonl(active_f, rec)
            write_jsonl(arch_f, rec)
            found = codex.find_sessions(c_base / "sessions")
            self.assertEqual(len(found), 1)
            self.assertEqual(found[0].path, active_f)
            evs = codex.iter_events(active_f, sid)
            self.assertTrue(any(e.kind == "user" and "explain this heading" in e.text for e in evs))

            # Claude Code & Pi error propagation and Pi branch ref
            cc = root / "cc.jsonl"
            write_jsonl(
                cc,
                [
                    {
                        "type": "user",
                        "uuid": "u1",
                        "message": {
                            "content": [{"type": "tool_result", "is_error": True, "content": "boom"}]
                        },
                    }
                ],
            )
            cc_res = next(e for e in claude_code.iter_events(cc) if e.kind == "tool_result")
            self.assertEqual(cc_res.status, "error")

            pi_f = root / "pi.jsonl"
            write_jsonl(
                pi_f,
                [
                    {"type": "session", "version": 3, "id": "p1", "timestamp": "2026-12-01T00:00:00Z"},
                    {"type": "message", "id": "a", "parentId": None, "message": {"role": "user", "content": [{"type": "text", "text": "go"}]}},
                    {"type": "message", "id": "side", "parentId": "a", "message": {"role": "assistant", "content": [{"type": "text", "text": "drop"}]}},
                    {"type": "message", "id": "tr", "parentId": "a", "message": {"role": "toolResult", "toolName": "Bash", "isError": True, "content": [{"type": "text", "text": "failed"}]}},
                ],
            )
            pi_events = pi.iter_events(pi_f)
            pi_branch = next(e for e in pi_events if "忽略" in e.text)
            self.assertIn("part=branch:main", ref_text(pi_branch.ref))
            pi_res = next(e for e in pi_events if e.kind == "tool_result")
            self.assertEqual(pi_res.status, "error")
            self.assertEqual(pi_res.tool, "Bash")


class CompactionAdapterTests(unittest.TestCase):
    def test_claude_code_codex_dsh_antigravity_pi_workbuddy_compaction_subtypes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)

            # 1. antigravity CHECKPOINT
            ag = root / "ag.jsonl"
            write_jsonl(
                ag,
                [
                    {"type": "USER_INPUT", "step_index": 0, "content": "hi"},
                    {
                        "type": "CHECKPOINT",
                        "step_index": 1,
                        "created_at": "2026-12-27T15:00:00Z",
                        "content": "AG full summary " + ("x" * 1500),
                    },
                ],
            )
            ag_cps = [e for e in antigravity.iter_events(ag) if e.subtype == "compaction"]
            self.assertEqual(len(ag_cps), 1)
            self.assertIn("x" * 1500, ag_cps[0].text)

            # 2. claude_code compact_boundary + isCompactSummary + away_summary
            cc = root / "cc.jsonl"
            write_jsonl(
                cc,
                [
                    {
                        "type": "system",
                        "subtype": "compact_boundary",
                        "uuid": "b1",
                        "content": "Conversation compacted",
                    },
                    {
                        "type": "user",
                        "uuid": "u-sum",
                        "isCompactSummary": True,
                        "message": {"role": "user", "content": "CC summary body"},
                    },
                    {
                        "type": "system",
                        "subtype": "away_summary",
                        "uuid": "a1",
                        "content": "Quick recap note",
                    },
                    {
                        "type": "user",
                        "uuid": "u-real",
                        "message": {"role": "user", "content": "Real user follow-up"},
                    },
                ],
            )
            cc_events = claude_code.iter_events(cc)
            self.assertEqual(
                [e.subtype for e in cc_events if e.kind == "meta"],
                ["compaction_boundary", "compaction", ""],
            )
            self.assertIn("CC summary body", cc_events[1].text)
            self.assertIn("Quick recap note", cc_events[2].text)
            self.assertEqual([e.text for e in cc_events if e.kind == "user"], ["Real user follow-up"])

            # 3. codex compacted (plaintext + encrypted-only) and context_compacted
            cx = root / "cx.jsonl"
            write_jsonl(
                cx,
                [
                    {
                        "timestamp": "2026-12-13T16:00:00Z",
                        "type": "compacted",
                        "payload": {"message": "Codex plaintext summary"},
                    },
                    {
                        "timestamp": "2026-12-13T16:10:00Z",
                        "type": "compacted",
                        "payload": {
                            "message": "",
                            "replacement_history": [
                                {"type": "compaction", "encrypted_content": "gAAAAAB..."}
                            ],
                        },
                    },
                    {
                        "timestamp": "2026-12-13T16:11:00Z",
                        "type": "event_msg",
                        "payload": {"type": "context_compacted"},
                    },
                ],
            )
            cx_events = codex.iter_events(cx)
            self.assertEqual(
                [e.subtype for e in cx_events],
                ["compaction", "compaction_encrypted", "compaction_boundary"],
            )
            self.assertIn("Codex plaintext summary", cx_events[0].text)

            # 4. dsh compaction/start + compaction/summary + compaction/end
            dsh_f = root / "dsh.jsonl"
            write_jsonl(
                dsh_f,
                [
                    {"type": "compaction/start", "seq": 1, "time": 1794032415000, "data": {}},
                    {
                        "type": "compaction/summary",
                        "seq": 2,
                        "time": 1794032445000,
                        "data": {"summary": [{"type": "text", "text": "DSH full summary"}]},
                    },
                    {"type": "compaction/end", "seq": 3, "time": 1794032446000, "data": {}},
                ],
            )
            dsh_events = dsh.iter_events(dsh_f)
            self.assertEqual(
                [e.subtype for e in dsh_events],
                ["compaction_boundary", "compaction", "compaction_boundary"],
            )
            self.assertIn("DSH full summary", dsh_events[1].text)

            # 5. pi compaction vs om.observations.recorded
            pi_f = root / "pi.jsonl"
            write_jsonl(
                pi_f,
                [
                    {"type": "session", "version": 3, "id": "p1"},
                    {"type": "compaction", "id": "c1", "parentId": None, "summary": "Pi summary"},
                    {
                        "type": "custom",
                        "id": "o1",
                        "parentId": "c1",
                        "customType": "om.observations.recorded",
                        "data": {"observations": "Obs text"},
                    },
                ],
            )
            pi_events = pi.iter_events(pi_f)
            self.assertEqual([e.subtype for e in pi_events if e.subtype], ["compaction", "observation"])

            # 6. workbuddy defensive compaction & isCompactSummary
            wb_f = root / "wb.jsonl"
            write_jsonl(
                wb_f,
                [
                    {
                        "type": "message",
                        "id": "m1",
                        "parentId": None,
                        "role": "user",
                        "isCompactSummary": True,
                        "content": [{"type": "text", "text": "WB compact summary"}],
                    },
                    {
                        "type": "compaction",
                        "id": "c2",
                        "parentId": "m1",
                        "summary": "WB direct compaction",
                    },
                ],
            )
            wb_cps = [e for e in workbuddy.iter_events(wb_f) if e.subtype == "compaction"]
            self.assertEqual(len(wb_cps), 2)

    def test_zcode_opencode_alma_sqlite_compaction_full_text(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            long_summary = "SUMMARY-" + ("A" * 1200)

            # 1. zcode: part.type=compaction untruncated + message.summary dict + fallback body
            zdb = root / "db" / "db.sqlite"
            zdb.parent.mkdir(parents=True)
            con = sqlite3.connect(zdb)
            con.executescript(
                """
                CREATE TABLE session (id TEXT, title TEXT, directory TEXT, time_created INTEGER);
                CREATE TABLE message (id TEXT, session_id TEXT, time_created INTEGER, data TEXT);
                CREATE TABLE part (id TEXT, message_id TEXT, session_id TEXT, time_created INTEGER, sequence INTEGER, data TEXT);
                """
            )
            con.execute("INSERT INTO session VALUES ('s1', 't', 'F:/demo', 1)")
            con.execute(
                "INSERT INTO message VALUES ('m1', 's1', 1, ?)",
                (json.dumps({"role": "assistant"}),),
            )
            con.execute(
                "INSERT INTO part VALUES ('p1', 'm1', 's1', 1, 1, ?)",
                (json.dumps({"type": "compaction", "text": long_summary}),),
            )
            con.execute(
                "INSERT INTO message VALUES ('m2', 's1', 2, ?)",
                (json.dumps({"role": "user", "summary": {"title": "Compact summary", "body": "body-2"}}),),
            )
            con.execute(
                "INSERT INTO part VALUES ('p2', 'm2', 's1', 2, 1, ?)",
                (json.dumps({"type": "text", "synthetic": True, "text": "Full synthetic summary 2"}),),
            )
            con.execute(
                "INSERT INTO part VALUES ('p3', 'm2', 's1', 2, 2, ?)",
                (json.dumps({"type": "compaction", "auto": False}),),
            )
            con.execute(
                "INSERT INTO message VALUES ('m3', 's1', 3, ?)",
                (json.dumps({"role": "user", "summary": {"title": "Compact summary", "body": "Fallback body 3"}}),),
            )
            con.commit()
            con.close()
            z_events = zcode.iter_events(zdb, "s1")
            z_cps = [e for e in z_events if e.subtype == "compaction"]
            self.assertEqual(len(z_cps), 3)
            self.assertIn("A" * 1200, z_cps[0].text)
            self.assertIn("Full synthetic summary 2", z_cps[1].text)
            self.assertIn("Fallback body 3", z_cps[2].text)
            self.assertFalse(any(e.kind == "user" for e in z_events))

            # 2. opencode: message.summary=True + part.type=compaction
            odb = root / "opencode.db"
            con = sqlite3.connect(odb)
            con.executescript(
                """
                CREATE TABLE session (id TEXT, slug TEXT, directory TEXT, title TEXT, time_created INTEGER, time_updated INTEGER);
                CREATE TABLE message (id TEXT, session_id TEXT, time_created INTEGER, data TEXT);
                CREATE TABLE part (id TEXT, message_id TEXT, session_id TEXT, time_created INTEGER, data TEXT);
                """
            )
            con.execute("INSERT INTO session VALUES ('s1', 'slug', 'F:/demo', 't', 1, 2)")
            con.execute(
                "INSERT INTO message VALUES ('m1', 's1', 1, ?)",
                (json.dumps({"role": "assistant", "summary": True}),),
            )
            con.execute(
                "INSERT INTO part VALUES ('p1', 'm1', 's1', 1, ?)",
                (json.dumps({"type": "text", "text": "OpenCode summary text"}),),
            )
            con.commit()
            con.close()
            o_events = opencode.iter_events(odb, "s1")
            o_cps = [e for e in o_events if e.subtype == "compaction"]
            self.assertEqual(len(o_cps), 1)
            self.assertIn("OpenCode summary text", o_cps[0].text)

            # 3. alma: metadata.isCompactionIndicator + compactionSummary skips UI banner
            adb = root / "chat_threads.db"
            con = sqlite3.connect(adb)
            con.executescript(
                """
                CREATE TABLE chat_threads (id TEXT, title TEXT, model TEXT, workspace_id TEXT, created_at TEXT, updated_at TEXT);
                CREATE TABLE chat_messages (id TEXT, thread_id TEXT, parent_id TEXT, message TEXT, metadata TEXT, created_at TEXT);
                """
            )
            con.execute("INSERT INTO chat_threads VALUES ('t1', 'T', 'm', NULL, '2026-09-20T00:00:00Z', '2026-09-20T01:00:00Z')")
            con.execute(
                "INSERT INTO chat_messages VALUES (?, ?, NULL, ?, ?, ?)",
                (
                    "c-msg",
                    "t1",
                    json.dumps({"role": "assistant", "parts": [{"type": "text", "text": "Context Compacted banner"}]}),
                    json.dumps({"isCompactionIndicator": True, "compactionSummary": "Alma real summary body"}),
                    "2026-09-20T00:10:00Z",
                ),
            )
            con.commit()
            con.close()
            a_events = alma.iter_events(adb, "t1")
            a_cps = [e for e in a_events if e.subtype == "compaction"]
            self.assertEqual(len(a_cps), 1)
            self.assertIn("Alma real summary body", a_cps[0].text)
            self.assertIn("part=c-msg:compaction", ref_text(a_cps[0].ref))
            self.assertFalse(any(e.kind == "assistant" and "Context Compacted" in e.text for e in a_events))


if __name__ == "__main__":
    unittest.main()
