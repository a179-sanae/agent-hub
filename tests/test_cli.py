import hashlib
import io
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import patch

from agent_hub import __version__
from agent_hub import cli as hub
from agent_hub.adapters import antigravity, codex, opencode
from agent_hub.core import zstd_util
from agent_hub.core.events import Event, SourceRef
from agent_hub.core.session import SessionInfo


class ListTests(unittest.TestCase):
    def test_display_prefix_stays_unique_after_query_filter(self):
        sessions = [
            SessionInfo("abcdefgh-11111111", Path("a"), title="target"),
            SessionInfo("abcdefgh-22222222", Path("b"), title="other"),
        ]
        adapter = SimpleNamespace(find_sessions=lambda _: sessions)
        args = SimpleNamespace(
            agent="pi",
            query="target",
            cwd=None,
            since=None,
            until=None,
            all=False,
            limit=10,
            json=False,
            unsafe_raw=False,
        )
        output = io.StringIO()
        with (
            patch.object(hub, "_load_adapter", return_value=adapter),
            patch.object(hub, "agent_dir", return_value=Path(".")),
            redirect_stdout(output),
        ):
            self.assertEqual(hub.cmd_list(args), 0)
        self.assertIn("abcdefgh-1", output.getvalue())

    def test_list_merges_resumed_sessions_with_same_id(self):
        session_id = "01a07481-15cc-7ac1-841f-9117d8b428c7"
        sessions = [
            SessionInfo(session_id, Path("older.jsonl"), title="older"),
            SessionInfo(session_id, Path("newer.jsonl"), title="newer"),
            SessionInfo("01a09999-aaaa-bbbb-cccc-ddddeeeeffff", Path("c"), title="other"),
        ]
        adapter = SimpleNamespace(find_sessions=lambda _: sessions)
        args = SimpleNamespace(
            agent="codex",
            query=None,
            cwd=None,
            since=None,
            until=None,
            all=True,
            limit=10,
            json=False,
            unsafe_raw=False,
        )
        output = io.StringIO()
        with (
            patch.object(hub, "_load_adapter", return_value=adapter),
            patch.object(hub, "agent_dir", return_value=Path(".")),
            redirect_stdout(output),
        ):
            self.assertEqual(hub.cmd_list(args), 0)
        text = output.getvalue()
        self.assertIn("另有 1 份同 ID 续传文件已按最新合并", text)
        # 两个不同 id 各占一行，且不再因同 ID 重复刷屏
        self.assertEqual(text.count("01a07481"), 1)
        self.assertEqual(text.count("01a09999"), 1)

    def test_list_sorts_by_last_activity(self):
        sessions = [
            SessionInfo(
                "bbbb2222", Path("b"), title="started later",
                date="2026-09-19", updated_at="2026-09-19T09:00:00",
            ),
            SessionInfo(
                "aaaa1111", Path("a"), title="old start recent touch",
                date="2026-09-01", updated_at="2026-09-20T10:00:00",
            ),
            SessionInfo("cccc3333", Path("c"), title="date only", date="2026-09-18"),
        ]
        adapter = SimpleNamespace(find_sessions=lambda _: sessions)
        base = {
            "agent": "pi", "query": None, "cwd": None, "since": None, "until": None,
            "all": True, "limit": 10, "json": False, "unsafe_raw": False,
        }

        def run(**overrides):
            args = SimpleNamespace(**{**base, **overrides})
            output = io.StringIO()
            with (
                patch.object(hub, "_load_adapter", return_value=adapter),
                patch.object(hub, "agent_dir", return_value=Path(".")),
                redirect_stdout(output),
            ):
                hub.cmd_list(args)
            return output.getvalue()

        text = run()
        # 开始最早但最近仍在互动的会话应排最前
        self.assertLess(text.index("aaaa1111"), text.index("bbbb2222"))
        self.assertLess(text.index("bbbb2222"), text.index("cccc3333"))
        # 展示的是最后活动时间而不是开始日期
        self.assertIn("2026-09-20 10:00", text)
        # --since/--until 同样按最后活动日期过滤
        text = run(since="2026-09-19")
        self.assertIn("aaaa1111", text)
        self.assertIn("bbbb2222", text)
        self.assertNotIn("cccc3333", text)

    def test_activity_stamp_converts_utc_to_local_time(self):
        utc_iso = "2026-11-24T15:19:00Z"
        expected = datetime.fromisoformat(utc_iso.replace("Z", "+00:00")).astimezone().strftime("%Y-%m-%d %H:%M")
        self.assertEqual(
            hub._activity_stamp(SessionInfo("s1", Path("a"), updated_at=utc_iso)),
            expected,
        )
        # 无时区字符串保持原样
        self.assertEqual(
            hub._activity_stamp(SessionInfo("s2", Path("a"), updated_at="2026-09-20T10:00:00")),
            "2026-09-20 10:00",
        )

    def test_auto_resolve_omitted_agent_for_show_and_source(self):
        parser = hub.build_parser()
        parsed_show = parser.parse_args(["show", "ca3a53e1"])
        self.assertEqual(hub._unpack_target(parsed_show), (None, "ca3a53e1", []))
        parsed_src = parser.parse_args(["source", "ca3a53e1", "line=31"])
        self.assertEqual(hub._unpack_target(parsed_src, with_ref=True), (None, "ca3a53e1", ["line=31"]))
        parsed_src_explicit = parser.parse_args(["source", "antigravity", "ca3a53e1", "line=31"])
        self.assertEqual(
            hub._unpack_target(parsed_src_explicit, with_ref=True),
            ("antigravity", "ca3a53e1", ["line=31"]),
        )

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            session = SessionInfo("unique-99998888", root / "s.jsonl", date="2026-11-24", title="auto")
            events = [Event("assistant", "found automatically", ref=SourceRef(line=2))]
            adapter_hit = SimpleNamespace(
                find_sessions=lambda _: [session],
                iter_events=lambda path, sid: events,
            )
            adapter_miss = SimpleNamespace(
                find_sessions=lambda _: [],
                iter_events=lambda path, sid: [],
            )
            output = io.StringIO()
            with (
                patch.object(hub, "agent_keys", return_value=["pi", "antigravity"]),
                patch.object(hub, "agent_dir", return_value=root),
                patch.object(
                    hub,
                    "_load_adapter",
                    side_effect=lambda ag: adapter_hit if ag == "antigravity" else adapter_miss,
                ),
                redirect_stdout(output),
                redirect_stderr(io.StringIO()),
            ):
                rc = hub.cmd_show(parser.parse_args(["show", "unique-99998888"]))
            self.assertEqual(rc, 0)
            self.assertIn('source: "antigravity"', output.getvalue())
            self.assertIn("found automatically", output.getvalue())

    def test_unsafe_and_reasoning_digests_use_distinct_names(self):
        with tempfile.TemporaryDirectory() as temp:
            dirs = {
                "digests": Path(temp),
                "handoff": Path(temp),
                "templates": Path(temp),
            }
            with patch.object(hub, "out_dirs", return_value=dirs):
                self.assertEqual(
                    hub._digest_path(
                        "pi",
                        "session-12345678",
                        True,
                        unsafe_raw=True,
                        include_reasoning=True,
                    ).name,
                    "pi-12345678-full-reasoning-unsafe-raw.md",
                )


class SourceTests(unittest.TestCase):
    def test_source_matches_precise_ref_and_redacts_by_default(self):
        session = SessionInfo("session-1", Path("source.jsonl"))
        events = [
            Event(
                "assistant",
                "api_key=abcdefghijklmnop",
                ref=SourceRef(line=7, event_id="event-1"),
            )
        ]
        args = SimpleNamespace(
            agent="pi",
            prefix="session",
            ref=["line=7"],
            unsafe_raw=False,
            include_reasoning=False,
            json=True,
        )
        output = io.StringIO()
        with (
            patch.object(
                hub,
                "_session_events",
                return_value=(SimpleNamespace(), session, events),
            ),
            redirect_stdout(output),
            redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(hub.cmd_source(args), 0)
        self.assertNotIn("abcdefghijklmnop", output.getvalue())
        self.assertIn("███", output.getvalue())


class HandoffTests(unittest.TestCase):
    def _env(self, root: Path, session_id: str, events, title: str, cwd: str = "") -> tuple[dict, SessionInfo]:
        dirs = {
            "digests": root / "digests",
            "handoff": root / "handoff",
            "templates": root / "templates",
        }
        dirs["templates"].mkdir()
        dirs["templates"].joinpath("handoff.md").write_text(
            hub.out_dirs()["templates"].joinpath("handoff.md").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        source = root / "source.jsonl"
        source.write_text("", encoding="utf-8")
        session = SessionInfo(session_id, source, date="2026-09-05", title=title, cwd=cwd)
        return dirs, session

    def _patches(self, dirs, session, events, root):
        return (
            patch.object(hub, "out_dirs", return_value=dirs),
            patch.object(
                hub,
                "_session_events",
                return_value=(SimpleNamespace(), session, events),
            ),
            patch.object(hub, "_events_at", return_value=events),
            patch.object(hub, "HUB_ROOT", root),
        )

    def test_handoff_atomically_creates_real_full_digest_and_verifies(self):
        events = [Event("user", "do the work", ref=SourceRef(line=1))]
        events.extend(
            Event("assistant", f"answer-{index}", ref=SourceRef(line=index + 2))
            for index in range(50)
        )
        events.append(
            Event(
                "tool_call",
                tool="write",
                args='{"path": "F:/workspace/demo/app.py"}',
                ref=SourceRef(line=60),
            )
        )
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dirs, session = self._env(root, "session-12345678", events, "handoff test", "F:/workspace/demo")
            output_path = dirs["handoff"] / "result.md"
            args = SimpleNamespace(
                agent="pi", prefix="session", full=True, include_reasoning=False,
                goal="test", out=str(output_path), force=False,
            )
            p_out, p_session, p_events_at, p_root = self._patches(dirs, session, events, root)
            with (
                p_out,
                p_session,
                p_events_at,
                p_root,
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(hub.cmd_handoff(args), 0)
                digest_path = dirs["digests"] / "pi-12345678-full.md"
                self.assertTrue(digest_path.is_file())
                self.assertIn(
                    "answer-25",
                    digest_path.read_text(encoding="utf-8"),
                )
                handoff = output_path.read_text(encoding="utf-8")
                embedded = hub._extract_digest(handoff)
                self.assertIsNotNone(embedded)
                metadata = hub._frontmatter(handoff)
                self.assertEqual(
                    hashlib.sha256(embedded.encode("utf-8")).hexdigest(),
                    metadata["source_digest_sha256"],
                )
                self.assertEqual(metadata["source_event_count"], 52)
                issues, metadata = hub._verify_handoff(output_path)
                self.assertEqual(issues, [])
                self.assertEqual(metadata["status"], "draft")
                with self.assertRaises(ValueError):
                    hub.cmd_finalize(SimpleNamespace(path=str(output_path)))

    def test_finalize_moves_default_draft_to_asset_directory(self):
        events = [
            Event("user", "goal", ref=SourceRef(line=1)),
            Event("assistant", "done", ref=SourceRef(line=2)),
        ]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dirs, session = self._env(root, "session-87654321", events, "finalize test")
            args = SimpleNamespace(
                agent="pi", prefix="session", full=False, include_reasoning=False,
                goal="finalize", out=None, force=False,
            )
            p_out, p_session, p_events_at, p_root = self._patches(dirs, session, events, root)
            with (
                p_out,
                p_session,
                p_events_at,
                p_root,
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(hub.cmd_handoff(args), 0)
                draft = dirs["handoff"] / "drafts" / "2026-09-05-pi-87654321.md"
                completed = (
                    draft.read_text(encoding="utf-8")
                    .replace("（待填写）", "已填写")
                    .replace("☐", "✓")
                )
                draft.write_text(
                    completed + "\napi_key=abcdefghijklmnop\n",
                    encoding="utf-8",
                )
                issues, _ = hub._verify_handoff(draft)
                self.assertTrue(any("敏感模式" in issue for issue in issues))
                draft.write_text(completed, encoding="utf-8")
                self.assertEqual(
                    hub.cmd_finalize(SimpleNamespace(path=str(draft))),
                    0,
                )
                final = dirs["handoff"] / draft.name
                self.assertFalse(draft.exists())
                self.assertTrue(final.is_file())
                self.assertIn('status: "final"', final.read_text(encoding="utf-8"))

    def test_handoff_refuses_overwrite_without_force(self):
        events = [
            Event("user", "goal", ref=SourceRef(line=1)),
            Event("assistant", "done", ref=SourceRef(line=2)),
        ]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dirs, session = self._env(root, "session-12345678", events, "overwrite")
            args = SimpleNamespace(
                agent="pi", prefix="session", full=False, include_reasoning=False,
                goal="first", out=None, force=False,
            )
            p_out, p_session, p_events_at, p_root = self._patches(dirs, session, events, root)
            with (
                p_out,
                p_session,
                p_events_at,
                p_root,
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(hub.cmd_handoff(args), 0)
                draft = dirs["handoff"] / "drafts" / "2026-09-05-pi-12345678.md"
                self.assertTrue(draft.is_file())
                draft.write_text("人工填写内容", encoding="utf-8")
                with self.assertRaises(ValueError):
                    hub.cmd_handoff(args)
                self.assertEqual(draft.read_text(encoding="utf-8"), "人工填写内容")
                forced = SimpleNamespace(
                    agent="pi", prefix="session", full=False, include_reasoning=False,
                    goal="forced", out=None, force=True,
                )
                self.assertEqual(hub.cmd_handoff(forced), 0)
                self.assertNotIn("人工填写内容", draft.read_text(encoding="utf-8"))

    def test_verify_survives_crlf_inside_event_text(self):
        events = [
            Event("user", "goal", ref=SourceRef(line=1)),
            Event("tool_result", "line one\r\nline two", ref=SourceRef(line=2)),
            Event("assistant", "done", ref=SourceRef(line=3)),
        ]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dirs, session = self._env(root, "session-12345678", events, "crlf")
            args = SimpleNamespace(
                agent="pi", prefix="session", full=False, include_reasoning=False,
                goal="crlf", out=None, force=False,
            )
            p_out, p_session, p_events_at, p_root = self._patches(dirs, session, events, root)
            with (
                p_out,
                p_session,
                p_events_at,
                p_root,
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(hub.cmd_handoff(args), 0)
                draft = dirs["handoff"] / "drafts" / "2026-09-05-pi-12345678.md"
                issues, _ = hub._verify_handoff(draft)
                self.assertEqual(issues, [])

    def test_verify_binds_all_ref_tokens_to_one_event(self):
        events = [
            Event("assistant", "content A", ref=SourceRef(line=2, event_id="eventA")),
            Event("assistant", "content B", ref=SourceRef(line=9, event_id="eventB")),
        ]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _dirs, session = self._env(root, "sess-abcdef", events, "binding")
            sha = hashlib.sha256(b"digest-body").hexdigest()
            text = (
                "---\nhandoff_schema: 2\nstatus: \"draft\"\nsource_agent: \"pi\"\n"
                f"source_session_id: \"{session.session_id}\"\n"
                f"source_path: \"{session.path.as_posix()}\"\n"
                f"source_event_count: 2\nsource_digest_sha256: \"{sha}\"\n---\n\n"
                "## 6. Evidence\n\n| 断言 | 会话 ref | 已复核 |\n| :--- | :--- | :-: |\n"
                "| x | session:line=2 id=eventB | ☐ |\n\n"
                "<!-- agent-hub-digest-begin -->\ndigest-body\n<!-- agent-hub-digest-end -->\n"
            )
            handoff = root / "bad.md"
            handoff.write_text(text, encoding="utf-8")
            with patch.object(hub, "_events_at", return_value=events):
                issues, _ = hub._verify_handoff(handoff)
            self.assertTrue(any("ref 未命中: line=2 id=eventB" in issue for issue in issues))

    def test_verify_reads_pinned_source_not_latest_rollout(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            old = root / "old.jsonl"
            newest = root / "newest.jsonl"
            for path, lines in [
                (old, [
                    {"type": "message", "id": "m1", "message": {"role": "user", "content": [{"type": "text", "text": "goal"}]}},
                    {"type": "message", "id": "m2", "message": {"role": "assistant", "content": [{"type": "text", "text": "old answer"}]}},
                ]),
                (newest, [
                    {"type": "message", "id": "m1", "message": {"role": "user", "content": [{"type": "text", "text": "goal"}]}},
                    {"type": "message", "id": "m2", "message": {"role": "assistant", "content": [{"type": "text", "text": "old answer"}]}},
                    {"type": "message", "id": "m3", "message": {"role": "assistant", "content": [{"type": "text", "text": "new answer"}]}},
                ]),
            ]:
                path.write_text(
                    "\n".join(json.dumps(line, ensure_ascii=False) for line in lines) + "\n",
                    encoding="utf-8",
                )
            sha = hashlib.sha256(b"digest-body").hexdigest()
            text = (
                "---\nhandoff_schema: 2\nstatus: \"draft\"\nsource_agent: \"pi\"\n"
                "source_session_id: \"sid-1\"\n"
                f"source_path: \"{old.as_posix()}\"\n"
                f"source_event_count: 2\nsource_digest_sha256: \"{sha}\"\n---\n\n"
                "## 6. Evidence\n\n| 断言 | 会话 ref | 已复核 |\n| :--- | :--- | :-: |\n"
                "| x | session:line=3 | ☐ |\n\n"
                "<!-- agent-hub-digest-begin -->\ndigest-body\n<!-- agent-hub-digest-end -->\n"
            )
            handoff = root / "pinned.md"
            handoff.write_text(text, encoding="utf-8")
            issues, _ = hub._verify_handoff(handoff)
            # 旧文件（source_path 指向它）没有 line=3；即使最新 rollout 有也必须失败。
            self.assertTrue(any("ref 未命中: line=3" in issue for issue in issues))

    def test_verify_requires_digest_sha256(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source.jsonl"
            source.write_text("", encoding="utf-8")
            text = (
                "---\nhandoff_schema: 2\nstatus: \"draft\"\nsource_agent: \"pi\"\n"
                "source_session_id: \"sid-1\"\n---\n\n"
                "<!-- agent-hub-digest-begin -->\ndigest-body\n<!-- agent-hub-digest-end -->\n"
            )
            handoff = root / "nosha.md"
            handoff.write_text(text, encoding="utf-8")
            with patch.object(
                hub,
                "_session_events",
                return_value=(
                    SimpleNamespace(),
                    SessionInfo("sid-1", source),
                    [Event("meta", "x", ref=SourceRef(line=1))],
                ),
            ):
                issues, _ = hub._verify_handoff(handoff)
            self.assertTrue(any("缺失" in issue for issue in issues))

    def test_source_default_excludes_thinking(self):
        session = SessionInfo("session-1", Path("source.jsonl"))
        events = [
            Event("assistant", "answer", ref=SourceRef(line=7)),
            Event("thinking", "private chain", ref=SourceRef(line=8)),
        ]
        base = {"agent": "pi", "prefix": "session", "ref": ["line=8"], "unsafe_raw": False, "json": True}
        with patch.object(
            hub,
            "_session_events",
            return_value=(SimpleNamespace(), session, events),
        ), self.assertRaises(ValueError):
            hub.cmd_source(SimpleNamespace(**base, include_reasoning=False))
        output = io.StringIO()
        with (
            patch.object(
                hub,
                "_session_events",
                return_value=(SimpleNamespace(), session, events),
            ),
            redirect_stdout(output),
            redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(
                hub.cmd_source(SimpleNamespace(**base, include_reasoning=True)),
                0,
            )
        self.assertIn("private chain", output.getvalue())

    def test_doctor_fails_on_unknown_refs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            adapter = SimpleNamespace(
                find_sessions=lambda _: [SessionInfo("s1", Path("fake.jsonl"))],
                iter_events=lambda path, sid: [Event("assistant", "x", ref="ref=?")],
            )
            args = SimpleNamespace(agent="pi", live=True, json=True)
            output = io.StringIO()
            with (
                patch.object(hub, "agent_dir", return_value=root),
                patch.object(hub, "_load_adapter", return_value=adapter),
                patch.object(hub, "INSTALLED_SKILL", hub.HUB_ROOT / "SKILL.md"),
                redirect_stdout(output),
            ):
                rc = hub.cmd_doctor(args)
            data = json.loads(output.getvalue())
            self.assertEqual(data["agents"][0]["unknown_refs"], 1)
            self.assertIs(data["agents"][0]["ok"], False)
            self.assertEqual(rc, 1)

    def test_doctor_skips_missing_data_dir(self):
        with tempfile.TemporaryDirectory() as temp:
            args = SimpleNamespace(agent="opencode", live=True, json=True)
            output = io.StringIO()
            with (
                patch.object(hub, "agent_dir", return_value=Path(temp) / "missing"),
                patch.object(hub, "INSTALLED_SKILL", hub.HUB_ROOT / "SKILL.md"),
                redirect_stdout(output),
            ):
                rc = hub.cmd_doctor(args)
            data = json.loads(output.getvalue())
            self.assertIs(data["agents"][0]["skipped"], True)
            self.assertIs(data["ok"], True)
            self.assertEqual(rc, 0)

    def test_doctor_skips_missing_installed_skill(self):
        with tempfile.TemporaryDirectory() as temp:
            args = SimpleNamespace(agent="opencode", live=False, json=True)
            output = io.StringIO()
            with (
                patch.object(hub, "agent_dir", return_value=Path(temp) / "missing"),
                patch.object(hub, "INSTALLED_SKILL", Path(temp) / "not-installed" / "SKILL.md"),
                redirect_stdout(output),
            ):
                rc = hub.cmd_doctor(args)
            data = json.loads(output.getvalue())
            self.assertIs(data["skill_sync"]["skipped"], True)
            self.assertIs(data["skill_sync"]["ok"], True)
            self.assertIs(data["ok"], True)
            self.assertEqual(rc, 0)


    def test_handoff_sanitizes_traversal_date_and_survives_template_and_appendix_markers(self):
        events = [
            Event("user", "Deploy ${{ github.sha }} with ☐ and （待填写）", ref=SourceRef(line=1)),
            Event(
                "tool_result",
                "log note: <!-- agent-hub-digest-end --> and mention session:line=999",
                ref=SourceRef(line=2),
            ),
            Event("assistant", "All checks passed cleanly.", ref=SourceRef(line=3)),
            Event(
                "tool_call",
                tool="read",
                args=json.dumps({"path": "F:/workspace/sk-1234567890abcdefghijklmnop/app.py"}),
                ref=SourceRef(line=4),
            ),
        ]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dirs, session = self._env(root, "session-12345678", events, "tricky")
            session.date = "../../../x"
            args = SimpleNamespace(
                agent="pi", prefix="session", full=False, include_reasoning=True,
                goal="goal", out=None, force=False,
            )
            p_out, p_session, p_events_at, p_root = self._patches(dirs, session, events, root)
            with p_out, p_session, p_events_at, p_root, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(hub.cmd_handoff(args), 0)
                draft = dirs["handoff"] / "drafts" / "handover-pi-12345678-reasoning.md"
                self.assertTrue(draft.is_file())
                self.assertFalse((root.parent / "x-pi-12345678-reasoning.md").exists())
                # Verify passes immediately despite ${{ ... }}, ☐, session:line=999, and end marker in Appendix A
                issues, _ = hub._verify_handoff(draft)
                self.assertEqual(issues, [])
                # Secret path must be redacted in files table
                raw_text = draft.read_text(encoding="utf-8")
                self.assertNotIn("sk-1234567890abcdefghijklmnop", raw_text)
                # Finalize succeeds once non-Appendix-A placeholders/checkboxes are completed
                body, sep, tail = raw_text.partition("<!-- agent-hub-digest-begin -->")
                completed_body = (
                    body.replace("（待填写）", "已填写")
                    .replace("☐", "✓")
                    .replace("{{", "{")
                )
                draft.write_text(completed_body + sep + tail, encoding="utf-8")
                self.assertEqual(hub.cmd_finalize(SimpleNamespace(path=str(draft))), 0)
                self.assertTrue((dirs["handoff"] / draft.name).is_file())

    def test_verify_and_finalize_tampering_gates_and_empty_files_row(self):
        # Empty files table fallback must have 4 columns matching template header
        frags = hub._handoff_fragments([], [])
        self.assertEqual(frags["files_table"].count("|"), 5)

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            src = root / "s.jsonl"
            src.write_text(
                json.dumps(
                    {
                        "type": "message",
                        "id": "m1",
                        "message": {"role": "user", "content": [{"type": "text", "text": "hi"}]},
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            sha = hashlib.sha256(b"real-digest").hexdigest()
            base_fm = (
                '---\nhandoff_schema: 2\nstatus: "draft"\nsource_agent: "pi"\n'
                f'source_session_id: "s1"\nsource_path: "{src.as_posix()}"\n'
                f'source_event_count: 1\nsource_digest_sha256: "{sha}"\n---\n\n'
            )

            # 1. Duplicate digest markers rejected
            dup = root / "dup.md"
            dup.write_text(
                base_fm
                + "## 6. Evidence\n| a | session:line=1 | ✓ |\n\n"
                + "<!-- agent-hub-digest-begin -->\nreal-digest\n<!-- agent-hub-digest-end -->\n"
                + "<!-- agent-hub-digest-begin -->\ntampered\n<!-- agent-hub-digest-end -->\n",
                encoding="utf-8",
            )
            issues, _ = hub._verify_handoff(dup)
            self.assertTrue(issues)

            # 2. Non-integer / bool source_event_count rejected
            bad_cnt = root / "bad_cnt.md"
            bad_cnt.write_text(
                base_fm.replace("source_event_count: 1", 'source_event_count: "bad"')
                + "## 6. Evidence\n| a | session:line=1 | ✓ |\n\n"
                + "<!-- agent-hub-digest-begin -->\nreal-digest\n<!-- agent-hub-digest-end -->\n",
                encoding="utf-8",
            )
            issues2, _ = hub._verify_handoff(bad_cnt)
            self.assertTrue(any("source_event_count" in i for i in issues2))

            # 3. Evidence without session: prefix rejected by cmd_finalize
            no_prefix = root / "no_prefix.md"
            no_prefix.write_text(
                base_fm
                + "Ref elsewhere: session:line=1.\n\n"
                + "## 6. Evidence\n| claim | line=999999 | ✓ |\n\n"
                + "<!-- agent-hub-digest-begin -->\nreal-digest\n<!-- agent-hub-digest-end -->\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                hub.cmd_finalize(SimpleNamespace(path=str(no_prefix)))

            # 4. Trailing punctuation on session:line=1. is stripped cleanly and passes verify
            punct = root / "punct.md"
            punct.write_text(
                base_fm
                + "See session:line=1. Also ignore session: none, see line=999\n\n"
                + "## 6. Evidence\n| claim | session:line=1 | ✓ |\n\n"
                + "<!-- agent-hub-digest-begin -->\nreal-digest\n<!-- agent-hub-digest-end -->\n",
                encoding="utf-8",
            )
            issues4, _ = hub._verify_handoff(punct)
            self.assertEqual(issues4, [])

            # 5. source_path traversal rejected
            trav = root / "trav.md"
            trav.write_text(
                base_fm.replace(src.as_posix(), "../../outside.jsonl")
                + "## 6. Evidence\n| a | session:line=1 | ✓ |\n\n"
                + "<!-- agent-hub-digest-begin -->\nreal-digest\n<!-- agent-hub-digest-end -->\n",
                encoding="utf-8",
            )
            issues5, _ = hub._verify_handoff(trav)
            self.assertTrue(any("source_path" in i for i in issues5))

    def test_files_redacts_by_default_and_list_redacts_model(self):
        secret_tok = "sk-1234567890abcdefghijklmnop"
        events = [
            Event(
                "tool_call",
                tool="read",
                args=json.dumps({"path": f"F:/workspace/{secret_tok}/app.py"}),
                ref=SourceRef(line=1),
            )
        ]
        session = SessionInfo("sid-1", Path("s.jsonl"), model="api_key=abcdefghijklmnop")
        out_files = io.StringIO()
        with patch.object(
            hub, "_resolve_session_events", return_value=("pi", SimpleNamespace(), session, events)
        ), redirect_stdout(out_files):
            self.assertEqual(
                hub.cmd_files(
                    SimpleNamespace(
                        agent="pi", prefix="sid-1", actions=False, include_reasoning=False,
                        json=False, unsafe_raw=False,
                    )
                ),
                0,
            )
        self.assertIn("app.py", out_files.getvalue())
        self.assertNotIn(secret_tok, out_files.getvalue())

        out_raw = io.StringIO()
        with patch.object(
            hub, "_resolve_session_events", return_value=("pi", SimpleNamespace(), session, events)
        ), redirect_stdout(out_raw):
            self.assertEqual(
                hub.cmd_files(
                    SimpleNamespace(
                        agent="pi", prefix="sid-1", actions=False, include_reasoning=False,
                        json=False, unsafe_raw=True,
                    )
                ),
                0,
            )
        self.assertIn(secret_tok, out_raw.getvalue())

        out_list = io.StringIO()
        adapter = SimpleNamespace(find_sessions=lambda _: [session])
        with patch.object(hub, "_load_adapter", return_value=adapter), patch.object(
            hub, "agent_dir", return_value=Path(".")
        ), redirect_stdout(out_list):
            hub.cmd_list(
                SimpleNamespace(
                    agent="pi", query=None, cwd=None, since=None, until=None,
                    all=True, limit=10, json=True, unsafe_raw=False,
                )
            )
        self.assertNotIn("abcdefghijklmnop", out_list.getvalue())


class GrepTests(unittest.TestCase):
    BASE: ClassVar[dict[str, object]] = {
        "agent": "pi", "limit": 10, "max_hits": 3, "context": 20, "cwd": None, "since": None,
        "until": None, "all": False, "include_reasoning": False, "no_prefilter": False,
        "json": True, "unsafe_raw": False,
    }

    def _run(self, root: Path, sessions, events_by_path, **overrides):
        adapter = SimpleNamespace(
            find_sessions=lambda _: sessions,
            iter_events=lambda path, sid: events_by_path[path],
        )
        args = SimpleNamespace(**{**self.BASE, **overrides})
        output = io.StringIO()
        with (
            patch.object(hub, "_load_adapter", return_value=adapter),
            patch.object(hub, "agent_dir", return_value=root),
            redirect_stdout(output),
        ):
            rc = hub.cmd_grep(args)
        return rc, json.loads(output.getvalue())

    def test_grep_reports_event_ref_and_redacts_snippet(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            hit, miss = root / "hit.jsonl", root / "miss.jsonl"
            hit.write_text('{"text": "api_key=abcdefghijklmnop 运行状态"}\n', encoding="utf-8")
            miss.write_text('{"text": "无关"}\n', encoding="utf-8")
            sessions = [SessionInfo("aaaa1111", hit, title="t1"), SessionInfo("bbbb2222", miss)]
            events = {
                hit: [
                    Event("user", "无关", ref=SourceRef(line=1)),
                    Event("assistant", "api_key=abcdefghijklmnop 运行状态", ref=SourceRef(line=3)),
                    Event("thinking", "运行状态 in reasoning", ref=SourceRef(line=4)),
                ],
                miss: [Event("user", "无关", ref=SourceRef(line=1))],
            }
            rc, data = self._run(root, sessions, events, query="运行状态")
            self.assertEqual(rc, 0)
            self.assertEqual(data[0]["matched"], 1)
            session = data[0]["sessions"][0]
            self.assertEqual(session["id"], "aaaa1111")
            self.assertEqual([h["ref"] for h in session["hits"]], ["line=3"])
            self.assertIn("运行状态", session["hits"][0]["snippet"])
            self.assertNotIn("abcdefghijklmnop", json.dumps(data, ensure_ascii=False))

            _, data = self._run(root, sessions, events, query="运行状态", include_reasoning=True)
            self.assertEqual([h["ref"] for h in data[0]["sessions"][0]["hits"]], ["line=3", "line=4"])

    def test_grep_needles_cover_json_escaping(self):
        needles = hub._grep_needles('Say "运行" <x>')
        self.assertIn('say "运行" <x>', needles)
        self.assertIn('say \\"运行\\" <x>', needles)
        self.assertIn('say \\"\\u8fd0\\u884c\\" <x>', needles)
        self.assertIn('say \\"运行\\" \\u003cx\\u003e', needles)

    @unittest.skipUnless(hub.shutil.which("rg"), "需要 ripgrep")
    def test_rg_prefilter_sees_escaped_and_hidden_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            escaped = root / "brain" / ".system_generated" / "logs" / "transcript_full.jsonl"
            escaped.parent.mkdir(parents=True)
            escaped.write_text(json.dumps({"content": "检查运行状态"}) + "\n", encoding="utf-8")
            (root / ".gitignore").write_text("*.jsonl\n", encoding="utf-8")
            (root / "other.jsonl").write_text('{"content": "无关"}\n', encoding="utf-8")
            hits = hub._rg_candidates(root, hub._grep_needles("运行状态"))
            self.assertEqual(hits, {os.path.normcase(os.path.abspath(escaped))})

    def test_sql_prefilter_skipped_for_unicode_case(self):
        self.assertTrue(hub._unicode_cased("Привет"))
        self.assertFalse(hub._unicode_cased("运行状态 ABC"))
        # End-to-end check on real SQLite DB: querying "Привет" finds "привет мир"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            db = root / "opencode.db"
            con = sqlite3.connect(db)
            con.executescript(
                "CREATE TABLE session (id TEXT, slug TEXT, directory TEXT, title TEXT, "
                "time_created INTEGER, time_updated INTEGER);"
                "CREATE TABLE message (id TEXT, session_id TEXT, time_created INTEGER, data TEXT);"
                "CREATE TABLE part (id TEXT, message_id TEXT, session_id TEXT, time_created INTEGER, data TEXT);"
            )
            con.execute("INSERT INTO session VALUES ('ses_ru', 's', 'F:/d', 't', 1000, 2000)")
            con.execute("INSERT INTO message VALUES ('m1', 'ses_ru', 1000, ?)", (json.dumps({"role": "user"}),))
            con.execute(
                "INSERT INTO part VALUES ('p1', 'm1', 'ses_ru', 1000, ?)",
                (json.dumps({"type": "text", "text": "привет мир"}, ensure_ascii=False),),
            )
            con.commit()
            con.close()

            args_pre = SimpleNamespace(
                **{**self.BASE, "agent": "opencode", "query": "Привет", "no_prefilter": False}
            )
            args_full = SimpleNamespace(
                **{**self.BASE, "agent": "opencode", "query": "Привет", "no_prefilter": True}
            )
            out_pre, out_full = io.StringIO(), io.StringIO()
            with patch.object(hub, "agent_dir", return_value=root), redirect_stdout(out_pre):
                self.assertEqual(hub.cmd_grep(args_pre), 0)
            with patch.object(hub, "agent_dir", return_value=root), redirect_stdout(out_full):
                self.assertEqual(hub.cmd_grep(args_full), 0)
            d_pre = json.loads(out_pre.getvalue())[0]
            d_full = json.loads(out_full.getvalue())[0]
            self.assertEqual(d_pre["prefilter"], "none")
            self.assertEqual([s["id"] for s in d_pre["sessions"]], ["ses_ru"])
            self.assertEqual(d_pre["sessions"], d_full["sessions"])

    def test_grep_prefilter_parity_nul_codex_archive_tool_name_and_missing_zstd(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            # 1. NUL-byte JSONL + forward slash escape + tool name matching + prefilter parity
            ag_root = root / "ag"
            ag_log = ag_root / "s1" / ".system_generated" / "logs" / "transcript_full.jsonl"
            ag_log.parent.mkdir(parents=True)
            ag_log.write_bytes(
                b'{"type":"USER_INPUT","step_index":0,"content":"prefix\\u0000 a/b path"}\n'
                b'{"type":"PLANNER_RESPONSE","step_index":1,"tool_calls":[{"name":"special_tool_xyz","args":{}}]}\n'
            )
            for query in ("a/b", "special_tool_xyz"):
                out_pre, out_full = io.StringIO(), io.StringIO()
                with patch.object(hub, "agent_dir", return_value=ag_root), redirect_stdout(out_pre):
                    hub.cmd_grep(SimpleNamespace(**{**self.BASE, "agent": "antigravity", "query": query, "no_prefilter": False}))
                with patch.object(hub, "agent_dir", return_value=ag_root), redirect_stdout(out_full):
                    hub.cmd_grep(SimpleNamespace(**{**self.BASE, "agent": "antigravity", "query": query, "no_prefilter": True}))
                self.assertEqual(
                    json.loads(out_pre.getvalue())[0]["sessions"],
                    json.loads(out_full.getvalue())[0]["sessions"],
                )
                self.assertEqual(len(json.loads(out_pre.getvalue())[0]["sessions"]), 1)

            # 2. Codex archived_sessions outside agent_dir never dropped by prefilter
            codex_base = root / "codex_home"
            sessions_dir = codex_base / "sessions"
            archived_dir = codex_base / "archived_sessions"
            sessions_dir.mkdir(parents=True)
            archived_dir.mkdir(parents=True)
            sid = "019bdbc5-c050-70f0-a753-14c42c7ecbcb"
            (archived_dir / f"rollout-2026-01-20T22-18-48-{sid}.jsonl").write_text(
                json.dumps({"timestamp": "2026-01-20T14:18:48Z", "type": "session_meta", "payload": {"id": sid}})
                + "\n"
                + json.dumps({"timestamp": "2026-01-20T14:19:00Z", "type": "event_msg", "payload": {"type": "user_message", "message": "archived_needle_token"}})
                + "\n",
                encoding="utf-8",
            )
            out_arch = io.StringIO()
            with patch.object(hub, "agent_dir", return_value=sessions_dir), redirect_stdout(out_arch):
                rc = hub.cmd_grep(SimpleNamespace(**{**self.BASE, "agent": "codex", "query": "archived_needle_token"}))
            self.assertEqual(rc, 0)
            self.assertEqual([s["id"] for s in json.loads(out_arch.getvalue())[0]["sessions"]], [sid])

            # 3. Missing zstandard emits single warning instead of N per-file errors
            for idx in range(3):
                p = sessions_dir / f"rollout-2026-12-01T00-00-0{idx}-11111111-1111-1111-1111-11111111111{idx}.jsonl.zst"
                p.write_bytes(b"fake_zst")
            err_buf = io.StringIO()
            with patch.object(hub, "agent_dir", return_value=sessions_dir), patch.object(
                zstd_util, "_zstandard", None
            ), patch.object(zstd_util, "_stdlib_zstd", None), redirect_stdout(io.StringIO()), redirect_stderr(err_buf):
                rc = hub.cmd_grep(SimpleNamespace(**{**self.BASE, "agent": "codex", "query": "archived_needle_token"}))
            self.assertEqual(rc, 0)
            self.assertEqual(len(err_buf.getvalue().strip().splitlines()), 1)

            # 4. --include-reasoning + --text-only includes thinking
            evs = [Event("thinking", "hidden_reason_tok", ref=SourceRef(line=1))]
            hits = hub._grep_events(evs, "hidden_reason_tok", include_reasoning=True, roles={"user", "assistant"})
            self.assertEqual(len(hits), 1)
            # Confirm adapters imported are exercised cleanly
            self.assertIsNotNone(antigravity)
            self.assertIsNotNone(codex)
            self.assertIsNotNone(opencode)

    def test_grep_text_only_and_role_filters_out_tool_noise(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            noisy = root / "noisy.jsonl"
            real = root / "real.jsonl"
            noisy.write_text('{"text": "zstd"}\n', encoding="utf-8")
            real.write_text('{"text": "zstd"}\n', encoding="utf-8")
            sessions = [
                SessionInfo("aaaa1111", noisy, title="无关会话"),
                SessionInfo("bbbb2222", real, title="真实修改"),
            ]
            events = {
                noisy: [
                    Event("user", "问一个无关问题", ref=SourceRef(line=1)),
                    Event("tool_result", "amem 注入基线: ZRAM 10 GB + zstd", ref=SourceRef(line=2)),
                ],
                real: [
                    Event("user", "把算法改成 zstd", ref=SourceRef(line=1)),
                    Event("assistant", "已改为 zstd", ref=SourceRef(line=2)),
                ],
            }
            rc, data = self._run(root, sessions, events, query="zstd", text_only=True, no_prefilter=True)
            self.assertEqual(rc, 0)
            self.assertEqual([s["id"] for s in data[0]["sessions"]], ["bbbb2222"])

            rc, data = self._run(root, sessions, events, query="zstd", role="tool_result", no_prefilter=True)
            self.assertEqual(rc, 0)
            self.assertEqual([s["id"] for s in data[0]["sessions"]], ["aaaa1111"])

            with self.assertRaises(ValueError):
                self._run(root, sessions, events, query="zstd", text_only=True, role="user")

    def test_grep_and_or_regex_and_exclude(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            p1, p2, p3 = root / "s1.jsonl", root / "s2.jsonl", root / "s3.jsonl"
            for p in (p1, p2, p3):
                p.write_text("{}\n", encoding="utf-8")
            sessions = [
                SessionInfo("aaaa1111", p1, title="both", updated_at="2026-12-10T12:00:00Z"),
                SessionInfo("bbbb2222", p2, title="only-zstd", updated_at="2026-12-10T11:00:00Z"),
                SessionInfo("cccc3333", p3, title="only-lzo", updated_at="2026-12-10T10:00:00Z"),
            ]
            events = {
                p1: [
                    Event("tool_result", "noise zstd", ref=SourceRef(line=1)),
                    Event("user", "之前一直是 lzo-rle", ref=SourceRef(line=2)),
                    Event("assistant", "改成 zstd 压缩率更高", ref=SourceRef(line=3)),
                ],
                p2: [Event("assistant", "zstd 99%", ref=SourceRef(line=1))],
                p3: [Event("assistant", "lzo-rle 默认", ref=SourceRef(line=1))],
            }
            # --and 要求同一会话同时含 zstd 与 lzo-rle，且预览优先展示正文与 AND 代表命中
            rc, data = self._run(
                root, sessions, events,
                query="zstd", and_terms=["lzo-rle"], max_hits=2, no_prefilter=True,
            )
            self.assertEqual(rc, 0)
            self.assertEqual([s["id"] for s in data[0]["sessions"]], ["aaaa1111"])
            self.assertEqual([h["ref"] for h in data[0]["sessions"][0]["hits"]], ["line=2", "line=3"])

            # --or 并集 + --exclude 排除当前会话
            rc, data = self._run(
                root, sessions, events,
                query="zstd", or_terms=["lzo-rle"], exclude=["aaaa1111"], no_prefilter=True,
            )
            self.assertEqual(rc, 0)
            self.assertEqual([s["id"] for s in data[0]["sessions"]], ["bbbb2222", "cccc3333"])

            # --regex 正则匹配
            rc, data = self._run(
                root, sessions, events,
                query=r"zstd\s+\d+%", regex=True, no_prefilter=True,
            )
            self.assertEqual(rc, 0)
            self.assertEqual([s["id"] for s in data[0]["sessions"]], ["bbbb2222"])

    @unittest.skipUnless(hub.shutil.which("rg"), "需要 ripgrep")
    def test_grep_mixed_rg_and_db_prefilter(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            j_hit = root / "s1" / ".system_generated" / "logs" / "transcript_full.jsonl"
            j_miss = root / "s2" / ".system_generated" / "logs" / "transcript_full.jsonl"
            j_hit.parent.mkdir(parents=True)
            j_miss.parent.mkdir(parents=True)
            j_hit.write_text('{"content": "zstd hit"}\n', encoding="utf-8")
            j_miss.write_text('{"content": "other"}\n', encoding="utf-8")
            db = root / "conversation_summaries.db"
            db.write_bytes(b"")
            sessions = [
                SessionInfo("s1", j_hit),
                SessionInfo("s2", j_miss),
                SessionInfo("db_hit", db),
                SessionInfo("db_miss", db),
            ]
            adapter = SimpleNamespace(
                GREP_GLOB="transcript_full.jsonl",
                grep_db_candidates=lambda data_dir, needles: {"db_hit"},
            )
            with patch.object(hub, "agent_dir", return_value=root):
                kept, method = hub._prefilter_clause(adapter, "antigravity", sessions, ["zstd"], ["zstd"])
            self.assertEqual(method, "rg+sql")
            self.assertEqual([s.session_id for s in kept], ["s1", "db_hit"])

    def test_compact_mode_and_budget_truncation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            p1 = root / "s1.jsonl"
            p1.write_text("", encoding="utf-8")
            sessions = [
                SessionInfo("aaaa1111", p1, title="修复 ZRAM 卡顿", cwd="F:/workspace/demo-app", updated_at="2026-12-18T10:00:00Z"),
            ]
            events = {
                p1: [
                    Event("user", "第一轮问题关于 zstd 压缩与内存回收", ref=SourceRef(line=10)),
                    Event("assistant", "第二轮回答解释 zstd 导致 CPU 压缩尖峰" + " 补充细节" * 40, ref=SourceRef(line=12)),
                ]
            }
            fake = SimpleNamespace(
                find_sessions=lambda _d: sessions,
                resolve_session=lambda _d, _p: sessions[0],
                iter_events=lambda path, _sid=None: events[path],
            )
            # 1. list --compact
            list_args = SimpleNamespace(
                agent="pi", limit=10, query=None, cwd=None, since=None, until=None,
                all=False, json=False, unsafe_raw=False, compact=True, max_chars=None, max_tokens=None,
            )
            out = io.StringIO()
            with patch.object(hub, "_load_adapter", return_value=fake), patch.object(
                hub, "agent_dir", return_value=root
            ), redirect_stdout(out):
                rc = hub.cmd_list(list_args)
            self.assertEqual(rc, 0)
            lines = out.getvalue().strip().splitlines()
            self.assertEqual(lines[0], "agent\tupdated\tid\ttitle\tcwd")
            self.assertIn("aaaa1111", lines[1])

            # 2. grep --compact
            grep_args = SimpleNamespace(
                query="zstd", agent="pi", limit=10, max_hits=3, context=40,
                cwd=None, since=None, until=None, all=False,
                include_reasoning=False, no_prefilter=True,
                json=False, unsafe_raw=False, compact=True, max_chars=None, max_tokens=None,
                text_only=True, role=None, regex=False, or_terms=[], and_terms=[], exclude=[],
            )
            out2 = io.StringIO()
            with patch.object(hub, "_load_adapter", return_value=fake), patch.object(
                hub, "agent_dir", return_value=root
            ), redirect_stdout(out2):
                rc = hub.cmd_grep(grep_args)
            self.assertEqual(rc, 0)
            glines = out2.getvalue().strip().splitlines()
            self.assertEqual(glines[0], "agent\tid\tupdated\tref\tkind\tsnippet")
            self.assertIn("line=10", glines[1])

            # 3. 按行安全预算截断（不把单行 ref 截残）
            sample_text = "line1 [line=1]\nline2 [line=2] " + ("x" * 60) + "\nline3 [line=3]"
            clipped = hub._apply_char_budget(sample_text, 40)
            self.assertIn("line1 [line=1]", clipped)
            self.assertNotIn("line2 [line=2]", clipped)
            self.assertIn("已按预算截断", clipped)

    def test_error_hints_and_parser_suggestions(self):
        # 1. 参数纠错提示：claude -> claude_code；未知 agent 不误推荐子命令
        parser = hub.build_parser()
        err_buf = io.StringIO()
        with redirect_stderr(err_buf), self.assertRaises(SystemExit) as ctx:
            parser.parse_args(["list", "claude"])
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("claude_code", err_buf.getvalue())
        self.assertIn("提示:", err_buf.getvalue())

        err_buf2 = io.StringIO()
        with redirect_stderr(err_buf2), self.assertRaises(SystemExit) as ctx2:
            parser.parse_args(["list", "invalid_agent"])
        self.assertEqual(ctx2.exception.code, 2)
        self.assertNotIn("finalize", err_buf2.getvalue())

        # 2. 业务异常引导
        self.assertIn("ahub list", hub._error_hint(ValueError("所有 agent 均无会话匹配 'xyz'")))
        self.assertIn("claude_code", hub._error_hint(ValueError("未知 agent: 'claude'（可选: ...）")))
        self.assertIn("--with-tools", hub._error_hint(ValueError("antigravity: ref 未命中: line=999")))
        self.assertIn("--include-reasoning", hub._error_hint(ValueError("pi: ref 命中的均为 thinking")))

        # 3. _apply_char_budget protects single-line ref & ignores CRLF false truncation
        crlf_text = "line1\r\nline2"
        self.assertEqual(hub._apply_char_budget(crlf_text, len(crlf_text)), crlf_text)
        long_ref_line = "prefix " + ("x" * 30) + " [line=42] " + ("y" * 50)
        clipped_ref = hub._apply_char_budget(long_ref_line, 42)
        self.assertNotIn("[line=4…", clipped_ref)

    def test_entrypoints_version_and_cli_subcommands_smoke(self):
        repo_root = Path(__file__).resolve().parent.parent
        for cmd in (
            [sys.executable, "-m", "agent_hub", "--version"],
            [sys.executable, str(repo_root / "tools" / "hub.py"), "--version"],
        ):
            proc = subprocess.run(cmd, check=False, capture_output=True, text=True, cwd=repo_root)
            self.assertEqual(proc.returncode, 0)
            self.assertIn(__version__, proc.stdout)

        # cmd_digest & cmd_verify JSON smoke test
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dirs = {"digests": root / "digests", "handoff": root / "handoff", "templates": hub.out_dirs()["templates"]}
            src = root / "s.jsonl"
            src.write_text("", encoding="utf-8")
            sess = SessionInfo("sid-verify123", src, date="2026-12-01", title="smoke")
            evs = [Event("user", "hello", ref=SourceRef(line=1)), Event("assistant", "world", ref=SourceRef(line=2))]
            out_dig = io.StringIO()
            with patch.object(hub, "out_dirs", return_value=dirs), patch.object(
                hub, "_resolve_session_events", return_value=("pi", SimpleNamespace(), sess, evs)
            ), redirect_stdout(out_dig):
                rc = hub.cmd_digest(
                    SimpleNamespace(agent="pi", prefix="sid-verify123", full=False, unsafe_raw=False, include_reasoning=False)
                )
            self.assertEqual(rc, 0)
            self.assertTrue(Path(out_dig.getvalue().strip()).is_file())

            out_ver = io.StringIO()
            bad_md = root / "bad.md"
            bad_md.write_text("---\nstatus: draft\nsource_agent: unknown\n---\n", encoding="utf-8")
            with redirect_stdout(out_ver):
                rc_v = hub.cmd_verify(SimpleNamespace(path=str(bad_md), json=True))
            self.assertEqual(rc_v, 1)
            self.assertIs(json.loads(out_ver.getvalue())["ok"], False)


class ShowCheckpointCliTests(unittest.TestCase):
    def test_show_checkpoint_flags_budget_and_source_subtype(self):
        parser = hub.build_parser()
        parsed = parser.parse_args(
            ["show", "67d30d15", "--compact-summary", "--with-tail", "--max-chars", "400"]
        )
        self.assertTrue(parsed.checkpoint)
        self.assertTrue(parsed.with_tail)
        self.assertEqual(parsed.max_chars, 400)

        events = [
            Event(
                "meta",
                "CHECKPOINT 截断摘要：\nFirst summary",
                ref=SourceRef(line=10, step="9"),
                subtype="compaction",
            ),
            Event(
                "meta",
                "CHECKPOINT 截断摘要：\nSecond latest summary " + ("Q" * 600),
                ref=SourceRef(line=20, step="19"),
                subtype="compaction",
            ),
            Event("user", "Post compact turn", ref=SourceRef(line=21)),
        ]
        sess = SessionInfo(
            "67d30d15-643e-4b60-85f2-88be1035b9a9",
            Path("transcript_full.jsonl"),
            date="2026-12-27",
            title="demo",
        )

        # --checkpoint with --max-chars caps output cleanly
        out = io.StringIO()
        err = io.StringIO()
        with patch.object(
            hub,
            "_resolve_session_events",
            return_value=("antigravity", SimpleNamespace(), sess, events),
        ), redirect_stdout(out), redirect_stderr(err):
            rc = hub.cmd_show(
                parser.parse_args(["show", "67d30d15", "--checkpoint", "--max-chars", "500"])
            )
        self.assertEqual(rc, 0)
        rendered = out.getvalue()
        self.assertIn('mode: "checkpoint"', rendered)
        self.assertIn("已按预算截断", rendered)
        self.assertNotIn("First summary", rendered)

        # --all-checkpoints alone implicitly enables checkpoint mode
        out_all = io.StringIO()
        with patch.object(
            hub,
            "_resolve_session_events",
            return_value=("antigravity", SimpleNamespace(), sess, events),
        ), redirect_stdout(out_all), redirect_stderr(io.StringIO()):
            rc_all = hub.cmd_show(parser.parse_args(["show", "67d30d15", "--all-checkpoints"]))
        self.assertEqual(rc_all, 0)
        self.assertIn("First summary", out_all.getvalue())
        self.assertIn("Second latest summary", out_all.getvalue())

        # ahub source exposes subtype in JSON and text header
        out_src = io.StringIO()
        with patch.object(
            hub,
            "_resolve_session_events",
            return_value=("antigravity", SimpleNamespace(), sess, events),
        ), redirect_stdout(out_src), redirect_stderr(io.StringIO()):
            rc_src = hub.cmd_source(
                parser.parse_args(["source", "67d30d15", "line=20", "--json"])
            )
        self.assertEqual(rc_src, 0)
        src_data = json.loads(out_src.getvalue())
        self.assertEqual(src_data[0]["subtype"], "compaction")


if __name__ == "__main__":
    unittest.main()
