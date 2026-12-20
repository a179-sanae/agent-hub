import hashlib
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agent_hub import cli as hub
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
        base = dict(
            agent="pi", query=None, cwd=None, since=None, until=None,
            all=True, limit=10, json=False, unsafe_raw=False,
        )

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
        from datetime import datetime, timezone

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
            dirs, session = self._env(root, "sess-abcdef", events, "binding")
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
        base = dict(agent="pi", prefix="session", ref=["line=8"], unsafe_raw=False, json=True)
        with patch.object(
            hub,
            "_session_events",
            return_value=(SimpleNamespace(), session, events),
        ):
            with self.assertRaises(ValueError):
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


class GrepTests(unittest.TestCase):
    BASE = dict(
        agent="pi", limit=10, max_hits=3, context=20, cwd=None, since=None,
        until=None, all=False, include_reasoning=False, no_prefilter=False,
        json=True, unsafe_raw=False,
    )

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
        # 1. 参数纠错提示：claude -> claude_code
        parser = hub.build_parser()
        err_buf = io.StringIO()
        with redirect_stderr(err_buf):
            with self.assertRaises(SystemExit) as ctx:
                parser.parse_args(["list", "claude"])
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("claude_code", err_buf.getvalue())
        self.assertIn("提示:", err_buf.getvalue())

        # 2. 业务异常引导
        self.assertIn("ahub list", hub._error_hint(ValueError("所有 agent 均无会话匹配 'xyz'")))
        self.assertIn("claude_code", hub._error_hint(ValueError("未知 agent: 'claude'（可选: ...）")))
        self.assertIn("--with-tools", hub._error_hint(ValueError("antigravity: ref 未命中: line=999")))
        self.assertIn("--include-reasoning", hub._error_hint(ValueError("pi: ref 命中的均为 thinking")))


if __name__ == "__main__":
    unittest.main()
