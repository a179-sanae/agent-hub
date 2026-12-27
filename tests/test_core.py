import io
import json
import os
import sqlite3
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from agent_hub import cli as hub
from agent_hub import sync_skill
from agent_hub.core import redact, registry, sqlgrep, zstd_util
from agent_hub.core.digest import (
    build_checkpoint_summary,
    build_digest,
    extract_file_refs,
)
from agent_hub.core.events import Event, SourceRef, is_compaction_event, ref_matches, ref_text
from agent_hub.core.registry import PKG_ROOT, REPO_ROOT, agent_dir, workspace_root
from agent_hub.core.resolve import dedupe_by_id, resolve_session, unique_prefixes
from agent_hub.core.session import SessionInfo


class FileExtractionTests(unittest.TestCase):
    def test_windows_paths_file_url_and_actions(self):
        events = [
            Event(
                "tool_call",
                tool="read",
                args=json.dumps(
                    {"path": r"F:\workspace\Agent Hub\tools\hub.py"},
                    ensure_ascii=False,
                ),
                ref=SourceRef(line=1),
            ),
            Event(
                "tool_call",
                tool="apply_patch",
                args=(
                    "*** Begin Patch\n"
                    "*** Update File: F:/workspace/agent-hub/core/digest.py\n"
                    "*** End Patch"
                ),
                ref=SourceRef(line=2),
            ),
            Event(
                "assistant",
                text="see file:///F:/workspace/agent-hub/README.md:42",
                ref=SourceRef(line=3),
            ),
            Event(
                "tool_call",
                tool="exec_command",
                args=json.dumps(
                    {"cmd": "Set-Content F:/workspace/demo/generated.txt value"}
                ),
                ref=SourceRef(line=4),
            ),
        ]
        refs = {ref.path: ref for ref in extract_file_refs(events)}
        self.assertEqual(refs["F:/workspace/Agent Hub/tools/hub.py"].action, "read")
        self.assertEqual(refs["F:/workspace/agent-hub/core/digest.py"].action, "edit")
        self.assertEqual(refs["F:/workspace/agent-hub/README.md"].action, "mention")
        self.assertEqual(refs["F:/workspace/demo/generated.txt"].action, "edit")

    def test_stronger_action_wins_without_tool_result_noise(self):
        path = "F:/workspace/project/app.py"
        events = [
            Event("assistant", text=f"mentioned {path}"),
            Event("tool_call", tool="read", args=json.dumps({"path": path})),
            Event("tool_call", tool="write", args=json.dumps({"path": path})),
            Event("tool_result", text="noise/other.py"),
        ]
        refs = extract_file_refs(events)
        self.assertEqual([(ref.path, ref.action) for ref in refs], [(path, "edit")])

    def test_shell_input_and_redirected_output_get_different_actions(self):
        refs = {
            ref.path: ref.action
            for ref in extract_file_refs(
                [
                    Event(
                        "tool_call",
                        tool="exec_command",
                        args=json.dumps(
                            {
                                "cmd": (
                                    "tool F:/workspace/input.json "
                                    "> F:/workspace/output.txt"
                                )
                            }
                        ),
                    )
                ]
            )
        }
        self.assertEqual(refs["F:/workspace/input.json"], "read")
        self.assertEqual(refs["F:/workspace/output.txt"], "edit")

    def test_path_regex_avoids_prefix_slice_arrow_edit_and_harness_noise(self):
        events = [
            Event(
                "tool_call",
                tool="run_command",
                args=json.dumps(
                    {
                        "cmd": (
                            "& 'C:\\Users\\alice\\miniconda3\\python.exe' "
                            "F:/workspace/demo/run.py && "
                            "ssh box \"python3 -c 'p = ~/.claude/projects; x = 2 >= 1; y = a -> b'\""
                        )
                    }
                ),
            ),
            Event(
                "tool_call",
                tool="read_file",
                args=json.dumps(
                    {
                        "path": "C:/Users/alice/.gemini/antigravity/brain/abc/.system_generated/steps/18/output.txt"
                    }
                ),
            ),
            Event(
                "assistant",
                text=(
                    "[12619f00-70fc-4109-914a-dcf6ea5374d0.jsonl]"
                    "(file:///C:/Users/alice/.claude/projects/demo/12619f00-70fc-4109-914a-dcf6ea5374d0.jsonl)"
                ),
            ),
        ]
        refs = {ref.path: ref.action for ref in extract_file_refs(events)}
        self.assertNotIn("~/.c", refs)
        self.assertNotIn("70fc-4109-914a-dcf6ea5374d0.jsonl", refs)
        self.assertNotIn("C:/Users/alice/miniconda3/python.exe", refs)
        self.assertFalse(any(".system_generated/steps/" in p for p in refs))
        self.assertEqual(refs["F:/workspace/demo/run.py"], "read")
        self.assertEqual(
            refs["C:/Users/alice/.claude/projects/demo/12619f00-70fc-4109-914a-dcf6ea5374d0.jsonl"],
            "mention",
        )




    def test_suffix_collapse_preserves_stronger_edit_action(self):
        events = [
            Event("assistant", text="reviewed F:/workspace/proj/app.py", ref=SourceRef(line=1)),
            Event(
                "tool_call",
                tool="write",
                args=json.dumps({"path": "app.py"}),
                ref=SourceRef(line=2),
            ),
        ]
        refs = extract_file_refs(events)
        self.assertEqual(len(refs), 1)
        self.assertEqual(refs[0].path, "F:/workspace/proj/app.py")
        self.assertEqual(refs[0].action, "edit")
        self.assertEqual(refs[0].confidence, "high")
        self.assertEqual(refs[0].source_ref, "line=2")

    def test_posix_paths_known_basenames_line_anchors_and_multi_occurrence_shell(self):
        events = [
            Event(
                "assistant",
                text=(
                    "see /etc/nginx/nginx.conf#L10-L20 and "
                    "file://localhost/F:/workspace/demo/Makefile#L5 and "
                    "Dockerfile and c:\\workspace\\demo\\app.py and C:/workspace/demo/app.py"
                ),
                ref=SourceRef(line=1),
            ),
            Event(
                "tool_call",
                tool="bash",
                args=json.dumps(
                    {
                        "cmd": (
                            "cat /tmp/a.txt && echo hi > /tmp/a.txt && "
                            "cat /tmp/in.txt | tee /tmp/out.log"
                        )
                    }
                ),
                ref=SourceRef(line=2),
            ),
        ]
        refs = {ref.path: ref for ref in extract_file_refs(events)}
        self.assertEqual(refs["/etc/nginx/nginx.conf"].action, "mention")
        self.assertEqual(refs["F:/workspace/demo/Makefile"].action, "mention")
        self.assertEqual(refs["Dockerfile"].action, "mention")
        self.assertEqual(
            [p for p in refs if p.casefold() == "c:/workspace/demo/app.py"],
            ["c:/workspace/demo/app.py"],
        )
        self.assertEqual(refs["/tmp/a.txt"].action, "edit")
        self.assertEqual(refs["/tmp/in.txt"].action, "read")
        self.assertEqual(refs["/tmp/out.log"].action, "edit")


class RedactTests(unittest.TestCase):
    def test_url_credentials_and_json_basic_auth_redacted(self):
        text = (
            "clone from https://user:secret@github.com/org/repo.git\n"
            '{"Authorization": "Basic dXNlcjpwYXNzd29yZA=="}\n'
            "keep user@example.com and https://example.com/x"
        )
        safe = redact.redact(text)
        self.assertNotIn("user:secret", safe)
        self.assertNotIn("dXNlcjpwYXNzd29yZA", safe)
        self.assertIn("███@", safe)
        self.assertIn("user@example.com", safe)

    def test_redact_before_truncation_keeps_pem_block_hidden(self):
        pem = (
            "-----BEGIN RSA PRIVATE KEY-----\n"
            + "A" * 2000
            + "\n-----END RSA PRIVATE KEY-----"
        )
        truncated_snippet = hub._snippet(pem, 200)
        self.assertNotIn("AAAA", truncated_snippet)
        self.assertIn("REDACTED", truncated_snippet)

        grep_snip = hub._grep_snippet(pem, "PRIVATE", 40, unsafe_raw=False)
        self.assertNotIn("AAAA", grep_snip)
        self.assertIn("REDACTED", grep_snip)

        digest = build_digest(
            source="pi",
            session_id="session-pem",
            title="pem",
            date="2026-12-01",
            events=[Event("assistant", pem, ref=SourceRef(line=1))],
        )
        self.assertNotIn("AAAA", digest)
        self.assertIn("REDACTED", digest)

    def test_redact_bypasses_modern_tokens_false_positives_and_linear_perf(self):
        samples = [
            'curl -H "Authorization: Basic dXNlcjpwYXNzd29yZA==" -H "Cookie: sid=topsecret999" https://api.test',
            r'{\"api_key\":\"super_secret_json_val\"}',
            'MY_SECRET_TOKEN="value with spaces inside"',
            "https://alice:p@ssw0rd@git.example.com/repo.git",
            "github_pat_11ABCDEF0123456789_abcdef0123456789",
            "gho_1234567890abcdefghijklmnop",
            "ASIAIOSFODNN7EXAMPLE",
            "xoxb-1234567890-abcdef123456",
            "sk_live_1234567890abcdef1234",
            "glpat-1234567890abcdefghij",
            "hf_1234567890abcdefghijklmnop",
            "npm_1234567890abcdefghijklmnop",
            "ya29.a0AfH6SMBx1234567890abcdef",
            "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV",
            "-----BEGIN PGP PRIVATE KEY BLOCK-----\nsecretpgpbody1234567890\n-----END PGP PRIVATE KEY BLOCK-----",
            "-----BEGIN OPENSSH PRIVATE KEY-----\n" + "B" * 64,
            "cli --password mypassvalue --token mytokenvalue",
            "curl -u admin:hunter2 https://example.com",
            "Authorization: AWS4-HMAC-SHA256 Credential=AKIA1234567890ABCDEF/2026/us-east-1/s3/aws4_request",
        ]
        for raw in samples:
            safe = redact.redact(raw)
            self.assertIn("███", safe, msg=f"failed to redact: {raw}")
            for leak in (
                "dXNlcjpwYXNzd29yZA",
                "topsecret999",
                "super_secret_json_val",
                "value with spaces inside",
                "p@ssw0rd",
                "11ABCDEF0123456789",
                "hunter2",
                "secretpgpbody1234567890",
                "BBBBBBBB",
                "mypassvalue",
                "mytokenvalue",
            ):
                self.assertNotIn(leak, safe)

        # False-positive regressions
        benign = (
            "pwd=/home/alice MAX_TOKENS=4096 PROMPT_TOKENS=120 COMPLETION_TOKENS=80 "
            "TOKEN_COUNT=200 https://example.com/search?email=alice@example.com "
            'url="https://example.com/x?token=sec12345" (https://example.com/y?sig=sig12345)'
        )
        safe_benign = redact.redact(benign)
        self.assertIn("pwd=/home/alice", safe_benign)
        self.assertIn("MAX_TOKENS=4096", safe_benign)
        self.assertIn("PROMPT_TOKENS=120", safe_benign)
        self.assertIn("COMPLETION_TOKENS=80", safe_benign)
        self.assertIn("TOKEN_COUNT=200", safe_benign)
        self.assertIn("?email=alice@example.com", safe_benign)
        self.assertIn('url="https://example.com/x?token=███"', safe_benign)
        self.assertIn("(https://example.com/y?sig=███)", safe_benign)

        # Linear-time ReDoS regression guard
        stress = (
            "-----BEGIN RSA PRIVATE KEY-----\n" * 400
            + ("A" * 5000 + " ") * 4
            + "VAR_" * 5000
            + "=plain"
        )
        t0 = time.perf_counter()
        redact.redact(stress)
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 0.5)

    def test_redact_counter_is_thread_local(self):
        results: list[int] = []

        def worker(count: int):
            redact.reset_counter()
            for _ in range(count):
                redact.redact("api_key=abcdefghijklmnop")
            results.append(redact.last_hits())

        threads = [
            threading.Thread(target=worker, args=(2,)),
            threading.Thread(target=worker, args=(5,)),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(sorted(results), [2, 5])

    def test_thinking_file_refs_excluded_by_default(self):
        events = [
            Event(
                "thinking",
                "see file:///F:/workspace/secret.py:12",
                ref=SourceRef(line=1),
            )
        ]
        self.assertEqual(extract_file_refs(events), [])
        refs = extract_file_refs(events, include_reasoning=True)
        self.assertEqual(len(refs), 1)
        self.assertEqual(refs[0].path, "F:/workspace/secret.py")
        self.assertEqual(refs[0].action, "mention")
        self.assertEqual(refs[0].confidence, "low")

    def test_failed_tool_call_downgraded_to_mention(self):
        events = [
            Event(
                "tool_call",
                tool="write",
                args='{"path": "F:/workspace/project/failed.py"}',
                ref=SourceRef(line=1),
                status="error",
            ),
            Event(
                "tool_call",
                tool="write",
                args='{"path": "F:/workspace/project/ok.py"}',
                ref=SourceRef(line=2),
            ),
        ]
        refs = {ref.path: ref for ref in extract_file_refs(events)}
        self.assertEqual(refs["F:/workspace/project/failed.py"].action, "mention")
        self.assertEqual(refs["F:/workspace/project/failed.py"].confidence, "low")
        self.assertEqual(refs["F:/workspace/project/ok.py"].action, "edit")


class FailedToolDigestTests(unittest.TestCase):
    def test_digest_marks_failed_tool_results(self):
        events = [
            Event("tool_result", "permission denied", ref=SourceRef(line=1), status="error"),
            Event("tool_result", "all good", ref=SourceRef(line=2)),
        ]
        digest = build_digest(
            source="opencode",
            session_id="session-12345678",
            title="t",
            date="2026-09-05",
            events=events,
        )
        self.assertIn("（line=1）[失败] permission denied", digest)
        self.assertIn("（line=2）all good", digest)

    def test_compact_digest_folds_success_tools_keeps_failures_and_full_conclusion(self):
        long_reply = "A" * 2500 + "TAIL_MARKER"
        events = [
            Event("user", "goal", ref=SourceRef(line=1)),
            Event("tool_call", tool="read_file", args='{"path":"F:/a.py"}', ref=SourceRef(line=2)),
            Event("tool_result", "verbose ok output", ref=SourceRef(line=3)),
            Event("tool_result", "boom failure", ref=SourceRef(line=4), status="error"),
            Event("assistant", long_reply, ref=SourceRef(line=5)),
        ]
        digest = build_digest(
            source="antigravity",
            session_id="ca3a53e1-0ce3-4b26-b3a4-0f97fabfb637",
            title="t",
            date="2026-11-24",
            events=events,
            compact=True,
        )
        self.assertIn("# digest · antigravity · ca3a53e1", digest)
        self.assertIn("TAIL_MARKER", digest)
        self.assertIn("共 1 次调用：read_file×1", digest)
        self.assertIn("boom failure", digest)
        self.assertNotIn("verbose ok output", digest)
class DigestTests(unittest.TestCase):
    def test_default_redaction_summary_and_final_message(self):
        events = [
            Event("meta", "CHECKPOINT 关键摘要", ref=SourceRef(line=1)),
            Event("thinking", "private chain", ref=SourceRef(line=2)),
            Event("assistant", "early", ref=SourceRef(line=3)),
        ]
        events.extend(
            Event("assistant", f"middle-{index}", ref=SourceRef(line=index + 4))
            for index in range(50)
        )
        events.extend(
            [
                Event(
                    "tool_result",
                    "Authorization: Bearer abcdefghijklmnop",
                    ref=SourceRef(line=60),
                ),
                Event("assistant", "FINAL RESULT", ref=SourceRef(line=61)),
            ]
        )
        digest = build_digest(
            source="pi",
            session_id="session-12345678",
            title="title: # safe",
            date="2026-09-05",
            events=events,
        )
        self.assertIn("CHECKPOINT 关键摘要", digest)
        self.assertIn("FINAL RESULT", digest)
        self.assertNotIn("private chain", digest)
        self.assertNotIn("abcdefghijklmnop", digest)
        self.assertIn("Authorization: ███", digest)
        self.assertIn('title: "title: # safe"', digest)

    def test_full_is_untruncated_but_reasoning_is_separate_opt_in(self):
        events = [
            Event("assistant", f"answer-{index}", ref=SourceRef(line=index + 1))
            for index in range(90)
        ]
        events.append(Event("thinking", "reasoning-visible-only-by-opt-in"))
        digest = build_digest(
            source="pi",
            session_id="session-12345678",
            title="title",
            date="2026-09-05",
            events=events,
            full=True,
        )
        self.assertIn("answer-89", digest)
        self.assertNotIn("reasoning-visible-only-by-opt-in", digest)
        with_reasoning = build_digest(
            source="pi",
            session_id="session-12345678",
            title="title",
            date="2026-09-05",
            events=events,
            full=True,
            include_reasoning=True,
        )
        self.assertIn("reasoning-visible-only-by-opt-in", with_reasoning)

    def test_unsafe_raw_is_explicit(self):
        events = [
            Event(
                "assistant",
                '{"cookie": "abcdefghijklmnop"} '
                "api_key=abcdefghijklmnop session_id=01a06eed-dba9\n"
                "Authorization: Basic dXNlcjpwYXNzd29yZA==\n"
                "AWS_SECRET_ACCESS_KEY=abcdefghijklmnop",
            )
        ]
        safe = build_digest(
            source="pi",
            session_id="session-12345678",
            title="title",
            date="2026-09-05",
            events=events,
        )
        raw = build_digest(
            source="pi",
            session_id="session-12345678",
            title="title",
            date="2026-09-05",
            events=events,
            unsafe_raw=True,
        )
        self.assertNotIn("abcdefghijklmnop", safe)
        self.assertIn("abcdefghijklmnop", raw)
        self.assertIn("session_id=01a06eed-dba9", safe)
        self.assertNotIn("dXNlcjpwYXNzd29yZA", safe)


class ReferenceAndResolveTests(unittest.TestCase):
    def test_source_ref_partial_matching(self):
        ref = SourceRef(line=42, event_id="abcdef123456")
        self.assertEqual(ref_text(ref), "line=42 id=abcdef123456")
        self.assertTrue(ref_matches(ref, "line=42"))
        self.assertTrue(ref_matches(ref, "id=abcdef123456"))
        self.assertFalse(ref_matches(ref, "line=41"))

    def test_prefix_and_tail_resolution(self):
        sessions = [
            SessionInfo("abcdefgh-11111111", Path("a")),
            SessionInfo("abcdefgh-22222222", Path("b")),
            SessionInfo("prefix-legacyfrag-suffix", Path("c")),
        ]
        self.assertEqual(unique_prefixes([s.session_id for s in sessions]), [
            "abcdefgh-1",
            "abcdefgh-2",
            "prefix-l",
        ])
        self.assertIs(
            resolve_session(sessions, "test", "22222222"),
            sessions[1],
        )
        self.assertIs(
            resolve_session(sessions, "test", "legacyfrag"),
            sessions[2],
        )

    def test_resolve_same_id_resume_files_pick_newest(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            session_id = "01a07481-15cc-7ac1-841f-9117d8b428c7"
            older = root / "older.jsonl"
            newer = root / "newer.jsonl"
            older.write_text("{}", encoding="utf-8")
            newer.write_text("{}", encoding="utf-8")
            os.utime(older, (1_000, 1_000))
            os.utime(newer, (2_000, 2_000))
            sessions = [SessionInfo(session_id, older), SessionInfo(session_id, newer)]
            self.assertIs(resolve_session(sessions, "codex", session_id), sessions[1])
            # 尾部（digest 文件名）与唯一片段回退同样合并同 ID 文件
            self.assertIs(resolve_session(sessions, "codex", session_id[-8:]), sessions[1])
            self.assertIs(resolve_session(sessions, "codex", "15cc-7ac1"), sessions[1])

    def test_resolve_ambiguity_lists_distinct_copyable_prefixes(self):
        sessions = [
            SessionInfo("aaaa1111-0000-0000-0000-000000000000", Path("a")),
            SessionInfo("aaaa2222-0000-0000-0000-000000000000", Path("b")),
        ]
        with self.assertRaises(ValueError) as caught:
            resolve_session(sessions, "codex", "aaaa")
        message = str(caught.exception)
        self.assertIn("命中 2 个会话", message)
        self.assertIn("aaaa1111", message)
        self.assertIn("aaaa2222", message)

    def test_dedupe_by_id_keeps_newest_and_reports_merged_count(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            older = root / "older.jsonl"
            newer = root / "newer.jsonl"
            older.write_text("{}", encoding="utf-8")
            newer.write_text("{}", encoding="utf-8")
            os.utime(older, (1_000, 1_000))
            os.utime(newer, (2_000, 2_000))
            session_id = "sid-00000000"
            sessions = [
                SessionInfo(session_id, older),
                SessionInfo("other-00000000", root / "mid.jsonl"),
                SessionInfo(session_id, newer),
            ]
            merged, duplicates = dedupe_by_id(sessions)
            self.assertEqual(duplicates, 1)
            self.assertEqual(
                [session.session_id for session in merged],
                [session_id, "other-00000000"],
            )
            self.assertIs(merged[0], sessions[2])


    def test_exact_match_wins_over_longer_prefix_collision(self):
        sessions = [
            SessionInfo("abc12345", Path("a")),
            SessionInfo("abc12345-extra", Path("b")),
        ]
        self.assertIs(resolve_session(sessions, "pi", "abc12345"), sessions[0])

    def test_dedupe_by_id_prefers_active_and_newer_updated_at(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            active = root / "sessions" / "a.jsonl"
            archived = root / "archived_sessions" / "a.jsonl"
            active.parent.mkdir()
            archived.parent.mkdir()
            active.write_text("{}", encoding="utf-8")
            archived.write_text("{}", encoding="utf-8")
            # Archived file has newer mtime, but active should still win
            os.utime(active, (1_000, 1_000))
            os.utime(archived, (2_000, 2_000))
            s_active = SessionInfo("sid-1", active, updated_at="2026-09-05T10:00:00Z")
            s_arch = SessionInfo("sid-1", archived, updated_at="2026-09-05T10:00:00Z")
            merged, dup = dedupe_by_id([s_arch, s_active])
            self.assertEqual(dup, 1)
            self.assertIs(merged[0], s_active)


class SqlGrepAndZstdTests(unittest.TestCase):
    def test_open_sqlite_ro_handles_hash_percent_wal_and_missing_safely(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            # 1. Path with '#' and '%20' must not create ghost files or fail
            tricky_dir = root / "proj#1" / "dir%20a"
            tricky_dir.mkdir(parents=True)
            db = tricky_dir / "test.db"
            con = sqlite3.connect(db)
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("CREATE TABLE t (id TEXT, body TEXT)")
            con.execute("INSERT INTO t VALUES ('s1', 'hello world')")
            con.commit()
            con.close()

            # Cleanly closed WAL DB should have no -wal/-shm side effects when opened RO
            self.assertFalse(Path(f"{db}-wal").exists())
            self.assertFalse(Path(f"{db}-shm").exists())
            ro = sqlgrep.open_sqlite_ro(db)
            try:
                rows = ro.execute("SELECT id FROM t").fetchall()
                self.assertEqual(rows, [("s1",)])
            finally:
                ro.close()
            self.assertFalse((root / "proj").exists())
            self.assertFalse(Path(f"{db}-wal").exists())
            self.assertFalse(Path(f"{db}-shm").exists())

            # 2. Live WAL DB (writer open) remains readable without write side effects
            writer = sqlite3.connect(db)
            writer.execute("INSERT INTO t VALUES ('s2', 'live wal row')")
            writer.commit()
            try:
                ro2 = sqlgrep.open_sqlite_ro(db)
                try:
                    ids = {r[0] for r in ro2.execute("SELECT id FROM t").fetchall()}
                    self.assertEqual(ids, {"s1", "s2"})
                    with self.assertRaises(sqlite3.OperationalError):
                        ro2.execute("INSERT INTO t VALUES ('s3', 'nope')")
                finally:
                    ro2.close()
            finally:
                writer.close()

            # 3. Missing DB raises OperationalError without creating file
            missing = tricky_dir / "missing.db"
            with self.assertRaises(sqlite3.OperationalError):
                sqlgrep.open_sqlite_ro(missing)
            self.assertFalse(missing.exists())

            # 4. Empty needles/sources return empty set; corrupt DB returns None
            self.assertEqual(sqlgrep.candidate_ids(db, [("id", "t", ("body",))], []), set())
            self.assertEqual(sqlgrep.candidate_ids(db, [], ["hello"]), set())
            corrupt = root / "corrupt.db"
            corrupt.write_bytes(b"not-a-sqlite-database")
            self.assertIsNone(sqlgrep.candidate_ids(corrupt, [("id", "t", ("body",))], ["hello"]))

    def test_zstd_chunk_overlap_multiframe_truncated_and_missing_fallback(self):
        if not zstd_util.has_zstd():
            self.skipTest("需要 zstandard 或 Python 3.14 compression.zstd")

        def _compress(payload: bytes) -> bytes:
            if zstd_util._zstandard is not None:
                return zstd_util._zstandard.ZstdCompressor().compress(payload)
            return zstd_util._stdlib_zstd.compress(payload)

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            # Chunk boundary overlap test (needle spans chunk_size=32 boundary)
            p_overlap = root / "overlap.jsonl.zst"
            p_overlap.write_bytes(_compress(b"x" * 28 + b"BOUNDARY_HIT" + b"y" * 20))
            self.assertTrue(
                zstd_util.grep_zstd_chunks(p_overlap, [b"boundary_hit"], chunk_size=32)
            )
            self.assertFalse(
                zstd_util.grep_zstd_chunks(p_overlap, [b"missing_token"], chunk_size=32)
            )

            # Multi-frame zstd stream
            p_multi = root / "multi.jsonl.zst"
            p_multi.write_bytes(_compress(b"frame_one\n") + _compress(b"frame_two\n"))
            self.assertEqual(zstd_util.read_zstd_bytes(p_multi), b"frame_one\nframe_two\n")
            self.assertTrue(zstd_util.grep_zstd_chunks(p_multi, [b"frame_two"]))

            # Truncated zstd frame must raise EOFError (included in ZSTD_ERRORS)
            full_frame = _compress(b"A" * 4096 + b"\n" + b"B" * 4096)
            p_trunc = root / "trunc.jsonl.zst"
            p_trunc.write_bytes(full_frame[:-4])
            with self.assertRaises(EOFError):
                zstd_util.read_zstd_bytes(p_trunc)
            with self.assertRaises(EOFError):
                zstd_util.grep_zstd_chunks(p_trunc, [b"never_found"])
            with self.assertRaises(EOFError), zstd_util.open_text_maybe_zstd(p_trunc) as fh:
                fh.read()
            self.assertTrue(issubclass(EOFError, zstd_util.ZSTD_ERRORS))

            # Missing zstandard backend gives double-quoted install hint
            with patch.object(zstd_util, "_zstandard", None), patch.object(
                zstd_util, "_stdlib_zstd", None
            ):
                self.assertFalse(zstd_util.has_zstd())
                with self.assertRaises(RuntimeError) as ctx:
                    zstd_util.read_zstd_bytes(p_overlap)
                self.assertIn('"agent-hub[zstd]"', str(ctx.exception))


class RegistryAndPackagingTests(unittest.TestCase):
    def test_agent_dir_env_override_and_platform_dirs(self):
        with patch.dict(os.environ, {"AGENT_HUB_CODEX_DIR": "~/custom-codex"}, clear=False):
            self.assertEqual(agent_dir("codex"), Path("~/custom-codex").expanduser())

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("AGENT_HUB_ALMA_DIR", None)
            with patch.object(registry, "_platform_key", return_value="darwin"):
                self.assertEqual(
                    agent_dir("alma"),
                    Path("~/Library/Application Support/alma").expanduser(),
                )
            with patch.object(registry, "_platform_key", return_value="linux"):
                self.assertEqual(agent_dir("alma"), Path("~/.config/alma").expanduser())

    def test_workspace_root_env_override(self):
        with patch.dict(os.environ, {"AGENT_HUB_HOME": "~/my-ahub-home"}, clear=False):
            self.assertEqual(workspace_root(), Path("~/my-ahub-home").expanduser())

    def test_packaged_skill_matches_root_skill(self):
        root_skill = REPO_ROOT / "SKILL.md"
        pkg_skill = PKG_ROOT / "data" / "SKILL.md"
        self.assertTrue(root_skill.is_file())
        self.assertTrue(pkg_skill.is_file())
        self.assertEqual(root_skill.read_bytes(), pkg_skill.read_bytes())

    def test_pyproject_metadata_parses_with_setuptools(self):
        try:
            from setuptools.config.pyprojecttoml import read_configuration
        except ImportError:
            self.skipTest("需要 setuptools")
        cfg = read_configuration(REPO_ROOT / "pyproject.toml")
        self.assertEqual(cfg["project"]["name"], "agent-hub")
        self.assertEqual(cfg["project"]["license"], {"file": "LICENSE"})

    def test_sync_skill_install_tilde_dynamic_env_and_guards(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp)
            dest = root / "skills" / "agent-hub" / "SKILL.md"
            # Missing destination returns 1
            with patch.dict(os.environ, {"AGENT_HUB_SKILL_PATH": str(dest)}, clear=False):
                self.assertEqual(sync_skill.main([]), 1)
                # --install copies byte-identically and subsequent check returns 0
                self.assertEqual(sync_skill.main(["--install"]), 0)
                self.assertEqual(sync_skill.main([]), 0)
                self.assertEqual(dest.read_bytes(), (REPO_ROOT / "SKILL.md").read_bytes())

            # Directory target is refused cleanly
            dir_target = root / "as_dir"
            dir_target.mkdir()
            self.assertEqual(
                sync_skill.main(["--install", "--destination", str(dir_target)]),
                1,
            )

            # Tilde expansion on --destination
            fake_home = root / "fakehome"
            fake_home.mkdir()
            with patch.dict(
                os.environ,
                {"HOME": str(fake_home), "USERPROFILE": str(fake_home)},
                clear=False,
            ):
                rc = sync_skill.main(["--install", "--destination", "~/custom/SKILL.md"])
                self.assertEqual(rc, 0)
                self.assertTrue((fake_home / "custom" / "SKILL.md").is_file())

            # Symlink pointing elsewhere is refused (when OS allows creating symlinks)
            other = root / "other.md"
            other.write_text("other", encoding="utf-8")
            link = root / "link_skill.md"
            try:
                link.symlink_to(other)
            except (OSError, NotImplementedError):
                pass
            else:
                self.assertEqual(
                    sync_skill.main(["--install", "--destination", str(link)]),
                    1,
                )
                self.assertTrue(link.is_symlink())


class CheckpointSummaryTests(unittest.TestCase):
    def test_latest_all_tail_redaction_and_empty_notices(self):
        long_latest = "LATEST-BODY-" + ("Z" * 1800) + " api_key=abcdefghijklmnop"
        events = [
            Event("user", "old user request", ref=SourceRef(line=1)),
            Event(
                "tool_call",
                tool="write",
                args=json.dumps({"path": "F:/workspace/old_file.py"}),
                ref=SourceRef(line=2),
            ),
            Event(
                "meta",
                "CHECKPOINT 截断摘要：\nOLD-SUMMARY-1",
                ref=SourceRef(line=10, step="9"),
                ts="2026-12-27T10:00:00Z",
                subtype="compaction",
            ),
            Event(
                "meta",
                "CHECKPOINT 截断摘要：\n" + long_latest,
                ref=SourceRef(line=20, step="19"),
                ts="2026-12-27T11:00:00Z",
                subtype="compaction",
            ),
            Event("user", "follow-up question after compact", ref=SourceRef(line=21)),
            Event(
                "tool_call",
                tool="edit",
                args=json.dumps({"path": "F:/workspace/new_tail.py"}),
                ref=SourceRef(line=22),
            ),
            Event("assistant", "follow-up answer done", ref=SourceRef(line=23)),
        ]
        self.assertTrue(is_compaction_event(events[2]))
        self.assertFalse(is_compaction_event(events[0]))

        # 1. Default: latest only, untruncated, redacted, hints about tail
        text, has_cp = build_checkpoint_summary(
            source="antigravity",
            session_id="67d30d15-643e-4b60-85f2-88be1035b9a9",
            title="demo",
            date="2026-12-27",
            events=events,
        )
        self.assertTrue(has_cp)
        self.assertIn("Z" * 1800, text)
        self.assertNotIn("OLD-SUMMARY-1", text)
        self.assertNotIn("abcdefghijklmnop", text)
        self.assertIn("line=20 step=19", text)
        self.assertIn("checkpoints_total: 2", text)
        self.assertIn("tail_user_turns: 1", text)
        self.assertIn("--with-tail", text)
        self.assertNotIn("old_file.py", text)

        # 2. --all-checkpoints includes both summaries in chronological order
        all_text, has_all = build_checkpoint_summary(
            source="antigravity",
            session_id="67d30d15-643e-4b60-85f2-88be1035b9a9",
            title="demo",
            date="2026-12-27",
            events=events,
            all_checkpoints=True,
        )
        self.assertTrue(has_all)
        self.assertIn("OLD-SUMMARY-1", all_text)
        self.assertIn("LATEST-BODY-", all_text)
        self.assertLess(all_text.index("OLD-SUMMARY-1"), all_text.index("LATEST-BODY-"))

        # 3. --with-tail includes ONLY post-checkpoint dialogue and files
        tail_text, _ = build_checkpoint_summary(
            source="antigravity",
            session_id="67d30d15-643e-4b60-85f2-88be1035b9a9",
            title="demo",
            date="2026-12-27",
            events=events,
            with_tail=True,
        )
        self.assertIn("follow-up question after compact", tail_text)
        self.assertIn("follow-up answer done", tail_text)
        self.assertIn("F:/workspace/new_tail.py", tail_text)
        self.assertNotIn("old user request", tail_text)
        self.assertNotIn("old_file.py", tail_text)

        # 4. Regular compact digest keeps newest 2 highlights and points to --checkpoint
        multi = [
            Event("meta", f"压缩摘要：\nsummary-{i}", ref=SourceRef(line=i), subtype="compaction")
            for i in range(1, 5)
        ]
        compact_digest = build_digest(
            source="pi",
            session_id="session-12345678",
            title="t",
            date="2026-12-27",
            events=multi,
            compact=True,
        )
        self.assertNotIn("summary-1", compact_digest)
        self.assertIn("summary-3", compact_digest)
        self.assertIn("summary-4", compact_digest)
        self.assertIn("--checkpoint", compact_digest)

        # 5. Sessions without readable checkpoints return clear notice (never full log dump)
        no_cp_text, has_no_cp = build_checkpoint_summary(
            source="pi",
            session_id="sid-12345678",
            title="t",
            date="2026-12-27",
            events=[Event("user", "secret raw body should not dump", ref=SourceRef(line=1))],
        )
        self.assertFalse(has_no_cp)
        self.assertIn("无 compact/checkpoint 压缩摘要记录", no_cp_text)
        self.assertNotIn("secret raw body should not dump", no_cp_text)
        self.assertIn("ahub show pi sid-1234", no_cp_text)

        enc_text, has_enc = build_checkpoint_summary(
            source="codex",
            session_id="01a2702f-0000",
            title="t",
            date="2026-12-27",
            events=[
                Event(
                    "meta",
                    "encrypted",
                    ref=SourceRef(line=5),
                    subtype="compaction_encrypted",
                )
            ],
        )
        self.assertFalse(has_enc)
        self.assertIn("加密压缩内容", enc_text)


if __name__ == "__main__":
    unittest.main()
