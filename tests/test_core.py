import json
import os
import tempfile
import unittest
from pathlib import Path

from agent_hub.core import redact
from agent_hub.core.digest import build_digest, extract_file_refs
from agent_hub.core.events import Event, SourceRef, ref_matches, ref_text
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
        truncated = redact.redact(pem)[:400]
        self.assertNotIn("AAAA", truncated)
        self.assertIn("REDACTED", truncated)

    def test_thinking_file_refs_excluded_by_default(self):
        events = [
            Event(
                "thinking",
                "see file:///F:/workspace/secret.py:12",
                ref=SourceRef(line=1),
            )
        ]
        self.assertEqual(extract_file_refs(events), [])
        self.assertTrue(extract_file_refs(events, include_reasoning=True))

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


class RegistryAndPackagingTests(unittest.TestCase):
    def test_agent_dir_env_override_and_platform_dirs(self):
        from unittest.mock import patch
        from agent_hub.core import registry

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
        from unittest.mock import patch

        with patch.dict(os.environ, {"AGENT_HUB_HOME": "~/my-ahub-home"}, clear=False):
            self.assertEqual(workspace_root(), Path("~/my-ahub-home").expanduser())

    def test_packaged_skill_matches_root_skill(self):
        root_skill = REPO_ROOT / "SKILL.md"
        pkg_skill = PKG_ROOT / "data" / "SKILL.md"
        self.assertTrue(root_skill.is_file())
        self.assertTrue(pkg_skill.is_file())
        self.assertEqual(root_skill.read_bytes(), pkg_skill.read_bytes())


if __name__ == "__main__":
    unittest.main()
