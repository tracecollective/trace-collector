#!/usr/bin/env python3
"""Unit tests for slice_atif.py covering streaming prepared ATIF and Harbor ATIF v2.0."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import slice_atif  # noqa: E402


class TestSliceAtif(unittest.TestCase):
    def test_streaming_prepared_atif_summary_and_outline(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "streaming.atif.jsonl"
            lines = [
                {
                    "type": "meta",
                    "meta": {"schema_version": "ATIF-v2.0", "document_type": "trajectories"},
                },
                {
                    "type": "trajectory",
                    "trajectory_id": "traj-0001",
                    "trajectory": {"agent": {"name": "codex"}, "step_count": 2},
                },
                {
                    "type": "step",
                    "trajectory_id": "traj-0001",
                    "step": {
                        "step_id": 1,
                        "source": "user",
                        "content": [{"type": "text", "text": "Fix the test"}],
                    },
                },
                {
                    "type": "step",
                    "trajectory_id": "traj-0001",
                    "step": {
                        "step_id": 2,
                        "source": "agent",
                        "actions": [
                            {
                                "action_id": "call-1",
                                "type": "tool_call",
                                "name": "Bash",
                                "errored": True,
                                "arguments": {"command": "pytest"},
                                "output": [{"type": "text", "text": "1 failed"}],
                            }
                        ],
                        "stop_reason": "tools",
                    },
                },
            ]
            path.write_text(
                "\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8"
            )

            summary = slice_atif.summarize_files([path], top_tools=10)
            self.assertEqual(summary["trajectory_count"], 1)
            self.assertEqual(summary["trajectories"][0]["trajectory_id"], "traj-0001")
            self.assertEqual(summary["trajectories"][0]["step_count"], 2)
            self.assertEqual(summary["trajectories"][0]["errored_actions"], 1)

            outline = slice_atif.build_outline(
                path,
                errors_only=True,
                skip_empty=False,
                step_from=None,
                step_to=None,
                max_chars=280,
                max_steps=60,
            )
            self.assertEqual(outline["trajectory_id"], "traj-0001")
            self.assertEqual(outline["shown_steps"], 2)
            self.assertEqual(outline["steps"][1]["actions"][0]["name"], "Bash")
            self.assertIs(outline["steps"][1]["actions"][0]["errored"], True)

    def test_harbor_atif_v2_summary_and_outline(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "harbor.atif.jsonl"
            row = {
                "schema_version": "ATIF-v2.0",
                "session_id": "demo__harbor_1",
                "agent": {"name": "demo-agent"},
                "steps": [
                    {
                        "step_id": 1,
                        "source": "user",
                        "message": "Check build failure",
                    },
                    {
                        "step_id": 2,
                        "source": "agent",
                        "message": "Running cargo test",
                        "tool_calls": [
                            {
                                "tool_call_id": "tc-1",
                                "function_name": "bash",
                                "arguments": {"command": "cat missing.rs", "exit_code": 1},
                            }
                        ],
                        "observation": {
                            "results": [
                                {
                                    "source_call_id": "tc-1",
                                    "content": "cat: missing.rs: No such file or directory",
                                }
                            ]
                        },
                    },
                    {
                        "step_id": 3,
                        "source": "agent",
                        "tool_calls": [
                            {
                                "tool_call_id": "tc-2",
                                "function_name": "bash",
                                "arguments": {"command": "sed -n '1,10p' src/lib.rs", "exit_code": 0},
                            }
                        ],
                        "observation": {
                            "results": [
                                {"source_call_id": "tc-2", "content": "pub fn ok() {}"}
                            ]
                        },
                    },
                ],
            }
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")

            summary = slice_atif.summarize_files([path], top_tools=10)
            self.assertEqual(summary["trajectory_count"], 1)
            tr = summary["trajectories"][0]
            self.assertEqual(tr["trajectory_id"], "demo__harbor_1")
            self.assertEqual(tr["agent"], "demo-agent")
            self.assertEqual(tr["step_count"], 3)
            self.assertEqual(tr["total_actions"], 2)
            self.assertEqual(tr["actions_with_status"], 2)
            self.assertEqual(tr["errored_actions"], 1)
            self.assertEqual(tr["error_step_ids"], [2])
            self.assertEqual(summary["tool_leaderboard"][0]["tool"], "bash")
            self.assertEqual(summary["tool_leaderboard"][0]["errors"], 1)

            outline = slice_atif.build_outline(
                path,
                errors_only=True,
                skip_empty=True,
                step_from=None,
                step_to=None,
                max_chars=280,
                max_steps=60,
            )
            self.assertEqual(outline["trajectory_id"], "demo__harbor_1")
            self.assertEqual(outline["total_steps"], 3)
            self.assertEqual(outline["shown_steps"], 2)  # user step 1 + error step 2
            self.assertEqual(outline["steps"][0]["text_preview"], "Check build failure")
            self.assertEqual(outline["steps"][1]["actions"][0]["name"], "bash")
            self.assertIs(outline["steps"][1]["actions"][0]["errored"], True)
            self.assertIn(
                "No such file or directory",
                outline["steps"][1]["actions"][0]["output_preview"],
            )

    def test_harbor_multi_trajectory_jsonl_summary(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "multi.atif.jsonl"
            rows = [
                {
                    "schema_version": "ATIF-v2.0",
                    "session_id": "demo__a",
                    "steps": [
                        {
                            "step_id": 1,
                            "tool_calls": [
                                {"function_name": "rg", "arguments": {"command": "rg foo", "exit_code": 0}}
                            ],
                            "observation": {"results": [{"content": "src/a.rs:1:foo"}]},
                        }
                    ],
                },
                {
                    "schema_version": "ATIF-v2.0",
                    "session_id": "demo__b",
                    "steps": [
                        {
                            "step_id": 1,
                            "tool_calls": [
                                {"function_name": "rg", "arguments": {"command": "rg bar", "exit_code": 2}}
                            ],
                            "observation": {"results": [{"content": "rg: error"}]},
                        }
                    ],
                },
            ]
            path.write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
            )
            summary = slice_atif.summarize_files([path], top_tools=10)
            self.assertEqual(summary["trajectory_count"], 2)
            self.assertEqual(
                [t["trajectory_id"] for t in summary["trajectories"]],
                ["demo__a", "demo__b"],
            )
            self.assertEqual(summary["tool_leaderboard"][0]["calls"], 2)
            self.assertEqual(summary["tool_leaderboard"][0]["errors"], 1)


if __name__ == "__main__":
    unittest.main()
