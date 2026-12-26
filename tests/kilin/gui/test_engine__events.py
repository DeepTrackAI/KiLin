"""Characterize the events that the engine sends to the page.

The tests sample real lightweight event producers. No model is loaded, and
neither the Qt window nor the page is started.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

from kilin._model_completion import GenerationCancelled
from kilin.gui import engine
from kilin.project import default_project_profile
from kilin.repository_reason_codes import SELECTION_REASON_CODES


class TestGUIProtocolEvents(unittest.TestCase):
    """Check the payloads of lightweight real events."""

    def test_settings_without_a_project_are_those_of_the_core(self) -> None:
        """How to answer, and the codes of files that are left out."""

        events: list[dict[str, object]] = []
        worker = engine.ChatEngine.__new__(engine.ChatEngine)
        worker._send = lambda event, **data: events.append(
            {"event": event, **data}
        )
        worker._report_error = MagicMock()
        with (
            patch.object(engine, "downloaded_models", return_value=[]),
            patch.object(engine, "installed_backends", return_value=[]),
            patch.object(engine, "choose_backend", return_value="mlx"),
        ):
            worker.settings("code", "")

        worker._report_error.assert_not_called()
        (event,) = json.loads(json.dumps(events))
        self.assertEqual(event["event"], "settings")
        self.assertEqual(event["selection_reason_codes"],
                         dict(SELECTION_REASON_CODES))
        core = default_project_profile("code")
        for name in ("thinking", "temperature", "max_new_tokens"):
            self.assertEqual(event["profile"][name], getattr(core, name))

    def test_settings_without_a_usable_project_type(self) -> None:
        """Say why no project can be created, and offer the other types."""

        with TemporaryDirectory() as temporary:
            events: list[dict[str, object]] = []
            worker = engine.ChatEngine(Path(temporary), events.append)
            self.addCleanup(worker.close)
            worker.settings("gone", "")
            with patch.object(engine, "load_project_types", return_value={}):
                worker.settings("", "")
        unknown, none = events
        for event in events:
            self.assertEqual(event["event"], "settings")
            self.assertIsNone(event["profile"])
        self.assertIn("'gone'", unknown["project_type_error"])
        self.assertIn(
            "writing", [item["type_id"] for item in unknown["project_types"]])
        self.assertEqual(none["project_types"], [])
        self.assertIn("No project types are available",
                      none["project_type_error"])

    def test_source_preview_and_error_payloads(self) -> None:
        """Keep preview roots, selectable files, and skipped reasons stable."""

        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            small = root / "small.py"
            large = root / "large.py"
            small.write_text("x = 1\n", encoding="utf-8", newline="\n")
            large.write_text(
                "x = '" + "a" * 200 + "'\n",
                encoding="utf-8", newline="\n",
            )
            events: list[dict[str, object]] = []
            worker = engine.ChatEngine(root, events.append)
            try:
                worker.preview([str(small), str(large)], [], 40)
                worker.preview([str(root / "missing")], [], 40)
            finally:
                worker.close()
        self.assertEqual(events[0], {
            "event": "preview",
            "roots": [
                {"path": str(small), "files": ["small.py"],
                 "skipped": []},
                {"path": str(large), "files": [], "skipped": [{
                    "path": "large.py",
                    "reason": "larger than the file-size limit",
                    "reason_code": "file_too_large",
                    "size_bytes": len("x = '" + "a" * 200 + "'\n"),
                }]},
            ],
        })
        self.assertEqual(events[1]["event"], "error")
        self.assertIn("Could not inspect", events[1]["message"])

    def test_directory_preview_forwards_repository_reason_codes(self) -> None:
        """Forward core selection codes without classifying display text."""

        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            sources = root / "sources"
            sources.mkdir()
            (sources / "ordinary.py").write_text(
                "x = 1\n", encoding="utf-8"
            )
            (sources / "oversized.py").write_text(
                "x = " + "a" * 100, encoding="utf-8"
            )
            (sources / "empty.py").touch()
            # A type outside the project's list cannot be ticked.
            (sources / "settings.json").write_text("{}", encoding="utf-8")
            (sources / ".env").write_text(
                "FAKE_SECRET=not-real", encoding="utf-8"
            )
            (sources / "weight.safetensors").write_text(
                "not a model", encoding="utf-8"
            )
            events: list[dict[str, object]] = []
            worker = engine.ChatEngine(root, events.append)
            try:
                worker.preview([str(sources)], [".py"], 40)
            finally:
                worker.close()

        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["event"], "preview")
        preview = events[0]["roots"][0]
        self.assertEqual(preview["files"], ["ordinary.py"])
        skipped = {row["path"]: row for row in preview["skipped"]}
        self.assertEqual(
            {path: row["reason_code"] for path, row in skipped.items()},
            {
                ".env": "protected_file",
                "empty.py": "empty_file",
                "oversized.py": "file_too_large",
                "settings.json": "file_type_not_selected",
                "weight.safetensors": "blocked_file_type",
            },
        )
        self.assertEqual(
            skipped["oversized.py"]["reason"],
            "larger than the file-size limit",
        )

    def test_direct_empty_file_reports_structured_reason(self) -> None:
        """Give directly chosen empty files a stable skip code."""

        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            empty = root / "empty.py"
            empty.touch()
            events: list[dict[str, object]] = []
            worker = engine.ChatEngine(root, events.append)
            try:
                worker.preview([str(empty)], [], 40)
            finally:
                worker.close()

        self.assertEqual(events[0]["roots"][0]["skipped"], [{
            "path": "empty.py",
            "reason": "empty file",
            "reason_code": "empty_file",
            "size_bytes": 0,
        }])

    def test_pending_tool_plan_rejects_unrelated_commands(self) -> None:
        """Consume unrelated commands during an interactive tool wait."""

        with TemporaryDirectory() as temporary:
            commands = iter([
                {"action": "readiness"},
                {"action": "plan_choice", "choice": "quick"},
            ])
            events: list[dict[str, object]] = []
            worker = engine.ChatEngine(
                Path(temporary), events.append,
                read_command=lambda: next(commands),
            )
            try:
                result = worker._confirm_plan(None)
            finally:
                worker.close()
        self.assertEqual(result, "quick")
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["event"], "error")
        self.assertIn("Continue, Quick, or Cancel", events[0]["message"])
        self.assertIs(events[0]["pending_choice"], True)

    def test_pending_tool_plan_is_cancelled_without_a_valid_choice(self):
        """An unknown choice, or the end of the input, starts no tool."""

        with TemporaryDirectory() as temporary:
            events: list[dict[str, object]] = []
            for command in ({"action": "plan_choice", "choice": "slow"},
                            {"action": "plan_choice"}, None):
                with self.subTest(command=command):
                    worker = engine.ChatEngine(
                        Path(temporary), events.append,
                        read_command=lambda given=command: given,
                    )
                    self.addCleanup(worker.close)
                    self.assertEqual(worker._confirm_plan(None), "cancel")
        self.assertEqual(events, [])

    def test_stop_ends_a_wait_for_the_users_choice(self) -> None:
        """Stop while a plan or option is shown ends the answer."""

        with TemporaryDirectory() as temporary:
            events: list[dict[str, object]] = []
            commands = iter([{"action": "cancel_answer"}] * 2)
            worker = engine.ChatEngine(
                Path(temporary), events.append,
                read_command=lambda: next(commands),
            )
            try:
                with self.assertRaises(GenerationCancelled):
                    worker._confirm_plan(None)
                with self.assertRaises(GenerationCancelled):
                    worker._choose_option("Choose", ("one", "two"))
            finally:
                worker.close()
        self.assertEqual(events, [])

    def test_pending_tool_option_accepts_only_valid_indices(self) -> None:
        """Convert option choice strings only within their valid range."""

        with TemporaryDirectory() as temporary:
            events: list[dict[str, object]] = []
            commands = iter([
                {"action": "plan_choice", "choice": "option:1"},
                {"action": "plan_choice", "choice": "option:5"},
            ])
            worker = engine.ChatEngine(
                Path(temporary), events.append,
                read_command=lambda: next(commands),
            )
            try:
                self.assertEqual(
                    worker._choose_option("Choose", ("one", "two")), 1
                )
                self.assertIsNone(
                    worker._choose_option("Choose", ("one", "two"))
                )
            finally:
                worker.close()
        self.assertEqual(events, [])

    def test_pending_option_rejection_is_not_an_answer_failure(self):
        """Keep waiting after rejecting an unrelated command or at EOF."""

        with TemporaryDirectory() as temporary:
            for last, expected in (
                ({"action": "plan_choice", "choice": "option:0"}, 0),
                ({"action": "plan_choice", "choice": "cancel"}, None),
                (None, None),
            ):
                with self.subTest(last=last):
                    commands = iter([{"action": "readiness"}, last])
                    events = []
                    worker = engine.ChatEngine(
                        Path(temporary), events.append,
                        read_command=lambda: next(commands),
                    )
                    try:
                        result = worker._choose_option("Choose", ("one",))
                    finally:
                        worker.close()
                    self.assertEqual(result, expected)
                    self.assertEqual(len(events), 1)
                    self.assertEqual(events[0]["event"], "error")
                    self.assertIs(events[0]["pending_choice"], True)
                    self.assertIn("Answer the question", events[0]["message"])


if __name__ == "__main__":
    unittest.main()
