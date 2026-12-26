"""Exercise project-numbered diagnostics through the existing trace logger."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import warnings

from kilin import trace_logging
from kilin.trace_logging import (
    _project_trace_logger,
    TRACE_EVENT_ANSWER_ACTIVITY,
    TRACE_EVENT_PROGRESS_UPDATED,
    TraceConfig,
    TraceLogger,
)
from tests.kilin._conversation_support import (
    conversation_metadata,
)


def _event_numbers(value):
    """Extract numbered event records from a hierarchical trace."""

    if isinstance(value, dict):
        if "sequence" in value and "event_type" in value:
            yield value["sequence"]
        for child in value.values():
            yield from _event_numbers(child)
    elif isinstance(value, list):
        for child in value:
            yield from _event_numbers(child)


class TestProjectTraceLogger(unittest.TestCase):
    """Verify numbering and ownership of actual diagnostic events."""

    def setUp(self):
        """Prepare a project directory without creating a conversation."""

        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.directory = self.root / "logs" / "traces"
        self.directory.mkdir(parents=True)
        (self.root / "profile.ini").touch()

    def _logger(self, name, scope="conversation"):
        """Create a trace using the ordinary trace configuration."""

        logger = TraceLogger(
            TraceConfig(
                enabled=True,
                output_path=self.directory / name,
                failure_policy="raise",
            ),
            default_directory=self.directory,
            project_directory=self.root,
            scope=scope,
        )
        self.addCleanup(logger.close)
        return logger

    def _numbers(self, name):
        """Read event numbers from the saved hierarchical sessions."""

        payload = json.loads(
            (self.directory / name).read_text(encoding="utf-8")
        )
        return list(_event_numbers(payload["sessions"]))

    def test_interleaved_project_and_conversation_traces(self):
        """Do not duplicate events or restart the sequence on reopening."""

        project = self._logger("project.json", scope="project")
        first = self._logger("conversation_a.json")
        other = self._logger("project.json", scope="project")
        second = self._logger("conversation_b.json")
        for logger in (project, first, other, second):
            logger.emit("test.sample", component="tests")
            logger.close()
        previous = self._numbers("project.json")
        reopened = self._logger("conversation_a.json")
        reopened.emit("test.reopened", component="tests")
        reopened.close()
        numbers = previous + self._numbers("conversation_a.json")
        numbers += self._numbers("conversation_b.json")
        self.assertEqual(sorted(numbers), list(range(1, len(numbers) + 1)))
        self.assertEqual(len(previous), 6)
        payload = json.loads(
            (self.directory / "project.json").read_text(encoding="utf-8")
        )
        self.assertEqual(payload["trace_scope"], "project")
        self.assertNotIn("conversation", payload)

    def test_span_start_and_completion_have_separate_numbers(self):
        """Keep both lifecycle events, plus independent nested events."""

        logger = self._logger("conversation_a.json")
        with logger.span("test.operation", component="tests"):
            logger.emit("test.nested.completed", component="tests")
        logger.close()
        numbers = self._numbers("conversation_a.json")
        self.assertEqual(sorted(numbers), list(range(1, 6)))

    def test_project_trace_is_rewritten_at_checkpoints_only(self):
        """Group the bursts of startup events into one rewrite (#223).

        Each rewrite of the shared project trace reads and writes the
        whole file, so its cost grows with the project's history; the
        number of rewrites must not grow with the number of events.

        """

        logger = self._logger("project.json", scope="project")
        with (
            patch.object(
                trace_logging, "perf_counter",
                return_value=logger._last_readable_write,
            ),
            patch.object(
                logger, "_write_readable_trace",
                wraps=logger._write_readable_trace,
            ) as write,
        ):
            for index in range(50):
                logger.emit(f"index.step{index}.completed", component="tests")
            self.assertEqual(write.call_count, 0)
            logger.emit("session.ready", component="tests")
            self.assertEqual(write.call_count, 1)
            # The checkpoint published every event before it.
            self.assertEqual(len(self._numbers("project.json")), 52)
            # A user action in the desktop app, and a failure, are
            # written at once.
            logger.emit("gui.models.change.applied", component="tests")
            self.assertEqual(write.call_count, 2)
            logger.emit("index.load.failed", component="tests")
            self.assertEqual(write.call_count, 3)
            logger.emit("model.chat.load.completed", component="tests")
            self.assertEqual(write.call_count, 3)
            logger.flush()
            self.assertEqual(write.call_count, 4)
        self.assertEqual(len(self._numbers("project.json")), 55)

    def test_pending_project_events_are_written_after_an_interval(self):
        """Keep a long operation visible without a write per event."""

        logger = self._logger("project.json", scope="project")
        logger.emit("session.ready", component="tests")
        with (
            patch.object(
                trace_logging, "perf_counter",
                return_value=logger._last_readable_write,
            ) as clock,
            patch.object(
                logger, "_write_readable_trace",
                wraps=logger._write_readable_trace,
            ) as write,
        ):
            logger.emit("index.semantic.build.started", component="tests")
            self.assertEqual(write.call_count, 0)
            clock.return_value += (
                trace_logging._PROJECT_REWRITE_INTERVAL
            )
            logger.emit("index.semantic.build.completed", component="tests")
            self.assertEqual(write.call_count, 1)

    def test_closing_writes_pending_project_events(self):
        """Leave a complete project trace when the session closes."""

        logger = self._logger("project.json", scope="project")
        logger.emit("session.ready", component="tests")
        for index in range(5):
            logger.emit(f"index.step{index}.completed", component="tests")
        logger.close()
        numbers = self._numbers("project.json")
        self.assertEqual(sorted(numbers), list(range(1, len(numbers) + 1)))
        self.assertEqual(len(numbers), 8)

    def test_conversation_traces_are_still_written_per_event(self):
        """Conversation traces are small and keep the previous rule."""

        logger = self._logger("conversation_a.json")
        with patch.object(
            logger, "_write_readable_trace",
            wraps=logger._write_readable_trace,
        ) as write:
            for index in range(3):
                logger.emit(f"turn.step{index}.completed", component="tests")
            self.assertEqual(write.call_count, 3)

    def test_flush_does_not_rewrite_published_trace(self):
        """Preserve committed bytes for both trace ownership scopes."""

        for scope, name in (
            ("conversation", "conversation_a.json"),
            ("project", "project.json"),
        ):
            with self.subTest(scope=scope):
                logger = self._logger(name, scope=scope)
                # A checkpoint: the project trace is written at once.
                logger.emit("session.ready", component="tests")
                before = logger.readable_path.read_bytes()
                with patch.object(
                    logger, "_write_readable_trace",
                    wraps=logger._write_readable_trace,
                ) as write:
                    logger.flush()
                    write.assert_not_called()
                self.assertEqual(logger.readable_path.read_bytes(), before)

    def test_flush_publishes_buffered_events_only_once(self):
        """Retain throttled diagnostics without a later redundant write."""

        for scope, name in (
            ("conversation", "conversation_b.json"),
            ("project", "project.json"),
        ):
            with self.subTest(scope=scope):
                logger = self._logger(name, scope=scope)
                before = self._numbers(name)
                with patch.object(
                    trace_logging, "perf_counter",
                    return_value=logger._last_readable_write,
                ):
                    logger.emit(
                        TRACE_EVENT_PROGRESS_UPDATED, component="tests",
                        data={"stage": "embedding", "percent": 25.0},
                    )
                    logger.emit(
                        TRACE_EVENT_ANSWER_ACTIVITY, component="tests",
                        data={"label": "Starting"},
                    )
                self.assertEqual(self._numbers(name), before)
                logger.flush()
                self.assertEqual(len(self._numbers(name)), len(before) + 2)
                after = logger.readable_path.read_bytes()
                with patch.object(
                    logger, "_write_readable_trace",
                    wraps=logger._write_readable_trace,
                ) as write:
                    logger.flush()
                    write.assert_not_called()
                self.assertEqual(logger.readable_path.read_bytes(), after)

    def test_checkpoint_publishes_pending_events(self):
        """A successful checkpoint leaves no additional flush work."""

        logger = self._logger("conversation_c.json")
        with patch.object(
            trace_logging, "perf_counter",
            return_value=logger._last_readable_write,
        ):
            logger.emit(
                TRACE_EVENT_PROGRESS_UPDATED, component="tests",
                data={"stage": "embedding", "percent": 50.0},
            )
        logger.update_conversation(conversation_metadata(name="Saved"))
        self.assertEqual(len(self._numbers("conversation_c.json")), 2)
        before = logger.readable_path.read_bytes()
        with patch.object(
            logger, "_write_readable_trace",
            wraps=logger._write_readable_trace,
        ) as write:
            logger.flush()
            write.assert_not_called()
        self.assertEqual(logger.readable_path.read_bytes(), before)

    def test_archive_does_not_duplicate_project_numbers(self):
        """Keep original event ownership when resetting a trace."""

        name = "conversation_a.json"
        logger = self._logger(name)
        logger.emit("test.before", component="tests")
        logger.flush()
        archive = "conversation_archived.json"
        (self.directory / name).rename(self.directory / archive)
        logger.reset_conversation_state(archived=True)
        logger.emit("test.after", component="tests")
        logger.close()
        numbers = self._numbers(archive) + self._numbers(name)
        self.assertEqual(sorted(numbers), list(range(1, len(numbers) + 1)))

    def test_missing_counter_cannot_restart_custom_trace(self):
        """Both error policies preserve surviving events and lost counters."""

        cases = (
            ("conversation.json", "conversation.json"),
            ("custom.json", "new.json"),
            ("conversation_old.JSON", "conversation_new.json"),
            ("archived/custom.JSON", "conversation_new.json"),
        )
        for number, (original, target) in enumerate(cases):
            with self.subTest(original=original, target=target):
                root = self.root / str(number)
                root.mkdir()
                (root / "profile.ini").touch()
                directory = root / "logs" / "traces"
                path = directory / original
                logger = TraceLogger(
                    TraceConfig(enabled=True, output_path=path),
                    default_directory=directory,
                    project_directory=root,
                )
                logger.emit("test.before", component="tests")
                logger.close()
                before = path.read_bytes()
                self.assertEqual(
                    sorted(_event_numbers(json.loads(before)["sessions"])),
                    [1, 2, 3],
                )
                counter = directory / ".sequence.json"
                counter.unlink()
                output = directory / target
                for policy in ("raise", "warn"):
                    with self.subTest(policy=policy):
                        config = TraceConfig(
                            enabled=True, output_path=output,
                            failure_policy=policy,
                        )
                        if policy == "raise":
                            with self.assertRaisesRegex(
                                RuntimeError, "counter is missing"
                            ):
                                unexpected = TraceLogger(
                                    config, default_directory=directory,
                                    project_directory=root,
                                )
                                unexpected.close()
                        else:
                            with warnings.catch_warnings(record=True) as seen:
                                warnings.simplefilter("always", RuntimeWarning)
                                failed = TraceLogger(
                                    config, default_directory=directory,
                                    project_directory=root,
                                )
                                failed.emit("test.after", component="tests")
                                failed.close()
                            self.assertTrue(any(
                                issubclass(item.category, RuntimeWarning)
                                and "counter is missing" in str(item.message)
                                for item in seen
                            ))
                        self.assertFalse(counter.exists())
                        self.assertEqual(path.read_bytes(), before)
                        if original != target:
                            self.assertFalse(output.exists())

    def test_each_scope_has_its_own_file(self):
        """Refuse a wrong scope, place or state before a file exists."""

        for name, scope, message in (
            ("project.json", "conversation", "requires project scope"),
            ("other.json", "project", "logs/traces/project.json"),
            ("other.json", "session", "conversation or project"),
        ):
            with self.subTest(name=name, scope=scope):
                with self.assertRaisesRegex(ValueError, message):
                    self._logger(name, scope)
        with self.assertRaisesRegex(ValueError, "logs/traces/project.json"):
            _project_trace_logger(TraceConfig(
                enabled=True, output_path=self.directory / "other.json",
            ), self.root)
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_a_project_trace_has_no_conversation(self):
        """Refuse turns there, and every state after the logger is closed."""

        project = self._logger("project.json", "project")
        with self.assertRaisesRegex(ValueError, "conversation state"):
            project.update_conversation({"turns": []})
        with self.assertRaisesRegex(ValueError, "reset conversations"):
            project.reset_conversation_state()
        project.close()
        chat = self._logger("conversation_a.json")
        for value in (None, [("turns", [])], "turns"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "mappings"):
                    chat.update_conversation(value)
        chat.close()
        for call in (
            chat.reset_conversation_state,
            lambda: chat.update_conversation({"turns": []}),
        ):
            with self.assertRaisesRegex(RuntimeError, "closed"):
                call()


if __name__ == "__main__":
    unittest.main()
