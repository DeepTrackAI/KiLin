"""Verify when a conversation trace is written while a question is answered.

Elapsed time is controlled, so that no test depends on the speed of the
filesystem. The files are the ones that a later session reads.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import warnings

from kilin import trace_logging
from kilin.conversation_format import conversation_state
from kilin.trace_logging import (
    FAILURE_POLICY_RAISE,
    FAILURE_POLICY_WARN,
    TRACE_EVENT_ANSWER_ACTIVITY,
    TRACE_EVENT_LLM_CALL_INPUT,
    NullTraceLogger,
    TraceConfig,
    TraceLogger,
)
from tests.kilin._conversation_support import checkpoint_state, saved_turn

_CRASH = """
import os
import sys
from kilin.trace_logging import TraceConfig, TraceLogger

logger = TraceLogger(
    TraceConfig(enabled=True, output_path=sys.argv[1]),
    default_directory=".",
)
with logger.question(), logger.span("turn", component="rag", turn_id="t1",
                                    data={"question": "What is in it?"}):
    logger.emit("retrieval.result", component="rag", turn_id="t1")
    logger.emit("llm.call.input", component="chat", data={
        "rendered_prompt_artifact": logger.artifact(
            "prompt", "The prompt of the crash", text=True),
    })
    with logger.span("llm.call", component="chat"):
        logger.emit("answer.activity", component="rag", turn_id="t1")
        os._exit(23)
"""


class TestTraceDuringQuestion(unittest.TestCase):
    """Record every event, with few writes and without hiding a prompt."""

    def setUp(self) -> None:
        """Give each test a file of its own and a clock that stands still."""
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.path = self.root / "conversation_0.json"
        clock = patch.object(trace_logging, "perf_counter", return_value=10.0)
        self.clock = clock.start()
        self.addCleanup(clock.stop)

    def _logger(self, policy: str = FAILURE_POLICY_RAISE) -> TraceLogger:
        """Open a trace at ``self.path``, and count its writes.

        Every trace of a test gets a file of its own.

        """
        self.path = self.root / (
            f"conversation_{len(list(self.root.glob('*.json')))}.json"
        )
        logger = TraceLogger(
            TraceConfig(enabled=True, output_path=self.path,
                        failure_policy=policy),
            default_directory=self.root,
        )
        self.addCleanup(logger.close)
        spy = patch.object(logger, "_write_readable_trace",
                           wraps=logger._write_readable_trace)
        self.writes = spy.start()
        self.addCleanup(spy.stop)
        return logger

    def _payload(self) -> dict[str, object]:
        """Read the file as it is on the disk now."""
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _saved_events(self) -> int:
        """Count the events that the file has now."""
        return self._payload()["event_count"]

    def test_number_of_writes_does_not_depend_on_the_events(self) -> None:
        """Write the start and the end, and keep every event in its order."""
        for number in (3, 60):
            with self.subTest(number=number):
                logger = self._logger()
                with logger.question():
                    logger.emit("turn.started", component="rag",
                                data={"question": "What is in it?"})
                    # The question is in the file from the start.
                    self.assertEqual(self.writes.call_count, 1)
                    self.assertIn("What is in it?",
                                  self.path.read_text(encoding="utf-8"))
                    for index in range(number):
                        logger.emit(f"step.number{index}.completed",
                                    component="rag")
                    self.assertEqual(self.writes.call_count, 1)
                    self.assertEqual(self._saved_events(), 2)
                self.assertEqual(self.writes.call_count, 2)
                self.assertEqual(self._saved_events(), number + 2)
                operations = next(
                    session for session in self._payload()["sessions"].values()
                    if session["category"] == "runtime"
                )["operations"]
                self.assertEqual([
                    node["event"]["event_type"] for node in operations.values()
                ], ["turn.started", *(
                    f"step.number{index}.completed" for index in range(number)
                )])
                # Afterwards, every event is written at once again.
                logger.emit("outside.first", component="rag")
                logger.emit("outside.second", component="rag")
                self.assertEqual(self.writes.call_count, 4)

    def test_prompt_is_in_the_file_before_the_model_runs(self) -> None:
        """Show what a model was given, whatever happens in the model."""
        logger = self._logger()
        with logger.question():
            logger.emit("turn.started", component="rag")
            for number in range(3):
                logger.emit("step.before.completed", component="rag")
                logger.emit(
                    TRACE_EVENT_LLM_CALL_INPUT, component="chat",
                    data={"rendered_prompt_artifact": logger.artifact(
                        "prompt", f"The prompt of call {number}", text=True,
                    )},
                )
                self.assertNotIn(f"The prompt of call {number}",
                                 self.path.read_text(encoding="utf-8"))
                with logger.span("llm.call", component="chat"):
                    self.assertIn(f"The prompt of call {number}",
                                  self.path.read_text(encoding="utf-8"))
        # The start, three calls, and the end.
        self.assertEqual(self.writes.call_count, 5)

    def test_loading_a_model_is_in_the_file_before_it_begins(self) -> None:
        """Show which model was loaded, if the computer has no room for it."""
        for name in ("model.chat.load", "model.embedding.load"):
            with self.subTest(name=name):
                logger = self._logger()
                with logger.question():
                    logger.emit("turn.started", component="rag")
                    with logger.span(name, component="chat",
                                     data={"model_id": "org/large-model"}):
                        self.assertIn("org/large-model",
                                      self.path.read_text(encoding="utf-8"))

    def test_a_crash_in_a_model_leaves_the_question_and_the_prompt(
        self,
    ) -> None:
        """End the process during a call, as a failing backend does."""
        child = subprocess.run(
            [sys.executable, "-c", _CRASH, str(self.path)],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(child.returncode, 23, child.stderr)
        text = self.path.read_text(encoding="utf-8")
        self.assertIn("What is in it?", text)
        self.assertIn("The prompt of the crash", text)
        self.assertIn("retrieval.result", text)
        # What came after the last write is what a crash can cost.
        self.assertNotIn(TRACE_EVENT_ANSWER_ACTIVITY, text)

    def test_saved_state_never_waits(self) -> None:
        """Write a saved answer at once, with the events before it."""
        logger = self._logger()
        with logger.question():
            logger.emit("turn.started", component="rag")
            self.clock.return_value += 1.5
            logger.emit("step.before.completed", component="rag")
            self.assertEqual(self.writes.call_count, 1)
            logger.update_conversation(checkpoint_state(
                "saved", [saved_turn("Question", "The saved answer")],
            ))
            self.assertEqual(self.writes.call_count, 2)
            state = conversation_state(self._payload())
            self.assertEqual(state["turns"][0]["answer"], "The saved answer")
            self.assertEqual(self._saved_events(), 3)
            # The interval starts again with this write.
            self.clock.return_value += 1.9
            logger.emit("step.after.completed", component="rag")
            self.assertEqual(self.writes.call_count, 2)
        self.assertEqual(self.writes.call_count, 3)
        self.assertEqual(conversation_state(self._payload()), state)

    def test_waiting_events_are_written_after_an_interval(self) -> None:
        """Measure two seconds from the end of the last write."""
        logger = self._logger()
        write = TraceLogger._write_readable_trace

        def slow_write() -> None:
            """Take longer than the interval, as in a very long chat."""
            write(logger)
            self.clock.return_value += 3.0

        self.writes.side_effect = slow_write
        with logger.question():
            for name in ("turn.started", "step.first.completed",
                         TRACE_EVENT_ANSWER_ACTIVITY):
                logger.emit(name, component="rag")
            self.assertEqual(self.writes.call_count, 1)
            self.clock.return_value += 1.9
            logger.emit("step.second.completed", component="rag")
            self.assertEqual(self.writes.call_count, 1)
            self.clock.return_value += 0.2
            logger.emit(TRACE_EVENT_ANSWER_ACTIVITY, component="rag")
            self.assertEqual(self.writes.call_count, 2)
            self.assertEqual(self._saved_events(), 6)

    def test_failures_never_wait(self) -> None:
        """Write what failed at once, also if the question goes on."""
        logger = self._logger()
        with logger.question():
            logger.emit("turn.started", component="rag")
            logger.emit("tool.step", component="rag", status="failed")
            self.assertEqual(self.writes.call_count, 2)
            logger.emit("tool.step.failed", component="rag")
            self.assertEqual(self.writes.call_count, 3)
            logger.emit("tool.step.error", component="rag")
            self.assertEqual(self.writes.call_count, 4)
            logger.emit("tool.step.completed", component="rag")
            self.assertEqual(self.writes.call_count, 4)

    def test_what_waits_is_written_if_the_question_does_not_finish(
        self,
    ) -> None:
        """Keep the events of failed and of stopped questions."""
        for error in (ValueError("wrong"), KeyboardInterrupt()):
            with self.subTest(error=type(error).__name__):
                logger = self._logger()
                with self.assertRaises(type(error)) as raised:
                    with logger.question():
                        logger.emit("turn.started", component="rag")
                        logger.emit("step.last.completed", component="rag")
                        raise error
                self.assertIs(raised.exception, error)
                self.assertFalse(hasattr(error, "__notes__"))
                self.assertIn("step.last.completed",
                              self.path.read_text(encoding="utf-8"))
                logger.emit("outside.completed", component="rag")
                self.assertEqual(self._saved_events(), 4)

    def test_the_outermost_question_decides(self) -> None:
        """Let the app include what it records before and after the core."""
        logger = self._logger()
        with logger.question():
            logger.emit("gui.question.request.started", component="gui")
            with logger.question():
                logger.emit("turn.started", component="rag")
                logger.emit("turn.completed", component="rag")
            logger.emit("gui.question.saved", component="gui")
            self.assertEqual(self.writes.call_count, 1)
        self.assertEqual(self.writes.call_count, 2)
        self.assertEqual(self._saved_events(), 5)

    def test_nothing_is_written_if_nothing_waits(self) -> None:
        """Leave the file alone after a question without events."""
        logger = self._logger()
        before = self.path.read_bytes()
        with logger.question():
            pass
        self.writes.assert_not_called()
        self.assertEqual(self.path.read_bytes(), before)

    def test_closing_during_a_question_loses_nothing(self) -> None:
        """Write everything with the last event, and nothing after it."""
        logger = self._logger()
        with logger.question():
            logger.emit("turn.started", component="rag")
            logger.emit("step.last.completed", component="rag")
            logger.close()
            self.assertEqual(self._saved_events(), 4)
            logger.emit("step.late.completed", component="rag")
        self.assertEqual(self.writes.call_count, 2)
        self.assertNotIn("step.late", self.path.read_text(encoding="utf-8"))

    def test_failed_last_write_follows_the_policy(self) -> None:
        """Warn or raise, as for a write of any single event."""
        for policy in (FAILURE_POLICY_WARN, FAILURE_POLICY_RAISE):
            with self.subTest(policy=policy):
                logger = self._logger(policy)
                answers = []

                def ask(trace: TraceLogger = logger) -> None:
                    """Lose the disk after the first write."""
                    with trace.question():
                        trace.emit("turn.started", component="rag")
                        self.writes.side_effect = OSError("disk full")
                        trace.emit("turn.completed", component="rag")
                        answers.append("the answer")

                if policy == FAILURE_POLICY_RAISE:
                    with self.assertRaisesRegex(RuntimeError, "disk full"):
                        ask()
                else:
                    with warnings.catch_warnings(record=True) as seen:
                        warnings.simplefilter("always", RuntimeWarning)
                        ask()
                    self.assertEqual(
                        [item.category for item in seen], [RuntimeWarning]
                    )
                    self.assertIn("disk full", str(seen[0].message))
                self.assertEqual(answers, ["the answer"])
                self.assertTrue(logger.failed)
                self.assertEqual(self._saved_events(), 2)
                self.assertEqual(self.writes.call_count, 2)

    def test_failed_last_write_does_not_replace_an_error(self) -> None:
        """Name the failed write in the error that ended the question."""
        logger = self._logger()
        with self.assertRaisesRegex(ValueError, "wrong") as raised:
            with logger.question():
                logger.emit("turn.started", component="rag")
                self.writes.side_effect = OSError("disk full")
                logger.emit("step.last.completed", component="rag")
                raise ValueError("wrong")
        self.assertEqual(len(raised.exception.__notes__), 1)
        self.assertIn("disk full", raised.exception.__notes__[0])

    def test_project_trace_keeps_its_own_rule(self) -> None:
        """Publish shared diagnostics neither earlier nor later."""
        folder = self.root / "logs" / "traces"
        folder.mkdir(parents=True)
        (self.root / "profile.ini").touch()
        self.path = folder / "project.json"
        logger = TraceLogger(
            TraceConfig(enabled=True, output_path=self.path),
            default_directory=folder, project_directory=self.root,
            scope="project",
        )
        self.addCleanup(logger.close)
        with logger.question():
            logger.emit("index.step.completed", component="rag")
            self.assertEqual(self._saved_events(), 1)
            logger.emit("gui.models.change.applied", component="gui")
            self.assertEqual(self._saved_events(), 3)
            logger.emit("index.step.completed", component="rag")
        self.assertEqual(self._saved_events(), 3)

    def test_disabled_trace_accepts_a_question(self) -> None:
        """Need no branch in callers, and hide no error of theirs."""
        trace = NullTraceLogger()
        with trace.question(), trace.question():
            trace.emit("turn.started", component="rag")
        with self.assertRaisesRegex(ValueError, "wrong"):
            with trace.question():
                raise ValueError("wrong")
        self.assertEqual(list(self.root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
