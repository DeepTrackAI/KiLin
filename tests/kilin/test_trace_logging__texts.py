"""Verify that formatting each record only once changes no byte of a trace.

The same calls are played twice, the second time without any kept text, and
the files are compared after every step.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from collections.abc import Iterator
from copy import deepcopy
from itertools import count
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from kilin import trace_logging
from kilin._trace_json import JSONText
from kilin.trace_logging import (
    TRACE_EVENT_LLM_CALL_INPUT,
    TRACE_EVENT_PROGRESS_UPDATED,
    TraceConfig,
    TraceLogger,
)
from tests.kilin._conversation_support import checkpoint_state, saved_turn

_TURN = "11111111-1111-4111-8111-111111111111".replace("-", "")


class TestKeptTexts(unittest.TestCase):
    """Compare the files, and count what is formatted."""

    def setUp(self) -> None:
        """Isolate the files, and fix every value that differs by run."""
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.path = self.root / "conversation_a.json"
        for name, value in (
            ("perf_counter", lambda: 10.0),
            ("_utc_timestamp", lambda: "2026-01-01T00:00:00Z"),
        ):
            patcher = patch.object(trace_logging, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _logger(self) -> TraceLogger:
        """Open the trace of the test, also if it has records already."""
        logger = TraceLogger(
            TraceConfig(enabled=True, output_path=self.path,
                        failure_policy="raise"),
            default_directory=self.root,
        )
        self.addCleanup(logger.close)
        return logger

    def _question(self, logger: TraceLogger, name: str) -> Iterator[None]:
        """Play one question, and stop after each of its steps."""
        with logger.span("gui.question.request", component="gui",
                         data={"question": name}):
            yield
            with logger.span("turn", component="rag", turn_id=name,
                             data={"question": f"What is {name}?\n→ “Ω”"}):
                yield
                logger.emit("retrieval.result", component="rag",
                            turn_id=name, data={"rows": [{"a": 1}, []]})
                yield
                logger.emit(TRACE_EVENT_LLM_CALL_INPUT, component="chat",
                            turn_id=name, data={
                                "input_token_ids_artifact": logger.artifact(
                                    "ids", list(range(40))),
                                "rendered_prompt_artifact": logger.artifact(
                                    "prompt", '[\n1,\n2\n]"', text=True),
                            })
                with logger.span("llm.call", component="chat"):
                    yield
                    with self.assertRaises(ValueError):
                        with logger.span("tool.run", component="rag",
                                         turn_id=name):
                            yield
                            raise ValueError(name)
                yield
                logger.emit("conversation.turn.representation",
                            component="rag", data={"ids": list(range(20))})
                logger.emit(TRACE_EVENT_PROGRESS_UPDATED, component="rag",
                            data={"stage": "indexing", "percent": 50.0})
                yield
                logger.update_conversation(checkpoint_state(
                    name, [saved_turn(name, turn_uuid=_TURN)],
                ))
                yield
            yield
        yield

    def _play(self) -> list[str]:
        """Ask, open the chat again, clear it, and return every file."""
        numbers = count(1)
        identities = patch.object(
            trace_logging, "uuid4",
            lambda: SimpleNamespace(hex=f"{next(numbers):012x}"),
        )
        files = []

        def save() -> None:
            """Keep the file as it is after this step."""
            files.append(self.path.read_text(encoding="utf-8"))

        with identities:
            logger = self._logger()
            save()
            for name in ("first", "second"):
                for _ in self._question(logger, name):
                    save()
            logger.close()
            logger = self._logger()
            save()
            for _ in self._question(logger, "third"):
                save()
            logger.reset_conversation_state()
            for _ in self._question(logger, "fourth"):
                save()
            logger.close()
            save()
        self.path.unlink()
        return files

    def test_every_file_is_the_same_as_without_kept_texts(self) -> None:
        """Compare the files after each of the steps, byte for byte."""
        files = self._play()
        with patch.object(trace_logging, "JSONText",
                          lambda value, depth: value):
            expected = self._play()
        self.assertEqual(len(files), 43)
        for number, (found, wanted) in enumerate(zip(files, expected)):
            with self.subTest(step=number):
                self.assertEqual(found, wanted)
        self.assertEqual(len(files), len(expected))
        # The steps differ, and the last file has all kinds of records.
        self.assertEqual(len(set(files)), len(files))
        for text in ("What is first?", "What is third?", "50_percent",
                     '"status": "failed"', "0, 1, 2, 3"):
            self.assertIn(text, files[-14])

    def test_each_record_is_formatted_once(self) -> None:
        """Do not repeat the work of earlier events with each write."""
        formatted = []

        def spy(value: object, depth: int) -> JSONText:
            """Note which value is formatted."""
            formatted.append(json.dumps(value))
            return JSONText(value, depth)

        logger = self._logger()
        with patch.object(trace_logging, "JSONText", spy):
            for name in ("first", "second"):
                for _ in self._question(logger, name):
                    logger._write_readable_trace()
        self.assertEqual(len(formatted), len(set(formatted)))
        # Each question saves one state, and has four spans and three events.
        states = [text for text in formatted if '"checkpoint"' in text]
        self.assertEqual(len(states), 2)
        self.assertEqual(len(formatted) - len(states), 2 * 7)
        # An earlier run is formatted when its file is opened, by whole
        # turns, and then not again.
        logger.close()
        formatted.clear()
        with patch.object(trace_logging, "JSONText", spy):
            logger = self._logger()
            opened = len(formatted)
            with patch.object(trace_logging, "deepcopy",
                              wraps=deepcopy) as copy:
                for _ in range(3):
                    logger._write_readable_trace()
        self.assertEqual(len(formatted), opened)
        self.assertEqual(len(formatted), len(set(formatted)))
        for start in ('{"title": "Turn', '{"stage": "indexing"'):
            self.assertEqual(
                sum(text.startswith(start) for text in formatted), 2)
        # What each write copies has neither the records nor the old state.
        self.assertEqual(copy.call_count, 3)
        for text in ("What is", "Answer"):
            self.assertNotIn(text, repr(copy.call_args))

    def test_reset_forgets_the_texts_of_removed_events(self) -> None:
        """Keep no text of a chat that was cleared."""
        logger = self._logger()
        for _ in self._question(logger, "first"):
            pass
        logger.reset_conversation_state()
        logger.emit("step.after.completed", component="rag")
        self.assertLess(
            set(logger._operation_texts),
            {event["sequence"] for event in logger._events},
        )


if __name__ == "__main__":
    unittest.main()
