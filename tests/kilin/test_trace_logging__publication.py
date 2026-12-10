"""Verify project publication independently of event recording and replay.

Use the actual trace writer and system-testing decoder. Control elapsed time
and event identities rather than depend on the speed of the filesystem.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from concurrent.futures import ThreadPoolExecutor
from itertools import count
import json
from pathlib import Path
from shutil import rmtree
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch
import warnings

from kilin import trace_logging
from kilin._trace_configuration import CONFIGURATION_EVENT
from kilin._trace_snapshots import (
    SEMANTIC_SNAPSHOT_REFERENCE, SOURCE_SNAPSHOT_REFERENCE,
)
from kilin.system_testing.reference import _prefix_digest
from kilin.system_testing.timeline import build_timeline
from kilin.system_testing.traces import read_recording
from kilin.system_testing.validation import _sequence_checks
from kilin.trace_logging import NullTraceLogger, TraceConfig, TraceLogger
from tests.kilin._conversation_support import conversation_metadata


class TestProjectPublication(unittest.TestCase):
    """Keep the complete recording independent of publication scheduling."""

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve() / "workspace"
        self.directory = self.root / "logs" / "traces"
        self._create_workspace()
        clock = patch.object(trace_logging, "perf_counter", return_value=10.0)
        self.clock = clock.start()
        self.addCleanup(clock.stop)

    def _create_workspace(self):
        self.directory.mkdir(parents=True)
        (self.root / "profile.ini").touch()

    def _logger(self, scope="project", policy="raise"):
        name = "project.json" if scope == "project" else "conversation_a.json"
        logger = TraceLogger(
            TraceConfig(enabled=True, output_path=self.directory / name,
                        failure_policy=policy),
            default_directory=self.directory, project_directory=self.root,
            scope=scope,
        )
        self.addCleanup(logger.close)
        if scope == "conversation":
            logger.update_conversation(conversation_metadata())
        return logger

    def _read(self):
        return read_recording(self.root)

    def _assert_complete(self):
        recording = self._read()
        _sequence_checks(recording)
        self.assertFalse(recording.issues, recording.issues)
        self.assertEqual([event.sequence for event in recording.events],
                         list(range(1, recording.last_sequence + 1)))
        return recording

    def test_publication_preserves_decoded_history_and_fingerprint(self):
        """Compare immediate and deferred writes with identical identities."""

        def run(interval):
            ids = count(1)

            def new_id(logger, prefix):
                return f"{prefix}_{next(ids):012d}"

            with (
                patch.object(TraceLogger, "new_id", new_id),
                patch.object(trace_logging, "_utc_timestamp",
                             return_value="2026-01-01T00:00:00+00:00"),
                patch.object(trace_logging, "_PROJECT_REWRITE_INTERVAL",
                             interval),
            ):
                project = self._logger()
                conversation = self._logger("conversation")
                with patch.object(
                    project, "_write_readable_trace",
                    wraps=project._write_readable_trace,
                ) as write:
                    with project.span("project.source_cards.regenerate",
                                      component="tests"):
                        with project.span("test.nested", component="tests"):
                            project.emit("test.observation", component="tests",
                                         data={"unicode": "KíLín", "n": 2})
                            conversation.emit("test.interleaved",
                                              component="tests")
                            project.emit(
                                "progress.updated", component="tests",
                                data={"stage": "embedding", "percent": 25.0},
                            )
                            project.emit(
                                "llm.call.output.tokens", component="tests",
                                data={"output_token_ids_artifact":
                                      project.artifact("tokens", [1, 2, 3])},
                            )
                    project.emit("test.trailing", component="tests")
                    project.close()
                    writes = write.call_count
                conversation.close()
                recording = self._assert_complete()
                operations = build_timeline(recording)
                return recording.events, operations, writes

        immediate, immediate_ops, immediate_writes = run(0.0)
        rmtree(self.root)
        self._create_workspace()
        deferred, deferred_ops, deferred_writes = run(2.0)
        self.assertGreater(immediate_writes, deferred_writes)
        self.assertEqual(immediate, deferred)
        self.assertEqual(immediate_ops, deferred_ops)
        self.assertEqual(_prefix_digest(tuple(immediate), len(immediate)),
                         _prefix_digest(tuple(deferred), len(deferred)))
        exact = [event for event in deferred
                 if event.event_type == "llm.call.output.tokens"]
        self.assertEqual(len(exact), 1)
        self.assertTrue(exact[0].exact_content)

    def test_durable_boundaries_publish_all_pending_events(self):
        logger = self._logger()
        for boundary in (
            "session.ready", "indexing.completed", "session.closed",
            "workspace.prepare.completed", "workspace.sync.completed",
            "project.source_cards.regenerate.completed",
            "project.llm_settings.changed", "gui.project.open.completed",
            "test.failed", "test.error", "test.status",
        ):
            with self.subTest(boundary=boundary):
                logger.emit("test.buffered", component="tests")
                self.assertTrue(logger._pending_events)
                logger.emit(boundary, component="tests", status=(
                    "failed" if boundary == "test.status" else "completed"
                ))
                self.assertFalse(logger._pending_events)
                self.assertEqual(self._read().last_sequence,
                                 self._read().events[-1].sequence)
        logger.close()
        self._assert_complete()

    def test_interleaved_writers_keep_snapshot_targets(self):
        """Never lose a run or compact against an unpublished observation."""

        project = self._logger()
        other = self._logger()
        conversation = self._logger("conversation")
        manifest = {f"source_{i}.txt": {"sha256": "a" * 64}
                    for i in range(10)}
        configuration = {
            "profile": {"prompt": "text" * 100}, "effort_levels": {},
            "router_models": {}, "search_depth": [], "source_cards": {},
            "behavior": {"project": str(self.root)}, "tools": {},
        }
        source = {"complete": True, "selected_files": list(manifest),
                  "entries": [{"path": name, **data}
                              for name, data in manifest.items()]}
        semantic = {"source_organization": {"files": manifest}}
        observations = (
            (CONFIGURATION_EVENT, configuration),
            ("source.scan.completed", source),
            ("source_organization.committed", semantic),
        )
        for kind, details in observations:
            project.emit("test.pending.first", component="tests")
            other.emit("test.pending.other", component="tests")
            conversation.emit("test.interleaved", component="tests")
            project.emit(kind, component="tests", data=details)
            self.assertFalse(project._pending_events)
            self.assertTrue(other._pending_events)
            other.emit(kind, component="tests", data=details)
            self.assertFalse(other._pending_events)
            project.emit("test.pending.after", component="tests")
        # The second observation of each kind is a real compact reference.
        raw = other.readable_path.read_text(encoding="utf-8")
        self.assertIn("configuration_content_reference", raw)
        self.assertIn(SOURCE_SNAPSHOT_REFERENCE, raw)
        self.assertIn(SEMANTIC_SNAPSHOT_REFERENCE, raw)
        for logger in (conversation, other, project):
            logger.close()
        recording = self._assert_complete()
        for kind, details in observations:
            self.assertEqual([event.details for event in recording.events
                              if event.event_type == kind], [details, details])

    def test_abandoned_buffer_is_detected_before_and_after_reopen(self):
        logger = self._logger()
        logger.emit("test.pending", component="tests")
        self.assertTrue(logger._pending_events)
        logger.close(emit_event=False)
        recording = self._read()
        _sequence_checks(recording)
        self.assertIn("sequence.counter", {i.code for i in recording.issues})
        self.assertIn("trace.lifetime", {i.code for i in recording.issues})
        self._logger().close()
        recording = self._read()
        _sequence_checks(recording)
        self.assertIn("sequence.gap", {i.code for i in recording.issues})
        self.assertIn("trace.lifetime", {i.code for i in recording.issues})

    def test_deferred_write_failures_preserve_counter_and_prior_bytes(self):
        for policy in ("warn", "raise"):
            with self.subTest(policy=policy):
                logger = self._logger(policy=policy)
                before = logger.readable_path.read_bytes()
                logger.emit("test.pending", component="tests")
                with patch.object(trace_logging, "write_project_trace",
                                  side_effect=OSError("injected failure")):
                    if policy == "warn":
                        # assertWarnsRegex inspects loaded modules and can
                        # trigger lazy imports of optional model backends.
                        with warnings.catch_warnings(record=True) as seen:
                            warnings.simplefilter("always", RuntimeWarning)
                            logger.flush()
                        self.assertTrue(any(
                            issubclass(item.category, RuntimeWarning)
                            and "injected failure" in str(item.message)
                            for item in seen
                        ), seen)
                    else:
                        with self.assertRaisesRegex(RuntimeError,
                                                    "injected failure"):
                            logger.flush()
                self.assertEqual(logger.readable_path.read_bytes(), before)
                counter = self.directory / ".sequence.json"
                data = json.loads(counter.read_text(encoding="utf-8"))
                self.assertIs(data["incomplete"], True)
                self.assertTrue(logger._pending_events)
                logger.emit("test.after_failure", component="tests")
                logger.flush()
                logger.close()
                self.assertEqual(json.loads(counter.read_text("utf-8")), data)
                self.assertEqual(logger.readable_path.read_bytes(), before)
                self.assertIn("counter.incomplete",
                              {issue.code for issue in self._read().issues})
                rmtree(self.root)
                self._create_workspace()

    def test_slow_publication_does_not_consume_next_interval(self):
        logger = self._logger()
        original = logger._write_readable_trace

        def slow_write(**kwargs):
            original(**kwargs)
            self.clock.return_value += 3.0

        with patch.object(logger, "_write_readable_trace",
                          side_effect=slow_write) as write:
            logger.emit("session.ready", component="tests")
            self.assertEqual(logger._last_readable_write, 13.0)
            logger.emit("test.pending", component="tests")
            self.assertEqual(write.call_count, 1)
            self.clock.return_value += 2.0
            logger.emit("test.next", component="tests")
            self.assertEqual(write.call_count, 2)
        logger.close()
        self._assert_complete()

    def test_close_serializes_terminal_event_and_closed_flag(self):
        logger = self._logger()
        logger.emit("test.pending", component="tests")
        terminal_written = Event()
        allow_close = Event()
        original = logger.emit

        def emit(kind, **kwargs):
            original(kind, **kwargs)
            if kind == "trace.closed":
                terminal_written.set()
                if not allow_close.wait(10):
                    raise RuntimeError("Close synchronization timed out.")

        with (
            patch.object(logger, "emit", side_effect=emit),
            ThreadPoolExecutor(max_workers=2) as workers,
        ):
            closing = workers.submit(logger.close)
            try:
                self.assertTrue(terminal_written.wait(10))
                acquired = logger._lock.acquire(blocking=False)
                if acquired:
                    logger._lock.release()
                self.assertFalse(acquired)
                late = workers.submit(logger.emit, "test.late",
                                      component="tests")
            finally:
                allow_close.set()
            closing.result(timeout=10)
            late.result(timeout=10)
        recording = self._assert_complete()
        self.assertEqual([event.event_type for event in recording.events],
                         ["trace.started", "test.pending", "trace.closed"])

    def test_disabled_flush_is_a_no_op(self):
        sink = NullTraceLogger()
        sink.emit("test.disabled", component="tests")
        sink.flush()
        sink.close()
        self.assertEqual(list(self.directory.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
