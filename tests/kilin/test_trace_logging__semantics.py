"""Verify shared semantic manifests without changing recorded operations."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from concurrent.futures import ThreadPoolExecutor
import json
from threading import Barrier
import unittest
from unittest.mock import patch
import warnings

from kilin import _trace_project
from kilin._trace_snapshots import (
    SEMANTIC_SNAPSHOT_EVENTS, SEMANTIC_SNAPSHOT_REFERENCE,
    SOURCE_SNAPSHOT_REFERENCE,
)
from kilin.system_testing.traces import read_recording
from tests.kilin import test_trace_logging__sources as sources

REFERENCE = SEMANTIC_SNAPSHOT_REFERENCE
OBSERVED = sources.SEMANTIC
COMMITTED = "source_organization.committed"
RECONCILED = "source_organization.reconciled"
APPLIED = "gui.source_organization.apply.completed"


def semantic_details(kind, value=1):
    """Supply exact shared state with deliberately independent outcomes."""

    observed = sources.observation(OBSERVED, value)
    if kind == OBSERVED:
        return observed
    return {
        "source_organization": observed["source_organization"],
        "revision": value,
        "previous_revision": value - 1,
        "sha256": "b" * 64,
        "command_id": kind,
        "extra": {"kind": kind, "text": "KíLín", "null": None},
    }


def semantic_nodes(payload):
    """Read only semantic operation nodes in their allocation order."""

    return sorted([
        node for session in payload["sessions"].values()
        for node in session.get("operations", {}).values()
        if node["event"]["event_type"] in SEMANTIC_SNAPSHOT_EVENTS
    ], key=lambda node: node["event"]["sequence"])


class TestSemanticSnapshotRecording(unittest.TestCase):
    """Exercise normal, concurrent and failed publications through loggers."""

    def setUp(self):
        fixture = sources.TestSourceSnapshotRecording()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.fixture = fixture

    def _emit(self, logger, kind, value=1, **kwargs):
        data = semantic_details(kind, value)
        logger.emit(kind, component="semantic_fixture", data=data, **kwargs)
        return data

    def _nodes(self):
        return semantic_nodes(self.fixture._raw())

    def _assert_decoded(self, expected):
        before = self.fixture.path.read_bytes()
        recording = read_recording(self.fixture.root)
        self.assertFalse(recording.issues, recording.issues)
        events = [event for event in recording.events
                  if event.event_type in SEMANTIC_SNAPSHOT_EVENTS]
        self.assertEqual([event.details for event in events], expected)
        self.assertEqual([event.metadata for event in events],
                         [node["event"] for node in self._nodes()])
        self.assertEqual(before, self.fixture.path.read_bytes())
        return events

    def test_cross_event_reuse_preserves_opening_group_and_context(self):
        expected = []
        for kinds in ((OBSERVED, COMMITTED),
                      (APPLIED, RECONCILED, OBSERVED)):
            logger = self.fixture._logger()
            with logger.span("semantic_command", component="fixture"):
                for kind in kinds:
                    expected.append(self._emit(logger, kind))
            logger.close()
        rows = self._nodes()
        first = rows[0]
        for row in rows[1:4]:
            reference = row["details"][REFERENCE]
            self.assertEqual(reference["sequence"],
                             first["event"]["sequence"])
            self.assertNotIn("source_organization", row["details"])
            self.assertIn("span_id", row["event"])
        self.assertIn(SOURCE_SNAPSHOT_REFERENCE, rows[-1]["details"])
        self.assertNotIn(REFERENCE, rows[-1]["details"])
        events = self._assert_decoded(expected)
        self.assertIsNot(events[0].details["source_organization"],
                         events[1].details["source_organization"])

    def test_changes_and_restoration_keep_direct_latest_full_targets(self):
        logger = self.fixture._logger()
        expected = []
        for value, kind in ((1, COMMITTED), (1, APPLIED),
                            (2, RECONCILED), (2, APPLIED),
                            (1, COMMITTED), (1, APPLIED)):
            expected.append(self._emit(logger, kind, value))
        logger.close()
        rows = self._nodes()
        for first, second in zip(rows[::2], rows[1::2]):
            self.assertNotIn(REFERENCE, first["details"])
            self.assertEqual(second["details"][REFERENCE]["sequence"],
                             first["event"]["sequence"])
        self._assert_decoded(expected)

    def test_compact_opening_never_becomes_semantic_reference_target(self):
        logger = self.fixture._logger()
        expected = [self._emit(logger, kind) for kind in
                    (OBSERVED, OBSERVED, COMMITTED, APPLIED)]
        logger.close()
        rows = self._nodes()
        self.assertIn(SOURCE_SNAPSHOT_REFERENCE, rows[1]["details"])
        self.assertEqual(rows[2]["details"][REFERENCE]["sequence"],
                         rows[0]["event"]["sequence"])
        self.assertEqual(rows[3]["details"][REFERENCE]["sequence"],
                         rows[0]["event"]["sequence"])
        self._assert_decoded(expected)

    def test_manifest_types_order_and_unknown_fields_remain_significant(self):
        logger = self.fixture._logger()
        expected = []
        for value in (1, 1.0, True, [1, 2], [2, 1], None, "KíLín"):
            data = semantic_details(COMMITTED)
            data["source_organization"]["future_field"] = value
            logger.emit(COMMITTED, component="fixture", data=data)
            expected.append(data)
            self.assertEqual(self._nodes()[-1]["details"], data)
            reordered = dict(reversed(list(data.items())))
            reordered["source_organization"] = dict(reversed(list(
                data["source_organization"].items())))
            logger.emit(APPLIED, component="fixture", data=reordered)
            expected.append(reordered)
            self.assertIn(REFERENCE, self._nodes()[-1]["details"])
        logger.close()
        self._assert_decoded(expected)

    def test_old_opening_reference_does_not_replace_newer_full_state(self):
        logger = self.fixture._logger()
        expected = [self._emit(logger, kind, value) for kind, value in (
            (OBSERVED, 1), (COMMITTED, 2), (OBSERVED, 1), (APPLIED, 1),
        )]
        logger.close()
        rows = self._nodes()
        self.assertIn(SOURCE_SNAPSHOT_REFERENCE, rows[2]["details"])
        self.assertNotIn(REFERENCE, rows[3]["details"])
        self._assert_decoded(expected)

    def test_failed_and_incomplete_full_states_reset_the_candidate(self):
        logger = self.fixture._logger()
        expected = []
        for problem in ("failed", "missing", "null", "error", "trace_error"):
            with self.subTest(problem=problem):
                expected.append(self._emit(logger, COMMITTED))
                data = semantic_details(RECONCILED)
                status = "completed"
                if problem == "failed":
                    status = "failed"
                elif problem == "missing":
                    data.pop("source_organization")
                elif problem == "null":
                    data["source_organization"] = None
                else:
                    data[problem] = "incomplete"
                logger.emit(RECONCILED, component="fixture", data=data,
                            status=status)
                expected.append(data)
                expected.append(self._emit(logger, APPLIED))
                self.assertNotIn(REFERENCE, self._nodes()[-1]["details"])
        logger.close()
        self._assert_decoded(expected)

    def test_tiny_turn_and_conversation_snapshots_stay_inline(self):
        logger = self.fixture._logger()
        tiny = {"source_organization": {}}
        for kind in (COMMITTED, APPLIED):
            logger.emit(kind, component="fixture", data=tiny)
            self.assertEqual(self._nodes()[-1]["details"], tiny)
        self._emit(logger, COMMITTED)
        self._emit(logger, APPLIED, turn_id="turn_fixture")
        self.assertNotIn(REFERENCE, self._nodes()[-1]["details"])
        conversation = self.fixture._logger(
            scope="conversation", name="conversation_a.json")
        for kind in (COMMITTED, APPLIED):
            self._emit(conversation, kind)
        conversation.close()
        payload = json.loads(conversation.readable_path.read_text("utf-8"))
        for node in semantic_nodes(payload):
            self.assertNotIn(REFERENCE, node["details"])

    def test_compaction_adds_no_project_read_or_write(self):
        logger = self.fixture._logger()
        self._emit(logger, COMMITTED)
        with (
            patch.object(_trace_project, "_read_object",
                         wraps=_trace_project._read_object) as read,
            patch.object(_trace_project, "atomic_write_text",
                         wraps=_trace_project.atomic_write_text) as write,
        ):
            self._emit(logger, APPLIED)
        self.assertEqual(read.call_count, 2)
        self.assertEqual(write.call_count, 2)
        self.assertEqual(sum(call.args[0] == self.fixture.path
                             for call in read.call_args_list), 1)
        self.assertEqual(sum(call.args[0] == self.fixture.path
                             for call in write.call_args_list), 1)

    def test_concurrent_writers_preserve_every_original_payload(self):
        first, second = self.fixture._logger(), self.fixture._logger()
        submitted = {first.trace_id: (1, 2, 1, 1),
                     second.trace_id: (1, 1, 2, 2)}
        barrier = Barrier(2)

        def run(logger):
            for value in submitted[logger.trace_id]:
                barrier.wait(timeout=10)
                self._emit(logger, APPLIED, value)

        with ThreadPoolExecutor(max_workers=2) as pool:
            tasks = [pool.submit(run, logger) for logger in (first, second)]
            for task in tasks:
                task.result(timeout=30)
        first.close()
        second.close()
        positions = dict.fromkeys(submitted, 0)
        expected = []
        for node in self._nodes():
            trace_id = node["event"]["trace_id"]
            value = submitted[trace_id][positions[trace_id]]
            positions[trace_id] += 1
            expected.append(semantic_details(APPLIED, value))
        self.assertEqual(positions, {key: 4 for key in submitted})
        self._assert_decoded(expected)

    def test_failed_publication_preserves_history_and_releases_lease(self):
        for policy in ("warn", "raise"):
            with self.subTest(policy=policy):
                logger = self.fixture._logger(policy=policy)
                self._emit(logger, COMMITTED)
                before = self.fixture.path.read_bytes()
                original = _trace_project.atomic_write_text

                def fail(path, content):
                    if path == self.fixture.path:
                        raise OSError("semantic publication failure")
                    original(path, content)

                with patch.object(_trace_project, "atomic_write_text",
                                  side_effect=fail):
                    if policy == "raise":
                        with self.assertRaisesRegex(RuntimeError,
                                                    "semantic publication"):
                            self._emit(logger, APPLIED)
                    else:
                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter("always")
                            self._emit(logger, APPLIED)
                        self.assertTrue(caught)
                self.assertEqual(before, self.fixture.path.read_bytes())
                logger.close()
                fresh = self.fixture._logger()
                self._emit(fresh, APPLIED)
                fresh.close()
                counter = self.fixture.directory / ".sequence.json"
                self.assertTrue(json.loads(counter.read_text())["incomplete"])


if __name__ == "__main__":
    unittest.main()
