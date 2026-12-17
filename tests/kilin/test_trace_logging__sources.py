"""Exercise source snapshot compaction and exact historical reconstruction."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import patch
import warnings

from kilin import _trace_project
from kilin._trace_snapshots import (
    SOURCE_SNAPSHOT_FIELDS,
    SOURCE_SNAPSHOT_REFERENCE,
)
from kilin.system_testing.traces import read_recording
from kilin.trace_logging import NullTraceLogger, TraceConfig, TraceLogger

SCAN = "source.scan.completed"
INDEX = "index.check.completed"
SEMANTIC = "gui.source_organization.observed"
REFERENCE = SOURCE_SNAPSHOT_REFERENCE


def observation(kind, value=1, reason="open"):
    """Supply large stable groups with independent operation-specific data."""
    files = {f"source_{i}.txt": {"size_bytes": value, "sha256": "a" * 64}
             for i in range(6)}
    if kind == SCAN:
        return {"repository": reason, "complete": True,
                "selected_file_count": len(files),
                "selected_files": list(files),
                "entries": [{"path": name, **data}
                            for name, data in files.items()]}
    if kind == INDEX:
        return {"index_path": reason, "source_manifest": {"files": files},
                "expected_metadata": {"embedding_model": "model"},
                "saved_metadata": {"embedding_model": "model"},
                "changes": {"matches": reason == "open"},
                "reusable": reason == "open"}
    return {"project": reason, "reason": reason, "revision": value,
            "sha256": "b" * 64, "source_organization": {"files": files},
            "selected": list(files), "pending": [], "pending_roles": [],
            "retained_versions": [], "binding_matches": True,
            "changed": reason != "open", "error": None}


def observations(payload, kind=None):
    """Locate only top-level source observation operation nodes."""
    return sorted([
        node for session in payload["sessions"].values()
        for node in session.get("operations", {}).values()
        if node["event"]["event_type"] in SOURCE_SNAPSHOT_FIELDS
        and (kind is None or node["event"]["event_type"] == kind)
    ], key=lambda node: node["event"]["sequence"])


def reference_for(node):
    """Compute the required digest independently of production helpers."""
    fields = SOURCE_SNAPSHOT_FIELDS[node["event"]["event_type"]]
    data = {field: node["details"][field] for field in fields}
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    return {"sequence": node["event"]["sequence"],
            "sha256": sha256(encoded).hexdigest()}


class TestSourceSnapshotRecording(unittest.TestCase):
    """Check writer/reader equivalence without downloading model weights."""

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.directory = self.root / "logs" / "traces"
        self.directory.mkdir(parents=True)
        (self.root / "profile.ini").touch()
        self.path = self.directory / "project.json"

    def _logger(self, policy="raise", scope="project", name="project.json"):
        logger = TraceLogger(
            TraceConfig(enabled=True, output_path=self.directory / name,
                        failure_policy=policy),
            default_directory=self.directory, project_directory=self.root,
            scope=scope,
        )
        self.addCleanup(logger.close)
        return logger

    def _emit(self, logger, kind, data, **kwargs):
        logger.emit(kind, component="fixture", data=data, **kwargs)

    def _raw(self):
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _rows(self, kind=None):
        return observations(self._raw(), kind)

    def _assert_resolved(self, expected):
        before = self.path.read_bytes()
        recording = read_recording(self.root)
        self.assertFalse(recording.issues, recording.issues)
        events = [event for event in recording.events
                  if event.event_type in SOURCE_SNAPSHOT_FIELDS]
        self.assertEqual([event.details for event in events], expected)
        self.assertEqual([event.metadata for event in events],
                         [node["event"] for node in self._rows()])
        self.assertEqual(before, self.path.read_bytes())
        self.assertEqual([event.sequence for event in recording.events],
                         list(range(1, recording.last_sequence + 1)))
        self.assertEqual(len({event.metadata["event_id"]
                              for event in recording.events}),
                         len(recording.events))
        return events

    def test_compact_groups_preserve_inline_fields_across_runs(self):
        expected = []
        for reason in ("open", "relocated", "resume"):
            logger = self._logger()
            with logger.span("gui.project.open", component="fixture"):
                for kind in SOURCE_SNAPSHOT_FIELDS:
                    data = observation(kind, reason=reason)
                    data["extra"] = {"reason": reason, "text": "KíLín"}
                    self._emit(logger, kind, data)
                    expected.append(data)
            logger.close()
        for kind, fields in SOURCE_SNAPSHOT_FIELDS.items():
            with self.subTest(kind=kind):
                first, second, third = self._rows(kind)
                self.assertNotIn(REFERENCE, first["details"])
                for row, reason in ((second, "relocated"),
                                    (third, "resume")):
                    expected_data = observation(kind, reason=reason)
                    expected_data["extra"] = {"reason": reason,
                                              "text": "KíLín"}
                    compact = {key: value for key, value in
                               expected_data.items() if key not in fields}
                    compact[REFERENCE] = reference_for(first)
                    self.assertEqual(row["details"], compact)
                    self.assertNotEqual(row["event"]["trace_id"],
                                        first["event"]["trace_id"])
                    self.assertIn("span_id", row["event"])
        events = self._assert_resolved(expected)
        for i, kind in enumerate(SOURCE_SNAPSHOT_FIELDS):
            for field in SOURCE_SNAPSHOT_FIELDS[kind]:
                value = events[i].details[field]
                if isinstance(value, (dict, list)):
                    self.assertIsNot(value, events[i + 3].details[field])

    def test_changes_restoration_and_json_order(self):
        logger = self._logger()
        expected = []
        for kind in SOURCE_SNAPSHOT_FIELDS:
            data = observation(kind)
            changed = observation(kind, 2)
            reordered = dict(reversed(list(data.items())))
            for value in (data, reordered, changed, changed, data, data):
                self._emit(logger, kind, value)
                expected.append(value)
            rows = self._rows(kind)
            for full, compact in zip(rows[::2], rows[1::2]):
                self.assertNotIn(REFERENCE, full["details"])
                self.assertEqual(compact["details"][REFERENCE],
                                 reference_for(full))
        logger.close()
        self._assert_resolved(expected)

    def test_every_snapshot_field_affects_equality(self):
        logger = self._logger()
        for kind, fields in SOURCE_SNAPSHOT_FIELDS.items():
            for field in fields:
                with self.subTest(kind=kind, field=field):
                    full = observation(kind)
                    self._emit(logger, kind, full)
                    changed = deepcopy(full)
                    if isinstance(changed[field], list):
                        changed[field].append("new")
                    else:
                        changed[field]["new"] = True
                    self._emit(logger, kind, changed)
                    self.assertEqual(self._rows(kind)[-1]["details"], changed)

    def test_array_order_and_scalar_types_remain_significant(self):
        logger = self._logger()
        full = observation(SCAN)
        for field, value in (("size_bytes", 1.0), ("size_bytes", True)):
            self._emit(logger, SCAN, full)
            changed = deepcopy(full)
            changed["entries"][0][field] = value
            self._emit(logger, SCAN, changed)
            self.assertNotIn(REFERENCE, self._rows(SCAN)[-1]["details"])
        self._emit(logger, SCAN, full)
        changed = deepcopy(full)
        changed["selected_files"].reverse()
        self._emit(logger, SCAN, changed)
        self.assertNotIn(REFERENCE, self._rows(SCAN)[-1]["details"])

    def test_failed_or_incomplete_observation_requires_new_full_target(self):
        logger = self._logger()
        expected = []
        for kind in SOURCE_SNAPSHOT_FIELDS:
            full = observation(kind)
            incomplete = deepcopy(full)
            if kind == SCAN:
                incomplete["complete"] = False
            elif kind == SEMANTIC:
                incomplete["error"] = "inspection failed"
            else:
                incomplete.pop("source_manifest")
            for data, status in ((full, "completed"),
                                 (full, "failed"),
                                 (full, "completed"),
                                 (incomplete, "completed"),
                                 (full, "completed"),
                                 (full, "completed")):
                self._emit(logger, kind, data, status=status)
                expected.append(data)
            rows = self._rows(kind)
            self.assertTrue(all(REFERENCE not in row["details"]
                                for row in rows[:-1]))
            self.assertEqual(rows[-1]["details"][REFERENCE],
                             reference_for(rows[-2]))
        logger.close()
        self._assert_resolved(expected)

    def test_small_observation_and_unrelated_event_stay_full(self):
        logger = self._logger()
        scan = {"complete": True, "selected_files": [], "entries": []}
        for _ in range(2):
            self._emit(logger, SCAN, scan)
            self._emit(logger, "index.empty", observation(INDEX))
        self.assertEqual([row["details"] for row in self._rows(SCAN)],
                         [scan, scan])
        # The project trace is written at checkpoints; flush the rest.
        logger.flush()
        recording = read_recording(self.root)
        self.assertEqual([event.details for event in recording.events
                          if event.event_type == "index.empty"],
                         [observation(INDEX)] * 2)

    def test_conversation_observations_are_not_compacted(self):
        logger = self._logger()
        self._emit(logger, SCAN, observation(SCAN))
        conversation = self._logger(scope="conversation",
                                    name="conversation_a.json")
        for _ in range(2):
            self._emit(conversation, SCAN, observation(SCAN))
        conversation.close()
        rows = observations(json.loads(
            conversation.readable_path.read_text(encoding="utf-8")))
        self.assertEqual([row["details"] for row in rows],
                         [observation(SCAN)] * 2)

    def test_no_additional_project_read_or_write(self):
        logger = self._logger()
        for kind in SOURCE_SNAPSHOT_FIELDS:
            data = observation(kind)
            self._emit(logger, kind, data)
            with (
                patch.object(_trace_project, "_read_object",
                             wraps=_trace_project._read_object) as read,
                patch.object(_trace_project, "atomic_write_text",
                             wraps=_trace_project.atomic_write_text) as write,
            ):
                self._emit(logger, kind, data)
                self.assertEqual(sum(call.args[0] == self.path
                                     for call in read.call_args_list), 1)
                self.assertEqual(sum(call.args[0] == self.path
                                     for call in write.call_args_list), 1)
                self.assertEqual(read.call_count, 2)
                self.assertEqual(write.call_count, 2)

    def test_disabled_trace_does_not_read_or_write(self):
        with (
            patch.object(_trace_project, "_read_object") as read,
            patch.object(_trace_project, "atomic_write_text") as write,
        ):
            self._emit(NullTraceLogger(), SCAN, observation(SCAN))
        read.assert_not_called()
        write.assert_not_called()

    def _assert_concurrent_history(self, submitted):
        """Verify each persisted target in true allocation order."""
        latest = None
        positions = dict.fromkeys(submitted, 0)
        expected = []
        for node in self._rows(SCAN):
            trace_id = node["event"]["trace_id"]
            value = submitted[trace_id][positions[trace_id]]
            positions[trace_id] += 1
            data = observation(SCAN, value)
            expected.append(data)
            if latest is not None and latest[0] == value:
                self.assertEqual(node["details"][REFERENCE],
                                 reference_for(latest[1]))
            else:
                self.assertEqual(node["details"], data)
                latest = (value, node)
        self.assertEqual(positions, {key: len(values)
                                     for key, values in submitted.items()})
        self._assert_resolved(expected)

    def test_concurrent_threads(self):
        first, second = self._logger(), self._logger()
        submitted = {first.trace_id: (1, 2, 1, 1),
                     second.trace_id: (1, 1, 2, 2)}
        barrier = Barrier(2)

        def run(logger):
            for value in submitted[logger.trace_id]:
                barrier.wait(timeout=10)
                self._emit(logger, SCAN, observation(SCAN, value))

        with ThreadPoolExecutor(max_workers=2) as pool:
            tasks = [pool.submit(run, logger) for logger in (first, second)]
            for task in tasks:
                task.result(timeout=30)
        first.close()
        second.close()
        self._assert_concurrent_history(submitted)

    def test_independent_processes(self):
        code = """
import json, sys
from pathlib import Path
from kilin.trace_logging import TraceConfig, TraceLogger
from tests.kilin.test_trace_logging__sources import observation, SCAN
root = Path(sys.argv[1])
path = root / 'logs' / 'traces' / 'project.json'
logger = TraceLogger(TraceConfig(enabled=True, output_path=path,
                                failure_policy='raise'),
                     default_directory=path.parent, project_directory=root,
                     scope='project')
try:
    for value in json.loads(sys.argv[2]):
        logger.emit(SCAN, component='fixture', data=observation(SCAN, value))
finally:
    logger.close()
print(logger.trace_id)
"""
        processes = []
        submitted = {}
        try:
            for values in ((1, 1, 2, 1), (1, 2, 2, 1)):
                process = subprocess.Popen(
                    [sys.executable, "-c", code, str(self.root),
                     json.dumps(values)], stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE, text=True,
                )
                processes.append((process, values))
            for process, values in processes:
                stdout, stderr = process.communicate(timeout=45)
                self.assertEqual(process.returncode, 0, stderr)
                submitted[stdout.strip()] = values
        finally:
            for process, _ in processes:
                if process.poll() is None:
                    process.kill()
                    process.communicate()
        self._assert_concurrent_history(submitted)

    def test_publication_failure_preserves_old_events_and_releases_lease(self):
        for policy in ("warn", "raise"):
            with self.subTest(policy=policy):
                logger = self._logger(policy=policy)
                data = observation(SCAN)
                self._emit(logger, SCAN, data)
                before = self.path.read_bytes()
                counter = self.directory / ".sequence.json"
                high = json.loads(counter.read_text("utf-8"))["last_sequence"]
                original = _trace_project.atomic_write_text

                def fail(path, content):
                    if path == self.path:
                        raise OSError("publication failure")
                    original(path, content)

                with patch.object(_trace_project, "atomic_write_text",
                                  side_effect=fail):
                    if policy == "raise":
                        with self.assertRaisesRegex(RuntimeError,
                                                    "publication failure"):
                            self._emit(logger, SCAN, data)
                    else:
                        with warnings.catch_warnings(record=True) as seen:
                            warnings.simplefilter("always", RuntimeWarning)
                            self._emit(logger, SCAN, data)
                        self.assertTrue(any("publication failure" in
                                            str(w.message) for w in seen))
                self.assertEqual(self.path.read_bytes(), before)
                state = json.loads(counter.read_text("utf-8"))
                self.assertTrue(state["incomplete"])
                self.assertEqual(state["last_sequence"], high + 1)
                logger.close()
                next_logger = self._logger()
                self._emit(next_logger, SCAN, data)
                next_logger.close()
                self.assertIn(REFERENCE, self._rows(SCAN)[-1]["details"])


if __name__ == "__main__":
    unittest.main()
