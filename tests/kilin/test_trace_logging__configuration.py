"""Exercise compact project configuration recording and failure boundaries."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
import json
from threading import Barrier
import unittest
from unittest.mock import patch
import warnings

from kilin import _trace_project
from kilin._trace_configuration import (
    CONFIGURATION_CONTENT_REFERENCE,
    CONFIGURATION_EVENT,
    configuration_content_bytes,
    configuration_content_reference,
)
from kilin.system_testing.traces import read_recording
from kilin.trace_logging import NullTraceLogger, TraceConfig, TraceLogger
from tests.kilin.system_testing._trace_support import (
    _configuration,
    ConfigurationRecordingFixture,
    _observations,
)


class TestConfigurationRecording(ConfigurationRecordingFixture):
    """Verify event identity, equivalence and publication across writers."""

    def test_change_and_restore_across_logger_runs(self):
        submitted = self._record_change_and_restore()
        changed = _configuration(self.root, 2)
        rows = self._nodes()
        self.assertEqual(len(rows), 6)
        for full, reference, expected in (
            (0, 1, self.config), (2, 3, changed), (4, 5, self.config),
        ):
            self.assertEqual(rows[full]["details"], expected)
            self.assertEqual(rows[reference]["details"],
                             configuration_content_reference(
                                 rows[full]["event"]["sequence"],
                                 configuration_content_bytes(expected),
                                 expected["behavior"]["project"],
                             ))
        self.assertNotEqual(rows[0]["event"]["trace_id"],
                            rows[1]["event"]["trace_id"])
        self.assertIn("span_id", rows[1]["event"])
        self._assert_ordered_observations(submitted)

    def test_json_order_and_type_sensitive_comparison(self):
        logger = self._logger()
        self._emit(logger)
        reordered = dict(reversed(list(self.config.items())))
        reordered["profile"] = {"thinking": False, "temperature": 0.0}
        self._emit(logger, reordered)
        self.assertIn(CONFIGURATION_CONTENT_REFERENCE,
                      self._nodes()[-1]["details"])
        for value in (1.0, True, 1):
            changed = _configuration(self.root, value)
            self._emit(logger, changed)
            self.assertEqual(self._nodes()[-1]["details"], changed)
        reversed_list = deepcopy(self.config)
        reversed_list["search_depth"].reverse()
        self._emit(logger, reversed_list)
        self.assertEqual(self._nodes()[-1]["details"], reversed_list)

    def test_all_setting_groups_and_historical_path_are_significant(self):
        logger = self._logger()
        for key in self.config:
            with self.subTest(key=key):
                self._emit(logger)
                changed = deepcopy(self.config)
                if key == "behavior":
                    changed[key]["project"] += "-renamed"
                elif isinstance(changed[key], list):
                    changed[key].append(99)
                else:
                    changed[key]["extra"] = "changed"
                self._emit(logger, changed)
                if key == "behavior":
                    node = self._nodes()[-1]
                    self.assertIn(CONFIGURATION_CONTENT_REFERENCE,
                                  node["details"])
                    self.assertEqual(node["details"]["project"],
                                     changed["behavior"]["project"])
                    recording = read_recording(self.root)
                    self.assertFalse(recording.issues, recording.issues)
                    self.assertEqual(recording.events[-1].details, changed)
                else:
                    self.assertEqual(self._nodes()[-1]["details"], changed)

    def test_relocated_paths_reuse_one_complete_snapshot_across_runs(self):
        expected = []
        for project in (str(self.root), "../KíLín moved", None,
                        "C:\\workspace\\copy", str(self.root)):
            logger = self._logger()
            data = deepcopy(self.config)
            data["behavior"]["project"] = project
            self._emit(logger, data)
            expected.append(data)
            logger.close()
        rows = self._nodes()
        first = rows[0]
        encoded = configuration_content_bytes(expected[0])
        self.assertEqual(first["details"], expected[0])
        for row, data in zip(rows[1:], expected[1:]):
            self.assertEqual(row["details"], configuration_content_reference(
                first["event"]["sequence"], encoded,
                data["behavior"]["project"],
            ))
        recording = read_recording(self.root)
        self.assertFalse(recording.issues, recording.issues)
        observations = [event for event in recording.events
                        if event.event_type == CONFIGURATION_EVENT]
        self.assertEqual([event.details for event in observations], expected)
        self.assertEqual([event.metadata for event in observations],
                         [node["event"] for node in rows])
        self._assert_recording_identity()

    def test_missing_path_and_other_settings_are_not_relocated(self):
        logger = self._logger()
        incomplete = deepcopy(self.config)
        del incomplete["behavior"]["project"]
        self._emit(logger, incomplete)
        explicit_null = deepcopy(self.config)
        explicit_null["behavior"]["project"] = None
        self._emit(logger, explicit_null)
        self.assertEqual(self._nodes()[-1]["details"], explicit_null)
        self._emit(logger, incomplete)
        self.assertEqual(self._nodes()[-1]["details"], incomplete)
        for key, value in (("prompt", "changed"), ("extra", "new")):
            with self.subTest(key=key):
                self._emit(logger)
                changed = deepcopy(self.config)
                changed["behavior"]["project"] = "renamed"
                changed["behavior"][key] = value
                self._emit(logger, changed)
                self.assertEqual(self._nodes()[-1]["details"], changed)
        self._emit(logger)
        changed = deepcopy(self.config)
        changed["behavior"]["project"] = "renamed"
        changed["extra"] = {"project": "independent path"}
        self._emit(logger, changed)
        self.assertEqual(self._nodes()[-1]["details"], changed)

    def test_relocated_reference_uses_one_project_read_and_write(self):
        logger = self._logger()
        self._emit(logger)
        changed = deepcopy(self.config)
        changed["behavior"]["project"] = "relocated"
        with (
            patch.object(_trace_project, "_read_object",
                         wraps=_trace_project._read_object) as read,
            patch.object(_trace_project, "atomic_write_text",
                         wraps=_trace_project.atomic_write_text) as write,
        ):
            self._emit(logger, changed)
        self.assertIn(CONFIGURATION_CONTENT_REFERENCE,
                      self._nodes()[-1]["details"])
        self.assertEqual(sum(call.args[0] == self.path
                             for call in read.call_args_list), 1)
        self.assertEqual(sum(call.args[0] == self.path
                             for call in write.call_args_list), 1)
        self.assertEqual(read.call_count, 2)
        self.assertEqual(write.call_count, 2)

    def test_small_relocated_payload_remains_full(self):
        logger = self._logger()
        minimal = {key: {} for key in self.config}
        minimal["behavior"]["project"] = "a"
        self._emit(logger, minimal)
        minimal["behavior"]["project"] = "b"
        self._emit(logger, minimal)
        self.assertEqual(self._nodes()[-1]["details"], minimal)

    def test_small_unchanged_payload_remains_full(self):
        logger = self._logger()
        minimal = {key: {} for key in self.config}
        minimal["behavior"]["project"] = "a"
        self._emit(logger, minimal)
        self._emit(logger, minimal)
        self.assertEqual(self._nodes()[-1]["details"], minimal)

    def test_concurrent_relocation_references_keep_each_observed_path(self):
        first, second = self._logger(), self._logger()
        self._emit(first)
        barrier = Barrier(2)

        def run(logger, prefix):
            for number in range(3):
                data = deepcopy(self.config)
                data["behavior"]["project"] = f"{prefix}/{number}"
                barrier.wait(timeout=10)
                self._emit(logger, data)

        with ThreadPoolExecutor(max_workers=2) as pool:
            tasks = [pool.submit(run, logger, prefix)
                     for logger, prefix in ((first, "first"),
                                            (second, "second"))]
            for task in tasks:
                task.result(timeout=30)
        first.close()
        second.close()
        rows = self._nodes()
        target = rows[0]["event"]["sequence"]
        for node in rows[1:]:
            self.assertEqual(node["details"][CONFIGURATION_CONTENT_REFERENCE]
                             ["sequence"], target)
        recording = read_recording(self.root)
        self.assertFalse(recording.issues, recording.issues)
        for logger, paths in ((first, [str(self.root)] +
                               [f"first/{i}" for i in range(3)]),
                              (second, [f"second/{i}" for i in range(3)])):
            actual = [event.details["behavior"]["project"]
                      for event in recording.events
                      if event.event_type == CONFIGURATION_EVENT
                      and event.metadata["trace_id"] == logger.trace_id]
            self.assertEqual(actual, paths)
        self._assert_recording_identity()

    def test_separate_workspaces_and_conversation_traces(self):
        logger = self._logger()
        self._emit(logger)
        conversation = self._logger(name="conversation_a.json",
                                    scope="conversation")
        self._emit(conversation)
        self._emit(conversation)
        conversation.close()
        stored = _observations(json.loads(
            conversation.readable_path.read_text("utf-8")
        ))
        self.assertEqual([node["details"] for node in stored],
                         [self.config, self.config])
        other = self.root / "other"
        directory = other / "logs" / "traces"
        directory.mkdir(parents=True)
        (other / "profile.ini").touch()
        with_logger = TraceLogger(
            TraceConfig(enabled=True, output_path=directory / "project.json"),
            default_directory=directory, project_directory=other,
            scope="project",
        )
        try:
            self._emit(with_logger)
            stored = _observations(json.loads(
                with_logger.readable_path.read_text("utf-8")
            ))
            self.assertEqual(stored[0]["details"], self.config)
        finally:
            with_logger.close()

    def test_one_project_read_and_write_per_observation(self):
        logger = self._logger()
        self._emit(logger)
        with (
            patch.object(_trace_project, "_read_object",
                         wraps=_trace_project._read_object) as read,
            patch.object(_trace_project, "atomic_write_text",
                         wraps=_trace_project.atomic_write_text) as write,
        ):
            self._emit(logger)
        self.assertEqual(sum(call.args[0] == self.path
                             for call in read.call_args_list), 1)
        self.assertEqual(sum(call.args[0] == self.path
                             for call in write.call_args_list), 1)
        self.assertEqual(read.call_count, 2)
        self.assertEqual(write.call_count, 2)

    def test_threaded_publication(self):
        self._assert_ordered_observations(self._record_threaded())

    def test_independent_process_publication(self):
        self._assert_ordered_observations(self._record_processes())

    def test_failed_publication_preserves_snapshot_and_recording_health(self):
        for policy in ("warn", "raise"):
            with self.subTest(policy=policy):
                logger = self._logger(policy)
                self._emit(logger)
                before = self.path.read_bytes()
                counter = self.directory / ".sequence.json"
                high = json.loads(counter.read_text("utf-8"))["last_sequence"]
                original = _trace_project.atomic_write_text

                def fail(path, content):
                    if path == self.path:
                        raise OSError("simulated publication failure")
                    original(path, content)

                with patch.object(_trace_project, "atomic_write_text",
                                  side_effect=fail):
                    if policy == "raise":
                        with self.assertRaisesRegex(RuntimeError,
                                                    "publication failure"):
                            self._emit(logger)
                    else:
                        with warnings.catch_warnings(record=True) as seen:
                            warnings.simplefilter("always", RuntimeWarning)
                            self._emit(logger)
                        self.assertTrue(any("publication failure" in
                                            str(w.message) for w in seen))
                self.assertEqual(self.path.read_bytes(), before)
                state = json.loads(counter.read_text("utf-8"))
                self.assertTrue(state["incomplete"])
                self.assertEqual(state["last_sequence"], high + 1)
                logger.close()
                # A new writer can acquire the lease after the failure.
                next_logger = self._logger()
                self._emit(next_logger)
                next_logger.close()
                self.assertIn(CONFIGURATION_CONTENT_REFERENCE,
                              self._nodes()[-1]["details"])

    def test_disabled_trace_performs_no_configuration_io(self):
        with (
            patch.object(_trace_project, "_read_object") as read,
            patch.object(_trace_project, "atomic_write_text") as write,
        ):
            self._emit(NullTraceLogger())
        read.assert_not_called()
        write.assert_not_called()
        self.assertFalse(self.path.exists())


if __name__ == "__main__":
    unittest.main()
