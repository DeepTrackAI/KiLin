"""Verify source snapshot references in recorded workspace histories."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kilin import rag
from kilin._trace_snapshots import SOURCE_SNAPSHOT_FIELDS
from kilin.gui.engine import ChatEngine
from kilin.gui._paths import PREFERENCES_ENVIRONMENT
from kilin.system_testing import Experiment, InvalidRecordingError
from kilin.system_testing.reference import inspect_receipt, publish_receipt
from kilin.system_testing.traces import read_recording
from tests.kilin._llm_fakes import fake_llm
from tests.kilin.system_testing import _trace_support as writer_tests

REFERENCE = writer_tests.REFERENCE
SCAN = writer_tests.SCAN
INDEX = writer_tests.INDEX
SEMANTIC = writer_tests.SEMANTIC


class TestSourceReferenceResolution(unittest.TestCase):
    """Reject invalid source references without repairing the trace."""

    def setUp(self):
        fixture = writer_tests.SourceSnapshotFixture()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.fixture = fixture
        logger = fixture._logger()
        fixture._emit(logger, INDEX, writer_tests.observation(INDEX))
        for _ in range(3):
            fixture._emit(logger, SCAN, writer_tests.observation(SCAN))
        logger.close()
        self.original = fixture._raw()
        self.path = fixture.path

    def _write(self, payload):
        self.path.write_text(json.dumps(payload), encoding="utf-8")

    def _assert_invalid(self):
        before = self.path.read_bytes()
        recording = read_recording(self.fixture.root)
        self.assertIn("source_snapshot.reference",
                      {issue.code for issue in recording.issues})
        self.assertEqual(before, self.path.read_bytes())

    def test_reference_corruption_is_blocking(self):
        cases = ("missing", "self", "forward", "chain", "wrong_kind",
                 "digest", "boolean", "extra_key", "nonmapping", "mixed",
                 "superseded", "failed_target", "failed_reference",
                 "changed_target", "duplicate_target", "duplicate_current",
                 "incomplete_target", "incomplete_reference", "no_target",
                 "unsupported_event", "wrong_turn")
        for case in cases:
            with self.subTest(case=case):
                payload = deepcopy(self.original)
                first, second, third = writer_tests.observations(payload,
                                                                  SCAN)
                other, = writer_tests.observations(payload, INDEX)
                reference = third["details"][REFERENCE]
                if case == "missing":
                    reference["sequence"] = 1
                elif case == "self":
                    reference["sequence"] = third["event"]["sequence"]
                elif case == "forward":
                    reference["sequence"] = third["event"]["sequence"] + 1
                elif case == "chain":
                    reference["sequence"] = second["event"]["sequence"]
                elif case == "wrong_kind":
                    reference["sequence"] = other["event"]["sequence"]
                elif case == "digest":
                    reference["sha256"] = "0" * 64
                elif case == "boolean":
                    reference["sequence"] = True
                elif case == "extra_key":
                    reference["extra"] = True
                elif case == "nonmapping":
                    third["details"][REFERENCE] = "invalid"
                elif case == "mixed":
                    third["details"]["entries"] = []
                elif case == "superseded":
                    second["details"] = deepcopy(first["details"])
                elif case == "failed_target":
                    first["event"]["status"] = "failed"
                elif case == "failed_reference":
                    third["event"]["status"] = "failed"
                elif case == "changed_target":
                    first["details"]["entries"][0]["size_bytes"] += 1
                elif case == "duplicate_target":
                    other["event"]["sequence"] = first["event"]["sequence"]
                elif case == "duplicate_current":
                    other["event"]["sequence"] = third["event"]["sequence"]
                elif case == "incomplete_target":
                    first["details"]["complete"] = False
                elif case == "incomplete_reference":
                    third["details"]["complete"] = False
                elif case == "no_target":
                    first["details"] = deepcopy(second["details"])
                elif case == "unsupported_event":
                    third["event"]["event_type"] = "index.empty"
                elif case == "wrong_turn":
                    # A turn-correlated operation at project level is itself
                    # malformed. The missing target must also block later
                    # references to the same full observation.
                    first["event"]["turn_id"] = "turn_fixture"
                self._write(payload)
                self._assert_invalid()

    def test_conversation_reference_cannot_use_project_target(self):
        logger = self.fixture._logger(scope="conversation",
                                      name="conversation_a.json")
        full = writer_tests.observation(SCAN)
        self.fixture._emit(logger, SCAN, full)
        logger.close()
        payload = json.loads(logger.readable_path.read_text("utf-8"))
        node, = writer_tests.observations(payload, SCAN)
        first = writer_tests.observations(self.original, SCAN)[0]
        for field in SOURCE_SNAPSHOT_FIELDS[SCAN]:
            node["details"].pop(field)
        node["details"][REFERENCE] = writer_tests.reference_for(first)
        logger.readable_path.write_text(json.dumps(payload), "utf-8")
        self._assert_invalid()


class TestSourceSnapshotInspection(unittest.TestCase):
    """Validate real engine openings, replay and publication fingerprints."""

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.workspace = self.root / "sources_original"
        self.target = self.root / "sources_replay"
        self.path = self.workspace / "logs" / "traces" / "project.json"
        self.events = []
        for patcher in (
            patch.dict(os.environ, {
                PREFERENCES_ENVIRONMENT: str(self.root / "preferences.json"),
            }),
            patch.object(rag, "choose_backend", return_value="mlx"),
            patch.object(rag, "create_llm", side_effect=fake_llm),
            patch.object(rag, "ChatSession",
                         side_effect=writer_tests._chat_model),
            patch.object(rag, "EmbeddingSession",
                         side_effect=writer_tests._embedding_model),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.engine = ChatEngine(self.root, self.events.append,
                                 trace_enabled=True)
        self.addCleanup(self.engine.close)
        folder = self.root / "library"
        folder.mkdir()
        for i in range(12):
            (folder / f"source_{i:02d}.txt").write_text(
                f"Synthetic source {i} reports a calibration result.\n",
                encoding="utf-8",
            )
        self.engine.open_project([str(folder)], "writing",
                                 str(self.workspace))
        self.assertEqual(self.events[-1]["event"], "opened", self.events)
        self.engine.close()
        self.experiment = Experiment(self.workspace)

    def _resume(self):
        self.engine.resume_project(str(self.workspace))
        self.assertEqual(self.events[-1]["event"], "opened", self.events)
        self.engine.close()

    def _raw(self):
        return json.loads(self.path.read_text("utf-8"))

    def _report(self):
        report = self.experiment.validate()
        self.assertTrue(report.valid, report.issues)
        return report

    def _full_payload(self, payload, report):
        """Expand an in-memory copy to the equivalent legacy raw format."""
        by_sequence = {event.sequence: event for event in report.events}
        full = deepcopy(payload)
        for node in writer_tests.observations(full):
            sequence = node["event"]["sequence"]
            node["details"] = deepcopy(by_sequence[sequence].details)
        return full

    def test_opening_receipt_replay_and_full_snapshot_equivalence(self):
        published = self._report()
        receipt = publish_receipt(self.workspace, published, [])
        receipt_before = receipt.read_bytes()
        first = self._raw()
        self._resume()
        self._resume()
        payload = self._raw()
        # Appending diagnostics never rewrites the published event nodes.
        for node in writer_tests.observations(first):
            self.assertIn(node, writer_tests.observations(payload))
        for kind in SOURCE_SNAPSHOT_FIELDS:
            rows = writer_tests.observations(payload, kind)
            self.assertIn(REFERENCE, rows[-1]["details"], kind)
            self.assertNotIn(REFERENCE, rows[0]["details"], kind)
        before = writer_tests._snapshot(self.workspace)
        report = self._report()
        self.assertEqual(inspect_receipt(self.workspace, report)["status"],
                         "inspection_only")
        self.assertEqual(receipt_before, receipt.read_bytes())
        self.assertEqual(writer_tests._snapshot(self.workspace), before)
        replay = self.experiment.replay(self.target)
        self.assertTrue(replay.validation.valid, replay.validation.issues)
        self.assertEqual(replay.operation_count, len(report.operations))
        self.assertEqual(replay.differences, ())
        comparison = self.experiment.compare(self.target)
        self.assertTrue(comparison.complete, comparison.data["alignment"])
        self.assertEqual(writer_tests._snapshot(self.workspace), before)
        full = self._full_payload(payload, report)
        compact_bytes = len(json.dumps(payload, indent=2, ensure_ascii=False)
                            .encode("utf-8"))
        full_bytes = len(json.dumps(full, indent=2, ensure_ascii=False)
                         .encode("utf-8"))
        self.assertLess(compact_bytes, full_bytes)
        self.path.write_text(json.dumps(full), encoding="utf-8")
        legacy = self._report()
        self.assertEqual(legacy, report)
        self.assertEqual(inspect_receipt(self.workspace, legacy)["status"],
                         "inspection_only")
        self.assertEqual(receipt_before, receipt.read_bytes())

    def test_reference_opened_later_with_other_defaults(self):
        """Replay a reference that a later KíLín only opened and closed.

        A later version has other effective defaults. In the run of
        0.1.0b4-7 this rejected the reference of experiment 020.
        """
        publish_receipt(self.workspace, self._report(), [])
        later = patch("kilin.gui.engine._router_models_by_backend",
                      return_value={"mlx": "a later default"})
        with later:
            self._resume()
            self._resume()
        report = self._report()
        self.assertEqual(inspect_receipt(self.workspace, report)["status"],
                         "inspection_only")
        replay = self.experiment.replay(self.target)
        self.assertTrue(replay.validation.valid, replay.validation.issues)
        self.assertEqual(replay.operation_count, 6)
        self.assertTrue(self.experiment.compare(self.target).complete)
        # A session that works with the other settings is still rejected.
        source = self.root / "extra.txt"
        source.write_text("Additional synthetic evidence.\n", "utf-8")
        with later:
            self.engine.resume_project(str(self.workspace))
            self.engine.add_project_sources([str(source)])
            self.engine.close()
            self._resume()
        report = self.experiment.validate()
        self.assertEqual({issue.message for issue in report.issues},
                         {"Persistent settings changed between openings."})
        with self.assertRaises(InvalidRecordingError):
            self.experiment.replay(self.root / "second_replay")

    def test_source_change_creates_new_snapshots(self):
        self._resume()
        previous = self._report()
        source = self.root / "extra.txt"
        source.write_text("Additional synthetic evidence.\n", "utf-8")
        self.engine.resume_project(str(self.workspace))
        self.engine.add_project_sources([str(source)])
        self.engine.close()
        self._resume()
        report = self._report()
        scan = [event.details for event in report.events
                if event.event_type == SCAN]
        self.assertNotIn("extra.txt", scan[0]["selected_files"])
        self.assertIn("extra.txt", scan[-1]["selected_files"])
        self.assertEqual(report.events[:len(previous.events)],
                         previous.events)
        rows = writer_tests.observations(self._raw(), SCAN)
        self.assertNotIn(REFERENCE, rows[-2]["details"])
        self.assertEqual(rows[-1]["details"][REFERENCE],
                         writer_tests.reference_for(rows[-2]))
        self.assertTrue(self.experiment.replay(self.target).validation.valid)

    def test_bad_reference_blocks_validation_timeline_and_replay(self):
        self._resume()
        self._resume()
        original = self._raw()
        for kind in SOURCE_SNAPSHOT_FIELDS:
            with self.subTest(kind=kind):
                payload = deepcopy(original)
                rows = writer_tests.observations(payload, kind)
                rows[-1]["details"][REFERENCE]["sha256"] = "0" * 64
                self.path.write_text(json.dumps(payload), "utf-8")
                before = writer_tests._snapshot(self.workspace)
                report = self.experiment.validate()
                self.assertFalse(report.valid)
                self.assertIn("source_snapshot.reference",
                              {issue.code for issue in report.issues})
                with self.assertRaises(InvalidRecordingError):
                    self.experiment.timeline()
                with self.assertRaises(InvalidRecordingError):
                    self.experiment.replay(self.target)
                self.assertFalse(self.target.exists())
                self.assertEqual(writer_tests._snapshot(self.workspace),
                                 before)


if __name__ == "__main__":
    unittest.main()
