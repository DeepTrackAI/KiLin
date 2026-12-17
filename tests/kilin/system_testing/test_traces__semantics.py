"""Verify exact semantic reconstruction, integrity checks and real replay."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from copy import deepcopy
import json
import unittest

from kilin._trace_snapshots import SOURCE_SNAPSHOT_REFERENCE
from kilin.system_testing import Experiment, InvalidRecordingError
from kilin.system_testing.reference import (
    _prefix_digest, inspect_receipt, publish_receipt,
)
from kilin.system_testing.traces import read_recording
from tests.kilin.system_testing import (
    _semantic_support as writer,
    _replay_support as replay_fixtures,
)


class TestSemanticReferenceResolution(unittest.TestCase):
    """Reject malformed references rather than guessing historical state."""

    def setUp(self):
        fixture = writer.SemanticSnapshotFixture()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.fixture = fixture
        logger = fixture.fixture._logger()
        for kind in (writer.COMMITTED, writer.APPLIED, writer.RECONCILED):
            fixture._emit(logger, kind)
        logger.close()
        self.path = fixture.fixture.path
        self.original = json.loads(self.path.read_text("utf-8"))

    def _assert_invalid(self, payload, code="semantic_snapshot.reference"):
        self.path.write_text(json.dumps(payload), "utf-8")
        before = self.path.read_bytes()
        recording = read_recording(self.fixture.fixture.root)
        self.assertIn(code, {issue.code for issue in recording.issues})
        self.assertEqual(before, self.path.read_bytes())

    def test_invalid_reference_shapes_targets_and_scopes_are_blocking(self):
        cases = (
            "missing", "self", "forward", "chain", "digest", "boolean",
            "extra_key", "nonmapping", "mixed", "mixed_source_reference",
            "superseded", "failed_target", "failed_reference",
            "changed_target", "duplicate_target", "duplicate_current",
            "missing_manifest", "null_manifest", "invalid_target",
            "unknown_event", "observed_reference", "wrong_turn",
            "target_turn", "reference_error", "target_trace_error",
        )
        for case in cases:
            with self.subTest(case=case):
                payload = deepcopy(self.original)
                first, second, third = writer.semantic_nodes(payload)
                reference = third["details"][writer.REFERENCE]
                if case == "missing":
                    reference["sequence"] = 999999
                elif case == "self":
                    reference["sequence"] = third["event"]["sequence"]
                elif case == "forward":
                    reference["sequence"] = third["event"]["sequence"] + 1
                elif case == "chain":
                    reference["sequence"] = second["event"]["sequence"]
                elif case == "digest":
                    reference["sha256"] = "0" * 64
                elif case == "boolean":
                    reference["sequence"] = True
                elif case == "extra_key":
                    reference["extra"] = True
                elif case == "nonmapping":
                    third["details"][writer.REFERENCE] = "invalid"
                elif case == "mixed":
                    third["details"]["source_organization"] = {}
                elif case == "mixed_source_reference":
                    third["details"][SOURCE_SNAPSHOT_REFERENCE] = {}
                elif case == "superseded":
                    second["details"] = deepcopy(first["details"])
                elif case == "failed_target":
                    first["event"]["status"] = "failed"
                elif case == "failed_reference":
                    third["event"]["status"] = "failed"
                elif case == "changed_target":
                    first["details"]["source_organization"]["changed"] = True
                elif case == "duplicate_target":
                    second["event"]["sequence"] = first["event"]["sequence"]
                elif case == "duplicate_current":
                    second["event"]["sequence"] = third["event"]["sequence"]
                elif case == "missing_manifest":
                    first["details"].pop("source_organization")
                elif case == "null_manifest":
                    first["details"]["source_organization"] = None
                elif case == "invalid_target":
                    first["event"]["event_type"] = "unrelated.event"
                elif case == "unknown_event":
                    third["event"]["event_type"] = "unrelated.event"
                elif case == "observed_reference":
                    third["event"]["event_type"] = writer.OBSERVED
                elif case == "wrong_turn":
                    third["event"]["turn_id"] = "turn_fixture"
                elif case == "target_turn":
                    first["event"]["turn_id"] = "turn_fixture"
                elif case == "reference_error":
                    third["details"]["error"] = "failed"
                elif case == "target_trace_error":
                    first["details"]["trace_error"] = "failed"
                # A turn-correlated node outside a turn is rejected by the
                # structural decoder before reference resolution is reached.
                code = ("hierarchy.invalid" if case == "wrong_turn" else
                        "semantic_snapshot.reference")
                self._assert_invalid(payload, code)

    def test_conversation_reference_cannot_use_a_project_manifest(self):
        fixture = self.fixture.fixture
        logger = fixture._logger(scope="conversation",
                                 name="conversation_a.json")
        self.fixture._emit(logger, writer.APPLIED)
        logger.close()
        payload = json.loads(logger.readable_path.read_text("utf-8"))
        node, = writer.semantic_nodes(payload)
        compact = writer.semantic_nodes(self.original)[1]
        node["details"] = deepcopy(compact["details"])
        logger.readable_path.write_text(json.dumps(payload), "utf-8")
        recording = read_recording(fixture.root)
        self.assertIn("semantic_snapshot.reference",
                      {issue.code for issue in recording.issues})

    def test_group_reference_cannot_be_an_indirect_manifest_target(self):
        fixture = self.fixture.fixture
        logger = fixture._logger()
        for kind in (writer.OBSERVED, writer.OBSERVED, writer.APPLIED):
            self.fixture._emit(logger, kind)
        logger.close()
        payload = json.loads(self.path.read_text("utf-8"))
        first, compact, applied = writer.semantic_nodes(payload)[-3:]
        self.assertNotIn(SOURCE_SNAPSHOT_REFERENCE, first["details"])
        self.assertIn(SOURCE_SNAPSHOT_REFERENCE, compact["details"])
        applied["details"][writer.REFERENCE]["sequence"] = (
            compact["event"]["sequence"])
        self._assert_invalid(payload)

    def test_span_completion_cannot_contain_a_semantic_reference(self):
        logger = self.fixture.fixture._logger()
        with logger.span("gui.source_organization.apply", component="test"):
            pass
        logger.close()
        payload = json.loads(self.path.read_text("utf-8"))
        compact = writer.semantic_nodes(self.original)[1]["details"]
        completions = [node for session in payload["sessions"].values()
                       for node in session.get("operations", {}).values()
                       if node.get("completion", {}).get("event_type") ==
                       writer.APPLIED]
        self.assertEqual(len(completions), 1)
        completions[0]["result"] = deepcopy(compact)
        self._assert_invalid(payload)


class TestSemanticSnapshotInspection(unittest.TestCase):
    """Compare full and compact real engine histories before replay."""

    def setUp(self):
        fixture = replay_fixtures.ReplayFixture()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.fixture = fixture
        self.workspace = fixture.experiment.workspace.with_name(
            "semantic_original")
        fixture.engine.rename_project(self.workspace.name)
        self.assertEqual(fixture.engine.session.project.root, self.workspace)
        fixture.fixture.workspace = self.workspace
        fixture.original.root = self.workspace
        fixture.experiment = Experiment(self.workspace)
        fixture.original.experiment = fixture.experiment
        self.path = self.workspace / "logs/traces/project.json"
        self.report = fixture.original._record_semantic_edit()

    def test_semantic_receipt_replay_and_full_recording_equivalence(self):
        fixture = self.fixture
        payload = json.loads(self.path.read_text("utf-8"))
        nodes = writer.semantic_nodes(payload)
        compact = [node for node in nodes
                   if writer.REFERENCE in node["details"]]
        self.assertTrue(compact)
        self.assertTrue(any(node["event"]["event_type"] == writer.APPLIED
                            for node in compact))
        published = publish_receipt(self.workspace, self.report, [])
        receipt_before = published.read_bytes()
        status = inspect_receipt(self.workspace, self.report)["status"]
        original = replay_fixtures._snapshot(self.workspace)
        with fixture._model():
            replay = fixture.experiment.replay(fixture.target)
        self.assertTrue(replay.validation.valid, replay.validation.issues)
        self.assertEqual(replay.operation_count, len(self.report.operations))
        self.assertEqual(original,
                         replay_fixtures._snapshot(self.workspace))
        self.assertEqual(
            (self.workspace / "source_manifest.json").read_bytes(),
            (fixture.target / "source_manifest.json").read_bytes(),
        )
        comparison = fixture.experiment.compare(fixture.target)
        self.assertTrue(comparison.complete, comparison.data["alignment"])
        full = deepcopy(payload)
        by_sequence = {event.sequence: event for event in self.report.events}
        for node in writer.semantic_nodes(full):
            node["details"] = deepcopy(
                by_sequence[node["event"]["sequence"]].details)
        self.assertLess(len(json.dumps(payload)), len(json.dumps(full)))
        self.path.write_text(json.dumps(full), "utf-8")
        expanded = fixture.experiment.validate()
        self.assertEqual(expanded, self.report)
        self.assertEqual(_prefix_digest(expanded.events, len(expanded.events)),
                         _prefix_digest(self.report.events,
                                        len(self.report.events)))
        self.assertEqual(inspect_receipt(self.workspace, expanded)["status"],
                         status)
        self.assertEqual(published.read_bytes(), receipt_before)

    def test_noop_apply_preserves_full_gui_result_and_current_inspection(self):
        fixture = self.fixture
        fixture.engine.resume_project(str(self.workspace))
        preview = fixture._semantic("preview")
        self.assertFalse(preview["changed"])
        response = fixture._semantic("apply", preview_id=preview["preview_id"])
        self.assertFalse(response["changed"])
        self.assertNotIn(writer.REFERENCE, response)
        self.assertIn("source_organization", response)
        fixture.engine.close()
        report = fixture.experiment.validate()
        self.assertTrue(report.valid, report.issues)
        applied = [event for event in report.events
                   if event.event_type == writer.APPLIED][-1]
        for field in ("source_organization", "inspection", "changed",
                      "revision", "sha256", "trace_error"):
            self.assertEqual(applied.details[field], response[field], field)
        payload = json.loads(self.path.read_text("utf-8"))
        raw = [node for node in writer.semantic_nodes(payload)
               if node["event"]["event_type"] == writer.APPLIED][-1]
        self.assertIn(writer.REFERENCE, raw["details"])
        self.assertEqual(report.events[:len(self.report.events)],
                         self.report.events)

    def test_retired_rebind_request_blocks_replay_without_changes(self):
        payload = json.loads(self.path.read_text("utf-8"))
        changed = 0

        def add_retired_option(value):
            nonlocal changed
            if isinstance(value, dict):
                if value.get("operation") == "preview":
                    value["rebind"] = False
                    changed += 1
                for item in value.values():
                    add_retired_option(item)
            elif isinstance(value, list):
                for item in value:
                    add_retired_option(item)

        add_retired_option(payload)
        self.assertGreater(changed, 0)
        self.path.write_text(json.dumps(payload), "utf-8")
        before = replay_fixtures._snapshot(self.workspace)
        report = self.fixture.experiment.validate()
        self.assertFalse(report.valid)
        with self.assertRaises(InvalidRecordingError):
            self.fixture.experiment.replay(self.fixture.target)
        self.assertFalse(self.fixture.target.exists())
        self.assertEqual(before, replay_fixtures._snapshot(self.workspace))

    def test_corrupt_reference_blocks_replay_and_creates_no_destination(self):
        payload = json.loads(self.path.read_text("utf-8"))
        for node in writer.semantic_nodes(payload):
            if writer.REFERENCE in node["details"]:
                node["details"][writer.REFERENCE]["sha256"] = "0" * 64
                break
        else:
            self.fail("Real producer did not compact its semantic result.")
        self.path.write_text(json.dumps(payload), "utf-8")
        before = replay_fixtures._snapshot(self.workspace)
        report = self.fixture.experiment.validate()
        self.assertFalse(report.valid)
        self.assertIn("semantic_snapshot.reference",
                      {issue.code for issue in report.issues})
        with self.assertRaises(InvalidRecordingError):
            self.fixture.experiment.timeline()
        with self.assertRaises(InvalidRecordingError):
            self.fixture.experiment.replay(self.fixture.target)
        self.assertFalse(self.fixture.target.exists())
        self.assertEqual(replay_fixtures._snapshot(self.workspace), before)


if __name__ == "__main__":
    unittest.main()
