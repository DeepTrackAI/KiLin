"""Verify the independent format authorities and safe reader rejection.

No model, GUI, or existing user workspace is needed for these checks.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import kilin
from kilin import trace_logging
from kilin._trace_project import TRACE_FORMAT_VERSION, write_project_trace
from kilin.conversation_format import conversation_state
from kilin.system_testing import analysis, comparison, reference
from kilin.system_testing import replay_management, traces
from kilin.workspace import SOURCE_MANIFEST_VERSION, _read_records
from kilin.workspace import _write_records
from tests.kilin.system_testing._trace_support import _trace_events


_INVALID_VERSIONS = (True, False, 1.0, "1", None, 0, 2)


class TestFormatVersions(unittest.TestCase):
    """Use declared format generations instead of permissive equality."""

    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()

    def test_public_trace_version_matches_the_writer(self):
        path = self.root / "conversation.json"
        logger = kilin.TraceLogger(
            kilin.TraceConfig(enabled=True, output_path=path),
            default_directory=self.root,
        )
        logger.close()
        self.assertIn("TRACE_FORMAT_VERSION", kilin.__all__)
        self.assertEqual(kilin.TRACE_FORMAT_VERSION, TRACE_FORMAT_VERSION)
        self.assertEqual(trace_logging.TRACE_FORMAT_VERSION,
                         TRACE_FORMAT_VERSION)
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["trace_format_version"], TRACE_FORMAT_VERSION)
        for invalid in _INVALID_VERSIONS:
            with self.subTest(version=invalid):
                damaged = dict(payload, trace_format_version=invalid)
                path.write_text(json.dumps(damaged), encoding="utf-8")
                before = path.read_bytes()
                with self.assertRaisesRegex(ValueError, "trace format"):
                    kilin.TraceLogger(
                        kilin.TraceConfig(enabled=True, output_path=path),
                        default_directory=self.root,
                    )
                self.assertEqual(path.read_bytes(), before)
        # Failed reopening must release the conversation ownership lock.
        path.write_text(json.dumps(payload), encoding="utf-8")
        reopened = kilin.TraceLogger(
            kilin.TraceConfig(enabled=True, output_path=path),
            default_directory=self.root,
        )
        reopened.close()

    def test_conversation_state_rejects_explicit_bad_versions(self):
        state_only = {}
        conversation_state(state_only, create=True)
        self.assertEqual(conversation_state(state_only), {})
        for invalid in _INVALID_VERSIONS:
            with self.subTest(version=invalid):
                payload = dict(state_only, trace_format_version=invalid)
                before = deepcopy(payload)
                with self.assertRaisesRegex(ValueError, "trace format"):
                    conversation_state(payload)
                with self.assertRaisesRegex(ValueError, "trace format"):
                    conversation_state(payload, create=True)
                self.assertEqual(payload, before)

    def test_shared_trace_does_not_overwrite_invalid_generation(self):
        path = self.root / "project.json"
        metadata = {
            "trace_format_version": TRACE_FORMAT_VERSION,
            "sequence_scope": "project", "trace_scope": "project",
        }
        write_project_trace(path, "a", {}, metadata)
        original = json.loads(path.read_text(encoding="utf-8"))
        for invalid in (*_INVALID_VERSIONS, "missing"):
            with self.subTest(version=invalid):
                changed = dict(original, trace_format_version=invalid)
                if invalid == "missing":
                    del changed["trace_format_version"]
                path.write_text(json.dumps(changed), encoding="utf-8")
                before = path.read_bytes()
                with self.assertRaisesRegex(OSError, "trace format"):
                    write_project_trace(path, "b", {}, metadata)
                self.assertEqual(path.read_bytes(), before)
        path.unlink()
        with self.assertRaisesRegex(ValueError, "trace format"):
            write_project_trace(path, "b", {}, {})
        self.assertFalse(path.exists())

    def test_system_testing_rejects_incompatible_trace_before_decoding(self):
        for invalid in _INVALID_VERSIONS:
            with self.subTest(version=invalid):
                payload = {
                    "trace_format_version": invalid,
                    "trace_scope": "project", "sequence_scope": "project",
                    "sessions": None,
                }
                recording = traces.Recording(self.root)
                traces._document(recording, "logs/traces/project.json",
                                 payload)
                self.assertEqual([i.code for i in recording.issues],
                                 ["trace.format"])
                self.assertEqual(recording.events, [])
                with self.assertRaisesRegex(ValueError, "trace format"):
                    list(_trace_events(payload))
        self.assertEqual(list(_trace_events({
            "trace_format_version": TRACE_FORMAT_VERSION,
            "sequence_scope": "project", "sessions": {},
        })), [])

    def test_timing_analysis_rejects_declared_bad_versions(self):
        """Retain headerless timing fixtures but reject incompatible traces."""

        from assets.trace_benchmark import read_trace_operations

        path = self.root / "timing.json"
        for payload in ({"sessions": {}}, {
            "trace_format_version": TRACE_FORMAT_VERSION, "sessions": {},
        }):
            path.write_text(json.dumps(payload), encoding="utf-8")
            self.assertEqual(read_trace_operations(path, "run"), [])
        for invalid in _INVALID_VERSIONS:
            with self.subTest(version=invalid):
                path.write_text(json.dumps({
                    "trace_format_version": invalid, "sessions": None,
                }), encoding="utf-8")
                before = path.read_bytes()
                with self.assertRaisesRegex(ValueError, "trace format"):
                    read_trace_operations(path, "run")
                self.assertEqual(path.read_bytes(), before)

    def test_managed_source_manifest_round_trip_and_strict_versions(self):
        path = self.root / "sources.json"
        self.assertEqual(SOURCE_MANIFEST_VERSION, 2)
        _write_records(path, [])
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {
            "version": SOURCE_MANIFEST_VERSION, "sources": [],
        })
        self.assertEqual(_read_records(path), [])
        for invalid in (True, False, 2.0, "2", None, 0, 1, 3, "missing"):
            with self.subTest(version=invalid):
                data = {"version": invalid, "sources": []}
                if invalid == "missing":
                    del data["version"]
                path.write_text(json.dumps(data), encoding="utf-8")
                before = path.read_bytes()
                with self.assertRaisesRegex(ValueError, "format version"):
                    _read_records(path)
                self.assertEqual(path.read_bytes(), before)

    def test_comparison_report_loader_uses_own_generation(self):
        path = self.root / "example_comparison.json"
        payload = {k: {} for k in (
            "summary", "original", "replayed", "files", "final_state",
            "embedding_evaluation",
        )}
        self.assertEqual(comparison.COMPARISON_FORMAT_VERSION, 2)
        payload.update(format_version=comparison.COMPARISON_FORMAT_VERSION,
                       alignment={"status": "complete"}, operations=[],
                       report_issues=[])
        for side in ("original", "replayed"):
            payload[side].update(event_count=0, event_counts={})
        path.write_text(json.dumps(payload), encoding="utf-8")
        self.assertEqual(analysis.load_report(path), payload)
        # Comparison reports have an independent format generation.
        for invalid in (True, False, 1, 1.0, 2.0, "1", "2", None, 0, 3,
                        "missing"):
            with self.subTest(version=invalid):
                data = dict(payload, format_version=invalid)
                if invalid == "missing":
                    del data["format_version"]
                path.write_text(json.dumps(data), encoding="utf-8")
                before = path.read_bytes()
                with self.assertRaisesRegex(
                        ValueError, "format version; regenerate"):
                    analysis.load_report(path)
                self.assertEqual(path.read_bytes(), before)
        # Exercise the same loader with a nonempty independent inventory.
        for side in ("original", "replayed"):
            payload[side].update(event_count=2, event_counts={"ask": 2})
        path.write_text(json.dumps(payload), encoding="utf-8")
        self.assertEqual(analysis.load_report(path), payload)
        for side in ("original", "replayed"):
            for missing in (True, False):
                with self.subTest(side=side, missing_counts=missing):
                    data = deepcopy(payload)
                    if missing:
                        del data[side]["event_counts"]
                    else:
                        data[side]["event_counts"] = {"ask": 3}
                    path.write_text(json.dumps(data), encoding="utf-8")
                    before = path.read_bytes()
                    with self.assertRaisesRegex(
                            ValueError,
                            "independent event counts; regenerate"):
                        analysis.load_report(path)
                    self.assertEqual(path.read_bytes(), before)

    def test_receipts_validate_independent_generations(self):
        original = self.root / "example_original"
        original.mkdir()
        replayed = self.root / "example_replay"
        (replayed / "logs").mkdir(parents=True)
        ref_path = reference.receipt_path(original)
        replay_path = replayed / "logs/system_testing_execution.json"
        for invalid in _INVALID_VERSIONS:
            with self.subTest(version=invalid):
                ref_path.write_text(json.dumps({
                    "format_version": invalid, "reference": original.name,
                }), encoding="utf-8")
                replay_path.write_text(json.dumps({
                    "format_version": invalid, "status": "completed",
                }), encoding="utf-8")
                before = ref_path.read_bytes(), replay_path.read_bytes()
                self.assertEqual(reference.inspect_receipt(original, Mock())[
                    "status"], "error")
                self.assertEqual(replay_management.execution_provenance(
                    replayed, Mock())['status'], "error")
                self.assertEqual((ref_path.read_bytes(),
                                  replay_path.read_bytes()), before)


if __name__ == "__main__":
    unittest.main()
