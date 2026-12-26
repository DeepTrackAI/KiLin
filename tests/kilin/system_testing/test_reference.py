"""Check the receipt of a published reference."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kilin.system_testing.reference import (
    _prefix_digest, inspect_receipt, publish_receipt, receipt_path,
)
from kilin.system_testing._inspection import inspection_suffix
from tests.kilin.system_testing._analysis_support import recording


class TestReferenceTools(unittest.TestCase):
    """Preserve the published prefix while allowing recorded inspection."""

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.original = Path(self.temp.name) / "010_original"
        for name in ("sources", "templates", "outputs"):
            (self.original / name).mkdir(parents=True)
        self.source = self.original / "sources" / "test.txt"
        self.source.write_text("reference", encoding="utf-8")
        self.base = ["create_project", "ask", "close_project"]
        self.tail = ["open_project", "select_conversation", "close_project"]
        self.report = recording(self.original, self.base)

    def test_missing_receipt(self):
        self.assertEqual(inspect_receipt(self.original, self.report),
                         {"status": "unavailable"})

    def test_receipt_and_append(self):
        target = publish_receipt(self.original, self.report, ["REVIEW: test"])
        self.assertEqual(target, receipt_path(self.original))
        before = target.read_bytes()
        self.assertTrue(before.endswith(b"}\n"))
        self.assertNotIn(b"\r", before)
        result = inspect_receipt(self.original, self.report)
        self.assertEqual(result["status"], "unchanged")
        self.assertEqual(result["coverage"], ["REVIEW: test"])
        extended = recording(self.original, self.base + self.tail * 2)
        result = inspect_receipt(self.original, extended)
        self.assertEqual(result["status"], "inspection_only")
        self.assertEqual(len(result["operations"]), 6)
        self.assertEqual(target.read_bytes(), before)
        with self.assertRaises(FileExistsError):
            publish_receipt(self.original, extended, [])
        self.assertEqual(target.read_bytes(), before)

    def test_finder_metadata_preserves_published_receipt(self):
        publish_receipt(self.original, self.report, [])
        for folder in ("sources", "templates", "outputs"):
            (self.original / folder / ".DS_Store").write_bytes(b"Finder")
        self.assertEqual(inspect_receipt(self.original, self.report)["status"],
                         "unchanged")

    def test_junction_artifact_rejects_receipt(self):
        linked = self.original / "outputs/linked"
        linked.mkdir()
        (linked / "private.txt").write_text("private", encoding="utf-8")
        with patch.object(Path, "is_junction", autospec=True,
                          side_effect=lambda path: path == linked):
            with self.assertRaisesRegex(ValueError, "junction"):
                publish_receipt(self.original, self.report, [])
        self.assertFalse(receipt_path(self.original).exists())

    def test_changed_artifact(self):
        publish_receipt(self.original, self.report, [])
        self.source.write_text("changed", encoding="utf-8")
        result = inspect_receipt(self.original, self.report)
        self.assertEqual(result["status"], "changed")
        self.assertEqual(result["artifacts"], ["sources/test.txt"])

    def test_changed_trace(self):
        publish_receipt(self.original, self.report, [])
        self.report.events[1].details["question"] = "changed"
        self.assertEqual(inspect_receipt(self.original, self.report)["status"],
                         "changed")

    def test_substantive_append(self):
        publish_receipt(self.original, self.report, [])
        report = recording(self.original, self.base +
                           ["open_project", "ask", "close_project"])
        self.assertEqual(inspect_receipt(self.original, report)["status"],
                         "extended")
        self.assertIsNone(inspection_suffix(report, 3))

    def test_published_part_has_to_end_with_a_closed_project(self):
        long = recording(self.original, self.base + self.tail)
        target = publish_receipt(self.original, long, [])
        data = json.loads(target.read_text(encoding="utf-8"))
        for events, operations, status in (
            (3, 3, "inspection_only"), (6, 6, "unchanged"),
            # Not closed, or the two counts belong to different places.
            (2, 2, "changed"), (4, 4, "changed"), (3, 2, "changed"),
            (4, 3, "changed"), (2, 3, "changed"), (6, 9, "changed"),
            (9, 6, "changed"),
            (0, 3, "error"), (True, 3, "error"), (3, "3", "error"),
        ):
            with self.subTest(events=events, operations=operations):
                target.write_text(json.dumps({
                    **data, "event_count": events,
                    "operation_count": operations,
                    "prefix_sha256": _prefix_digest(
                        long.events, events if events in range(7) else 6),
                }), encoding="utf-8")
                self.assertEqual(
                    inspect_receipt(self.original, long)["status"], status)

    def test_more_events_without_a_command(self):
        publish_receipt(self.original, self.report, [])
        longer = recording(self.original, self.base + ["runtime.output"])
        longer.operations.pop()
        result = inspect_receipt(self.original, longer)
        self.assertEqual((result["status"], result["message"]),
                         ("extended", "Additional diagnostic events."))

    def test_receipt_with_wrong_values(self):
        target = publish_receipt(self.original, self.report, [])
        data = json.loads(target.read_text(encoding="utf-8"))
        for changes, reason in (
            ({"format_version": 99}, "does not identify this reference"),
            ({"reference": "020_original"}, "does not identify this"),
            ({"coverage": "all"}, "Invalid publication coverage"),
            ({"artifacts": []}, "Invalid published artifact inventory"),
        ):
            with self.subTest(changes=changes):
                target.write_text(json.dumps({**data, **changes}),
                                  encoding="utf-8")
                result = inspect_receipt(self.original, self.report)
                self.assertEqual(result["status"], "error")
                self.assertIn(reason, result["message"])
        invalid = recording(self.original, self.base, valid=False)
        target.write_text(json.dumps(data), encoding="utf-8")
        self.assertEqual(inspect_receipt(self.original, invalid),
                         {"status": "not_validated"})

    def test_wrong_workspace_and_invalid_receipt(self):
        self.report.workspace = self.original.parent
        with self.assertRaises(ValueError):
            publish_receipt(self.original, self.report, [])
        receipt_path(self.original).write_text("{", encoding="utf-8")
        self.assertEqual(inspect_receipt(self.original, self.report)["status"],
                         "error")
