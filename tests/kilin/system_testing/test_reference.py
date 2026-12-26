"""Check the receipt of a published reference."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kilin.system_testing.reference import (
    inspect_receipt, publish_receipt, receipt_path,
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

    def test_wrong_workspace_and_invalid_receipt(self):
        self.report.workspace = self.original.parent
        with self.assertRaises(ValueError):
            publish_receipt(self.original, self.report, [])
        receipt_path(self.original).write_text("{", encoding="utf-8")
        self.assertEqual(inspect_receipt(self.original, self.report)["status"],
                         "error")
