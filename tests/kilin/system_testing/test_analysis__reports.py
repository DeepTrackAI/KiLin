"""Test read-only discovery of existing system-testing comparison reports.

Use native-format snapshots in temporary directories, rather than replaying
experiments or mocking the report validation contract.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kilin.system_testing.analysis import discover_reports
from kilin.system_testing.comparison import COMPARISON_FORMAT_VERSION
from tests.kilin.system_testing._analysis_support import report


class TestDiscoverReports(unittest.TestCase):
    """Verify report discovery without changing the stored observations."""

    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.report = report()

    def _write(self, stem: str, data: dict) -> Path:
        """Save a comparison snapshot under its native report filename."""

        path = self.root / f"{stem}_comparison.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def test_valid_reports_are_loaded_in_sorted_order(self) -> None:
        second = deepcopy(self.report)
        second["summary"]["questions"] = 2
        paths = (self._write("z", second), self._write("a", self.report))
        before = {path: path.read_bytes() for path in paths}
        reports, errors = discover_reports(str(self.root))
        self.assertEqual(list(reports), ["a", "z"])
        self.assertEqual(reports, {"a": self.report, "z": second})
        self.assertEqual(errors, {})
        self.assertEqual({path: path.read_bytes() for path in paths}, before)

    def test_invalid_reports_are_isolated(self) -> None:
        self._write("valid", self.report)
        (self.root / "broken_comparison.json").write_text(
            "{not JSON", encoding="utf-8",
        )
        old = dict(self.report, format_version=COMPARISON_FORMAT_VERSION + 1)
        self._write("unsupported", old)
        incomplete = deepcopy(self.report)
        incomplete["original"]["event_count"] = 3
        self._write("incomplete", incomplete)
        for section in ("performance", "expected_event_differences"):
            self._write(section, {key: value for key, value
                                  in self.report.items() if key != section})
        reports, errors = discover_reports(self.root)
        self.assertEqual(reports, {"valid": self.report})
        self.assertEqual(list(errors), [
            "broken", "expected_event_differences", "incomplete",
            "performance", "unsupported"])
        self.assertTrue(errors["broken"])
        self.assertIn("event counts", errors["incomplete"])
        self.assertIn("format version", errors["unsupported"])
        for section in ("performance", "expected_event_differences"):
            self.assertEqual(errors[section],
                             f"Invalid report section: {section}")

    def test_unreadable_report_is_isolated(self) -> None:
        self._write("valid", self.report)
        blocked = self._write("blocked", self.report)
        read_text = Path.read_text

        def read(path, *args, **kwargs):
            """Simulate a read failure without platform permissions."""

            if path == blocked:
                raise PermissionError("Report unreadable")
            return read_text(path, *args, **kwargs)

        with patch.object(Path, "read_text", read):
            reports, errors = discover_reports(self.root)
        self.assertEqual(reports, {"valid": self.report})
        self.assertEqual(errors, {"blocked": "Report unreadable"})

    def test_unrelated_files_are_ignored(self) -> None:
        self._write("valid", self.report)
        for name in ("unrelated.json", "comparison.json", "notes.md",
                     "backup_comparison.json.bak"):
            (self.root / name).write_text("not a report", encoding="utf-8")
        self.assertEqual(discover_reports(self.root),
                         ({"valid": self.report}, {}))

    def test_nested_reports_are_not_discovered(self) -> None:
        nested = self.root / "nested"
        nested.mkdir()
        (nested / "hidden_comparison.json").write_text(
            json.dumps(self.report), encoding="utf-8",
        )
        self.assertEqual(discover_reports(self.root), ({}, {}))
        self.assertEqual(discover_reports(nested),
                         ({"hidden": self.report}, {}))

    def test_empty_directory_returns_empty_mappings(self) -> None:
        self.assertEqual(discover_reports(self.root), ({}, {}))

    def test_invalid_directory_is_rejected(self) -> None:
        file = self._write("valid", self.report)
        for path in (file, self.root / "missing"):
            with self.subTest(path=path):
                with self.assertRaisesRegex(ValueError, "real directory"):
                    discover_reports(path)


if __name__ == "__main__":
    unittest.main()
