"""Check how a recipe verifies the files that a tool has saved."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kilin.system_testing.generation import check_output


class TestOutputCheck(unittest.TestCase):
    """Report a file that is missing, empty or not the expected one."""

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.original = Path(temporary.name) / "010_original"
        (self.original / "outputs").mkdir(parents=True)

    def test_output_coverage_rejects_linked_parent(self):
        expected = "outputs/linked/summary.md"
        linked = self.original / "outputs/linked"
        linked.mkdir()
        (self.original / expected).write_text("report", encoding="utf-8")
        summary = dict(name="generate_paper_summary", saved=expected)
        with patch.object(Path, "is_junction", autospec=True,
                          side_effect=lambda path: path == linked):
            result = check_output(
                self.original, summary, label="Q02",
                tool="generate_paper_summary", field="saved",
                expected=expected,
            )
        self.assertTrue(result[0].startswith("REVIEW:"))

    def test_output_coverage(self):
        expected = "outputs/paper_summary.md"
        (self.original / expected).write_text("report", encoding="utf-8")
        summary = dict(name="generate_paper_summary", saved=expected,
                       valid=True, template="popular_science_summary")

        def check(result):
            return check_output(
                self.original, result, label="Q02",
                tool="generate_paper_summary", field="saved",
                expected=expected, template="popular_science_summary",
                require_valid=True)

        self.assertEqual(check(summary), [
            f"Q02: verified generate_paper_summary output {expected}.",
            "Q02: no PDF output reported (Markdown checked)."])
        pdf = "outputs/paper_summary.pdf"
        self.assertEqual(check({**summary, "saved_pdf": pdf})[1],
                         "REVIEW: Q02: reported PDF is missing.")
        (self.original / pdf).write_bytes(b"%PDF")
        self.assertEqual(check({**summary, "saved_pdf": pdf})[1],
                         f"Q02: verified reported PDF file {pdf}.")
        for change in (dict(valid=False), dict(status="incomplete"),
                       dict(name="writing_check"), dict(saved=None),
                       dict(template="other")):
            with self.subTest(change=change):
                self.assertTrue(check({**summary, **change})[0].startswith(
                    "REVIEW:"))
        (self.original / expected).write_text("", encoding="utf-8")
        self.assertTrue(check(summary)[0].startswith("REVIEW:"))
