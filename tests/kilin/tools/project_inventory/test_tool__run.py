"""Test what the inventory counts and lists for a question.

The first folder of a path is the one that the user added to the project;
the counts are of the folders in it.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from kilin.tools import ToolRequest
from kilin.tools.project_inventory import tool
from tests.kilin.tools._shared._support import chunk, tool_context

SIZES = {
    "lab/mri/a.pdf": 3 * 2**20, "lab/mri/b.pdf": 5_000, "lab/mri/c.md": 20,
    "lab/eeg/a.pdf": 2 * 2**30, "lab/eeg/fit.R": 0, "lab/readme.md": 100,
    "notes": 7,
}


class TestInventory(unittest.TestCase):

    def setUp(self) -> None:
        """Prepare seven files, two of them without text."""

        self.context = tool_context(
            chunks=[
                chunk(f"{name}-{part}", "Text", path=name)
                for name in SIZES if name not in ("lab/mri/b.pdf", "notes")
                for part in range(2)
            ],
            source_files=lambda: {
                Path(name): size for name, size in SIZES.items()
            },
            progress=Mock(), done=Mock(), trace_turn_id=None,
            trace=SimpleNamespace(emit=Mock()),
        )

    def _run(self, question, **settings):
        """Answer a question about the files.

        Parameters
        ----------
        question: str
            The question.
        **settings
            Settings of the tool.

        Returns
        -------
        ToolResult
            The answer.

        """

        return tool.run(tool.InventorySettings(**settings),
                        ToolRequest(question, question), self.context)

    def test_counts(self) -> None:
        result = self._run("How many files are in this project?")
        self.assertEqual(result.summary["files"], 7)
        self.assertEqual(result.summary["searchable_files"], 5)
        self.assertEqual(result.summary["unsearchable_files"],
                         ["lab/mri/b.pdf", "notes"])
        self.assertEqual(result.summary["types"],
                         {".pdf": 3, ".md": 2, ".r": 1, "": 1})
        self.assertEqual(result.summary["folders"],
                         {"mri": 3, "eeg": 2, "": 2})
        self.assertIn("- PDF: 3", result.answer)
        self.assertIn("- mri: 3 (2 PDF, 1 Markdown)", result.answer)
        self.assertIn("- b.pdf", result.answer)
        self.assertNotIn("a.pdf", result.answer)
        self.assertEqual(result.evidence, ())

    def test_files_of_a_type_and_a_folder(self) -> None:
        for question, names in (
            ("List the PDFs", ["eeg/a.pdf", "mri/a.pdf", "b.pdf"]),
            ("Which PDFs are in mri?", ["mri/a.pdf", "b.pdf"]),
            ("What is in eeg?", ["eeg/a.pdf", "fit.R"]),
            ("List the R files", ["fit.R"]),
            ("List the notebooks", []),
        ):
            with self.subTest(question=question):
                result = self._run(question)
                self.assertEqual(result.summary["selected"], len(names))
                listed = result.answer.split(f"**{len(names)} ")[-1]
                self.assertEqual([
                    line[2:].split(" (")[0] for line in listed.splitlines()
                    if line.startswith("- ")
                ], names)

    def test_sizes_and_parts(self) -> None:
        answer = self._run("List all files").answer
        for text in ("mri/a.pdf (2 parts, 3.0 MB)", "4.9 kB)",
                     "eeg/a.pdf (2 parts, 2.0 GB)", "c.md (2 parts, 20 B)",
                     "fit.R (2 parts)"):
            with self.subTest(text=text):
                self.assertIn(text, answer)

    def test_limits(self) -> None:
        answer = self._run("List all files", max_listed=2,
                           max_folders=1).answer
        self.assertIn("5 more", answer)
        self.assertIn("2 more", answer)
        self.assertNotIn("- eeg: ", answer)

    def test_files_that_cannot_be_read(self) -> None:
        result = self._run("Which files could not be read?")
        self.assertTrue(result.summary["asked_about_unreadable"])
        self.assertEqual(result.summary["selected"], 2)
        self.assertEqual(result.answer.count("b.pdf"), 1)

    def test_project_that_can_be_read(self) -> None:
        self.context.source_files = lambda: {}
        self.context.chunks = [chunk("a", "Text", path="a.md")]
        result = self._run("How many files are there?")
        self.assertEqual(result.summary["files"], 1)
        self.assertNotIn("a.md", result.answer)
        self.assertEqual(result.summary["folders"], {"": 1})


if __name__ == "__main__":
    unittest.main()
