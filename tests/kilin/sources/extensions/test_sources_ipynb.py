"""Unit tests for JSON notebook cell extraction and provenance.

Tests use synthetic notebook JSON and never execute code cells. Of the stored
outputs, only printed text, results as text and errors become part of a source
unit. Metadata and raw cells are intentionally excluded.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import json
from pathlib import Path
import unittest

from kilin.sources.extensions import sources_ipynb
from kilin.sources.sources import SourceFile, SourceUnit
from tests.kilin.sources._support import fixture_text


def _printed(text: object, name: str = "stdout") -> dict[str, object]:
    """Return printed text in the form in which a notebook stores it."""

    return {"output_type": "stream", "name": name, "text": text}


def _shown(data: object) -> dict[str, object]:
    """Return a result with the forms in which a notebook stores it."""

    return {"output_type": "display_data", "metadata": {}, "data": data}


class TestNotebookExtraction(unittest.TestCase):
    """Verify notebook validation, visible cells, and local line ranges."""

    @staticmethod
    def _extract(cells: list[object]) -> list[SourceUnit]:
        """Extract units from a minimal synthetic notebook.

        Parameters
        ----------
        cells: list[object]
            Notebook cell objects to serialize.

        Returns
        -------
        list[SourceUnit]
            Extracted source units.

        """

        notebook = {"cells": cells}
        return sources_ipynb.extract_source_units(SourceFile(
            Path("sample.ipynb"), json.dumps(notebook)
        ))

    def test_fixture_excludes_metadata_raw_cells_and_pictures(self) -> None:
        """Index code with its printed output, and Markdown cells."""

        units = sources_ipynb.extract_source_units(SourceFile(
            Path("sample.ipynb"), fixture_text("sample.ipynb")
        ))
        self.assertEqual(
            [(unit.kind, unit.cell) for unit in units],
            [
                ("notebook_markdown", 1),
                ("notebook_code", 3),
                ("notebook_code", 5),
            ],
        )
        self.assertEqual(units[0].section, "Notebook overview")
        self.assertEqual((units[1].start_line, units[1].end_line), (1, 4))
        self.assertEqual(units[1].text, "value = 1\nprint(value)\nOutput:\n1")
        self.assertEqual((units[2].start_line, units[2].end_line), (1, 1))
        self.assertNotIn("DO NOT INDEX", "".join(unit.text for unit in units))

    def test_string_and_list_sources_are_supported(self) -> None:
        """Join string-array sources and preserve plain string sources."""

        units = self._extract([
            {"cell_type": "code", "source": ["a = 1\n", "b = 2"]},
            {"cell_type": "markdown", "source": "# Heading\nBody"},
        ])
        self.assertEqual([unit.text for unit in units],
                         ["a = 1\nb = 2", "# Heading\nBody"])
        self.assertEqual([unit.end_line for unit in units], [2, 2])
        self.assertEqual(units[1].section, "Heading")

    def test_cell_number_counts_skipped_cells(self) -> None:
        """Keep original cell indices after raw and empty cells."""

        units = self._extract([
            {"cell_type": "raw", "source": "ignored"},
            {"cell_type": "code", "source": "  \n"},
            {"cell_type": "markdown", "source": "Visible"},
        ])
        self.assertEqual(len(units), 1)
        self.assertEqual(units[0].cell, 3)

    def test_first_markdown_heading_sets_section(self) -> None:
        """Use the first visible ATX heading as a cell section label."""

        units = self._extract([
            {"cell_type": "markdown", "source":
             "Intro\n## First ##\n### Second\n"},
        ])
        self.assertEqual(units[0].section, "First")
        self.assertEqual(units[0].text,
                         "Intro\n## First ##\n### Second\n")

    def test_markdown_without_heading_has_no_section(self) -> None:
        """Leave section absent when no heading is present."""

        units = self._extract([
            {"cell_type": "markdown", "source": "Just prose."},
        ])
        self.assertIsNone(units[0].section)

    def test_empty_and_blank_cells_produce_no_units(self) -> None:
        """Skip cells with empty or whitespace-only source text."""

        units = self._extract([
            {"cell_type": "code", "source": ""},
            {"cell_type": "markdown", "source": ["  \n"]},
            {"cell_type": "code"},
        ])
        self.assertEqual(units, [])

    def test_invalid_json_and_missing_cells_are_rejected(self) -> None:
        """Translate malformed notebook roots into ValueError."""

        for text in ("{", "{}", "[]", "null", "42"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, "Invalid Jupyter"):
                    sources_ipynb.extract_source_units(
                        SourceFile(Path("broken.ipynb"), text)
                    )

    def test_non_list_cells_are_rejected(self) -> None:
        """Require the notebook cells member to be a list."""

        for cells in (None, "cells", {}, 42):
            with self.subTest(cells=cells):
                text = json.dumps({"cells": cells})
                with self.assertRaisesRegex(ValueError, "Invalid Jupyter"):
                    sources_ipynb.extract_source_units(
                        SourceFile(Path("broken.ipynb"), text)
                    )

    def test_non_object_cells_are_rejected(self) -> None:
        """Reject invalid cell records rather than skipping them."""

        for cell in (None, "cell", [], 42):
            with self.subTest(cell=cell):
                with self.assertRaisesRegex(ValueError, "Invalid Jupyter"):
                    self._extract([cell])

    def test_invalid_source_types_are_rejected(self) -> None:
        """Require code and Markdown source to be strings or string lists."""

        for source in (None, 42, {}, ["valid", 2], [None]):
            with self.subTest(source=source):
                with self.assertRaisesRegex(ValueError, "Invalid Jupyter"):
                    self._extract([
                        {"cell_type": "code", "source": source},
                    ])

    def test_malformed_cell_types_are_rejected(self) -> None:
        """Reject non-string cell types with a consistent ValueError."""

        for cell_type in (None, 7, 1.5, False, [], {}, ["code"]):
            with self.subTest(cell_type=cell_type):
                with self.assertRaisesRegex(ValueError, "Invalid Jupyter"):
                    self._extract([
                        {"cell_type": cell_type, "source": "text"},
                    ])

    def test_markdown_cell_ignores_headings_inside_code_fences(self) -> None:
        """Find the first real heading, not a comment inside a fence."""

        units = self._extract([
            {"cell_type": "markdown", "source":
             "```python\n# Fake\n```\n## Actual\nBody\n"},
            {"cell_type": "markdown", "source":
             "~~~text\n# Still fake\n~~~\n"},
            {"cell_type": "markdown", "source":
             "````\n# Fake\n```\n# Still fake\n"},
        ])
        self.assertEqual([unit.section for unit in units],
                         ["Actual", None, None])
        self.assertEqual([unit.cell for unit in units], [1, 2, 3])

    def test_unknown_cell_type_is_ignored(self) -> None:
        """Ignore unrecognized but hashable cell types."""

        units = self._extract([
            {"cell_type": "raw", "source": "raw"},
            {"cell_type": "unknown", "source": "unknown"},
            {"cell_type": "code", "source": "answer = 42"},
        ])
        self.assertEqual(len(units), 1)
        self.assertEqual(units[0].cell, 3)

    def test_empty_notebook_has_no_units(self) -> None:
        """Return no units for a valid notebook with no cells."""

        self.assertEqual(self._extract([]), [])


class TestNotebookOutputs(unittest.TestCase):
    """Read what a cell has printed together with its code."""

    def _assert_read(self, outputs: object, expected: str | None) -> None:
        """Compare the output read below a line of code, or None for none."""

        code = "bake(loaves)"
        units = TestNotebookExtraction._extract([
            {"cell_type": "code", "source": code, "outputs": outputs},
        ])
        self.assertEqual([unit.text for unit in units], [
            code if expected is None else f"{code}\nOutput:\n{expected}"
        ])

    def test_output_stands_below_the_code_of_its_cell(self) -> None:
        """Keep both in one unit, and the line numbers of the code."""

        for source, output in (
            ("loss = 14.6\nprint(loss, 'g')", "14.6 g\n"),
            (["loss = 14.6\n", "print(loss, 'g')\n"], ["14.6 ", "g"]),
        ):
            with self.subTest(source=source):
                units = TestNotebookExtraction._extract([
                    {"cell_type": "markdown", "source": "# Loaves",
                     "outputs": [_printed("not of a code cell")]},
                    {"cell_type": "code", "source": source,
                     "outputs": [_printed(output)]},
                ])
                self.assertEqual(
                    [(unit.kind, unit.cell, unit.start_line, unit.end_line)
                     for unit in units],
                    [("notebook_markdown", 1, 1, 1),
                     ("notebook_code", 2, 1, 4)],
                )
                self.assertEqual(
                    units[1].text,
                    "loss = 14.6\nprint(loss, 'g')\nOutput:\n14.6 g",
                )

    def test_printed_text_results_and_errors_are_read(self) -> None:
        """Keep their order, and begin a result or an error on a new line."""

        error = {"output_type": "error", "ename": "KeyError",
                 "evalue": "'rye'", "traceback": ["Traceback", "line 3"]}
        for outputs, expected in (
            ([_printed("\n  rye\n\nwheat\n\n")], "  rye\n\nwheat"),
            ([_shown({"text/html": "<b>2</b>", "text/plain": ["1 \n", "2"]})],
             "1\n2"),
            # Of a picture, the line of text that stands for it is read.
            ([_shown({"image/png": "iVBORw0KGgo=", "text/plain": "<Figure>"})],
             "<Figure>"),
            ([error], "KeyError: 'rye'"),
            ([{**error, "evalue": ""}], "KeyError"),
            ([_printed("first"), _shown({"text/plain": "second"}),
              _printed("third\n"), error],
             "first\nsecond\nthird\nKeyError: 'rye'"),
            # A program can print one line in several pieces.
            ([_printed("1, "), _printed("2, "), _printed("warning", "stderr"),
              _printed("3")], "1, 2,\n3"),
        ):
            with self.subTest(expected=expected):
                self._assert_read(outputs, expected)

    def test_other_outputs_leave_the_code_as_it_is(self) -> None:
        """Leave out warnings, widgets, and what has no text or no form."""

        widget = {"application/vnd.jupyter.widget-view+json": {},
                  "text/plain": "  0%|          | 0/9 [00:00<?, ?it/s]"}
        for outputs in (
            [_printed("UserWarning: The oven is cold.\n", "stderr")],
            [_shown(widget)], [_shown({"image/png": "iVBORw0KGgo="})],
            [_printed(" \n\n")], [],
            # Outputs of another form do not make the notebook unreadable.
            None, "text", 4, {"text": "text"}, [None], ["text"], [[]], [{}],
            [{"text": "text"}], [{"output_type": ["stream"], "text": "text"}],
            [_printed(None)], [_printed(4)], [_printed({"a": "b"})],
            [_shown(None)], [_shown(["text/plain"])],
            [_shown({"text/plain": None})],
            [_shown({"text/plain": {"a": "b"}})], [{"output_type": "error"}],
        ):
            with self.subTest(outputs=outputs):
                self._assert_read(outputs, None)

    def test_only_the_last_state_of_a_line_is_read(self) -> None:
        """Leave out colors, and what a program has written over."""

        for outputs, expected in (
            ([_printed("\x1b[1;31mtoo dry\x1b[0m\n")], "too dry"),
            ([_printed("  0%|  |\r 50%|# |\r100%|##|\nbaked\r\n")],
             "100%|##|\nbaked"),
            ([_printed("\r 50%"), _printed("\r100%"), _printed("\n")],
             "100%"),
        ):
            with self.subTest(expected=expected):
                self._assert_read(outputs, expected)

    def test_long_output_keeps_its_beginning_and_its_end(self) -> None:
        """Count all outputs of a cell, and cut at the ends of lines."""

        limit = sources_ipynb._MAX_OUTPUT_CHARACTERS
        self.assertEqual(limit, 3000)
        self._assert_read([_printed("-" * limit)], "-" * limit)
        # 300 lines of 15 characters: 93 fit into half of the limit.
        lines = [f"loaf {number}: 812 g" for number in range(100, 400)]
        expected = "\n".join([
            *lines[:93], "[… 1,825 characters left out …]", *lines[-93:],
        ])
        self._assert_read([_printed("\n".join(lines))], expected)
        self._assert_read([
            _printed("\n".join(lines[:150])),
            _shown({"text/plain": "\n".join(lines[150:])}),
        ], expected)
        # A line that is too long by itself is cut inside.
        self._assert_read(
            [_printed("a" * 2500 + "b" * 2500)], "a" * 1500
            + "\n[… 2,000 characters left out …]\n" + "b" * 1500,
        )

    def test_half_of_an_emoji_in_an_output_is_replaced(self) -> None:
        """Keep the text in a form that can be saved."""

        self._assert_read([_printed("\ud83d\ude00 \ud83d baked")],
                          "\U0001f600 \ufffd baked")


if __name__ == "__main__":
    unittest.main()
