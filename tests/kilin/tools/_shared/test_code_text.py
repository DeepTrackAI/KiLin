"""Test how code of a file is written into an answer."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import unittest

from kilin.sources import source_kinds
from kilin.tools._shared.code_text import code_in_line, is_code


class TestKinds(unittest.TestCase):

    def test_code_of_every_reader(self) -> None:
        named = {value for name, value in vars(source_kinds).items()
                 if name.isupper() and isinstance(value, str)}
        self.assertGreater(len(named), 20)
        for kind in (*named, "notebook_code", "json_key", "json_file",
                     "html_element", "html_file"):
            with self.subTest(kind=kind):
                self.assertTrue(is_code(kind))

    def test_what_is_no_code(self) -> None:
        for kind in (None, "", "text", "text_paragraph", "pdf_page",
                     "markdown_section", "notebook_markdown",
                     "extracted_text", "python"):
            with self.subTest(kind=kind):
                self.assertFalse(is_code(kind))


class TestCodeInLine(unittest.TestCase):

    def test_marks_around_code(self) -> None:
        for code, shown in (
            ("rows[1] * 2", "`rows[1] * 2`"),
            ("a `b` c", "``` a `b` c ```"),
            ("``both``", "``` ``both`` ```"),
            ("a ``` b ` c", "```` a ``` b ` c ````"),
        ):
            with self.subTest(code=code):
                self.assertEqual(code_in_line(code), shown)


if __name__ == "__main__":
    unittest.main()
