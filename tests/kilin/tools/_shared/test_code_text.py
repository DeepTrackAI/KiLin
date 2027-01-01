"""Test how code of a file is written into an answer."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import unittest

from kilin.sources import source_kinds
from kilin.tools._shared.code_text import code_block, code_in_line, is_code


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


class TestCodeBlock(unittest.TestCase):

    def test_block_has_the_lines_of_the_file(self) -> None:
        for code, shown in (
            ("    low = rows[1]\n\n    high = 2", "```\n{}\n```"),
            ("text = `low`", "```\n{}\n```"),
            ('"""\n```\nlow\n```\n"""', "````\n{}\n````"),
            ("a `````", "``````\n{}\n``````"),
        ):
            for before, behind in (("", ""), ("\n  \n", "\n\n\t\n")):
                with self.subTest(code=code, before=before):
                    self.assertEqual(code_block(f"{before}{code}{behind}"),
                                     shown.format(code))


if __name__ == "__main__":
    unittest.main()
