"""Test that each row of a table is a sentence of its own, with its header.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
import unittest

from kilin.chunking import chunk_source_units
from kilin.sources._tables import with_table_parts
from kilin.sources.sources import SourceUnit
from kilin.tools._shared.sentences import split_sentences
from tests.kilin.tools._shared._pdf_support import pdf_chunk
from tests.kilin.tools._shared._support import chunk

HEADER = "Variable | Control | Treated"
TABLE = f"""{HEADER}
Women |  |
Age | 45.2 | 47.1
Men |  |
Age | 50.2 | 51.1
"""


class TestRowsOfTables(unittest.TestCase):

    def test_rows_have_their_header_and_place(self) -> None:
        text = f"We weighed all mice in\n\n{TABLE}\nthe laboratory of Ada."
        passage = pdf_chunk("a", text, page=3, line=5)
        found = split_sentences([passage])
        self.assertEqual([(s.line, s.text, s.header) for s in found], [
            (5, "We weighed all mice in", None),
            (7, HEADER, ""),
            (9, "Age | 45.2 | 47.1", f"{HEADER} / Women"),
            (11, "Age | 50.2 | 51.1", f"{HEADER} / Men"),
            # Nothing goes on across a table, also with a small letter.
            (13, "the laboratory of Ada.", None),
        ])
        for sentence in found:
            self.assertIs(sentence.chunk, passage)
            self.assertTrue(
                text[sentence.source_offset:].startswith(sentence.text[:4])
            )

    def test_headings_of_groups_count_their_words(self) -> None:
        passage = pdf_chunk("a", TABLE, page=3)
        self.assertEqual(
            [s.text for s in split_sentences([passage], min_words=1)],
            [HEADER, "Women | |", "Age | 45.2 | 47.1", "Men | |",
             "Age | 50.2 | 51.1"],
        )

    def test_repeated_rows_are_there_once(self) -> None:
        rest = f"Table 1. Age of the …\n{HEADER}\nMen |  |\nHeight | 1.7 | 1.8"
        other = "Variable | Mice | Rats\nAge | 45.2 | 47.1"
        found = split_sentences([
            pdf_chunk("a", f"Table 1. Age of the women and men.\n\n{TABLE}",
                      page=3),
            pdf_chunk("b", f"{rest}\n\n{other}\n", page=3, line=9),
        ])
        self.assertEqual([s.text for s in found], [
            "Age of the women and men.", HEADER, "Age | 45.2 | 47.1",
            "Age | 50.2 | 51.1", "Height | 1.7 | 1.8",
            # The same row below another header is another one.
            "Variable | Mice | Rats", "Age | 45.2 | 47.1",
        ])

    def test_a_table_ends_the_sentence_of_the_page_before(self) -> None:
        for top in ("", "Table 2. Age in years.\n\n",
                    # Without a full stop, the caption could go on.
                    "Table 2. Age in years\n\n"):
            for table in (TABLE, "age | 45.2 | 47.1\nsize | 1.7 | 1.8\n"):
                with self.subTest(top=top, table=table):
                    found = [s.text for s in split_sentences([
                        pdf_chunk("a", "All of the mice were in the", page=3),
                        pdf_chunk("b", f"{top}{table}\nhouse of the animals.",
                                  page=4),
                    ])]
                    self.assertEqual(found[0], "All of the mice were in the")
                    self.assertEqual(found[-1], "house of the animals.")
                    rows = [text for text in found if "|" in text]
                    self.assertEqual(rows, [
                        " ".join(row.split()) for row in table.splitlines()
                        if not row.endswith("|")
                    ])

    def test_text_that_begins_after_a_table_is_whole(self) -> None:
        found = split_sentences([
            chunk("a", f"The mice are old.\n\n{TABLE}"),
            chunk("b", "x is the age of the mice.", line=9),
        ])
        self.assertEqual(found[-1].text, "x is the age of the mice.")

    def test_note_that_goes_on_below_the_part_with_the_table(self) -> None:
        text = (
            f"Table 1. Age.\n\n{TABLE}\nThe age of all of the mice in this "
            "table is given in weeks, and that of the rats\n\nin months.\n\n"
            + "The mice were small, and the rats were large. " * 9
        )
        page = with_table_parts(SourceUnit(
            Path("a.pdf"), text, start_line=1,
            end_line=len(text.splitlines()), kind="pdf_page",
            section="Page 3",
        ))
        passages = chunk_source_units(
            [page], count_tokens=lambda text: len(text.split()),
            target_tokens=60, max_tokens=90, overlap_tokens=0,
        )
        self.assertEqual(len(passages), 2)
        self.assertIn(
            "The age of all of the mice in this table is given in weeks, and "
            "that of the rats in months.",
            [sentence.text for sentence in split_sentences(passages)],
        )

    def test_rows_of_a_markdown_table(self) -> None:
        found = split_sentences([chunk(
            "a", "These are the means:\n| Month | Mean |\n|---|---|\n"
            "| May | 7.9 |\n",
        )])
        self.assertEqual([(s.line, s.text, s.header) for s in found], [
            (1, "These are the means:", None),
            (2, "| Month | Mean |", ""),
            (4, "| May | 7.9 |", "| Month | Mean |"),
        ])

    def test_captions_with_a_bar_are_no_rows(self) -> None:
        text = ("Fig. 4 | Changes of the cells with age.\nScale bars, 5 µm.\n"
                "\nThe cells of the mice were small.")
        found = split_sentences([pdf_chunk("a", text, page=1)])
        self.assertEqual([s.header for s in found], [None] * 3)


if __name__ == "__main__":
    unittest.main()
