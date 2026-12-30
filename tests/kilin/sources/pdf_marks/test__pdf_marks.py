"""Unit tests for the rule that tells marks apart from the text of a paper."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from types import SimpleNamespace
import unittest

from kilin.sources.pdf_marks import (
    MARKS_KIND, Mark, PageText, TextBox, authors_passages, authors_text,
    marks_text, split_marks, take_out_marks,
)

_LINE = "The ferry left at noon, and the harbour was quiet.\n"
_COPY = "Copy for the harbour office"


def _at(x: float, y: float, text: str, width: float = 200) -> TextBox:
    """Return a line of text in the usual direction."""

    return TextBox((((x, y, x + width, y + 10), f"{text}\n"),))


def _turned(
    text: str, x: float = 580, y: float = 300, length: float = 200,
    direction: int = 270,
) -> TextBox:
    """Return a line of text that goes up or down."""

    return TextBox((((x, y, x + 10, y + length), f"{text}\n"),), direction)


def _page(*boxes: TextBox, lines: int = 30, width: float = 612) -> PageText:
    """Return a page with a paragraph and other text boxes."""

    body = TextBox(tuple(
        ((72, 660 - 15 * number, 540, 670 - 15 * number), _LINE)
        for number in range(lines)
    ))
    return PageText(width, 792, (body, *boxes) if lines else boxes)


def _split(*pages: PageText) -> tuple[list[str], list[Mark]]:
    """Return what is left of the pages behind their paragraph."""

    left, marks = take_out_marks(pages)
    return [
        page.text.removeprefix(_LINE * 30).strip() for page in left
    ], marks


class TestTurnedMarks(unittest.TestCase):

    def test_text_at_the_edge_of_several_pages(self) -> None:
        for box in (_turned(_COPY), _turned(_COPY, x=20, direction=90)):
            with self.subTest(direction=box.direction):
                self.assertEqual(
                    _split(_page(), _page(box), _page(), _page(box)),
                    ([""] * 4, [Mark(_COPY, (2, 4))]),
                )

    def test_side_can_change_with_each_page(self) -> None:
        left, right = _turned(_COPY, x=20), _turned(_COPY)
        self.assertEqual(
            _split(_page(left), _page(right)),
            (["", ""], [Mark(_COPY, (1, 2))]),
        )

    def test_text_that_stands_twice_on_a_page_counts_once(self) -> None:
        both = (_turned(_COPY, y=100), _turned(_COPY, y=500))
        self.assertEqual(
            _split(_page(*both), _page(*both)),
            (["", ""], [Mark(_COPY, (1, 2))]),
        )
        self.assertEqual(
            _split(_page(*both), _page()),
            ([f"{_COPY}\n\n{_COPY}", ""], []),
        )

    def test_several_marks_keep_their_order(self) -> None:
        first, second = _turned(_COPY), _turned("Section B", x=20)
        self.assertEqual(
            _split(_page(first), _page(first, second), _page(second)),
            ([""] * 3, [Mark(_COPY, (1, 2)), Mark("Section B", (2, 3))]),
        )

    def test_lines_of_a_box_are_one_text(self) -> None:
        box = TextBox((
            ((580, 300, 588, 500), "Copy for the\n"),
            ((571, 300, 579, 500), "harbour \u200boffice\n"),
        ), 270)
        self.assertEqual(
            _split(_page(box), _page(box)),
            (["", ""], [Mark("Copy for the harbour office", (1, 2))]),
        )

    def test_text_on_one_page_stays(self) -> None:
        """Keep the number that a preprint has at its edge."""

        self.assertEqual(
            _split(_page(_turned("tides:2601.00001 [sea] 1 Jan 2026")),
                   _page()),
            (["tides:2601.00001 [sea] 1 Jan 2026", ""], []),
        )

    def test_label_of_an_axis_stays(self) -> None:
        label = "Height of the tide"
        for name, boxes in {
            "in the text": [_turned(label, x=80)] * 2,
            "at the edge, at another height on each page": [
                _turned(label, x=40, y=300), _turned(label, x=40, y=330),
            ],
        }.items():
            with self.subTest(place=name):
                self.assertEqual(
                    _split(*(_page(box) for box in boxes)),
                    ([label, label], []),
                )

    def test_wider_lines_do_not_move_the_edge(self) -> None:
        """Take the width of most lines, not that of a table."""

        wide = _at(20, 700, "a table that is wider than all of the text", 580)
        self.assertEqual(
            _split(_page(wide, _turned(_COPY)), _page(_turned(_COPY)))[1],
            [Mark(_COPY, (1, 2))],
        )

    def test_short_texts_do_not_move_the_edge(self) -> None:
        """Do not take the numbers of a drawing for the text."""

        page = _page(*(_at(15, 700 - 15 * number, "40 or 50", 15)
                       for number in range(30)), _turned(_COPY, x=40))
        self.assertEqual(_split(page, page)[1], [Mark(_COPY, (1, 2))])

    def test_edge_of_pages_with_a_few_lines(self) -> None:
        """Keep a label beside the few long lines of a drawing."""

        pages = [_page(
            *(_at(200, 400 - 15 * row, _LINE.strip()) for row in range(lines)),
            _turned("Height of the tide", x=100), lines=0,
        ) for lines in (9, 10)]
        self.assertEqual(_split(*pages)[1], [])
        self.assertEqual(len(_split(*pages, pages[0])[1]), 1)

    def test_edge_of_pages_without_text(self) -> None:
        """Know a stamp on a scan, but not the label of a drawing."""

        for x, marks in (
            (10, 1), (51, 1), (52, 0), (540, 0), (551, 1), (590, 1),
        ):
            with self.subTest(x=x):
                box = _turned(_COPY, x=x)
                self.assertEqual(
                    len(_split(*[_page(box, lines=0)] * 2)[1]), marks,
                )


class TestMarksAcrossThePage(unittest.TestCase):

    @staticmethod
    def _across(size: float, direction: int = 45) -> TextBox:
        """Return slanting text that is as wide as a part of the page."""

        return TextBox(((
            (100, 200, 100 + size * 612, 200 + size * 792), "DRAFT\n",
        ),), direction)

    def test_text_on_half_of_the_pages(self) -> None:
        box = self._across(0.5)
        self.assertEqual(
            _split(_page(box), _page(), _page(box), _page()),
            ([""] * 4, [Mark("DRAFT", (1, 3), True)]),
        )
        self.assertEqual(
            _split(_page(box), _page(), _page(box), _page(), _page())[1], [],
        )
        self.assertEqual(_split(_page(box))[1], [])

    def test_text_that_also_stands_above_the_pages(self) -> None:
        """Take the same words as a head of the pages out with it."""

        page = _page(_at(72, 760, "Draft"), self._across(0.5))
        self.assertEqual(
            _split(page, page), (["", ""], [Mark("DRAFT", (1, 2), True)]),
        )

    def test_words_that_the_table_has(self) -> None:
        """Tell that they stand across the page, not at its edge."""

        words = "ARTICLE IN PRESS"
        slanting = self._across(0.5)
        slanting = slanting._replace(lines=((slanting.lines[0][0], words),))
        for boxes in ([slanting], [_at(72, 760, words), slanting]):
            with self.subTest(boxes=len(boxes)):
                self.assertEqual(
                    _split(_page(*boxes), _page(*boxes)),
                    (["", ""], [Mark(words, (1, 2), True)]),
                )

    def test_small_slanting_label_stays(self) -> None:
        for size, marks in ((0.19, 0), (0.21, 1)):
            box = self._across(size)
            with self.subTest(size=size):
                self.assertEqual(len(_split(*[_page(box)] * 2)[1]), marks)

    def test_long_label_stays(self) -> None:
        """Expect a watermark to be wide and high, and to slant."""

        for name, place, direction in (
            ("steep", (200, 50, 300, 750), 75),
            ("flat", (100, 300, 500, 400), 15),
            ("turned paragraph", (200, 200, 400, 600), 90),
        ):
            box = TextBox(((place, "Height of the tide in May\n"),), direction)
            with self.subTest(label=name):
                self.assertEqual(_split(*[_page(box)] * 2)[1], [])


class TestSidewaysPages(unittest.TestCase):

    def test_mark_is_found_in_every_direction(self) -> None:
        """Turn one page, on which the mark then stands above the text."""

        self.assertEqual(
            _split(_page(_turned(_COPY)), _page(_turned(_COPY)),
                   _page(_at(200, 760, _COPY.upper()), width=792),
                   _page(_turned(_COPY, x=300, direction=180))),
            ([""] * 4, [Mark(_COPY, (1, 2, 3, 4))]),
        )

    def test_head_of_the_other_pages_stays(self) -> None:
        head = _at(72, 760, "Tides of the North")
        side = _turned("Tides of the North")
        self.assertEqual(
            _split(_page(side), _page(side), _page(head), _page(head)),
            (["Tides of the North"] * 4, []),
        )
        self.assertEqual(
            _split(_page(side), _page(side), _page(head))[1],
            [Mark("Tides of the North", (1, 2, 3))],
        )


class TestNotices(unittest.TestCase):

    LINE = "Downloaded from tides.example.org by A Library on 05/01/2026"

    def test_line_at_the_upper_or_lower_end(self) -> None:
        for y, marks in ((780, 1), (698, 1), (690, 0), (300, 0), (90, 0),
                         (84, 1), (20, 1)):
            with self.subTest(y=y):
                self.assertEqual(
                    _split(_page(_at(72, y, self.LINE)), _page()),
                    (["", ""], [Mark(self.LINE, (1,))]) if marks
                    else ([self.LINE, ""], []),
                )

    def test_line_in_pieces(self) -> None:
        """Read a line whose parts have other fonts, or are links."""

        pieces = [
            _at(400, 21, "on 05/01/2026", 80), _at(72, 20, "Downloaded from",
                                                   70),
            _at(150, 19, "tides.\u200bexample.\u200borg", 80),
            _at(250, 20, "by  A Library", 80),
        ]
        self.assertEqual(
            _split(_page(*pieces)), ([""], [Mark(self.LINE, (1,))]),
        )

    def test_notice_over_several_lines(self) -> None:
        words = (
            "bioRxiv preprint doi: https://doi.org/10.1101/0000 ; this "
            "version posted May 1, 2026. The copyright holder for this "
            "preprint (which was not certified by peer review) is the "
            "author/funder, who has granted a license to display the "
            "preprint. It is made available under a CC-BY 4.0 International "
            "license ."
        ).split()
        for count, end in ((1, "Tides"), (2, "Tides"), (3, "Tides"),
                           (4, "Tides"), (4, ""), (5, "")):
            size = -(-len(words) // count)
            rows = [" ".join(words[start:start + size])
                    for start in range(0, len(words), size)]
            boxes = [
                _at(72, 780 - 11 * number, row, 460) for number, row in
                enumerate(filter(None, ["Page 7", *rows, end]))
            ]
            with self.subTest(count=count, end=end):
                self.assertEqual(len(rows), count)
                [text], marks = _split(_page(*boxes))
                self.assertEqual(marks, [Mark(" ".join(words), (1,))]
                                 if count < 5 else [])
                self.assertEqual("posted" in text, count == 5)
                self.assertTrue(text.startswith("Page 7"))
                self.assertTrue(text.endswith(end))

    def test_only_its_own_lines_are_taken(self) -> None:
        """Leave the number of the page, also in the same box."""

        box = TextBox((
            ((72, 40, 540, 50), "17\n"),
            ((72, 28, 540, 38), f"{self.LINE}\n"),
            ((72, 16, 540, 26), "Tides 12, 345\n"),
        ))
        self.assertEqual(
            _split(_page(box)),
            (["17\nTides 12, 345"], [Mark(self.LINE, (1,))]),
        )
        journal = "J Tides. Author manuscript; available in PMC 2026 May 01."
        self.assertEqual(
            _split(_page(_at(72, 770, "Head of the page"),
                         _at(72, 755, journal))),
            (["Head of the page"], [Mark(journal, (1,))]),
        )

    def test_line_beside_the_number_of_the_page(self) -> None:
        """Leave what else stands in the same line of print."""

        for y in (770, 20):
            row = [_at(72, y, "17", 10), _at(100, y, self.LINE, 300),
                   _at(420, y, "Tides 12, 345", 100)]
            with self.subTest(y=y):
                self.assertEqual(
                    _split(_page(*row)),
                    (["17\n\nTides 12, 345"], [Mark(self.LINE, (1,))]),
                )

    def test_whole_line_comes_before_its_parts(self) -> None:
        """Take all of a notice whose first words are one as well."""

        parts = ("Authorized licensed use limited to: The Harbour Library.",
                 "Downloaded on May 01,2026 at 10:00:00 UTC.")
        row = [_at(72, 20, parts[0], 250), _at(330, 20, parts[1], 200)]
        self.assertEqual(
            _split(_page(*row)), ([""], [Mark(" ".join(parts), (1,))]),
        )

    def test_year_with_two_fonts(self) -> None:
        """Take the end of the year, which is a line of its own."""

        row = [
            _at(214, 6, "© 20  The Harbour Society. All rights reserved", 165),
            _at(224, 6, "26", 8),
        ]
        self.assertEqual(_split(_page(*row)), ([""], [
            Mark("© 20 The Harbour Society. All rights reserved 26", (1,)),
        ]))

    def test_turned_line_on_one_page(self) -> None:
        """Know the notice in a paper with a single page."""

        # It can also stand a little over the text.
        for x in (580, 536):
            with self.subTest(x=x):
                self.assertEqual(
                    _split(_page(_turned(self.LINE, x=x))),
                    ([""], [Mark(self.LINE, (1,))]),
                )
        box = TextBox((
            ((580, 300, 588, 500), "Tides 12, 345\n"),
            ((571, 300, 579, 500), f"{self.LINE}\n"),
        ), 270)
        self.assertEqual(
            _split(_page(box), _page(box)),
            (["Tides 12, 345"] * 2, [Mark(self.LINE, (1, 2))]),
        )

    def test_sentence_that_begins_like_a_notice_stays(self) -> None:
        text = f"{self.LINE} were the tables of the harbour."
        self.assertEqual(_split(_page(_at(72, 30, text))), ([text], []))

    def test_turned_label_beside_a_notice(self) -> None:
        """Read the line as if the label were not there."""

        label = _turned("Tide", x=230, y=18, length=12)
        pieces = [_at(72, 20, "Downloaded from tides.example.org", 150),
                  _at(250, 20, "by A Library on 05/01/2026", 120)]
        self.assertEqual(
            _split(_page(*pieces, label)),
            (["Tide"], [Mark(self.LINE, (1,))]),
        )

    def test_line_without_a_meaning_is_left_out(self) -> None:
        for box in (
            _turned("1234567890():,;"), _at(72, 20, "1234567890();,:"),
        ):
            with self.subTest(direction=box.direction):
                self.assertEqual(_split(_page(box)), ([""], []))


class TestPages(unittest.TestCase):

    def test_nothing_changes_without_marks(self) -> None:
        pages = [_page(_at(72, 20, "17")), _page(_turned("Tide", x=300))]
        self.assertEqual(take_out_marks(pages), (pages, []))
        self.assertEqual(take_out_marks([]), ([], []))

    def test_text_of_a_page(self) -> None:
        """Write an empty line behind each box that has text."""

        page = PageText(612, 792, (
            TextBox((((0, 0, 1, 1), "One\n"), ((0, 0, 1, 1), "two\n"))),
            TextBox(()), _at(72, 20, "Three"),
        ))
        self.assertEqual(page.text, "One\ntwo\n\nThree\n\n")
        self.assertEqual(PageText(612, 792, ()).text, "")


class TestLabels(unittest.TestCase):

    def test_pages_of_a_mark(self) -> None:
        for pages, expected in (
            ((3,), "page 3"), ((3, 4), "pages 3 and 4"),
            ((3, 4, 5), "pages 3 to 5"), ((1, 3, 5), "pages 1, 3 and 5"),
            ((1, 2, 3, 4, 6, 8, 9, 10), "pages 1 to 4, 6 and 8 to 10"),
            ((1, 2, 4, 5), "pages 1, 2, 4 and 5"),
        ):
            with self.subTest(pages=pages):
                self.assertEqual(
                    marks_text([Mark(_COPY, pages)]),
                    f"[Stamp on {expected}: {_COPY}]",
                )

    def test_marks_are_found_again(self) -> None:
        marks = marks_text([
            Mark("From tides.example.org on [05/01/2026]. See: Terms", (1, 2)),
            Mark("DRAFT", (2, 3, 4), True),
        ])
        self.assertEqual(marks, (
            "[Stamp on pages 1 and 2: From tides.example.org "
            "on [05/01/2026]. See: Terms]\n"
            "[Watermark on pages 2 to 4: DRAFT]"
        ))
        for end in ("", "\n"):
            self.assertEqual(split_marks(f"{_LINE}\n{marks}{end}"),
                             (f"{_LINE}\n", marks + end))
        self.assertEqual(split_marks(marks), ("", marks))

    def test_text_that_only_looks_like_a_mark_stays(self) -> None:
        label = "[Stamp on page 1: DRAFT]"
        for text in (
            "", _LINE, f"{label}\n{_LINE}", f"The label is {label}",
            "[Stamp on the harbour: DRAFT]",
            "[Stamp on page 1: DRAFT",
        ):
            with self.subTest(text=text):
                self.assertEqual(split_marks(text), (text, ""))

    def test_what_the_authors_wrote(self) -> None:
        label = "[Stamp on page 1: DRAFT]"
        self.assertEqual(
            authors_text(f"{_LINE}\n{label}\f{_LINE}\f"),
            f"{_LINE}\n\f{_LINE}\f",
        )
        passages = [
            SimpleNamespace(kind=kind)
            for kind in ("pdf_page", MARKS_KIND, "pdf_page", "text_paragraph")
        ]
        self.assertEqual(
            authors_passages(passages), [*passages[:1], *passages[2:]],
        )


if __name__ == "__main__":
    unittest.main()
