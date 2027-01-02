"""Unit tests for text in a PDF that does not go from the left to the right."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import replace
import math
import unittest

from tests.kilin.sources._pdf_support import (
    Font, Page, make_pdf, page_text,
)

try:
    from kilin.sources.extensions import _pdf_layout, _pdf_turned
    from kilin.sources.extensions._pdf_tables import page_with_tables
except ModuleNotFoundError as error:
    if error.name != "pdfminer":
        raise
    _pdf_layout = None

# A paragraph that is as wide as the text of a page.
_LINE = "The ferry left at noon, and the harbour was quiet until the evening."


def _paragraph(top: int, lines: int = 3) -> list[tuple]:
    """Return the lines of a paragraph, from its upper end."""

    return [(72, top - 12 * number, _LINE) for number in range(lines)]


def _curve(
    text: str, first: float, turn: float, size: int = 10, gap: int = 0,
) -> list[tuple]:
    """Return letters that follow a curve, for a font with one width.

    Parameters
    ----------
    text: str
        The text.
    first: float
        Direction of its first letter.
    turn: float
        How much further each letter is turned.
    size: int, optional
        Its size. Defaults to ``10``.
    gap: int, optional
        How far the letters are from each other. Defaults to ``0``.

    Returns
    -------
    list[tuple]
        The letters as ``Page`` has them.

    """

    x, y = 300.0, 300.0
    letters = []
    for number, letter in enumerate(text):
        direction = first + number * turn
        letters.append((x, y, letter, size, 0, direction))
        x += (size / 2 + gap) * math.cos(math.radians(direction))
        y += (size / 2 + gap) * math.sin(math.radians(direction))
    return letters


def _texts(*pages: Page, fonts: tuple[Font, ...] = (Font(),)) -> list[str]:
    """Return what is read from the pages of a PDF."""

    return [
        page_text(page)
        for page in _pdf_layout.read_pages(make_pdf(*pages, fonts=fonts))
    ]


@unittest.skipIf(_pdf_layout is None, "Optional PDF reader unavailable")
class TestDirections(unittest.TestCase):

    def test_text_is_read_in_its_own_direction(self) -> None:
        """Read words and lines, wherever the text goes."""

        for direction, places in (
            (90, [(300, 300), (312, 300)]), (270, [(312, 500), (300, 500)]),
            (180, [(400, 312), (400, 300)][::-1]),
            (45, [(300, 300), (308, 292)]), (315, [(300, 300), (292, 292)]),
            (20, [(300, 300), (304, 289)]), (4, [(300, 312), (301, 300)]),
        ):
            lines = ["Height above the sea (m)", "at the old lighthouse"]
            if direction == 180:
                places = [(400, 300), (400, 312)]
            page = Page([
                (x, y, text, 10, 0, direction)
                for (x, y), text in zip(places, lines)
            ])
            with self.subTest(direction=direction):
                self.assertEqual(
                    _texts(page), ["\n".join([*lines, "", ""])]
                )

    def test_text_in_a_figure_is_read_too(self) -> None:
        text = "Loaned by the library of a small town"
        self.assertEqual(
            _texts(Page(figure=[(580, 600, text, 7, 0, 270)])),
            [f"{text}\n\n"],
        )
        [page] = _pdf_layout.read_pages(
            make_pdf(Page(figure=[(580, 600, text, 7, 0, 270)]))
        )
        [box] = [
            item for item in page if isinstance(item, _pdf_turned.TurnedBox)
        ]
        self.assertEqual(box.direction, 270)

    def test_box_has_its_place_on_the_page(self) -> None:
        for direction, place in (
            # The word is 48.9 wide, and its letters go 2.1 below the line.
            (0, (300, 397.9, 348.9, 407.9)),
            (90, (292.1, 400, 302.1, 448.9)),
            (180, (251.1, 392.1, 300, 402.1)),
            (270, (297.9, 351.1, 307.9, 400)),
        ):
            page = Page([(300, 400, "Lighthouse", 10, 0, direction)])
            [page] = _pdf_layout.read_pages(make_pdf(page))
            [box] = page
            [line] = box
            with self.subTest(direction=direction):
                for found in (box.bbox, line.bbox):
                    self.assertEqual(
                        [round(value) for value in found],
                        [round(value) for value in place],
                    )

    def test_parts_of_a_line_have_the_same_height(self) -> None:
        """Do not let the smallest differences decide what comes first."""

        for direction in (90, 270):
            [page] = _pdf_layout.read_pages(make_pdf(Page([
                (300.3, 100.7, "Low", 10, 0, direction),
                (300.3, 477.1, "tide", 10, 0, direction),
            ])))
            with self.subTest(direction=direction):
                low, tide = (line for box in page for line in box)
                self.assertEqual((low.x0, low.x1), (tide.x0, tide.x1))

    def test_crooked_page_counts_as_straight(self) -> None:
        """Do not divide the text of a scan that lies a little askew."""

        for direction, expected in (
            (0, 0), (4, 0), (9, 0), (351, 0), (11, 11), (20, 20), (349, 349),
            (81, 90), (90, 90), (99, 90), (101, 101), (171, 180), (279, 270),
        ):
            page = Page([(300, 400, "Lighthouse", 10, 0, direction)])
            [page] = _pdf_layout.read_pages(make_pdf(page))
            [box] = page
            with self.subTest(direction=direction):
                self.assertEqual(getattr(box, "direction", 0), expected)

    def test_direction_of_a_letter(self) -> None:
        """Know how it is printed, whatever the PDF does for it."""

        for matrix, width, expected in (
            ((2, 0, 0, 2, 5, 5), 6, 0), ((0, 2, -2, 0, 5, 5), 6, 90),
            # Turned twice: by the PDF, and by a size below zero.
            ((-1, 0, 0, -1, 5, 5), -6, 0), ((1, 0, 0, 1, 5, 5), -6, 180),
            # Mirrored, or without any size.
            ((-1, 0, 0, 1, 5, 5), 6, 0), ((1, 0, 0, -1, 5, 5), 6, 0),
            ((0, 0, 0, 0, 5, 5), 6, 0),
        ):
            with self.subTest(matrix=matrix, width=width):
                self.assertEqual(
                    _pdf_turned._direction(matrix, width), expected,
                )
        [page] = _pdf_layout.read_pages(
            make_pdf(Page([(300, 400, "Lighthouse", -10, 0, 180)]))
        )
        [box] = page
        self.assertEqual(box.get_text(), "Lighthouse\n")
        self.assertNotIsInstance(box, _pdf_turned.TurnedBox)

    def test_letters_of_one_text_stay_together(self) -> None:
        """Read a slanting word whose letters are not quite parallel."""

        page = Page([
            (300 + 15 * number, 300 + 15 * number, text, 10, 0, direction)
            for number, (text, direction) in enumerate(
                [("Low", 45), ("tide", 45.6), ("late", 44.4), ("today", 45)]
            )
        ])
        self.assertEqual(_texts(page), ["Low tide late today\n\n"])

    def test_text_on_a_curve(self) -> None:
        """Join its letters: each goes in another direction."""

        font = Font("ABCDEF+Harbour")
        for text, *curve in (
            *(("Tides of a year", *curve) for curve in (
                (60, -2), (-60, 2.5), (20, -3), (-14, 2), (350, 1.5),
                (100, -1.5), (40, -0.4), (200, 3), (60, -2, 10, 1),
            )), ("Tide", 60, -2, 80, 7),
        ):
            with self.subTest(text=text, curve=curve):
                self.assertEqual(
                    _texts(Page(_curve(text, *curve)), fonts=(font,)),
                    [f"{text}\n\n"],
                )

    def test_texts_that_touch_are_no_curve(self) -> None:
        """Keep two texts apart if they only meet, or are close."""

        font = Font("ABCDEF+Harbour")
        low = (300, 300, "Low")
        for direction, x, y in ((66, 315, 300), (24, 315, 300),
                                (15, 321, 300), (15, 315, 306)):
            tide = (x, y, "tide", 10, 0, direction)
            for page in (Page([low, tide]), Page([tide], figure=[low])):
                with self.subTest(tide=tide, in_figure=page.figure):
                    self.assertEqual(_texts(page, fonts=(font,)),
                                     ["Low\n\ntide\n\n"])
        # A figure ends where the text of the page begins.
        self.assertEqual(
            _texts(Page([(315, 300, "tide", 10, 0, 15)], figure=[low]),
                   fonts=(font,)), ["Low\n\ntide\n\n"],
        )

    def test_signs_of_a_table_come_into_turned_text(self) -> None:
        font = Font("ABCDEF+AdvPi1", encoding=None)
        page = Page([(300, 300, b"A 5 0", 10, 0, 90)])
        self.assertEqual(_texts(page, fonts=(font,)), ["A < 0\n\n"])


@unittest.skipIf(_pdf_layout is None, "Optional PDF reader unavailable")
class TestWhatThePageShows(unittest.TestCase):

    def test_words_of_a_page_that_is_a_figure(self) -> None:
        """Find the words, as on any page: the letters have no spaces."""

        text = "\n".join([_LINE] * 3)
        self.assertEqual(
            _texts(Page(figure=[*_paragraph(700), *_paragraph(600)])),
            [f"{text}\n\n{text}\n\n"],
        )

    def test_figure_does_not_come_into_the_text(self) -> None:
        """Read its words behind the page, wherever it lies."""

        text = "\n".join([_LINE] * 3)
        figure = [(72, 694 - 12 * number, "High tide") for number in range(2)]
        for more, turned in ((), ""), (
            [(90, 650, "Hours", 8, 0, 90)], "Hours\n\n",
        ):
            with self.subTest(turned=turned):
                self.assertEqual(
                    _texts(Page(_paragraph(700), figure=[*figure, *more])),
                    [f"{text}\n\nHigh tide\nHigh tide\n\n{turned}"],
                )

    def test_part_of_a_figure_that_is_cut_off(self) -> None:
        """Leave out an old version of a page behind its figure."""

        figure = [
            (72, 700, "An old text"), (300, 500, "High tide"),
            (80, 480, "Weeks", 8, 0, 90), (290, 480, "Hours", 8, 0, 90),
            (300, 300, "Year"),
        ]
        words = [(72, 740, "Low tide"), (60, 700, "Days", 8, 0, 90)]
        everything = ["Low tide", "Days", "An old text", "High tide", "Weeks",
                      "Hours", "Year"]
        for frame, moved, visible, expected in (
            ((0, 0, 612, 792), (0, 0), (0, 0, 612, 792), everything),
            ((250, 400, 612, 600), (0, 0), (0, 0, 612, 792),
             ["Low tide", "Days", "High tide", "Hours"]),
            # The frame moves with the figure, and lies on the page.
            ((250, 400, 612, 600), (200, 0), (0, 0, 612, 792),
             ["Low tide", "Days", "High tide", "Hours"]),
            ((250, 400, 612, 600), (0, 190), (0, 0, 612, 792),
             ["Low tide", "Days", "High tide", "Hours"]),
            ((0, 0, 612, 792), (0, 0), (0, 400, 612, 792), everything[:-1]),
        ):
            with self.subTest(frame=frame, moved=moved, visible=visible):
                [text] = _texts(Page(words, figure=figure, frame=frame,
                                     moved=moved, visible=visible))
                self.assertCountEqual(filter(None, text.splitlines()),
                                      expected)

    def test_text_outside_of_the_page_is_left_out(self) -> None:
        """Skip what a printer notes on the part that is cut off."""

        note = "tides.indd 12"
        for visible, places in (
            ((0, 0, 612, 792), [
                (72, -9), (72, 795), (-70, 300), (613, 300),
                (-3, 300, 90), (625, 300, 90), (72, -70, 90), (72, 793, 90),
            ]),
            ((50, 60, 550, 700), [
                (72, 51), (72, 703), (-13, 300), (551, 300),
                (47, 300, 90), (561, 300, 90), (72, -5, 90), (72, 701, 90),
            ]),
        ):
            for x, y, *direction in places:
                with self.subTest(visible=visible, x=x, y=y):
                    page = Page([
                        (72, 600, "Low tide"),
                        (x, y, note, 10, 0, *(direction or [0])),
                    ], visible=visible)
                    self.assertEqual(_texts(page), ["Low tide\n\n"])

    def test_space_without_room(self) -> None:
        """Join a word or a link: many PDFs have spaces in them."""

        font = Font("ABCDEF+Harbour", names={2: "fi"})
        for direction in (0, 45, 90):
            for spaces, end, expected in (
                # Below the letter before it, or the one behind it.
                ((0,), 5, "fish"), ((5,), 5, "fish"), ((3,), 5, "fish"),
                ((0, 0), 5, "fish"), ((5, 10), 5, "fish"),
                ((5,), 5.7, "fish"), ((5,), 5.8, "fi sh"),
                ((5,), 1, "fish"), ((5,), 10, "fi sh"),
                # The letters stand a little apart.
                ((6,), 6, "fish"), ((5.5,), 5.9, "fish"),
                # The word ends there, as the distance shows.
                ((0,), 10, "fi sh"),
            ):
                angle = math.radians(direction)
                words = [
                    (300 + way * math.cos(angle), 300 + way * math.sin(angle),
                     text, 10, 0, direction) for way, text in (
                        (0, b"\2"), *((space, " ") for space in spaces),
                        (end, "sh"),
                    )
                ]
                with self.subTest(direction=direction, spaces=spaces, end=end):
                    self.assertEqual(
                        _texts(Page(words), fonts=(font,)),
                        [f"{expected}\n\n"],
                    )

    def test_what_is_no_hidden_space(self) -> None:
        """Keep the spaces that a reader sees, and all of a scan."""

        # Some PDFs have spaces without a width between their words.
        narrow = Font("ABCDEF+Harbour", widths={32: 0})
        self.assertEqual(
            _texts(Page([(300, 300, "low tide")]), fonts=(narrow,)),
            ["low tide\n\n"],
        )
        font = Font("ABCDEF+Harbour")
        words = [(300, 300, "low "), (315, 300, "tide")]
        for page, expected in (
            (Page(words), "lowtide\n\n"),
            (Page(scanned=words), "low tide\n\n"),
            # The next letters stand on another line, or go another way.
            (Page([(300, 300, "low "), (315, 288, "tide")]),
             "low \n\ntide\n\n"),
            (Page([(385, 100, "low "), (212.1, 353.6, "tide", 10, 0, 45)]),
             "low \n\ntide\n\n"),
            (Page([(300, 300, "low"), (400, 100, " ", 10, 0, 45),
                   (315, 300, "tide")]), "lowtide\n\n"),
            # The space is not on the page.
            (Page([(596.5, 300, "low"), (620, 300, " "),
                   (611.5, 300, "er")]), "lowe\n\n"),
            # Spaces fill the line, also below what stands at its end.
            (Page([(300, 300, "low" + 30 * " "), (430, 300, "tide")]),
             f"low{30 * ' '}\ntide\n\n"),
            # They begin the line again: printed twice, it looks bold.
            (Page([(300, 300, "low "), (300, 300, "low ")]),
             "low \nlow \n\n"),
        ):
            with self.subTest(page=page):
                self.assertEqual(_texts(page, fonts=(font,)), [expected])

    def test_space_behind_letters_that_lean(self) -> None:
        """Count where a letter ends, not how far it leans to the right."""

        font = Font("ABCDEF+Harbour")
        for words in (
            [(300, 300, "low", 10, 0, 0, 0.7), (315, 300, " "),
             (320, 300, "tide")],
            [(300, 300, "low ", 10, 0, 0, 0.7), (315.8, 300, "tide")],
        ):
            with self.subTest(words=words):
                self.assertEqual(
                    _texts(Page(words), fonts=(font,)), ["low tide\n\n"],
                )

    def test_text_that_can_be_seen_in_part_stays(self) -> None:
        for x, y in ((-20, 300), (72, -7), (72, 791), (611, 300)):
            with self.subTest(x=x, y=y):
                [text] = _texts(Page([(x, y, "Low tide")]))
                self.assertTrue(text.strip())

    def test_part_of_a_turned_page(self) -> None:
        """Cut a page at the right side, whatever its direction is."""

        for turned in (0, 90, 180, 270):
            page = Page(
                [(300, 600, "Low tide", 10, 0, turned),
                 (300, 500, "High tide", 10, 0, turned)],
                visible=(0, 550, 612, 792), turned=turned,
            )
            with self.subTest(turned=turned):
                [text] = _texts(page)
                self.assertIn("Low tide", text)
                self.assertNotIn("High", text)

    def test_wrong_part_does_not_hide_the_page(self) -> None:
        for visible in ((700, 0, 900, 792), (0, 800, 612, 900),
                        (300, 300, 300, 300)):
            with self.subTest(visible=visible):
                self.assertEqual(
                    _texts(Page([(72, 600, "Low tide")], visible=visible)),
                    ["Low tide\n\n"],
                )


@unittest.skipIf(_pdf_layout is None, "Optional PDF reader unavailable")
class TestOrder(unittest.TestCase):

    def test_text_at_the_edge_does_not_interrupt_the_page(self) -> None:
        """Put it first: the paragraph can go over the end of the page."""

        body = "\n".join([_LINE] * 3)
        for x, direction in ((40, 90), (590, 270), (590, 90)):
            page = Page([
                *_paragraph(700), *_paragraph(600),
                (x, 640 if direction == 270 else 500, "Copy of the harbour "
                 "office", 8, 0, direction),
            ])
            with self.subTest(x=x, direction=direction):
                self.assertEqual(_texts(page), [
                    f"Copy of the harbour office\n\n{body}\n\n{body}\n\n"
                ])

    def test_numbers_beside_the_text_are_not_its_edge(self) -> None:
        """Read the lines of a manuscript, although each has a number."""

        body = "\n".join([_LINE] * 3)
        page = Page([
            *_paragraph(700), *((30, 700 - 12 * number, str(number + 1))
                                for number in range(3)),
            (50, 500, "Copy of the harbour office", 8, 0, 90),
        ])
        [text] = _texts(page)
        self.assertTrue(text.startswith("Copy of the harbour office\n\n"))
        self.assertIn(body, text)

    def test_figure_with_nothing_but_a_label(self) -> None:
        body = "\n".join([_LINE] * 3)
        page = Page([*_paragraph(700), *_paragraph(400)],
                    figure=[(200, 500, "Tide", 8, 0, 90)])
        self.assertEqual(_texts(page), [f"{body}\n\n{body}\n\nTide\n\n"])

    def test_label_of_an_axis_stays_in_its_figure(self) -> None:
        """Put it behind what is printed closest to it."""

        body = "\n".join([_LINE] * 3)
        for x, y, tick in ((118, 580, "High"), (118, 510, "Low"),
                           (360, 580, "Town")):
            page = Page([
                *_paragraph(700),
                (130, 590, "High"), (130, 520, "Low"), (330, 590, "Town"),
                (x, y, "Tide", 8, 0, 90),
                *_paragraph(460),
            ])
            figure = "Town\n\nHigh\n\nLow\n\n".replace(
                f"{tick}\n\n", f"{tick}\n\nTide\n\n",
            )
            with self.subTest(tick=tick):
                self.assertEqual(
                    _texts(page), [f"{body}\n\n{figure}{body}\n\n"]
                )

    def test_page_with_nothing_but_turned_text(self) -> None:
        self.assertEqual(
            _texts(Page([(300, 300, "Low tide", 10, 0, 90),
                         (400, 300, "High tide", 10, 0, 90)])),
            ["Low tide\n\nHigh tide\n\n"],
        )


@unittest.skipIf(_pdf_layout is None, "Optional PDF reader unavailable")
class TestWholeLines(unittest.TestCase):
    """Read each line of print from one end to the other.

    The letters are half as wide as they are high, so a space that is wider
    than one size cuts a line into pieces.

    """

    # Two lines of a paragraph, 45 and 44 letters long.
    first, last = _LINE[:45], _LINE[:44]

    def _boxes(self, *words: tuple, **page: object) -> list[list[str]]:
        """Return the lines of each text box of a page.

        The letters of the second font do not go as deep as those of the
        first. So their pieces have a higher upper end in the same line.

        """

        [text] = _texts(Page(words, **page), fonts=(
            Font("ABCDEF+Harbour"), Font("ABCDEF+Island", lowest=-150),
        ))
        return [box.split("\n") for box in text.strip("\n").split("\n\n")]

    def test_pieces_go_from_the_left_to_the_right(self) -> None:
        """Do not begin with the piece whose upper end is higher."""

        pieces = (
            (0, 0, "The ferry left the town at"), (0, 12, "early in"),
            (75, 12, "the morning", 1), (0, 24, "and came back at eight"),
        )
        for direction in (0, 45, 90, 180, 270):
            angle = math.radians(direction)
            words = [
                (300 + across * math.cos(angle) + down * math.sin(angle),
                 400 + across * math.sin(angle) - down * math.cos(angle),
                 text, 10, font[0] if font else 0, direction)
                for across, down, text, *font in pieces
            ]
            for page in ({"figure": words}, {}):
                with self.subTest(direction=direction, in_figure=bool(page)):
                    self.assertEqual(
                        self._boxes(*([] if page else words), **page),
                        [[text for _, _, text, *_ in pieces]],
                    )

    def test_piece_with_a_box_of_its_own_comes_back(self) -> None:
        """Keep the words of a sentence together, however many are loose."""

        for pieces in (
            ((72, "The ferry"), (132, "was"), (162, "late because of fog")),
            ((72, "At"), (97, "noon"), (132, "the"), (162, "tide"),
             (197, "was low again")),
            # The first line of a paragraph begins further to the right.
            ((90, "Then"), (122, "all"), (149, "of"),
             (178, "them went home together")),
            # Behind the number of a heading, the space is even wider.
            ((72, "7.1"), (108, "Tides that nobody expects")),
            # A line can be longer than the others.
            ((72, "It was a quiet evening in the town,"), (262, "they said")),
        ):
            words = [(x, 688, text) for x, text in pieces]
            with self.subTest(pieces=pieces):
                self.assertEqual(
                    self._boxes((72, 700, self.first), *words,
                                (72, 676, self.last)),
                    [[self.first, *(text for _, text in pieces), self.last]],
                )

    def test_box_with_several_pieces_comes_back(self) -> None:
        self.assertEqual(self._boxes(
            (72, 700, self.first),
            (72, 688, "The ferry"), (132, 688, "boat"),
            (167, 688, "was late because of"),
            (72, 676, "the storm"), (132, 676, "that"),
            (167, 676, "came from the west"),
            (72, 664, self.last),
        ), [[
            self.first, "The ferry", "boat", "was late because of",
            "the storm", "that", "came from the west", self.last,
        ]])

    def test_line_that_is_divided_between_two_boxes(self) -> None:
        """Join them if the other lines of a reference are in both."""

        entry = [
            # Its end is above that of the next line, whose beginning is
            # above that of the last one.
            (72, 700, "18. Ahl A, Berg B. On the tides of an"),
            (90, 688, "old harbour. Its"), (182, 688, "boats"),
            (222, 688, "and fog"), (90, 676, "before noon. J Sea 7:1."),
        ]
        self.assertEqual(
            self._boxes(*entry), [[text for _, _, text in entry]],
        )

    def test_small_sign_does_not_count(self) -> None:
        """Take the height and the size of a piece from its largest letter."""

        self.assertEqual(self._boxes(
            (72, 700, self.first),
            (72, 688, "The ferry"), (117, 691, "3", 7), (135, 688, "was late"),
            (72, 676, self.last),
        ), [[self.first, "The ferry3", "was late", self.last]])

    def test_paragraphs_stay_in_their_order(self) -> None:
        """Do not move a paragraph to the place of its loose word."""

        above = [
            *((72, 700 - 8 * number, _LINE[:40]) for number in range(3)),
            (72, 676, "It was"), (115, 676, "a"),
            (132, 676, "quiet evening, they all said"),
        ]
        # It touches the other paragraph, so the word is found behind both.
        below = [(78, 668, _LINE[:40]), (78, 660, _LINE[:40])]
        self.assertEqual(self._boxes(*above, *below), [
            [text for _, _, text in above], [text for _, _, text in below],
        ])

    def test_line_goes_where_its_letters_go(self) -> None:
        """Begin at the right if they go to the left, as in Hebrew.

        Some PDFs have such letters as they are read, and others as they are
        drawn, from the left. There, the whole line is a mirror image.

        """

        harbour = Font("ABCDEF+Harbour", unicode={
            code: bytes([code]).decode("cp1255") for code in range(224, 251)
        })
        island = replace(harbour, name="ABCDEF+Island", lowest=-150)
        boat, came, port = "הסירה", "הגיעה", "לנמל"
        rest = "ועגנה שם עד הבוקר."
        for name, pieces, below in (
            ("as read", [
                (400, -5, boat), (363, -5, came, 1), (326, -5, port),
            ], (400, -5, rest)),
            ("with a year", [
                (400, -5, boat), (348, 5, "1995", 1), (331, -5, port),
            ], (400, -5, rest)),
            ("as drawn", [
                (311, 5, port[::-1]), (343, 5, came[::-1], 1),
                (380, 5, boat[::-1]),
            ], (315, 5, rest[::-1])),
            ("in an English line", [
                (72, 5, "The sign"), (139, -5, "שלום", 1), (156, 5, "hangs"),
            ], (72, 5, "over the old harbour.")),
        ):
            words = [
                (x + step * number, y, letter.encode("cp1255"), 10, *font)
                for y, parts in ((700, pieces), (688, [below]))
                for x, step, text, *font in parts
                for number, letter in enumerate(text)
            ]
            with self.subTest(name=name):
                [found] = _texts(Page(words), fonts=(harbour, island))
                self.assertEqual(
                    found.strip().split("\n"),
                    [text for _, _, text, *_ in (*pieces, below)],
                )

    def test_columns_stay_apart(self) -> None:
        """Do not read on over the space between two columns of a page."""

        right = _LINE[24:]
        for space in (12, 15, 30):
            words = [
                (x, 700 - 12 * number, text)
                for x, text in ((72, self.last), (292 + space, right))
                for number in range(4)
            ]
            with self.subTest(space=space):
                self.assertEqual(
                    self._boxes(*words), [[self.last] * 4, [right] * 4],
                )
                # A line of the left column has loose words.
                words[1:2] = [(72, 688, "All"), (102, 688, "ferries"),
                              (152, 688, "waited for the high tide")]
                self.assertEqual(self._boxes(*words), [
                    [self.last, "All", "ferries", "waited for the high tide",
                     self.last, self.last], [right] * 4,
                ])

    def test_cells_stay_apart(self) -> None:
        """Keep two texts beside each other whole if one is a little wider."""

        self.assertEqual(self._boxes(
            (72, 700, "Boats in the"), (72, 688, "harbour"),
            (147, 700, "Ferries"), (127, 688, "on one evening"),
        ), [["Boats in the", "harbour"], ["Ferries", "on one evening"]])

    def test_other_text_stays_out_of_a_line(self) -> None:
        """Do not put a label into a sentence that stands beside it."""

        for label in (
            # It is further away than a word, a little lower, or smaller.
            (140, 688, "High"), (122, 685, "High"), (122, 688, "High", 7),
        ):
            with self.subTest(label=label):
                self.assertEqual(
                    self._boxes((72, 700, self.first),
                                (72, 688, "Fig. 1."), label,
                                (72, 676, self.last)),
                    [[self.first, "Fig. 1.", self.last], ["High"]],
                )

    def test_text_that_goes_around_a_quotation(self) -> None:
        """Keep both columns of a page and the quotation between them whole."""

        column = [self.last, *[_LINE[:24]] * 4, self.last]
        words = [
            (x if text == self.last else edge, 700 - 12 * number, text)
            for x, edge in ((72, 72), (304, 404))
            for number, text in enumerate(column)
        ]
        quotation = [(204, 676, "Low tide", 18), (214, 652, "at noon", 18)]
        self.assertCountEqual(
            self._boxes(*words, *quotation),
            [column, column, ["Low tide", "at noon"]],
        )


@unittest.skipIf(_pdf_layout is None, "Optional PDF reader unavailable")
class TestSidewaysPages(unittest.TestCase):

    @staticmethod
    def _table(direction: int) -> Page:
        """Return a page with a table that is printed in a direction."""

        rows = [
            ("Table 1 | Ferries by month",), ("Month", "Ferries", "Tons"),
            *((month, str(10 * number), f"{number}.5") for number, month in
              enumerate("May June July August".split(), start=1)),
        ]
        words, lines = [], [(80, 535, 400, 535), (80, 515, 400, 515),
                            (80, 430, 400, 430)]
        for number, row in enumerate(rows):
            for column, text in enumerate(row):
                words.append((80 + 120 * column, 540 - 20 * number, text))

        def place(x: float, y: float) -> tuple[float, float]:
            return {0: (x, y), 90: (612 - y, x), 180: (612 - x, 792 - y),
                    270: (y, 792 - x)}[direction]

        return Page(
            [(*place(x, y), text, 10, 0, direction) for x, y, text in words],
            [(*place(x0, y0), *place(x1, y1)) for x0, y0, x1, y1 in lines],
        )

    def test_table_is_read_row_by_row(self) -> None:
        """Turn the whole page, with the lines of its table."""

        [page] = _pdf_layout.read_pages(make_pdf(self._table(0)))
        expected = page_with_tables(page).text
        self.assertIn("Month | Ferries | Tons\nMay | 10 | 1.5\n", expected)
        for direction in (90, 180, 270):
            [page] = _pdf_layout.read_pages(make_pdf(self._table(direction)))
            with self.subTest(direction=direction):
                self.assertEqual(page_with_tables(page).text, expected)
                self.assertEqual(
                    (page.width, page.height),
                    (612, 792) if direction == 180 else (792, 612),
                )
            # The PDF says how to turn the page, and is wrong.
            [page] = _pdf_layout.read_pages(make_pdf(
                replace(self._table(0), turned=direction)
            ))
            with self.subTest(turned=direction):
                self.assertEqual(page_with_tables(page).text, expected)
                self.assertEqual((page.width, page.height), (612, 792))

    def test_table_beside_turned_text(self) -> None:
        """Keep the lines of a table on a page that also has turned text."""

        table = self._table(0)
        page = Page([*table.words, (30, 440, "Low tide", 10, 0, 90),
                     (90, 420, "Low tide", 10, 0, 90)], table.shapes)
        [page] = _pdf_layout.read_pages(make_pdf(page))
        self.assertIn("Month | Ferries | Tons\nMay | 10 | 1.5\n",
                      page_with_tables(page).text)

    def test_page_with_a_few_turned_lines_stays(self) -> None:
        """Do not turn a scanned page that only has a stamp."""

        for lines, width in ((9, 612), (10, 792)):
            page = Page([
                (100 + 30 * number, 300, "Low tide", 10, 0, 90)
                for number in range(lines)
            ])
            with self.subTest(lines=lines):
                [page] = _pdf_layout.read_pages(make_pdf(page))
                self.assertEqual(page.width, width)

    def test_most_lines_decide(self) -> None:
        for upright, width in ((10, 792), (11, 612), (12, 612)):
            page = Page([
                *((100 + 30 * number, 300, "Low tide", 10, 0, 90)
                  for number in range(11)),
                *((100, 700 - 30 * number, "High tide")
                  for number in range(upright)),
            ])
            with self.subTest(upright=upright):
                [page] = _pdf_layout.read_pages(make_pdf(page))
                self.assertEqual(page.width, width)

    def test_lines_count_and_not_boxes(self) -> None:
        """Do not turn a page of text because of the labels in a figure."""

        page = Page([
            *((100 + 30 * number, 300, "Low tide", 10, 0, 90)
              for number in range(11)),
            *_paragraph(700, 12),
        ])
        [page] = _pdf_layout.read_pages(make_pdf(page))
        self.assertEqual(page.width, 612)

    def test_slanting_lines_do_not_turn_a_page(self) -> None:
        page = Page([
            (100 + 30 * number, 300, "Low tide", 10, 0, 45)
            for number in range(12)
        ])
        [page] = _pdf_layout.read_pages(make_pdf(page))
        self.assertEqual(page.width, 612)
        self.assertEqual(_pdf_turned.main_direction(page), 0)


if __name__ == "__main__":
    unittest.main()
