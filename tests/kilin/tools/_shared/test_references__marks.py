"""Test reference lists in which some references are marked.

Reviews mark the studies that they include, and some journals those of special
interest. A note between the heading and the list explains the marks.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from collections.abc import Sequence
import unittest

from kilin.chunking import Chunk
from kilin.tools._shared.author_year import entry_keys
from kilin.tools._shared.references import ReferenceList, reference_lists
from tests.kilin.tools._shared._references_support import LAYOUT, pdf_page
from tests.kilin.tools._shared._support import chunk


WORKS = (
    "Abel, R. (2019). Kites in spring. Journal of Wind, 3, 45–67.",
    "Brook, M., & Cole, S. (2016). The book of kites. Sand Press.",
    "Dunn, I. (2018). Why tails flutter. Wind Letters, 7, 12–19.",
    "Ek, L., Falk, N., & Gran, P. (2014). Strings. Wind Letters, 3, 1–9.",
    "Holm, T. (2012). Wind over sand. Journal of Wind, 1, 2–8.",
)
NOTE = "References marked with an asterisk are part of the analysis."


def _read(passage: Chunk) -> ReferenceList:
    """Return the only list of a passage.

    Parameters
    ----------
    passage: Chunk
        The passage.

    Returns
    -------
    ReferenceList
        Its list.

    """

    (found,) = reference_lists((passage,), LAYOUT)
    return found


def _texts(found: ReferenceList) -> list[str]:
    """Return the references of a list.

    Parameters
    ----------
    found: ReferenceList
        The list.

    Returns
    -------
    list[str]
        The text of each.

    """

    return [entry.text for entry in found.entries]


def _marked(works: Sequence[str], mark: str) -> list[str]:
    """Put a mark in front of every other work, and of the first.

    Parameters
    ----------
    works: Sequence[str]
        The works.
    mark: str
        The mark.

    Returns
    -------
    list[str]
        The works as they are printed.

    """

    return [f"{mark}{work}" if n % 2 == 0 else work
            for n, work in enumerate(works)]


class TestMarkedReferences(unittest.TestCase):

    def test_marks_in_front_of_the_authors(self) -> None:
        for mark in ("*", "* ", "**", "∗", "⁎ ", "†", "‡ ", "• ", "••", "■ "):
            printed = _marked(WORKS, mark)
            with self.subTest(mark=mark, lines=True):
                found = _read(pdf_page("\n".join(
                    ("Kites fly.", "References", *printed))))
                self.assertEqual(_texts(found), list(WORKS))
                self.assertEqual(
                    [key.first for key in entry_keys(
                        [(e.number, e.text) for e in found.entries])],
                    ["abel", "brook", "dunn", "ek", "holm"])
            with self.subTest(mark=mark, lines=False):
                found = _read(chunk("a", "\n\n".join(
                    ("Kites fly.", "# References", *printed))))
                self.assertEqual(_texts(found), list(WORKS))

    def test_marks_around_the_numbers(self) -> None:
        for form in ("{mark}{n}. {work}", "{mark} [{n}] {work}",
                     "{n}. {mark} {work}", "{mark}\n{n}. {work}",
                     "{mark} {n}.\n{work}", "{n}. {begin}\n{mark}\n{rest}"):
            with self.subTest(form=form):
                lines = [
                    form.format(
                        mark="••" if n % 2 else "", n=n, work=work,
                        begin=work[:work.index(")") + 2],
                        rest=work[work.index(")") + 3:])
                    for n, work in enumerate(WORKS, start=1)
                ]
                found = _read(pdf_page("\n".join(
                    ("Kites fly.", "References", *lines))))
                self.assertEqual(_texts(found), list(WORKS))
                self.assertEqual(
                    [(e.number, e.printed) for e in found.entries],
                    [(n, True) for n in range(1, 6)])

    def test_marks_and_stray_numbers(self) -> None:
        """A number of another list does not make this one numbered."""

        found = _read(pdf_page("\n".join((
            "Kites fly.", "References", f"*{WORKS[0]}", f"*{WORKS[1]}",
            "Danish Kite Society. (2017). Rules for kites. Sand Press.",
            f"*{WORKS[2]}", "53. https://doi.org/10.1000/wind.3",
            f"*{WORKS[3]}", f"*{WORKS[4]}"))))
        self.assertEqual(
            [entry.text.split()[0] for entry in found.entries],
            ["Abel,", "Brook,", "Danish", "Dunn,", "Ek,", "Holm,"])

    def test_items_are_not_marks(self) -> None:
        """Names that go on in the next line begin no reference."""

        works = [
            *(f"Abel, {initial}., Brook, M.,\nCole, {initial}. (2019). Kites "
              f"in spring." for initial in "RST"),
            "Map of the beach, in the town hall",
            "Dunn, I., Falk, N.\nGran, P. (2014). Strings of kites",
            WORKS[3], WORKS[4],
        ]
        for mark in ("- ", "* ", "• "):
            with self.subTest(mark=mark):
                found = _read(chunk("a", "\n".join((
                    "# References", "", *(f"{mark}{work}" for work in works)
                ))))
                self.assertEqual(
                    _texts(found), [" ".join(work.split()) for work in works])

    def test_a_mark_inside_a_reference_stays(self) -> None:
        text = "\n".join((
            "Kites fly.", "References", WORKS[0],
            "Brook, M. (2016). The book of kites and", "† of their strings.",
            WORKS[2], "Ek, L. (2014). Strings. Wind Letters, 3, 1", "-", "9."))
        self.assertEqual(_texts(_read(pdf_page(text))), [
            WORKS[0], "Brook, M. (2016). The book of kites and † of their "
            "strings.", WORKS[2], "Ek, L. (2014). Strings. Wind Letters, 3, "
            "1 - 9."])


class TestComments(unittest.TestCase):

    def test_a_comment_belongs_to_the_reference_above(self) -> None:
        """A journal prints the numbers of some references apart."""

        lines = (
            "Kites fly.", "References",
            "1. Abel R. Kites in spring. J Wind 2019; 3:45–67.", "2.",
            "Brook M, Cole S. The book of kites. J Wind", "••",
            "2016; 1:2–8.", "The authors compare all kites of the beach and",
            "find no difference.",
            "Dunn I. Why tails flutter. Wind Lett", "3.", "2018; 7:12–19.",
            "4. Ek L. The strings of the kites and", "of their makers, above "
            "all those of", "Gran P. Wind Lett 2014; 3:1–9, Skagen",
            "• Falk N, Gran P. Long tails. Wind Lett 2013; 2:1–9.", "5.",
            "Rules for kites, as the city of Skagen has", "6.", "•",
            "printed them in 2012.", "All rules in one place.",
            "7. Holm T. Wind over sand. J Wind 2012; 1:2–8.",
        )
        found = _read(pdf_page("\n".join(lines)))
        self.assertEqual(
            [(e.number, e.text.split()[0]) for e in found.entries],
            [(1, "Abel"), (2, "Brook"), (3, "Dunn"), (4, "Ek"), (5, "Falk"),
             (6, "Rules"), (7, "Holm")])
        self.assertEqual(
            found.entries[1].text, "Brook M, Cole S. The book of kites. J "
            "Wind 2016; 1:2–8. The authors compare all kites of the beach "
            "and find no difference.")


class TestNoteBelowTheHeading(unittest.TestCase):

    def test_the_note_is_no_reference(self) -> None:
        for paged in (True, False):
            for note in (NOTE, "An asterisk stands for the studies\nthat are "
                         "part of the analysis of all kites"):
                printed = _marked(WORKS, "*")
                with self.subTest(paged=paged, note=note):
                    if paged:
                        found = _read(pdf_page("\n".join(
                            ("Kites fly.", "References", note, *printed))))
                    else:
                        found = _read(chunk("a", "\n\n".join(
                            ("Kites fly.", "# References", note, *printed))))
                    self.assertEqual(_texts(found), list(WORKS))
                    self.assertEqual(
                        found.left_out, (" ".join(note.split()),))

    def test_a_note_with_several_lines_and_marks(self) -> None:
        lines = (
            "Kites fly.", "References and recommended reading",
            "Papers of this year that we recommend have marks:",
            "• of interest", "•• of great interest",
            *(f"{n}. {work}" for n, work in enumerate(WORKS, start=1)))
        found = _read(pdf_page("\n".join(lines)))
        self.assertEqual(_texts(found), list(WORKS))
        self.assertEqual([e.number for e in found.entries], [1, 2, 3, 4, 5])
        self.assertEqual(len(found.left_out), 1)
        found = _read(chunk("a", "\n\n".join(lines)))
        self.assertEqual(_texts(found), list(WORKS))
        self.assertEqual(len(found.left_out), 3)

    def test_the_note_takes_no_number(self) -> None:
        """Two columns can have the numbers apart from the references."""

        for form in ("{}.", "[{}]"):
            one, two, three = (form.format(number) for number in (1, 2, 3))
            lines = (
                "Kites fly.", "References", NOTE, one, two,
                "“Kites in spring,” by R. Abel. J Wind 2019; 3:45–67.",
                "Brook M, Cole S. The book of kites. Sand Press; 2016.",
                f"{three} Dunn I. Why tails flutter. Wind Lett 2018; 7:12–19.")
            with self.subTest(form=form):
                found = _read(pdf_page("\n".join(lines)))
                self.assertEqual(
                    [(e.number, e.text.split()[0]) for e in found.entries],
                    [(1, "“Kites"), (2, "Brook"), (3, "Dunn")])

    def test_the_first_reference_below_a_note(self) -> None:
        works = ["“Kites in spring,” by R. Abel. Sand Press; 2019.", *WORKS]
        found = _read(pdf_page("\n".join(
            ("Kites fly.", "References", NOTE,
             *(f"{n}. {work}" for n, work in enumerate(works, start=1))))))
        self.assertEqual(_texts(found), works)
        self.assertEqual(found.left_out, (NOTE,))
        found = _read(chunk("a", "\n\n".join(
            ("Kites fly.", "# References", NOTE, "## Articles", *WORKS))))
        self.assertEqual(_texts(found), list(WORKS))
        self.assertEqual(found.left_out, (NOTE,))

    def test_items_below_a_note(self) -> None:
        """Word numbers the list itself: the text has only the marks."""

        items = [f"- {work}" for work in (
            *WORKS, "Kites for all, in the town hall")]
        for heading in ("", "## Kites\n"):
            with self.subTest(heading=heading):
                found = _read(chunk("a", "\n".join((
                    "Kites fly.", "", "# References", "", NOTE, "", heading,
                    *items))))
                self.assertEqual(_texts(found), [item[2:] for item in items])
                self.assertEqual(found.left_out, (NOTE,))

    def test_a_first_reference_without_authors_stays(self) -> None:
        first = ["Rules for the kites of Skagen and its", "beaches. Sand "
                 "Press, 2012."]
        found = _read(pdf_page("\n".join(
            ("Kites fly.", "References", *first, *WORKS))))
        self.assertEqual(_texts(found), [" ".join(first), *WORKS])
        self.assertEqual(found.left_out, ())


if __name__ == "__main__":
    unittest.main()
