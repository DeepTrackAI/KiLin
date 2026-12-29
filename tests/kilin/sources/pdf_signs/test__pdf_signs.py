"""Test how the sign of a character is looked up in the table."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from itertools import product
import unittest
from unittest.mock import patch

try:
    from kilin.sources import pdf_signs
    from kilin.sources.pdf_signs import table
except ModuleNotFoundError as error:
    if error.name != "pdfminer":
        raise
    pdf_signs = None


@unittest.skipIf(pdf_signs is None, "Optional PDF reader unavailable")
class TestPrintedSign(unittest.TestCase):

    def _check(self, *cases: tuple[object, ...]) -> None:
        """Compare the signs of characters with what is expected."""

        for *character, expected in cases:
            with self.subTest(character=character):
                self.assertEqual(
                    pdf_signs.printed_sign(*character), expected
                )

    def test_font_shows_other_signs_than_the_pdf_says(self) -> None:
        self._check(
            # The font, the number, the name and the text of a character.
            ("AdvPi1", 52, "four", None, ">"),
            ("AdvPi1", 52, None, "4", ">"),
            ("AdvPi1", None, None, "4", ">"),
            ("AdvPi1", 52, None, None, ">"),
            ("AdvPi1", 1, None, "\uf034", ">"),
            ("AdvP4C4E74", 188, "onequarter", None, "="),
            ("MT-Extra", None, None, "!", ""),
            # Another character of this font, and another font.
            ("AdvPi1", 81, "Q", None, None),
            ("AdvPi9", 52, "four", None, None),
        )

    def test_font_can_have_more_than_its_name(self) -> None:
        for font in (
            "ABCDEF+AdvPi1", "AdvPi1,Bold", "AdvPi1-Italic", "AdvPi1.B",
            "DxlqshStphrqAdvPi1",
        ):
            with self.subTest(font=font):
                self.assertEqual(
                    pdf_signs.printed_sign(font, 52, "four", None), ">"
                )
        self._check(
            # The two parts of these names stand for different fonts.
            ("MathematicalPi-One", 112, "p", None, None),
            ("MathematicalPi-Six", 112, "p", None, "∗"),
        )

    def test_layout_gives_the_sign_for_a_number(self) -> None:
        self._check(
            # The name is the number, or the sign that usually has it.
            ("AdvP4C4E74", 3, "C3", None, "∗"),
            ("AdvP4C4E74", 7, "h", None, "⟨"),
            ("AdvP4C4E74", 104, None, "h", "⟨"),
            ("AdvP4C4E74", 104, None, None, "⟨"),
            ("AdvP4C4E51", 60, None, "\uf03b", ","),
            # The PDF knows the sign.
            ("AdvP4C4E74", 104, None, "α", None),
        )

    def test_name_that_the_list_of_adobe_does_not_have(self) -> None:
        self._check(
            ("Any", 1, "H11002", None, "−"),
            ("Any", 1, "parenleftbigg", None, "("),
            ("Any", 1, "integraldisplay", None, "∫"),
            ("Any", 1, "negationslash", None, "\u0338"),
            ("Any", 1, "nobodyknows", None, None),
            ("Any", 1, "nobodyknowsbig", None, None),
            # The text counts if the PDF has one, except for these.
            ("Any", 1, "H11002", "–", None),
            ("Any", 1, "H11002", "\ufffd", "−"),
            ("Any", 1, "epsilon1", "ǫ", "ϵ"),
            ("Any", 1, "eogonek", "ǫ", None),
            ("Any", 1, None, "ǫ", None),
        )

    def test_character_that_means_the_same_in_every_font(self) -> None:
        self._check(
            ("Any", 1, None, "\uf8e9", "©"),
            ("Any", 1, "copyrightsans", None, "©"),
            ("Any", 1, None, "⎛", ""),
            ("Any", 1, None, "ﬁ", "fi"),
            ("Any", 1, "ffl", None, "ffl"),
            ("Any", 1, "uniFB00", None, "ff"),
            ("Any", 1, None, "A", None),
        )

    def test_nothing_that_a_pdf_can_say_is_an_error(self) -> None:
        names = (None, "", ".notdef", "A", "C21", "c999", "g12", "uni2212",
                 "uniD800", "H1", "\udc80")
        texts = (None, "", "\ufffd", "A", "\uf041", "\ue0ff", "≤", "ﬁ", "fi")
        for font in ("Any", "", *(font.name for font in table.FONTS)):
            with self.subTest(font=font):
                for code, name, text in product(
                    (None, 0, 65, 165, 255, 70000), names, texts,
                ):
                    self.assertIsInstance(
                        pdf_signs.printed_sign(font, code, name, text),
                        str | None,
                    )


@unittest.skipIf(pdf_signs is None, "Optional PDF reader unavailable")
class TestSaidByPdf(unittest.TestCase):

    def test_first_key_is_what_to_write_into_the_table(self) -> None:
        for character, expected in (
            ((52, "four", None), ["4"]),
            ((52, None, "4"), ["4"]),
            ((21, "C21", None), ["C21", "\uf015", "\x15"]),
            ((104, "h", None), ["h"]),
            ((7, None, "\uf041"), ["\uf041", "\uf041", "A"]),
            ((65, None, None), ["\uf041", "A"]),
            ((65, None, "\ufffd"), ["\uf041", "A"]),
            ((None, None, None), []),
        ):
            with self.subTest(character=character):
                said = pdf_signs.said_by_pdf(*character)
                self.assertEqual(said, expected)

    def test_entry_with_the_first_key_is_found(self) -> None:
        for character in (
            (52, "four", None), (21, "C21", None), (None, None, "x"),
            (300, None, None), (0, None, None), (65, "nobodyknows", "\uf042"),
        ):
            said = pdf_signs.said_by_pdf(*character)[0]
            entry = table.Font("New", {said: "≤"}, "here")
            with self.subTest(character=character), patch.dict(
                pdf_signs._FONTS, {"New": entry}
            ):
                pdf_signs._entry.cache_clear()
                self.assertEqual(
                    pdf_signs.printed_sign("New", *character), "≤"
                )
        pdf_signs._entry.cache_clear()


@unittest.skipIf(pdf_signs is None, "Optional PDF reader unavailable")
class TestFingerprint(unittest.TestCase):

    def test_it_belongs_to_the_signs_and_not_to_the_evidence(self) -> None:
        self.assertRegex(pdf_signs.FINGERPRINT, r"^[0-9a-f]{12}$")
        one, same, other = (
            repr(table.Font("New", {"4": sign}, seen))
            for sign, seen in ((">", "page 1"), (">", "page 2"), ("<", ""))
        )
        self.assertEqual(one, same)
        self.assertNotEqual(one, other)
        self.assertNotIn("page", repr(table.NAMES))


if __name__ == "__main__":
    unittest.main()
