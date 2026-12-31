"""Check the table of the signs that people type in another way.

These tests run after a sign is added. They tell if it cannot be found, not
whether it means the same.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from collections import Counter
import unicodedata
import unittest

from kilin.sources.typed_signs import (
    DASHES, HYPHENS, INVISIBLE, JOINED_LETTERS, SAME_SIGNS, as_typed,
)


class TestTypedSigns(unittest.TestCase):

    def test_sign_stands_in_one_place(self) -> None:
        """Say once what a sign means, and never the opposite as well."""

        signs = Counter("".join((
            HYPHENS, DASHES, INVISIBLE, *SAME_SIGNS, *SAME_SIGNS.values(),
            *JOINED_LETTERS.values(),
        )))
        self.assertEqual([sign for sign in signs if signs[sign] > 1], [])
        self.assertEqual({len(sign) for sign in SAME_SIGNS}, {1})

    def test_sign_is_no_ordinary_letter_or_digit(self) -> None:
        """Refuse "x" for "×": "x" would then be found in every size."""

        for sign in "".join((
            HYPHENS, DASHES, INVISIBLE, *SAME_SIGNS, *SAME_SIGNS.values(),
        )):
            with self.subTest(sign=sign):
                self.assertFalse(sign.isascii() and sign.isalnum())
                self.assertFalse(sign.isspace() or sign in "_\ufffd")

    def test_joined_letters_are_those_of_unicode(self) -> None:
        for letters, signs in JOINED_LETTERS.items():
            for sign in signs:
                with self.subTest(sign=sign):
                    self.assertEqual(
                        unicodedata.normalize("NFKC", sign), letters
                    )

    def test_text_as_people_type_it(self) -> None:
        for text, expected in (
            ("Alzheimer’s", "Alzheimer's"), ("Navier–Stokes", "Navier-Stokes"),
            ("−0·05", "-0.05"), ("re\u00adquired", "required"),
            ("signi\ufb01cant", "significant"), ("A long — dash", None),
            ("Naïve Σ, 3 × 4 m", None),
        ):
            with self.subTest(text=text):
                self.assertEqual(as_typed(text), expected or text)
                self.assertEqual(as_typed(as_typed(text)), as_typed(text))


if __name__ == "__main__":
    unittest.main()
