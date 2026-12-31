"""Check that every entry in the table of signs can be found and used.

These tests run after a sign is added. They tell which entry is not right, not
whether the sign is the one on the page.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from collections import Counter
import re
import unicodedata
import unittest

try:
    from pdfminer.encodingdb import name2unicode
    from kilin.sources.pdf_signs import table
except ModuleNotFoundError as error:
    if error.name != "pdfminer":
        raise
    table = None

# A paper with its page, or a description that everybody can get.
_SEEN = re.compile(
    r"(?:(?:supplement of )?(?:10\.\d{4,5}/|arXiv:)[^\s,;]+,"
    r" pages? \d+(?: (?:to|and) \d+)?(?:; |$))+"
    r"|ISO 32000-1, annex D\.\d"
    r"|the metrics of .+|glyphtounicode\.tex, .+"
)
# Unicode has these as one character each, because fonts draw them so.
_JOINED_LETTERS = {
    chr(code): unicodedata.normalize("NFKC", chr(code))
    for code in range(0xFB00, 0xFB07)
}
# These signs exist twice in Unicode: as a letter or a bracket of a language,
# which nothing here means, and as the sign that Adobe's list has.
_TWINS = {
    "\u0394": "\u2206", "\u03a9": "\u2126", "\u03bc": "\u00b5",
    "\u2329": "\u27e8", "\u232a": "\u27e9",
}


def _in_list(name: str) -> bool:
    """Tell whether Adobe's list has a name."""

    try:
        return bool(name2unicode(name))
    except (KeyError, ValueError):
        return False


@unittest.skipIf(table is None, "Optional PDF reader unavailable")
class TestTable(unittest.TestCase):

    def test_font_has_one_entry(self) -> None:
        names = Counter(font.name for font in table.FONTS)
        self.assertEqual([name for name in names if names[name] > 1], [])
        for name in names:
            with self.subTest(font=name):
                self.assertNotRegex(name, r"^[A-Z]{6}\+|\s|[,.]")

    def test_name_has_one_entry(self) -> None:
        names = Counter(name for group in table.NAMES for name in group.signs)
        self.assertEqual([name for name in names if names[name] > 1], [])
        # Such a name needs no entry, or one for its font if it is wrong.
        self.assertEqual([name for name in names if _in_list(name)], [])

    def test_font_is_looked_up_by_a_sign_or_an_unknown_name(self) -> None:
        for font in table.FONTS:
            with self.subTest(font=font.name):
                self.assertEqual([
                    said for said in font.signs
                    if len(said) > 1 and _in_list(said)
                ], [], "write the sign that Adobe's list has for this name")

    def test_sign_is_one_character_that_everybody_can_read(self) -> None:
        signs = [
            (font.name, sign) for font in table.FONTS
            for sign in (*font.signs.values(), *font.layout)
        ]
        signs += [(name, sign) for group in table.NAMES
                  for name, sign in group.signs.items()]
        signs += table.CHARACTERS.items()
        for where, sign in signs:
            with self.subTest(where=where, sign=sign):
                if where in _JOINED_LETTERS:
                    self.assertEqual(sign, _JOINED_LETTERS[where])
                    continue
                self.assertLessEqual(len(sign), 1)
                self.assertNotIn(sign, _TWINS, f"write {_TWINS.get(sign)!r}")
                if sign:
                    # No control characters, and none for private use.
                    self.assertNotIn(unicodedata.category(sign)[0], "C")

    def test_letters_that_a_font_joins_are_letters(self) -> None:
        """Write "ﬁ" as "fi", so that a word is found."""

        self.assertEqual("".join(_JOINED_LETTERS.values()), "fffiflffifflstst")
        self.assertLessEqual(_JOINED_LETTERS.items(), table.CHARACTERS.items())

    def test_layout_has_a_sign_for_each_number(self) -> None:
        layouts = {font.layout for font in table.FONTS}
        self.assertGreater(len(layouts), 3)
        self.assertEqual({len(layout) for layout in layouts}, {0, 128})
        self.assertEqual(table.TEX_SYMBOLS[0x14:0x16], "≤≥")
        self.assertEqual(table.TEX_LETTERS[0x0B:0x0E], "αβγ")
        self.assertEqual(table.TEX_LARGE[0x50:0x53], "∑∏∫")

    def test_entry_tells_where_it_was_seen(self) -> None:
        for entry in (*table.FONTS, *table.NAMES):
            with self.subTest(entry=entry):
                self.assertRegex(entry.seen, rf"^(?:{_SEEN.pattern})$")

    def test_wrong_text_belongs_to_a_name_in_the_table(self) -> None:
        names = {name for group in table.NAMES for name in group.signs}
        self.assertLessEqual(set(table.WRONG_TEXTS), names)
        self.assertEqual({len(text) for text in table.WRONG_TEXTS.values()},
                         {1})

    def test_size_does_not_hide_a_longer_one(self) -> None:
        """Take "bigg" from the end of a name before "big"."""

        for number, size in enumerate(table.SIZES):
            self.assertFalse(any(
                size.endswith(other) for other in table.SIZES[:number]
            ))


if __name__ == "__main__":
    unittest.main()
