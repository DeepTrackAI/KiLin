# Signs in PDFs

A page shows "r = −0.39" and "p < 0.05", but its PDF says "r = 0.39" and
"p , 0.05". PDFs lose signs like this or take one for another, mostly in
formulas, Greek letters and tables. KíLín therefore has a table that tells what
the characters of such fonts show. It grows with the papers in which people find
them, and you can [add a sign](#add-a-sign).

## If a sign is wrong or missing

| What you notice | What helps |
| --- | --- |
| An answer or a passage from a paper has another sign than the page of the paper, or "□" in front of a number, where KíLín knows that a sign is missing | [Add the sign](#add-a-sign) to the table for PDFs |
| A search says "0 mentions", although the page has the word: with "’" where you typed "'", or with another dash | [Add the pair](#signs-that-people-type-in-another-way) to the table of typed signs |
| A line of the publisher stands in the middle of a passage, such as "Downloaded from … on …" | [Add the format](paper_formats.md#add-a-format) to the table of paper formats |

Please [tell us](https://github.com/DeepTrackAI/KiLin/issues) the DOI of the
paper, the page, what KíLín shows and what the page shows. The next version then
reads this sign in all papers with the same font. With a checkout of KíLín, you
can also add it yourself.

## What a PDF says about a character

A character in a PDF is a number in a font. The font has a drawing for it, which
is what the page shows. What the drawing means is written down separately, or not
at all:

| The PDF has | Example | What goes wrong |
| --- | --- | --- |
| A text for each number ("ToUnicode") | 21 is "≥" | It is the sign that a usual font has at this number, such as "2" for "−". |
| A name for each number, sometimes only in the file of the font | 21 is `greaterequal` | The name is only a number (`C21`), or only one publisher knows it (`H11350`). |
| Only the numbers | 21 | Only the name of the font tells what 21 is. |

Letters and digits are nearly always right. Signs often come from a font of their
own, which programs treat like one for letters.

## How KíLín finds the sign

`printed_sign()` in [`kilin/sources/pdf_signs`](../kilin/sources/pdf_signs/__init__.py)
looks up each character of a font once:

```text
What the PDF says                       Where KíLín finds the sign

font AdvPi1, name "five"         ───►   FONTS: "5" is "<" in this font
font AdvP4C4E74, name "C21"      ───►   FONTS: number 21 of this font is "≥"
any font, name "H11002"          ───►   NAMES: this name is "−"
any font, name "minus"           ───►   Adobe's list of names, as in every program
any font, text "ﬁ"               ───►   CHARACTERS: this one sign is "fi"
any font, text "−"               ───►   the PDF is right
nothing that anybody knows       ───►   "□" in front of a number, or no text
```

What is not in the table stays as the PDF says it.

## The table

[`table.py`](../kilin/sources/pdf_signs/table.py) has only data. Most new signs are
a line in one of the first two parts:

| Part | What an entry says | When to use it |
| --- | --- | --- |
| `FONTS` | "5" is "<" in the font `AdvPi1`. | The PDF says something wrong, or something that only this font means. |
| `NAMES` | `H11002` is "−". | The name means the same in every font. |
| `SIZES` | `bigg` at the end of a name tells a size. | Names have another such ending. |
| `WRONG_TEXTS` | "ǫ" is not the text for `epsilon1`. | Programs give a wrong text for a right name. |
| `CHARACTERS` | U+F8E9 is "©", and the one sign "ﬁ" is "fi". | One character needs another one in every font. |

- Each entry names a paper and the page of its PDF where the signs can be seen, or
  a public description of the font. So everybody can check it, also years later.
- An empty text stands for a character that has no text of its own: a part of a
  large bracket, a bar over a letter, a piece of an arrow.
- A sign is written with the character that Adobe's list has for it. The micro sign,
  for example, is U+00B5 and not the Greek letter U+03BC, although both look alike.
- Letters that a font draws as one sign, such as "fi" and "ff", are written as
  letters. Otherwise a search for "significant" would not find the word.

Word files have the same problem with one font only, "Symbol". Their reader,
`sources_docx.py`, has its signs.

## Add a sign

1. List what KíLín does not know in the paper. If it reads a wrong sign, give this
   sign as well, and the list shows where it comes from:

   ```sh
   uv run --no-sync python -m kilin.sources.pdf_signs paper.pdf
   uv run --no-sync python -m kilin.sources.pdf_signs paper.pdf ¢
   ```

   ```text
   Page  Font       The PDF says  KíLín reads  Times  Text
   2     Advsymbol  '¢'           '¢'          13     the 5[¢] UTR and 3¢ UTR

   Lines for the table, with the signs that the page shows:
   Font("Advsymbol", {'¢': "?"}, "DOI, page 2"),
   ```

2. Look at the page. Here it shows "5′ UTR", so "¢" is "′" in this font.
3. Put the line into `FONTS`, with the sign, the DOI and the page. If the font is
   already there, add the sign to its entry. A name such as `H11002`, which many
   fonts have, belongs in `NAMES`.
4. Run the command again. The list no longer has the character, or shows it with
   the right sign.
5. Run `uv run --no-sync python -m pytest tests/kilin/sources/pdf_signs`. It tells
   if an entry cannot be found, is not one character or does not name its page.

Only add signs that you have seen on a page, not those that you expect in the same
font. A missing sign can be noticed, but a wrong one looks right.

Nothing else is needed. After a change of the table, projects read their PDFs again
at the next update, once: a fingerprint of the table is part of the name of the
reader in the index.

## Signs that people type in another way

A paper prints "Alzheimer’s disease", "Navier–Stokes" and "37 ◦C". People look for
"Alzheimer's disease", "Navier-Stokes" and "37 °C", because these signs are on a
keyboard. So there is a second table,
[`typed_signs.py`](../kilin/sources/typed_signs.py), which tells what means the
same. It is for all files, not only for PDFs. Passages and answers keep the sign
that the file has. Only comparisons use the table: the search for exact words, as
in [`scan_and_list`](../kilin/tools/scan_and_list/README.md), and the check of a
quote, as in [`reference_check`](../kilin/tools/reference_check/README.md).

| Part | Example | How a search takes it |
| --- | --- | --- |
| `HYPHENS` | "well-known" | It can be missing, or be a space. `scan_and_list` names such a place as another spelling and does not count it. At the end of a line, a hyphen can also divide a word: "signif-" and "icant". |
| `DASHES` | "Navier–Stokes", "10–20", "IL−6" | Like a hyphen. With a space before it, a dash separates two thoughts, so then it only counts between numbers. |
| `INVISIBLE` | The soft hyphen | It can stand anywhere in a word. |
| `SAME_SIGNS` | "'" for "’" and "′" | The first sign is typed, the others are printed. |
| `JOINED_LETTERS` | "fi" for the one sign "ﬁ" | In text that somebody copied from a PDF. |

To add a sign:

1. Put it behind the others in the line of the sign that people type, or write a
   new line with both. The comment gives an example from a paper.
2. Run `uv run --no-sync python -m pytest tests/kilin/sources/test_typed_signs.py`.
   It tells if a sign stands there twice, or is an ordinary letter: with "x" for
   "×", a search for the variable x would find every size.

Nothing else is needed. The new sign counts from the next question on, and no file
is read again.

## What KíLín cannot read yet

- **Accents beside their letter.** Some PDFs print "ö" as "o" and "¨". The accent
  stays where the PDF has it, or is missing: "Schro¨ dinger".
- **Fonts without a name.** The bitmap fonts of old TeX files only have numbers.
  Letters and digits are right, but "fi" and "ff" are missing, because the numbers
  differ between two kinds of such fonts.
- **Scanned pages.** They have no characters. Their signs come from
  [text recognition](source_pipeline.md#pdf-ocr).

## Related

[Paper formats](paper_formats.md),
[source pipeline](source_pipeline.md),
[languages](languages.md),
[extension interfaces](extension_interfaces.md#source-readerextractor-contract),
[development](development.md).
