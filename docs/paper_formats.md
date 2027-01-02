# Paper formats

A page of a paper has more on it than its text. Publishers print who downloaded
the file and when, a copyright line, or "Author Manuscript", at the edge of each
page, and sometimes a watermark across it. Each publisher does this in another way,
and new formats appear. This page tells how KíLín keeps such lines apart from the
text, and [how to add a format](#add-a-format) when you notice one.

## If KíLín reads a paper wrongly

Three tables tell KíLín what the PDFs of papers do. They have only data, each entry
names a paper in which it can be seen, and nothing else has to be changed when one
is added:

| What you notice | What helps |
| --- | --- |
| A line of the publisher stands in the middle of a passage, such as "Downloaded from … on …" | [Add the format](#add-a-format) to the table of paper formats |
| A sign is wrong or missing: "p , 0.05" for "p < 0.05" | [Add the sign](pdf_signs.md#add-a-sign) to the table for PDFs |
| A search says "0 mentions", although the page has the word | [Add the pair](pdf_signs.md#signs-that-people-type-in-another-way) to the table of typed signs |

Please [tell us](https://github.com/DeepTrackAI/KiLin/issues) the DOI of the paper,
the page, what KíLín shows and what the page shows. The next version then reads all
papers with this format in the right way.

## What happens to these lines

KíLín calls them **marks**. It takes them out of the pages, where they would
interrupt sentences, and writes each one once, with the pages that have it:

```text
The page                                  What KíLín reads

┌──────────────────────────┐ D            Page 1   … the ferry left at noon,
│ … the ferry left at      │ o            Page 2   because the tide was low …
│ noon, because the tide   │ w
│ was low …                │ n            [Stamp on pages 1 to 12: Downloaded
└──────────────────────────┘ l …          from tides.example.org by A Library
                                          on 1 May 2026]
```

- **The marks of a paper are one passage of their own.** It is cited with the first
  page that has a mark. Its label is `Stamp`, or `Watermark` for what goes across the
  page. It tells a date in a mark apart from one that the authors wrote, so "When was
  this published?" is not answered with the day of a download.
- **They can be found.** The search in the project, `find_fact` and the search for
  exact words read them like other passages: "Which of my papers are author
  manuscripts?"
- **What the authors wrote is read without them.** Summaries, overviews, reports on
  a project, source cards, the grammar check, the reference check and suggested
  references leave this passage out.
- **They can say who you are.** A mark can have the name of your library and an IP
  address. Remember this before you share a PDF, or a project with it.

## How KíLín finds a mark

`take_out_marks()` in [`kilin/sources/pdf_marks`](../kilin/sources/pdf_marks/__init__.py)
looks at all pages of a PDF together:

| What stands on the page | Is it a mark? |
| --- | --- |
| Turned text beside the text of the paper, on two or more pages at the same height | Yes, whatever it says. The side can change from page to page |
| Slanting text across the page, on at least half of the pages | Yes: a watermark |
| A line that the [table](#the-table) has, above or below the text, or turned | Yes, also on a single page, and beside the number of the page |
| Any other line above or below the text, printed in the usual direction | No. It stays where it is |
| Turned text at the edge of one page, such as the number that arXiv gives a preprint | No. It stands before the text of this page |
| The label of an axis | No. It stays with its figure |

So most publishers need no entry. Turned text is found without a list of words, and
a publisher that prints its lines in this way is right from the start.

## The table

[`table.py`](../kilin/sources/pdf_marks/table.py) has only data. An entry is a
`Notice`:

| Part | Example | What it says |
| --- | --- | --- |
| `pattern` | `r"Authorized licensed use limited to: .+"` | How the line looks from its beginning to its end, as a regular expression. A notice can go over up to four lines |
| `seen` | `"10.1109/TRPMS.2020.3025086, page 1"` | The DOI of a paper that has it, and the page of its PDF |
| `example` | `"Authorized licensed use limited to: The Harbour Library. …"` | Such a line with invented names |
| `is_text` | `False` | Only for a line that says nothing, such as digits with which a printer tests a font. It is left out everywhere. Without this part, the line is kept as a mark |

## Add a format

1. List what stands around the text of the paper:

   ```sh
   uv run --no-sync python -m kilin.sources.pdf_marks paper.pdf
   ```

   ```text
   What KíLín takes out of the text, once for all pages:
     [Stamp on pages 1 to 12: Loan copy of a library]

   What it leaves in the text:
     below the text of pages 1 to 12: Lent by tides.example.org on 1 May 2026
     above the text of pages 2 to 12: Tides of the North Sea

   Entries for the table, for those that are not by the authors:
   Notice(r"Lent by tides\.example\.org on \d+ May \d+",
          "DOI, page 1", "the same with other names"),
   Notice(r"Tides of the North Sea",
          "DOI, page 2", "the same with other names"),
   ```

2. Look at the pages. Here the first line is by the publisher. The second one is
   the title above each page: it stays.
3. Put the entry into `NOTICES`. Replace what differs in another paper of this
   publisher, such as names and dates, with `.+`, and keep the words that are
   always there: `r"Lent by \S+ on .+"`. Give the DOI and the page. Write an example
   with invented names, never the real ones, because they tell whose copy it is.
4. Run the command again. The line now stands in the first list.
5. Run `uv run --no-sync python -m pytest tests/kilin/sources/pdf_marks`. It tells
   if the example does not fit its pattern, if another entry already has it, or if
   the pattern also takes what authors write at the ends of a page.

Nothing else is needed. After a change of the table, projects read their PDFs again
at the next update, once: a fingerprint of the table is part of the name of the
reader in the index.

If turned text is taken for a mark but belongs to the paper, or the other way round,
the rule in `_repeats()` has to change, not the table. Please tell us then.

## Text in other directions

Marks need the turned text of a page in one piece, and so do other things:

- **Any direction.** Text that goes up, down or slanting, or along a curve, is read
  as words. The label of an axis stands behind the text that is closest to it.
- **A page that is printed sideways** is turned first. So the rows of a wide table
  are read like those of any [table](source_pipeline.md#tables).
- **A printed line** is read from one end to the other, also if it has a wide space,
  a raised number or another font in it. Two columns stay apart. If its letters go
  to the left, as in Hebrew, it begins at the right.
- **Words in a figure** are read behind the text of the page, each figure by itself,
  so that they do not come between its lines. Some publishers store whole pages as
  figures; these are read like any page.
- **What a reader does not see** is left out: printers write the name of a file and
  the time on the part of the sheet that is cut off, and a figure can have an older
  version of the page outside of its frame. Many PDFs also have spaces in a word or a
  link, as in "https:// doi. org", although there is no room for them.

All this is in [`_pdf_turned.py`](../kilin/sources/extensions/_pdf_turned.py) and
needs no entry.

## What KíLín cannot do yet

- **Heads and feet** that are printed like the text stay in it, such as the name of
  the journal or a page number. The tools skip many of them later, for instance
  when a sentence goes on behind them.
- **Pictures.** A stamp or a watermark that is a picture has no letters. On a page
  that is [recognized](source_pipeline.md#pdf-ocr), it can come into the text.
- **Hebrew and Arabic.** Most PDFs have the letters of a line as they are drawn, from
  the left. KíLín reads them in this order, so each word stands backwards, and a
  search does not find it.
- **A cover page** that a library or a publisher puts before the paper is read like
  a page of it.

## Related

[Signs in PDFs](pdf_signs.md),
[source pipeline](source_pipeline.md),
[extension interfaces](extension_interfaces.md#source-readerextractor-contract),
[development](development.md).
