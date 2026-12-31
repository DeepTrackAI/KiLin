"""List what stands around the text of a PDF.

If a line of the publisher stands in the middle of a passage, this list shows
what KíLín took for a mark, and which lines at the ends of the pages it did
not. For those it writes entries that can be copied into the table.

Key Features
------------

- **What KíLín takes out**

    Each mark with its pages.

- **What stays in the text**

    Turned text at the edge of a page, and lines at the upper and lower ends
    that several pages have.

Module Structure
----------------

- ``main``

    Read a PDF and list what stands around its text.

Notes
-----
``docs/paper_formats.md`` explains what to do with the list.

Examples
--------
Run it from a checkout::

    python -m kilin.sources.pdf_marks paper.pdf

"""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Sequence
import re
import sys
from textwrap import indent
from typing import Final

from kilin.sources.extensions._pdf_tables import read_texts
from kilin.sources.pdf_marks import (
    PageText, _is_at_edge, _margins, _one_line, _page_numbers, _text_area,
    marks_text,
)

__all__ = ["main"]

# Lines at the ends of the pages are shown if this many pages have them, and
# if they have a word. The number of a page alone has none.
_SEVERAL_PAGES: Final[int] = 2
_WORD: Final[re.Pattern[str]] = re.compile(r"[^\W\d_]{3}")
# Digits differ from page to page: dates, and the numbers of the pages.
_DIGITS: Final[re.Pattern[str]] = re.compile(r"\d+")


def main(arguments: Sequence[str] | None = None) -> int:
    """List what stands around the text of a PDF.

    Parameters
    ----------
    arguments: Sequence[str] | None, optional
        Arguments of the command line. Defaults to ``None``, those of the
        program.

    Returns
    -------
    int
        Exit status: 0, or 1 if the PDF cannot be read.

    """

    parser = argparse.ArgumentParser(
        prog="python -m kilin.sources.pdf_marks",
        description="List what stands around the text of a PDF.",
    )
    parser.add_argument("file", help="the PDF")
    options = parser.parse_args(arguments)
    try:
        pages, marks = read_texts(options.file)
    except Exception as error:  # Damage gives errors of many kinds.
        print(f"Cannot read {options.file}: {error}")
        return 1
    print("What KíLín takes out of the text, once for all pages:")
    print(indent(marks_text(marks) or "nothing", "  "))
    print("\nWhat it leaves in the text:")
    lines = []
    for place, numbers, text in _left(pages):
        print(f"  {place} {_page_numbers(numbers)}: {text}")
        pattern = _DIGITS.sub(r"\\d+", re.escape(text).replace(r"\ ", " "))
        lines += [
            f'Notice(r"{pattern}",',
            f'       "DOI, page {numbers[0]}", "the same with other names"),',
        ]
    if not lines:
        print("  nothing")
        return 0
    print("\nEntries for the table, for those that are not by the authors:")
    print("\n".join(lines))
    return 0


def _left(
    pages: Sequence[PageText],
) -> Iterator[tuple[str, list[int], str]]:
    """Find lines around the text that KíLín does not take for marks.

    Parameters
    ----------
    pages: Sequence[PageText]
        All pages of a PDF without its marks.

    Yields
    ------
    tuple[str, list[int], str]
        Where a line stands, the numbers of its pages, and what it says on the
        first of them.

    """

    area = _text_area(pages)
    found: dict[tuple[str, str], tuple[list[int], str]] = {}
    for number, page in enumerate(pages, start=1):
        lines = [
            ("beside the text of", _one_line(text for _, text in box.lines))
            for box in page.boxes
            if box.direction and box.lines and _is_at_edge(box, page, area)
        ]
        for place, rows in zip(("above", "below"), _margins(page)):
            lines += [
                (f"{place} the text of", _one_line(text for _, text, _ in row))
                for row in rows
            ]
        for place, text in dict.fromkeys(lines):
            key = place, _DIGITS.sub("0", text)
            found.setdefault(key, ([], text))[0].append(number)
    for (place, _), (numbers, text) in found.items():
        if _WORD.search(text) and (
            place.startswith("beside") or len(numbers) >= _SEVERAL_PAGES
        ):
            yield place, sorted(set(numbers)), text


if __name__ == "__main__":
    # Windows cannot write all signs into a file with its usual encoding.
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
