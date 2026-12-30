"""List the lines that publishers print around the text of a paper.

A publisher adds lines of its own to each page: who downloaded the file and
when, the copyright, or that the page is a manuscript. KíLín finds such a line
by itself if it is turned and stands at the edge of several pages. A line that
is printed like the text is only found if it stands here.

It has data only. ``docs/paper_formats.md`` explains how a line is found and
how to add one.

Key Features
------------

- **One entry for one format**

    An entry tells how the line of a publisher looks, whatever the date, the
    library and the paper are.

- **Where it was seen**

    An entry names a paper and a page, so that it can be checked again.

Module Structure
----------------

- ``Notice``

    An entry.

- ``NOTICES``

    The lines.

Examples
--------
>>> import re
>>> from kilin.sources.pdf_marks.table import NOTICES
>>> [bool(re.fullmatch(notice.pattern, notice.example))
...  for notice in NOTICES[:2]]
[True, True]

"""

from __future__ import annotations

from typing import Final, NamedTuple

__all__ = ["NOTICES", "Notice"]


class Notice(NamedTuple):
    """A line that a publisher prints around the text.

    Attributes
    ----------
    pattern: str
        How the line looks, from its beginning to its end, as a regular
        expression. It is compared with what a reader sees as one line, and
        with up to four such lines, in which it can go on. Several spaces
        count as one.
    seen: str
        Where it can be seen: the DOI of a paper, and the page of its PDF.
    example: str
        Such a line with invented names.
    is_text: bool, optional
        Whether the line says something. If not, it is left out. Defaults to
        True.

    """

    pattern: str
    seen: str
    example: str
    is_text: bool = True


NOTICES: Final[tuple[Notice, ...]] = (
    Notice(
        r"Downloaded from \S+ .*\bon .+\d{4}\.?",
        "10.1001/jamapsychiatry.2022.3010, page 1",
        "Downloaded from journal.example.com by The Harbour Library on "
        "05/01/2026",
    ),
    Notice(
        r"Downloaded from \S+ .*\bon .+ - Published by .+ Press",
        "10.1101/cshperspect.a003707, page 1",
        "Downloaded from journal.example.org/ at The Harbour Library on "
        "May 1, 2026 - Published by Harbour Press",
    ),
    Notice(
        r"\w+, \d{4}, \w+, Downloaded from \S+ by .+ Wiley Online Library .+",
        "10.1002/hbm.24314, page 2",
        "00000000, 2026, 5, Downloaded from https://journal.example.com/doi/0 "
        "by The Harbour Library, Wiley Online Library on [01/05/2026]. See "
        "the Terms and Conditions",
    ),
    Notice(
        r"Authorized licensed use limited to: .+",
        "10.1109/TRPMS.2020.3025086, page 1",
        "Authorized licensed use limited to: The Harbour Library. Downloaded "
        "on May 01,2026 at 10:00:00 UTC from IEEE Xplore. Restrictions "
        "apply.",
    ),
    Notice(
        r".+ Author manuscript; available in PMC \d{4} \w+ \d+\.",
        "10.1038/s41593-018-0070-z, page 2",
        "J Tides. Author manuscript; available in PMC 2026 May 01.",
    ),
    Notice(
        r"\w+Rxiv preprint doi: .+ this version posted .+ peer review\) .+?"
        r"(?:license ?\.|without permission\.)",
        "10.1101/2024.01.10.575131, page 1",
        "bioRxiv preprint doi: https://doi.org/10.1101/0000 ; this version "
        "posted May 1, 2026. The copyright holder for this preprint (which "
        "was not certified by peer review) is the author/funder. All rights "
        "reserved. No reuse allowed without permission.",
    ),
    Notice(
        r"(?:\d{4}-\d{3}[\dX] )?(?:Copyright (?:© ?)?|© ?)\d{4} .+ "
        r"[Aa]ll rights reserved\.?",
        "10.1001/jamapsychiatry.2018.2467, page 1",
        "© 2026 The Harbour Society. All rights reserved.",
    ),
    # The last two digits of the year have another font.
    Notice(
        r"© ?20 .+ [Aa]ll rights reserved\.? \d\d",
        "10.1038/nature09613, page 1",
        "© 20 The Harbour Society. All rights reserved 26",
    ),
    Notice(
        r"Copyright © \d{4} .+ Unauthorized reproduction .+ is prohibited\.",
        "10.1212/WNL.0000000000005303, page 2",
        "Copyright © 2026 The Harbour Society. Unauthorized reproduction of "
        "this article is prohibited.",
    ),
    Notice(
        r"ARTICLE IN PRESS",
        "10.1016/S0047-259X(03)00096-4, page 1",
        "ARTICLE IN PRESS",
    ),
    Notice(
        r"submit your manuscript \| www\.\S+",
        "10.2147/CLEP.S37929, page 1",
        "submit your manuscript | www.example.com",
    ),
    Notice(
        r"\(page number not for citation purposes\)",
        "10.1186/1471-2407-8-79, page 1",
        "(page number not for citation purposes)",
        is_text=False,
    ),
    # A printer tests a font with these digits. The page does not show them.
    Notice(
        r"1234567890\(\)[:;,]{3}",
        "10.1038/s41467-018-05892-0, page 1",
        "1234567890():,;",
        is_text=False,
    ),
)
