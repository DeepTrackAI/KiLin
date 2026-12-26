"""Find the passages that the answer of an earlier turn cited.

Key Features
------------

- **No new search**

    A follow-up such as "show me the source of [2]" or "only those about
    mice" works on the evidence that was saved with an earlier answer.

Module Structure
----------------

- ``newest_listed``

    The earlier turn whose evidence a follow-up is about.

- ``SavedPassage`` and ``saved_passage``

    One passage of this evidence, with its place in the source.

Examples
--------
>>> from pathlib import Path
>>> from kilin.tools import EarlierTurn
>>> from kilin.tools._shared.earlier_turns import (
...     newest_listed, saved_passage,
... )
>>> turn = newest_listed([EarlierTurn(
...     1, "Which mice?", (Path("a.md"),), ("Adult mice.",), (7,),
... )])
>>> saved_passage(turn, 0).location()
'a.md:7-7'

"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from kilin._evidence_provenance import _format_location
from kilin.tools._contract import EarlierTurn

if TYPE_CHECKING:
    from kilin.sources._extraction import PdfPageExtraction

__all__ = ["SavedPassage", "newest_listed", "saved_passage"]


def newest_listed(earlier: Sequence[EarlierTurn]) -> EarlierTurn | None:
    """Return the newest related turn with evidence, else the newest one.

    Parameters
    ----------
    earlier: Sequence[EarlierTurn]
        Earlier turns, newest first.

    Returns
    -------
    EarlierTurn | None
        The turn whose evidence a follow-up is about, or None when no
        earlier turn has evidence.

    """

    listed = [turn for turn in earlier if turn.texts]
    linked = next((turn for turn in listed if turn.linked), None)
    return linked or next(iter(listed), None)


@dataclass(frozen=True, slots=True)
class SavedPassage:
    """One passage that an earlier answer cited, as it was saved.

    Attributes
    ----------
    path: pathlib.Path
        Its file.
    text: str
        Its text.
    start_line: int
        First line in the file, page or cell; 0 when it was not saved.
    end_line: int
        Last line.
    page: int | None
        Page of a PDF.
    cell: int | None
        Cell of a notebook.
    kind: str | None
        Kind of the passage, such as ``"pdf_page"``.
    section: str | None
        Section it belongs to.
    symbol: str | None
        Function or class it belongs to.
    pdf_extraction: PdfPageExtraction | None
        How the text of the page was read.

    """

    path: Path
    text: str
    start_line: int
    end_line: int
    page: int | None = None
    cell: int | None = None
    kind: str | None = None
    section: str | None = None
    symbol: str | None = None
    pdf_extraction: PdfPageExtraction | None = None

    def location(self) -> str:
        """Return the place of the passage in words.

        Returns
        -------
        str
            The name of the file, with the page, section, cell, function or
            lines.

        """

        return _format_location(
            self.path, max(1, self.start_line), self.end_line,
            name=self.path.name, page=self.page, cell=self.cell,
            kind=self.kind, section=self.section, symbol=self.symbol,
            pdf_extraction=self.pdf_extraction,
        )

    def evidence(self, citation: int) -> dict[str, object]:
        """Return the passage as evidence of a new answer.

        Parameters
        ----------
        citation: int
            Its number in the new answer.

        Returns
        -------
        dict[str, object]
            The fields of ``ToolResult.evidence``, without those that were
            not saved.

        """

        optional = {
            "page": self.page, "kind": self.kind, "section": self.section,
            "pdf_extraction": self.pdf_extraction,
        }
        return {
            "citation": citation, "path": self.path,
            "start_line": max(1, self.start_line), "end_line": self.end_line,
            "symbol": self.symbol, "text": self.text, "cell": self.cell,
            **{name: value for name, value in optional.items()
               if value is not None},
        }


def saved_passage(turn: EarlierTurn, index: int) -> SavedPassage:
    """Return one passage of the evidence of a turn.

    Parameters
    ----------
    turn: EarlierTurn
        The turn.
    index: int
        Position of the passage in its evidence, from 0.

    Returns
    -------
    SavedPassage
        The passage. What the turn does not tell is None; the last line then
        follows from the text.

    """

    def value(values: Sequence[object]) -> object:
        """Return what the turn tells about the passage in one field.

        Parameters
        ----------
        values: Sequence[object]
            The field for all passages, empty when it was not saved.

        Returns
        -------
        object
            The value, or None.

        """

        return values[index] if values else None

    text = turn.texts[index]
    first = value(turn.lines) or 0
    last = value(turn.end_lines)
    if last is None:
        last = max(1, first) + max(0, len(text.splitlines()) - 1)
    return SavedPassage(
        turn.paths[index], text, first, last, page=value(turn.pages),
        cell=value(turn.cells), kind=value(turn.kinds),
        section=value(turn.sections), symbol=value(turn.symbols),
        pdf_extraction=value(turn.pdf_extractions),
    )
