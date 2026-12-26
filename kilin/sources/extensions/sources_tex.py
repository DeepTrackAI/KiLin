"""Partition LaTeX sources at sectioning commands.

A ``.tex`` file is split into the front matter (the document's text before
its first section: title, authors, abstract) and one unit per ``\\part``,
``\\chapter``, ``\\section``, ``\\subsection`` or ``\\subsubsection``. The
setup before ``\\begin{document}`` (``\\documentclass``, packages, macros)
and anything after ``\\end{document}`` are left out; a file without
``\\begin{document}``, such as a chapter included by ``\\input``, is all
document text. Unit text is the source as written, commands included.

Key Features
------------

- **Section boundaries**

    Sectioning commands start sections, including starred forms and
    optional short titles (``\\section*{...}``, ``\\section[short]{...}``),
    but not in comment lines or verbatim environments.

- **Readable section names**

    A section's name is its title as it is printed: without formatting
    commands (``\\emph{BRAPH}`` becomes ``BRAPH``), and with signs and
    accents (``\\&`` becomes ``&``).

Module Structure
----------------

- ``extract_source_units``

    Return natural units from one LaTeX source file.

- ``latex_title``

    The document title from ``\\title{...}``, when it has one.

- ``LatexHeading`` and ``latex_headings``

    The document's text lines and its sectioning commands, with their
    level and number.

Private helpers implement the normalization, validation, and bookkeeping
used by these operations; they are not added to the package-level API.

Examples
--------
>>> import kilin
>>> report = kilin.scan_repository("/path/to/repository", extensions=[".tex"])
>>> units = kilin.extract_source_units(kilin.read_repository_files(report))

"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import re
from typing import Final
from unicodedata import normalize

from kilin.sources.sources import SourceFile, SourceUnit, _marked_units

__all__ = [
    "LatexHeading",
    "extract_source_units",
    "latex_headings",
    "latex_title",
]

# Sectioning commands by level; a part sits above chapters.
_LEVELS: Final[dict[str, int]] = {
    "part": -1, "chapter": 0, "section": 1, "subsection": 2,
    "subsubsection": 3,
}
# A sectioning command at the start of a line, up to its title's brace.
_HEADING: Final[re.Pattern[str]] = re.compile(
    rf"^\s*\\({'|'.join(_LEVELS)})(\*?)\s*(?:\[[^\]]*\])?\s*\{{"
)
_APPENDIX: Final[re.Pattern[str]] = re.compile(r"^\s*\\appendix\b")
_SET_COUNTER: Final[re.Pattern[str]] = re.compile(
    r"^\s*\\setcounter\s*\{"
    r"(chapter|section|subsection|subsubsection)\}\s*\{(-?\d+)\}"
)
# The title command, up to its brace.
_TITLE: Final[re.Pattern[str]] = re.compile(r"\\title\s*(?:\[[^\]]*\])?\s*\{")
_BEGIN_DOCUMENT: Final[re.Pattern[str]] = re.compile(
    r"^\s*\\begin\s*\{document\}"
)
_END_DOCUMENT: Final[re.Pattern[str]] = re.compile(
    r"^\s*\\end\s*\{document\}"
)
# Environments whose text is shown as written, so commands in them are not
# headings.
_VERBATIM: Final[re.Pattern[str]] = re.compile(
    r"\\begin\s*\{(verbatim\*?|lstlisting|minted|comment|Verbatim)\}"
)
# A character after a backslash, or a brace that groups.
_BRACE: Final[re.Pattern[str]] = re.compile(r"\\.|[{}]", re.DOTALL)
_LINE_BREAK: Final[re.Pattern[str]] = re.compile(
    r"\\\\\*?(?:\s*\[[^\]]*\])?"
)
# Accents by their command, before a letter: "\"o", "\'{e}", "\c c", "\'\i".
_ACCENTS: Final[dict[str, str]] = {
    "`": "\u0300", "'": "\u0301", "^": "\u0302", "~": "\u0303",
    "=": "\u0304", "u": "\u0306", ".": "\u0307", '"': "\u0308",
    "r": "\u030a", "H": "\u030b", "v": "\u030c", "d": "\u0323",
    "c": "\u0327", "k": "\u0328", "b": "\u0331",
}
_ACCENT: Final[re.Pattern[str]] = re.compile(
    r"\\([`'^~=.\"]|[urHvdckb](?![A-Za-z]))\s*"
    r"(?:\\([ij])(?![A-Za-z])|([A-Za-z])|\{\s*\\?([A-Za-z])\s*\})"
)
_LETTERS: Final[dict[str, str]] = {
    "ss": "ß", "o": "ø", "O": "Ø", "aa": "å", "AA": "Å", "ae": "æ",
    "AE": "Æ", "oe": "œ", "OE": "Œ", "l": "ł", "L": "Ł", "i": "ı",
}
_LETTER: Final[re.Pattern[str]] = re.compile(
    rf"\\({'|'.join(sorted(_LETTERS, key=len, reverse=True))})(?![A-Za-z])\s*"
)
# Signs that need a backslash ("\&"), and small spaces ("\,").
_SIGN: Final[re.Pattern[str]] = re.compile(r"\\([&%$#_{} ])")
_SMALL_SPACE: Final[re.Pattern[str]] = re.compile(r"\\[,;:]")
# A formatting command around a word ("\emph{word}"): the word is kept.
_WRAPPED: Final[re.Pattern[str]] = re.compile(
    r"\\[A-Za-z]+\*?\s*(?:\[[^\]]*\])?\{([^{}]*)\}"
)
# Commands left after unwrapping ("\LaTeX", "\label{...}" removed above).
_COMMAND: Final[re.Pattern[str]] = re.compile(r"\\[A-Za-z]+\*?")
# Commands whose argument is not part of a title.
_DROPPED: Final[re.Pattern[str]] = re.compile(
    r"\\(?:label|footnote|thanks|cite[a-z]*|ref|index)\*?\s*"
    r"(?:\[[^\]]*\])?\{[^{}]*\}"
)


def _braced(text: str, start: int) -> str | None:
    """Return the text inside balanced braces.

    Parameters
    ----------
    text: str
        Text that continues after an opening brace.
    start: int
        Position just after the opening brace.

    Returns
    -------
    str | None
        The text up to the matching closing brace, or ``None`` when the
        braces do not close in ``text``.

    """

    depth = 1
    for match in _BRACE.finditer(text, start):
        if match[0] == "{":
            depth += 1
        elif match[0] == "}":
            depth -= 1
            if depth == 0:
                return text[start:match.start()]
    return None


def _plain(title: str) -> str:
    """Return a LaTeX title as plain words.

    Parameters
    ----------
    title: str
        Title source, possibly with commands ("The \\emph{BRAPH} tool").

    Returns
    -------
    str
        The title without labels, citations or formatting commands, with
        accents and signs as they are printed, ``~`` as a space and
        whitespace collapsed ("The BRAPH tool").

    """

    text = _DROPPED.sub("", _LINE_BREAK.sub(" ", title))
    text = _ACCENT.sub(
        lambda match: match[match.lastindex] + _ACCENTS[match[1]], text
    )
    text = _LETTER.sub(lambda match: _LETTERS[match[1]], text)
    previous = None
    while previous != text:
        previous, text = text, _WRAPPED.sub(r"\1", text)
    text = _SMALL_SPACE.sub(" ", _COMMAND.sub("", text)).replace("~", " ")
    text = _SIGN.sub(r"\1", re.sub(r"(?<!\\)[{}]", "", text))
    return normalize("NFC", " ".join(text.split()))


def _document_lines(lines: list[str]) -> tuple[int, int]:
    """Return the first and last line of the document text.

    Parameters
    ----------
    lines: list[str]
        Source lines.

    Returns
    -------
    tuple[int, int]
        One-based inclusive line range: after ``\\begin{document}`` and
        before ``\\end{document}`` when present, otherwise the whole file.

    """

    first, last = 1, len(lines)
    for number, line in enumerate(lines, start=1):
        if _is_comment(line):
            continue
        if first == 1 and _BEGIN_DOCUMENT.match(line):
            first = number + 1
        elif _END_DOCUMENT.match(line):
            last = number - 1
            break
    return first, last


def _is_comment(line: str) -> bool:
    """Whether a line is a LaTeX comment.

    Parameters
    ----------
    line: str
        One source line.

    Returns
    -------
    bool
        True when its first visible character is ``%``.

    """

    return line.lstrip().startswith("%")


def _text_lines(
    lines: list[str], first: int, last: int
) -> Iterator[tuple[int, str]]:
    """Yield the lines in which commands count.

    Parameters
    ----------
    lines: list[str]
        Source lines.
    first: int
        First line of the document text, one-based.
    last: int
        Last line of the document text, one-based.

    Yields
    ------
    tuple[int, str]
        One-based line number, and the line. Comment lines are left out, and
        so are verbatim environments, from the line where they begin to the
        line where they end.

    """

    end: re.Pattern[str] | None = None
    for number in range(first, last + 1):
        line = lines[number - 1]
        if end is not None:
            if end.search(line):
                end = None
            continue
        if _is_comment(line):
            continue
        verbatim = _VERBATIM.search(line)
        if verbatim is None:
            yield number, line
            continue
        end = re.compile(rf"\\end\s*\{{{re.escape(verbatim.group(1))}\}}")
        if end.search(line, verbatim.end()):
            end = None


def _headings(
    lines: list[str], first: int, last: int
) -> list[tuple[int, int, bool, str]]:
    """Find sectioning commands in the document text.

    Parameters
    ----------
    lines: list[str]
        Source lines.
    first: int
        First line of the document text, one-based.
    last: int
        Last line of the document text, one-based.

    Returns
    -------
    list[tuple[int, int, bool, str]]
        One-based line number, level, whether it is numbered, and plain
        title of each command. A title whose braces do not close on its
        line or the next two is read from those lines as far as it goes.

    """

    headings = []
    for number, line in _text_lines(lines, first, last):
        match = _HEADING.match(line)
        if match is None:
            continue
        text = "".join(lines[number - 1:min(number + 2, last)])
        start = match.end()
        title = _braced(text, start)
        if title is None:
            title = text[start:].split("\n", 1)[0]
        headings.append((
            number, _LEVELS[match.group(1)], not match.group(2),
            _plain(title),
        ))
    return headings


def _appendix_number(number: int) -> str:
    """Return a standard appendix letter, including AA after Z.

    Parameters
    ----------
    number: int
        One-based appendix counter.

    Returns
    -------
    str
        Uppercase appendix letters.

    """

    parts = []
    while number > 0:
        number, remainder = divmod(number - 1, 26)
        parts.append(chr(ord("A") + remainder))
    return "".join(reversed(parts))


def _set_counter(counters: dict[int, int], level: int, value: int) -> None:
    """Set the counter of a level, and begin again below it.

    Parameters
    ----------
    counters: dict[int, int]
        Counter of each level so far.
    level: int
        Level of the sectioning command.
    value: int
        New value.

    """

    for deeper in [key for key in counters if key > level]:
        del counters[deeper]
    counters[level] = value


@dataclass(frozen=True, slots=True)
class LatexHeading:
    """One sectioning command of a LaTeX document.

    Attributes
    ----------
    line: int
        Its one-based line.
    level: int
        -1 for ``\\part``, 0 ``\\chapter``, 1 ``\\section``, 2
        ``\\subsection``, 3 ``\\subsubsection``.
    title: str
        The title as plain words.
    number: str
        Number inferred from standard heading counters ("2.3"). Common
        ``\\appendix`` and ``\\setcounter`` commands are recognized;
        custom counter macros are not. Empty for starred headings or parts.

    """

    line: int
    level: int
    title: str
    number: str


def latex_headings(text: str) -> tuple[int, int, list[LatexHeading]]:
    """Return a LaTeX document's text lines and sectioning commands.

    Parameters
    ----------
    text: str
        LaTeX source.

    Returns
    -------
    tuple[int, int, list[LatexHeading]]
        The first and last line of the document text (one-based,
        inclusive: after ``\\begin{document}`` and before
        ``\\end{document}`` when present), and its headings in order,
        outside comments and verbatim environments. Numbers start at the
        highest level used (chapters when there are any, else sections),
        and a heading resets the counters below it. Appendix lettering
        and direct ``\\setcounter`` commands are recognized, but arbitrary
        macro redefinitions cannot be evaluated.

    """

    lines = text.splitlines(keepends=True)
    first, last = _document_lines(lines)
    found = {
        number: heading
        for number, *heading in _headings(lines, first, last)
    }
    top = min(
        (level for level, _, _ in found.values() if level >= 0), default=1
    )
    counters: dict[int, int] = {}
    headings = []
    appendix = False
    for number, line in _text_lines(lines, first, last):
        if _APPENDIX.match(line):
            appendix = True
            counters.clear()
        reset = _SET_COUNTER.match(line)
        if reset is not None:
            _set_counter(
                counters, _LEVELS[reset.group(1)], int(reset.group(2)),
            )
        if number not in found:
            continue
        level, numbered, title = found[number]
        label = ""
        if numbered and level >= 0:
            _set_counter(counters, level, counters.get(level, 0) + 1)
            parts = [
                _appendix_number(counters.get(step, 0))
                if appendix and step == top
                else str(counters.get(step, 0))
                for step in range(top, level + 1)
            ]
            label = ".".join(parts)
        headings.append(LatexHeading(number, level, title, label))
    return first, last, headings


def latex_title(text: str) -> str | None:
    """Return the title of a LaTeX document.

    Parameters
    ----------
    text: str
        LaTeX source.

    Returns
    -------
    str | None
        The plain words of the first ``\\title{...}`` outside comments, or
        ``None`` when there is none or it is empty.

    """

    uncommented = "".join(
        re.sub(r"(?<!\\)%.*$", "", line)
        for line in text.splitlines(keepends=True)
    )
    match = _TITLE.search(uncommented)
    if match is None:
        return None
    title = _braced(uncommented, match.end())
    if title is None:
        return None
    return _plain(title) or None


def extract_source_units(source_file: SourceFile) -> list[SourceUnit]:
    """Return natural units from one LaTeX source file.

    Parameters
    ----------
    source_file: SourceFile
        Source file converted to text.

    Returns
    -------
    list[SourceUnit]
        Natural units in source order: the front matter, then one unit per
        sectioning command. The setup before ``\\begin{document}`` is not
        included.

    """

    lines = source_file.text.splitlines(keepends=True)
    first, last = _document_lines(lines)
    return _marked_units(source_file.path, lines, [
        (line, {"kind": "latex_section", "section": title or None})
        for line, _, _, title in _headings(lines, first, last)
    ], {"kind": "latex_front"}, first=first, last=last)
