"""Read the citations and bibliography of a LaTeX paper.

Private to ``reference_check``. A LaTeX paper cites with ``\\cite{key}``
and keeps its references in a ``thebibliography`` environment, a compiled
``.bbl`` file, or a ``.bib`` database, so the PDF-oriented reference list
and number search find nothing in it. This module turns a ``.tex`` paper
into what the checker already works with:

1. **Entries**: the references, numbered, with readable text for matching
   them to the project's files. ``\\bibitem`` entries keep the order LaTeX
   prints them in; ``.bib`` entries have inferred numbers in order of
   first citation, not necessarily the compiled bibliography's order.
   Only cited ``.bib`` entries are listed.
2. **Body**: the paper's passages with each citation command written as
   the numbers it prints ("[2, 5]") and the rest of the LaTeX reduced to
   readable text, line by line, so line numbers stay those of the file.

Everything is deterministic and model-free. Keys cited but missing from
the bibliography are reported, not numbered.

Key Features
------------

- **Three bibliography sources**

    ``thebibliography`` in the file, then the ``.bbl`` file beside it,
    then explicitly selected ``.bib`` files named by
    ``\\bibliography`` or ``\\addbibresource``. No file is
    discovered or opened outside the authorized source selection.

- **Styles of publishers**

    What a BibTeX style writes around the words of an entry, such as the
    names of its fields, is left out.

- **Citation commands**

    ``\\cite``, ``\\citep``, ``\\citet``, ``\\parencite``, ``\\textcite``,
    ``\\autocite`` and the other ``cite`` commands, with several keys and
    optional notes; ``\\nocite`` lists without citing.

Module Structure
----------------

- ``LatexReferences`` and ``latex_references``

    The entries, the readable body, and notes on the bibliography.

- ``parse_bib`` and ``bib_entry_text``

    A ``.bib`` database, and one entry as a printed reference.

Examples
--------
>>> from kilin.tools.reference_check._latex import (
...     bib_entry_text, parse_bib)
>>> entry = parse_bib("@article{k, author={Lee, A.}, title={T}, year=2020}")
>>> bib_entry_text(entry["k"])
'Lee, A. (2020). T.'

"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
import re
from typing import Final

from kilin._latex_sources import bibliography_names, resolve_companion
from kilin.chunking import Chunk
from kilin.languages import MESSAGES
from kilin.tools._shared.author_year import with_authors
from kilin.tools._shared.latex_text import (
    LATEX_CITE,
    NOT_CITING,
    own_commands,
    readable_latex,
    without_comment,
)
from kilin.tools._shared.references import ReferenceEntry
from .languages import MESSAGES as _WORDS

__all__ = [
    "LatexReferences",
    "bib_entry_text",
    "latex_references",
    "parse_bib",
]

_SHARED: Final = MESSAGES.incomplete_answers

_BIBITEM: Final[re.Pattern[str]] = re.compile(r"\\bibitem\s*")
_ITEM_KEY: Final[re.Pattern[str]] = re.compile(r"\s*\{\s*([^{}]*?)\s*\}")
# "\begin{thebibliography}", and "mcitethebibliography" in chemistry.
_BIBLIOGRAPHY_BEGIN: Final[re.Pattern[str]] = re.compile(
    r"\\begin\s*\{\w*thebibliography\}"
)
_BIBLIOGRAPHY_END: Final[re.Pattern[str]] = re.compile(
    r"\\end\s*\{\w*thebibliography\}"
)
# What bibliography styles write and do not print: the name of a field
# ("\bibinfo {author} {Lee}"), the address of a preprint, whose number
# follows, the key of an entry, and how it ends.
_UNPRINTED: Final[re.Pattern[str]] = re.compile(
    r"\\(?:bib(?:info|field)|Eprint|BibitemShut|APACinsertmetastar)"
    r"\s*\{[^{}]*\}"
    r"|\\mcite[A-Za-z]+(?:\s*\{[^{}]*\})*"
)
# The dash for the authors of the entry before, as a command or as a line.
_BY_SAME: Final[re.Pattern[str]] = re.compile(
    r"\\bysame"
    r"|\\vrule(?:\s*(?:height|depth|width)\s*-?[\d.]+\s*[a-z]{2})+"
)
# A command of the style itself: "\mn@doi [Nature] {10.1000/182}".
_INTERNAL: Final[re.Pattern[str]] = re.compile(
    r"\\[A-Za-z]*@[A-Za-z@]*\s*(?:\[([^\[\]]*)\])?"
)
# "\href{address}{text}", up to the text.
_LINK: Final[re.Pattern[str]] = re.compile(
    r"\\href\s*\{([^{}]*)\}\s*(?=\{)"
)
# A command, a brace, space, or a word.
_TOKEN: Final[re.Pattern[str]] = re.compile(
    r"\\(?:[A-Za-z]+\*?|.)|[{}]|\s+|[^\\{}\s]+"
)
# What is left of a command between words: "Lee ,", "( )".
_LOOSE: Final[re.Pattern[str]] = re.compile(
    r"\s+(?=[,;:)]|\.(?:\s|$))|(?<=\()\s+"
)
_VERBATIM_BEGIN: Final[re.Pattern[str]] = re.compile(
    r"\\begin\s*\{(verbatim\*?|lstlisting|minted|comment|Verbatim)\}"
)
_BIB_HEAD: Final[re.Pattern[str]] = re.compile(r"@\s*(\w+)\s*([{(])")
_BIB_FIELD: Final[re.Pattern[str]] = re.compile(r"\s*,?\s*([\w-]+)\s*=\s*")
_BIB_BARE: Final[re.Pattern[str]] = re.compile(r"[^,#\s]+")
_BIB_JOIN: Final[re.Pattern[str]] = re.compile(r"\s*#\s*")
# Authors listed in a reference before "et al.".
_AUTHORS_SHOWN: Final[int] = 6
# Venue fields of a .bib entry, by preference.
_VENUES: Final[tuple[str, ...]] = (
    "journal", "journaltitle", "booktitle", "publisher", "school",
    "institution", "howpublished",
)


@dataclass(frozen=True, slots=True)
class LatexReferences:
    """A LaTeX paper's references, as the checker reads them.

    Attributes
    ----------
    entries: tuple[ReferenceEntry, ...]
        The numbered references, as printed text.
    body: tuple[Chunk, ...]
        The paper's passages as readable text, citations as numbers, the
        bibliography environment left out.
    keys: dict[int, str]
        The citation key of each reference number.
    source: str
        Where the references come from: ``thebibliography``, a ``.bbl`` or
        ``.bib`` file name, or ``""`` when none was found.
    undefined: tuple[str, ...]
        Keys cited in the text but not in the bibliography, in order.
    unavailable: tuple[str, ...]
        Bibliography declarations not resolved to an authorized file.

    """

    entries: tuple[ReferenceEntry, ...]
    body: tuple[Chunk, ...]
    keys: dict[int, str]
    source: str
    undefined: tuple[str, ...]
    unavailable: tuple[str, ...] = ()

    @property
    def note(self) -> str:
        """Return a note on where the references come from.

        Returns
        -------
        str
            One or two sentences for the report.

        """

        notes = []
        if not self.source:
            notes.append(_WORDS.NO_BIBLIOGRAPHY)
        elif self.source.endswith(".bib"):
            notes.append(_WORDS.FROM_DATABASE.format(name=self.source))
        else:
            notes.append(_WORDS.FROM_FILE.format(name=self.source))
        if self.unavailable:
            notes.append(_WORDS.FILES_MISSING.format(
                names=", ".join(self.unavailable)))
        if self.undefined:
            notes.append(_WORDS.KEYS_MISSING.format(
                keys=", ".join(f"`{key}`" for key in self.undefined)))
        return " ".join(notes)


def latex_references(
    passages: Sequence[Chunk],
    file: Path | bytes | None,
    *,
    paper: Path | None = None,
    bibliography_files: Mapping[Path, Path | bytes] | None = None,
    selected_bibliographies: tuple[Path, ...] | None = None,
) -> LatexReferences:
    """Read a LaTeX paper's references from authorized source files.

    Parameters
    ----------
    passages: Sequence[Chunk]
        The paper's indexed passages.
    file: pathlib.Path | bytes | None
        The whole ``.tex`` file or its content; None when only the passages
        are available.
    paper: pathlib.Path | None, optional
        The paper's path in the project. Defaults to that of the first
        passage.
    bibliography_files: Mapping[pathlib.Path, Path | bytes] | None, optional
        The ``.bbl`` and ``.bib`` files that may be read, by their path in
        the project. No other one is opened. Defaults to ``None``.
    selected_bibliographies: tuple[pathlib.Path, ...] | None, optional
        The paths of all bibliography files of the project, to say that one
        named by the paper is there but not linked to it, or that its name
        is not unique. Files in ``bibliography_files`` are then read also
        when the paper does not name them, because the user linked them.
        Defaults to ``None``: only files that the paper names are read.

    Returns
    -------
    LatexReferences
        Entries, readable body, and notes. A bibliography file that is
        missing or not unique is named in the notes; no other file takes
        its place.

    """

    ordered = sorted(passages, key=lambda chunk: chunk.start_line)
    path = paper or (ordered[0].path if ordered else Path("paper.tex"))
    available = bibliography_files or {}
    linked = selected_bibliographies is not None
    selected = (tuple(available) if not linked else selected_bibliographies)
    numbered = _numbered_lines(
        _read(file) if file is not None else "", ordered
    )
    ignored = _verbatim_lines(numbered)
    uncommented = _lines_joined(
        "" if number in ignored else line for number, line in numbered
    )
    commands = own_commands(uncommented)
    cited = list(dict.fromkeys(
        key
        for match in LATEX_CITE.finditer(uncommented)
        if match["name"].lower() not in NOT_CITING
        for key in _keys(match["keys"])
    ))

    items, source = _bibitems(uncommented, commands), "thebibliography"
    if not items:
        bbl_path, _ = resolve_companion(path.stem + ".bbl", path, selected)
        if linked and bbl_path not in available:
            # Only accepted links authorize compiled companions. A single
            # manually linked alternative is unambiguous.
            compiled = [p for p in available if p.suffix.lower() == ".bbl"]
            bbl_path = compiled[0] if len(compiled) == 1 else None
        if bbl_path is not None and bbl_path in available:
            items = _bibitems(
                _lines_joined(_read(available[bbl_path]).splitlines()))
            source = bbl_path.as_posix()
    unavailable: tuple[str, ...] = ()
    if items:
        keys = {number: key for number, (key, _) in enumerate(items, 1)}
        entries = tuple(
            ReferenceEntry(number, text, True)
            for number, (_, text) in enumerate(items, 1)
        )
    else:
        database, source, unavailable = _bib_database(
            uncommented, path, available, selected_bibliographies
        )
        listed = [key for key in cited if key in database]
        keys = dict(enumerate(listed, 1))
        entries = tuple(
            ReferenceEntry(number, bib_entry_text(database[key]), True)
            for number, key in keys.items()
        )
    numbers = {key: number for number, key in keys.items()}
    undefined = tuple(key for key in cited if key not in numbers)
    skipped = _bibliography_lines(numbered) | ignored
    body = tuple(
        _readable_chunk(chunk, numbers, skipped, commands)
        for chunk in ordered
    )
    return LatexReferences(
        entries, body, keys, source if entries else "", undefined,
        unavailable,
    )


def _read(file: Path | bytes) -> str:
    """Return a text file's content, or ``""`` when it cannot be read.

    Parameters
    ----------
    file: pathlib.Path | bytes
        The file or its content.

    Returns
    -------
    str
        Its text, undecodable bytes replaced.

    """

    if isinstance(file, bytes):
        return file.decode("utf-8", errors="replace")
    try:
        return file.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _lines_joined(lines: Iterable[str]) -> str:
    """Return the text of a LaTeX file without its comments.

    Parameters
    ----------
    lines: Iterable[str]
        Its lines. A bibliography style breaks words and addresses with a
        "%" at the end of a line.

    Returns
    -------
    str
        The text. A line with a comment goes on with the next one.

    """

    joined = []
    for line in lines:
        line = line.lstrip()
        printed = without_comment(line)
        joined.append(printed if printed != line else f"{line}\n")
    return "".join(joined)


def _keys(text: str) -> list[str]:
    """Return the keys of a citation command's argument.

    Parameters
    ----------
    text: str
        The argument, such as ``"smith20, lee21"``.

    Returns
    -------
    list[str]
        Nonempty keys, stripped.

    """

    return [key.strip() for key in text.split(",") if key.strip()]


def _bibitems(
    text: str, commands: Mapping[str, str] | None = None
) -> list[tuple[str, str]]:
    """Return the ``\\bibitem`` entries of a ``thebibliography``.

    Parameters
    ----------
    text: str
        LaTeX text without comments: a paper or a ``.bbl`` file.
    commands: Mapping[str, str] | None, optional
        The commands that the paper defines. Defaults to ``None``, also
        for a ``.bbl`` file: its definitions serve the bibliography style.

    Returns
    -------
    list[tuple[str, str]]
        Each entry's key and readable text, in printed order, with the names
        for a dash that stands for the authors of the entry before; empty
        when there is no ``thebibliography`` environment.

    """

    begin = _BIBLIOGRAPHY_BEGIN.search(text)
    if begin is None:
        return []
    end = _BIBLIOGRAPHY_END.search(text, begin.end())
    block = text[begin.end():end.start() if end else len(text)]
    found = []
    for match in _BIBITEM.finditer(block):
        position = match.end()
        if block.startswith("[", position):  # Its label, for citations.
            position = _closing(block, position + 1, "[", "]") + 1
        if key := _ITEM_KEY.match(block, position):
            found.append((match.start(), key))
    stops = [*(start for start, _ in found[1:]), len(block)]
    texts = with_authors([
        _item_text(block[key.end():stop], commands)
        for (_, key), stop in zip(found, stops)
    ])
    return [(key[1], text) for (_, key), text in zip(found, texts)]


def _item_text(entry: str, commands: Mapping[str, str] | None) -> str:
    """Return a ``\\bibitem`` entry as it is printed.

    Parameters
    ----------
    entry: str
        What a bibliography style has written for one reference, in one or
        more lines without comments.
    commands: Mapping[str, str] | None
        The commands that the paper defines.

    Returns
    -------
    str
        Its words on one line. The address of a link comes last, unless the
        words have it, because it can stand in front of the journal.

    """

    entry = _BY_SAME.sub("———", _UNPRINTED.sub("", entry))
    entry = _INTERNAL.sub(r" \1 ", entry)
    links = [_readable_line(link, {}).strip() for link in _LINK.findall(entry)]
    words = _readable_line(
        _arguments_apart(_LINK.sub("", entry)), {}, commands, named=False)
    words = _LOOSE.sub("", " ".join(words.split()))
    return " ".join([words, *(
        link for link in links if link.split("doi.org/")[-1] not in words
    )])


def _arguments_apart(text: str) -> str:
    """Return LaTeX text with a space between the arguments of a command.

    Parameters
    ----------
    text: str
        The text. "\\journal{Nature}{521}{436}" prints a comma or the like
        in between, and "\\title {Deep Learning} {Deep learning}" only one
        of two.

    Returns
    -------
    str
        The text with the arguments apart, and the same one only once.

    """

    parts: list[str] = []
    # For each open brace, whether it is an argument, where it begins, and
    # the argument before it.
    opened: list[tuple[bool, int, str]] = []
    argument, before = False, ""
    for token in _TOKEN.findall(text):
        if token == "{":
            opened.append((argument, len(parts), before))
            token = " {" if argument and before else token
            argument, before = False, ""
        elif token == "}" and opened:
            argument, start, last = opened.pop()
            before = re.sub(r"[{}]", "", "".join(parts[start:])).strip()
            before = before.casefold()
            if argument and before and before == last:
                del parts[start:]
                continue
        elif not token.isspace():
            # Shorter names are those of accents.
            argument, before = len(token) > 3 and token[0] == "\\", ""
        parts.append(token)
    return "".join(parts)


def _bib_database(
    text: str,
    paper: Path,
    available: Mapping[Path, Path | bytes],
    selected_bibliographies: tuple[Path, ...] | None = None,
) -> tuple[dict[str, dict[str, str]], str, tuple[str, ...]]:
    """Read only selected ``.bib`` files named by a LaTeX paper.

    Parameters
    ----------
    text: str
        The paper's LaTeX without comments, setup included.
    paper: pathlib.Path
        Source-relative path of the citing paper.
    available: Mapping[pathlib.Path, pathlib.Path | bytes]
        The bibliography files that may be read.
    selected_bibliographies: tuple[pathlib.Path, ...] | None, optional
        The paths of all bibliography files of the project, as in
        ``latex_references``. Defaults to ``None``.

    Returns
    -------
    tuple[dict[str, dict[str, str]], str, tuple[str, ...]]
        The entries by key, the names of the files read, and those that are
        missing or not unique. When two files have the same key, the first
        file counts.

    """

    database: dict[str, dict[str, str]] = {}
    found = []
    unavailable = []
    linked = selected_bibliographies is not None
    selected = tuple(available) if not linked else selected_bibliographies
    ordered = []
    for name in bibliography_names(text):
        path, problem = resolve_companion(name, paper, selected)
        if path is None or path not in available:
            unavailable.append(problem or _SHARED.NOT_LINKED.format(name=name))
            continue
        if path not in ordered:
            ordered.append(path)
    if linked:
        ordered.extend(p for p in sorted(available, key=Path.as_posix)
                       if p not in ordered and p.suffix.lower() == ".bib")
    for path in ordered:
        content = _read(available[path])
        if not content:
            unavailable.append(path.as_posix())
            continue
        found.append(path.as_posix())
        for key, fields in parse_bib(content).items():
            database.setdefault(key, fields)
    return database, ", ".join(found), tuple(unavailable)


def parse_bib(text: str) -> dict[str, dict[str, str]]:
    """Parse a BibTeX database.

    Parameters
    ----------
    text: str
        The ``.bib`` file's content.

    Returns
    -------
    dict[str, dict[str, str]]
        Each entry's fields by key, field names in lower case, values
        with their outer braces or quotes removed; ``type`` holds the
        entry type. ``@string`` abbreviations are expanded where they are
        used ("jn" for ``@string{jn = "Nature"}``); ``@comment`` and
        ``@preamble`` are skipped, and so are entries that do not close.

    """

    entries: dict[str, dict[str, str]] = {}
    strings: dict[str, str] = {}
    position = 0
    while True:
        at = text.find("@", position)
        if at < 0:
            return entries
        head = _BIB_HEAD.match(text, at)
        if head is None:
            position = at + 1
            continue
        kind = head.group(1).lower()
        closing = "}" if head.group(2) == "{" else ")"
        end = _closing(text, head.end(), head.group(2), closing)
        if end < 0:
            return entries
        position = end + 1
        if kind == "string":
            strings.update(_bib_fields(text[head.end():end], strings))
            continue
        if kind in ("comment", "preamble"):
            continue
        key, comma, rest = text[head.end():end].partition(",")
        if not comma or not key.strip():
            continue
        fields = _bib_fields(rest, strings)
        fields["type"] = kind
        entries.setdefault(key.strip(), fields)


def _closing(text: str, start: int, opening: str, closing: str) -> int:
    """Return the position of the bracket that closes an entry.

    Parameters
    ----------
    text: str
        The text.
    start: int
        Position just after the opening bracket.
    opening: str
        The opening bracket, ``{`` or ``(``.
    closing: str
        The closing bracket.

    Returns
    -------
    int
        The closing bracket's position, or -1 when it does not close.

    """

    depth = 1
    for position in range(start, len(text)):
        character = text[position]
        if character == opening:
            depth += 1
        elif character == closing:
            depth -= 1
            if depth == 0:
                return position
    return -1


def _bib_fields(text: str, strings: dict[str, str]) -> dict[str, str]:
    """Return the fields of one ``.bib`` entry.

    Parameters
    ----------
    text: str
        The entry after its key: ``name = {value}, ...``.
    strings: dict[str, str]
        ``@string`` abbreviations by lower-case name.

    Returns
    -------
    dict[str, str]
        Values by lower-case field name; parts joined by ``#`` are
        concatenated, and a bare word that is an abbreviation is
        expanded.

    """

    fields: dict[str, str] = {}
    position = 0
    while True:
        match = _BIB_FIELD.match(text, position)
        if match is None:
            return fields
        position = match.end()
        parts = []
        while position < len(text):
            character = text[position]
            if character == "{":
                end = _closing(text, position + 1, "{", "}")
                end = len(text) if end < 0 else end
                parts.append(text[position + 1:end])
                position = end + 1
            elif character == '"':
                end = text.find('"', position + 1)
                end = len(text) if end < 0 else end
                parts.append(text[position + 1:end])
                position = end + 1
            else:
                bare = _BIB_BARE.match(text, position)
                if bare is None:
                    break
                word = bare.group(0)
                parts.append(strings.get(word.lower(), word))
                position = bare.end()
            joined = _BIB_JOIN.match(text, position)
            if joined is None:
                break
            position = joined.end()
        fields[match.group(1).lower()] = "".join(parts)


def _field(fields: dict[str, str], name: str) -> str:
    """Return one ``.bib`` field as readable text.

    Parameters
    ----------
    fields: dict[str, str]
        The entry's fields.
    name: str
        Field name.

    Returns
    -------
    str
        The field's readable text on one line, or ``""``.

    """

    # A "%" begins no comment in such a file.
    value = re.sub(r"(?<!\\)%", r"\\%", fields.get(name, ""))
    return " ".join(_readable_line(value, {}).split())


def bib_entry_text(fields: dict[str, str]) -> str:
    """Return a ``.bib`` entry as a printed reference.

    Parameters
    ----------
    fields: dict[str, str]
        The entry's fields (``parse_bib``).

    Returns
    -------
    str
        "Authors (year). Title. Venue, volume, pages. doi:..." with the
        parts the entry has, LaTeX reduced to readable text, at most six
        authors before "et al.".

    """

    names = _field(fields, "author") or _field(fields, "editor")
    authors = [
        author.strip() for author in re.split(r"\s+and\s+", names)
        if author.strip()
    ]
    # "Lee, B. and others" says that there are more.
    more = authors[-1:] == ["others"]
    if more or len(authors) > _AUTHORS_SHOWN:
        authors = [*authors[:-1 if more else None][:_AUTHORS_SHOWN], "et al."]
    year = _field(fields, "year") or _field(fields, "date")[:4]
    head = "; ".join(authors)
    if year:
        head = f"{head} ({year})" if head else f"({year})"
    venue = next(
        (_field(fields, name) for name in _VENUES if _field(fields, name)),
        "",
    )
    details = ", ".join(
        part
        for part in (venue, _field(fields, "volume"), _field(fields, "pages"))
        if part
    )
    parts = [
        part for part in (head, _field(fields, "title"), details) if part
    ]
    text = ". ".join(parts) + "." if parts else ""
    if _field(fields, "doi"):
        text += f" doi:{_field(fields, 'doi')}"
    elif _field(fields, "eprint"):
        text += f" arXiv:{_field(fields, 'eprint')}"
    return text.strip()


def _numbered_lines(
    source_text: str, passages: Sequence[Chunk]
) -> list[tuple[int, str]]:
    """Return the lines of a paper with their numbers.

    Parameters
    ----------
    source_text: str
        The paper's file text, or ``""`` when it could not be read.
    passages: Sequence[Chunk]
        The paper's passages, used when the file text is missing.

    Returns
    -------
    list[tuple[int, str]]
        One-based numbers and lines, in order. Lines end where the reader
        of source files ends them (``str.splitlines``), also at a page
        break, so the numbers agree with those of the passages.

    """

    if source_text:
        return list(enumerate(source_text.splitlines(), start=1))
    return sorted({
        (chunk.start_line + offset, line)
        for chunk in passages
        for offset, line in enumerate(chunk.text.splitlines())
    })


def _verbatim_lines(numbered: Sequence[tuple[int, str]]) -> frozenset[int]:
    """Locate LaTeX example lines whose citation commands are not prose.

    Parameters
    ----------
    numbered: Sequence[tuple[int, str]]
        The paper's lines (``_numbered_lines``).

    Returns
    -------
    frozenset[int]
        One-based lines in verbatim-like environments, including their
        opening and closing commands. These cannot generate citations.

    """

    inside: str | None = None
    ignored = set()
    for number, line in numbered:
        if inside is not None:
            ignored.add(number)
            if re.search(rf"\\end\s*\{{{re.escape(inside)}\}}", line):
                inside = None
            continue
        match = _VERBATIM_BEGIN.search(without_comment(line))
        if match is not None:
            ignored.add(number)
            name = match.group(1)
            if not re.search(
                rf"\\end\s*\{{{re.escape(name)}\}}", line
            ):
                inside = name
    return frozenset(ignored)


def _bibliography_lines(
    numbered: Sequence[tuple[int, str]]
) -> frozenset[int]:
    """Return the line numbers of a ``thebibliography`` environment.

    Parameters
    ----------
    numbered: Sequence[tuple[int, str]]
        The paper's lines (``_numbered_lines``).

    Returns
    -------
    frozenset[int]
        One-based lines from ``\\begin{thebibliography}`` to its end,
        whichever passages they fall in.

    """

    inside = False
    lines = set()
    for number, line in numbered:
        line = without_comment(line)
        if _BIBLIOGRAPHY_BEGIN.search(line):
            inside = True
        if inside:
            lines.add(number)
            if _BIBLIOGRAPHY_END.search(line):
                inside = False
    return frozenset(lines)


def _readable_chunk(
    chunk: Chunk, numbers: dict[str, int], skipped: frozenset[int],
    commands: Mapping[str, str],
) -> Chunk:
    """Return a passage as readable text, citations as numbers.

    Parameters
    ----------
    chunk: Chunk
        A LaTeX passage.
    numbers: dict[str, int]
        Reference number by citation key.
    skipped: frozenset[int]
        One-based lines to leave blank: the bibliography.
    commands: Mapping[str, str]
        The commands that the paper defines.

    Returns
    -------
    Chunk
        The same passage, each line reduced to readable text, so line
        numbers are kept.

    """

    readable = "\n".join(
        "" if chunk.start_line + offset in skipped
        else _readable_line(line, numbers, commands)
        for offset, line in enumerate(chunk.text.splitlines())
    )
    return replace(
        chunk, text=readable + "\n" * chunk.text.endswith("\n")
    )


def _citation_numbers(match: re.Match[str], numbers: dict[str, int]) -> str:
    """Return a citation command as the numbers it prints.

    Parameters
    ----------
    match: re.Match[str]
        The citation command (``LATEX_CITE``).
    numbers: dict[str, int]
        Reference number by citation key.

    Returns
    -------
    str
        "[2, 5]"; "[?]" when no key has a number; ``""`` for ``\\nocite``.

    """

    if match["name"].lower() in NOT_CITING:
        if match["name"].lower() == "nocite":
            return ""
        return ", ".join(_keys(match["keys"]))
    found = [
        str(numbers[key]) for key in _keys(match["keys"]) if key in numbers
    ]
    return f"[{', '.join(found)}]" if found else "[?]"


def _readable_line(
    line: str, numbers: dict[str, int],
    commands: Mapping[str, str] | None = None, *, named: bool = True,
) -> str:
    """Return one line of LaTeX as readable text.

    Parameters
    ----------
    line: str
        One line.
    numbers: dict[str, int]
        Reference number by citation key.
    commands: Mapping[str, str] | None, optional
        The commands that the paper defines. Defaults to ``None``.
    named: bool, optional
        Whether an unknown command that is used like a word is printed as
        its name, as in ``readable_latex``. Defaults to True.

    Returns
    -------
    str
        Its readable text (``_shared.latex_text.readable_latex``), with
        citations as "[2, 5]" (``_citation_numbers``).

    """

    return readable_latex(
        line, lambda match: _citation_numbers(match, numbers), commands,
        named=named,
    )
