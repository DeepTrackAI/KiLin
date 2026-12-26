"""Extract literal LaTeX bibliography names and resolve selected paths.

This neutral core module never opens files, follows TeX input commands,
parses bibliography entries or determines which bibliography a tool uses.

Key Features
------------
- Literal directive parsing without expansion or file access.
- Deterministic, selection-only companion resolution.
- Comment and verbatim-example masking for discovery.

Module Structure
----------------
- ``bibliography_names`` extracts literal directive arguments in order.
- ``resolve_companion`` resolves only names in an authorized collection.
- ``discovery_text`` masks comments and verbatim examples for discovery.

Examples
--------
>>> bibliography_names(r"\\bibliography{first,second.bib}")
('first', 'second.bib')

"""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path, PurePosixPath, PureWindowsPath
import posixpath
import re
from typing import Final

from kilin.languages import MESSAGES

__all__ = []

_TEXTS: Final = MESSAGES.incomplete_answers

_BIB_FILES: Final[re.Pattern[str]] = re.compile(
    r"(?<!\\)\\(?:bibliography|addbibresource)\s*"
    r"(?:\[[^\]]*\])?\s*\{([^{}]*)\}"
)
_COMMENT: Final[re.Pattern[str]] = re.compile(r"(?<!\\)(?:\\\\)*%.*$")
_BRACE: Final[re.Pattern[str]] = re.compile(r"\\[^\n]|[{}]")
_VERBATIM: Final[re.Pattern[str]] = re.compile(
    r"\\begin\s*\{(verbatim\*?|lstlisting|minted|comment|Verbatim)\}"
)
_INLINE_VERB: Final[re.Pattern[str]] = re.compile(
    r"(?<!\\)\\verb\*?([^a-zA-Z\s]).*?\1"
)


def bibliography_names(
    text: str, *, top_level_only: bool = False,
) -> tuple[str, ...]:
    """Return nonempty literal bibliography arguments in directive order.

    Parameters
    ----------
    text: str
        LaTeX with comments and examples already masked by the caller.
    top_level_only: bool, optional
        Ignore directives nested in brace groups for conservative discovery.

    Returns
    -------
    tuple[str, ...]
        Names from ``bibliography`` and ``addbibresource`` directives.
        No macro expansion or file access is performed.

    """
    names = []
    depth, position = 0, 0
    for match in _BIB_FILES.finditer(text):
        if top_level_only:
            # Do not infer dependencies from macro definitions or examples
            # nested in argument groups. Escaped braces are not groups.
            for token in _BRACE.finditer(text, position, match.start()):
                if token.group() == "{":
                    depth += 1
                elif token.group() == "}":
                    depth = max(depth - 1, 0)
            position = match.end()
            if depth:
                continue
        names.extend(name.strip() for name in match.group(1).split(",")
                     if name.strip())
    return tuple(names)


def discovery_text(text: str) -> str:
    """Mask comments and verbatim examples before literal discovery.

    Parameters
    ----------
    text: str
        Complete selected LaTeX source text.

    Returns
    -------
    str
        Text suitable for conservative directive recognition. Lines in
        verbatim-like environments are ignored, including their boundaries.

    """
    lines = []
    inside = None
    for line in text.splitlines():
        if inside is not None:
            if re.search(r"\\end\s*\{" + re.escape(inside) + r"\}", line):
                inside = None
            lines.append("")
            continue
        line = _COMMENT.sub("", _INLINE_VERB.sub("", line))
        match = _VERBATIM.search(line)
        if match:
            name = match.group(1)
            if not re.search(r"\\end\s*\{" + re.escape(name) + r"\}",
                             line[match.end():]):
                inside = name
            lines.append("")
        else:
            lines.append(line)
    return "\n".join(lines)


def resolve_companion(
    name: str,
    paper: Path,
    available: Collection[Path],
) -> tuple[Path | None, str]:
    """Find a selected companion, preferring the paper's own directory.

    Parameters
    ----------
    name: str
        A LaTeX bibliography argument or expected compiled bibliography.
    paper: pathlib.Path
        Source-relative path of the referring LaTeX document.
    available: Collection[pathlib.Path]
        Authorized source-relative bibliography paths.

    Returns
    -------
    tuple[pathlib.Path | None, str]
        Chosen source-relative path and an empty diagnostic, or ``None``
        and an explanation. Duplicate basenames without a local match
        remain ambiguous instead of selecting an unrelated bibliography.

    """

    raw = name.strip()
    posix = PurePosixPath(raw)
    windows = PureWindowsPath(raw)
    if (
        not raw or not posix.name or posix.name == ".."
        or any(ord(character) < 32 for character in raw)
        or ":" in raw or "\\" in raw or posix.is_absolute()
        or windows.is_absolute() or windows.drive
    ):
        return None, _TEXTS.INVALID_PATH.format(name=name)
    suffix = posix.suffix.lower()
    if suffix not in {".bib", ".bbl"}:
        posix = posix.with_name(posix.name + ".bib")
    relative = PurePosixPath(posixpath.normpath(
        (PurePosixPath(paper.parent.as_posix()) / posix).as_posix()
    ))
    if ".." in relative.parts or relative.is_absolute():
        return None, _TEXTS.OUTSIDE_SOURCES.format(name=name)
    local = Path(relative.as_posix())
    if local in available:
        return local, ""
    if "/" in raw:
        return None, name
    matches = [
        path for path in available
        if path.name.casefold() == posix.name.casefold()
    ]
    if len(matches) == 1:
        return matches[0], ""
    if len(matches) > 1:
        return None, _TEXTS.AMBIGUOUS_NAME.format(name=name)
    return None, name
