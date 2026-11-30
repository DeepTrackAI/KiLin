"""Distinguish bibliography containers from independent document candidates.

Bibliographies are selected physical files, not independent publications.
The same path remains eligible for exact lookup, literal scanning, and
file inventory. This module neither classifies papers nor grants file access.

Key Features
------------
- Case-insensitive intrinsic bibliography detection.
- Deterministic recognition of explicit bibliography lookup and paper scope.

Module Structure
----------------
- ``is_bibliography``: recognize bibliography containers.
- ``document_candidate``: exclude bibliography containers from discovery.
- ``bibliography_lookup``: identify an explicit bibliography operand.
- ``paper_request``: recognize paper-oriented wording, not generic file counts.

Examples
--------
>>> from pathlib import Path
>>> from kilin.source_eligibility import document_candidate
>>> document_candidate(Path("references.BIB"))
False
>>> document_candidate(Path("report.pdf"))
True

The latter result does not establish that a report is a scientific paper.

"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import re
from typing import Final

__all__ = [
    "is_bibliography", "document_candidate", "bibliography_lookup",
    "paper_request",
]

_BIBLIOGRAPHY_SUFFIXES: Final[frozenset[str]] = frozenset({".bib", ".bbl"})
_PAPER_WORDS = re.compile(
    r"\b(?:papers?|articles?|stud(?:y|ies)|publications?|preprints?|"
    r"manuscripts?)\b", re.IGNORECASE,
)
_BIBLIOGRAPHY_WORDS = re.compile(
    r"\b(?:bibliograph(?:y|ies|ic)|bibtex|citation keys?|bib entries)\b",
    re.IGNORECASE,
)
_BIBLIOGRAPHY_OPERAND = re.compile(
    r"\.(?:bib|bbl)(?![\w]|\.\w)", re.IGNORECASE,
)
_LOOKUP_WORDS = re.compile(
    r"\b(?:bibliograph(?:y|ic)|bibtex)\s+(?:keys?|entries|entry|"
    r"database|files?|metadata)\b|\bcitation keys?\b|"
    r"\b(?:in|from)\s+(?:(?:the|a|my|our)\s+)?"
    r"(?:bibliography|bibtex)\b", re.IGNORECASE,
)
_QUOTED_TERMS = re.compile(r'"[^"\n]*"|“[^”\n]*”|`[^`\n]*`')


def is_bibliography(path: Path) -> bool:
    """Return whether a path names a bibliography container.

    Parameters
    ----------
    path: pathlib.Path
        Selected source-relative file path.

    Returns
    -------
    bool
        True for BibTeX or compiled LaTeX bibliography suffixes.

    """

    return path.suffix.casefold() in _BIBLIOGRAPHY_SUFFIXES


def document_candidate(path: Path) -> bool:
    """Return whether a file can be an independent document candidate.

    Parameters
    ----------
    path: pathlib.Path
        Selected source-relative file path.

    Returns
    -------
    bool
        False for bibliography containers. True does not establish a paper.

    """

    return not is_bibliography(path)


def bibliography_lookup(
    question: str, scope: Sequence[Path] = (),
) -> bool:
    """Recognize a bibliography-specific operand before document discovery.

    Parameters
    ----------
    question: str
        User's request or explicit retrieval query.
    scope: Sequence[pathlib.Path], optional
        Explicitly selected paths. Defaults to an empty scope.

    Returns
    -------
    bool
        True for a scope explicitly including a bibliography, a filename,
        or bibliography-specific lookup wording. General paper requests are
        not reinterpreted as bibliography lookup merely for mentioning one.

    """

    return (
        any(is_bibliography(path) for path in scope)
        or bool(_BIBLIOGRAPHY_OPERAND.search(question))
        or bool(_BIBLIOGRAPHY_WORDS.search(question)) and (
            not _PAPER_WORDS.search(question)
            or bool(_LOOKUP_WORDS.search(question))
        )
    )


def paper_request(question: str) -> bool:
    """Recognize requests about papers rather than all physical files.

    Parameters
    ----------
    question: str
        User's request.

    Returns
    -------
    bool
        True for paper-oriented wording without explicit bibliography lookup.

    """

    wording = _QUOTED_TERMS.sub("", question)
    return bool(_PAPER_WORDS.search(wording)) and not bibliography_lookup(
        question
    )
