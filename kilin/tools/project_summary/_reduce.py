"""Write a project report from every document's notes and checks.

Private to ``project_summary``. After the map step (``_mapping``) has read
each document, this module writes the report:

1. **Sections from all documents** (``notes``): one model call per
   section, from every document's note for it, citing files as ``[n]``.
   When the notes do not fit in one call, they are first condensed in
   groups, keeping their citations.
2. **Chosen documents** (``{key_documents}``): the model picks document
   numbers; code writes their titles.
3. **Per-document sections**: assembled by code from the checks, one entry
   or table row per matching document, with how many documents match and
   which are unclear, so no model can drop or invent an entry.
4. **The documents covered** (``{documents}``) and the list closing the
   report, written by code.

Many functions take ``logical``: it is True when a document has several
files. The number of a document is then written ``G3``, and ``[3]`` always
means a file. Otherwise both numbers are the same, and ``[3]`` stands for
the document.

Key Features
------------

- **Synthesis, not lists**

    Sections from all documents compare and group them, citing each.

- **Entries by code**

    Per-document sections and counts are never written by the model.

Module Structure
----------------

- ``note_groups`` and ``notes_text``

    Split notes into groups that fit one call, and write them for it.

- ``condense_prompt``, ``section_prompt``, ``fix_prompt``,
  ``headline_prompt`` and ``key_documents_prompt``

    The model calls that write the report.

- ``chosen_numbers``

    The document numbers a reply chooses.

- ``citation_problem``, ``clean_citations`` and ``cite_document_names``

    Whether a section cites documents as it must, its invalid citations
    removed, and documents named in the text ("Document 4") written as
    citations.

- ``statement_citation_problem``, ``support_problem``,
  ``numeric_support_problem``, ``agreement_problem`` and
  ``coverage_problem``

    Whether every statement has a citation, whether the cited file has its
    words and numbers, whether an agreement cites two documents, and
    whether a section leaves out a document.

- ``fitted_headline``

    A headline that is still too long after the repairs, cut at a word.

- ``per_document_markdown``, ``documents_line`` and ``documents_list``

    The parts written by code.

- ``physical_marker``

    Citation numbers as a citation.

Examples
--------
>>> from kilin.tools.project_summary._reduce import chosen_numbers
>>> chosen_numbers("NUMBERS: 3, 7, 3, 99", 10, 2)
[3, 7]

"""

from __future__ import annotations

from collections.abc import Collection, Iterator, Mapping, Sequence
import re
from typing import Final

from kilin.languages import counted
from kilin._model_completion import strip_thinking
from kilin.chunking import Chunk
from kilin.retrievals.document_reading import estimate_tokens
from kilin.tools._shared.planning import pack
from kilin.tools._shared.report_templates import (
    ReportTemplate,
    TemplateSection,
    length_target,
)
from ._documents import ProjectDocument
from ._facts import (
    _FACT_NUMBER,
    _QUANTITY,
    _comparisons,
    _number,
    topic_stems,
)
from ._mapping import (
    CHECK_NOT_FOUND,
    CHECK_UNCLEAR,
    CHECK_YES,
    DocumentNotes,
)
from .languages import DOCUMENTS as _PAPER, MESSAGES as _WORDS

__all__ = [
    "chosen_numbers",
    "physical_marker",
    "agreement_problem",
    "citation_problem",
    "statement_citation_problem",
    "cite_document_names",
    "clean_citations",
    "coverage_problem",
    "fitted_headline",
    "support_problem",
    "condense_prompt",
    "documents_line",
    "documents_list",
    "fix_prompt",
    "headline_prompt",
    "key_documents_prompt",
    "note_groups",
    "notes_text",
    "numeric_support_problem",
    "per_document_markdown",
    "section_prompt",
]

_SYSTEM: Final[str] = (
    "You write one section of a report on a collection of scientific "
    "documents, from notes on each document. Say only what the notes say. "
    "After each statement, cite the physical sources it rests on by the "
    "numbers "
    "the notes give, in brackets, such as [2] or [1, 4]. Never refer to a "
    "document as \"Document 2\" or \"the first document\": cite it. "
    "Compare and group the documents; do not describe them one by one. An "
    "agreement or a disagreement involves at least two different "
    "documents; one document's strengths and limits are not a "
    "disagreement. Do not claim that the documents lack something unless "
    "the notes show it."
)
_NO_NOTES: Final[str] = "(no document says anything about this)"
_PHYSICAL_SOURCES: Final[str] = (
    " Cite the physical sources using their existing [n] IDs."
    " G labels identify logical documents, not citations."
    " A shared supplement is not independent confirmation."
)
# The problem of a section that names documents. Fixing it takes nothing from
# the notes (see ``fix_prompt``).
_NAMES_DOCUMENTS: Final[str] = (
    "It names documents in the text (\"Document 4\", \"Document [4]\") "
    "instead of citing them; cite them as [4] after the statement, without "
    "the word Document."
)
# A bracketed citation, and one naming a document in prose ("Document 4",
# "Documents 1 and 2").
_BRACKETS = re.compile(r"\[([^\[\]]{1,40})\]")
_DOCUMENT_WORDS = re.compile(r"\bDocuments?\s+\[?\d", re.IGNORECASE)
# Documents named in the text: "Document 4", "Document [4]", "Documents
# 1 and 4", "Documents 1, 2 and [5]".
_DOCUMENT_NAMES = re.compile(
    r"\bDocuments?\s+((?:\[?\d+\]?)(?:\s*(?:,\s*(?:and\s+)?|and\s+|&\s*)"
    r"\[?\d+\]?)*)",
    re.IGNORECASE,
)
# A cited phrase is checked when it has this many distinctive words; it
# is flagged when another document shares this many of them.
_SUPPORT_WORDS_MIN: Final[int] = 2
_NUMBERS = re.compile(r"\d+")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
# Break assertions at paragraph, list-item, sentence and semicolon boundaries.
_STATEMENT_END = re.compile(r"(?<=[.!?])\s+(?=\S)|;\s*(?=\S)")
_LIST_LINE = re.compile(r"^\s*(?:[-*+]\s+|\d+[.)]\s+|\|)")
# Unclear documents named in a per-document section's count line.
_UNCLEAR_NAMED: Final[int] = 10


def note_groups(
    notes: Sequence[tuple[int, str]], tokens: int
) -> list[list[tuple[int, str]]]:
    """Split notes into groups that each fit one model call.

    Parameters
    ----------
    notes: Sequence[tuple[int, str]]
        Each document's number and note for one section.
    tokens: int
        Most tokens of notes in one group.

    Returns
    -------
    list[list[tuple[int, str]]]
        The notes in order, in groups of at most ``tokens`` (a note larger
        than that is a group of its own); one group when all fit.

    """

    # Four tokens more, for the number and the line break of a note.
    return pack(notes, lambda note: estimate_tokens(note[1]) + 4, tokens)


def notes_text(
    notes: Sequence[tuple[int, str]], *, logical: bool = False,
) -> str:
    """Return notes as prompt lines, each with its document's number.

    Parameters
    ----------
    notes: Sequence[tuple[int, str]]
        Each document's number and note.
    logical: bool, optional
        Whether a document has several files. Defaults to ``False``.

    Returns
    -------
    str
        One line per note: "[3] note", or "G3: note" with ``logical``.

    """

    return "\n".join(
        (f"G{number}: {note}" if logical else f"[{number}] {note}")
        for number, note in notes
    )


def condense_prompt(
    section: TemplateSection, notes: Sequence[tuple[int, str]],
    *, logical: bool = False,
) -> tuple[str, str]:
    """Return the prompts condensing one group of notes for a section.

    Parameters
    ----------
    section: TemplateSection
        The section the notes are for.
    notes: Sequence[tuple[int, str]]
        One group's notes.
    logical: bool, optional
        Whether a document has several files. Defaults to ``False``.

    Returns
    -------
    tuple[str, str]
        System and user prompt asking for the group's facts as short
        lines, each keeping the numbers of the documents it comes from.

    """

    user = (
        f"Notes on several documents for the report section "
        f"“{section.name}” ({section.guidance}):\n\n"
        f"{notes_text(notes, logical=logical)}"
        "\n\nCondense them into short lines of facts, grouping documents "
        "that say the same and keeping each line's document numbers, such "
        "as “U-Net models segment nuclei [3, 7].” Keep differences between "
        "documents. Add nothing."
    )
    if logical:
        user += (" Preserve the original physical citation numbers; G"
                 " identifiers label logical groups and are not citations.")
    return _SYSTEM, user


def section_prompt(
    template: ReportTemplate,
    section: TemplateSection,
    notes: str,
    documents: int,
    *, logical: bool = False,
) -> tuple[str, str]:
    """Return the prompts writing one section from all documents' notes.

    Parameters
    ----------
    template: ReportTemplate
        The project template.
    section: TemplateSection
        The section to write.
    notes: str
        The notes for it: "[n] note" lines, or condensed lines citing
        documents.
    documents: int
        How many documents the report covers.
    logical: bool, optional
        Whether a document has several files. Defaults to ``False``.

    Returns
    -------
    tuple[str, str]
        System and user prompt asking for the section's content only, of
        the section's length, citing documents as ``[n]``.

    """

    user = (
        f"Report: {template.title} on {documents} documents"
        + (f" — {template.description}" if template.description else "")
        + f"\n\nSection: {section.name}\nWhat it should say: "
        f"{section.guidance or section.name}\nLength: "
        f"{length_target(section)}\n\nNotes:\n{notes or _NO_NOTES}\n\n"
        "Write only the section's content, "
        "without its heading. When the notes say nothing about it, say so "
        "in one sentence."
        + (
            " Cover every document that has a note here, citing each."
            if section.all_documents else ""
        )
    )
    if logical:
        user += _PHYSICAL_SOURCES
    return _SYSTEM, user


def fix_prompt(
    section: TemplateSection, content: str, problem: str, notes: str,
    *, logical: bool = False,
) -> tuple[str, str]:
    """Return the prompts fixing one problem of a section.

    Parameters
    ----------
    section: TemplateSection
        The section.
    content: str
        Its content as written.
    problem: str
        What is wrong: its length or form, its citations, or documents it
        leaves out.
    notes: str
        The notes the section was written from, as in ``section_prompt``.
        Without them the model could only invent what a missing document
        says, which document a statement rests on, or a longer text.
    logical: bool, optional
        Whether a document has several files. Defaults to ``False``.

    Returns
    -------
    tuple[str, str]
        System and user prompt asking for the content rewritten to fit,
        keeping its other facts and citations and adding only what the
        notes say. A section that names documents already says which
        ones, so the prompt leaves the notes out: the model would copy
        their "[4] ..." form, with each citation before its statement.

    """

    user = (
        f"This report section has a problem: {problem}\nLength wanted: "
        f"{length_target(section)}\n\nSection “{section.name}”:\n{content}\n\n"
    )
    if problem == _NAMES_DOCUMENTS:
        return _SYSTEM, user + (
            "Rewrite it to fix that, keeping its facts and its citations of "
            "documents, such as [2] or [1, 4], and adding nothing. Write "
            "only the content."
        )
    user += (
        f"Notes:\n{notes or _NO_NOTES}\n\n"
        "Rewrite the section to fix that, and keep its other facts and "
        "citations. Take whatever you add, and the numbers you cite, from "
        "the notes; never add filler or anything the notes do not say. "
        "Write only the content."
    )
    if logical:
        user += _PHYSICAL_SOURCES
    return _SYSTEM, user


def headline_prompt(
    template: ReportTemplate, sections: Sequence[tuple[str, str]]
) -> tuple[str, str]:
    """Return the prompts writing a project report's headline.

    Parameters
    ----------
    template: ReportTemplate
        The template, with its headline limit and instruction.
    sections: Sequence[tuple[str, str]]
        The written sections' names and content.

    Returns
    -------
    tuple[str, str]
        System and user prompt asking for one line of at most
        ``template.headline_characters`` characters.

    """

    written = "\n\n".join(
        f"{name}:\n{content[:600]}" for name, content in sections
    )
    user = (
        f"Write the headline of this report ({template.title}): "
        f"{template.headline_guidance or 'what the documents show'}. At "
        f"most {template.headline_characters} characters, one line, no "
        f"citations, no full stop.\n\n{written}"
    )
    return _SYSTEM, user


def key_documents_prompt(
    section: TemplateSection,
    documents: Sequence[ProjectDocument],
    notes: dict[int, str],
    *, logical: bool = False,
) -> tuple[str, str]:
    """Return the prompts choosing documents for a section.

    Parameters
    ----------
    section: TemplateSection
        A ``{key_documents}`` section, with its item limit.
    documents: Sequence[ProjectDocument]
        The documents.
    notes: dict[int, str]
        A line on each document (its notes), by number.
    logical: bool, optional
        Whether documents are listed as ``G3``. Defaults to ``False``.

    Returns
    -------
    tuple[str, str]
        System and user prompt asking for ``NUMBERS:`` and the chosen
        documents' numbers, without writing their titles.

    """

    low, high = section.items or (1, 3)
    listed = "\n".join(
        f"{'G' + str(d.number) if logical else f'[{d.number}]'} "
        f"{d.title}: {notes.get(d.number, '')[:300]}"
        for d in documents
    )
    user = (
        f"Choose {low}-{high} documents for the section “{section.name}”: "
        f"{section.guidance}\n\nDocuments:\n{listed}\n\nAnswer with one "
        "line: NUMBERS: <the chosen numbers, separated by commas>"
        + (". Choose logical group numbers, not physical citations."
           if logical else "")
    )
    return _SYSTEM, user


def chosen_numbers(
    reply: str, documents: int | Collection[int], most: int,
) -> list[int]:
    """Return the document numbers a reply chooses.

    Parameters
    ----------
    reply: str
        The model's reply to ``key_documents_prompt``.
    documents: int | Collection[int]
        How many documents there are, or the numbers that can be chosen.
    most: int
        Most numbers kept.

    Returns
    -------
    list[int]
        The numbers on the ``NUMBERS:`` line (or the whole reply), in
        order, each once, from the allowed document numbers.

    """

    text = strip_thinking(reply)
    line = next(
        (line for line in text.splitlines() if "NUMBERS" in line.upper()),
        text,
    )
    chosen: list[int] = []
    for found in _NUMBERS.findall(line):
        number = int(found)
        allowed = (1 <= number <= documents if isinstance(documents, int)
                   else number in documents)
        if allowed and number not in chosen:
            chosen.append(number)
    return chosen[:most]


def _cited(
    marker: str, documents: int | Collection[int],
) -> list[int] | None:
    """Return the document numbers one bracketed citation holds.

    Parameters
    ----------
    marker: str
        The text between the brackets ("1, 4", "2-3", "n1").
    documents: int | Collection[int]
        How many documents there are, or the numbers that can be cited.

    Returns
    -------
    list[int] | None
        The numbers (a range "2-3" gives 2 and 3); None when the marker is
        not a citation of existing documents.

    """

    allowed = (range(1, documents + 1) if isinstance(documents, int)
               else documents)
    upper = max(allowed, default=0)
    numbers: list[int] = []
    for part in re.split(r"\s*[,;]\s*", marker.strip()):
        found = re.fullmatch(r"(\d+)(?:\s*[–-]\s*(\d+))?", part)
        if not found:
            return None
        low = int(found.group(1))
        high = int(found.group(2) or low)
        if not 1 <= low <= high <= upper or any(
            n not in allowed for n in range(low, high + 1)
        ):
            return None
        numbers.extend(range(low, high + 1))
    return numbers or None


def citation_problem(
    content: str, documents: int | Collection[int], cite: bool,
) -> str:
    """Return what is wrong with how a section cites documents, or ``""``.

    Parameters
    ----------
    content: str
        A section written from the notes.
    documents: int | Collection[int]
        How many documents there are, or the numbers that can be cited.
    cite: bool
        Whether the section must cite at least one document (it was
        written from notes).

    Returns
    -------
    str
        A problem for the repair prompt: brackets that are not citations
        of existing documents ("[n1]", "[7]" of 5); documents named in
        prose ("Document 4", "Document [4]") instead of cited; or no
        citation at all. Problems asking for a citation show no example
        numbers, which the model would copy.
        ``""`` when the citations are valid.

    """

    invalid = [
        f"[{marker}]" for marker in _BRACKETS.findall(content)
        if _cited(marker, documents) is None
    ]
    if invalid:
        if not isinstance(documents, int):
            allowed = ", ".join(str(n) for n in sorted(documents))
            return ("Invalid physical citations: " + ", ".join(invalid)
                    + f". Use only these read source IDs: {allowed}.")
        return (
            f"It has citations that are not document numbers from 1 to "
            f"{documents}: {', '.join(dict.fromkeys(invalid))}. Cite the "
            "numbers of the notes these statements rest on instead."
        )
    if _DOCUMENT_WORDS.search(content):
        return _NAMES_DOCUMENTS
    if cite and not any(
        _cited(marker, documents) for marker in _BRACKETS.findall(content)
    ):
        return "It cites no document; after each statement, cite in "\
            "brackets the numbers of the notes it rests on."
    return ""


def _statements(content: str) -> list[str]:
    """Divide a section into the statements that each need a citation.

    Parameters
    ----------
    content: str
        A section, possibly with lists.

    Returns
    -------
    list[str]
        Its sentences, the parts between semicolons and its list items, in
        order. A line break inside a paragraph divides nothing.

    """

    paragraphs: list[str] = []
    current: list[str] = []
    for line in content.splitlines() + [""]:
        line = line.strip()
        if not line or line.startswith("#") or _LIST_LINE.match(line):
            if current:
                paragraphs.append(" ".join(current))
                current = []
            if line and not line.startswith("#"):
                paragraphs.append(line)
        else:
            current.append(line)
    result: list[str] = []
    for paragraph in paragraphs:
        guarded = _PAPER.ABBREVIATION.sub(
            lambda match: match.group(0).replace(".", "\x00"), paragraph
        )
        result.extend(
            part.replace("\x00", ".").strip()
            for part in _STATEMENT_END.split(guarded)
            if part.strip()
        )
    return result


def _substantive(text: str) -> bool:
    """Tell whether a text states something that needs a citation.

    Parameters
    ----------
    text: str
        A statement or a part of one, without its citations.

    Returns
    -------
    bool
        True with a number or at least two topic words; "In contrast" needs
        no citation.

    """

    text = _LIST_LINE.sub("", text)
    return bool(_FACT_NUMBER.search(text)) or len(topic_stems(text)) >= 2


def statement_citation_problem(
    content: str, documents: int | Collection[int],
) -> str:
    """Return the first statement of a section without a citation, or ``""``.

    Parameters
    ----------
    content: str
        A section written from the notes.
    documents: int | Collection[int]
        How many documents there are, or the numbers that can be cited.

    Returns
    -------
    str
        A problem for the repair prompt, for a statement without a valid
        citation or with more text after its last one; ``""`` when every
        statement is cited. Citations that are not valid are the matter of
        ``citation_problem``, which comes first.

    """

    for statement in _statements(content):
        citations = [
            match for match in _BRACKETS.finditer(statement)
            if _cited(match.group(1), documents) is not None
        ]
        uncited = _BRACKETS.sub("", statement)
        if not citations and _substantive(uncited):
            shown = " ".join(uncited.split())[:100].rstrip(".!? ")
            return (
                f"Uncited statement: “{shown}”. Cite the source "
                "after each substantive statement, or remove it."
            )
        if citations:
            tail = statement[citations[-1].end():].strip(" .,;:!?)]}")
            if _substantive(tail):
                shown = " ".join(tail.split())[:100]
                return (
                    f"Uncited claim after a citation: “{shown}”. "
                    "Cite that claim explicitly or remove it."
                )
    return ""


def clean_citations(
    content: str, documents: int | Collection[int],
) -> tuple[str, int]:
    """Return a section with brackets that cite no document removed.

    Parameters
    ----------
    content: str
        A section.
    documents: int | Collection[int]
        How many documents there are, or the numbers that can be cited.

    Returns
    -------
    tuple[str, int]
        The content without the invalid brackets (and the space before
        them), and how many were removed.

    """

    removed = 0

    def drop(match: re.Match[str]) -> str:
        """Return a citation, or nothing for an invalid one.

        Parameters
        ----------
        match: re.Match[str]
            A bracketed marker with the spaces before it.

        Returns
        -------
        str
            The match when it cites documents, else ``""``.

        """

        nonlocal removed
        if _cited(match.group(1), documents) is not None:
            return match.group(0)
        removed += 1
        return ""

    cleaned = re.sub(r"\s*\[([^\[\]]{1,40})\]", drop, content)
    return cleaned, removed


def _shared_parts(phrase: str) -> list[str]:
    """Divide a statement that one citation gives to several documents.

    Parameters
    ----------
    phrase: str
        The text before a citation such as "[1, 4]".

    Returns
    -------
    list[str]
        Its parts between commas or "and", when each of them states
        something ("40 images were used, and 12 mice were scanned").
        Otherwise the whole text: then every cited document has to support
        all of it.

    """

    parts = [
        part.strip(" ,;:")
        for part in _PAPER.SHARED_SEPARATOR.split(phrase)
        if part.strip(" ,;:")
    ]
    if len(parts) > 1 and all(_substantive(part) for part in parts):
        return parts
    return [phrase]


def _source_supports_part(
    part: str, source: str, source_stems: set[str],
) -> bool:
    """Tell whether a file has all words and numbers of a statement.

    Parameters
    ----------
    part: str
        A statement, or a part of one.
    source: str
        The text that was read of the file.
    source_stems: set[str]
        Its topic words (``topic_stems``).

    Returns
    -------
    bool
        True when every topic word, number, value with its unit, and
        comparison of the statement is in the text. The words can still say
        something else there.

    """

    required = topic_stems(part) - _PAPER.REPORTING_STEMS
    values = {_number(value) for value in _FACT_NUMBER.findall(part)}
    if not required and not values:
        return False
    if not required.issubset(source_stems):
        return False
    if any(
        re.search(
            rf"\b(?i:{re.escape(label[:-1])}){label[-1]}\b",
            source,
        ) is None
        for label in _PAPER.STUDY_LABEL.findall(part)
    ):
        return False
    if not values:
        return True
    available = {_number(value) for value in _FACT_NUMBER.findall(source)}
    if not values.issubset(available):
        return False
    if not _comparisons(part).issubset(_comparisons(source)):
        return False
    quantities = {
        (_number(value), unit.casefold())
        for value, unit in _QUANTITY.findall(part)
        if unit.casefold() not in _PAPER.UNIT_IGNORED
    }
    found = {
        (_number(value), unit.casefold())
        for value, unit in _QUANTITY.findall(source)
    }
    return quantities.issubset(found)


def _shared_matches(
    parts: list[str], cited: list[int], texts: dict[int, str],
    stems: dict[int, set[str]],
) -> list[set[int]]:
    """Find the cited files that support each part of a statement.

    Parameters
    ----------
    parts: list[str]
        The parts (``_shared_parts``).
    cited: list[int]
        The numbers in the citation.
    texts: dict[int, str]
        What was read of each file, by number.
    stems: dict[int, set[str]]
        The topic words of these texts, by number.

    Returns
    -------
    list[set[int]]
        For each part, the numbers of the files that support it.

    """

    return [
        {
            number for number in cited
            if _source_supports_part(
                part, texts.get(number, ""), stems.get(number, set())
            )
        }
        for part in parts
    ]


def _cited_clauses(
    content: str, known: Collection[int],
) -> Iterator[tuple[str, list[int]]]:
    """Yield the text before each citation, with the documents it cites.

    Parameters
    ----------
    content: str
        A section written from the notes.
    known: Collection[int]
        Numbers of the documents that a citation can name.

    Yields
    ------
    tuple[str, list[int]]
        The words from the start of the sentence, or from the citation
        before, and the cited documents. Brackets that cite no known
        document are passed over.

    """

    for sentence in _SENTENCE_END.split(content):
        start = 0
        for match in _BRACKETS.finditer(sentence):
            clause = sentence[start:match.start()]
            start = match.end()
            cited = _cited(match.group(1), known)
            if cited:
                yield clause, cited


def support_problem(
    content: str, texts: dict[int, str], *, strict: bool = False,
) -> str:
    """Return a citation of a file that does not mention the matter, or ``""``.

    Parameters
    ----------
    content: str
        A section written from the notes.
    texts: dict[int, str]
        What was read of each file, by number.
    strict: bool, optional
        Whether to report a citation also when no other file fits better.
        Defaults to ``False``.

    Returns
    -------
    str
        A problem for the repair prompt; ``""`` when each citation has
        words of its statement in the text of its file. This finds a wrong
        number, and does not prove that the file says the same.

    Notes
    -----
    A citation of several files needs more. When the statement divides into
    parts (``_shared_parts``), each part needs one of the files, and each
    file has to support a part. Otherwise each file has to support the whole
    statement.

    """

    stems = {number: topic_stems(text) for number, text in texts.items()}
    if len(stems) < 2 and not strict:
        return ""
    common = {
        stem for stem in set().union(*stems.values())
        if len(stems) > 1
        and sum(stem in found for found in stems.values()) * 2 > len(stems)
    }
    for phrase, cited in _cited_clauses(content, stems):
        if len(cited) > 1:
            parts = _shared_parts(phrase)
            matches = _shared_matches(parts, cited, texts, stems)
            uncovered = [
                part for part, numbers in zip(parts, matches)
                if not numbers
            ]
            covered = set().union(*matches)
            unused = [number for number in cited if number not in covered]
            if uncovered or unused:
                if unused:
                    number = unused[0]
                    return (
                        f"Shared citation cites [{number}] without a "
                        "distinct source-backed part in the original "
                        "source passages; check each assertion and source."
                    )
                shown = " ".join(uncovered[0].split())[:100]
                return (
                    f"Shared citation has an unsupported assertion: "
                    f"“{shown}”. Check original source passages."
                )
            continue
        clause = _PAPER.CITED_CLAUSE.split(phrase)[-1]
        threshold = 1 if strict else _SUPPORT_WORDS_MIN
        if len(topic_stems(clause) - common) >= threshold:
            phrase = clause
        words = topic_stems(phrase) - common
        if len(words) < threshold:
            continue
        for number in cited:
            if words & stems.get(number, set()):
                continue
            best = max(
                (n for n in stems if n not in cited),
                key=lambda n: len(words & stems[n]),
                default=None,
            )
            shown = " ".join(phrase.strip(" ,;:").split()[-8:])
            if best is not None and len(words & stems[best]) >= (
                _SUPPORT_WORDS_MIN
            ):
                return (
                    f"“{shown}” cites [{number}], whose source text "
                    f"does not mention it; it may be [{best}]. Cite "
                    "the document each statement comes from."
                )
            if strict:
                return (
                    f"“{shown}” cites [{number}] without a recognizable "
                    "anchor in its original source passages. Check "
                    "the claim against the source."
                )
    return ""


def numeric_support_problem(
    content: str, texts: dict[int, str]
) -> str:
    """Return a cited number that its file does not have, or ``""``.

    Parameters
    ----------
    content: str
        A section written from the notes.
    texts: dict[int, str]
        What was read of each file, by number.

    Returns
    -------
    str
        A problem for the repair prompt, for a value, a value with its
        unit, or a comparison such as "p < 0.05"; ``""`` when the cited
        files have them all.

    """

    source_numbers = {
        number: {_number(value) for value in _FACT_NUMBER.findall(text)}
        for number, text in texts.items()
    }
    source_comparisons = {
        number: _comparisons(text) for number, text in texts.items()
    }
    source_quantities = {
        number: {
            (_number(value), unit.casefold())
            for value, unit in _QUANTITY.findall(text)
        }
        for number, text in texts.items()
    }
    for clause, cited in _cited_clauses(content, texts):
        numbers = _FACT_NUMBER.findall(clause)
        if len(cited) > 1:
            parts = _shared_parts(clause)
            if len(parts) > 1:
                stems = {
                    number: topic_stems(texts.get(number, ""))
                    for number in cited
                }
                matches = _shared_matches(parts, cited, texts, stems)
                for part, backing in zip(parts, matches):
                    if not _FACT_NUMBER.search(part) or backing:
                        continue
                    shown = " ".join(part.split())[:100]
                    return (
                        f"Numerical assertion “{shown}” in shared "
                        "citation has no matching original source "
                        "among its cited documents."
                    )
                continue
        for number in cited:
            for comparison in _comparisons(clause):
                if comparison not in source_comparisons.get(
                    number, set()
                ):
                    key, operator, value = comparison
                    return (
                        f"Comparison {key} {operator} {value} cited "
                        f"as [{number}] was not found in that "
                        "document's original source passages."
                    )
            for value in numbers:
                if _number(value) not in source_numbers.get(
                    number, set()
                ):
                    return (
                        f"Value {value} cited as [{number}] was not "
                        "found in that document's original source "
                        "passages. Check or remove the claim."
                    )
            for value, unit in _QUANTITY.findall(clause):
                if unit.casefold() in _PAPER.UNIT_IGNORED:
                    continue
                normalized = (_number(value), unit.casefold())
                if normalized not in source_quantities.get(number, set()):
                    return (
                        f"Quantity {value} {unit} cited as [{number}] "
                        "was not found in that document's original "
                        "source passages."
                    )
    return ""


def agreement_problem(
    content: str, memberships: Mapping[int, set[int]] | None = None,
) -> str:
    """Return an agreement or disagreement citing one document, or ``""``.

    Parameters
    ----------
    content: str
        A section.
    memberships: Mapping[int, set[int]] | None, optional
        Per file number, the documents it belongs to, when a document has
        several files. A file that documents share does not count for an
        agreement between them. Defaults to ``None``.

    Returns
    -------
    str
        For the first sentence saying documents agree, disagree, concur
        or conflict whose citation names a single document ("agree on X
        [1], and on Y [2]"): a problem asking for two documents in each, or
        for the claim to be dropped. ``""`` otherwise.

    """

    for sentence in _SENTENCE_END.split(content):
        if not _PAPER.AGREEMENT.search(sentence):
            continue
        for match in _BRACKETS.finditer(sentence):
            cited = re.findall(r"\d+", match.group(1))
            if memberships is not None:
                ids = _cited(match.group(1), memberships) or []
                independent = set().union(*(
                    memberships[n] for n in ids if len(memberships[n]) == 1
                ))
                if ids and len(independent) < 2:
                    return ("Agreement or disagreement requires evidence"
                            " from two independent logical documents;"
                            " related or shared files do not establish it.")
                continue
            if len(set(cited)) == 1 and not re.search(
                r"\d\s*[–-]\s*\d", match.group(1)
            ):
                shown = " ".join(sentence.split()[:12])
                return (
                    f"“{shown}…” says documents agree or disagree but cites "
                    f"only [{cited[0]}]. An agreement or disagreement needs "
                    "at least two documents in its citation; describe what "
                    "one document says without calling it an agreement, or "
                    "leave it out."
                )
    return ""


def coverage_problem(
    content: str, noted: Sequence[int],
    memberships: Mapping[int, set[int]] | None = None,
) -> str:
    """Return the documents a section covering all of them leaves out.

    Parameters
    ----------
    content: str
        A section marked ``all documents``.
    noted: Sequence[int]
        The documents it must cover: every document read.
    memberships: Mapping[int, set[int]] | None, optional
        Per file number, the documents it belongs to, when a document has
        several files. Defaults to ``None``.

    Returns
    -------
    str
        A problem naming the documents the section does not cite; ``""``
        when it cites them all.

    """

    allowed = (memberships if memberships is not None
               else max(noted, default=0))
    cited = {
        int(number)
        for marker in _BRACKETS.findall(content)
        for number in (_cited(marker, allowed) or ())
    }
    if memberships is not None:
        covered = set().union(*(memberships[n] for n in cited
                                if len(memberships[n]) == 1))
        missing = [n for n in noted if n not in covered]
        if not missing:
            return ""
        return ("It must cover every logical document, but leaves out "
                + ", ".join(f"G{n}" for n in missing)
                + "; cite each anchor or its unique supporting evidence.")
    missing = [number for number in noted if number not in cited]
    if not missing:
        return ""
    return (
        "It must cover every document, but leaves out "
        + ", ".join(f"[{number}]" for number in missing)
        + "; include what their notes say, citing them."
    )


def fitted_headline(text: str, limit: int) -> str:
    """Return a headline cut to its limit at a word.

    Parameters
    ----------
    text: str
        A headline, possibly too long.
    limit: int
        Most characters.

    Returns
    -------
    str
        ``text`` when it fits; otherwise cut at the last space within the
        limit, without a final "and", "of", "the" or similar word, and
        without trailing punctuation. A headline whose first word is too
        long is returned as it is; the check of the report names it.

    """

    text = " ".join(text.split()).rstrip(".")
    if len(text) <= limit:
        return text
    cut, _, _ = text[:limit + 1].rpartition(" ")
    if not cut:
        return text
    while True:
        shorter = _PAPER.DANGLING.sub("", cut)
        if shorter == cut:
            break
        cut = shorter
    return cut.rstrip(" ,;:—–-") or text


def cite_document_names(content: str, documents: int) -> tuple[str, int]:
    """Return a section with documents named in the text written as citations.

    Parameters
    ----------
    content: str
        A section.
    documents: int
        How many documents there are.

    Returns
    -------
    tuple[str, int]
        The content with "Document 4" and "Document [4]" written "[4]",
        and "Documents 1 and 4" written "[1] and [4]", keeping the words
        between the numbers; a name with a number that is not a document
        is left as it is. Also how many names were rewritten.

    """

    count = 0

    def cite(match: re.Match[str]) -> str:
        """Return one name as citations, or unchanged.

        Parameters
        ----------
        match: re.Match[str]
            "Document" and the numbers after it.

        Returns
        -------
        str
            The numbers in brackets with the words between them, or the
            match when a number is not a document.

        """

        nonlocal count
        numbers = [int(n) for n in re.findall(r"\d+", match.group(1))]
        if not all(1 <= number <= documents for number in numbers):
            return match.group(0)
        count += 1
        return re.sub(
            r"\[?(\d+)\]?", lambda n: f"[{n.group(1)}]", match.group(1)
        )

    return _DOCUMENT_NAMES.sub(cite, content), count


def physical_marker(numbers: Collection[int]) -> str:
    """Write citation numbers as one citation.

    Parameters
    ----------
    numbers: Collection[int]
        Numbers of files.

    Returns
    -------
    str
        For example "[1, 4]", each number once; empty without numbers.

    """

    return "[" + ", ".join(str(n) for n in sorted(set(numbers))) + "]" if (
        numbers) else ""


def per_document_markdown(
    section: TemplateSection,
    documents: Sequence[ProjectDocument],
    notes: dict[int, DocumentNotes],
    *, logical: bool = False,
) -> str:
    """Return a per-document section, assembled from the checks.

    Parameters
    ----------
    section: TemplateSection
        A per-document section.
    documents: Sequence[ProjectDocument]
        The documents, in order.
    notes: dict[int, DocumentNotes]
        Each read document's notes and checks, by number.
    logical: bool, optional
        Whether documents are named as ``G3``, with the citations of their
        files. Defaults to ``False``.

    Returns
    -------
    str
        A count line ("3 of 12 documents."), with the unclear ones and why
        ("Unclear: [4] (the quoted words are not in the document)."), those
        in which nothing was found, and those not read; then one
        "- **Title**: entry [n]" line per matching document, or for a table
        a Markdown table with a Document column. "None of the documents"
        only when every document says so itself; otherwise "None found" or
        "No confirmed matches" when none are established.

    """

    def label_of(document: ProjectDocument) -> str:
        """Return the number that names a document in the count line.

        Parameters
        ----------
        document: ProjectDocument
            One of the documents.

        Returns
        -------
        str
            ``G4`` for a logical group, ``[4]`` otherwise.

        """

        return (f"G{document.number}" if logical else f"[{document.number}]")

    def named(items: Sequence[str]) -> str:
        """Join the first items of a list, and count the others.

        Parameters
        ----------
        items: Sequence[str]
            Documents, possibly each with a reason.

        Returns
        -------
        str
            At most ``_UNCLEAR_NAMED`` items: "[1], [2] and 5 more".

        """

        names = ", ".join(items[:_UNCLEAR_NAMED])
        more = len(items) - _UNCLEAR_NAMED
        return (_WORDS.AND_MORE.format(names=names, number=more)
                if more > 0 else names)

    matching: list[tuple[ProjectDocument, object]] = []
    unclear: list[str] = []
    absent: list[str] = []
    unread: list[str] = []
    for document in documents:
        found = notes.get(document.number)
        if found is None or found.failure:
            unread.append(label_of(document))
            continue
        check = found.checks.get(section.name)
        if check is None:
            continue
        if check.answer == CHECK_YES:
            matching.append((document, check))
        elif check.answer == CHECK_UNCLEAR:
            unclear.append(label_of(document)
                           + (f" ({check.why})" if check.why else ""))
        elif check.answer == CHECK_NOT_FOUND:
            absent.append(label_of(document))
    number = len(documents)
    counts = [
        _WORDS.MATCHING.format(matching=len(matching), number=number)
        if matching else
        counted(number, _WORDS.NONE_CONFIRMED) if unclear or unread else
        counted(number, _WORDS.NONE_FOUND) if absent else
        _WORDS.NONE_MATCHES.format(number=number)
    ]
    if unclear:
        counts.append(_WORDS.UNCLEAR.format(names=named(unclear)))
    if absent and (matching or unclear or unread):
        counts.append(_WORDS.NOT_FOUND.format(names=named(absent)))
    if unread:
        counts.append(_WORDS.NOT_READ.format(names=", ".join(unread)))
    lines = [" ".join(counts)]
    if not matching:
        return "\n".join(lines)
    lines.append("")
    if section.columns:
        def cell(text: str) -> str:
            """Return a table cell's text.

            Parameters
            ----------
            text: str
                A value.

            Returns
            -------
            str
                On one line, with ``|`` escaped.

            """

            return " ".join(text.split()).replace("|", "\\|")

        lines.append(f"| {_WORDS.DOCUMENT} | "
                     + " | ".join(section.columns) + " |")
        lines.append("| --- |" + " --- |" * len(section.columns))
        for document, check in matching:
            if logical:
                label = (f"{cell(document.title)} (G{document.number}) "
                         + physical_marker(check.quote_citations))
                values = [cell(value) + (" " + physical_marker(cited)
                                         if cited else "")
                          for value, cited in zip(check.cells,
                                                  check.cell_citations)]
            else:
                label = f"{cell(document.title)} [{document.number}]"
                values = [cell(value) for value in check.cells]
            lines.append(f"| {label} | " + " | ".join(values) + " |")
    else:
        for document, check in matching:
            if logical:
                marker = physical_marker((*check.quote_citations,
                                          *check.entry_citations))
                lines.append(f"- **{document.title} (G{document.number})**: "
                             f"{check.entry} {marker}")
            else:
                lines.append(f"- **{document.title}**: {check.entry} "
                             f"[{document.number}]")
    return "\n".join(lines)


def documents_line(
    documents: Sequence[ProjectDocument], *, logical: bool = False,
) -> str:
    """Return the content of a ``{documents}`` line.

    Parameters
    ----------
    documents: Sequence[ProjectDocument]
        The documents covered.
    logical: bool, optional
        Whether documents are named as ``G3``: the line then has no
        citation. Defaults to ``False``.

    Returns
    -------
    str
        "12 documents, listed at the end of the report [1–12]."

    """

    count = len(documents)
    if logical:
        numbers = f"(G1{f'–G{count}' if count > 1 else ''})"
    else:
        numbers = f"[1{f'–{count}' if count > 1 else ''}]"
    return counted(count, _WORDS.COVERED, range=numbers)


def documents_list(
    documents: Sequence[ProjectDocument], *,
    sources: Mapping[int, Chunk] | None = None,
    logical: bool = False,
    memberships: Mapping[int, set[int]] | None = None,
) -> str:
    """Return the numbered list of documents closing a project report.

    Parameters
    ----------
    documents: Sequence[ProjectDocument]
        The documents covered.
    sources: Mapping[int, Chunk] | None, optional
        A passage of each file that was read, by its citation number; used
        with ``logical``. Defaults to ``None``.
    logical: bool, optional
        Whether documents are named as ``G3``. Defaults to ``False``.
    memberships: Mapping[int, set[int]] | None, optional
        Per file number, the documents it was read for. Defaults to
        ``None``, for all documents that have the file.

    Returns
    -------
    str
        "**Documents**" and one "[n] Title (`path`)" line per document, so
        each ``[n]`` of the report can be traced. With ``logical``, one
        "G3 Title: files" line per document, and then the files with their
        citation numbers.

    """

    if logical:
        sources = sources or {}
        by_path = {chunk.path.as_posix(): n for n, chunk in sources.items()}
        lines = [_WORDS.GROUPS, ""]
        for document in documents:
            members = ", ".join(
                f"`{path.as_posix()}` "
                + (physical_marker((by_path[path.as_posix()],))
                   if path.as_posix() in by_path and (
                       memberships is None or document.number in
                       memberships[by_path[path.as_posix()]]
                   ) else f"({_WORDS.FILE_NOT_READ})")
                for path in document.paths
            )
            lines.append(f"- G{document.number} {document.title}: {members}")
        lines.extend(["", _WORDS.FILES, ""])
        lines.extend(f"[{n}] `{chunk.path.as_posix()}`  "
                     for n, chunk in sorted(sources.items()))
        return "\n".join(lines).rstrip()
    lines = [_WORDS.DOCUMENTS, ""]
    for document in documents:
        path = document.path.as_posix()
        lines.append(
            f"[{document.number}] {document.title}"
            + (f" (`{path}`)" if document.title != document.path.name
               else "")
            + "  "
        )
    return "\n".join(lines).rstrip()
