"""Take one document's notes for a project report, and check them.

Private to ``project_summary``. The map step of a project report reads
each document once (an excerpt, ``_documents``) and asks the model, in one
call, for:

1. **Notes** for each section the report writes from all documents
   (``notes`` sections): a few facts, or nothing.
2. **Checks** for each per-document section: whether the document meets
   its ``When:`` condition (yes, no or unclear), the words of the excerpt
   that decide it, and, when it does, the entry its ``Do:`` asks for (for a
   table, one value per column).

Code checks every quoted segment against the excerpt and the original
indexed source passages. A positive entry or table row is accepted
only when its text occurs in the source. Negative classifications require an
explicit, relevant source quotation. Unsupported classifications remain
unclear; the report marks unresolved evidence separately from completeness.

Key Features
------------

- **One call per document**

    Notes and checks for every section together.

- **Evidence for every entry**

    A document is listed only with words found in what was read.

Module Structure
----------------

- ``CHECK_YES``, ``CHECK_NO`` and ``CHECK_UNCLEAR``

    A check's answers.

- ``Check`` and ``DocumentNotes``

    One per-document check, and one document's notes and checks.

- ``topics``, ``per_document_sections`` and ``template_texts``

    The template's sections by kind, and its words for choosing passages.

- ``map_prompt`` and ``parse_notes``

    The model call for one document, and its checked result.

Examples
--------
>>> from kilin.tools.project_summary._mapping import quote_found
>>> quote_found("“trained a U-Net”", "We trained a\\nU-Net on 40 images.")
True

"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import re
from typing import Final

from kilin._model_completion import strip_thinking
from kilin.tools._shared.report_templates import (
    SECTION_SOURCE_NOTES,
    SECTION_SOURCE_PER_DOCUMENT,
    ReportTemplate,
    TemplateSection,
)
from ._documents import ProjectDocument

__all__ = [
    "CHECK_NO",
    "CHECK_UNCLEAR",
    "CHECK_YES",
    "Check",
    "DocumentNotes",
    "map_prompt",
    "parse_notes",
    "per_document_sections",
    "quote_found",
    "template_texts",
    "topics",
]

CHECK_YES: Final[str] = "yes"
CHECK_NO: Final[str] = "no"
CHECK_UNCLEAR: Final[str] = "unclear"
_LINE = re.compile(
    r"^\s*\**(NOTE|CHECK|QUOTE|ENTRY|VALUE)\s+([0-9]+|[A-Z][0-9]{0,2})"
    r"(?:\s+[^:\n]{1,60}?)?\**\s*:\s*(.*?)\s*$",
    re.MULTILINE | re.IGNORECASE,
)
_MISSING: Final[str] = "not reported"
_NONE = re.compile(r"^(?:none|n/?a|-|—|not (?:reported|stated|mentioned))\.?$",
                   re.IGNORECASE)
_LETTERS: Final[str] = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
# Matching a topic word near "not" is not evidence that the topic was
# negated. Only accept a simple, directly negated template action.
_EQUIVOCAL_NEGATION = re.compile(
    r"\bnot\s+(?:only|just|merely|solely|exclusively|necessarily|"
    r"always|all|every|each|both|without|unlike|uncommon|"
    r"fail(?:ed)?|avoid(?:ed)?|forget|neglect)\b|"
    r"\bno\s+(?:less|more)\s+than\b",
    re.IGNORECASE,
)
# Restrictions on *how, when, or which* activity occurred do not establish
# absence of the activity itself ("not trained on labeled data").
_RESTRICTED_NEGATIVE = re.compile(
    r"\b(?:on|with|for|using|from|in|during|before|after|while|when|"
    r"if|unless|except|under|within|that|which|whose|as|by)\b",
    re.IGNORECASE,
)
_TOPIC_IGNORED: Final[frozenset[str]] = frozenset({
    "this", "that", "with", "from", "into", "when", "where",
    "document", "documents", "does", "have", "used", "uses",
})


@dataclass(frozen=True, slots=True)
class Check:
    """Whether one document meets a per-document section's condition.

    Attributes
    ----------
    answer: str
        ``CHECK_YES``, ``CHECK_NO`` or ``CHECK_UNCLEAR``.
    quote: str
        The excerpt's words that decide it, as the model quoted them.
    entry: str
        For a yes, what the section writes for the document; else ``""``.
    cells: tuple[str, ...]
        For a yes in a table, one value per column; else empty.
    why: str
        For an unresolved answer, its evidence-validation problem; else
        ``""``. A negative classification needs an explicit quotation.
    quote_citations: tuple[int, ...]
        Physical source IDs supplying the checked quotation.
    entry_citations: tuple[int, ...]
        Physical source IDs supplying a verified entry.
    cell_citations: tuple[tuple[int, ...], ...]
        Physical evidence IDs for each verified table value.

    """

    answer: str
    quote: str = ""
    entry: str = ""
    cells: tuple[str, ...] = ()
    why: str = ""
    quote_citations: tuple[int, ...] = ()
    entry_citations: tuple[int, ...] = ()
    cell_citations: tuple[tuple[int, ...], ...] = ()


@dataclass(frozen=True, slots=True)
class DocumentNotes:
    """One document's notes and checks for a project report.

    Attributes
    ----------
    number: int
        The logical group's number in the report.
    notes: dict[str, str]
        For each ``notes`` section, by name, what the document says about
        it; sections it says nothing about are left out.
    checks: dict[str, Check]
        For each per-document section, by name, its check.
    failure: str
        Why the document could not be read, or ``""``.
    note_citations: dict[str, tuple[int, ...]]
        Physical citations retained with each map note.
    issues: tuple[str, ...]
        Notes rejected because their physical provenance is unavailable.

    """

    number: int
    notes: dict[str, str] = field(default_factory=dict)
    checks: dict[str, Check] = field(default_factory=dict)
    failure: str = ""
    note_citations: dict[str, tuple[int, ...]] = field(default_factory=dict)
    issues: tuple[str, ...] = ()


def topics(template: ReportTemplate) -> list[TemplateSection]:
    """Return the sections written from all documents' notes.

    Parameters
    ----------
    template: ReportTemplate
        A project template.

    Returns
    -------
    list[TemplateSection]
        Its ``notes`` sections and labelled lines, in order.

    """

    return [s for s in template.sections if s.source == SECTION_SOURCE_NOTES]


def per_document_sections(template: ReportTemplate) -> list[TemplateSection]:
    """Return the sections with one entry per matching document.

    Parameters
    ----------
    template: ReportTemplate
        A project template.

    Returns
    -------
    list[TemplateSection]
        Its per-document sections, in order (at most 26).

    """

    sections = [
        s for s in template.sections
        if s.source == SECTION_SOURCE_PER_DOCUMENT
    ]
    if len(sections) > len(_LETTERS):
        raise ValueError("At most 26 per-document sections are supported.")
    return sections


def template_texts(template: ReportTemplate) -> list[str]:
    """Return what the template asks about, for choosing passages.

    Parameters
    ----------
    template: ReportTemplate
        A project template.

    Returns
    -------
    list[str]
        The names and instructions of its notes sections, and the names,
        conditions and actions of its per-document sections.

    """

    texts = [f"{s.name} {s.guidance}" for s in topics(template)]
    texts += [
        f"{s.name} {s.when} {s.do} {' '.join(s.columns)}"
        for s in per_document_sections(template)
    ]
    return texts


def map_prompt(
    template: ReportTemplate, document: ProjectDocument, excerpt: str
) -> tuple[str, str]:
    """Return the prompts taking one document's notes and checks.

    Parameters
    ----------
    template: ReportTemplate
        A project template.
    document: ProjectDocument
        The document.
    excerpt: str
        Text read from it (``prepare_excerpt(...).text``).

    Returns
    -------
    tuple[str, str]
        System and user prompt asking for ``NOTE n:`` lines, one per notes
        section, and ``CHECK``, ``QUOTE`` and ``ENTRY`` lines per
        per-document section, from the excerpt only.

    """

    system = (
        "You take notes on one document for a report about a collection "
        "of documents. Use only the excerpt given; never add facts from "
        "elsewhere. Quote the excerpt's own words."
    )
    grouped = len(document.paths) > 1
    if grouped:
        system += (
            " The excerpt contains separately labelled physical sources."
            " Cite their physical numbers, not the logical group number."
            " A supplement is not an independent publication. Do not"
            " infer absence from unread or unavailable material."
        )
    label = (f"Logical document G{document.number}" if grouped
             else f"Document [{document.number}]")
    parts = [
        f"Report: {template.title}"
        + (f" — {template.description}" if template.description else ""),
        f'{label}: {document.title}\n\nExcerpt:\n"""\n'
        f'{excerpt}\n"""',
    ]
    format_lines: list[str] = []
    notes = topics(template)
    if notes:
        parts.append(
            "Topics: for each, write what this document contributes to it, "
            "in one or two short sentences of its facts; for a topic about "
            "the collection as a whole, what this document is about. Write "
            "NONE only when the excerpt says nothing about it.\n"
            + "\n".join(
                f"{index}. {s.name}: {s.guidance}".rstrip(": ")
                for index, s in enumerate(notes, start=1)
            )
        )
        if grouped:
            parts.append(
                "For each NOTE, cite the physical source number after"
                " each fact, for example [3]. Use only source numbers"
                " actually shown in the excerpt."
            )
        format_lines += [
            f"NOTE {index}: <facts, or NONE>"
            for index in range(1, len(notes) + 1)
        ]
    checks = per_document_sections(template)
    if checks:
        questions = []
        for letter, s in zip(_LETTERS, checks):
            if s.columns:
                action = (
                    "the document's " + ", ".join(s.columns)
                    + ", one per VALUE line, writing \"not reported\" when "
                    "the excerpt does not say"
                )
            else:
                action = s.do + (
                    f" (at most {s.words[1]} words)" if s.words else ""
                )
            questions.append(
                f"{letter}. Does the document meet this: {s.when} "
                f"If yes, write: {action}."
                + (f" {s.guidance}" if s.guidance else "")
            )
        parts.append("Questions:\n" + "\n".join(questions))
        for letter, s in zip(_LETTERS, checks):
            format_lines += [
                f"CHECK {letter}: YES, NO or UNCLEAR",
                f"QUOTE {letter}: <the excerpt's exact words that decide "
                "it>",
            ]
            if s.columns:
                format_lines += [
                    f"VALUE {letter}{index} {column}: <for YES only: the "
                    f"document's {column.lower()}>"
                    for index, column in enumerate(s.columns, start=1)
                ]
            else:
                format_lines.append(f"ENTRY {letter}: <for YES only>")
    parts.append(
        "Copy QUOTE, ENTRY and VALUE text verbatim from the excerpt, "
        "including "
        "numbers, units and comparison signs. Do not paraphrase a value "
        "or infer that an unmentioned feature is absent; use UNCLEAR "
        "without explicit negative evidence.\n\n"
        "Answer exactly in this format, one line each:\n"
        + "\n".join(format_lines)
    )
    return system, "\n\n".join(parts)


def _plain(text: str) -> str:
    """Return text for comparing quotes: words only, lower case.

    Parameters
    ----------
    text: str
        A quote or an excerpt.

    Returns
    -------
    str
        Its words and mathematical comparison operators in lower case,
        single-spaced, with line-break hyphenation joined.

    """

    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
    text = (text.replace("≤", "<=").replace("≥", ">=")
            .replace("≠", "!=").replace("−", "-"))
    text = re.sub(r"(\d)\s+%", r"\1%", text)
    # Preserve numerical sign, decimal, exponent and percentage meaning.
    # Ignore ordinary punctuation and hyphens in prose as before.
    return " ".join(re.findall(
        r"<=|>=|!=|[<>=±]|(?<!\w)[+-]?\d+(?:[.,]\d+)*"
        r"(?:e[+-]?\d+)?%?|\w+", text.casefold()
    ))


def quote_found(quote: str, excerpt: str) -> bool:
    """Tell whether quoted words are in the excerpt.

    Parameters
    ----------
    quote: str
        The model's quote, possibly in quotation marks or with "...".
    excerpt: str
        What was read.

    Returns
    -------
    bool
        True only when every part of the quote (split at an ellipsis)
        occurs in order in the text, ignoring case, punctuation and line
        breaks. Partial-word or prefix-only matches are not sufficient.

    """

    text = f" {_plain(excerpt)} "
    parts = [_plain(part) for part in re.split(r"\.\.\.|…", quote)]
    parts = [part for part in parts if part]
    if not parts:
        return False
    position = 0
    for part in parts:
        found = text.find(f" {part} ", position)
        if found < 0:
            return False
        # The separator after one part may begin the next part.
        position = found + len(part) + 1
    return True


def _source_quote_found(
    quote: str, passages: Sequence[str],
) -> bool:
    """Check a quotation within original, ordered source passages.

    Parameters
    ----------
    quote: str
        Model-proposed quotation, optionally with ellipses.
    passages: Sequence[str]
        Original indexed source passages normalized by ``_plain`` once,
        in document order.

    Returns
    -------
    bool
        All quotation parts appear in order. Each part must be wholly
        contained in one original passage; adjacent passages cannot be
        spliced into a fabricated continuous quotation.

    """

    parts = [_plain(part) for part in re.split(r"\.\.\.|…", quote)]
    parts = [part for part in parts if part]
    if not parts:
        return False
    index = 0
    position = 0
    for part in parts:
        for candidate in range(index, len(passages)):
            original = f" {passages[candidate]} "
            start = position if candidate == index else 0
            match = original.find(f" {part} ", start)
            if match >= 0:
                index = candidate
                position = match + len(part) + 1
                break
        else:
            return False
    return True


def _explicit_negative(quote: str, condition: str) -> bool:
    """Check that a quotation explicitly negates the template's action.

    Parameters
    ----------
    quote: str
        An exact source quotation.
    condition: str
        The template's ``When:`` condition.

    Returns
    -------
    bool
        True only for an unqualified negation of a simple condition's
        main action and subject matter. Partial quantifiers, double
        negations, restricted actions, and contradictory clauses are
        unresolved rather than evidence of absence.

    Notes
    -----
    This conservative lexical test does not establish document-wide
    absence. Unrecognized grammar deliberately yields ``False``.

    """

    # A single "not" cannot disprove a disjunction of different actions.
    if re.search(r"\b(?:or|and|either|neither)\b|[,;]", condition,
                 flags=re.IGNORECASE):
        return False
    match = re.search(r"\bdocuments?\s+([a-z]+)\b", condition,
                      flags=re.IGNORECASE)
    if match is None:
        return False
    verb = match.group(1).casefold()
    if verb in {"is", "are", "was", "were", "has", "have", "does"}:
        return False
    base = (verb[:-3] + "y" if verb.endswith("ies") else
            verb[:-1] if verb.endswith("s") else verb)
    past = base + ("d" if base.endswith("e") else "ed")
    forms = {verb, base, base + "s", past}
    forms.add(base[:-1] + "ing" if base.endswith("e") else base + "ing")
    action = r"(?:" + "|".join(re.escape(word) for word in sorted(forms))
    action += r")"
    negative = re.compile(
        rf"\b(?:(?:did|do|does|have|has|had)\s+not|"
        rf"(?:didn|don|doesn|haven|hasn|hadn)['’]?t)"
        rf"\s+{action}\b|"
        rf"\b(?:we|the study|the authors|the researchers|the team)"
        rf"\s+never\s+{action}\b|"
        rf"\b{action}\s+no\s+|"
        rf"\bno\s+(?:[\w-]+\s+){{1,8}}"
        rf"(?:was|were)\s+{re.escape(past)}\b",
        re.IGNORECASE,
    )

    def stems(text: str) -> set[str]:
        """Return distinctive word stems for conservative topic matching.

        Parameters
        ----------
        text: str
            A template condition or quoted clause.

        Returns
        -------
        set[str]
            Five-letter stems excluding framing words and action forms.

        """

        return {
            word[:5] for word in re.findall(r"[a-z]{4,}", _plain(text))
            if word not in _TOPIC_IGNORED and word not in forms
        }

    required = stems(condition)
    if not required:
        return False
    clauses = re.split(
        r"[,;.!?]|\b(?:and|but|however|although|whereas|though)\b",
        quote,
        flags=re.IGNORECASE,
    )
    justified = False
    for clause in clauses:
        candidate = negative.search(clause)
        if candidate:
            if (_EQUIVOCAL_NEGATION.search(clause)
                    or _RESTRICTED_NEGATIVE.search(clause)):
                continue
            # Negating only a specified model or a subset does not
            # establish the absence of *any* matching activity.
            remainder = clause[candidate.end():].strip()
            if re.match(
                r"(?:the|this|that|these|those|all|every|each|both|"
                r"some|several|many|most|one|only)\b", remainder,
                flags=re.IGNORECASE,
            ):
                continue
            if stems(clause) & required:
                justified = True
        elif re.search(rf"\b{action}\b", clause, re.IGNORECASE):
            # An affirmative statement elsewhere in the same quotation
            # invalidates a purported document-wide negative.
            return False
    return justified


def _value_found(value: str, source: str) -> bool:
    """Check a table value against indexed source words.

    Parameters
    ----------
    value: str
        Model-proposed table cell.
    source: str
        Original indexed passage normalized by ``_plain``.

    Returns
    -------
    bool
        True for a complete, contiguous match after whitespace and
        punctuation normalization. Paraphrases cannot be verified here.

    """

    value = _plain(value)
    return bool(value) and f" {value} " in f" {source} "


def _cells(
    section: TemplateSection,
    letter: str,
    lines: dict[tuple[str, str], str],
    entry: str,
) -> tuple[str, ...]:
    """Return a table row's values, one per column, cleaned.

    Parameters
    ----------
    section: TemplateSection
        A per-document table section.
    letter: str
        Its letter in the reply.
    lines: dict[tuple[str, str], str]
        The reply's lines by kind and key.
    entry: str
        Its ``ENTRY`` line, read as values separated by ``|`` when there
        are no ``VALUE`` lines.

    Returns
    -------
    tuple[str, ...]
        One value per column: from ``VALUE A1``, ``VALUE A2``, ... lines,
        else the entry's ``|``-separated values (extra ones joined into the
        last). A column name written before a value ("Aim: ...") is
        removed; a value that is empty, "none", or only the column's name
        is "not reported".

    """

    size = len(section.columns)
    values = [lines.get(("VALUE", f"{letter}{index}"), "")
              for index in range(1, size + 1)]
    if not any(values) and entry:
        values = [cell.strip() for cell in entry.strip("| ").split("|")]
        if len(values) > size:
            values = values[:size - 1] + [" ".join(values[size - 1:])]
        values += [""] * (size - len(values))
    cleaned: list[str] = []
    for column, value in zip(section.columns, values):
        value = re.sub(
            rf"^\**\s*{re.escape(column)}\s*(?::\s*\**|\**\s*:)\s*", "",
            value.strip(), flags=re.IGNORECASE,
        ).strip()
        if not value or _NONE.match(value) or (
            value.casefold().strip(". ") == column.casefold()
        ):
            value = _MISSING
        cleaned.append(value)
    return tuple(cleaned)


def parse_notes(
    reply: str,
    template: ReportTemplate,
    number: int,
    excerpt: str,
    source_passages: Sequence[str] | None = None,
    *, source_ids: Sequence[int] | None = None,
    grouped: bool = False, incomplete_members: bool = False,
) -> DocumentNotes:
    """Return one document's checked notes from the model's reply.

    Parameters
    ----------
    reply: str
        The model's reply to ``map_prompt``.
    template: ReportTemplate
        The project template.
    number: int
        The document's number.
    excerpt: str
        What was supplied to the model, to check quotation boundaries.
    source_passages: Sequence[str] | None, optional
        Ordered, original indexed passages (no source-card summaries).
        Defaults to ``(excerpt,)`` for callers without source provenance.
    source_ids: Sequence[int] | None
        Physical IDs parallel to the original supplied passages.
    grouped: bool
        Require explicit physical citations on map notes.
    incomplete_members: bool
        Prevent negative classifications when members were not read.

    Returns
    -------
    DocumentNotes
        Notes by section (``NONE`` and empty notes left out) and a check
        per per-document section. Positive quotations must match both
        the excerpt and original source. Entries and nonmissing table
        cells must likewise be source-anchored. Negative answers require
        explicit
        quoted negative evidence relevant to the condition; otherwise
        they are unresolved. Unverifiable rows are never marked positive.

    """

    lines: dict[tuple[str, str], str] = {}
    for kind, key, text in _LINE.findall(strip_thinking(reply)):
        lines.setdefault((kind.upper(), key.upper()), text.strip())
    raw_source = tuple((excerpt,) if source_passages is None
                       else source_passages)
    ids = tuple(source_ids) if source_ids is not None else (
        (number,) * len(raw_source)
    )
    if len(ids) != len(raw_source):
        raise ValueError("Physical source IDs must match supplied passages.")
    source = tuple(_plain(passage) for passage in raw_source)
    by_id = {n: tuple(p for p, key in zip(source, ids) if key == n)
             for n in dict.fromkeys(ids)}
    notes: dict[str, str] = {}
    note_citations: dict[str, tuple[int, ...]] = {}
    issues: list[str] = []
    for index, section in enumerate(topics(template), start=1):
        note = lines.get(("NOTE", str(index)), "").strip()
        if grouped and ("NOTE", str(index)) not in lines:
            issues.append(f"{section.name}: no map note or explicit NONE")
        if note and not _NONE.match(note):
            markers = re.findall(r"\[([^\]]+)\]", note)
            valid_markers = all(re.fullmatch(r"\d+(?:\s*,\s*\d+)*", m)
                                for m in markers)
            cited = tuple(dict.fromkeys(
                int(n) for marker in markers
                if re.fullmatch(r"\d+(?:\s*,\s*\d+)*", marker)
                for n in re.findall(r"\d+", marker)
            )) if grouped else tuple(by_id)
            if grouped and (not valid_markers or not cited
                            or not set(cited) <= set(by_id)):
                issues.append(f"{section.name}: note lacks valid physical "
                              "source citations")
                continue
            notes[section.name] = note
            note_citations[section.name] = cited
    checks: dict[str, Check] = {}
    # Normalize indexed passages only once for all template conditions.
    normalized_excerpt = _plain(excerpt)

    def value_citations(value: str) -> tuple[int, ...]:
        """Locate a literal value in one actual supplied physical source.

        Parameters
        ----------
        value: str
            Model-proposed entry or table value.

        """
        return next(((n,) for n, passages in by_id.items()
                     if any(_value_found(value, p) for p in passages)), ())
    for letter, section in zip(_LETTERS, per_document_sections(template)):
        answer = lines.get(("CHECK", letter), "").split()
        answer = answer[0].strip(".:*").casefold() if answer else ""
        quote = lines.get(("QUOTE", letter), "").strip()
        entry = lines.get(("ENTRY", letter), "").strip()
        # Even an ellipsis quotation must stay within one physical file.
        # Checking the combined excerpt alone could splice unrelated files.
        quote_ids = next(((n,) for n, passages in by_id.items()
                          if quote and _source_quote_found(quote, passages)),
                         ())
        anchored = bool(quote_ids) and quote_found(quote, excerpt)
        if answer == CHECK_NO:
            if incomplete_members:
                checks[section.name] = Check(
                    CHECK_UNCLEAR, quote, why="not all group members read",
                )
            elif anchored and _explicit_negative(quote, section.when):
                checks[section.name] = Check(
                    CHECK_NO, quote, quote_citations=quote_ids,
                )
            else:
                checks[section.name] = Check(
                    CHECK_UNCLEAR, quote,
                    why="no explicit source-backed negative evidence",
                )
        elif answer != CHECK_YES:
            checks[section.name] = Check(
                CHECK_UNCLEAR, quote,
                why="" if answer == CHECK_UNCLEAR else "no answer",
            )
        elif not anchored:
            checks[section.name] = Check(
                CHECK_UNCLEAR, quote,
                why="the quoted words are not in the document",
            )
        elif section.columns:
            cells = _cells(section, letter, lines, entry)
            if all(cell == _MISSING for cell in cells):
                checks[section.name] = Check(
                    CHECK_UNCLEAR, quote, why="no values were written"
                )
                continue
            cell_ids = tuple(value_citations(cell) if cell != _MISSING
                             else () for cell in cells)
            missing = [
                column for column, cell, cited in zip(
                    section.columns, cells, cell_ids
                ) if cell != _MISSING and (
                    not _value_found(cell, normalized_excerpt) or not cited
                )
            ]
            if missing:
                checks[section.name] = Check(
                    CHECK_UNCLEAR, quote,
                    why="unverified table value(s): " + ", ".join(missing),
                )
            else:
                checks[section.name] = Check(
                    CHECK_YES, quote, " | ".join(cells), cells,
                    quote_citations=quote_ids, cell_citations=cell_ids,
                )
        elif not entry or _NONE.match(entry):
            checks[section.name] = Check(CHECK_UNCLEAR, quote,
                                         why="no entry was written")
        elif not _value_found(entry, normalized_excerpt) or not (
            entry_ids := value_citations(entry)
        ):
            checks[section.name] = Check(
                CHECK_UNCLEAR, quote,
                why="the entry's wording is not in the original source",
            )
        else:
            words = entry.split()
            if section.words and len(words) > section.words[1]:
                entry = " ".join(words[:section.words[1]]).rstrip(",;:") + "…"
            checks[section.name] = Check(
                CHECK_YES, quote, entry, quote_citations=quote_ids,
                entry_citations=entry_ids,
            )
    return DocumentNotes(number, notes, checks,
                         note_citations=note_citations, issues=tuple(issues))
