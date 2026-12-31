"""Keep what each document states, while it is read in parts.

Private to ``find_fact``. A long document is read in many parts, and a part
says nothing about the others. So every document that is read has a record,
which begins with "nothing found":

1. The model reads one part after the other and notes the facts in it. It
   never sees the record, so it cannot lose or change what is there.
2. Code enters each note as a finding. One that several passages repeat
   stands there once, with all of them. Findings that begin with the same
   thing and a colon ("weight: 900 kg") stand together.
   A second value never replaces the first one: both stay, side by side.
   If a finding cites a passage next to the right one, its number is
   corrected: small models often do that.
3. "Not stated in this part" is no finding, so it changes nothing. It is one
   only if the cited passage says itself that something is missing: "The age
   of the bells is not known." A reply that says nothing else means
   ``NOTHING``.
4. How much of a document was read decides what may be said about the rest. A
   document "does not state" something only if every passage was read;
   otherwise it was "not found in the passages read".
5. If there are more findings than one prompt can take, those from the
   passages ranked best for the question are kept. The others are counted, and
   nothing is called absent in their documents.

Key Features
------------

- **Three states**

    Found; missing according to the document itself; not found, together with
    how much was read. A document that could not be read says so.

- **No loose notes**

    The answer is written from the records. Documents without a finding share
    one line.

Module Structure
----------------

- ``findings_prompt``

    The model call for one part.

- ``only_remarks``

    A reply that says nothing but "not stated in this part".

- ``DocumentRecord``

    What one document states, and how much of it was read.

- ``limit_findings``

    Leave out what does not fit into the last prompt.

- ``record_text`` and ``coverage_rule``

    The records for the model that writes the answer, and what it may say
    about something that was not found.

- ``record_summary``

    Numbers for the summary of the tool.

Examples
--------
>>> from kilin.tools.find_fact._record import DocumentRecord
>>> bells = DocumentRecord("bells.md", passages=1, read=1)
>>> bells.add(
...     ["- weight of the largest bell: 900 kg [1]",
...      "- age of the bells: not stated [1]"],
...     {1: "The largest bell weighs 900 kg."},
... )
>>> [finding.statement for finding in bells.findings]
['900 kg']

"""

from __future__ import annotations

from collections.abc import (
    Callable, Collection, Iterable, Mapping, Sequence,
)
from dataclasses import dataclass, field
from itertools import accumulate
import re
import sys
from typing import Final

from kilin._citation_matching import matching_passages, statement_terms
from kilin.tools._shared.citations import inspect_citations
from kilin.tools._shared.document_notes import NOTHING

from .languages import DOCUMENTS

__all__ = [
    "DocumentRecord",
    "Finding",
    "coverage_rule",
    "findings_prompt",
    "limit_findings",
    "only_remarks",
    "record_summary",
    "record_text",
]

_WORDS: Final = DOCUMENTS

# What a finding is about has a few words; a longer beginning is a sentence
# with a colon in it.
_MOST_WORDS: Final[int] = 20
# Most documents that one sentence names. More of them are counted, or are
# "the other documents".
_MOST_NAMED: Final[int] = 30
_MOST_IN_A_RULE: Final[int] = 10
# A statement with fewer words and numbers is compared with its subject.
_FEW_TERMS: Final[int] = 3
# The note that shows the form in the prompt. The smallest models copy it.
_EXAMPLE: Final[str] = "The software was written in Python 3.11"
# One or more citation groups at the end of a line: "... [3]", "[3], [5].".
_LAST_CITATIONS: Final[re.Pattern[str]] = re.compile(
    r"\s*\[\s*\d[^\[\]\r\n]*\]"
    r"(?:[\s,;\u2013-]*\[\s*\d[^\[\]\r\n]*\])*[\s.,;]*$"
)
_CITATION: Final[re.Pattern[str]] = re.compile(r"\s*\[\s*\d[^\[\]\r\n]*\]")
# "**weight:** 900 kg", with the subject in bold type. The first two signs are
# gone, because a list can also begin with "*".
_BOLD: Final[re.Pattern[str]] = re.compile(r"^([^*:]+)(?::\*\*|\*\*:)\s*")
_SENTENCE_END: Final[re.Pattern[str]] = re.compile(r"(?<=[.!?;])\s+")
# Words that speak about the text itself do not show what a clause is about.
_GENERAL: Final[frozenset[str]] = statement_terms(_WORDS.TEXT_WORDS)
_EXAMPLE_TERMS: Final[frozenset[str]] = statement_terms(_EXAMPLE)


def findings_prompt(
    question: str,
    name: str,
    part: int,
    parts: int,
    passages: Sequence[tuple[int, str]],
) -> tuple[str, str]:
    """Return the prompts that report what one part of a document states.

    Parameters
    ----------
    question: str
        The user's question.
    name: str
        The document's name.
    part: int
        This part's number, from one.
    parts: int
        Number of parts.
    passages: Sequence[tuple[int, str]]
        Passage numbers and texts of this part.

    Returns
    -------
    tuple[str, str]
        System prompt and user prompt.

    Notes
    -----
    The model writes plain notes. Small models fill in a form with a subject
    and a value even if the part does not state the value. They also copy the
    number of an example, so it is that of a passage of this part.

    """

    system = (
        "You read one part of a document for KíLín and take notes. You do "
        "not answer the question yet. You reply with short bullet notes "
        "only."
    )
    text = "\n\n".join(
        f"[{number}] {body.strip()}" for number, body in passages
    )
    user = f"""Question: {question}

Below is part {part} of {parts} of {name}. Its passages are numbered.

{text}

Write bullet notes with every fact in this part that helps answer the
question, each ending with its passage number, for example
"- {_EXAMPLE} [{passages[0][0]}]". Copy names, numbers, and
versions exactly. Write no note about what this part does not say. If this
part has nothing relevant, reply exactly:
{NOTHING}"""
    return system, user


def only_remarks(reply: str) -> bool:
    """Tell whether a reply only says that its part does not state something.

    Parameters
    ----------
    reply: str
        A reply to ``findings_prompt`` without a note that can be used.

    Returns
    -------
    bool
        True if every line is such a remark: "- The weight of the bell is
        not mentioned in this part [12-30]". It then means ``NOTHING``. A
        line with anything else could be a fact, also in negative words:
        "The bell was not moved".

    """

    lines = [_read_line(line)[:2] for line in reply.splitlines()
             if line.strip()]
    return bool(lines) and all(
        statement and not _without_remarks(about, statement, ())
        for about, statement in lines
    )


@dataclass(frozen=True, slots=True)
class Finding:
    """One thing that a document states.

    Attributes
    ----------
    about: str
        What it is about, in the words of the model; empty if it wrote none.
    statement: str
        What the document states about it.
    citations: frozenset[int]
        Numbers of the passages that state it.

    """

    about: str
    statement: str
    citations: frozenset[int]

    @property
    def cited(self) -> frozenset[int]:
        """Return all passages that the finding names.

        Returns
        -------
        frozenset[int]
            Those behind the finding, and those between its words.

        """

        within = inspect_citations(self.statement, sys.maxsize).valid
        return self.citations | within

    def line(self) -> str:
        """Write the finding as a line of the record.

        Returns
        -------
        str
            For example "- weight of the bell: 900 kg [1, 4]".

        """

        about = f"{self.about}: " if self.about else ""
        numbers = ", ".join(map(str, sorted(self.citations)))
        return f"- {about}{self.statement} [{numbers}]"


@dataclass(slots=True)
class DocumentRecord:
    """What one document states about a question.

    Attributes
    ----------
    name: str
        The document's name in the answer prompt.
    passages: int
        How many passages it has.
    read: int
        How many of them were read.
    remarks: int
        How many notes were no finding: "not stated in this part".
    moved: int
        How many findings got another passage than the one they cited.
    left_out: int
        How many findings do not fit into the last prompt.

    """

    name: str
    passages: int
    read: int = 0
    remarks: int = 0
    moved: int = 0
    left_out: int = 0
    # What a finding is about -> what is stated about it.
    _things: dict[str, dict[str, Finding]] = field(
        default_factory=dict, repr=False)

    @property
    def findings(self) -> list[Finding]:
        """Return the findings, those about the same thing together.

        Returns
        -------
        list[Finding]
            The things in the order in which they were found first.

        """

        return [finding for stated in self._things.values()
                for finding in stated.values()]

    @property
    def complete(self) -> bool:
        """Return whether every passage was read, and all findings are kept.

        Returns
        -------
        bool
            True if what is not found is not stated in the document.

        """

        return self.read >= self.passages and not self.left_out

    def add(self, lines: Sequence[str], passages: Mapping[int, str]) -> None:
        """Enter the notes on one part.

        Parameters
        ----------
        lines: Sequence[str]
            The notes, each with valid citations: "- The bell weighs 900 kg
            [1]".
        passages: Mapping[int, str]
            Text of the part's passages, by their number.

        """

        for line, corrected in zip(lines, _place_lines(lines, passages)):
            self.moved += line != corrected
            about, statement, citations = _read_line(corrected)
            texts = [passages[number] for number in citations]
            stated = _without_remarks(about, statement, texts)
            if _plain(stated) == _plain(_EXAMPLE) and not any(
                    _EXAMPLE_TERMS <= statement_terms(text)
                    for text in texts):
                stated = ""  # copied from the prompt
            if not stated:
                self.remarks += 1
                continue
            same = self._things.setdefault(_plain(about), {})
            known = same.get(_plain(stated))
            same[_plain(stated)] = Finding(about, stated, citations) if (
                known is None) else Finding(
                    known.about, known.statement, known.citations | citations)

    def keep(self, findings: Collection[Finding]) -> None:
        """Leave out all findings but these.

        Parameters
        ----------
        findings: Collection[Finding]
            The findings to keep; others than those of this document do not
            matter.

        """

        before = len(self.findings)
        self._things = {
            about: {key: finding for key, finding in stated.items()
                    if finding in findings}
            for about, stated in self._things.items()
        }
        self.left_out += before - len(self.findings)


def limit_findings(
    documents: Sequence[DocumentRecord], most: int, ranking: Iterable[int],
    size: Callable[[Finding], int],
) -> None:
    """Leave out the findings that one prompt cannot take.

    Those of the best-ranked passages are kept, up to the first one that does
    not fit.

    Parameters
    ----------
    documents: Sequence[DocumentRecord]
        The documents that were read; some lose findings.
    most: int
        Largest size of all findings together.
    ranking: Iterable[int]
        Numbers of passages, those ranked best for the question first.
    size: Callable[[Finding], int]
        Size of a finding in the same unit as ``most``.

    """

    findings = [finding for document in documents
                for finding in document.findings]
    place = {number: index for index, number in enumerate(ranking)}
    findings.sort(key=lambda finding: min(
        place.get(number, len(place)) for number in finding.cited))
    fits = sum(total <= most for total in accumulate(map(size, findings)))
    kept = frozenset(findings[:fits])
    for document in documents:
        document.keep(kept)


def record_text(
    documents: Iterable[DocumentRecord],
    places: Callable[[Collection[int]], str] = lambda numbers: "",
) -> str:
    """Write the records for the model that writes the answer.

    Parameters
    ----------
    documents: Iterable[DocumentRecord]
        The documents that were read, in reading order.
    places: Callable[[Collection[int]], str], optional
        Tells where the passages with these numbers stand, for the end of a
        line. Defaults to nothing.

    Returns
    -------
    str
        A block for each document with its findings, then one line each for
        the documents without any, those whose findings are left out, and
        those that were not read.

    """

    blocks, empty, left_out, unread = [], [], [], []
    for document in documents:
        lines = [finding.line() + places(finding.cited)
                 for finding in document.findings]
        if lines:
            blocks.append("\n".join((f"{document.name}:", *lines)))
        elif document.left_out:
            left_out.append(document.name)
        else:
            (empty if document.read else unread).append(document.name)
    if empty:
        blocks.append(f"Nothing was found in {_names(empty)}.")
    if left_out:
        blocks.append(f"Something was found in {_names(left_out)}, but it "
                      "does not fit here.")
    if unread:
        blocks.append(f"Not read: {_names(unread)}.")
    return "\n\n".join(blocks)


def coverage_rule(documents: Sequence[DocumentRecord]) -> str:
    """Tell a model what it may say about something that was not found.

    Parameters
    ----------
    documents: Sequence[DocumentRecord]
        The documents that were read. Only their names count, and whether
        they are complete.

    Returns
    -------
    str
        Sentences for the answer prompt. If only some documents were read
        completely, a long list of names is replaced by "the other
        documents". With two long lists, all count as not read completely.

    """

    whole = [document.name for document in documents if document.complete]
    partly = [document.name for document in documents
              if not document.complete]
    missing = "If something that the question asks for is not above, say"
    if not partly:
        which = whole[0] if len(whole) == 1 else "these documents"
        return (f"Every passage of {which} was read. {missing} plainly that "
                "it is not stated there.")
    covered = "What was found does not cover every passage"
    careful = (f"{missing} that it was not found in the passages read, and "
               "not that a document does not state it.")
    if not whole or min(len(whole), len(partly)) > _MOST_IN_A_RULE:
        which = partly[0] if len(documents) == 1 else "these documents"
        return f"{covered} of {which}. {careful}"
    read, rest = (
        _names(names) if len(names) <= _MOST_IN_A_RULE
        else "the other documents" for names in (whole, partly)
    )
    return (f"{covered} of {rest}. {careful} But every passage of {read} was "
            "read: say plainly what is not stated there.")


def record_summary(documents: Sequence[DocumentRecord]) -> dict[str, int]:
    """Count what is in the records.

    Parameters
    ----------
    documents: Sequence[DocumentRecord]
        The documents that were read.

    Returns
    -------
    dict[str, int]
        How many documents there are, how many of them have a finding and how
        many were read completely; how many findings there are, how many
        reports were none, how many got another passage, and how many are
        left out.

    """

    return {
        "documents": len(documents),
        "with_findings": sum(bool(d.findings) for d in documents),
        "read_completely": sum(d.complete for d in documents),
        "findings": sum(len(d.findings) for d in documents),
        "remarks": sum(d.remarks for d in documents),
        "moved_citations": sum(d.moved for d in documents),
        "left_out": sum(d.left_out for d in documents),
    }


def _names(names: Sequence[str]) -> str:
    """Name a few documents, or count many of them.

    Parameters
    ----------
    names: Sequence[str]
        Names of documents.

    Returns
    -------
    str
        "a.md", "a.md, b.md and c.md" or "108 documents".

    """

    if len(names) > _MOST_NAMED:
        return f"{len(names)} documents"
    return " and ".join(filter(None, (", ".join(names[:-1]), names[-1])))


def _plain(text: str) -> str:
    """Return text for the comparison of two findings.

    Parameters
    ----------
    text: str
        What a finding is about, or what is stated.

    Returns
    -------
    str
        The text without differences in case, spaces and the last sign. Signs
        such as "<" and "-" stay, because they change what is stated.

    """

    return " ".join(text.split()).casefold().strip(" .,;")


def _read_line(line: str) -> tuple[str, str, frozenset[int]]:
    """Divide a line of a report into its parts.

    Parameters
    ----------
    line: str
        The line.

    Returns
    -------
    tuple[str, str, frozenset[int]]
        What it is about, or an empty text; what is stated; and the passages
        cited at the end, if any. A citation between the words stays there.

    """

    text = _BOLD.sub(r"\1: ", line.strip().lstrip("-*\u2022 "))
    last = _LAST_CITATIONS.search(text)
    citations = frozenset(inspect_citations(
        last[0] if last else text, sys.maxsize).valid)
    if last:
        text = text[: last.start()].rstrip()
    about, _, statement = text.partition(": ")
    if (not statement.strip() or _CITATION.search(about)
            or len(about.split()) > _MOST_WORDS):
        return "", text, citations
    return about.strip(), statement.strip(), citations


def _place_lines(
    lines: Sequence[str], passages: Mapping[int, str]
) -> list[str]:
    """Give each finding the passage of its part that states it.

    Parameters
    ----------
    lines: Sequence[str]
        The lines of a report.
    passages: Mapping[int, str]
        Text of the part's passages, by their number.

    Returns
    -------
    list[str]
        The lines, some with another number. One with several citations stays
        as it is.

    Notes
    -----
    What is stated decides, not what it is about: the subject stands in the
    words of the question, and a passage can have these without the fact.
    Only a short statement, such as "37 ms", is compared together with its
    subject. The other passage then has to have all of the statement.

    """

    placed = list(lines)
    single = []
    for index, line in enumerate(lines):
        about, statement, citations = _read_line(line)
        cited = Finding(about, statement, citations).cited
        if len(cited) == 1:
            text = _CITATION.sub("", statement)
            facts = statement_terms(text)
            short = len(facts) < _FEW_TERMS
            single.append((index, f"{about} {text}" if short else text,
                           *cited, facts if short else frozenset()))
    numbers = matching_passages([item[1:3] for item in single], passages)
    for (index, _, cited, facts), number in zip(single, numbers):
        if number != cited and facts <= statement_terms(passages[number]):
            placed[index] = _CITATION.sub(f" [{number}]", lines[index])
    return placed


def _without_remarks(
    about: str, statement: str, passages: Sequence[str]
) -> str:
    """Leave out that a part does not state something.

    Parameters
    ----------
    about: str
        What the finding is about, or an empty text.
    statement: str
        What the model reports about it.
    passages: Sequence[str]
        Text of the cited passages.

    Returns
    -------
    str
        The statement without such clauses; empty if nothing else is left.
        "40 ms, but the gain is not given" becomes "40 ms".

    Notes
    -----
    A clause stays if a cited passage says so itself: ``_says_so``. Facts in
    negative words stay: "the pipes were not painted".

    """

    if _WORDS.NOT_STATED.search(about):  # "not stated: weight of the bell"
        return statement if _says_so(f"{about} {statement}", passages) else ""
    # The clauses, with what stands between two of them at the odd places.
    pieces = _WORDS.CLAUSE_END.split(statement)
    stated = ""
    for index in range(0, len(pieces), 2):
        clause = pieces[index]
        if (not _WORDS.NOT_STATED.search(clause)
                or _says_so(f"{about} {clause}", passages)):
            stated += (pieces[index - 1] if stated else "") + clause
    if stated != statement and (
            _WORDS.ABOUT_THE_TEXT.match(stated)
            or _WORDS.ONLY_MENTIONED.search(stated)):
        return ""
    return stated.strip()


def _says_so(clause: str, passages: Sequence[str]) -> bool:
    """Tell whether a passage itself says that something is missing.

    Parameters
    ----------
    clause: str
        For example "weight of the bell not stated".
    passages: Sequence[str]
        Text of the cited passages.

    Returns
    -------
    bool
        True if a sentence with a negative word has at least half of the
        words that show what the clause is about. In a long passage, some
        negative sentence nearly always has one of them.

    """

    terms = statement_terms(clause) - _GENERAL
    return any(
        _WORDS.NEGATIVE.search(sentence)
        and 2 * len(terms & statement_terms(sentence)) >= len(terms)
        for passage in passages
        for sentence in _SENTENCE_END.split(passage)
    )
