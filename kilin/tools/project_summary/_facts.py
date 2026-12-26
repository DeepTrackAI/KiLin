"""Check what a project report states against the original passages.

Private to ``project_summary``. A model writes the report from excerpts, notes
and source cards. Whether a document really says something is decided by its
original passages alone, without a model.

Key Features
------------

- **Quotes**

    Compare words regardless of case, punctuation and line breaks, but keep
    the sign, decimals, exponent and percentage of a number.

- **Summaries**

    Accept other words, sentence by sentence, if one passage has all numbers,
    units and names of the sentence and most of its words, and does not say
    the opposite.

- **Additions**

    Leave out an ending that the passage does not support.

Module Structure
----------------

- ``SourcePassage`` and ``source_passage``

    What an original passage contains.

- ``confirm``

    The text as far as the passages support it, and their source.

- ``plain_text`` and ``topic_stems``

    The words that quotes and summaries are compared by.

Notes
-----
The comparison sees words, not meaning. It notices a "not" that was added or
lost, and "increased" for "reduced", but not every way to turn a finding
around: a value given to the wrong one of two conditions passes if both are in
the passage. A name at the beginning of a sentence counts as an ordinary word,
because every sentence begins with a capital letter.

Examples
--------
>>> from kilin.tools.project_summary._facts import confirm, source_passage
>>> passage = source_passage(1, "Mean drift was 2.4 μm with feedback.")
>>> confirm("The mean drift with feedback was 2.4 micrometers.", [passage])
('The mean drift with feedback was 2.4 micrometers.', (1,))
>>> confirm("The mean drift with feedback was 4.2 micrometers.", [passage])
('', ())

"""

from __future__ import annotations

from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass
from itertools import takewhile
import re
from typing import Final
import unicodedata

from kilin._citation_matching import _DIVIDED, _sentences

__all__ = [
    "SourcePassage", "confirm", "plain_text", "source_passage", "topic_stems",
]

# A sentence is a summary of a passage with at least this share of its topic
# words, and with this share of those of each clause of three or more, so that
# a long sentence cannot carry an invented addition. A sentence with fewer
# topic words and numbers than this must be a quote.
_SUPPORTED: Final[float] = 2 / 3
_CLAUSE_SUPPORTED: Final[float] = 0.5
_MIN_WORDS: Final[int] = 3
# Topic words are those of four or more letters, compared by their first five
# ("genomic" and "genome-wide" match), without words that say nothing of a
# topic.
_TOPIC_WORD: Final[re.Pattern[str]] = re.compile(
    r"[^\W\d_]+(?:-[^\W\d_]+)*"
)
_STEM: Final[int] = 5
# What a stem can have after a shorter word: "aims", "aimed" and "aiming" for
# "aim", "sizes" for "size", but not "maintenance" for "main".
_INFLECTIONS: Final[frozenset[str]] = frozenset({
    "s", "es", "e", "ed", "i", "in",
})
_PLAIN_WORDS: Final[frozenset[str]] = frozenset({
    "about", "across", "also", "along", "among", "based", "both", "each",
    "from", "have", "into", "more", "most", "other", "such", "than",
    "that", "their", "them", "these", "they", "this", "those", "through",
    "using", "used", "when", "where", "which", "while", "with", "within",
    "document", "documents", "paper", "papers", "study", "studies",
    "focus", "focuses", "main", "different", "differences", "several",
})
# Signs and exponents are part of a number: -5%, +5%, and 5e-3 differ.
_NUMBER_TEXT: Final[str] = (
    r"[+\-\u2212\u00b1\u2213]?(?:\d+(?:[.,]\d+)*|\.\d+)"
    r"(?:[eE][+\-\u2212]?\d+)?%?"
)
_FACT_NUMBER: Final[re.Pattern[str]] = re.compile(
    rf"(?<![\w.]){_NUMBER_TEXT}(?!\w)"
)
# Statistical comparisons must preserve the reported inequality direction.
_COMPARISON: Final[re.Pattern[str]] = re.compile(
    rf"(?<!\w)([a-z][a-z0-9_]*)\s*(<=|>=|<|>|=)\s*"
    rf"({_NUMBER_TEXT})(?!\w)", re.IGNORECASE,
)
# A value alone cannot verify a differently scaled amount (40 vs 40 million).
_QUANTITY: Final[re.Pattern[str]] = re.compile(
    rf"(?<!\w)({_NUMBER_TEXT})\s+([a-z][a-z0-9-]*)",
    re.IGNORECASE,
)
_UNIT_IGNORED: Final[frozenset[str]] = frozenset({
    "a", "an", "and", "as", "at", "by", "for", "from", "in", "into",
    "is", "of", "on", "or", "the", "to", "was", "were", "with",
})
# In a summary, these words after a number are no unit either.
_NO_UNIT: Final[frozenset[str]] = _UNIT_IGNORED | _PLAIN_WORDS | {
    "after", "are", "before", "between", "but", "compared", "during", "had",
    "has", "per", "respectively", "then", "under", "versus", "vs", "without",
}
# Values with the words that follow: "1.8 micrometers", "240 image frames",
# "3.6 and 1.8 micrometers".
_VALUES: Final[re.Pattern[str]] = re.compile(
    rf"(?<![\w.])({_NUMBER_TEXT}(?:(?:,\s+(?:(?:and|or)\s+)?"
    rf"|\s+(?:and|or|to)\s+|\s?[\u2013-]\s?){_NUMBER_TEXT})*)"
    r"((?:\s+\u00b0?[^\W\d_][\w-]*){1,3})"
)
# After a number, these change it like a unit does.
_SCALES: Final[frozenset[str]] = frozenset({
    "hundred", "thousand", "million", "billion", "trillion",
})
# Numbers in words, but not in "two-dimensional".
_COUNTS: Final[dict[str, str]] = {
    word: str(number) for number, word in enumerate(
        "two three four five six seven eight nine ten eleven twelve".split(), 2
    )
}
_COUNT: Final[re.Pattern[str]] = re.compile(
    rf"\b(?:{'|'.join(_COUNTS)})\b(?!-)", re.IGNORECASE
)
_PERCENT: Final[re.Pattern[str]] = re.compile(
    r"(?<=\d)\s*(?:percent|per cent)\b", re.IGNORECASE
)
_ORDINAL: Final[re.Pattern[str]] = re.compile(
    r"\b(\d+)(?:st|nd|rd|th)\b", re.IGNORECASE
)
# The number of "GPT-4" or "cm-1" is part of the word.
_IN_WORD: Final[re.Pattern[str]] = re.compile(r"(?<=[^\W\d_])-(?=\d)")
# A word with its inner hyphens, points and digits: "U-Net", "BRAPH2", "3D".
_WORD: Final[re.Pattern[str]] = re.compile(
    r"[^\W_](?:[\w.+#-]*[^\W_])?"
)
_SENTENCE_STARTS: Final[str] = ".!?:;"
# The text of PDFs has "29oC" for 29 degrees Celsius, and often "785nm".
_TEMPERATURE: Final[re.Pattern[str]] = re.compile(
    r"(?<=\d)\s*(?:(?:[\u00b0\u25e6]\s*|o)([CF])"
    r"|degrees?\s+([CcFf])(?:elsius|ahrenheit)?)\b"
)
_ATTACHED_UNIT: Final[re.Pattern[str]] = re.compile(
    r"(?<![\w.])(\d+(?:\.\d+)?)"
    r"(?=(?:[n\u03bcmck]?[msgLlWVAJ]|[kMG]?Hz|min|h)\b)"
)
# Units by name. The first letters of prefix and name give the symbol.
_UNIT_NAME: Final[re.Pattern[str]] = re.compile(
    r"(nano|micro|milli|centi|kilo)?"
    r"(met(?:er|re)|sec(?:ond)?|min(?:ute)?|hour|day|week|month|year|gram|"
    r"lit(?:er|re)|watt|volt|ampere|joule|hertz)s?", re.IGNORECASE
)
_UNIT_SYMBOLS: Final[dict[str, str]] = {
    "nano": "n", "micro": "\u03bc", "milli": "m", "centi": "c", "kilo": "k",
    "met": "m", "sec": "s", "min": "min", "hou": "h", "day": "d",
    "wee": "wk", "mon": "mo", "yea": "yr", "gra": "g", "lit": "L",
    "wat": "W", "vol": "V", "amp": "A", "jou": "J", "her": "Hz",
}
_CLAUSE: Final[re.Pattern[str]] = re.compile(
    r"[,;:()]\s|\s(?:and|but|demonstrating|highlighting|indicating|showing|"
    r"suggesting|that|thereby|thus|which|while|whereas)\s", re.IGNORECASE
)
# Words that can turn a statement around, by group, or any topic word. "No." is
# an abbreviation.
_TURN: Final[re.Pattern[str]] = re.compile(
    r"\b(?:(?P<no>no(?!\.)|not|\w+n['\u2019]t|never|neither|nor|none|"
    r"cannot|without|lack(?:s|ed|ing)?|absen(?:t|ce))"
    r"|(?P<up>increas\w*|higher|greater|larger|rise|rising|elevat\w*)"
    r"|(?P<down>decreas\w*|reduc\w*|lower\w*|smaller|fewer|declin\w*)"
    r"|(?P<for>support\w*|confirm\w*|agree\w*|consistent)"
    r"|(?P<against>contradict\w*|refut\w*|disagree\w*|inconsistent|reject\w*)"
    r")\b|" + _TOPIC_WORD.pattern, re.IGNORECASE,
)
_OPPOSITE: Final[dict[str, str]] = {
    "up": "down", "down": "up", "for": "against", "against": "for",
}
# It refers to at most this many topic words before and after it. Two texts say
# the same with it if they share this many of them.
_BEFORE: Final[int] = 3
_AFTER: Final[int] = 4
_SHARED: Final[int] = 2
_ELLIPSIS: Final[re.Pattern[str]] = re.compile(r"\.{3}|\u2026")
# Where the ending of a sentence can be left out, unless it restricts what
# stands before it.
_PART_END: Final[re.Pattern[str]] = re.compile(r"[,;](?=\s)")
_RESTRICTION: Final[re.Pattern[str]] = re.compile(
    r"\b(?:although|but|cannot|despite|except|however|if|never|no|nor|not|"
    r"only|though|unless|until|when|where|whereas|while|without|yet)\b|n't",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class SourcePassage:
    """What one original passage contains.

    Attributes
    ----------
    source: int
        Physical citation number of its file.
    words: str
        Its words by ``plain_text``, with a space before and after.
    stems: frozenset[str]
        Its topic words by ``topic_stems``.
    facts: frozenset[tuple[str, ...]]
        Its numbers, units and comparisons by ``_facts``, and each number with
        what it can measure or count: ``("1.8", "μm")``.
    turns: tuple[tuple[str, frozenset[str]], ...]
        Its words that can turn a statement around, by their group in
        ``_TURN``, with the topic words around them.
    denied: frozenset[frozenset[str]]
        Topic words, one or two, that it only has with a negation.

    """

    source: int
    words: str
    stems: frozenset[str]
    facts: frozenset[tuple[str, ...]]
    turns: tuple[tuple[str, frozenset[str]], ...]
    denied: frozenset[frozenset[str]]


def source_passage(source: int, text: str) -> SourcePassage:
    """Prepare an original passage for comparisons.

    Parameters
    ----------
    source: int
        Physical citation number of its file.
    text: str
        Original indexed text.

    Returns
    -------
    SourcePassage
        Words and facts of the passage.

    """

    text = _same_spelling(text)
    turns, denied = _turns(text)
    facts = _facts(_digits(text))
    for number, things in _quantities(_digits(text)):
        facts.update(
            (value, thing) for value in ("", number) for thing in things
        )
    return SourcePassage(
        source, f" {plain_text(text)} ", frozenset(topic_stems(text)),
        frozenset(facts),
        tuple((kind, before | after) for kind, before, after in turns),
        frozenset(denied),
    )


def confirm(
    text: str, passages: Sequence[SourcePassage],
    ignored: Collection[str] = (),
) -> tuple[str, tuple[int, ...]]:
    """Return a text as far as original passages support it.

    Parameters
    ----------
    text: str
        A quote, or a summary that a model wrote.
    passages: Sequence[SourcePassage]
        The document's passages.
    ignored: Collection[str], optional
        Stems of words that say nothing about the document, such as those
        of the question that the text answers. A word of fewer letters than
        a stem also stands for its inflected forms.

    Returns
    -------
    tuple[str, tuple[int, ...]]
        The text, and the physical sources of the passages that support it.
        An ending without support is replaced by an ellipsis. Both are
        empty if not even the beginning has support.

    Notes
    -----
    A text that occurs in a passage is a quote and always accepted. In any
    other text, each sentence needs one passage that ``_source_of`` accepts.
    An ending after a comma or semicolon can be left out, but not if it
    restricts the rest ("..., but only in fixed samples"). The parts of a text
    with an ellipsis belong together, like one sentence.

    """

    text = text.strip()
    quoted = _quoted(text, passages)
    if quoted is not None:
        return text, (quoted,)
    ignored = frozenset(ignored)
    kept: list[str] = []
    sources: dict[int, None] = {}
    complete = True
    spans = ([(0, len(text))] if _ELLIPSIS.search(text)
             else _sentences(text))
    for begin, end in spans:
        sentence = text[begin:end]
        part, source = _supported_beginning(sentence, passages, ignored)
        if part:
            kept.append(part)
            sources[source] = None
        if part != sentence:
            complete = False
            break
    if not kept:
        return "", ()
    result = " ".join(kept)
    if not complete:
        result = result.rstrip(" .,;:") + "\u2026"
    return result, tuple(sources)


def _supported_beginning(
    sentence: str, passages: Sequence[SourcePassage],
    ignored: frozenset[str],
) -> tuple[str, int]:
    """Return a sentence, or its longest beginning, with its source.

    Parameters
    ----------
    sentence: str
        One sentence of a summary.
    passages: Sequence[SourcePassage]
        The document's passages.
    ignored: frozenset[str]
        Topic words that do not count.

    Returns
    -------
    tuple[str, int]
        The supported text and the physical source, or ``("", 0)``.

    """

    ends = [match.start() for match in _PART_END.finditer(sentence)]
    for end in (len(sentence), *reversed(ends)):
        if _RESTRICTION.search(sentence, end):
            break
        source = _source_of(sentence[:end], passages, ignored)
        if source is not None:
            return sentence[:end], source
    return "", 0


def _source_of(
    text: str, passages: Sequence[SourcePassage], ignored: frozenset[str],
) -> int | None:
    """Find the file of the passage that supports a sentence best.

    Parameters
    ----------
    text: str
        A sentence or its beginning.
    passages: Sequence[SourcePassage]
        The document's passages.
    ignored: frozenset[str]
        Topic words that do not count.

    Returns
    -------
    int | None
        Physical source, or None if no passage supports the sentence.

    Notes
    -----
    The passage must have all numbers, units, comparisons and names of the
    sentence, and the shares of its topic words in ``_SUPPORTED`` and
    ``_CLAUSE_SUPPORTED``. It must not deny what the sentence states
    (``_denies``), or lack a "not" or an "increased" of the sentence
    (``_agrees``). The word "two" can be the writer's own ("at two
    temperatures"). The passage must only not count otherwise.

    """

    quoted = _quoted(text, passages)
    if quoted is not None:
        return quoted
    text = _same_spelling(text)
    stems, *clauses = (
        {
            stem for stem in topic_stems(part) - ignored
            if not any(stem.startswith(word) and stem[len(word):]
                       in _INFLECTIONS for word in ignored)
        }
        for part in (text, *_CLAUSE.split(text))
    )
    facts = _facts(text)
    numbers = sum(len(fact) == 1 for fact in facts)
    if not stems or len(stems) + numbers < _MIN_WORDS:
        return None
    own = {("2",)} - facts
    facts = _facts(_digits(text)) - own
    quantities = list(_quantities(_digits(text)))
    clauses = [words for words in clauses if len(words) >= _MIN_WORDS]
    names = list(_names(text))
    fitting = [
        passage for passage in passages
        if facts <= passage.facts
        and len(stems & passage.stems) >= _SUPPORTED * len(stems)
        and all(len(words & passage.stems) >= _CLAUSE_SUPPORTED * len(words)
                for words in clauses)
        and all(_has_name(name, passage.words) for name in names)
        and all(_has_quantity(number, things, passage, (number,) in own)
                for number, things in quantities)
    ]
    fitting.sort(key=lambda passage: len(stems & passage.stems), reverse=True)
    turns = []
    for kind, before, after in _turns(text)[0]:
        words = after if kind == "no" and len(after) > 1 else before | after
        if words & stems:
            turns.append((kind, words & stems))
    for passage in fitting:
        # What the best passage denies, no other one can settle.
        if _denies(passage, stems, turns):
            return None
        if all(_agrees(kind, words, passage, passages)
               for kind, words in turns):
            return passage.source
    return None


def _quoted(text: str, passages: Sequence[SourcePassage]) -> int | None:
    """Return the file of the first passage that contains the text.

    Parameters
    ----------
    text: str
        Text to find.
    passages: Sequence[SourcePassage]
        The document's passages.

    Returns
    -------
    int | None
        Physical source, or None if no passage has all words in a row.

    """

    words = plain_text(text)
    return next((
        passage.source for passage in passages
        if words and f" {words} " in passage.words
    ), None)


def _facts(text: str) -> set[tuple[str, ...]]:
    """Return the numbers, units and comparisons that a text states.

    Parameters
    ----------
    text: str
        A summary or an original passage.

    Returns
    -------
    set[tuple[str, ...]]
        ``("1.8",)`` and ``("", "μm")`` for "1.8 micrometers", ``("p", "<",
        "0.05")`` for "p < 0.05". The unit is only noticed by its name.

    """

    text = _IN_WORD.sub("_", text)
    return {
        (_number(value),) for value in
        (*_FACT_NUMBER.findall(text), *_ORDINAL.findall(text))
    } | {
        ("", _unit(match[0])) for match in _WORD.finditer(text)
        if _UNIT_NAME.fullmatch(match[0])
    } | _comparisons(text)


def _quantities(text: str) -> Iterator[tuple[str, tuple[str, ...]]]:
    """Find numbers with what they measure or count.

    Parameters
    ----------
    text: str
        A summary or an original passage.

    Yields
    ------
    tuple[str, tuple[str, ...]]
        A number and the words after it, at most three, any of which can say
        what it measures or counts: ``("240", ("image", "frame"))`` for "240
        image frames". A percentage is complete without them.

    """

    for listed, after in _VALUES.findall(_IN_WORD.sub("_", text)):
        things = tuple(map(_unit, takewhile(
            lambda word: word.casefold() not in _NO_UNIT, after.split()
        )))
        for value in _FACT_NUMBER.findall(listed):
            if things and not value.endswith("%"):
                yield _number(value), things


def _has_quantity(
    number: str, things: Sequence[str], passage: SourcePassage, own: bool
) -> bool:
    """Tell whether a passage gives this number of these things.

    Parameters
    ----------
    number: str
        A number of a sentence.
    things: Sequence[str]
        What it can measure or count there.
    passage: SourcePassage
        A passage that may support the sentence.
    own: bool
        Whether the writer of the sentence may have counted the things.

    Returns
    -------
    bool
        True if one of the things has the number, but a unit ("ms") or scale
        ("million") after the number must be the same. An own number is also
        right if the passage does not count the things.

    """

    if len(things[0]) < 4 or things[0] in _SCALES:
        things = things[:1]
    if any((number, thing) in passage.facts for thing in things):
        return True
    return own and not any(
        fact[0] and fact[1] in things for fact in passage.facts
        if len(fact) == 2
    )


def _digits(text: str) -> str:
    """Write the numbers from two to twelve in digits.

    Parameters
    ----------
    text: str
        A summary or an original passage.

    Returns
    -------
    str
        The text with "5 sessions" for "five sessions".

    """

    return _COUNT.sub(lambda match: _COUNTS[match[0].casefold()], text)


def _same_spelling(text: str) -> str:
    """Return a text in which equal words and values are written equally.

    Parameters
    ----------
    text: str
        A summary, a quote or an original passage.

    Returns
    -------
    str
        The text without divided words and ligatures, and with values as
        "50%", "29 °C" and "785 nm".

    """

    text = _DIVIDED.sub(r"\1\2", unicodedata.normalize("NFKC", text))
    text = _TEMPERATURE.sub(
        lambda match: f" \u00b0{(match[1] or match[2]).upper()}",
        text.replace("\u2212", "-"),
    )
    return _ATTACHED_UNIT.sub(r"\1 ", _PERCENT.sub("%", text))


def _unit(word: str) -> str:
    """Return one spelling of the word that follows a number.

    Parameters
    ----------
    word: str
        A unit, or what is counted.

    Returns
    -------
    str
        The symbol of a unit, "μm" for "micrometres". Other words are in
        lower case and singular. The first letter of a short word keeps its
        case, because "mW" is not "MW".

    """

    match = _UNIT_NAME.fullmatch(word)
    if match is not None:
        prefix, name = match.groups("")
        word = (_UNIT_SYMBOLS.get(prefix.casefold(), "")
                + _UNIT_SYMBOLS[name[:3].casefold()])
    if len(word) > 3:
        word = word.removesuffix("s")
    return (word[0] if len(word) < 4 else word[0].casefold()
            ) + word[1:].casefold()


def _turns(
    text: str,
) -> tuple[list[tuple[str, frozenset[str], frozenset[str]]],
           set[frozenset[str]]]:
    """Find words that can turn a statement around, and what they refer to.

    Parameters
    ----------
    text: str
        A summary or an original passage.

    Returns
    -------
    tuple[list[tuple[str, frozenset[str], frozenset[str]]],
          set[frozenset[str]]]
        For each such word its group in ``_TURN`` and the stems of topic words
        before and after it: ``("up", {"drift"}, {"after", "heati"})`` for
        "drift increased after heating". Then the stems, one or two, that
        follow a negation and never occur without one: ``{"feedb"}`` and
        ``{"feedb", "contr"}`` for "no feedback controller".

    """

    turns: list[tuple[str, frozenset[str], frozenset[str]]] = []
    denied: set[frozenset[str]] = set()
    stated: set[frozenset[str]] = set()
    for begin, end in _sentences(text):
        words: list[str] = []
        found: list[tuple[str, int]] = []
        for match in _TURN.finditer(text, begin, end):
            kind = match.lastgroup
            if kind is not None:
                found.append((kind, len(words)))
            # "not separately estimated" denies the estimate.
            if kind != "no" and not match[0].endswith("ly"):
                words.extend(topic_stems(match[0]))
        negated = {place for kind, place in found if kind == "no"}
        for place, word in enumerate(words):
            parts = {frozenset({word}),
                     frozenset(words[max(0, place - 1):place + 1])}
            if place in negated:
                denied |= parts | {frozenset(words[place:place + 2])}
            elif place - 1 not in negated:
                stated |= parts
        turns.extend((
            kind, frozenset(words[max(0, place - _BEFORE):place]),
            frozenset(words[place + (kind != "no"):place + _AFTER]),
        ) for kind, place in found)
    return turns, denied - stated


def _has_turn(
    kind: str, words: Collection[str], passage: SourcePassage
) -> bool:
    """Tell whether a passage turns a statement about these words this way.

    Parameters
    ----------
    kind: str
        Group in ``_TURN``.
    words: Collection[str]
        Topic words that it refers to in a sentence.
    passage: SourcePassage
        Where to look.

    Returns
    -------
    bool
        True if a word of the same group stands near the same topic words.

    """

    return any(
        kind == other and len(near & words)
        >= max(1, min(_SHARED, len(words), len(near)))
        for other, near in passage.turns
    )


def _agrees(
    kind: str, words: Collection[str], passage: SourcePassage,
    passages: Sequence[SourcePassage],
) -> bool:
    """Tell whether a sentence may turn a statement as it does.

    Parameters
    ----------
    kind: str
        Group in ``_TURN``.
    words: Collection[str]
        Topic words that it refers to in the sentence.
    passage: SourcePassage
        The passage that supports the sentence otherwise.
    passages: Sequence[SourcePassage]
        The document's passages.

    Returns
    -------
    bool
        True if the passage does the same. A word such as "increased" can also
        come from another passage, unless this one says "reduced".

    """

    if _has_turn(kind, words, passage):
        return True
    if kind == "no" or _has_turn(_OPPOSITE[kind], words, passage):
        return False
    return any(_has_turn(kind, words, other) for other in passages)


def _denies(
    passage: SourcePassage, stems: Collection[str],
    turns: Sequence[tuple[str, Collection[str]]],
) -> bool:
    """Tell whether a passage denies what a sentence states.

    Parameters
    ----------
    passage: SourcePassage
        A passage with the numbers, names and words of the sentence.
    stems: Collection[str]
        Topic words of the sentence that count.
    turns: Sequence[tuple[str, Collection[str]]]
        What ``_turns`` finds in the sentence.

    Returns
    -------
    bool
        True if the sentence uses words without a negation that the passage
        only has with one.

    """

    negated = {word for kind, words in turns if kind == "no"
               for word in words}
    return any(
        words <= stems and words.isdisjoint(negated)
        for words in passage.denied
    )


def _names(text: str) -> Iterator[str]:
    """Find the words of a text that look like names.

    Parameters
    ----------
    text: str
        A sentence or its beginning.

    Yields
    ------
    str
        Words with a capital letter after the first letter, or with letters
        and digits ("U-Net", "BBBC", "GPT-4"), and words with a capital first
        letter that do not begin a sentence. Ordinals and what follows a
        number are left to ``_facts``.

    """

    for match in _WORD.finditer(text):
        word = match[0]
        before = text[:match.start()].rstrip(" \"'\u201c\u2018(*_[\u00b0")
        counted = _FACT_NUMBER.fullmatch((before.split() or [""])[-1])
        if _ORDINAL.fullmatch(word) or counted and word[0].isalpha():
            continue
        if (
            any(char.isupper() for char in word[1:])
            or any(char.isdigit() for char in word)
            and any(char.isalpha() for char in word)
            or word[0].isupper() and before
            and before[-1] not in _SENTENCE_STARTS
        ):
            yield word


def _has_name(name: str, words: str) -> bool:
    """Tell whether a passage contains a name.

    Parameters
    ----------
    name: str
        A word that looks like a name.
    words: str
        Words of the passage, with a space before and after.

    Returns
    -------
    bool
        True for the name itself, also with a number as in "Volpe1,2" or
        "GPT4", for its singular ("VAE" for "VAEs"), or for the name in front
        of ordinary words ("Raman" for "Raman-based").

    """

    plain = plain_text(name)
    if f" {plain} " in words or plain[-1:].isalpha() and re.search(
        rf" {re.escape(plain)}\d+ ", words
    ):
        return True
    if len(name) > 2 and name.endswith("s") and name[-2].isupper():
        return f" {plain_text(name[:-1])} " in words
    first, *rest = name.split("-")
    return bool(rest) and all(
        part.isalpha() and part.islower() for part in rest
    ) and f" {plain_text(first)} " in words


def plain_text(text: str) -> str:
    """Return text for comparing quotes: words only, lower case.

    Parameters
    ----------
    text: str
        A quote or an excerpt.

    Returns
    -------
    str
        Its words and mathematical comparison operators in lower case,
        single-spaced, with line-break hyphenation joined and the ligatures
        of PDF text ("fi" as one character) resolved.

    """

    text = (_same_spelling(text).replace("\u2264", "<=")
            .replace("\u2265", ">=").replace("\u2260", "!="))
    text = re.sub(r"(\d)\s+%", r"\1%", text)
    # Preserve numerical sign, decimal, exponent and percentage meaning.
    # Ignore ordinary punctuation and hyphens in prose as before.
    return " ".join(re.findall(
        r"<=|>=|!=|[<>=\u00b1]|(?<!\w)[+-]?\d+(?:[.,]\d+)*"
        r"(?:e[+-]?\d+)?%?|\w+", text.casefold()
    ))


def topic_stems(text: str) -> set[str]:
    """Return the topic words of a text, by their first letters.

    Parameters
    ----------
    text: str
        A phrase, or a document's title and notes.

    Returns
    -------
    set[str]
        The first ``_STEM`` letters, in lower case, of its words of four or
        more letters that are not in ``_PLAIN_WORDS``.

    """

    return {
        normalized[:_STEM]
        for word in _TOPIC_WORD.findall(text)
        if (normalized := word.casefold().replace("-", ""))
        not in _PLAIN_WORDS and len(normalized) >= 4
    }


def _number(value: str) -> str:
    """Normalize one numeric literal without discarding its sign.

    Parameters
    ----------
    value: str
        A signed number, possibly with an exponent or percentage sign.

    Returns
    -------
    str
        Case-folded literal with Unicode minus normalized and grouping
        commas removed. Unwritten signs are never inferred.

    """

    return value.casefold().replace("\u2212", "-").replace(",", "")


def _comparisons(text: str) -> set[tuple[str, str, str]]:
    """Extract comparison operators and values from source text.

    Parameters
    ----------
    text: str
        A claim or original source text.

    Returns
    -------
    set[tuple[str, str, str]]
        Variable, operator, and signed numerical value, with Unicode
        comparison signs and scientific notation normalized.

    """

    normalized = text.replace("\u2264", "<=").replace("\u2265", ">=")
    return {
        (key.casefold(), operator, _number(value))
        for key, operator, value in _COMPARISON.findall(normalized)
    }
