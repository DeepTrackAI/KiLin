"""Recognize what a message asks KíLín to remember, by its wording.

"From now on, all lengths are in micrometres." and "Remember that the boat is
in Vadstena." are meant for more than one answer. This module finds such
sentences in a message. Like the other wordings that KíLín recognizes, these
are English ones. Nothing is read but the message, and no model is called.

A sentence is something to remember if it says so rather explicitly:

- "Remember ...", "Keep in mind ...", "Note: ...", "..., please remember this",
- "From now on ...", "In future, ...", "As a rule ...",
- "Always ...", "Never ...", "Whenever I ask for a table, give me LaTeX.",
- "In this project, ..." or "In this chat, ..." with a statement or a wish,
- "We decided ...", "Our decision: ...",
- "Keep every answer below 40 words.", "In all answers, ...".

A statement alone ("We use the 532 nm laser.") is not, and neither is a
question, a request about one text or answer, or a sentence in quotation marks.

Key Features
------------
- The user's words are kept as they are, with an explanation that stands next
  to them.
- Tells whether the message also asks for something.
- Recognizes a sentence that names the project.
- Tells a wish about the answers ("Always answer in German.") from what the
  user has settled ("We decided to survey twelve sites.").

Module Structure
----------------
- ``to_remember``

    Find what a message asks to remember, or None.

- ``ToRemember``, ``Entry``

    What was found.

- ``is_wish``

    Tell whether an entry is about KíLín's answers.

Examples
--------
>>> from kilin.to_remember import is_wish, to_remember
>>> to_remember("In this project, depths are in metres.").entries[0]
Entry(text='In this project, depths are in metres.', project=True)
>>> to_remember("Remember that it is broken. Which one do we take?").asks
True
>>> to_remember("Which laser should we use from now on?") is None
True
>>> is_wish("Always answer in German."), is_wish("We decided to use metres.")
(True, False)

"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Final, NamedTuple

from kilin.about_chat import _QUOTED
from kilin.answering import states_something
from kilin.conversation_memory.remembered import LONGEST_ENTRY
from kilin.languages import MESSAGES

__all__ = ["Entry", "ToRemember", "is_wish", "only_points", "to_remember"]

_COMMON: Final = MESSAGES.common_words

_I: Final[re.RegexFlag] = re.IGNORECASE
_SENTENCE: Final[re.Pattern[str]] = re.compile(
    r"(?<=[.!?])" + "".join(
        rf"(?<!\b{word}\.)"
        for word in (*_COMMON.ABBREVIATIONS, *_COMMON.TITLES))
    + r"\s+(?=[A-Z\u00c0-\u00de0-9\"'\u201c\u2018(\[])"
    # A new line that does not go on with the sentence or list a point of it.
    r"|\s*\n\s*(?=[A-Z\u00c0-\u00de\"\u201c])")

# Words before the sentence itself: "OK, thanks. Also, please ...".
_LEAD: Final[str] = (
    r"(?:(?:ok|okay|good|great|thanks|thank you|yes|no|right|fine|perfect"
    r"|well|also|and|but|so|then|now|hi|hello|kilin|k\u00edl\u00edn"
    r"|by the way|one more thing|important|just|please)\b[,.!:;]?\s+)*")
_FILLER: Final[re.Pattern[str]] = re.compile(
    _LEAD.replace(r"\s+)*", r"(?:\s+|$))+$"), _I)
_WANT: Final[str] = (
    r"(?:(?:do|i want you to|i'd like you to|i would like you to"
    r"|you (?:should|must|have to)|we should|let's)\s+)?(?:please |also )*")
# "Can you remember that ...?" and "Could you please always ...?" are wishes.
_POLITE: Final[re.Pattern[str]] = re.compile(
    rf"^{_LEAD}(?:can|could|would) you (?:(?:please |kindly |also )*"
    r"(?=(?:remember|keep in mind|make a note)"
    r"(?: that| to|:| (?:this|it)\W*$))"
    r"|(?:please|kindly) (?=(?:always|never)\b))", _I)
_ASKS: Final[re.Pattern[str]] = re.compile(
    rf"^{_LEAD}(?:what|which|who|whom|whose|when(?! (?:i|you|we)\b)|where|why"
    r"|how|is|are|was|were|do(?! (?:remember|not|keep)\b)|does|did|can|could"
    r"|would|should|will|shall|may|might|has|have|had|am)\b", _I)
_EXPLAINS: Final[re.Pattern[str]] = re.compile(
    rf"^{_LEAD}(?:because|since|as|otherwise|so that)\b"
    # What is not wanted either: "No headings.", "Avoid abbreviations."
    rf"|^{_LEAD}(?:do not|don't|avoid|no)\b", _I)

# What a wish about a whole chat or project can begin with. "In this project,
# find the longest file." is a request like any other.
_WISH: Final[str] = (
    r"(?:please )?(?:always|never|only|do not|don't|let's|act|assume|avoid"
    r"|call|consider|ignore|imagine|keep|leave out|omit|prefer|pretend|skip"
    r"|stick to|stop|treat|(?:answer|reply|respond)(?! (?:the|this|these|my"
    r"|both)\b)|use(?! (?:the|this|these|both|all)\b))\b")
# An instruction, by its first word: "..., give me LaTeX."
_ORDER: Final[str] = (
    r"(?:please )?(?!(?:i|we|you|he|she|it|they|there|the|this|that|these"
    r"|those|an?|my|our|your|his|her|its|their|no|nothing|nobody|some|all"
    r"|both|each|every|one|two|is|are|was|were|what|which|who|how|why)\b)"
    r"[a-z]+")
_REQUEST: Final[str] = (
    r"(?:add|analy[sz]e|check|collect|compare|count|create|describe|draft"
    r"|explain|extract|find|give|identify|list|look|make|name|plan|prepare"
    r"|put|read|review|rewrite|search|show|sort|suggest|summari[sz]e|tell"
    r"|translate|write)\b")
_PLACE: Final[str] = (
    r"(?:in|for|throughout|during|within|across) (?:(?:this|the current|our"
    r"|the|all|all of)(?: (?:my|our|the|these|whole|entire))* (?:chats?"
    r"|conversations?|projects?)|(?:this|our) discussion)\b"
    r"(?! (?:folder|director|report|plan|description|proposal|files?"
    r"|documents?|notes?|manager|team|partners?)\b)")
_TALKED: Final[str] = (
    r"(?! ?(?:(?:have|had|already|also|just|never|only) )*(?:said|told|wrote"
    r"|written|mentioned|asked|talked|discussed|spoken?|covered)\b)")
_VERB: Final[str] = (
    r"(?:is|are|means?|has|have|had|stands?|refers?|counts?|must|should|will"
    r"|cannot|can|does|do|consists?|contains?|includes?|starts?|begins?|ends?"
    r"|gives?|gets?|takes?|needs?|uses?|costs?|holds?)\b")
_STATEMENT: Final[str] = (
    rf"(?:(?:i|we|you)(?:'\w+)?\b{_TALKED}"
    r"|(?:it|the|my|our|your|this|that|these|those|all|each|every|only|no"
    r"|nothing)\b|\"\""
    # "In this project, Jonas mixes the concrete."
    r"|(?-i:[A-Z][\w'-]*[a-z][\w'-]*)(?: and (?-i:[A-Z])[\w'-]+)? (?-i:[a-z])"
    rf"|(?!{_REQUEST}|(?:i|we|you|there)\b)[a-z][\w-]*"
    r"(?: (?!(?:that|which|who|to)\b)[\w-]+){0,4}"
    rf" {_VERB})")
_ANSWERS: Final[str] = (
    r"(?:(?:every|each|any) (?:answer|reply|response)|(?:all|your"
    r"|all (?:of )?(?:your|the)) (?:answers|replies|responses))\b"
    r"(?! (?:to|from|of|about|above|before|again)\b)")

# Sentences that count next to any request.
_EXPLICIT: Final[re.Pattern[str]] = re.compile("|".join((
    # "Remember that ...", "Keep in mind: ...".
    rf"^{_LEAD}{_WANT}(?:always )?(?:remember|keep in mind|bear in mind"
    r"|(?:don't|do not|never) forget|make a note|take note|note down)"
    r"(?:\s*[:,\u2013\u2014-]|\s+(?:that|this|these|the following|for|we|i"
    r"|our|my|always|never)\b|(?<=remember)\s+the\b[^.]*?(?::| (?:is|are)\b))",
    rf"^{_LEAD}{_WANT}(?:save|keep) (?:this|that|it|the following) "
    r"(?:for later|in mind)\b",
    rf"^{_LEAD}so (?:that )?you (?:remember|don't forget) (?:it|this|that)\b",
    r"(?:[,.;:\u2013\u2014-]|\band\b)\s*(?:please )?(?:remember|don't forget"
    r"|note|keep) (?:this|that|it)(?: in mind)?(?:,? please)?\s*[.!]*$",
    # "From now on ...".
    r"\bfrom (?:now|here|today|this (?:point|moment)) on(?:wards?)?\b"
    r"(?! until\b)|\bgoing forward\b|\bhenceforth\b|\bas of (?:now|today)\b"
    r"|\buntil further notice\b|\buntil (?:i|we) say otherwise\b"
    r"|\bstarting (?:now|today)\b",
    rf"^{_LEAD}from (?:today|now|tomorrow),",
    r"\bfor the rest of (?:this|the|our) (?:chat|conversation|project"
    r"|discussion)\b",
    rf"^{_LEAD}as a (?:general )?rule\b",
    rf"^(?!.*\b(?:will|would|could|may|might|probably)\b)(?:{_LEAD}in (?:the )"
    r"?future(?:,| (?:i|we|you|please|always|never|do not|don't|only|use)\b)"
    r"|.*[\w,] in (?:the )?future[.!]*$)",
    # "Always ...", "Whenever I ask for a table, ...".
    rf"^{_LEAD}{_WANT}(?:always|never|(?:don't|do not) ever)\b(?! (?:mind"
    r"|seen|heard|before|had|been|is|was|thought|the same)\b)"
    r"|,\s*always\s*[.!]?$|, so (?:please )?(?:always|never)\b",
    rf"^{_LEAD}(?:whenever|every time|each time|(?:as long as|until) (?:i|we"
    rf"|you))\b[^,]*, (?-i:(?=[a-z])){_ORDER}",
    rf"^{_LEAD}(?:when|if) (?:i|we|you)\b.*, (?:please )?(?:always|never)\b"
    rf"|^{_LEAD}(?:when|if) i (?:say|write|speak|talk)\b.*, i (?:\w+ )?mean\b",
    rf"^{_LEAD}{_ORDER} (?:all|every|each) [^,]*, (?:and |but )?(?:always"
    r"|never)\b",
    rf"^{_LEAD}(?:do not|don't)\b.*\w again[.!]*$",
    # "We decided ...".
    rf"^{_LEAD}(?:(?:in the end|finally|after [^,]{{1,60}}),?\s+)?(?:we|i)"
    r"(?:'ve| have)?(?: now| finally| just| all| already)? (?:decided|agreed"
    r"|settled)(?:\s*:|(?: now)? (?:to|on|upon|that|against|for|not)\b)",
    rf"^{_LEAD}(?:(?:our|my|the|final|new) )*(?:decision|agreement)"
    r"(?: from [^:]{1,40})?\s*(?::|is(?: now)? (?:that|to)\b)",
    rf"^{_LEAD}it(?:'s| is| has been)(?: now)? (?:decided|agreed|settled)\b"
    r"(?! by\b)|\b(?:is|are) (?:now )?(?:settled|decided|agreed)\s*(?::"
    r"|[.!]*$)",
    rf"^{_LEAD}let's (?:agree|settle) (?:that|on)\b",
    # "Keep every answer below 40 words."
    rf"^{_LEAD}(?:in|for|at the (?:start|beginning|top|end|bottom) of) "
    rf"{_ANSWERS}",
    rf"^{_LEAD}(?:keep|start|begin|open|end|finish|close|write|give|make"
    rf"|limit|format|phrase) {_ANSWERS}",
    rf"^{_LEAD}{_ANSWERS} (?:should|must|has to|have to|needs? to|may|can"
    r"|with|without|no longer|at most|only|please|in (?!the|this|that|our|my"
    r"|both|table|figure)\w)",
    rf"^{_LEAD}no (?:answers?|repl(?:y|ies)|responses?) (?:longer|with"
    r"|without|may|should|over|above)\b",
    rf"^{_LEAD}(?:i|we)(?:'d| would)?(?: always| generally| usually)? (?:want"
    r"|need|prefer|like) (?:(?!(?:the|these|those|all|your|my|both)\b)[\w-]+,?"
    r" ){1,4}(?:answers|replies|responses)\b(?! (?:to|from|of|for|about)\b)"
    rf"|^{_LEAD}(?:i|we) prefer (?:answers|replies|responses)\b",
    rf"^{_LEAD}(?:i|we)(?:'d| would)? (?:want|need|prefer|like) (?:all|every"
    r"|each|your) (?:answers?|repl(?:y|ies)|responses?) (?:in|to (?:be|begin"
    r"|contain|end|have|include|name|start|stay))\b",
    # "In this project, all depths are in metres.", "In this chat, avoid ...".
    rf"^{_LEAD}{_PLACE}(?:\s*:\s*(?!{_REQUEST})|,? {_WISH}|,? {_STATEMENT})",
    rf"^{_LEAD}{_WISH}.*\b{_PLACE}(?: in (?-i:[A-Z])\w+)?[.!]*$",
    rf"^{_LEAD}(?:i|we)(?:'\w+)?\b{_TALKED}(?!.*\b(?:list|summary|overview"
    rf"|outline|table|copy|version)\b) .*\b{_PLACE}[.!]*$",
)), _I)
# These belong to a request that stands next to them: "Write the abstract.
# Don't forget to name the funding.", "Note that it has two parts. Compare
# them."
_BESIDES: Final[re.Pattern[str]] = re.compile("|".join((
    rf"^{_LEAD}{_WANT}(?:remember|(?:don't|do not|never) forget) to\b",
    rf"^{_LEAD}{_WANT}note(?:(?: to [^:]{{1,30}})?\s*:| that\b"
    r"|.{0,20}\bfor later\b)",
)), _I)
# "Remember that." and "Always do it." have their content in the sentence
# before.
_POINTS: Final[re.Pattern[str]] = re.compile(
    rf"^{_LEAD}{_WANT}(?:(?:remember|note|save|(?:don't|do not) forget"
    r"|keep in mind|make a note of|(?:always|never) \w+) (?:this|that|it)"
    r"(?: for later| again)?|keep (?:this|that|it) in mind)(?:,? please)?"
    r"\s*[.!?]*$", _I)
# "Remember that.", but not "Always do it."
_KEEP: Final[re.Pattern[str]] = re.compile(
    r"\b(?:remember|forget|in mind|for later|make a note)\b", _I)
# "Translate this: From now on ..." holds a text to work on.
_WORKS_ON: Final[re.Pattern[str]] = re.compile(
    rf"^{_LEAD}(?:check|correct|edit|explain|improve|paraphrase|polish"
    r"|proofread|rephrase|rewrite|shorten|summari[sz]e|translate)\b"
    r"[^.!?\n]{0,80}:", _I)

# What can stand in front of an instruction about the answers: "From now on,
# please ...", "In this chat, always ...", "Whenever I ask for a table, ...".
_BEFORE: Final[str] = (
    rf"{_LEAD}(?:(?:i want|i'd like|i would like) you to |you (?:should|must"
    r"|have to|may|can) |(?:can|could|would) you |let's )?(?:please )?"
    r"(?:(?:remember|don't forget|do not forget) (?:to )?"
    r"|(?:remember|note|important|rule)(?: for later)?: ?)?"
    r"(?:(?:from (?:now|here|today|this (?:point|moment)) on(?:wards?)?"
    r"|starting now|going forward|henceforth|as of (?:now|today)"
    r"|in (?:the )?future|as a (?:general )?rule)[,:]? "
    r"|(?:in|for|during|throughout|across|within) (?:this|our|the|all|every"
    r"|each|any|my|your|the rest of|all my|all your|all the|the whole)"
    r"(?: this| the)? (?:chats?|conversations?|projects?|discussions?"
    r"|answers?|repl(?:y|ies)|responses?|texts?)[,:]? "
    r"|(?:whenever|every time|each time|when|if|as long as|until) [^,]+, )*"
    r"(?:(?:please|always|never|only|ever|do not|don't|let's|also) )*")
_ABOUT_ANSWERS: Final[re.Pattern[str]] = re.compile(
    rf"^{_BEFORE}(?:abbreviate|act|add|answer|ask|avoid|be|begin|call|change"
    r"|check|cite|convert|correct|describe|end|explain|focus|format|give"
    r"|guess|highlight|ignore|include|keep (?:your|the(?! following)|all|it"
    r"|every|each|using|to)|leave|list|make(?! a note)|mark|mention|name"
    r"|number|omit|pretend|put|quote|repeat|reply|respond|round|say|show|skip"
    r"|sort|speak|spell|start|state|stick|stop|suggest|summari[sz]e|talk|tell"
    r"|translate|treat|use|warn|write)\b(?! (?:is|are|was|were|means?|has"
    r"|have)\b)"
    r"|\b(?:your|every|each|all|any|no|short|long|shorter|the) (?:answers?"
    r"|repl(?:y|ies)|responses?)\b"
    r"|\banswers? (?:with|in|based|that|should|must)\b"
    r"|, so (?:please )?(?:always|never)\b"
    r"|\byou (?:may|should|must|can|are|have to|need to)\b"
    r"(?! (?:to )?(?:remember|keep in mind|know))", _I)


class Entry(NamedTuple):
    """Something to remember, in the user's words.

    Attributes
    ----------
    text: str
        One or more sentences, on one line.
    project: bool
        Whether it names the project and holds in all its chats. Otherwise it
        holds in the chat in which it was said.

    """

    text: str
    project: bool = False


@dataclass(frozen=True, slots=True)
class ToRemember:
    """What a message asks to remember.

    Attributes
    ----------
    entries: tuple[Entry, ...]
        At least one, in the order of the message.
    asks: bool
        Whether the message also asks for something.

    """

    entries: tuple[Entry, ...]
    asks: bool = False


def _unquoted(text: str) -> str:
    """Replace the words in quotation marks, which are not the user's own.

    Parameters
    ----------
    text: str
        Sentence with straight apostrophes.

    Returns
    -------
    str
        The sentence with an empty pair of quotation marks in their place.

    """

    return _QUOTED.sub('""', text)


def _kind(sentence: str) -> str:
    """Tell what one sentence of a message is.

    Parameters
    ----------
    sentence: str
        Sentence on one line.

    Returns
    -------
    str
        ``remember`` for something to remember, ``besides`` for what is that
        only without a request next to it, ``points`` for "Remember that.",
        ``tells`` for a statement, ``asks`` for a question or request, and
        nothing for "Thanks!".

    """

    text = _unquoted(sentence.replace("\u2019", "'"))
    if _FILLER.match(text):
        return ""
    polite = _POLITE.sub("", text)
    if polite != text:
        text = polite.rstrip("? ")
    elif text.rstrip("\"') ]").endswith("?") or _ASKS.match(text):
        return "asks"
    for kind, pattern in (("points", _POINTS), ("remember", _EXPLICIT),
                          ("besides", _BESIDES)):
        if pattern.search(text):
            return kind
    return "tells" if (
        states_something(text) or _EXPLAINS.match(text)) else "asks"


def to_remember(message: str) -> ToRemember | None:
    """Find what a message asks to remember.

    Parameters
    ----------
    message: str
        Message of the user.

    Returns
    -------
    ToRemember | None
        The sentences to remember, each with the statements around it that
        explain it. None if there are none, for a long message, and for one
        with a text to work on.

    Notes
    -----
    "Remember that." alone has no entry, because the message does not say
    what is meant. ``only_points`` recognizes it.

    """

    if len(message) > LONGEST_ENTRY or _WORKS_ON.match(
            message.replace("\u2019", "'")):
        # A long message is a text to work on, too.
        return None
    sentences = [" ".join(part.split()) for part in _SENTENCE.split(
        message.strip()) if part.strip()]
    kinds = [_kind(sentence) for sentence in sentences]
    asked = " ".join(
        sentence for sentence, kind in zip(sentences, kinds)
        if kind == "asks")
    if asked:
        kinds = ["tells" if kind == "besides" else kind for kind in kinds]
    entries: list[list[str]] = []
    before: list[str] = []
    for sentence, kind in zip(sentences, kinds):
        if kind == "points" and (before or entries):
            if before:
                entries.append([*before, sentence])
            else:
                entries[-1].append(sentence)
        elif kind in ("remember", "besides"):
            # An explanation in front belongs to the first entry, unless the
            # message goes on with a request that may need it.
            entries.append([*(() if asked or entries else before), sentence])
        elif kind == "tells" and entries:
            entries[-1].append(sentence)
        elif kind == "tells":
            before.append(sentence)
            continue
        elif kind:
            asked = asked or sentence
        before = []
    if not entries:
        return None
    return ToRemember(tuple(
        Entry(text, re.search(r"\bprojects?\b", _unquoted(text), _I)
              is not None)
        for text in map(" ".join, entries)
    ), bool(asked))


def only_points(message: str) -> bool:
    """Tell whether a message asks to remember something it does not name.

    Parameters
    ----------
    message: str
        Message of the user.

    Returns
    -------
    bool
        True for "Remember that." and "Thanks! Please keep this in mind.",
        with nothing else in the message.

    """

    if len(message) > LONGEST_ENTRY:
        return False
    sentences = [" ".join(part.split()) for part in _SENTENCE.split(
        message.strip()) if part.strip()]
    kinds = [(_kind(sentence), sentence) for sentence in sentences]
    return [kind for kind, _ in kinds if kind] == ["points"] and any(
        kind and _KEEP.search(sentence.replace("\u2019", "'"))
        for kind, sentence in kinds)


def is_wish(entry: str) -> bool:
    """Tell whether an entry is about KíLín's answers.

    Parameters
    ----------
    entry: str
        Something that the user asked to remember.

    Returns
    -------
    bool
        True for a wish about the language, length, form or words of the
        answers. False for everything that the user has settled, and for a
        text in another language than English.

    """

    return _ABOUT_ANSWERS.search(entry.replace("\u2019", "'")) is not None
