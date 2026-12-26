"""Recognize in English what KíLín is asked to remember.

Used by ``kilin.to_remember``. A text is one sentence of a message, with
straight apostrophes. What stands in quotation marks is empty there: "Never
say \"\"."

Key Features
------------
- "Remember that ...", "From now on, ...", "We decided ...".
- Wishes about the answers: "Keep every answer below 40 words."
- Sentences that ask for something or explain something, next to it.

Module Structure
----------------
The comment above a constant tells what it is for. The code uses the names in
``__all__``. Names with an underscore are parts of the patterns below them.

Examples
--------
>>> from kilin.languages.en.to_remember import EXPLICIT
>>> EXPLICIT.search("From now on, use SI units.")[0]
'From now on'

"""

from __future__ import annotations

import re
from typing import Final

__all__ = [
    "ABOUT_ANSWERS", "ASKS", "BESIDES", "EXPLAINS", "EXPLICIT", "FILLER",
    "KEEP", "NAMES_PROJECT", "NOT_REMEMBERED", "POINTS", "POLITE", "WORKS_ON",
]

_I: Final[re.RegexFlag] = re.IGNORECASE

# Words before the sentence itself: "OK, thanks. Also, please ...".
_LEAD: Final[str] = (
    r"(?:(?:ok|okay|good|great|thanks|thank you|yes|no|right|fine|perfect"
    r"|well|also|and|but|so|then|now|hi|hello|kilin|k\u00edl\u00edn"
    r"|by the way|one more thing|important|just|please)\b[,.!:;]?\s+)*")
# A sentence with nothing else: "OK, thanks."
FILLER: Final[re.Pattern[str]] = re.compile(
    _LEAD.replace(r"\s+)*", r"(?:\s+|$))+$"), _I)
_WANT: Final[str] = (
    r"(?:(?:do|i want you to|i'd like you to|i would like you to"
    r"|you (?:should|must|have to)|we should|let's)\s+)?(?:please |also )*")
# "Can you remember that ...?" and "Could you please always ...?" are wishes.
POLITE: Final[re.Pattern[str]] = re.compile(
    rf"^{_LEAD}(?:can|could|would) you (?:(?:please |kindly |also )*"
    r"(?=(?:remember|keep in mind|make a note)"
    r"(?: that| to|:| (?:this|it)\W*$))"
    r"|(?:please|kindly) (?=(?:always|never)\b))", _I)
# The beginning of a question, also without a question mark.
ASKS: Final[re.Pattern[str]] = re.compile(
    rf"^{_LEAD}(?:what|which|who|whom|whose|when(?! (?:i|you|we)\b)|where|why"
    r"|how|is|are|was|were|do(?! (?:remember|not|keep)\b)|does|did|can|could"
    r"|would|should|will|shall|may|might|has|have|had|am)\b", _I)
# A sentence that belongs to the one before: "Because it is colder."
EXPLAINS: Final[re.Pattern[str]] = re.compile(
    rf"^{_LEAD}(?:because|since|as|otherwise|so that)\b"
    # What is not wanted either: "No headings.", "Avoid abbreviations."
    rf"|^{_LEAD}(?:do not|don't|avoid|no)\b", _I)
# It holds for the whole project if it names one.
NAMES_PROJECT: Final[re.Pattern[str]] = re.compile(r"\bprojects?\b", _I)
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
EXPLICIT: Final[re.Pattern[str]] = re.compile("|".join((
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
BESIDES: Final[re.Pattern[str]] = re.compile("|".join((
    rf"^{_LEAD}{_WANT}(?:remember|(?:don't|do not|never) forget) to\b",
    rf"^{_LEAD}{_WANT}note(?:(?: to [^:]{{1,30}})?\s*:| that\b"
    r"|.{0,20}\bfor later\b)",
)), _I)
# "Remember that." and "Always do it." have their content in the sentence
# before.
POINTS: Final[re.Pattern[str]] = re.compile(
    rf"^{_LEAD}{_WANT}(?:(?:remember|note|save|(?:don't|do not) forget"
    r"|keep in mind|make a note of|(?:always|never) \w+) (?:this|that|it)"
    r"(?: for later| again)?|keep (?:this|that|it) in mind)(?:,? please)?"
    r"\s*[.!?]*$", _I)
# "Remember that.", but not "Always do it."
KEEP: Final[re.Pattern[str]] = re.compile(
    r"\b(?:remember|forget|in mind|for later|make a note)\b", _I)
# "Translate this: From now on ..." holds a text to work on.
WORKS_ON: Final[re.Pattern[str]] = re.compile(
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
# A wish about the answers and not about the subject: "Always answer in
# German." It holds for every question.
ABOUT_ANSWERS: Final[re.Pattern[str]] = re.compile(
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

# Words that tell how something is remembered or asked, not what.
NOT_REMEMBERED: Final[str] = (
    "agreed always asked chat day decided every first follow from going how "
    "keep kind last later long many mind much never next note now often only "
    "please project remember said settled that the this time told what when "
    "where which who why with you your"
)
