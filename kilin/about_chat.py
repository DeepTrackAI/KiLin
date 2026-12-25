"""Recognize questions about the conversation itself, by their wording.

"What have we discussed?", "Summarize this chat." and "What did we decide about
the laser?" ask for what was said, not for what the documents say. The saved
turns answer them without a model. This module tells which kind of question a
message is, whether it means this chat or the whole project, and which topic it
names. Like the other wordings that KíLín recognizes, these are English ones.

A question needs one of these signs:

- "we", "I" or "you" with a verb of talking or deciding in the past ("did we
  choose", "what I asked you"), or "what do you remember about",
- a word for the talk itself with "our", "my", "your" or "this" ("our
  decision", "this chat"),
- a fixed wording as a whole message, such as "What is still open?".

Questions about texts, results and other people stay ordinary ones: "What did
the authors decide?", "What did we say in the introduction?", "What did we
measure?". So does a message that also asks for something else.

Key Features
------------
- No model is called, and nothing is read but the message.
- What is not recognized is answered as any other question.

Module Structure
----------------
- ``about_chat``

    Tell what a message asks about the conversation, or None.

- ``ChatQuestion``

    The kind of question, what it covers, and its topic.

- ``topic_words``

    The words of a text that name a topic.

Examples
--------
>>> from kilin.about_chat import about_chat
>>> about_chat("What did we decide about the laser?").topic
'laser'
>>> about_chat("What have we discussed in this project?").where
'project'
>>> about_chat("What does the paper say about the laser?") is None
True

"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Final

__all__ = [
    "COVERED", "DECIDED", "OPEN", "REMEMBERED", "SUMMARY", "TOPIC",
    "OTHER_CHATS", "PROJECT", "THIS_CHAT",
    "ChatQuestion", "about_chat", "topic_words",
]

COVERED: Final[str] = "covered"
DECIDED: Final[str] = "decided"
OPEN: Final[str] = "open"
REMEMBERED: Final[str] = "remembered"
SUMMARY: Final[str] = "summary"
TOPIC: Final[str] = "topic"
# Which turns a question means.
THIS_CHAT: Final[str] = "chat"
OTHER_CHATS: Final[str] = "other_chats"
PROJECT: Final[str] = "project"

_I: Final[re.RegexFlag] = re.IGNORECASE
# A longer message is a text to work on, or a request with details.
_MOST_SENTENCES: Final[int] = 3
_MOST_CHARACTERS: Final[int] = 500

# Words before the question itself: "Thanks. By the way, can you tell me ...".
_LEAD: Final[re.Pattern[str]] = re.compile(
    r"^(?:(?:ok|okay|thanks|thank you|so|and|now|well|hi|hello|kilin|k\u00edl"
    r"\u00edn|please|by the way|back to the start|one more question"
    r"|before we go on|for the record|wait|i lost track|sorry"
    r"|just to be sure|just to check|quick (?:question|check)|sorry to ask"
    r"|again|also|but|hm+)\b[,.!:;]?\s+|remind me[,:]\s+"
    r"|(?:can|could|would|will) you (?:please |kindly |quickly |briefly "
    r"|just )*"
    r"|(?:i'd|i would) like (?:you to |to see |to have )?"
    r"|i (?:want|need) (?:you to |to see |to have )?|let's (?=recap|sum)"
    r"|(?:can|could|may) (?:i|we) (?:please )?(?=(?:have|get|see) "
    r"(?:a|an|the)\b)|let me (?=see|have)"
    r"|i(?:'ve| have)? (?:forgot|forgotten|lost) (?=what|which|why|how|when"
    r"|where|if|whether)"
    r"|i (?:can't|cannot|don't) (?:remember|recall) (?=what|which|why|how"
    r"|when|where|if|whether))+", _I)
# "Do you remember whether we discussed ..." asks the same as "Did we ...".
_WHETHER: Final[re.Pattern[str]] = re.compile(
    r"^(?:(?:do|can) you )?(?:still )?(?:remember|recall|know) "
    r"(?:if|whether) (?=(?:we|i)\b)", _I)
_POLITE_END: Final[re.Pattern[str]] = re.compile(
    r"(?:,? (?:please|thanks|thank you|for me|once more))+$", _I)
_ADVERB: Final[str] = (
    r"(?:(?:just|already|ever|originally|finally|actually|now|initially"
    r"|first|last|in the end|previously|earlier|eventually|once|always"
    r"|never|not|yet|still|both|all|also|together|really|exactly)\s+)*")
_DECIDE: Final[str] = (
    r"(?:decid(?:e|ed)|agree(?:d)?|settled?|chose|choose|chosen"
    r"|pick(?:ed)?|conclude(?:d)?|select(?:ed)?|exclude(?:d)?"
    r"|reject(?:ed)?|rule(?:d)? out|drop(?:ped)?|le(?:ave|ft) out"
    r"|switch(?:ed)? to|prefer(?:red)?|end(?:ed)? up|go(?:ne)? (?:for|with)"
    r"|went (?:for|with)|opt(?:ed)? for|plan(?:ned)?|want(?:ed)? to"
    r"|made up our minds?|commit(?:ted)? to|decided)")
_TALK: Final[str] = (
    r"(?:le(?:ave|ft)(?= open)|discuss(?:ed)?|talk(?:ed)?(?: about)?"
    r"|sp(?:eak|oke|oken)(?: about)?|cover(?:ed)?"
    r"|go(?:ne)? (?:through|over)|went (?:through|over)|say|said"
    r"|mention(?:ed)?|ask(?:ed)?|t(?:ell|old)|suggest(?:ed)?|propose(?:d)?"
    r"|recommend(?:ed)?|specif(?:y|ied)|{consider}touch(?:ed)? on"
    r"|come up with|came up with|answer(?:ed)?|advise(?:d)?|note(?:d)?"
    r"|bring up|brought up|raise(?:d)?)")
_WE_TALK: Final[str] = _TALK.replace("{consider}", r"consider(?:ed)?|")
_YOU_TALK: Final[str] = _TALK.replace("{consider}", "")
_STOP: Final[str] = (
    r"(?:stop(?:ped)?|le(?:ave|ft) off|got to|get to"
    r"|le(?:ave|ft) (?:it|things))")
_PAST_FORM: Final[str] = (
    r"(?:decided|agreed|settled|chose|chosen|picked|concluded|selected"
    r"|excluded|rejected|ruled out|dropped|left out|switched to|preferred"
    r"|ended up|went (?:for|with)|gone (?:for|with)|opted for|planned"
    r"|wanted to|made up our minds?|committed to|discussed"
    r"|talked(?: about)?|spoken?(?: about)?|spoke(?: about)?|covered"
    r"|gone (?:through|over)|went (?:through|over)|said|mentioned|asked"
    r"|told|suggested|proposed|recommended|specified|considered|touched on"
    r"|came up with|come up with|answered|noted|brought up|raised"
    r"|left(?= open))")
_NOT_BEFORE: Final[str] = (
    r"(?!(?:should|can|could|would|will|shall|may|might|must|do|does|if"
    r"|because|and|but|let|before|after|until|unless|so|since|as)\b)")
_CHOICE: Final[str] = r"(?:decisions?|choices?|agreements?|conclusions?)"
# Only without a topic, and with a word for the chat or "so far".
_DID: Final[str] = (
    r"(?:do|done|been doing|been working on|work(?:ed)? on|achieve(?:d)?"
    r"|accomplish(?:ed)?|get done|got done|manage(?:d)?)")
_WHO: Final[str] = r"(?:we|i|you and i|the two of us)"
_PAST: Final[tuple[re.Pattern[str], ...]] = tuple(
    re.compile(pattern, _I) for pattern in (
        rf"\b(?:did|have|had|haven't|didn't|hadn't) {_WHO} {_ADVERB}"
        rf"(?P<v>(?:{_DECIDE}|{_WE_TALK}))\b",
        rf"\b(?:did|have|had) you {_ADVERB}(?P<v>{_YOU_TALK}"
        r"|explain(?:ed)?|give|given)\b",
        rf"\b{_NOT_BEFORE}[\w']+ {_WHO}(?:'ve| have|'d| had)? {_ADVERB}"
        rf"(?P<v>{_PAST_FORM})\b",
        rf"\b{_WHO} (?:haven't|didn't|have not|did not) {_ADVERB}"
        rf"(?P<v>(?:{_DECIDE}|{_WE_TALK}))\b",
        rf"\b{_CHOICE} (?:that )?{_WHO}(?:'ve| have)? {_ADVERB}"
        r"(?P<v>made|took|taken|reached|came to|come to)\b",
        rf"\b{_CHOICE} (?:did|have) {_WHO} {_ADVERB}"
        r"(?P<v>ma[dk]e|took|taken?|reach(?:ed)?|come to)\b",
        r"\b(?:what|which|why|how|when|where|that|everything|\w+) you"
        rf"(?:'ve| have| had)? {_ADVERB}"
        r"(?P<v>said|mentioned|told|suggested|proposed|recommended"
        r"|answered|advised)\b",
        rf"\b(?:were|are|was|have) {_WHO} (?:been )?"
        r"(?P<v>talking about|discussing|speaking about|working on)\b",
    ))
_NOUN: Final[re.Pattern[str]] = re.compile(
    r"\b(?:our|my|your)(?: (?:own|final|last|first|original|earlier"
    r"|previous|main|current|latest))* (?P<n>decisions?|choices?"
    r"|agreements?|conclusions?|discussions?|conversations?|chats?"
    r"|arguments?|suggestions?|recommendations?|proposals?|talks?)\b"
    r"|\bthe (?:final|last|original|earlier|previous) (?P<n2>decisions?"
    r"|agreements?|choice|discussion|conversation|chat)\b", _I)
_CHAT: Final[str] = (
    r"(?:(?:this|our|our current|the current|this whole|our whole"
    r"|the whole|this entire|our entire|the entire|the) (?:chat"
    r"|conversation|session|dialogue|dialog|thread)|(?:this|our"
    r"|our current|this whole|our whole|this entire|our entire)"
    r" discussion)\b(?! (?:of|between|with|history of|protocol|section))")
_OTHERS: Final[str] = (
    r"(?:(?:the |our |my |these )?(?:other|earlier|previous|last|different"
    r"|older|saved) (?:chats?|conversations?|discussions?|sessions?)"
    r"|(?:all|all of|any of|both|each of) (?:the |our |my |these )?"
    r"(?:chats|conversations))")
_PROJECT: Final[str] = (
    r"(?:(?:this|our|the|the whole|this whole|our whole|the entire"
    r"|this entire) project)\b")
_SO_FAR: Final[str] = (
    r"(?:so far|until now|up to now|till now|to date|today|by now"
    r"|at the moment|at this point|up to this point|last time|yesterday"
    r"|last week|earlier today|before (?:the|that|our|my) \w+"
    r"|since (?:the|that|our|my|last) \w+|this morning|this afternoon"
    r"|the other day|recently|at the start|in the beginning)")
# A place in a text, or a file: the question is about what is written there.
_TEXT: Final[re.Pattern[str]] = re.compile(
    r"\bin (?:the|our|my|your) (?:methods?|results|discussion"
    r"|conclusions?)$|\b(?:in|of|from|to) (?:the|our|my|your|this|that)?"
    r"\s*(?:\w+ ){0,2}?(?:introduction|abstract|methods? section"
    r"|results section|manuscript|paper|papers|drafts?|section|article"
    r"|thesis|chapter|paragraph|caption|supplement|appendix|figure \d+"
    r"|table \d+|documents?|files?|book|report)\b|\b(?:section|chapter"
    r"|figure|table|paragraph|page)\s+\d|\w+\.(?:md|txt|pdf|tex|docx?|py"
    r"|csv)\b|\baccording to\b", _I)
_QUESTION: Final[re.Pattern[str]] = re.compile(
    r"^(?:what|which|who|when|where|why|how|did|do|does|have|has|is|are"
    r"|was|were|had|can|could)\b", _I)
_REQUEST: Final[re.Pattern[str]] = re.compile(
    r"^(?:list|show|give|tell|repeat|recap|summari[sz]e|sum up|collect"
    r"|write|name|remind|recall|go back|come back|outline|wrap up|condense"
    r"|make|prepare|draft|get|have|see|a |the |short|brief|quick|summary"
    r"|overview|everything|all )", _I)
# What else a message can ask for, next to a question about the chat. How to
# answer ("Keep it apart from the sources.") is no request of its own.
_ANOTHER_REQUEST: Final[re.Pattern[str]] = re.compile(
    r"^(?:add|anal[yi][sz]e|assess|brainstorm|calculate|challenge|check"
    r"|clarify|classify|collect|combine|compare|convert|correct|count"
    r"|create|critique|define|describe|design|develop|discuss|draft|edit"
    r"|estimate|evaluate|explain|extract|find|format|generate|give"
    r"|identify|improve|insert|list|make|merge|outline|plan|polish"
    r"|prepare|produce|proofread|propose|read|recap|remove|repeat"
    r"|replace|review|revise|rewrite|search|shorten|show|sketch|sort"
    r"|suggest|summari[sz]e|sum up|tell|translate|turn|verify|write)\b", _I)
_SUMMARY: Final[re.Pattern[str]] = re.compile(
    r"\b(?:summar(?:y|i[sz]e|ies)|recap|sum up|wrap up|overview|outline"
    r"|synopsis|condense)\b", _I)
# A length or a form that quotes and outlines do not have.
_FORMAT: Final[re.Pattern[str]] = re.compile(
    r"\b(?:in (?:at most |about |no more than |up to )?(?:\d+|one|two"
    r"|three|four|five|six|seven|eight|nine|ten|a few|a couple of) (?:\w+ )?"
    r"(?:sentences?|words?|lines?|bullet points?|bullets?|points?"
    r"|paragraphs?)|as (?:a |an )?(?:\w+ )?(?:list|table|bullet points?"
    r"|bullets|paragraph|e-?mail|poem|text|timeline)|(?:make|write|draft"
    r"|prepare) (?:me )?(?:a |an )?(?:table|list|e-?mail|timeline|text"
    r"|paragraph|report)|in (?:german|english|french|italian|spanish"
    r"|swedish|chinese|simple words|plain english|detail)|briefly"
    r"|for (?:my|our|the|a) (?:supervisor|colleagues?|boss|team"
    r"|co-authors?|minutes|report)|(?:email|mail|letter|note) to \w+)\b", _I)
_WRITES: Final[re.Pattern[str]] = re.compile(
    r"^(?:write|draft|prepare|make|explain|describe|compare|check|improve"
    r"|rewrite|translate|shorten|calculate|add|insert)\b"
    r"(?! (?:me )?(?:down|a list|a table|a timeline))", _I)
_LISTS_THE_TALK: Final[re.Pattern[str]] = re.compile(
    r"\b(?:table|list|timeline) (?:of|with) (?:our|my|the|all|everything"
    r"|what)\b", _I)
_WITHIN: Final[str] = rf"(?P<w>{_CHAT}|{_PROJECT}|{_OTHERS}"
# Short questions that name nobody, only as a whole message.
_FIXED: Final[dict[str, re.Pattern[str]]] = {
    OPEN: re.compile(
        r"^(?:what(?:'s| is| remains| are the things)(?: still| left)* "
        r"(?:open|unresolved|unanswered|undecided|unsettled|left to "
        r"(?:decide|clarify|answer|settle|discuss|do)|to be (?:decided"
        r"|clarified|answered|settled))|(?:is|are) (?:anything|something"
        r"|there anything|there any (?:questions|points|decisions)) "
        r"(?:still |left )*(?:open|unanswered|undecided|unresolved)"
        r"|which (?:things|points|questions) (?:are|remain) (?:still )?"
        rf"(?:open|unanswered|undecided))(?:,? (?:{_SO_FAR}|(?:in|for|from) "
        rf"{_WITHIN}|here)|here|yet))*$", _I),
    DECIDED: re.compile(
        r"^(?:any (?:decisions?|agreements?|conclusions?)|(?:did|have) we "
        r"(?:come|came) to (?:a|any) (?:conclusion|decision|agreement)"
        r"|(?:what|which things|has anything|is anything)(?:'s| is| are"
        r"| has| have| was)?(?: already| now| been| all)* (?:decided"
        rf"|settled|agreed(?: on| upon)?))(?:,? (?:{_SO_FAR}|(?:in|for|from) "
        rf"{_WITHIN})|yet|already))*$", _I),
    COVERED: re.compile(
        r"^(?:where (?:were|are) we(?: now| again)?|what (?:has )?happened "
        rf"(?:in|during) (?P<w>{_CHAT}|{_PROJECT})(?: {_SO_FAR})*"
        rf"|what (?:is|was|has) (?:{_CHAT})(?: been)?(?: all)? about"
        rf"(?: {_SO_FAR})*)$", _I),
}
_REMEMBER: Final[re.Pattern[str]] = re.compile(
    r"\b(?:you (?:are |were )?(?:supposed|meant|going) to (?:remember"
    r"|keep in mind|follow)|are you supposed to (?:remember|keep in mind"
    r"|follow)|(?:did|do) (?:i|we) want you to|(?:have|did) you (?:already "
    r"|still )*(?:remember(?:ed)?|kept|keep)\b|are you (?:still )?"
    r"(?:following|remembering)|your memory (?:of|for|about)|(?:do|did"
    r"|will|should|must|have to|can) you (?:always |still |have to |all )*"
    r"(?:remember|keep in mind|follow|respect|do|avoid|know)|you (?:always "
    r"|still |have to |should |must )*(?:remember|keep in mind|follow)"
    r"|(?:are|were) you (?:following|remembering|keeping in mind)"
    r"|(?:i|we)(?:'ve| have)? (?:asked|told|gave|given|tell|ask|give) you\b"
    r"|(?:on|in) your (?:list|memory)|(?:have|got) (?:\w+ ){0,3}?in "
    r"(?:your )?memory)\b", _I)
_REMEMBER_WHAT: Final[re.Pattern[str]] = re.compile(
    r"\b(?:remember|keep in mind|keeping in mind|remembering|memory|rules?"
    r"|wishes|preferences|instructions|always|never|avoid|respect)\b", _I)
_DO_YOU_REMEMBER: Final[re.Pattern[str]] = re.compile(
    r"\b(?:do|can) you (?:still )?(?:remember|recall) (?:what|which|why"
    rf"|how|if|whether|when) {_WHO}\b(?! asked you| told you)", _I)
# "What do you remember about the laser?", "What is in your memory about it?"
_RECALLS: Final[re.Pattern[str]] = re.compile(
    r"\b(?:what (?:else )?(?:do|can|did|should|must|have|will) you|(?:what"
    r"|everything|all) you) (?:still |already |always |now )*"
    r"(?:remember(?:ed)?|recall|ke(?:ep|pt) in mind) {about}|\b(?:do|can) "
    r"you (?:still )?(?:remember|recall) (?:anything|something|what) {about}"
    r"|\b(?:in|from) your (?:memory|list) {about}".replace(
        "{about}", r"(?:about|of|on|regarding|concerning)\b"), _I)
_REMEMBERS: Final[re.Pattern[str]] = re.compile(
    r"\b(?:remember(?:ed)?|recall|(?:in|to) mind|your (?:memory|list))\b", _I)
# Questions that were not answered, in other words than ``_FIXED``.
_NOT_SETTLED: Final[tuple[re.Pattern[str], ...]] = tuple(
    re.compile(pattern, _I) for pattern in (
        r"\b(?:our|my) (?:questions?|points?) (?:could not|couldn't|cannot"
        r"|can't|were not|weren't|are not|aren't|have not been"
        r"|haven't been) (?:be )?(?:answered|settled|resolved|clear)",
        r"\b(?:did|have) we (?:forget|forgotten|miss(?:ed)?) (?:to (?:answer"
        r"|decide|discuss|settle) )?(?:anything|something)"
        r"|\b(?:decisions?|answers?) (?:are|do) we still (?:missing|need"
        r"|lack)|\bstill (?:unclear|open) (?:to|for|between) us\b",
        r"\b(?:questions?|points?|things?) (?:that )?(?:you|we) (?:could not"
        r"|couldn't|can't|cannot|did not|didn't|haven't|have not)(?: yet)? "
        r"(?:answer|find|resolve|settle|clarify)",
    ))
_STILL_TO_DO: Final[re.Pattern[str]] = re.compile(
    rf"\b(?:do|have) {_WHO} still (?:need|have) to\b|\b{_WHO} still "
    r"(?:need|have) to (?:decide|clarify|answer|settle|discuss)\b", _I)
_NOT_DONE: Final[re.Pattern[str]] = re.compile(
    rf"\b(?:haven't|didn't|have {_WHO} not|did {_WHO} not|have {_WHO} "
    rf"{_ADVERB}not|not yet|couldn't|could not)\b|\bopen\b|\bunanswered\b"
    rf"|\b(?:anything|questions?|points?|things?|what) {_WHO} (?:haven't"
    r"|didn't|have not|did not)\b", _I)
_IDEAS_ABOUT: Final[re.Pattern[str]] = re.compile(
    r"\b(?:discussions?|conversations?|chats?|talks?|decisions?|ideas?"
    r"|arguments?|suggestions?) (?:about|of|on|regarding|concerning"
    r"|for)\b", _I)
_ASKS_FOR_NOUN: Final[re.Pattern[str]] = re.compile(
    r"(?:what|which|why|where|how|when|remind|recall|repeat|list|show|give"
    r"|tell|summari|recap|sum up|go back|come back|see|a |the )", _I)
_ASKS_FOR_ADVICE: Final[re.Pattern[str]] = re.compile(
    r"(?:what|how) (?:do|would|should|could|can)\b", _I)
# Words of the question that do not name its topic.
_FRAME: Final[frozenset[str]] = frozenset("""
    what which who whom whose when where why how did do does done have has had
    haven't didn't hadn't is are was were be been being can could would will
    should shall may might must am we i you us me my our your ours mine yours
    it its this that these those there here the a an of and or but not no so
    to in on at by for from with about regarding concerning against as into
    over than then again please also just already ever originally finally
    actually now initially first last end previously earlier eventually once
    always never yet still both all together really exactly else anything
    something nothing everything thing things topic topics question questions
    point points subject subjects issue issues decide decided decision
    decisions agree agreed agreement agreements settle settled choose chose
    chosen choice choices choosing pick picked picking conclude concluded
    conclusion conclusions select selected discuss discussed discussing
    discussion discussions talk talked talking speak spoke spoken say said
    mention mentioned ask asked tell told suggest suggested suggestion
    suggestions propose proposed proposal proposals recommend recommended
    recommendation recommendations specify specified consider considered touch
    touched come came up go went gone through cover covered answer answered
    advise advised note noted argument arguments reason reasons plan planned
    want wanted prefer preferred ended using taking use list show give repeat
    recap summarize summarise summary sum collect write name remind recall
    back overview outline wrap make prepare draft get see short brief quick
    chat chats conversation conversations session project projects far until
    till date today moment time yesterday week morning afternoon day recently
    start beginning if whether remember remembered recalled keep kept mind
    many much kind sort type
    anyway one ones more other others own final original previous main current
    latest whole entire different older any each out off left leave open
    unanswered undecided unresolved detail email mail table text sentences
    words bullet kilin k\u00edl\u00edn switch switched rule ruled drop dropped
    exclude excluded reject rejected happened work worked let's let two down
    need needs following follow followed instructions rules rule's wishes
    preferences memory avoid respect made took taken take reached reach happen
    minds missing said-so forget forgotten unclear supposed meant gave given
""".split())
# "The earlier discussion" can also be one in this chat.
_ELSEWHERE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:other|different) (?:chats?|conversations?|discussions?"
    r"|sessions?)\b", _I)
_IN_THE_TALK: Final[re.Pattern[str]] = re.compile(
    rf"\b(?:in|during|from|of|for|across) (?:{_CHAT}|{_OTHERS}|{_PROJECT})"
    rf"|\b{_SO_FAR}\b", _I)
_NAMES_PROJECT: Final[re.Pattern[str]] = re.compile(
    rf"\b(?:in|for|from|of|across|over|about) {_PROJECT}|\b{_OTHERS}", _I)
_QUOTED: Final[re.Pattern[str]] = re.compile(
    r"\"[^\"]*\"|\u201c[^\u201d]*\u201d|\u201e[^\u201c\u201d]*[\u201c\u201d]"
    r"|\u00ab[^\u00bb]*\u00bb"
    r"|(?<!\w)['\u2018][^'\u2019]*(?:\w['\u2019]\w[^'\u2019]*)*"
    r"['\u2019](?!\w)")
# Between two words of one topic: "temperature of the samples".
_BETWEEN: Final[re.Pattern[str]] = re.compile(
    r"(?:'s)?[\s\"'\u201c\u201d\u2018/&-]*(?:(?:of|for|the|a|an|in|to|with|and"
    r"|or|on|at|by|from|per|our|my|your|its|their|this|that|these|those"
    r"|versus|vs\.?)[\s\"'\u201c\u201d\u2018/&-]+)*", _I)
_SENTENCE: Final[re.Pattern[str]] = re.compile(
    r"(?<=[.!?])\s+(?=[A-Z\u00c0-\u00de0-9\"'\u201c(\[])")


@dataclass(frozen=True, slots=True)
class ChatQuestion:
    """What a message asks about the conversation.

    Attributes
    ----------
    kind: str
        ``topic`` for what was said about something; ``covered``, ``open``
        and ``summary`` for all that was discussed, what is not answered and
        a summary; ``decided`` for the decisions, and ``remembered`` for what
        KíLín was asked to remember.
    where: str
        ``chat`` for the chat in which it is asked, ``project`` if it names
        the project or several chats, and ``other_chats`` if it names those.
    topic: str
        Words that name the topic, for the kind ``topic``; otherwise empty.
    phrase: str
        The topic in the words of the question, such as "temperature of the
        samples".
    formatted: bool
        Whether it wants a length or a form, such as "in two sentences".
    remembers: bool
        For the kinds ``topic`` and ``remembered``: whether it asks what KíLín
        remembers, and not only what was said or which rules it follows.

    """

    kind: str
    where: str = THIS_CHAT
    topic: str = ""
    phrase: str = ""
    formatted: bool = False
    remembers: bool = False


def topic_words(text: str) -> list[str]:
    """Return the words of a question that say what it is about.

    Parameters
    ----------
    text: str
        Question, or a part of one.

    Returns
    -------
    list[str]
        Words in their order, without those that only frame the question.

    """

    text = _IN_THE_TALK.sub(" ", text)
    text = _FORMAT.sub(" ", text)
    text = re.sub(r"(?<=\w)'(?:s|ve|d|re|ll|m)\b", "", text)
    return [
        word for word in re.findall(r"[^\W_]+(?:[-'][^\W_]+)*", text)
        if word.lower() not in _FRAME
        and (len(word) > 1 or word.isdigit() or word.isupper())
    ]


def _phrase(text: str, words: list[str]) -> str:
    """Name a topic as the question does.

    Parameters
    ----------
    text: str
        Question.
    words: list[str]
        Its topic words, in their order.

    Returns
    -------
    str
        The part of the question from the first to the last word. Parts with
        other words between them are separated by commas.

    """

    parts: list[str] = []
    begin = end = 0
    for word in words:
        found = re.compile(
            rf"(?<!\w){re.escape(word)}(?!\w)").search(text, end)
        if found is None:
            return " ".join(words)
        if parts and _BETWEEN.fullmatch(text, end, found.start()):
            parts.pop()
        else:
            begin = found.start()
        end = found.end()
        parts.append(text[begin:end])
    return ", ".join(parts)


def _sentences(message: str) -> list[str]:
    """Split a message into sentences.

    Parameters
    ----------
    message: str
        Message of the user.

    Returns
    -------
    list[str]
        Sentences on one line each.

    """

    text = re.sub(r"\s+", " ", message.replace("\u2019", "'")).strip()
    return [part.strip() for part in _SENTENCE.split(text) if part.strip()]


def _not_answered(text: str) -> bool:
    """Tell whether a question without a topic asks for what is still open.

    Parameters
    ----------
    text: str
        Question without its beginning and end.

    Returns
    -------
    bool
        True for wordings such as "Which questions could you not answer?".

    """

    return any(pattern.search(text) for pattern in _NOT_SETTLED)


def _without_verb(text: str, in_chat: bool) -> str | None:
    """Name the kind of a question that has no verb of talking or deciding.

    Parameters
    ----------
    text: str
        Question without a topic.
    in_chat: bool
        Whether it names the chat.

    Returns
    -------
    str | None
        Kind, or None for an ordinary question.

    """

    if _STILL_TO_DO.search(text):
        return OPEN
    if in_chat and re.search(
            r"\b(?:topics?|subjects?|questions?|points?|decisions?|choices?"
            r"|agreements?|open|unanswered)\b", text, _I):
        if re.search(r"\b(?:open|unanswered|undecided|unresolved)\b",
                     text, _I):
            return OPEN
        return DECIDED if re.search(
            r"\b(?:decisions?|choices?|agreements?)\b", text, _I) else COVERED
    if (re.search(r"\b(?:my|our) questions\b", text, _I)
            and re.search(r"\b(?:open|unanswered|not answered)\b", text, _I)):
        return OPEN
    return None


def _without_topic(
    text: str, verb: str, noun: str, named: bool,
) -> str | None:
    """Name the kind of a question about the talk that names no topic.

    Parameters
    ----------
    text: str
        Question about something said or decided.
    verb: str
        Its verb of talking or deciding, or empty.
    noun: str
        Its word for the talk or a decision, or empty.
    named: bool
        Whether it names the chat or other chats.

    Returns
    -------
    str | None
        Kind, or None if it is about the last answer only, as in "What did
        you say?".

    """

    if _NOT_DONE.search(text):
        return OPEN
    if re.search(rf"\b{_CHOICE}\b", text, _I) or (
            re.fullmatch(_DECIDE, verb, _I)
            and not re.search(r"\b(?:discuss|talk|cover)", text, _I)):
        return DECIDED
    if not verb and not re.match(
            r"(?:discussion|conversation|chat|talk)", noun, _I):
        return None
    if (
        re.match(r"(?:say|said|t(?:ell|old)|ask|asked|suggest|mention"
                 r"|answer|recommend|propose)", verb, _I)
        and not named and not re.search(
            rf"\b{_SO_FAR}\b|\balready\b|\bquestions?\b|\btopics?\b",
            text, _I)
        and re.search(r"\b(?:did|have) you\b|\byou (?:said|told)\b",
                      text, _I)
    ):
        return None
    return COVERED


def _asked(text: str) -> tuple[str, list[str]] | None:
    """Tell what one sentence asks about the conversation.

    Parameters
    ----------
    text: str
        Question or request without its beginning, end and quoted words.

    Returns
    -------
    tuple[str, list[str]] | None
        Kind and topic words, or None for an ordinary question.

    """

    words = topic_words(text)
    if (
        _REMEMBER.search(text) and _REMEMBER_WHAT.search(text)
        and all(_REMEMBER_WHAT.match(word) for word in words)
        and not _DO_YOU_REMEMBER.search(text)
    ):
        return REMEMBERED, []
    if words and _RECALLS.search(text):
        return TOPIC, words
    if not words and _not_answered(text):
        return OPEN, []
    past = next(filter(None, (item.search(text) for item in _PAST)), None)
    noun = _NOUN.search(text)
    in_chat = re.search(_CHAT, text, _I) is not None
    in_others = re.search(_OTHERS, text, _I) is not None
    if _SUMMARY.search(text) and (in_chat or in_others or past or noun):
        if words and (_IDEAS_ABOUT.search(text) or not in_chat):
            return TOPIC, words
        return SUMMARY, []
    if not words and re.search(
            rf"\b(?:have|did) {_WHO} {_ADVERB}{_DID}\b|\bwhat {_WHO}"
            rf"(?:'ve| have)? {_ADVERB}(?:done|worked on|achieved)\b",
            text, _I) and (
                in_chat or _NAMES_PROJECT.search(text)
                or re.search(rf"\b{_SO_FAR}\b|\balready\b", text, _I)):
        return COVERED, []
    if re.search(rf"\bwhere (?:did|have) {_WHO} {_ADVERB}{_STOP}\b",
                 text, _I):
        return COVERED, []
    if not past and not noun:
        kind = None if words else _without_verb(text, in_chat)
        return None if kind is None else (kind, [])
    if not past and (not _ASKS_FOR_NOUN.match(text)
                     or _ASKS_FOR_ADVICE.match(text)):
        return None
    if words:
        return TOPIC, words
    kind = _without_topic(
        text, past["v"] if past else "",
        (noun["n"] or noun["n2"]) if noun else "", in_chat or in_others)
    return None if kind is None else (kind, [])


def about_chat(message: str) -> ChatQuestion | None:
    """Tell what a message asks about the conversation.

    Parameters
    ----------
    message: str
        Message of the user.

    Returns
    -------
    ChatQuestion | None
        First question of the message about the conversation. None for every
        other message, for a long one or one of more than three sentences,
        and for one that also asks for something else.

    Notes
    -----
    A recognized wording is not a proof that something was said. Whoever
    answers looks into the saved turns.

    """

    if len(message) > _MOST_CHARACTERS:
        return None
    parts = _sentences(message)
    if len(parts) > _MOST_SENTENCES:
        return None
    first: ChatQuestion | None = None
    formatted = any(_FORMAT.search(part) for part in parts)
    for part in parts:
        whole = _LEAD.sub("", part).rstrip("?!. ").strip()
        whole = _WHETHER.sub("did ", _POLITE_END.sub("", whole))
        text = _QUOTED.sub('""', whole)
        asks = (part.rstrip("\"' ").endswith("?")
                or _QUESTION.match(text) is not None)
        found = next(((kind, []) for kind, pattern in _FIXED.items()
                      if pattern.match(text)), None)
        if (
            found is None and (asks or _REQUEST.match(text))
            and not _TEXT.search(text)
            and (not _WRITES.match(text) or _SUMMARY.search(text)
                 or _LISTS_THE_TALK.search(text))
        ):
            found = _asked(text)
        if found is not None and text != whole:
            # What did we say about "drift"?
            words = topic_words(whole)
            found = (TOPIC, words) if words and found[0] in (
                TOPIC, COVERED, DECIDED, REMEMBERED) else None
        if found is None:
            if asks or _ANOTHER_REQUEST.match(text):
                return None
        elif first is None:
            kind, words = found
            where = (OTHER_CHATS if _ELSEWHERE.search(text) else
                     PROJECT if _NAMES_PROJECT.search(text) else THIS_CHAT)
            first = ChatQuestion(
                kind, where=where, topic=" ".join(words),
                phrase=_phrase(whole, words), formatted=formatted,
                remembers=kind in (TOPIC, REMEMBERED)
                and _REMEMBERS.search(part) is not None)
    return first
