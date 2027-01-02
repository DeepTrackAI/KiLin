"""Route questions by intent and select conversation history.

KíLín has one machine state, ``answering``. Within it, a router model
classifies each question into one of the current project type's intents
(see ``kilin/project_types/``). The configuration, not the router, then
decides the intent's instructions, which earlier turns are included, and
whether evidence is searched, read from one document, reused, or skipped.

Earlier turns enter the prompt as question and answer text only; their
retrieved evidence stays with the turn it was retrieved for. Each turn keeps
a short representation (question, cited sources, and a one-sentence summary
of the answer) so the router can point back to older turns without reading
them. The router model writes the summary once, when the turn is saved; the
answer's first sentence is kept when the answer has only one sentence or
the model gives no usable summary.

A question asked again, with the same normalized wording as an earlier
question, is still routed by the router model, which is told which turn it
repeats and how that turn was answered. Asked right after itself, the
user chooses between the same way again and another way when they can be
asked.

The router's judgement of which turns a question relates to is checked
before it is used: a related turn is kept only when the question points
back (for example "it", "the second one", "you said") or shares a
distinctive term with that turn, and turns whose intent ignores the
conversation (small talk) are never related. The search query is always the
user's own words; when the question points back, the related turns'
questions are added to it, never model-written text.

Key Features
------------

- **Router decision**

    ``route_question`` asks the router model for one line of JSON and
    validates the intent independently of its history fields. Intents
    requiring an earlier turn are unavailable when no eligible turn
    exists. Unusable intent selections fall back to an allowed intent.

- **Replies**

    "Yes, please." after an answer that ends with a question belongs to this
    question. It is no small talk and needs no router.

- **Statements**

    ``route_question`` asks a model whether a message without a question mark
    only tells something. Such a message needs no router
    (``kilin.statements``).

- **Small talk**

    If the router takes a message for small talk, ``route_question`` asks the
    larger model what the message is. If it is something else, the router
    chooses again.

- **Second opinion**

    If the router chose a tool that only lists, counts or quotes,
    ``route_question`` asks the larger model whether an ordinary answer fits
    the message better.

- **Related-turn checks**

    ``route_question`` drops related turns the question gives no sign of
    referring to, and ``search_text`` builds the search from the user's
    own words. Unambiguous comma-separated numeric turn IDs are recovered
    as an integer list. Other malformed history fields fall back safely
    without replacing a valid intent or interrupting answering.

- **History selection**

    ``select_history`` combines the most recent turns with turns the router
    marked as related, depending on the intent's history policy.

- **Turn representations**

    ``turn_representation`` builds a compact summary of a turn, and
    ``summarize_answer`` asks the router model for its one-sentence answer
    summary. Invalid saved representations are rebuilt from the original
    turn.

- **Repeated questions**

    ``route_question`` tells the router when a question repeats an
    earlier turn, and how that turn was answered, so it can judge.

- **Packaged answering defaults**

    The router and history heuristic limits, short-question word count,
    reference-detection pattern, and common-word vocabulary come from the
    ``ANSWERING`` section of ``kilin_defaults.json`` at import time.
    See ``docs/package_defaults.md`` for every setting and its meaning.

Module Structure
----------------

- ``MACHINE_STATE_ANSWERING``

    Canonical string value ``"answering"`` for the only machine state.

- ``MachineState``

    Type alias for ``"answering"``.

- ``MAX_LISTED_TURNS``

    Most earlier turns the router sees, set by packaged defaults.

- ``MAX_RELATED_TURNS``

    Most earlier turns the router may mark as related, set by defaults.

- ``RouteDecision``

    What the router decided for one question.

- ``strip_thinking``

    Remove thinking text from model output.

- ``turn_representation``

    Summarize a turn compactly, optionally with a model-written summary.

- ``summarize_answer``

    Ask the router model for a one-sentence summary of an answer.

- ``another_way_guidance``

    Tell the answer that the user wants another way than an earlier turn.

- ``side_reply``

    Ask a chat model a side question, then restore its conversation.

- ``route_question``

    Classify a question with the router model and check its related turns.

- ``refers_back``

    Tell whether a question's wording depends on earlier turns.

- ``takes_notes``

    Tell whether KíLín takes note of statements in a project type.

- ``states_something``

    Tell whether a sentence only states something.

- ``search_text``

    Build the search query from the user's own words.

- ``select_history``

    Choose which earlier turns enter the prompt.

- ``history_messages``

    Return selected turns as user and assistant messages.

Private helpers build the router prompt, parse its reply, and compare
terms; they are not part of the public API.

Examples
--------
>>> from kilin.answering import RouteDecision, select_history
>>> decision = RouteDecision(
...     "question_answering", standalone=False, related_turn_ids=(2,)
... )
>>> select_history(5, "relevant", 2, decision)
[2, 4, 5]

"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
import json
from pathlib import PureWindowsPath
import re
import unicodedata
from typing import Final, Literal, Protocol, TypeAlias

from kilin._citation_text import cited_numbers, remove_history_citations
from kilin.languages import MESSAGES
from kilin._model_completion import (
    extract_thinking,
    require_complete_reply,
    strip_thinking,
)
from kilin.chat import ASSISTANT_ROLE, SYSTEM_ROLE, USER_ROLE
from kilin.llm import GenerationResult
from kilin.defaults import (
    load_defaults_section,
    require_default_int,
    require_default_lowercase_words,
    require_default_pattern,
)
from kilin.project_type import (
    HISTORY_POLICY_NONE,
    HISTORY_POLICY_RECENT,
    RETRIEVAL_MODE_NONE,
    RETRIEVAL_MODE_REUSE,
    HistoryPolicy,
    Intent,
    ProjectType,
)
from kilin.source_eligibility import without_source_filenames
from kilin.tools._registry import (
    TOOL_GENERATE_PAPER_SUMMARY, TOOL_PROJECT_SUMMARY, registered_tools,
)
from kilin.tools._shared.report_selection import (
    qualified_references,
    report_intent_override,
)

__all__ = [
    "MACHINE_STATE_ANSWERING",
    "MAX_LISTED_TURNS",
    "MAX_RELATED_TURNS",
    "MachineState",
    "RouteDecision",
    "another_way_guidance",
    "extract_thinking",
    "history_messages",
    "refers_back",
    "route_question",
    "search_text",
    "select_history",
    "side_reply",
    "states_something",
    "strip_thinking",
    "summarize_answer",
    "takes_notes",
    "turn_representation",
]

_WORDS: Final = MESSAGES.routing

# The operational state that decides KíLín's execution flow. There is only
# this one.
MachineState: TypeAlias = Literal["answering"]
MACHINE_STATE_ANSWERING: Final[MachineState] = "answering"
# Import-time configuration is shared with the rest of KíLín core.
_ANSWERING_DEFAULTS = load_defaults_section("ANSWERING")

# The router may point at only a few earlier turns.
MAX_RELATED_TURNS: Final[int] = require_default_int(
    _ANSWERING_DEFAULTS, "MAX_RELATED_TURNS", "ANSWERING"
)
# The router lists the newest eligible turns in chronological order.
MAX_LISTED_TURNS: Final[int] = require_default_int(
    _ANSWERING_DEFAULTS, "MAX_LISTED_TURNS", "ANSWERING"
)
# Token budget for the router's one-line JSON decision.
_ROUTER_MAX_TOKENS: Final[int] = require_default_int(
    _ANSWERING_DEFAULTS, "ROUTER_MAX_TOKENS", "ANSWERING"
)
# Token budget for a judgement of one number.
_JUDGE_MAX_TOKENS: Final[int] = require_default_int(
    _ANSWERING_DEFAULTS, "JUDGE_MAX_TOKENS", "ANSWERING"
)
# How a model is asked what the user wants. These words and the questions that
# come with them were tried with five models (docs/answering_pipeline.md); a
# change needs new trials.
_JUDGE_SYSTEM: Final[str] = (
    "You help KíLín, which works with the files of a project. You never "
    "answer the user's message. You only judge what the user wants, and "
    "reply as briefly as you are told."
)
# Two of the numbers with which a model says what a message is.
_STATEMENT: Final[int] = 1
_SMALL_TALK: Final[int] = 4
# A longer message brings a text to work on and is no statement.
_STATEMENT_MAX_CHARACTERS: Final[int] = require_default_int(
    _ANSWERING_DEFAULTS, "STATEMENT_MAX_CHARACTERS", "ANSWERING"
)
_QUESTION_MARK: Final[re.Pattern[str]] = re.compile("[?\uff1f\u061f]")
# Token budget and answer length for the router's one-sentence summary.
_SUMMARY_MAX_TOKENS: Final[int] = require_default_int(
    _ANSWERING_DEFAULTS, "SUMMARY_MAX_TOKENS", "ANSWERING"
)
_SUMMARY_ANSWER_MAX_CHARACTERS: Final[int] = require_default_int(
    _ANSWERING_DEFAULTS, "SUMMARY_ANSWER_MAX_CHARACTERS", "ANSWERING"
)
# Maximum question and answer-summary characters in a turn representation.
_REPRESENTATION_MAX_CHARACTERS: Final[int] = require_default_int(
    _ANSWERING_DEFAULTS, "REPRESENTATION_MAX_CHARACTERS", "ANSWERING"
)
# Maximum source labels stored with a representation.
_REPRESENTATION_MAX_SOURCES: Final[int] = require_default_int(
    _ANSWERING_DEFAULTS, "REPRESENTATION_MAX_SOURCES", "ANSWERING"
)
# Short questions are treated as potentially dependent on earlier turns.
_SHORT_QUESTION_MAX_WORDS: Final[int] = require_default_int(
    _ANSWERING_DEFAULTS, "SHORT_QUESTION_MAX_WORDS", "ANSWERING"
)
# Reference-detection cues are compiled with case-insensitive matching.
_REFERS_BACK: Final[re.Pattern[str]] = require_default_pattern(
    _ANSWERING_DEFAULTS, "REFERS_BACK_PATTERN", "ANSWERING", flags=re.I
)
# Why a turn that the router names is not taken for a related one.
_NO_SIGN: Final[str] = "question neither points back nor shares a term"
# A tool that works on an earlier answer is not meant by a question that
# names a file and says nothing about earlier answers ("In Figure 1G of
# smith20.pdf, what does 79.7 represent?").
_NAMED_FILE: Final[re.Pattern[str]] = re.compile(
    r"\b[\w.-]+\.(?:pdf|md|txt|docx?|py|ipynb|m|json|js|html?|r)\b", re.I
)
# Common words are excluded from term matching but keep their configured
# vocabulary independent of Python source code.
_COMMON_WORDS: Final[frozenset[str]] = require_default_lowercase_words(
    _ANSWERING_DEFAULTS, "COMMON_WORDS", "ANSWERING"
)


class _Chat(Protocol):
    """The stateless generation interface used for side questions.

    Attributes
    ----------
    thinking: bool
        Configured thinking preference for inherited calls.
    temperature: float
        Configured sampling temperature for inherited calls.
    max_new_tokens: int | None
        User allowance; None selects the remaining model context.

    """

    thinking: bool
    temperature: float
    max_new_tokens: int | None

    def generate(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        max_new_tokens: int | None,
        thinking: bool | None,
        temperature: float | None,
        inherit_sampling: bool = True,
        sampling: Mapping[str, object] | None = None,
        token_callback: Callable[[str], None] | None = None,
        language_context: Sequence[str] = (),
    ) -> GenerationResult:
        """Generate from explicit messages without changing history.

        Parameters
        ----------
        messages: Sequence[Mapping[str, str]]
            The side call's own system and user messages.
        max_new_tokens: int | None
            Explicit allowance, or None for Auto.
        thinking: bool | None
            Thinking preference for this call; None inherits.
        temperature: float | None
            Sampling temperature for this call; None inherits.
        inherit_sampling: bool, optional
            Whether to inherit advanced user sampling overrides.
        sampling: Mapping[str, object] | None, optional
            Advanced settings for this call only. Defaults to None.
        token_callback: Callable[[str], None] | None, optional
            Optional text callback. Defaults to None.
        language_context: Sequence[str], optional
            Original user text for script permission. Defaults to ().

        Returns
        -------
        GenerationResult
            This call's immutable output and completion observations.

        """


@dataclass(frozen=True, slots=True)
class RouteDecision:
    """What the router decided for one question.

    Attributes
    ----------
    intent: str
        Intent ID from the project type.
    standalone: bool
        True when the question can be understood without earlier turns.
    related_turn_ids: tuple[int, ...]
        One-based numbers of earlier turns the question refers to, after
        the related-turn checks.
    raw: str
        The router's reply, for tracing.
    fallback: str | None
        Why fields were recovered or replaced, if any.
    shortcut: str | None
        The intent shortcut pattern that matched, when the router model
        was skipped.
    refers_back: bool
        True when the question's wording points back to earlier turns.
    dropped_turns: tuple[tuple[int, str], ...]
        Related turns the router named but the checks removed, each with
        the reason, for tracing.
    repeated_turn: int | None
        The earlier turn that asked the same question, which the router
        was told about.
    another_way: bool
        True when the user chose "Try another way" for a question asked
        twice in a row; the answer is then told that the last one missed
        (``another_way_guidance``).

    """

    intent: str
    standalone: bool
    related_turn_ids: tuple[int, ...] = ()
    raw: str = ""
    fallback: str | None = None
    shortcut: str | None = None
    refers_back: bool = False
    dropped_turns: tuple[tuple[int, str], ...] = ()
    repeated_turn: int | None = None
    another_way: bool = False

    @property
    def router_turn_ids(self) -> tuple[int, ...]:
        """All turns that the question can go on from, if the router is right.

        Returns
        -------
        tuple[int, ...]
            The related turns, and those that were only dropped because
            nothing in the words of the question shows a relation: "Who paid
            for the study?", or a question in another language.

        """

        return (*self.related_turn_ids, *(
            number for number, reason in self.dropped_turns
            if reason == _NO_SIGN))


def turn_representation(
    turn: object, number: int, *, summary: str | None = None
) -> dict[str, object]:
    """Summarize a turn compactly.

    Parameters
    ----------
    turn: object
        A conversation turn with ``question``, ``answer``, and ``evidence``.
    number: int
        One-based position of the turn in its conversation.
    summary: str | None, optional
        Model-written answer summary from ``summarize_answer``. Defaults to
        ``None``, which keeps the answer's first sentence.

    Returns
    -------
    dict[str, object]
        ``turn_id``, ``question``, ``sources`` (cited files and symbols),
        and ``summary`` (the given summary, or the answer's first
        sentence). A given summary that is too long for the router's prompt
        is also kept as a whole, as ``full_summary``.

    """

    clean = strip_thinking(getattr(turn, "answer", ""))
    given = remove_history_citations(summary).strip() if summary else ""
    first = given or _answer_sentences(clean)[0]

    # Only cited evidence is listed; an answer without citations lists all.
    cited = cited_numbers(clean)
    sources: list[str] = []
    for item in getattr(turn, "evidence", ()) or ():
        if cited and getattr(item, "citation", None) not in cited:
            continue
        # Evidence paths can originate on a different operating system.
        name = PureWindowsPath(str(getattr(item, "path", ""))).name
        symbol = getattr(item, "symbol", None)
        label = f"{name}:{symbol}" if symbol else name
        if label and label not in sources:
            sources.append(label)

    question = " ".join(str(getattr(turn, "question", "")).split())
    representation: dict[str, object] = {
        "turn_id": number,
        "question": question[:_REPRESENTATION_MAX_CHARACTERS],
        "sources": sources[:_REPRESENTATION_MAX_SOURCES],
        "summary": first[:_REPRESENTATION_MAX_CHARACTERS],
    }
    if len(given) > _REPRESENTATION_MAX_CHARACTERS:
        representation["full_summary"] = given
    return representation


def _answer_sentences(answer: str) -> list[str]:
    """Split an answer into its first sentence and the rest.

    Parameters
    ----------
    answer: str
        Answer text, possibly with thinking and citations.

    Returns
    -------
    list[str]
        The first sentence, then the remaining text when there is any;
        ``[""]`` for an empty answer. Thinking text and citation groups are
        removed and whitespace is collapsed.

    """

    text = " ".join(
        remove_history_citations(strip_thinking(answer)).split()
    )
    return re.split(r"(?<=[.!?])\s+", text, maxsplit=1)


def summarize_answer(chat: _Chat, question: str, answer: str) -> str | None:
    """Ask the router model for a one-sentence summary of an answer.

    The router lists each earlier turn by one line. An answer's first
    sentence is often a status line ("This project has 1 source file."),
    so a short model summary tells the router what the answer said.

    Parameters
    ----------
    chat: ChatSession
        Router model session; its conversation is restored afterwards.
    question: str
        The question the answer replies to.
    answer: str
        The saved answer, possibly with thinking and citations.

    Returns
    -------
    str | None
        One sentence with collapsed whitespace. None when the answer has
        only one sentence, or the call fails, is cut off, or gives an empty
        reply; the caller then keeps the answer's first sentence.

    """

    sentences = _answer_sentences(answer)
    if len(sentences) < 2:
        return None

    text = " ".join(sentences)[:_SUMMARY_ANSWER_MAX_CHARACTERS]
    system = (
        "You summarize answers for KíLín. You reply with one sentence "
        "only, in the language of the answer."
    )
    prompt = f"""Question: {question}

Answer:
{text}

In one sentence of at most 30 words, say what the answer states, keeping
its key names, numbers, and conclusion."""
    try:
        reply = side_reply(
            chat, system, prompt,
            max_new_tokens=_SUMMARY_MAX_TOKENS, require_complete=True,
        )
    except Exception:  # A summary failure must not stop saving a turn.
        return None
    return " ".join(reply.split()) or None


def _representation_line(representation: dict[str, object]) -> str:
    """Write a turn representation as one line of the router prompt.

    Parameters
    ----------
    representation: dict[str, object]
        Stored summary of a conversation turn.

    Returns
    -------
    str
        Single-line router prompt text for this conversation turn.

    """

    sources = ", ".join(representation.get("sources") or []) or "none"
    summary = remove_history_citations(
        str(representation.get("summary", ""))
    )
    return (
        f"Turn {representation['turn_id']}: Q: {representation['question']}"
        f" | Sources: {sources} | A: {summary}"
    )


def side_reply(
    chat: _Chat,
    system: str,
    prompt: str,
    *,
    max_new_tokens: int | None,
    token_callback: Callable[[str], None] | None = None,
    language_context: Sequence[str] = (),
    inherit_settings: bool = False,
    preserve_thinking: bool = False,
    require_complete: bool = False,
    thinking: bool | None = None,
    repetitive: bool = False,
) -> str:
    """Ask an independent side question without changing the conversation.

    Parameters
    ----------
    chat: ChatSession
        Model session whose settings and usage the side call uses. Its
        conversation history and configured settings are unchanged.
    system: str
        System instruction for the side question only. Surrounding whitespace
        is removed before generation.
    prompt: str
        The side question, with surrounding whitespace removed.
    max_new_tokens: int | None
        Optional cap for a nonthinking request. Inherited thinking requests
        always use the active session maximum, including their thinking.
        ``None`` inherits that maximum in either mode. Router calls retain
        their separate explicit limits.
    token_callback: Callable[[str], None] | None, optional
        Receives the reply as it is generated, for a side answer shown to
        the user. Defaults to ``None``.
    language_context: Sequence[str], optional
        Original user messages authorizing CJK output, oldest first. The
        generated side prompt cannot authorize scripts. Defaults to ``()``.
    inherit_settings: bool, optional
        Keep session thinking, temperature, and advanced sampling settings.
        Only nonthinking calls may use a smaller local cap; it never exceeds
        the user's maximum. Defaults to ``False``: the call is greedy and
        without thinking, as the router's are.
    preserve_thinking: bool, optional
        Return the complete model output, including thinking text, for a
        visible answer or for separate capture by the tool coordinator.
        Defaults to ``False``, which removes thinking text.
    require_complete: bool, optional
        Reject truncated, thinking-only or empty output before a tool
        consumes it. Defaults to ``False``, which returns what there is.
    thinking: bool | None, optional
        Temporary thinking override for an inherited tool request.
        ``None`` inherits unchanged. Only valid with ``inherit_settings``
        enabled; router calls cannot enable thinking through this option.
    repetitive: bool, optional
        Whether a right reply can repeat itself, such as a label for each of
        many items. It is then not stopped for that. Defaults to ``False``.

    Returns
    -------
    str
        The complete reply when ``preserve_thinking`` is true; otherwise
        the reply with thinking text removed.

    Raises
    ------
    ValueError
        If a prompt is empty, the cap is not a positive integer, an override
        is not a boolean, or a caller attempts to change router thinking
        without inheriting tool settings.
    IncompleteModelResponse
        If completion is required and the reply is truncated, unfinished
        or has no usable final content.

    Notes
    -----
    Router questions use greedy, nonthinking generation by default.
    Tool questions can inherit the answering session generation settings.

    """

    if max_new_tokens is not None and (
        type(max_new_tokens) is not int or max_new_tokens < 1
    ):
        raise ValueError("max_new_tokens must be a positive integer or None.")
    if thinking is not None:
        if type(thinking) is not bool or not inherit_settings:
            raise ValueError(
                "thinking requires a boolean and inherit_settings=True."
            )
    if not isinstance(system, str) or not system.strip():
        raise ValueError("Side-reply system prompt must be nonempty.")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Side-reply input prompt must be nonempty.")

    session_limit = chat.max_new_tokens
    token_limit = session_limit if max_new_tokens is None else max_new_tokens
    if inherit_settings:
        if chat.thinking if thinking is None else thinking:
            token_limit = session_limit
        elif session_limit is not None:
            token_limit = min(token_limit, session_limit)

    own = ({"sampling": {"detect_repetition_answer": False}} if repetitive
           else {})
    result = chat.generate(
        [
            {"role": SYSTEM_ROLE, "content": system.strip()},
            {"role": USER_ROLE, "content": prompt.strip()},
        ],
        thinking=thinking if inherit_settings else False,
        temperature=None if inherit_settings else 0.0,
        inherit_sampling=inherit_settings,
        max_new_tokens=token_limit,
        token_callback=token_callback,
        language_context=language_context,
        **own,
    )
    reply = result.text
    prompt_opens_thinking = result.prompt_opens_thinking
    if require_complete or result.finish_reason == "repetition":
        require_complete_reply(
            reply, result.finish_reason,
            prompt_opens_thinking=prompt_opens_thinking,
            repetition_phase=dict(result.repetition).get("phase"),
        )

    if preserve_thinking:
        return reply
    # Preserve the router's fallback contract for unfinished reasoning,
    # including when the model did not generate the opening delimiter.
    if (
        prompt_opens_thinking
        and "<think>" not in reply and "</think>" not in reply
    ):
        return ""
    return strip_thinking(reply)


def _router_prompt(
    project: ProjectType,
    representations: list[dict[str, object]],
    question: str,
    exclude: frozenset[str] = frozenset(),
    *,
    note: str = "",
) -> tuple[str, str]:
    """Build the router's system and user prompts.

    Parameters
    ----------
    project: ProjectType
        Current project type with its intents.
    representations: list[dict[str, object]]
        One representation per earlier turn; those marked ``skip`` (small
        talk) are left out, and only the last ``MAX_LISTED_TURNS`` are
        listed.
    question: str
        The new question.
    exclude: frozenset[str], optional
        Intent IDs left out of the list. Defaults to none.
    note: str, optional
        A sentence placed after the new question, such as that it repeats
        an earlier turn. Defaults to none.

    Returns
    -------
    tuple[str, str]
        System prompt and user prompt. When the type has an intent that
        reuses evidence and earlier turns are listed, the user prompt ends
        with a structural example for the reuse intent and last listed turn.

    Raises
    ------
    ValueError
        If no intent is left to choose from.

    """

    allowed = tuple(
        intent_id for intent_id in project.intents
        if intent_id not in exclude
    )
    if not allowed:
        raise ValueError("No available intents for routing.")
    intents = "\n".join(
        f"- {intent_id}: {intent.description}"
        for intent_id, intent in project.intents.items()
        if intent_id not in exclude
    )
    listed = [item for item in representations if not item.get("skip")]
    listed = listed[-MAX_LISTED_TURNS:]
    turns = (
        "\n".join(_representation_line(item) for item in listed)
        if listed
        else "none"
    )
    system = (
        "You route questions for KíLín, which answers from a "
        f"{project.display_name.lower()}: {project.description} You never "
        "answer questions. You reply with one line of JSON only."
    )
    asked = f"{question}\n{note}" if note else question
    example_intent = (
        project.default_intent
        if project.default_intent in allowed else allowed[0]
    )
    user = f"""Machine state: {MACHINE_STATE_ANSWERING}

Intents:
{intents}

Earlier turns:
{turns}

New question: {asked}

Return one line of JSON with:
"intent": one intent ID from the list; when unsure whether a message is
small talk, choose another intent,
"standalone": true if the question is understandable without earlier turns;
a question that names its own topic is standalone even after other turns. A
request about the form of the last answer ("shorter", "in two sentences",
"as a list", "in simpler words") is not standalone: it refers to the last
turn.
Only when standalone is false, also add:
"related_turns": numbers of the earlier turns it refers to.

Example: {{"intent": "{example_intent}", "standalone": true}}"""
    reuse = next(
        (
            intent_id
            for intent_id, intent in project.intents.items()
            if intent.retrieval_mode == RETRIEVAL_MODE_REUSE
            and intent_id not in exclude
        ),
        None,
    )
    if reuse and listed:
        last = listed[-1].get("turn_id", len(listed))
        user += f"""
Example for intent "{reuse}" referring to turn {last}: {{"intent": \
"{reuse}", "standalone": false, "related_turns": [{last}]}}"""
    return system, user


def _parse_route(
    raw: str, project: ProjectType, turn_count: int
) -> tuple[RouteDecision, bool]:
    """Validate the intent independently of the router's history fields.

    Parameters
    ----------
    raw: str
        The router's reply; the first ``{...}`` in it is read as JSON.
    project: ProjectType
        Current project type with its intents.
    turn_count: int
        Number of earlier turns, which bounds the related turn numbers.

    Returns
    -------
    tuple[RouteDecision, bool]
        The decision and whether the router named a known intent, rather
        than defaulting to one. A missing or invalid ``standalone`` is true
        only for a first question. A comma-separated string of unsigned
        integers is normalized to a list; other non-list history values
        are discarded. Related IDs outside the conversation are dropped,
        and at most the newest ``MAX_RELATED_TURNS`` are kept. ``fallback``
        records repairs without implying that the intent was invalid.
        Eligibility and relevance are checked by the callers.

    """

    default = RouteDecision(
        intent=project.default_intent,
        standalone=turn_count == 0,
        raw=raw,
    )
    match = re.search(r"\{.*\}", raw, flags=re.S)
    try:
        value = json.loads(match.group(0)) if match else None
    except ValueError:
        value = None
    if not isinstance(value, dict):
        return replace(default, fallback="reply was not JSON"), False

    issues: list[str] = []
    intent = value.get("intent")
    valid_intent = isinstance(intent, str) and intent in project.intents
    if not isinstance(intent, str):
        issues.append("intent was not a string")
        intent = project.default_intent
    elif not valid_intent:
        issues.append(f"unknown intent {intent!r}")
        intent = project.default_intent
    standalone = value.get("standalone")
    if not isinstance(standalone, bool):
        if "standalone" in value:
            issues.append("standalone was not a boolean")
        standalone = turn_count == 0

    related_values = value.get("related_turns", [])
    if related_values is None:
        related_values = []
    if isinstance(related_values, str) and re.fullmatch(
        r"[0-9]+(?:\s*,\s*[0-9]+)*", related_values.strip()
    ):
        # Repair the structural encoding only. Never extract numbers
        # from arbitrary prose or infer ranges or missing IDs.
        # Discard numbers with more significant digits than the largest
        # possible turn ID before converting them to integers.
        digits = len(str(turn_count))
        numbers = [
            item.strip().lstrip("0") or "0"
            for item in related_values.split(",")
        ]
        related_values = [
            int(number) for number in numbers if len(number) <= digits
        ]
        issues.append("related_turns string normalized to a list")
    if not isinstance(related_values, list):
        issues.append("related_turns was not a list")
        related_values = []

    related: list[int] = []
    for item in related_values:
        if type(item) is int and 1 <= item <= turn_count:
            if item not in related:
                related.append(item)

    return RouteDecision(
        intent=intent,
        standalone=standalone and not related,
        related_turn_ids=tuple(sorted(related)[-MAX_RELATED_TURNS:]),
        raw=raw,
        fallback="; ".join(issues) if issues else None,
    ), valid_intent


def route_question(
    chat: _Chat,
    project: ProjectType,
    turns: list[object],
    question: str,
    *,
    excluded_turn_ids: frozenset[int] = frozenset(),
    choose: Callable[[str, tuple[str, ...]], int | None] | None = None,
    judge: _Chat | None = None,
    statement: Intent | None = None,
) -> RouteDecision:
    """Classify a question with the router model.

    Parameters
    ----------
    chat: ChatSession
        Router model session; its conversation is restored afterwards.
    project: ProjectType
        Current project type with its intents.
    turns: list[object]
        Earlier conversation turns.
    question: str
        The new question.
    excluded_turn_ids: frozenset[int], optional
        Saved one-based turn numbers excluded from routing. Their stored
        representations are not read or shown to the router; the other
        turns keep their numbers. Defaults to empty.
    choose: Callable[[str, tuple[str, ...]], int | None] | None, optional
        ``choose(question, options)`` asks the user to pick one option and
        returns its index. Used only for a question asked twice in a row.
        Defaults to ``None``: nobody can be asked, so the router decides.
    judge: ChatSession | None, optional
        Model session that checks two choices of the router: small talk, and
        a tool that wants a second opinion. Its conversation is restored
        afterwards. Defaults to ``None``: the router's choice stands.
    statement: Intent | None, optional
        Intent for a message that only tells something (``kilin.statements``).
        If ``judge`` finds that this is so, the router is not asked. Defaults
        to ``None``: ``judge`` is not asked.

    Returns
    -------
    RouteDecision
        Validated decision. Invalid intent selections fall back to the
        project type's default intent when allowed, otherwise to an
        eligible ordinary alternative. Malformed history fields alone do
        not invalidate an eligible intent.

    Raises
    ------
    ValueError
        No intent is available for the current history, or routing needs a
        fallback but no suitable ordinary alternative exists.

    Notes
    -----
    A question with the same normalized wording as an earlier question is
    marked as repeating it (``_repeated_turn``); the router prompt names
    that turn and its intent. Only
    the user knows why they asked the last question again, so with
    ``choose`` they pick: the same way again (the last turn's saved route,
    so a repeated inventory stays consistent) or another way (the router
    without the last intent). Without a callback, the router decides.

    The router's related turns are checked: a turn is kept only when the
    question points back (``refers_back``) or shares a distinctive term
    with the turn's question, sources, or summary. Turns whose intent
    neither reads history nor retrieves (small talk) are not listed to the
    router and are never related. With no non-skipped earlier turn,
    intents with ``reuse`` retrieval or an unconditional ``follows_up``
    tool are unavailable to every routing path. Conditional follow-up
    tools can still act on a new question. A matching cue for an eligible
    intent replaces the router's choice ("give me an overview of the Smith
    paper"). Otherwise, when the router chooses an unavailable intent or
    the wording rules out its choice, the router is asked once more
    without the excluded intents, with an allowed ordinary fallback when
    that fails. An intent with ``requires`` patterns needs one
    of them to match, and a tool that works on an earlier answer
    (``follows_up``) is not meant when the question names a file and says
    nothing of earlier answers ("In Figure 1G of smith20.pdf, what does
    79.7 represent?"). Small talk is not meant when ``judge`` finds that
    the message is something else. An intent with ``needs_text`` patterns
    gives way to the default intent, without another model call, when a
    matching request has no text to work on (``_without_text``). So does an
    intent whose tool wants a second opinion (``second_opinion``), when
    ``judge`` finds that an ordinary answer fits better; a choice of the
    user or of a cue is not judged.

    """

    representations = [
        (
            {"turn_id": index, "skip": True}
            if index in excluded_turn_ids
            else {
                **_stored_representation(turn, index),
                "skip": _ignores_conversation(turn),
            }
        )
        for index, turn in enumerate(turns, 1)
    ]
    # History prerequisites are independent of wording and must apply
    # even to shortcuts and saved routes that bypass model classification.
    unavailable = _history_exclusions(project, representations)

    # "OK" is small talk, but not if KíLín has just asked something.
    if (_WORDS.REPLY.fullmatch(question.strip())
            and _ends_with_question(turns, representations)):
        before = turns[-1].parameters.get("intent")
        intent = project.intents.get(before) if isinstance(
            before, str) else None
        if intent is None or intent.tool is not None:
            before = project.default_intent
        return RouteDecision(
            before, standalone=False,
            related_turn_ids=(len(turns),), refers_back=True,
        )

    # Obvious messages such as greetings skip the router model.
    message = _shortcut_text(question)
    for intent_id, intent in project.intents.items():
        if intent_id in unavailable:
            continue
        for pattern in intent.shortcuts:
            if pattern.fullmatch(message):
                return RouteDecision(
                    intent=intent_id,
                    standalone=True,
                    shortcut=pattern.pattern,
                )

    # A question asked again is not routed by rule: the router reads that
    # it repeats an earlier turn, with that turn's intent, and decides.
    repeated = _repeated_turn(turns, question, excluded_turn_ids)
    if repeated == len(turns) and choose is not None:
        chosen = _repeat_choice(
            chat, project, representations, question, turns, choose,
            unavailable, judge, statement,
        )
        if chosen is not None:
            return chosen
    pointing = refers_back(question)
    cued = _cued_intent(project, question, frozenset(unavailable))
    kind: int | None = None
    if (statement is not None and cued is None and judge is not None
            and _may_be_statement(project, question)):
        kind = _kind_of_message(judge, project, question)
    if kind == _STATEMENT:
        # It is about what was said last, whatever the wording.
        last = next((item["turn_id"] for item in reversed(representations)
                     if not item["skip"]), None)
        return RouteDecision(
            statement.intent_id, standalone=last is None,
            related_turn_ids=() if last is None else (last,),
            refers_back=pointing,
        )
    system, prompt = _router_prompt(
        project, representations, question, frozenset(unavailable),
        note=_repeat_note(turns, repeated) if repeated else "",
    )

    try:
        raw = side_reply(
            chat, system, prompt, max_new_tokens=_ROUTER_MAX_TOKENS
        )
    except Exception as error:  # A routing failure must not stop answers.
        explicit = (
            report_intent_override(project, question, ())
            if qualified_references(question) else None
        )
        fallback_intent = (
            explicit if explicit is not None and explicit not in unavailable
            else project.default_intent
        )
        if fallback_intent in unavailable:
            fallback_intent = _alternative_intent(
                project, question, unavailable
            )
        return RouteDecision(
            intent=fallback_intent,
            standalone=not any(
                not item["skip"] for item in representations
            ),
            fallback=f"router failed: {error}",
            refers_back=pointing,
            repeated_turn=repeated,
        )
    decision, _ = _parse_route(raw, project, len(turns))

    # Keep a related turn only when the question gives a sign of it.
    terms = _content_terms(question)
    kept: list[int] = []
    dropped: list[tuple[int, str]] = []
    for number in decision.related_turn_ids:
        item = representations[number - 1]
        if item["skip"]:
            dropped.append((number, "turn ignores the conversation"))
        elif pointing or terms & _content_terms(_representation_text(item)):
            kept.append(number)
        else:
            dropped.append((number, _NO_SIGN))
    standalone = decision.standalone or (bool(dropped) and not kept)

    selected = decision.intent
    reasons = [decision.fallback] if decision.fallback else []
    if cued is not None and cued != selected:
        # Clear wording decides the intent; the router judged the history.
        reasons.append(
            f"intent {cued} set by the question's wording (router chose "
            f"{selected})"
        )
        selected = cued
    elif cued is None:
        excluded = {**_unmeant_intents(project, question), **unavailable}
        if selected not in excluded:
            excluded |= _no_small_talk(
                judge, project, selected, question, kind)
        if selected in excluded:
            # Retry once without the unavailable or unmeant intents;
            # an invalid retry must not restore an excluded default.
            retry = _reroute(
                chat, project, representations, question, len(turns),
                excluded,
            ).intent
            reasons.append(
                f"intent {selected} replaced by {retry}: {excluded[selected]}"
            )
            selected = retry
    default = project.default_intent
    if (
        selected != default
        and default not in unavailable
        and default not in _unmeant_intents(project, question)
    ):
        intent, reason = project.intents[selected], None
        if _without_text(project, intent, question, turns, representations):
            reason = "the request has no text to work on"
        elif (cued is None and judge is not None
                and _ordinary_fits(judge, project, intent, question)):
            reason = "an ordinary answer fits the message better"
        if reason is not None:
            reasons.append(
                f"intent {selected} replaced by {default}: {reason}"
            )
            selected = default
    intent = project.intents[selected]
    if (
        not kept
        and (
            intent.retrieval_mode == RETRIEVAL_MODE_REUSE
            or (
                intent.tool is not None
                and _tool_follows_up(intent.tool.name, question)
            )
        )
    ):
        # An intent that reuses earlier evidence, or a tool that works on
        # an earlier answer, always refers to a turn: without one named,
        # it is the last turn that is not small talk.
        last = next(
            (
                item["turn_id"]
                for item in reversed(representations)
                if not item["skip"]
            ),
            None,
        )
        if last is not None:
            kept, standalone = [last], False

    return RouteDecision(
        intent=selected,
        # Only when every named turn was dropped does the check overrule the
        # router's standalone judgement.
        standalone=standalone,
        related_turn_ids=tuple(kept),
        raw=decision.raw,
        fallback="; ".join(reasons) or None,
        refers_back=pointing,
        dropped_turns=tuple(dropped),
        repeated_turn=repeated,
    )


def _repeat_key(question: str) -> str:
    """Normalize surface wording without changing question semantics.

    Case, Unicode compatibility forms, surrounding whitespace and
    punctuation do not decide equivalence. Word order, negation, numbers,
    plural forms and repeated words remain significant: fuzzy similarity
    is not safe grounds for asking the user to reroute a supposed repeat.

    Parameters
    ----------
    question: str
        Question to normalize.

    Returns
    -------
    str
        Whitespace-separated normalized words.

    """

    text = unicodedata.normalize("NFKC", question).casefold()
    return " ".join(re.findall(r"\w+", text))


def _repeated_turn(
    turns: list[object],
    question: str,
    excluded_turn_ids: frozenset[int],
) -> int | None:
    """Find the newest turn with the same normalized question wording.

    A context-dependent question can only repeat the immediately prior
    question; its pronouns may refer to different entities later. Excluded
    turns, including disliked answers, are never used as repeat candidates.

    Parameters
    ----------
    turns: list[object]
        Earlier conversation turns.
    question: str
        Current question.
    excluded_turn_ids: frozenset[int]
        Saved one-based turn numbers to ignore.

    Returns
    -------
    int | None
        Matching one-based turn number, or ``None``.

    """

    key = _repeat_key(question)
    if not key:
        return None
    pointing = refers_back(question)
    for number in range(len(turns), 0, -1):
        if number in excluded_turn_ids:
            continue
        earlier = str(getattr(turns[number - 1], "question", ""))
        if _repeat_key(earlier) != key:
            continue
        if number == len(turns) or not (pointing or refers_back(earlier)):
            return number
        return None
    return None


def _repeat_note(turns: list[object], number: int) -> str:
    """Tell the router that the new question repeats an earlier one.

    Parameters
    ----------
    turns: list[object]
        Earlier conversation turns.
    number: int
        The repeated turn, from ``_repeated_turn``.

    Returns
    -------
    str
        One sentence for the router prompt, naming the earlier turn and its
        intent, so the same question tends to take the same route. Only the
        user can say that the last answer missed ("Try another way" in
        ``_repeat_choice``); the note never suggests another intent.

    """

    parameters = getattr(turns[number - 1], "parameters", None)
    intent = (
        parameters.get("intent") if isinstance(parameters, dict) else None
    )
    note = f"The new question repeats turn {number}"
    if isinstance(intent, str):
        return f"{note}, which was answered as {intent}."
    return f"{note}."


def _repeat_choice(
    chat: _Chat,
    project: ProjectType,
    representations: list[dict[str, object]],
    question: str,
    turns: list[object],
    choose: Callable[[str, tuple[str, ...]], int | None],
    unavailable: Mapping[str, str],
    judge: _Chat | None = None,
    statement: Intent | None = None,
) -> RouteDecision | None:
    """Ask the user how to answer a question asked twice in a row.

    The same words right after an answer can mean "do it again" (a source
    inventory after adding files) or "that was not what I meant". Only
    the user knows, so they choose.

    Parameters
    ----------
    chat: ChatSession
        Router model session, for another way.
    project: ProjectType
        Current project type with its intents.
    representations: list[dict[str, object]]
        One representation per earlier turn.
    question: str
        The new question.
    turns: list[object]
        Earlier conversation turns; the last one asked the same question.
    choose: Callable[[str, tuple[str, ...]], int | None]
        Asks the user to pick one option.
    unavailable: Mapping[str, str]
        Intents whose history prerequisites are not met.
    judge: ChatSession | None, optional
        Model session that checks small talk as another way. Defaults to
        ``None``: the router's choice stands.
    statement: Intent | None, optional
        Intent for a message that only tells something, if the same way can
        be a note. Defaults to ``None``.

    Returns
    -------
    RouteDecision | None
        The last turn's saved route for "Same way again", or the router's
        choice for "Try another way", without the last intent and without
        intents that reuse earlier passages (``reuse`` retrieval). None when
        the user cancels or the last turn's saved route is unusable or
        unavailable; the router then decides.

    """

    number = len(turns)
    parameters = getattr(turns[-1], "parameters", None)
    if not isinstance(parameters, dict):
        return None
    intent = parameters.get("intent")
    standalone = parameters.get("standalone")
    related = parameters.get("related_turn_ids")
    if (
        not isinstance(intent, str)
        or intent not in project.intents
        and (statement is None or intent != statement.intent_id)
        or intent in unavailable
        or type(standalone) is not bool
        or not isinstance(related, list)
        or not all(type(item) is int and 0 < item < number for item in related)
    ):
        return None

    label = intent.replace("_", " ").capitalize()
    index = choose(
        "You asked this right after the last answer. How should I answer?",
        (f"Same way again ({label})", "Try another way"),
    )
    if index == 0:
        return RouteDecision(
            intent=intent,
            standalone=standalone,
            related_turn_ids=tuple(related),
            fallback="the user chose the same way again",
            repeated_turn=number,
        )
    if index != 1:
        return None

    # Never include the prior route or a reuse-only route among choices.
    excluded = {
        other: "it reuses the passages of the last answer"
        for other, setting in project.intents.items()
        if setting.retrieval_mode == RETRIEVAL_MODE_REUSE
    }
    excluded[intent] = "the user asked for another way"
    excluded.update(unavailable)
    retry = _reroute(
        chat, project, representations, question, number, excluded
    )
    small_talk = _no_small_talk(judge, project, retry.intent, question)
    if small_talk:
        retry = _reroute(
            chat, project, representations, question, number,
            {**excluded, **small_talk},
        )
    # Preserve the new router's history judgment, but apply the same
    # relevance checks used by ordinary routing to its related IDs.
    terms = _content_terms(question)
    pointing = refers_back(question)
    kept = tuple(
        turn_id for turn_id in retry.related_turn_ids
        if not representations[turn_id - 1].get("skip")
        and (
            pointing or terms & _content_terms(
                _representation_text(representations[turn_id - 1])
            )
        )
    )
    return RouteDecision(
        intent=retry.intent,
        standalone=retry.standalone or not kept,
        related_turn_ids=kept,
        raw=retry.raw,
        fallback=(
            f"the user chose another way than {intent}"
            + (f"; {retry.fallback}" if retry.fallback else "")
        ),
        refers_back=pointing,
        repeated_turn=number,
        another_way=True,
    )


def another_way_guidance(number: int) -> str:
    """Tell the answer that the user wants another way than turn ``number``.

    Used only after the user chose "Try another way" for a question asked
    twice in a row: without it, the model sees the same question and its
    earlier answer, and writes that answer again.

    Parameters
    ----------
    number: int
        The turn the user asked again right after.

    Returns
    -------
    str
        Answer guidance asking for a different approach, while keeping
        what was correct.

    """

    return (
        f"The user asked this again right after turn {number} and chose "
        "another way: that answer did not give them what they wanted. If "
        "it was correct, keep it and say so briefly, then add what it "
        "missed; otherwise take a different approach, such as more "
        "specific details from other parts of the documents or a "
        "different structure. Do not repeat that answer."
    )


def _history_exclusions(
    project: ProjectType, representations: list[dict[str, object]],
) -> dict[str, str]:
    """Exclude intents that require a missing eligible earlier turn.

    Parameters
    ----------
    project: ProjectType
        Current project type with its intents.
    representations: list[dict[str, object]]
        Earlier turns, with small talk and rejected turns marked ``skip``.

    Returns
    -------
    dict[str, str]
        Unavailable intent IDs and their exclusion reasons. Empty when
        at least one earlier turn can be used.

    Notes
    -----
    Only unconditional follow-up tools require history for every request.
    A conditional ``follows_up_when`` tool may operate on a new source
    without an earlier turn. Individual tools still validate the actual
    evidence or results they need.

    """

    if any(not item["skip"] for item in representations):
        return {}
    tools = registered_tools()
    return {
        key: "there is no eligible earlier turn"
        for key, intent in project.intents.items()
        if intent.retrieval_mode == RETRIEVAL_MODE_REUSE
        or (intent.tool is not None and tools[intent.tool.name].follows_up)
    }


def _ends_with_question(
    turns: list[object], representations: list[dict[str, object]],
) -> bool:
    """Tell whether the last answer ends with a question.

    Parameters
    ----------
    turns: list[object]
        Earlier conversation turns.
    representations: list[dict[str, object]]
        One representation per earlier turn, with turns that are not used
        marked ``skip``.

    Returns
    -------
    bool
        False also for an item of a list, if the answer was cut off, and for
        small talk ("How can I help you?") and an answer that is not used.

    """

    if (not turns or representations[-1]["skip"]
            or not isinstance(turns[-1].parameters, dict)):
        return False
    answer = _history_answer(turns[-1])
    if answer is None:
        return False
    last = re.sub(r"[\s*_\"'\u201d\u2019)]+$", "", answer).split("\n")[-1]
    return bool(_QUESTION_MARK.match(last[-1:])) and not re.match(
        r"\s*(?:[-*>|#\u2022]|\d+[.)])\s", last)


def _shortcut_text(question: str) -> str:
    """Prepare a message for the shortcuts of the intents.

    Parameters
    ----------
    question: str
        Message of the user.

    Returns
    -------
    str
        The message without the signs at its end.

    """

    return re.sub(r"[\s!?.,]+$", "", question.strip())


def _has_shortcut(intent: Intent, message: str) -> bool:
    """Tell whether a shortcut of an intent recognizes a message.

    Parameters
    ----------
    intent: Intent
        An intent of a project type.
    message: str
        Message of the user.

    Returns
    -------
    bool
        True if a shortcut matches all of it but the signs at its end.

    """

    text = _shortcut_text(message)
    return any(pattern.fullmatch(text) for pattern in intent.shortcuts)


def _recognized_by_intent(project: ProjectType, question: str) -> bool:
    """Tell whether a project type recognizes a message by its wording.

    Parameters
    ----------
    project: ProjectType
        Current project type with its intents.
    question: str
        Message of the user.

    Returns
    -------
    bool
        True if it matches a shortcut or a cue of an intent.

    """

    return any(
        _has_shortcut(intent, question)
        or any(pattern.search(question) for pattern in intent.cues)
        for intent in project.intents.values()
    )


def _cued_intent(
    project: ProjectType,
    question: str,
    exclude: frozenset[str] = frozenset(),
) -> str | None:
    """Prefer eligible report references, otherwise the first matching cue.

    Parameters
    ----------
    project: ProjectType
        Current project type with its intents.
    question: str
        The new question.
    exclude: frozenset[str], optional
        Intent IDs whose history prerequisites are not met. Defaults to
        none when only checking the wording rules.

    Returns
    -------
    str | None
        The eligible intent ID, in the project type's order; None without
        an eligible match.

    """

    matched = tuple(
        intent_id for intent_id, intent in project.intents.items()
        if intent_id not in exclude
        and any(pattern.search(question) for pattern in intent.cues)
    )
    explicit = report_intent_override(project, question, matched)
    if explicit is not None and explicit not in exclude:
        return explicit
    return matched[0] if matched else None


def _unmeant_intents(project: ProjectType, question: str) -> dict[str, str]:
    """Return the intents a question's wording rules out, with the reason.

    Parameters
    ----------
    project: ProjectType
        Current project type with its intents.
    question: str
        The new question.

    Returns
    -------
    dict[str, str]
        Intent ID to reason. An intent with ``requires`` patterns is ruled
        out when the question matches none of them. A tool that works on an
        earlier answer (``follows_up``) is ruled out when the question
        names a file and says nothing of earlier answers.

    """

    new_about_file = bool(
        _NAMED_FILE.search(question)
        and not _WORDS.EARLIER_ANSWER.search(question)
    )
    excluded: dict[str, str] = {}
    report_wording = without_source_filenames(question)
    for intent_id, intent in project.intents.items():
        wording = (
            report_wording
            if intent.tool is not None and intent.tool.name in (
                TOOL_GENERATE_PAPER_SUMMARY, TOOL_PROJECT_SUMMARY,
            ) else question
        )
        if intent.requires and not any(
            pattern.search(wording) for pattern in intent.requires
        ):
            excluded[intent_id] = "the question lacks its required words"
        elif (
            new_about_file
            and intent.tool is not None
            and registered_tools()[intent.tool.name].follows_up
        ):
            excluded[intent_id] = (
                "the question names a file and no earlier answer"
            )
    return excluded


def _without_text(
    project: ProjectType,
    intent: Intent,
    question: str,
    turns: list[object],
    representations: list[dict[str, object]],
) -> bool:
    """Tell whether a request asks an intent to work on a missing text.

    Parameters
    ----------
    project: ProjectType
        Current project type with its default intent.
    intent: Intent
        Selected intent. Its ``needs_text`` patterns name the texts it works
        on and the requests for one; without them the answer is False.
    question: str
        The new question.
    turns: list[object]
        Earlier conversation turns.
    representations: list[dict[str, object]]
        One representation per earlier turn, with turns that are not used
        marked ``skip``.

    Returns
    -------
    bool
        True when a matching request has no text: neither does the message
        bring one, nor does it point back to an earlier turn, nor is an
        earlier text about the part that it names ("the introduction").

    Notes
    -----
    An earlier turn has a text when its message brought one, or when this
    intent or the default intent answered it. A new text ("three titles")
    has no name to look for, so only a request that points back can mean an
    earlier one. In doubt a text is assumed, and the choice stands: "this
    abstract" without one is a text that the user forgot to paste.

    """

    matches = [
        match for pattern in intent.needs_text
        for match in pattern.finditer(question)
    ]
    if (
        not matches
        or not _WORDS.REQUEST.search(question)
        or _WORDS.OWN_TEXT.search(question)
    ):
        return False
    usable = [
        (turn, item) for turn, item in zip(turns, representations)
        if not item["skip"]
    ]
    if usable and (
        refers_back(question) or _WORDS.TEXT_IN_HAND.search(question)
    ):
        return False
    named: set[str] = set()
    for match in matches:
        if _WORDS.THIS.search(question[:match.start()]):
            return False
        before = _WORDS.DEFINITE.search(question[:match.start()])
        if before is not None:
            named |= _content_terms(before[1] + match[0])
    writes = {intent.intent_id, project.default_intent}
    return not any(
        named & _content_terms(_representation_text(item))
        for turn, item in usable
        if _WORDS.OWN_TEXT.search(str(getattr(turn, "question", "")))
        or (getattr(turn, "parameters", None) or {}).get("intent") in writes
    )


def _judged(judge: _Chat, prompt: str) -> int | None:
    """Ask a model to judge a message by choosing a number.

    Parameters
    ----------
    judge: ChatSession
        Model session that is asked; its conversation is restored.
    prompt: str
        The message with the numbered choices.

    Returns
    -------
    int | None
        The number in its reply. None for a reply without a number and for
        a call that fails, because a judgement must not stop the answer.

    """

    try:
        reply = side_reply(
            judge, _JUDGE_SYSTEM, prompt, max_new_tokens=_JUDGE_MAX_TOKENS
        )
    except Exception:
        return None
    number = re.search(r"\b\d\b", reply)
    return int(number[0]) if number else None


def _ordinary_fits(
    judge: _Chat, project: ProjectType, intent: Intent, question: str
) -> bool:
    """Ask a model whether a message wants an answer instead of a report.

    Parameters
    ----------
    judge: ChatSession
        Model session that is asked; its conversation is restored.
    project: ProjectType
        Current project type. Its own descriptions of the two intents tell
        the model what each way gives.
    intent: Intent
        Intent that the router chose.
    question: str
        The new question.

    Returns
    -------
    bool
        True if the default intent fits better. False for any other reply,
        for a call that fails, and for an intent whose tool wants no second
        opinion: the router's choice then stands.

    Notes
    -----
    The model does not see the earlier turns, so its reply does not change
    with what was said before.

    """

    if (
        intent.tool is None
        or not registered_tools()[intent.tool.name].second_opinion
    ):
        return False
    ordinary = project.intents[project.default_intent]
    prompt = f"""Two ways to reply:
1: {intent.description}
2: {ordinary.description}

Message of the user: "{question}"

Which way fits the message? Reply 1 or 2."""
    return _judged(judge, prompt) == 2


def takes_notes(project: ProjectType) -> bool:
    """Tell whether KíLín takes note of what the user only tells.

    Parameters
    ----------
    project: ProjectType
        Current project type.

    Returns
    -------
    bool
        False if the default intent uses no documents, as in creative
        brainstorming: its answer takes up what the user tells.

    """

    default = project.intents[project.default_intent]
    return (default.tool is not None
            or default.retrieval_mode != RETRIEVAL_MODE_NONE)


def _may_be_statement(project: ProjectType, message: str) -> bool:
    """Tell whether a model should judge if a message only tells something.

    Parameters
    ----------
    project: ProjectType
        Current project type.
    message: str
        The new message.

    Returns
    -------
    bool
        False for a message with a question mark, for a long one, for a mere
        "Yes.", and in a project type without notes.

    """

    return takes_notes(project) and not (
        _QUESTION_MARK.search(message)
        or len(message) > _STATEMENT_MAX_CHARACTERS
        or _WORDS.REPLY.fullmatch(message.strip())
    )


def _kind_of_message(
    judge: _Chat, project: ProjectType, message: str
) -> int | None:
    """Ask a model what a message is.

    Parameters
    ----------
    judge: ChatSession
        Model session that is asked; its conversation is restored.
    project: ProjectType
        Current project type. Its description tells what the user works on.
    message: str
        The new message.

    Returns
    -------
    int | None
        ``_STATEMENT`` for "We take the night train.", ``_SMALL_TALK`` for a
        greeting or thanks, and another number for a request or a text to
        work on. None if in doubt.

    """

    prompt = f"""The user works in this kind of project: {project.description}

Message of the user: "{message}"

What is this message?
1: the user tells a fact, a decision or a change of plan
2: the user asks or wants something
3: a piece of text that the user wants to have edited or checked
4: a greeting, thanks or small talk

Reply with one number."""
    return _judged(judge, prompt)


def _no_small_talk(
    judge: _Chat | None, project: ProjectType, selected: str, message: str,
    kind: int | None = None,
) -> dict[str, str]:
    """Rule out small talk if a model finds that a message is none.

    An intent is for small talk if its answer uses neither the chat nor the
    documents. A question that gets such an intent is answered with "How can
    I help you?".

    Parameters
    ----------
    judge: ChatSession | None
        Model session that is asked, if there is one; its conversation is
        restored.
    project: ProjectType
        Current project type with its intents.
    selected: str
        Intent that the router chose.
    message: str
        The new message.
    kind: int | None, optional
        What the message is, if the model has already told. Defaults to
        ``None``.

    Returns
    -------
    dict[str, str]
        The intents for small talk with the reason against them. Empty if the
        choice stands: for another intent, for small talk, if in doubt, and
        if nothing else is sure to answer, because the default intent is for
        small talk itself or has a tool.

    """

    intents = {
        intent_id: "the message is no small talk"
        for intent_id, intent in project.intents.items()
        if intent.tool is None
        and intent.history_policy == HISTORY_POLICY_NONE
        and intent.retrieval_mode == RETRIEVAL_MODE_NONE
    }
    default = project.default_intent
    if (judge is None or selected not in intents or default in intents
            or project.intents[default].tool is not None):
        return {}
    kind = kind or _kind_of_message(judge, project, message)
    return {} if kind in (None, _SMALL_TALK) else intents


def _alternative_intent(
    project: ProjectType, question: str, excluded: Mapping[str, str],
) -> str:
    """Select an ordinary fallback without reinstating excluded intents.

    Parameters
    ----------
    project: ProjectType
        Available intents and configured default.
    question: str
        Current question, used to check wording constraints.
    excluded: Mapping[str, str]
        Intent IDs that must not be selected.

    Returns
    -------
    str
        The first suitable ordinary, non-reuse intent, preferring the
        configured default.

    Raises
    ------
    ValueError
        No suitable ordinary fallback exists.

    """

    excluded_by_words = _unmeant_intents(project, question)
    fallback = next(
        (
            key for key in (project.default_intent, *project.intents)
            if key not in excluded and key not in excluded_by_words
            and project.intents[key].tool is None
            and project.intents[key].retrieval_mode != RETRIEVAL_MODE_REUSE
        ),
        None,
    )
    if fallback is None:
        raise ValueError("No suitable alternative intent is available.")
    return fallback


def _reroute(
    chat: _Chat,
    project: ProjectType,
    representations: list[dict[str, object]],
    question: str,
    turn_count: int,
    excluded: Mapping[str, str],
) -> RouteDecision:
    """Ask the router again and return an allowed, complete decision.

    An excluded default must never be silently reinstated when the model
    fails or ignores the allowed intent list. A deterministic fallback
    prefers the configured default when allowed, otherwise a non-tool,
    non-reuse intent not contradicted by the wording. If there is no
    suitable fallback and the model cannot select an allowed intent, the
    request fails explicitly.

    Parameters
    ----------
    chat: ChatSession
        Router model session.
    project: ProjectType
        Available intents and default.
    representations: list[dict[str, object]]
        Earlier-turn representations.
    question: str
        Current question.
    turn_count: int
        Number of earlier turns.
    excluded: Mapping[str, str]
        Intents excluded from the new selection.

    Returns
    -------
    RouteDecision
        Checked intent and standalone/related-turn context.

    Raises
    ------
    ValueError
        No suitable alternative intent exists.

    """

    if not any(key not in excluded for key in project.intents):
        raise ValueError("No alternative intent is available.")
    system, prompt = _router_prompt(
        project, representations, question, frozenset(excluded)
    )
    try:
        raw = side_reply(
            chat, system, prompt, max_new_tokens=_ROUTER_MAX_TOKENS
        )
        decision, valid_intent = _parse_route(raw, project, turn_count)
    except Exception:
        return RouteDecision(
            intent=_alternative_intent(project, question, excluded),
            standalone=not refers_back(question),
            fallback="router failed; used an allowed alternative",
        )
    # History repairs are diagnostic, not grounds for rejecting a valid
    # choice. Unknown and excluded intents still require a safe fallback.
    if not valid_intent or decision.intent in excluded:
        return RouteDecision(
            intent=_alternative_intent(project, question, excluded),
            standalone=not refers_back(question),
            raw=decision.raw,
            fallback="router did not select an allowed intent",
        )
    return decision


def _tool_follows_up(name: str, question: str) -> bool:
    """Tell whether a tool works on an earlier answer for a question.

    Parameters
    ----------
    name: str
        The registered tool's name.
    question: str
        The new question.

    Returns
    -------
    bool
        True for a tool marked ``follows_up``, or one whose
        ``follows_up_when`` accepts the question ("rephrase line 75" for
        ``writing_check``).

    """

    tool = registered_tools()[name]
    return tool.follows_up or (
        tool.follows_up_when is not None and tool.follows_up_when(question)
    )


def refers_back(question: str) -> bool:
    """Tell whether a question's wording depends on earlier turns.

    Parameters
    ----------
    question: str
        The new question.

    Returns
    -------
    bool
        True for pronouns ("it", "they"), ordinal references ("the second
        one"), pointers back ("you said", "earlier", "so far"), elliptical
        openings ("and for X?"), and messages of one or two words.

    """

    words = re.findall(r"\w+", question)
    return len(words) <= _SHORT_QUESTION_MAX_WORDS or bool(
        _REFERS_BACK.search(question)
    )


def states_something(sentence: str) -> bool:
    """Tell whether a sentence only states something.

    Parameters
    ----------
    sentence: str
        One sentence of a message.

    Returns
    -------
    bool
        True for "We use the 532 nm laser.", by the wording. False for a
        question, a request ("We need a table.") and if in doubt.

    """

    return "?" not in sentence and _WORDS.TELLS.match(sentence) is not None


def search_text(
    question: str,
    turns: list[object],
    decision: RouteDecision,
    *,
    excluded_turn_ids: frozenset[int] = frozenset(),
) -> str:
    """Build the search query from the user's own words.

    Parameters
    ----------
    question: str
        The new question.
    turns: list[object]
        Earlier conversation turns with ``question``.
    decision: RouteDecision
        The checked routing decision.
    excluded_turn_ids: frozenset[int], optional
        Turn numbers whose questions must not extend this query.

    Returns
    -------
    str
        The question as asked. When it points back to related turns, those
        turns' questions follow it, oldest first, so "how do I install
        it?" also searches for what "it" was. Model-written text is never
        added.

    """

    if not (decision.refers_back and decision.related_turn_ids):
        return question

    earlier = [
        " ".join(str(getattr(turns[number - 1], "question", "")).split())
        for number in decision.related_turn_ids
        if 0 < number <= len(turns)
        and number not in excluded_turn_ids
    ]
    return " ".join([question.strip(), *[text for text in earlier if text]])


def _content_terms(text: str) -> set[str]:
    """Return the distinctive terms of a text.

    Lowercase words of three or more characters that are not common words,
    in singular form ("datasets" and "dataset" match), plus capitalized
    acronyms and short names, such as ``MRI``.

    Parameters
    ----------
    text: str
        Text to analyze.

    Returns
    -------
    set[str]
        Distinctive normalized content words.

    """

    words = {
        _singular(word)
        for word in re.findall(r"[a-z0-9][a-z0-9_-]+", text.lower())
        if len(word) >= 3 and word not in _COMMON_WORDS
    }
    # Acronyms and short names ("R", "ML", "MRI") count, case-sensitively.
    names = set(re.findall(r"\b[A-Z][A-Z0-9]*\b", text)) - {"I"}
    return words | names


def _singular(word: str) -> str:
    """Return the singular form of a regular English plural.

    Parameters
    ----------
    word: str
        Lowercase word.

    Returns
    -------
    str
        "studies" becomes "study" and "datasets" "dataset"; words ending in
        "ss", "us" or "is" ("process", "corpus", "analysis") and short words
        are unchanged. Irregular plurals ("mice") are not handled.

    """

    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith(
        ("ss", "us", "is")
    ):
        return word[:-1]
    return word


def _representation_text(representation: dict[str, object]) -> str:
    """Join a representation's question, sources, and summary as words.

    Parameters
    ----------
    representation: dict[str, object]
        Stored summary of a conversation turn.

    Returns
    -------
    str
        Question, source names, and summary joined for term matching.

    """

    sources = " ".join(
        re.sub(r"[._:/]", " ", str(source))
        for source in representation.get("sources") or []
    )
    return " ".join(
        [
            str(representation.get("question", "")),
            sources,
            str(representation.get("summary", "")),
        ]
    )


def _ignores_conversation(turn: object) -> bool:
    """Whether a turn's intent neither reads history nor retrieves.

    Such turns (small talk) are not listed to the router and are never
    related turns.

    Parameters
    ----------
    turn: object
        Conversation turn to inspect.

    Returns
    -------
    bool
        True if the values that are saved with the turn say that its intent
        neither uses history, nor retrieves evidence, nor has a tool.

    """

    parameters = getattr(turn, "parameters", None)
    return (
        isinstance(parameters, dict)
        and parameters.get("intent_tool_used") is False
        and parameters.get("intent_history_policy") == HISTORY_POLICY_NONE
        and parameters.get("intent_retrieval_mode") == RETRIEVAL_MODE_NONE
    )


def _stored_representation(turn: object, number: int) -> dict[str, object]:
    """Return the representation saved with a turn, or build one.

    A saved representation is reused only if its question, summary, and
    sources have the expected types and size bounds. Otherwise it is
    reconstructed from the original turn. A valid saved representation
    keeps its content but takes the turn's current number.

    Parameters
    ----------
    turn: object
        Conversation turn to inspect.
    number: int
        Current number assigned to the conversation turn.

    Returns
    -------
    dict[str, object]
        Saved or reconstructed representation with the current turn number.

    """

    parameters = getattr(turn, "parameters", None)
    stored = (
        parameters.get("representation")
        if isinstance(parameters, dict)
        else None
    )
    if isinstance(stored, dict):
        question = stored.get("question")
        summary = stored.get("summary")
        sources = stored.get("sources")
        if (
            isinstance(question, str)
            and bool(question.strip())
            and len(question) <= _REPRESENTATION_MAX_CHARACTERS
            and isinstance(summary, str)
            and len(summary) <= _REPRESENTATION_MAX_CHARACTERS
            and isinstance(sources, list)
            and len(sources) <= _REPRESENTATION_MAX_SOURCES
            and all(isinstance(source, str) for source in sources)
        ):
            return {**stored, "turn_id": number}
    return turn_representation(turn, number)


def select_history(
    turn_count: int,
    policy: HistoryPolicy,
    recent_turns: int,
    decision: RouteDecision,
    *,
    excluded_turn_ids: frozenset[int] = frozenset(),
) -> list[int]:
    """Choose which earlier turns enter the prompt.

    Parameters
    ----------
    turn_count: int
        Number of earlier turns in the conversation.
    policy: HistoryPolicy
        ``none`` includes nothing; ``recent`` the last ``recent_turns``;
        ``relevant`` adds the router's related turns to the recent ones.
        A question the router judged standalone still gets the previous
        turn (its question and answer, never its evidence), so the model
        knows what the user is reacting to.
    recent_turns: int
        How many of the latest turns count as recent.
    decision: RouteDecision
        The router's decision for the new question.
    excluded_turn_ids: frozenset[int], optional
        Saved turns to omit without renumbering eligible history. Recent
        history counts the most recent *eligible* turns.

    Returns
    -------
    list[int]
        One-based turn numbers in conversation order.

    """

    eligible = [
        number for number in range(1, turn_count + 1)
        if number not in excluded_turn_ids
    ]
    if policy == HISTORY_POLICY_NONE or not eligible:
        return []
    recent = eligible[-recent_turns:] if recent_turns else []
    if policy == HISTORY_POLICY_RECENT:
        return recent

    if decision.standalone:
        return [eligible[-1]]

    return sorted(set(recent) | {
        number for number in decision.related_turn_ids
        if number in eligible
    })


def _history_answer(turn: object) -> str | None:
    """Return the usable visible answer of a saved conversation turn.

    Parameters
    ----------
    turn: object
        Conversation turn with an answer and saved completion metadata.

    Returns
    -------
    str | None
        Answer without thinking or historical prose citations, or None
        when the answer is empty or the generation was incomplete.

    Notes
    -----
    Both exact restored history and compact excerpts require a usable
    original answer. A stored representation cannot override this rule.

    """

    answer = remove_history_citations(strip_thinking(turn.answer)).strip()
    completion = getattr(turn, "parameters", {}).get("completion", {})
    if not answer or completion.get("status") == "incomplete":
        return None
    return answer


def _history_pairs(
    turns: Sequence[object],
    numbers: Sequence[int],
    *,
    excluded_turn_ids: frozenset[int] = frozenset(),
) -> Iterator[tuple[int, str, str]]:
    """Yield the actual restored pairs with their original positions.

    Parameters
    ----------
    turns: Sequence[object]
        Saved conversation turns with questions, answers and parameters.
    numbers: Sequence[int]
        Selected one-based positions in the order to restore them.
    excluded_turn_ids: frozenset[int], optional
        Saved turns to omit without renumbering. Defaults to empty.

    Yields
    ------
    tuple[int, str, str]
        Original position, question and sanitized, complete answer.
        A selected but unusable turn yields nothing.

    """

    for number in numbers:
        if number in excluded_turn_ids:
            continue
        turn = turns[number - 1]
        answer = _history_answer(turn)
        if answer is not None:
            yield number, str(turn.question), answer


def history_messages(
    turns: list[object],
    numbers: list[int],
    *,
    excluded_turn_ids: frozenset[int] = frozenset(),
) -> list[dict[str, str]]:
    """Return selected turns as user and assistant messages.

    Parameters
    ----------
    turns: list[object]
        Conversation turns with ``question`` and ``answer``.
    numbers: list[int]
        One-based numbers of the turns to include.
    excluded_turn_ids: frozenset[int], optional
        Turns excluded from model context, including their questions.

    Returns
    -------
    list[dict[str, str]]
        Alternating user and assistant messages. Only question and answer
        text is included. Thinking text and historical prose citations
        are removed: their numbers refer only to the earlier answer.
        No replacement marker is inserted. Saved turns remain unchanged.
        Incomplete turns and thinking-only replies are omitted as
        complete question/answer pairs; stored turn numbering is unchanged.

    """

    messages: list[dict[str, str]] = []
    for _, question, answer in _history_pairs(
        turns, numbers, excluded_turn_ids=excluded_turn_ids
    ):
        messages.append({"role": USER_ROLE, "content": question})
        messages.append({"role": ASSISTANT_ROLE, "content": answer})

    return messages
