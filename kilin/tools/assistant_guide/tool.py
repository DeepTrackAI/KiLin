"""Answer "What can you do for me?" with examples about the project.

The answer lists one ready-to-send example question for each kind of
request the project type supports, such as "Give me a short summary of
tiunn26braph2.pdf." for a paper overview. The examples are the project's
suggested questions (``kilin.question_suggestions``), so they name the
project's own files and topics, and they change from one answer to the
next. Every answer ends with how to add and remove files, and a question
about files, such as "how to drag files", gets only what sources are and
these steps. A project without sources is told how to add its files
first, and to ask again once they are indexed, followed by the project
type's fixed suggestions. No model writes the answer. Only the suggestions
can need one request to the router model, when the project has none that are
up to date; a question about files needs none. The seed of the turn decides
which examples an answer shows.

Key Features
------------

- **Project-specific examples**

    Show what each kind of request does with the user's own files.

- **Ready to send**

    Every example is a complete question the user can copy and send.

- **Adding files**

    Every answer says how to add and remove files.

- **Empty projects**

    Explain how to add files first, and fall back to the project type's
    fixed suggestions. Indexed sources without usable examples use a
    different message and keep the configured suggestions.

Module Structure
----------------

- ``GuideSettings``

    Settings of ``assistant_guide`` in a project type.

- ``parse_settings``

    Validate ``assistant_guide`` settings from a project type.

- ``run``

    Answer with one example question per kind of request.

Examples
--------
>>> from kilin.tools.assistant_guide import parse_settings
>>> parse_settings({}, "example").max_listed
20

"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from random import Random

from kilin.tools import (
    ToolContext,
    ToolRequest,
    ToolResult,
    check_int,
    reject_unknown,
)
from kilin.tools._shared.planning import number_of
from . import _configuration as _config
from .languages import MESSAGES as _WORDS

__all__ = [
    "GuideSettings",
    "parse_settings",
    "run",
]


@dataclass(frozen=True, slots=True)
class GuideSettings:
    """Settings of ``assistant_guide`` in a project type.

    Attributes
    ----------
    max_listed: int
        Example questions listed, one per kind of request (1-100).

    """

    max_listed: int = _config.DEFAULT_MAX_LISTED


def parse_settings(data: dict, where: str) -> GuideSettings:
    """Validate ``assistant_guide`` settings from a project type.

    Parameters
    ----------
    data: dict
        Settings from the intent's ``tool`` object, without ``name``.
    where: str
        Location for errors.

    Returns
    -------
    GuideSettings
        Validated settings.

    Raises
    ------
    ValueError
        If a setting is unknown or out of range.

    """

    reject_unknown(where, data, ("max_listed",))
    defaults = GuideSettings()
    return GuideSettings(
        max_listed=check_int(
            where, data, "max_listed", defaults.max_listed, 1, 100
        ),
    )


def run(
    settings: GuideSettings, request: ToolRequest, context: ToolContext
) -> ToolResult:
    """Answer with one example question per kind of request.

    Parameters
    ----------
    settings: GuideSettings
        Validated settings.
    request: ToolRequest
        The user's question; its wording does not change the answer.
    context: ToolContext
        KíLín's services; ``context.suggestions`` gives the examples,
        ``context.rng`` picks one for each kind of request, and
        ``context.fixed_suggestions`` is the fallback.

    Returns
    -------
    ToolResult
        The answer, without evidence.

    """

    if _about_files(request.question):
        return _file_steps(context)
    has_sources = _has_sources(context)
    context.progress("Collecting example questions")
    suggestions = (
        list(context.suggestions()) if context.suggestions is not None else []
    )
    examples = _one_per_intent(suggestions, context.rng)
    examples = examples[: settings.max_listed]
    if examples:
        lines = [_WORDS.WITH_SOURCES, ""]
        lines += [
            f"- **{_label(intent)}**: {question}"
            for intent, question in examples
        ]
        lines += ["", _WORDS.CLOSING, "", _WORDS.REMEMBERS, "",
                  _WORDS.MORE_SOURCES, "",
                  *_WORDS.FILE_STEPS]
    else:
        lines = [
            _WORDS.NO_EXAMPLES if has_sources else _WORDS.NO_SOURCES,
            "",
            *_WORDS.FILE_STEPS,
        ]
        if not has_sources:
            lines += ["", _WORDS.NOW_ASK]
        fixed = _other_requests(context.fixed_suggestions, request.question)
        if fixed:
            lines += ["", _WORDS.WITHOUT_SOURCES, ""]
            lines += [f"- {text}" for text in fixed[: settings.max_listed]]

    summary: dict[str, object] = {
        "name": "assistant_guide",
        "examples": len(examples),
        "intents": [intent for intent, _ in examples],
        "fallback": not examples,
    }
    context.trace.emit(
        "tool.assistant_guide.result",
        component="tool",
        data={key: value for key, value in summary.items() if key != "name"},
        turn_id=context.trace_turn_id,
    )
    context.done(
        f"Listed {number_of(len(examples), 'example')}", evidence_count=0
    )
    return ToolResult("\n".join(lines), (), summary)


def _about_files(question: str) -> bool:
    """Return whether a question asks about adding or handling files.

    Parameters
    ----------
    question: str
        The user's question, such as "How to drag files?".

    Returns
    -------
    bool
        True if the question names an action on files, such as "add" or
        "drag", or asks what files are or what KíLín does with them, such
        as "What do you do with my papers?". A question about what KíLín
        can do is not about files, also if it names some.

    """

    return bool(_WORDS.FILE_ACTION.search(question)
                or _WORDS.FILE_USE.search(question))


def _file_steps(context: ToolContext) -> ToolResult:
    """Answer a question about files with only how to add and remove them.

    Parameters
    ----------
    context: ToolContext
        KíLín's services; its manifest and indexed passages determine
        whether sources exist.

    Returns
    -------
    ToolResult
        What sources are and the steps, without examples or evidence.

    """

    has_sources = _has_sources(context)
    lines = [] if has_sources else [_WORDS.NO_SOURCES_YET, ""]
    lines += [_WORDS.ABOUT_SOURCES, "", *_WORDS.FILE_STEPS, "", _WORDS.NOW_ASK]
    summary: dict[str, object] = {
        "name": "assistant_guide",
        "examples": 0,
        "intents": [],
        "fallback": False,
        "file_steps": True,
    }
    context.trace.emit(
        "tool.assistant_guide.result",
        component="tool",
        data={key: value for key, value in summary.items() if key != "name"},
        turn_id=context.trace_turn_id,
    )
    context.done("Explained how to add files", evidence_count=0)
    return ToolResult("\n".join(lines), (), summary)


def _has_sources(context: ToolContext) -> bool:
    """Check the source inventory rather than suggested questions.

    Parameters
    ----------
    context: ToolContext
        The project source manifest and indexed passages.

    Returns
    -------
    bool
        Whether the project has selected source files or indexed passages.

    """

    return bool(context.chunks) or bool(context.source_files())


def _one_per_intent(
    suggestions: Sequence[object], rng: Random
) -> list[tuple[str, str]]:
    """Pick one question at random for each intent, in first-seen order.

    Parameters
    ----------
    suggestions: Sequence[object]
        Items with ``intent`` and ``question``, possibly several per
        intent.
    rng: random.Random
        The turn's generator, which varies the examples from one answer to
        the next and repeats them with the same seed.

    Returns
    -------
    list[tuple[str, str]]
        Intent ID and question pairs, one per intent.

    """

    by_intent: dict[str, list[str]] = {}
    for item in suggestions:
        by_intent.setdefault(item.intent, []).append(item.question)
    return [
        (intent, rng.choice(questions))
        for intent, questions in by_intent.items()
    ]


def _other_requests(fixed: Sequence[str], question: str) -> list[str]:
    """Return the fixed suggestions other than the question being answered.

    Parameters
    ----------
    fixed: Sequence[str]
        The project type's fixed suggestions.
    question: str
        The user's question, such as "What can you do for me?".

    Returns
    -------
    list[str]
        The suggestions in order, without the one that is the question,
        ignoring case and the final punctuation.

    """

    asked = question.strip().rstrip("?!. ").casefold()
    return [
        text
        for text in fixed
        if text.strip().rstrip("?!. ").casefold() != asked
    ]


def _label(intent: str) -> str:
    """Return an intent ID as a short label, such as "Paper overview".

    Parameters
    ----------
    intent: str
        Intent ID, such as ``paper_overview``.

    Returns
    -------
    str
        The ID with spaces and a capital first letter, as the desktop app
        names intents.

    """

    return intent.replace("_", " ").capitalize()
