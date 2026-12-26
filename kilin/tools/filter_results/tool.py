"""Judge the items of an earlier answer against a follow-up question.

"Among those 7, how many are about XYZ 2?" or "of these sentences, which
discuss limitations?" asks about the items an earlier answer listed, not
about the documents again. This tool takes the evidence of the turn the
question points back to (the listed mentions, sentences, or passages) and
has the model judge each item against the follow-up, in batches; the model
replies with item numbers only. The answer lists the items that match with
their files and lines. Nothing is searched again, and the items are copied,
not rewritten.

The earlier turn is the newest one the router related to the question,
otherwise the newest turn with evidence (see
``kilin.tools._shared.earlier_turns.newest_listed``). Each item is cut to
``item_characters`` characters, both for the model and in the answer; the
evidence keeps the full text. Numbers in a reply that are not in the batch
are ignored. A batch whose reply is incomplete, or has neither a valid
number nor ``NONE``, counts as not judged: the answer names it, and the
other batches go on.

Key Features
------------

- **No new search**

    The items come from the earlier turn's evidence, in its order.

- **Judged by number**

    The model only gives item numbers, so the listed items are copied word
    for word.

Module Structure
----------------

- ``FilterSettings``

    Settings of ``filter_results`` in a project type.

- ``parse_settings``

    Validate ``filter_results`` settings from a project type.

- ``filter_prompt``

    Prompts that ask the model which items match a follow-up.

- ``run``

    Judge each item of the earlier answer and list those that match.

Examples
--------
This is an illustrative integration call, not a standalone doctest.
KíLín supplies the required tool context and conversation state.

``context`` is the ``ToolContext`` that KíLín passes to a tool, and
``earlier`` holds the turns the follow-up points back to:

>>> from kilin.tools import ToolRequest
>>> from kilin.tools.filter_results import FilterSettings, run
>>> question = "among those, which are about XYZ 2?"
>>> request = ToolRequest(question, question, earlier=earlier)
>>> result = run(FilterSettings(), request, context)

"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from kilin._model_completion import IncompleteModelResponse
from kilin.retrievals.document_reading import estimate_tokens
from kilin.tools import (
    ToolContext,
    ToolRequest,
    ToolResult,
    check_int,
    partial_result,
    reject_unknown,
)
from kilin.tools._shared.earlier_turns import newest_listed, saved_passage
from kilin.tools._shared.model_results import selected_numbers
from kilin.tools._shared.planning import number_of, pack
from . import _configuration as _config
from .languages import MESSAGES as _WORDS

__all__ = [
    "FilterSettings",
    "filter_prompt",
    "parse_settings",
    "run",
]


@dataclass(frozen=True, slots=True)
class FilterSettings:
    """Settings of ``filter_results`` in a project type.

    Attributes
    ----------
    batch_tokens: int
        Estimated tokens of items per model call (500-8000).
    item_characters: int
        Longest item text shown to the model and in the answer (100-2000).

    """

    batch_tokens: int = _config.DEFAULT_BATCH_TOKENS
    item_characters: int = _config.DEFAULT_ITEM_CHARACTERS


def parse_settings(data: dict, where: str) -> FilterSettings:
    """Validate ``filter_results`` settings from a project type.

    Parameters
    ----------
    data: dict
        Settings from the intent's ``tool`` object, without ``name``.
    where: str
        Location for errors.

    Returns
    -------
    FilterSettings
        Validated settings.

    Raises
    ------
    ValueError
        If a setting is unknown or out of range.

    """

    reject_unknown(where, data, ("batch_tokens", "item_characters"))

    defaults = FilterSettings()
    return FilterSettings(
        batch_tokens=check_int(
            where, data, "batch_tokens", defaults.batch_tokens, 500, 8000
        ),
        item_characters=check_int(
            where,
            data,
            "item_characters",
            defaults.item_characters,
            100,
            2000,
        ),
    )


def filter_prompt(
    question: str, items: Sequence[tuple[int, str]]
) -> tuple[str, str]:
    """Return the prompts that pick the items matching a follow-up.

    Parameters
    ----------
    question: str
        The follow-up, such as "among those, which are about XYZ 2?".
    items: Sequence[tuple[int, str]]
        Item numbers and texts of one batch.

    Returns
    -------
    tuple[str, str]
        System prompt and user prompt; the reply is item numbers.

    """

    system = (
        "You judge which items of a list match a request. You reply with "
        "item numbers only, separated by commas, or NONE."
    )
    listed = "\n\n".join(f"{number}. {text}" for number, text in items)
    user = f"""Request: {question}

Which of these items match the request? Judge each item by what it says.
Reply with their numbers, for example: 2, 5. Reply NONE when no item
matches.

{listed}"""
    return system, user


def run(
    settings: FilterSettings, request: ToolRequest, context: ToolContext
) -> ToolResult:
    """Judge each item of the earlier answer and list those that match.

    Parameters
    ----------
    settings: FilterSettings
        The intent's settings.
    request: ToolRequest
        The follow-up, with the earlier turns it points back to.
    context: ToolContext
        KíLín's services.

    Returns
    -------
    ToolResult
        The count and the matching items with their locations, these items
        as evidence, and a summary. It is partial when a batch could not
        be judged.

    """

    summary: dict[str, object] = {"name": "filter_results"}
    turn = newest_listed(request.earlier)
    if turn is None:
        context.done("No earlier list", evidence_count=0)
        return ToolResult(
            _WORDS.NO_LIST,
            (),
            summary,
        )

    items = [
        (number, " ".join(text.split())[: settings.item_characters])
        for number, text in enumerate(turn.texts, start=1)
    ]
    batches = pack(
        items,
        lambda item: estimate_tokens(item[1]) + _config.ITEM_NUMBER_TOKENS,
        settings.batch_tokens,
    )
    picked: list[int] = []
    failures: list[dict[str, object]] = []
    for index, batch in enumerate(batches, start=1):
        context.progress(
            f"Judging the {number_of(len(items), 'item')} of turn "
            f"{turn.number} "
            f"(batch {index} of {len(batches)})"
        )
        system, prompt = filter_prompt(request.question, batch)
        try:
            reply = context.ask_model(system, prompt, None)
            numbers = {number for number, _ in batch}
            picked += selected_numbers(reply, numbers)
        except IncompleteModelResponse as error:
            failures.append({
                "item": _WORDS.BATCH.format(number=index),
                "items": [number for number, _ in batch], **error.to_dict(),
            })
    summary.update({
        "turn": turn.number, "items": len(items), "matched": len(picked),
        "source_origin": "earlier_turn",
    })
    context.done(
        f"{len(picked)} of {len(items)} items match",
        evidence_count=len(picked),
    )

    lines = [
        _WORDS.MATCHING.format(
            matching=len(picked), items=len(items), turn=turn.number)
    ]
    evidence = []
    for citation, number in enumerate(picked, start=1):
        saved = saved_passage(turn, number - 1)
        lines.append(
            f"{citation}. {saved.location()}: "
            f"“{items[number - 1][1]}” "
            f"[{citation}]"
        )
        evidence.append(saved.evidence(citation))
    if not picked:
        lines.append(
            _WORDS.NONE_SO_FAR
            if failures else _WORDS.NONE
        )
    return partial_result(
        ToolResult("\n".join(lines), tuple(evidence), summary), failures,
        completed=len(batches) > len(failures),
    )
