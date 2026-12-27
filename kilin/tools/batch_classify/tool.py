"""Tool ``batch_classify``: label every exact mention, in batches.

``batch_classify`` answers questions such as "which Python mentions in the
Smith paper are the authors' own code, and which are citations?". It
collects candidates exhaustively with the same scan as ``scan_and_list``
(exact mentions with surrounding lines), asks the answering model to label
them in token-sized batches, validates every label, and counts in Python.
The model labels; it never counts, so a skipped or invented item cannot
change the totals unnoticed.

The categories come from the settings or, when these name none, from the
question: the router model proposes them. Every run also has the category
``unclear``.

Key Features
------------

- **Batches**

    ``plan_batches`` packs mentions into calls by estimated tokens and
    applies the model-call limit; ``quick_sample`` picks one batch spread
    across files for a quick, non-exhaustive run.

- **Validated labels**

    ``parse_labels`` accepts only listed passage numbers and allowed
    categories; anything else is retried once and then reported as not
    classified.

- **Report**

    ``classification_report`` writes counts per category, the listed
    mentions with reasons, and coverage; ``classification_evidence`` gives
    their exact lines.

Module Structure
----------------

- ``ClassifySettings`` and ``parse_settings``

    Settings of ``batch_classify`` in a project type.

- ``run``

    Classify every mention the question asks about.

- ``validated_categories`` and ``UNCLEAR``

    The categories that the router model proposed, when they are usable,
    and the one that is always offered.

- ``item_text``, ``plan_batches``, ``quick_sample`` and
  ``estimate_seconds``

    The mentions as the model sees them, divided into calls, a sample for
    the quick run, and the time that the calls take.

- ``classify_prompt``, ``parse_labels`` and ``Label``

    The prompts of one call, and the labels of its reply.

- ``classification_evidence`` and ``classification_report``

    The listed mentions as evidence, and the answer.

Examples
--------
>>> from kilin.tools.batch_classify import ClassifySettings
>>> ClassifySettings().whole_words
True

"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
import re
from time import perf_counter
from typing import Final

from kilin._model_completion import IncompleteModelResponse
from kilin.languages import counted
from kilin.retrievals.document_reading import estimate_tokens
from kilin.tools import (
    CONFIRMATION_CHOICES,
    PLAN_CHOICE_CANCEL,
    PLAN_CHOICE_QUICK,
    ConfirmationPolicy,
    ToolContext,
    ToolPlan,
    ToolRequest,
    ToolResult,
    check_choice,
    check_int,
    confirm_plan,
    partial_result,
    reject_unknown,
)
from kilin.tools._shared.mentions import (
    Mention,
    MentionScan,
    collect_mentions,
    mention_location,
    mention_snippet,
)
from kilin.tools._shared.model_results import reply_object
from kilin.tools._shared.paths import short_names
from kilin.tools._shared.planning import all_of, number_of, pack
from kilin.tools._shared.scan_settings import (
    SCAN_SETTING_NAMES,
    scan_fields,
)
from kilin.tools._shared.terms import either
from . import _configuration as _config
from .languages import MESSAGES as _WORDS

__all__ = [
    "UNCLEAR",
    "ClassifySettings",
    "parse_settings",
    "run",
    "Label",
    "classification_evidence",
    "classification_report",
    "classify_prompt",
    "estimate_seconds",
    "item_text",
    "parse_labels",
    "plan_batches",
    "quick_sample",
    "validated_categories",
]

# Always offered, so the model never has to force a passage into a group.
UNCLEAR: Final[str] = "unclear"


@dataclass(frozen=True, slots=True)
class ClassifySettings:
    """Settings of ``batch_classify`` in a project type.

    Attributes
    ----------
    case_sensitive: bool
        Whether letter case must match.
    whole_words: bool
        Whether a term must not continue into adjacent letters or digits.
    context_lines: int
        Lines around each mention that the model sees (0-5).
    max_listed: int
        Mentions listed with citations (1-1000); counts include all.
    categories: tuple[str, ...]
        Fixed categories; empty lets the router model propose them from
        the question (shown in the plan before running).
    batch_tokens: int
        Estimated tokens of mentions per model call (500-8000).
    max_model_calls: int
        Most model calls one answer may make (1-200); mentions beyond them
        are reported as not classified.
    confirmation: ConfirmationPolicy
        When to ask before running.
    large_batches: int
        With ``when_large``, plans with more calls than this ask first
        (0-100).

    """

    case_sensitive: bool = _config.DEFAULT_CASE_SENSITIVE
    whole_words: bool = _config.DEFAULT_WHOLE_WORDS
    context_lines: int = _config.DEFAULT_CONTEXT_LINES
    max_listed: int = _config.DEFAULT_MAX_LISTED
    categories: tuple[str, ...] = _config.DEFAULT_CATEGORIES
    batch_tokens: int = _config.DEFAULT_BATCH_TOKENS
    max_model_calls: int = _config.DEFAULT_MAX_MODEL_CALLS
    confirmation: ConfirmationPolicy = _config.DEFAULT_CONFIRMATION
    large_batches: int = _config.DEFAULT_LARGE_BATCHES


def parse_settings(data: dict, where: str) -> ClassifySettings:
    """Validate ``batch_classify`` settings from a project type.

    Parameters
    ----------
    data: dict
        Settings from the intent's ``tool`` object, without ``name``.
    where: str
        Location for errors.

    Returns
    -------
    ClassifySettings
        Validated settings; absent ones take their defaults.

    Raises
    ------
    ValueError
        If a setting is unknown, out of range, or categories are not 2-8
        distinct labels of at most 40 characters.

    """

    reject_unknown(
        where,
        data,
        (
            *SCAN_SETTING_NAMES,
            "categories",
            "batch_tokens",
            "max_model_calls",
            "confirmation",
            "large_batches",
        ),
    )
    defaults = ClassifySettings()
    fields = scan_fields(data, where, defaults)
    return ClassifySettings(
        **fields,
        categories=_config.check_categories(
            where, data, "categories", defaults.categories
        ),
        batch_tokens=check_int(
            where, data, "batch_tokens", defaults.batch_tokens, 500, 8000
        ),
        max_model_calls=check_int(
            where, data, "max_model_calls", defaults.max_model_calls, 1, 200
        ),
        confirmation=check_choice(
            where,
            data,
            "confirmation",
            defaults.confirmation,
            CONFIRMATION_CHOICES,
        ),
        large_batches=check_int(
            where, data, "large_batches", defaults.large_batches, 0, 100
        ),
    )


def run(
    settings: ClassifySettings, request: ToolRequest, context: ToolContext
) -> ToolResult:
    """Classify every mention the question asks about.

    Parameters
    ----------
    settings: ClassifySettings
        The intent's settings.
    request: ToolRequest
        The question and the user's words.
    context: ToolContext
        KíLín's services.

    Returns
    -------
    ToolResult
        Counts per category, listed mentions with reasons, and coverage.

    Notes
    -----
    Mentions are collected exhaustively first (see
    ``kilin.tools._shared.mentions.collect_mentions``). The plan (items,
    batches, calls, approximate time, categories) is traced and, when the
    confirmation policy asks, offered through ``context.confirm``. A
    batch's missing or invalid labels are asked for once more, in groups of
    at most ``RETRY_GROUP`` mentions; mentions still without a label are
    reported as not classified. ``max_model_calls`` limits the batches, not
    these further calls, nor the one that ``context.ask_model`` can repeat
    without thinking. A batch whose reply is incomplete stays unclassified
    and is not asked again; the other batches go on, and the result is
    partial.

    """

    trace = context.trace
    found = collect_mentions(
        settings,
        request,
        context,
        tool="batch_classify",
        categories=not settings.categories,
    )
    if isinstance(found, ToolResult):
        return found
    scan, summary = found.scan, found.summary
    categories = settings.categories or validated_categories(found.reply)
    summary["categories"] = list(categories)
    summary["categories_from"] = (
        "configuration" if settings.categories else "router"
    )
    if not categories:
        context.done("No categories to sort into", evidence_count=0)
        return ToolResult(
            _WORDS.NO_GROUPS,
            (),
            summary,
        )

    names = short_names(scan.files_scanned)
    texts = [
        item_text(index + 1, mention, names[mention.path])
        for index, mention in enumerate(scan.mentions)
    ]
    batches = plan_batches(texts, settings.batch_tokens)
    to_run = batches[: settings.max_model_calls]
    quick = quick_sample(scan.mentions, texts, settings.batch_tokens)
    listed = either(scan.terms)
    details = [
        "Categories: " + ", ".join([*categories, UNCLEAR]),
        f"Model: {context.model_id}",
    ]
    if len(to_run) < len(batches):
        left = len(scan.mentions) - sum(len(batch) for batch in to_run)
        details.append(
            f"The model-call limit ({settings.max_model_calls}) leaves "
            f"{number_of(left, 'mention')} unclassified."
        )
    plan = ToolPlan(
        tool="batch_classify",
        summary=(
            f"Classify {number_of(len(scan.mentions), 'mention')} of "
            f"{listed} into "
            f"{len(categories)} categories with the answering model."
        ),
        scope=found.scope_note
        or all_of(len(scan.files_scanned), "indexed file").capitalize() + ".",
        items=len(scan.mentions),
        batches=len(batches),
        batches_to_run=len(to_run),
        estimated_seconds=round(estimate_seconds(to_run, texts), 1),
        quick_items=len(quick),
        quick_seconds=round(estimate_seconds([quick], texts), 1),
        details=tuple(details),
    )
    choice, asked = confirm_plan(
        plan, settings.confirmation, settings.large_batches, context
    )
    summary.update({"plan": plan.to_dict(), "choice": choice, "asked": asked})
    if choice == PLAN_CHOICE_CANCEL:
        context.done("Cancelled before classifying", evidence_count=0)
        return ToolResult(
            _WORDS.CANCELLED.format(
                mentions=counted(plan.items, _WORDS.MENTIONS), terms=listed,
                calls=counted(plan.batches_to_run, _WORDS.CALLS),
                duration=_duration(plan.estimated_seconds)),
            (),
            summary,
        )

    runs = [quick] if choice == PLAN_CHOICE_QUICK else to_run
    labels: dict[int, Label] = {}
    failed: list[int] = []
    failures: list[dict[str, object]] = []
    calls = 0
    started = perf_counter()
    for number, batch in enumerate(runs, start=1):
        message = f"Classifying batch {number} of {len(runs)}"
        if number > 1:
            pace = (perf_counter() - started) / (number - 1)
            message += (
                f" (about {_duration(pace * (len(runs) - number + 1))} "
                "left)"
            )
        context.progress(message, current=number, total=len(runs))
        batch_started = perf_counter()
        calls += 1
        try:
            found_labels = _label_batch(
                request.question, scan.terms, categories, texts, batch, context
            )
        except IncompleteModelResponse as error:
            failures.append({
                "item": _WORDS.BATCH.format(number=number),
                "items": [index + 1 for index in batch], **error.to_dict(),
            })
            failed.extend(batch)
            continue
        missing = [index for index in batch if index not in found_labels]
        # The reply was complete, but not every label in it was usable.
        for start in range(0, len(missing), _config.RETRY_GROUP):
            group = missing[start : start + _config.RETRY_GROUP]
            calls += 1
            try:
                found_labels.update(_label_batch(
                    request.question, scan.terms, categories, texts,
                    group, context,
                ))
            except IncompleteModelResponse as error:
                failures.append({
                    "item": _WORDS.BATCH_LABELS.format(number=number),
                    "items": [index + 1 for index in group], **error.to_dict(),
                })
        labels.update(found_labels)
        failed += [index for index in batch if index not in found_labels]
        trace.emit(
            "tool.batch.result",
            component="tool",
            data={
                "batch": number,
                "items": len(batch),
                "labelled": len(found_labels),
                "retried": len(missing),
                "seconds": round(perf_counter() - batch_started, 2),
            },
            turn_id=context.trace_turn_id,
        )
    found.services.validate()
    classified = sorted(index for batch in runs for index in batch)
    evidence = classification_evidence(
        scan, labels, categories, settings.max_listed
    )
    answer = classification_report(
        scan,
        labels,
        categories,
        limit=settings.max_listed,
        classified=classified,
        not_classified=failed,
        quick=choice == PLAN_CHOICE_QUICK,
        scope_note=found.scope_note,
    )
    if found.unsearchable:
        text = _WORDS.NOT_READABLE.format(names=", ".join(
            path.as_posix() for path in found.unsearchable))
        answer += f"\n\n{text}"
    counts = {category: 0 for category in [*categories, UNCLEAR]}
    for label in labels.values():
        counts[label.category] += 1
    summary.update(
        {
            "classified": len(classified),
            "labelled": len(labels),
            "not_classified": len(failed),
            "not_sent": len(scan.mentions) - len(classified),
            "counts": counts,
            "model_calls": calls,
            "model": context.model_id,
            "seconds": round(perf_counter() - started, 1),
            "listed": len(evidence),
        }
    )
    trace.emit(
        "tool.batch_classify.result",
        component="tool",
        data={
            key: value
            for key, value in summary.items()
            if key not in ("name", "plan")
        },
        turn_id=context.trace_turn_id,
    )
    context.done(
        f"Classified {len(labels)} of {len(scan.mentions)} mentions",
        evidence_count=len(evidence),
    )
    return partial_result(
        ToolResult(answer, evidence, summary), failures,
        completed=bool(labels),
    )


def _label_batch(
    question: str,
    terms: Sequence[str],
    categories: Sequence[str],
    texts: Sequence[str],
    indices: Sequence[int],
    context: ToolContext,
) -> dict[int, Label]:
    """Let the answering model label one batch of mentions.

    Parameters
    ----------
    question: str
        The user's question.
    terms: Sequence[str]
        Searched terms.
    categories: Sequence[str]
        Allowed categories, without ``UNCLEAR``.
    texts: Sequence[str]
        Item texts of all mentions.
    indices: Sequence[int]
        Mention indices of the batch (zero-based).
    context: ToolContext
        KíLín's services.

    Returns
    -------
    dict[int, Label]
        Valid labels by mention index; empty when the call failed with
        another error than an incomplete reply.

    Raises
    ------
    IncompleteModelResponse
        If the reply is incomplete.

    """

    system, prompt = classify_prompt(
        question, terms, categories, [texts[index] for index in indices]
    )
    try:
        reply = context.ask_model(
            system, prompt, None
        )
    except IncompleteModelResponse:
        raise
    except Exception as error:  # A failed batch is reported, not fatal.
        reply = f"failed: {error}"
    if context.trace.include_content:
        context.trace.emit(
            "tool.batch.reply",
            component="tool",
            data={"items": [index + 1 for index in indices], "raw": reply},
            turn_id=context.trace_turn_id,
        )
    labelled = parse_labels(
        reply, [index + 1 for index in indices], categories
    )
    return {number - 1: label for number, label in labelled.items()}


def _duration(seconds: float) -> str:
    """Write an approximate duration such as "40 s" or "3 min".

    Parameters
    ----------
    seconds: float
        The duration.

    Returns
    -------
    str
        Seconds below 90, else minutes.

    """

    if seconds < 90:
        return f"{max(1, round(seconds))} s"
    return f"{round(seconds / 60)} min"


@dataclass(frozen=True, slots=True)
class Label:
    """The category the model gave one mention.

    Attributes
    ----------
    category: str
        One of the allowed categories (or ``UNCLEAR``).
    reason: str
        The model's short reason.

    """

    category: str
    reason: str


def validated_categories(reply: str) -> tuple[str, ...]:
    """Return the categories a model proposed, when they are usable.

    Parameters
    ----------
    reply: str
        Model reply containing JSON with ``"categories"``.

    Returns
    -------
    tuple[str, ...]
        2-6 distinct labels of at most 40 characters, without ``unclear``;
        empty when the reply has no usable categories.

    """

    items = reply_object(reply).get("categories")
    if not isinstance(items, list):
        return ()
    found: list[str] = []
    for item in items:
        if not isinstance(item, str):
            continue
        label = " ".join(item.split())
        if (
            0 < len(label) <= 40
            and label.casefold() != UNCLEAR
            and label.casefold() not in {f.casefold() for f in found}
        ):
            found.append(label)
    return tuple(found) if 2 <= len(found) <= 6 else ()


def item_text(number: int, mention: Mention, name: str) -> str:
    """Show one mention to the model: number, location, marked context.

    Parameters
    ----------
    number: int
        The passage number the model must answer with.
    mention: Mention
        The mention.
    name: str
        How to name its file.

    Returns
    -------
    str
        For example ``"[3] paper.pdf, page 2, line 7"``, then the context
        with the mention marked ``«Python»``.

    """

    end = mention.offset + len(mention.text)
    context = (
        f"{mention.context[: mention.offset]}«{mention.text}»"
        f"{mention.context[end:]}"
    )
    return f"[{number}] {mention_location(mention, name)}\n{context.strip()}"


def plan_batches(
    texts: Sequence[str], batch_tokens: int
) -> list[list[int]]:
    """Pack items into model calls by estimated tokens, in order.

    Parameters
    ----------
    texts: Sequence[str]
        Item texts as the model will see them.
    batch_tokens: int
        Estimated tokens of items per call; an item larger than this gets
        a call of its own.

    Returns
    -------
    list[list[int]]
        Item indices per call.

    """

    return pack(
        range(len(texts)), lambda index: estimate_tokens(texts[index]),
        batch_tokens,
    )


def quick_sample(
    mentions: Sequence[Mention], texts: Sequence[str], batch_tokens: int
) -> list[int]:
    """Pick one batch of items spread across files, for a quick run.

    Parameters
    ----------
    mentions: Sequence[Mention]
        All mentions, in index order.
    texts: Sequence[str]
        Their item texts.
    batch_tokens: int
        Estimated tokens the sample may use.

    Returns
    -------
    list[int]
        Item indices in index order: files take turns, so the sample is not
        only the first file's mentions.

    """

    by_file: dict[object, list[int]] = {}
    for index, mention in enumerate(mentions):
        by_file.setdefault(mention.path, []).append(index)
    queues = list(by_file.values())
    chosen: list[int] = []
    used = 0
    while any(queues):
        for queue in queues:
            if not queue:
                continue
            index = queue[0]
            size = estimate_tokens(texts[index])
            if chosen and used + size > batch_tokens:
                return sorted(chosen)
            chosen.append(queue.pop(0))
            used += size
    return sorted(chosen)


def estimate_seconds(
    batches: Sequence[Sequence[int]], texts: Sequence[str]
) -> float:
    """Approximate how long the calls take on an 8B model.

    Parameters
    ----------
    batches: Sequence[Sequence[int]]
        Item indices per call.
    texts: Sequence[str]
        Item texts.

    Returns
    -------
    float
        Seconds: reading each prompt plus writing a label per item. A
        larger model is slower; the plan says "about".

    """

    items = [index for batch in batches for index in batch]
    return _config.SPEED.seconds(
        len(batches) * _config.PROMPT_OVERHEAD_TOKENS
        + sum(estimate_tokens(texts[index]) for index in items),
        len(items) * _config.REPLY_TOKENS_PER_ITEM,
        calls=len(batches),
    )


def classify_prompt(
    question: str,
    terms: Sequence[str],
    categories: Sequence[str],
    items: Sequence[str],
) -> tuple[str, str]:
    """Return the system and user prompts for one batch.

    Parameters
    ----------
    question: str
        The user's question.
    terms: Sequence[str]
        Searched terms.
    categories: Sequence[str]
        Allowed categories, without ``UNCLEAR``.
    items: Sequence[str]
        Item texts (see ``item_text``).

    Returns
    -------
    tuple[str, str]
        System prompt and user prompt; the reply is checked with
        ``parse_labels``.

    """

    system = (
        "You classify passages for KíLín. You never answer the question "
        "itself. You reply with JSON only."
    )
    quoted = " or ".join(f"“{term}”" for term in terms)
    labels = "\n".join(f"- {category}" for category in categories)
    passages = "\n\n".join(items)
    user = f"""Question: {question}

Each passage contains a mention of {quoted}, marked «like this». Give each
passage exactly one category for that mention:
{labels}
- {UNCLEAR} (the passage does not show which category applies)

Passages:

{passages}

Reply with a JSON array with one object per passage, in order:
[{{"id": 1, "category": "...", "reason": "at most ten words"}}]"""
    return system, user


def parse_labels(
    reply: str, numbers: Sequence[int], categories: Sequence[str]
) -> dict[int, Label]:
    """Accept only labels for listed passages with allowed categories.

    Parameters
    ----------
    reply: str
        Model reply.
    numbers: Sequence[int]
        Passage numbers in the batch.
    categories: Sequence[str]
        Allowed categories, without ``UNCLEAR``.

    Returns
    -------
    dict[int, Label]
        Valid labels by passage number. Unknown numbers, other categories,
        and repeated numbers (after the first) are ignored. When the reply
        is not one JSON array (for example cut off by the length limit),
        every complete object in it is used.

    """

    allowed = {category.casefold(): category for category in categories}
    allowed[UNCLEAR] = UNCLEAR
    start, end = reply.find("["), reply.rfind("]")
    try:
        value = json.loads(reply[start : end + 1]) if start >= 0 else None
    except ValueError:
        value = None
    if not isinstance(value, list):
        # A reply cut off by the length limit still has complete objects.
        value = []
        for match in re.finditer(r"\{[^{}]*\}", reply):
            try:
                value.append(json.loads(match.group(0)))
            except ValueError:
                continue
    wanted = set(numbers)
    labels: dict[int, Label] = {}
    for item in value:
        if not isinstance(item, dict):
            continue
        number, category = item.get("id"), item.get("category")
        if type(number) is not int or number not in wanted:
            continue
        if not isinstance(category, str) or number in labels:
            continue
        category = allowed.get(" ".join(category.split()).casefold())
        if category is None:
            continue
        reason = item.get("reason")
        if not isinstance(reason, str):
            reason = ""
        reason = " ".join(reason.split())[:120]
        labels[number] = Label(category, reason)
    return labels


def classification_evidence(
    scan: MentionScan,
    labels: dict[int, Label],
    categories: Sequence[str],
    limit: int,
) -> tuple[dict[str, object], ...]:
    """Return evidence fields for the listed mentions, in report order.

    Parameters
    ----------
    scan: MentionScan
        Scan result.
    labels: dict[int, Label]
        Labels by mention index (zero-based).
    categories: Sequence[str]
        Categories in display order, without ``UNCLEAR``.
    limit: int
        How many mentions to list.

    Returns
    -------
    tuple[dict[str, object], ...]
        Evidence fields numbered from one, grouped by category.

    """

    return tuple(
        mention.evidence(number)
        for number, (_, mention) in enumerate(
            _listed(scan, labels, categories, limit), start=1
        )
    )


def classification_report(
    scan: MentionScan,
    labels: dict[int, Label],
    categories: Sequence[str],
    *,
    limit: int,
    classified: Sequence[int],
    not_classified: Sequence[int],
    quick: bool = False,
    scope_note: str | None = None,
) -> str:
    """Write the answer: counts per category, listed mentions, coverage.

    Parameters
    ----------
    scan: MentionScan
        Scan result (every candidate).
    labels: dict[int, Label]
        Valid labels by mention index (zero-based).
    categories: Sequence[str]
        Categories in display order, without ``UNCLEAR``.
    limit: int
        How many mentions are listed with citations.
    classified: Sequence[int]
        Mention indices sent to the model.
    not_classified: Sequence[int]
        Sent indices without a valid label after the retry.
    quick: bool, optional
        True for a quick, non-exhaustive sample. Defaults to ``False``.
    scope_note: str | None, optional
        How the scanned files were chosen. Defaults to ``None``.

    Returns
    -------
    str
        Markdown. Listed mention ``n`` cites evidence ``[n]``.

    """

    quoted = either(scan.terms)
    total = len(scan.mentions)
    names = short_names(scan.files_scanned)
    labelled = len(labels)
    where = (
        names[scan.files_scanned[0]]
        if len(scan.files_scanned) == 1
        else _WORDS.FILES.format(number=len(scan.files_scanned))
    )
    lines = [
        _WORDS.CLASSIFIED.format(
            labelled=labelled, total=total, terms=quoted, where=where)
    ]
    if quick:
        lines.append(
            _WORDS.QUICK.format(number=len(classified))
        )
    if scope_note:
        lines += ["", scope_note]
    order = [*categories, UNCLEAR]
    counts = {category: 0 for category in order}
    for label in labels.values():
        counts[label.category] += 1
    lines += ["", _WORDS.BY_GROUP, ""]
    lines += [f"- {category}: {counts[category]}" for category in order]
    if not_classified:
        lines.append(
            _WORDS.NOT_CLASSIFIED.format(number=len(not_classified))
        )
    listed = _listed(scan, labels, categories, limit)
    number = 0
    for category in order:
        group = [
            item for item in listed if labels[item[0]].category == category
        ]
        if not group:
            continue
        lines += ["", f"**{category}**", ""]
        for index, mention in group:
            number += 1
            reason = labels[index].reason
            lines.append(
                f"{number}. {mention_location(mention, names[mention.path])}"
                f": {mention_snippet(mention, 40)}"
                + (f" — {_plain(reason)}" if reason else "")
                + f" [{number}]"
            )
    if len(listed) < labelled:
        lines += [
            "",
            _WORDS.LISTED.format(listed=len(listed), labelled=labelled),
        ]
    skipped = total - len(classified)
    coverage = [_WORDS.SCANNED.format(where=where)]
    if skipped and not quick:
        coverage.append(counted(skipped, _WORDS.NOT_SENT))
    lines += ["", " ".join(coverage)]
    return "\n".join(lines)


def _listed(
    scan: MentionScan,
    labels: dict[int, Label],
    categories: Sequence[str],
    limit: int,
) -> list[tuple[int, Mention]]:
    """Return the mentions to list, grouped by category.

    Parameters
    ----------
    scan: MentionScan
        Scan result.
    labels: dict[int, Label]
        Labels by mention index (zero-based).
    categories: Sequence[str]
        Categories in display order, without ``UNCLEAR``.
    limit: int
        Most mentions.

    Returns
    -------
    list[tuple[int, Mention]]
        Mention indices with their mentions, in display order.

    """

    order = {category: rank for rank, category in enumerate(categories)}
    order[UNCLEAR] = len(categories)
    items = sorted(
        labels, key=lambda index: (order[labels[index].category], index)
    )
    return [(index, scan.mentions[index]) for index in items[:limit]]


def _plain(text: str) -> str:
    """Replace square brackets, which the chat would read as citations.

    Parameters
    ----------
    text: str
        The model's reason.

    Returns
    -------
    str
        The text with parentheses instead.

    """

    return text.replace("[", "(").replace("]", ")")
