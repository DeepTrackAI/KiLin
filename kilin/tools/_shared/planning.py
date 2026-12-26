"""Plan expensive tool runs and let the user confirm them or choose.

Tools that call the model many times first resolve their sources and
estimate the work. When the tool's confirmation policy asks for it, the
plan is offered to the caller, who chooses to continue, run a quick
non-exhaustive version, or cancel. Callers without a confirmation callback
(notebooks, scripts) run the full plan. Tools that need one choice from the
user (which paper, save a list or show it) ask through ``ask_choice``.
Without a choice callback they receive None and do not guess: the answer
says what the question has to name, or shows the list in the chat.

Every plan, question, and answer is traced, so a conversation trace shows
what the user was offered and what they chose. Durations are rough
estimates for the user's decision, not limits: nothing here stops a run
that takes longer than planned.

Key Features
------------

- **Policy**

    Ask before every run, only before large runs, or never.

- **Plans**

    Describe scope, items, batches, model calls, and an approximate
    duration in a form the interface can show.

- **Choices**

    Continue, run the quick version, or cancel; an unexpected answer
    cancels.

- **Questions**

    Ask the user to pick one of a few options, shown as buttons.

- **Parts and time**

    Divide the items into parts that fit one model call, and estimate how
    long the calls take.

Module Structure
----------------

- ``CONFIRMATION_ALWAYS``, ``CONFIRMATION_WHEN_LARGE``, and
  ``CONFIRMATION_NEVER``

    Canonical string values of a tool's confirmation policy.

- ``CONFIRMATION_CHOICES``

    Ordered collection of accepted confirmation policies.

- ``ConfirmationPolicy``

    Type alias for ``"always"``, ``"when_large"``, or ``"never"``.

- ``PLAN_CHOICE_CONTINUE``, ``PLAN_CHOICE_QUICK``, and
  ``PLAN_CHOICE_CANCEL``

    Canonical string values of the user's answer to a plan.

- ``PLAN_CHOICE_CHOICES``

    Ordered collection of accepted answers to a plan.

- ``PlanChoice``

    Type alias for ``"continue"``, ``"quick"``, or ``"cancel"``.

- ``ToolPlan``

    The work a tool would do, for the user to confirm.

- ``needs_confirmation``

    Tell whether a plan must be confirmed before it runs.

- ``confirm_plan``

    Trace a plan, ask the user when the policy says so, trace the answer.

- ``ask_choice``

    Ask the user to pick one option, tracing the question and answer.

- ``pack``

    Divide items into parts of about a number of tokens.

- ``ModelSpeed`` and ``read_speed``

    The expected time of model calls, from the estimates of a tool.

- ``number_of`` and ``all_of``

    Words for one and for several in a plan or a progress message.

Examples
--------
>>> from kilin.tools._shared.planning import (
...     CONFIRMATION_WHEN_LARGE, ToolPlan, needs_confirmation
... )
>>> plan = ToolPlan(
...     tool="batch_classify",
...     summary="Classify 120 mentions of MRI.",
...     scope="All indexed files.",
...     items=120,
...     batches=12,
...     batches_to_run=12,
...     estimated_seconds=240.0,
...     quick_items=10,
...     quick_seconds=20.0,
... )
>>> needs_confirmation(CONFIRMATION_WHEN_LARGE, plan, 4)
True

"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Final, Literal, TypeAlias, TypeVar
from uuid import uuid4

if TYPE_CHECKING:
    from kilin.tools._defaults import DefaultValues
    from kilin.tools._contract import ToolContext
    from kilin.trace_logging import TraceSink

__all__ = [
    "CONFIRMATION_ALWAYS",
    "CONFIRMATION_CHOICES",
    "CONFIRMATION_NEVER",
    "CONFIRMATION_WHEN_LARGE",
    "PLAN_CHOICE_CANCEL",
    "PLAN_CHOICE_CHOICES",
    "PLAN_CHOICE_CONTINUE",
    "PLAN_CHOICE_QUICK",
    "ConfirmationPolicy",
    "ModelSpeed",
    "PlanChoice",
    "ToolPlan",
    "all_of",
    "ask_choice",
    "confirm_plan",
    "needs_confirmation",
    "number_of",
    "pack",
    "read_speed",
]

_Item = TypeVar("_Item")

# When a tool that calls the model asks the user before running: always,
# only when its plan has more batches than the tool's ``large_batches``,
# or never.
ConfirmationPolicy: TypeAlias = Literal["always", "when_large", "never"]
CONFIRMATION_ALWAYS: Final[ConfirmationPolicy] = "always"
CONFIRMATION_WHEN_LARGE: Final[ConfirmationPolicy] = "when_large"
CONFIRMATION_NEVER: Final[ConfirmationPolicy] = "never"
CONFIRMATION_CHOICES: Final[tuple[ConfirmationPolicy, ...]] = (
    CONFIRMATION_ALWAYS,
    CONFIRMATION_WHEN_LARGE,
    CONFIRMATION_NEVER,
)

# The user's answer to a plan. The interface mirrors these values.
PlanChoice: TypeAlias = Literal["continue", "quick", "cancel"]
PLAN_CHOICE_CONTINUE: Final[PlanChoice] = "continue"
PLAN_CHOICE_QUICK: Final[PlanChoice] = "quick"
PLAN_CHOICE_CANCEL: Final[PlanChoice] = "cancel"
PLAN_CHOICE_CHOICES: Final[tuple[PlanChoice, ...]] = (
    PLAN_CHOICE_CONTINUE,
    PLAN_CHOICE_QUICK,
    PLAN_CHOICE_CANCEL,
)

# Progress shown while the user decides; the interface shows the same
# words for plans and choices.
_WAITING_FOR_CHOICE: Final[str] = "Waiting for your choice"


@dataclass(frozen=True, slots=True)
class ToolPlan:
    """The work a tool would do, for the user to confirm.

    Attributes
    ----------
    tool: str
        Tool name, such as ``"batch_classify"``.
    summary: str
        One sentence describing the work.
    scope: str
        Which sources are covered and why.
    items: int
        Items to process (for example mentions to classify).
    batches: int
        Model calls needed to process every item.
    batches_to_run: int
        Model calls that would run; fewer than ``batches`` when the
        tool's model-call limit applies.
    estimated_seconds: float
        Approximate duration of ``batches_to_run`` calls.
    quick_items: int
        Items the quick version would process.
    quick_seconds: float
        Approximate duration of the quick version.
    details: tuple[str, ...], optional
        Further lines to show, such as the categories. Defaults to ``()``.
    quick_label: str, optional
        Short name of the quick version, when it is more specific than a
        sample (for example "Exact matches only"). Defaults to ``""``.
    quick_note: str, optional
        One line under ``quick_label`` saying what it covers (for example
        "6 passages mention “XYZ”"). Defaults to ``""``.
    operation: str, optional
        What the user decides on: ``"model"`` for calls of the model, or
        ``"network"`` for bibliographic requests over the internet.
        Defaults to ``"model"``, which ``to_dict()`` leaves out.

    """

    tool: str
    summary: str
    scope: str
    items: int
    batches: int
    batches_to_run: int
    estimated_seconds: float
    quick_items: int
    quick_seconds: float
    details: tuple[str, ...] = ()
    quick_label: str = ""
    quick_note: str = ""
    operation: str = "model"

    def to_dict(self) -> dict[str, object]:
        """Return the plan as JSON-compatible data.

        Returns
        -------
        dict[str, object]
            Every attribute by name, with ``details`` as a list.

        """

        data = asdict(self)
        data["details"] = list(self.details)
        if self.operation == "model":
            data.pop("operation")
        return data


def number_of(number: int, noun: str) -> str:
    """Write a number with its noun in a plan or a progress message.

    Parameters
    ----------
    number: int
        The number.
    noun: str
        The noun for one, whose plural ends in "s".

    Returns
    -------
    str
        "1 indexed file" or "3 indexed files".

    """

    return f"{number} {noun}{'' if number == 1 else 's'}"


def all_of(number: int, noun: str) -> str:
    """Name everything of a kind in a plan.

    Parameters
    ----------
    number: int
        How many there are.
    noun: str
        The noun for one, whose plural ends in "s".

    Returns
    -------
    str
        "the only indexed file" or "all 3 indexed files".

    """

    return (f"the only {noun}" if number == 1
            else f"all {number_of(number, noun)}")


def needs_confirmation(
    policy: ConfirmationPolicy, plan: ToolPlan, large_batches: int
) -> bool:
    """Tell whether a plan must be confirmed before it runs.

    Parameters
    ----------
    policy: ConfirmationPolicy
        ``always``, ``when_large``, or ``never``.
    plan: ToolPlan
        The plan.
    large_batches: int
        With ``when_large``, plans with more model calls than this ask.

    Returns
    -------
    bool
        True when the user should be asked; plans without items never ask.

    """

    if plan.items == 0 or policy == CONFIRMATION_NEVER:
        return False

    if policy == CONFIRMATION_ALWAYS:
        return True

    return plan.batches_to_run > large_batches


def confirm_plan(
    plan: ToolPlan,
    policy: ConfirmationPolicy,
    large_batches: int,
    context: ToolContext,
) -> tuple[PlanChoice, bool]:
    """Trace a plan, ask the user when the policy says so, trace the answer.

    Parameters
    ----------
    plan: ToolPlan
        The plan.
    policy: ConfirmationPolicy
        The tool's confirmation policy.
    large_batches: int
        The tool's threshold for ``when_large``.
    context: ToolContext
        KíLín's services; ``context.confirm`` asks the user.

    Returns
    -------
    tuple[PlanChoice, bool]
        The choice (``continue`` when nobody was asked; anything unexpected
        becomes ``cancel``) and whether the user was asked.

    """

    trace = context.trace
    interaction_id = uuid4().hex
    asked = context.confirm is not None and needs_confirmation(
        policy, plan, large_batches
    )
    trace.emit(
        "tool.plan.proposed",
        component="tool",
        data={
            **plan.to_dict(), "interaction_id": interaction_id,
            "choices": list(PLAN_CHOICE_CHOICES), "asked": asked,
            "policy": policy,
        },
        turn_id=context.trace_turn_id,
    )
    choice: PlanChoice = PLAN_CHOICE_CONTINUE
    answer = None
    if asked:
        try:
            context.progress(_WAITING_FOR_CHOICE, plan=plan.to_dict())
            answer = context.confirm(plan)
            choice = (
                answer if answer in PLAN_CHOICE_CHOICES else PLAN_CHOICE_CANCEL
            )
        except BaseException as error:
            trace.emit(
                "tool.plan.failed", component="tool", status="failed",
                data={"interaction_id": interaction_id,
                      "error_type": type(error).__name__,
                      "message": str(error)},
                turn_id=context.trace_turn_id,
            )
            raise

    trace.emit(
        "tool.plan.decided",
        component="tool",
        data={
            "interaction_id": interaction_id,
            "choice": choice, "asked": asked, "policy": policy,
            "response": answer,
        },
        turn_id=context.trace_turn_id,
    )

    return choice, asked


def ask_choice(
    question: str, options: tuple[str, ...], context: ToolContext
) -> int | None:
    """Ask the user to pick one option, tracing the question and answer.

    Parameters
    ----------
    question: str
        What to ask, such as "Which paper should I turn into a research
        briefing?".
    options: tuple[str, ...]
        The options, shown as buttons.
    context: ToolContext
        KíLín's services; ``context.choose`` asks the user.

    Returns
    -------
    int | None
        The chosen option's index; None when the user cancels, the answer
        is not an option, or nobody can be asked (``context.choose`` is
        None).

    """

    def notify() -> None:
        """Display the question and options before waiting for the choice."""
        context.progress(
            _WAITING_FOR_CHOICE,
            choice={"question": question, "options": list(options)},
        )

    return _record_choice(
        question, options, context.choose, notify,
        trace=context.trace, turn_id=context.trace_turn_id,
        prefix="tool.choice", component="tool", allow_cancel=True,
    )


def _record_choice(
    question: str,
    options: tuple[str, ...],
    choose: Callable[[str, tuple[str, ...]], int | None] | None,
    notify: Callable[[], None],
    *,
    trace: TraceSink,
    turn_id: str | None,
    prefix: str,
    component: str,
    allow_cancel: bool,
) -> int | None:
    """Record one routing or tool choice at the actual callback boundary.

    Parameters
    ----------
    question: str
        Prompt shown to the caller.
    options: tuple[str, ...]
        Ordered option labels shown to the caller.
    choose: Callable[[str, tuple[str, ...]], int | None] | None
        Asks the user, as ``ToolContext.choose``; None when nobody can be
        asked.
    notify: Callable[[], None]
        Shows the question before the user is asked.
    trace: TraceSink
        Owning conversation trace.
    turn_id: str | None
        Correlation identifier of the active turn.
    prefix: str
        Event namespace for routing or tool choices.
    component: str
        Emitting subsystem.
    allow_cancel: bool
        Whether the displayed prompt offers an explicit cancellation option.

    Returns
    -------
    int | None
        Valid selected index, or None when no option was selected.

    Notes
    -----
    Store the label as well as the position; replay must match the meaning,
    not reuse the original position. A proposal without a terminal record
    is incomplete. Automatic fallbacks are not user responses.

    """

    interaction_id = uuid4().hex
    asked = choose is not None and bool(options)
    trace.emit(
        f"{prefix}.proposed", component=component,
        data={
            "interaction_id": interaction_id, "question": question,
            "options": list(options), "asked": asked,
            "allow_cancel": allow_cancel,
        },
        turn_id=turn_id,
    )
    index = None
    answer = None
    if asked:
        try:
            notify()
            answer = choose(question, options)
            if type(answer) is int and 0 <= answer < len(options):
                index = answer
        except BaseException as error:
            trace.emit(
                f"{prefix}.failed", component=component, status="failed",
                data={"interaction_id": interaction_id,
                      "error_type": type(error).__name__,
                      "message": str(error)},
                turn_id=turn_id,
            )
            raise
    trace.emit(
        f"{prefix}.decided", component=component,
        data={
            "interaction_id": interaction_id, "index": index,
            "asked": asked, "response": answer,
            "selected_option": options[index] if index is not None else None,
        },
        turn_id=turn_id,
    )
    return index


def pack(
    items: Iterable[_Item], tokens: Callable[[_Item], int], limit: int,
) -> list[list[_Item]]:
    """Divide items into parts of about a number of tokens.

    Parameters
    ----------
    items: Iterable[object]
        The items, which stay in their order.
    tokens: Callable[[object], int]
        Estimated tokens of an item.
    limit: int
        Most tokens of a part. An item that is larger gets a part of its
        own.

    Returns
    -------
    list[list[object]]
        The parts, none of them empty.

    """

    parts: list[list[_Item]] = []
    used = 0
    for item in items:
        size = tokens(item)
        if parts and used + size <= limit:
            parts[-1].append(item)
            used += size
        else:
            parts.append([item])
            used = size
    return parts


@dataclass(frozen=True, slots=True)
class ModelSpeed:
    """How fast a model works, for the time that a plan expects.

    The packaged values are those of an 8B model in 4 bits on Apple silicon.
    A larger model is slower, so a plan says "about".

    Attributes
    ----------
    call_seconds: float
        Time that every call takes, whatever its size.
    prompt_tokens: float
        Tokens of a prompt that are read in a second.
    reply_tokens: float
        Tokens of a reply that are written in a second.

    """

    call_seconds: float
    prompt_tokens: float
    reply_tokens: float

    def seconds(
        self, prompt: float, reply: float = 0, *, calls: int = 1,
    ) -> float:
        """Return the expected time of model calls.

        Parameters
        ----------
        prompt: float
            Tokens of their prompts together.
        reply: float, optional
            Tokens of their replies together. Defaults to 0.
        calls: int, optional
            Number of calls. Defaults to 1.

        Returns
        -------
        float
            Seconds, for a plan and never as a limit.

        """

        return (
            calls * self.call_seconds
            + prompt / self.prompt_tokens
            + reply / self.reply_tokens
        )


def read_speed(estimates: DefaultValues) -> ModelSpeed:
    """Read the speed from the section ``ESTIMATES`` of a tool's defaults.

    Parameters
    ----------
    estimates: DefaultValues
        The section, with ``CALL_SECONDS``, ``PROMPT_TOKENS_PER_SECOND`` and
        ``REPLY_TOKENS_PER_SECOND``.

    Returns
    -------
    ModelSpeed
        The speed.

    """

    return ModelSpeed(
        estimates.number("CALL_SECONDS", 0, 1e9),
        estimates.number("PROMPT_TOKENS_PER_SECOND", 0.001, 1e9),
        estimates.number("REPLY_TOKENS_PER_SECOND", 0.001, 1e9),
    )
