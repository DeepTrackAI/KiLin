"""Tell which answers were replaced and whether another one can come out.

The last answer of a conversation can be regenerated: its question is asked
again, and the new answer takes the place of the earlier one. The earlier one
is not deleted and keeps its number. The new turn names it, and from then on
later questions do not use it: it is no history, and neither the router nor
the conversation memory reads it.

Everything that reads saved turns takes this rule from here. Nothing is
written to the replaced turn. A branch that ends with it therefore has it as
an ordinary answer again.

Key Features
------------
- One rule for replaced answers, for saved records and loaded turns alike.
- A new answer is only offered if it can differ: something in the earlier one
  was random, it depended on a decision of the user, or a setting is another
  one now.

Module Structure
----------------
- ``REPLACES_FIELD``, ``replaced_turns``, ``check_replacements``

    How a turn names the one that it replaces, and which turns are replaced.

- ``Regeneration``, ``SettingChange``, ``compare_answer_settings``

    Whether regenerating an answer can give another one, and why.

- ``RegenerationRefused``

    An answer that cannot be regenerated, or need not be.

Examples
--------
>>> from kilin.regeneration import REPLACES_FIELD, replaced_turns
>>> replaced_turns([{}, {REPLACES_FIELD: "0123"}, {}])
frozenset({1})

"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

__all__ = [
    "REPLACES_FIELD",
    "Regeneration",
    "RegenerationRefused",
    "SettingChange",
    "check_replacements",
    "compare_answer_settings",
    "replaced_turns",
]

# The parameter of a saved turn that names the turn it replaces.
REPLACES_FIELD: Final[str] = "replaces_turn_uuid"

# What can change between two answers to one question, as a turn saves it.
_SETTINGS: Final[tuple[str, ...]] = (
    "chat_model", "retrieval_count", "thinking", "temperature",
    "max_new_tokens", "project_behavior_revision", "source_index_generation",
)
# Intents of the answers that KíLín writes without a model, whatever the
# settings are: from saved turns, and to confirm what it remembers.
_WITHOUT_MODEL: Final[frozenset[str]] = frozenset((
    "about_the_chat", "remembering",
))

_REASONS: Final[dict[str, str]] = {
    "no_answer": "There is no answer to regenerate.",
    "not_last": (
        "Only the last answer of a conversation can be regenerated. Branch "
        "the conversation after an earlier answer first."
    ),
    "same_answer": (
        "The answer would be the same: nothing in it was random, and no "
        "setting has changed since."
    ),
}


def replaced_turns(
    parameters: Iterable[Mapping[str, object]],
) -> frozenset[int]:
    """Find the turns of a conversation that a later one replaced.

    Parameters
    ----------
    parameters: Iterable[Mapping[str, object]]
        Saved parameters of all turns of one conversation, in their order.

    Returns
    -------
    frozenset[int]
        One-based positions. Only a last answer can be regenerated, so each
        is the turn directly before the one that names it.

    """

    return frozenset(
        number for number, values in enumerate(parameters)
        if number and values.get(REPLACES_FIELD) is not None
    )


def check_replacements(turns: Sequence[Mapping[str, object]]) -> None:
    """Require that every turn which replaces another one names the last.

    Parameters
    ----------
    turns: Sequence[Mapping[str, object]]
        Saved turns of one conversation. Each has already been validated by
        itself.

    Raises
    ------
    ValueError
        If a turn names any other turn than the one before it, or that one
        has another question.

    """

    previous: Mapping[str, object] | None = None
    for turn in turns:
        named = turn["parameters"].get(REPLACES_FIELD)
        if named is not None and (
            previous is None
            or named != previous["conversation_turn_uuid"]
            or turn["question"] != previous["question"]
        ):
            raise ValueError(
                "The saved conversation has an invalid replaced turn."
            )
        previous = turn


@dataclass(frozen=True, slots=True)
class SettingChange:
    """One setting that differs from the one an answer was made with.

    Attributes
    ----------
    setting: str
        Its name in the parameters of a saved turn. ``model_settings`` stands
        for the settings of the answering model in the project, and
        ``remembered`` for what the user asked to remember.
    before: object
        Value of the saved answer, or None if it has none.
    after: object
        Value that a new answer would use, or None.

    """

    setting: str
    before: object
    after: object


@dataclass(frozen=True, slots=True)
class Regeneration:
    """Whether the last answer can be regenerated with another outcome.

    Attributes
    ----------
    turn_uuid: str | None
        Identity of the last answer, or None in an empty conversation.
    random: bool
        Whether chance had a part in it: a model call was sampled, or a tool
        chose something at random. An answer from before KíLín saved this
        counts as random.
    asked_user: bool
        Whether it depended on a decision of the user, such as a plan.
    changes: tuple[SettingChange, ...]
        Settings that differ now.

    """

    turn_uuid: str | None
    random: bool = False
    asked_user: bool = False
    changes: tuple[SettingChange, ...] = ()

    @property
    def reason(self) -> str | None:
        """Why the answer is not regenerated, or None if it can be.

        ``no_answer`` or ``same_answer``. ``RegenerationRefused`` has the
        words for it.

        """

        if self.turn_uuid is None:
            return "no_answer"
        if self.random or self.asked_user or self.changes:
            return None
        return "same_answer"


class RegenerationRefused(ValueError):
    """An answer is not regenerated; nothing was changed.

    Attributes
    ----------
    reason: str
        ``no_answer``, ``not_last`` or ``same_answer``.

    """

    def __init__(self, reason: str) -> None:
        """Explain one reason.

        Parameters
        ----------
        reason: str
            ``no_answer``, ``not_last`` or ``same_answer``.

        """

        self.reason = reason
        super().__init__(_REASONS[reason])


def compare_answer_settings(
    turn_uuid: str,
    saved: Mapping[str, object],
    current: Mapping[str, object],
) -> Regeneration:
    """Compare what an answer was made with and what a new one would use.

    Parameters
    ----------
    turn_uuid: str
        Identity of the saved answer.
    saved: Mapping[str, object]
        Its parameters.
    current: Mapping[str, object]
        Parameters that a new answer would start with, of the same form.

    Returns
    -------
    Regeneration
        Whether a new answer can differ, and why.

    """

    if saved.get("intent") in _WITHOUT_MODEL:
        return Regeneration(turn_uuid)
    changes = [
        SettingChange(name, saved.get(name), current.get(name))
        for name in _SETTINGS if saved.get(name) != current.get(name)
    ]
    # Only the answering model's own settings matter.
    models = tuple(
        (values.get("llm_settings") or {}).get(current.get("chat_model"))
        or {} for values in (saved, current)
    )
    if models[0] != models[1]:
        changes.append(SettingChange("model_settings", *models))
    # So does what the user asked to remember, as far as it was given.
    given = tuple(
        list((values.get("remembered") or {}).get("given") or ())
        for values in (saved, current)
    )
    if given[0] != given[1]:
        changes.append(SettingChange("remembered", *given))
    return Regeneration(
        turn_uuid,
        random=bool(
            saved.get("sampled_calls") or saved.get("random_choices")
            or "sampled_calls" not in saved
        ),
        asked_user=bool(saved.get("asked_user")),
        changes=tuple(changes),
    )
