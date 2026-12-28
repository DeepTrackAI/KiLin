"""Replay only recorded user responses to live interactive prompts.

Key Features
------------
- Match a selected option by its unique label rather than its old index.
- Require compatible confirmation plans and consume responses in order.
- Strictly refuse new, changed, missing, cancelled or ambiguous responses.
- Optionally record diagnostic interventions for local model plans and for
  options whose label changed only in its trailing annotation.

Module Structure
----------------
- ``InteractionReplay`` implements the synchronous engine command callback.

Examples
--------
>>> from kilin.system_testing import Experiment
>>> # Experiment("workspaces/010_original").replay()

"""

from __future__ import annotations

from collections import deque
from copy import deepcopy
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .timeline import TimelineOperation

__all__ = []

# Option labels read "name (annotation)": a document's reason ("best match
# for the question") or a template's ID. Only the last trailing group is an
# annotation, so "Smith (2020).pdf (in this project)" keeps its year.
_ANNOTATION = re.compile(r" \([^()]*\)$")


def _option_name(label: str) -> str:
    """Return an option label without its trailing parenthesized annotation.

    Parameters
    ----------
    label: str
        Displayed option label, such as
        ``tiunn26braph2.pdf (best match for the question)``.

    Returns
    -------
    str
        The label's name, such as ``tiunn26braph2.pdf``; a label without
        a trailing annotation is returned unchanged.

    """
    return _ANNOTATION.sub("", label)


def validate_interaction_policy(policy: str) -> None:
    """Reject unsupported replay interaction policies before execution.

    Parameters
    ----------
    policy: str
        Requested interaction policy, either strict or diagnostic.

    Raises
    ------
    ValueError
        If the requested policy is unsupported.

    """
    if policy not in ("strict", "diagnostic"):
        raise ValueError("Choose strict or diagnostic interaction policy.")


class _InteractionMismatch(RuntimeError):
    """Distinguish a semantic interaction mismatch from engine errors."""


class InteractionReplay:
    """Consume recorded user responses in the scope of one question.

    Parameters
    ----------
    policy: str, optional
        Strict matching by default. Diagnostic mode can answer an
        unmatched local model plan with the recorded choice for the same
        tool, or continue without one, and select the one live option
        with the recorded option's name when only its annotation changed;
        it never invents other option selections or approves unmatched
        network plans.

    """

    def __init__(self, policy: str = "strict") -> None:
        """Initialize an empty interaction queue.

        Parameters
        ----------
        policy: str, optional
            Interaction policy. Defaults to strict matching.

        Raises
        ------
        ValueError
            If the policy is neither strict nor diagnostic.

        """
        validate_interaction_policy(policy)
        self.policy = policy
        self._expected = deque()
        self._prompt = None
        self.failure: str | None = None
        self.differences: list[tuple[str, object, object]] = []

    def begin(self, op: TimelineOperation) -> None:
        """Extract only actual user responses, correlated by interaction ID.

        Parameters
        ----------
        op: TimelineOperation
            Validated reference question and its diagnostics.

        """
        self._expected.clear()
        self._prompt = None
        self.failure = None
        self.differences.clear()
        decisions = {
            e.details["interaction_id"]: e.details
            for e in op.matching("tool.plan.decided", "tool.choice.decided",
                                 "routing.choice.decided")
        }
        for event in op.matching("tool.plan.proposed", "tool.choice.proposed",
                                 "routing.choice.proposed"):
            if event.details["asked"]:
                self._expected.append((
                    event.event_type, event.details,
                    decisions[event.details["interaction_id"]],
                ))

    def observe(self, event: dict) -> None:
        """Capture the actual prompt sent before a synchronous callback.

        Parameters
        ----------
        event: dict
            Ordinary headless engine event.

        Raises
        ------
        _InteractionMismatch
            If a prompt is still waiting for its answer.

        """
        if event.get("event") != "answer_phase":
            return
        for kind in ("plan", "choice"):
            if kind in event:
                if self._prompt is not None:
                    self._fail("Overlapping interactive prompts.")
                self._prompt = (kind, event[kind])

    def _fail(self, message: str) -> None:
        """Record a divergence even if the engine catches the exception.

        Parameters
        ----------
        message: str
            Precise mismatch explanation.

        Raises
        ------
        _InteractionMismatch
            Always.

        """
        self.failure = message
        raise _InteractionMismatch(message)

    def read_command(self) -> dict:
        """Return the recorded semantic response to the current prompt.

        Returns
        -------
        dict
            Ordinary GUI protocol choice command with the live index.

        Raises
        ------
        _InteractionMismatch
            If no recorded response fits, and the policy does not allow to go
            on.

        """
        if self.failure:
            self._fail(self.failure)
        if self._prompt is None:
            self._fail("Unexpected interaction; no matching user response.")
        kind, live = self._prompt
        self._prompt = None
        try:
            return self._recorded_command(kind, live)
        except _InteractionMismatch as error:
            if (self.policy != "diagnostic" or kind != "plan"
                    or live.get("operation", "model") != "model"):
                raise
            response = {"action": "plan_choice",
                        "choice": self._diagnostic_choice(live)}
            self._intervention(str(error), kind, live, response)
            self.failure = None
            return response

    def _diagnostic_choice(self, live: dict) -> str:
        """Return the response to a local plan that does not match.

        A changed plan still serves the same question: a user who chose
        the quick answer of this tool keeps it. Every plan offers one; a
        plan without a ``quick_label`` shows it as a sample. A plan of a
        tool the user was not asked about continues, and so does one for
        which only a network plan of the tool was answered.

        Parameters
        ----------
        live: dict
            Actual local model plan.

        Returns
        -------
        str
            ``quick`` or ``continue``.

        """
        for prefix, original, decision in self._expected:
            if (prefix == "tool.plan.proposed"
                    and original.get("tool") == live.get("tool")
                    and original.get("operation", "model") == "model"):
                return ("quick" if decision["choice"] == "quick"
                        else "continue")
        return "continue"

    def _intervention(self, reason: str, kind: str, prompt: dict | None,
                      response: dict | None) -> None:
        """Record a synthetic response and quarantine remaining decisions.

        Parameters
        ----------
        reason: str
            Why strict matching failed.
        kind: str
            Live prompt kind, or unconsumed for absent recorded prompts.
        prompt: dict | None
            Actual live proposal, if any.
        response: dict | None
            Explicit synthetic command, if any.

        """
        remaining = [
            {"kind": prefix, "proposal": original, "decision": decision}
            for prefix, original, decision in self._expected
        ]
        self.differences.append(("interaction.diagnostic",
                                 deepcopy(remaining), {
                                     "reason": reason, "kind": kind,
                                     "prompt": deepcopy(prompt),
                                     "response": deepcopy(response),
                                 }))
        # After a changed interaction, never reuse remaining approvals from
        # this question against potentially unrelated subsequent prompts.
        self._expected.clear()

    def _recorded_command(self, kind: str, live: dict) -> dict:
        """Match a live prompt with the next recorded semantic response.

        Parameters
        ----------
        kind: str
            Live prompt kind, either plan or choice.
        live: dict
            Actual live proposal to match.

        Returns
        -------
        dict
            GUI protocol command for the matching recorded response.

        Raises
        ------
        _InteractionMismatch
            If the prompt is not the recorded one.

        """
        if not self._expected:
            self._fail("Unexpected interaction; no matching user response.")
        prefix, original, decision = self._expected[0]
        if prefix == "tool.plan.proposed":
            if kind != "plan":
                self._fail("Expected a tool plan, not an option question.")
            # Counts and timing estimates can vary. Scope and action meaning
            # must agree, especially for a recorded network approval.
            fields = ("tool", "summary", "scope", "details")
            if (any(original.get(key) != live.get(key) for key in fields)
                    or original.get("operation", "model") !=
                    live.get("operation", "model")):
                self._fail("Tool plan scope or meaning changed.")
            choice = decision["choice"]
            if choice not in ("continue", "quick"):
                self._fail("No recorded affirmative plan response.")
            if choice == "quick" and any(
                original.get(key) != live.get(key)
                for key in ("quick_label", "quick_note")
            ):
                self._fail("Quick-plan meaning changed.")
            for key in ("items", "batches", "batches_to_run", "quick_items"):
                if original.get(key) != live.get(key):
                    if live.get("operation") == "network":
                        self._fail("Network approval scope changed.")
                    self.differences.append((
                        f"plan.{key}", original.get(key), live.get(key)
                    ))
        else:
            if (kind != "choice" or original["question"] !=
                    live.get("question") or original["allow_cancel"] !=
                    live.get("allow_cancel", True)):
                self._fail("Interactive question or choice scope changed.")
            label = decision["selected_option"]
            options = live.get("options", [])
            if not isinstance(options, list):
                self._fail(f"Recorded choice is missing or ambiguous: {label}")
            if options.count(label) == 1:
                index = options.index(label)
            else:
                index = self._renamed_option(prefix, original, decision,
                                             options, live)
            choice = f"option:{index}"
            if original["options"] != options:
                self.differences.append(("choice.options", original["options"],
                                         options))
        self._expected.popleft()
        return {"action": "plan_choice", "choice": choice}

    def _renamed_option(self, prefix: str, original: dict, decision: dict,
                        options: list, live: dict) -> int:
        """Select a recorded option whose annotation alone changed.

        Only diagnostic replay matches by name: the one live option whose
        label, without its trailing annotation, equals the recorded one
        (``tiunn26braph2.pdf (best match for the question)`` and
        ``tiunn26braph2.pdf (in this project)``). The selection is recorded
        as an intervention. The decision itself is unchanged, so unlike a
        continued plan it keeps the question's remaining recorded responses.

        Parameters
        ----------
        prefix: str
            Recorded proposal event type.
        original: dict
            Recorded proposal.
        decision: dict
            Recorded decision with the selected label.
        options: list
            Live option labels.
        live: dict
            Actual live prompt.

        Returns
        -------
        int
            Index of the live option with the recorded name.

        Raises
        ------
        _InteractionMismatch
            In strict replay, or when the recorded label is repeated or no
            single live option has its name.

        """
        label = decision["selected_option"]
        name = _option_name(label)
        matches = [index for index, option in enumerate(options)
                   if isinstance(option, str) and _option_name(option) == name]
        if (self.policy != "diagnostic" or label in options
                or len(matches) != 1):
            self._fail(f"Recorded choice is missing or ambiguous: {label}")
        index = matches[0]
        self.differences.append(("interaction.diagnostic", [{
            "kind": prefix, "proposal": deepcopy(original),
            "decision": deepcopy(decision),
        }], {
            "reason": (f"Option label changed; selected by name: {label} "
                       f"→ {options[index]}."),
            "kind": "choice", "prompt": deepcopy(live),
            "response": {"action": "plan_choice",
                         "choice": f"option:{index}"},
        }))
        return index

    def finish(self) -> None:
        """Reject a question that did not consume its exact user responses.

        Raises
        ------
        _InteractionMismatch
            If a prompt or a recorded response is left. In diagnostic replay, a
            response that is left is recorded as an intervention.

        """
        if self.failure:
            self._fail(self.failure)
        if self._prompt is not None:
            self._fail("Recorded interaction was not reproduced.")
        if self._expected:
            if self.policy != "diagnostic":
                self._fail("Recorded interaction was not reproduced.")
            self._intervention("Recorded interaction was not reproduced.",
                               "unconsumed", None, None)
