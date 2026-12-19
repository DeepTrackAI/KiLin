"""Compose request-local behavioral instructions for answering model calls.

Project and intent configuration remains responsible for resolution. The
coordinator captures the resolved text after routing, and tools explicitly
opt in for substantive processing. Technical task instructions remain
intact, independently of behavioral customization.

Key Features
------------

- **Request isolation**

    Immutable resolved text, without access to project state or models.

- **Deterministic composition**

    Project instructions precede intent instructions and local task
    requirements; blank layers are omitted.

Module Structure
----------------

- ``InstructionContext``

    Resolved behavioral instructions and their composition.

Examples
--------
>>> InstructionContext("Use neutral language.", "Report facts.").compose()
'Use neutral language.\\n\\nReport facts.'

"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["InstructionContext"]


@dataclass(frozen=True, slots=True)
class InstructionContext:
    """Hold the effective behavioral instructions for one request.

    Attributes
    ----------
    project: str
        Resolved project system prompt. Defaults to empty text.
    intent: str
        Resolved selected intent system prompt. Defaults to empty text.

    """

    project: str = ""
    intent: str = ""

    def compose(self, local: str = "") -> str:
        """Combine behavioral and optional task-specific instructions.

        Parameters
        ----------
        local: str, optional
            System prompt owned by the model-call operation. Defaults to
            empty text for ordinary answering.

        Returns
        -------
        str
            Instructions in project, intent, task order, with technical
            output requirements distinguished from behavioral constraints.

        """

        layers = [text for text in (self.project, self.intent)
                  if text.strip()]
        if not layers:
            return local
        if local.strip():
            layers.extend((
                "Apply the behavioral instructions above to the task "
                "below. Preserve the task's required output format and "
                "technical requirements, including for intermediate "
                "results.",
                local,
            ))
        return "\n\n".join(layers)
