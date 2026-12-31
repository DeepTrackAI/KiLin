"""Provide independent answering fixtures for routing and side replies.

The fake chat preserves mutable conversation state and observes explicit
model calls without loading model weights. Minimal turns serve history and
citation tests without constructing a complete persisted conversation.

"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from kilin.chat import ASSISTANT_ROLE, SYSTEM_ROLE, USER_ROLE
from kilin.rag import Evidence


def _turn(
    question: str,
    answer: str,
    citations: tuple[int, ...] = (1,),
    *,
    intent: str | None = None,
) -> SimpleNamespace:
    """Construct an earlier turn without a model or retrieval index.

    Parameters
    ----------
    question: str
        User question retained for the conversation.
    answer: str
        Model answer, possibly containing numbered citations.
    citations: tuple[int, ...], optional
        Evidence citation numbers. Defaults to ``(1,)``.
    intent: str | None, optional
        Stored intent identifier. Small talk is saved with the properties of
        that intent, as in a session. Defaults to ``None``.

    Returns
    -------
    SimpleNamespace
        Minimal turn with question, answer, evidence, and parameters.

    """

    evidence = tuple(
        Evidence(number, Path(f"src/file{number}.py"), 1, 2, "fit", "text")
        for number in citations
    )
    parameters = {"intent": intent} if intent is not None else {}
    if intent == "small_talk":
        parameters.update(
            intent_history_policy="none", intent_retrieval_mode="none",
            intent_tool_used=False)
    return SimpleNamespace(
        question=question,
        answer=answer,
        evidence=evidence,
        parameters=parameters,
    )


class _FakeChat:
    """Simulate side replies while retaining mutable conversation state.

    Attributes
    ----------
    messages: list[dict[str, str]]
        In-memory chat history, including the original system instruction.
    thinking: bool
        Current generation setting.
    temperature: float
        Current sampling temperature.
    response: str
        Text returned by the fake reply operation.
    reply_error: Exception | None
        Error raised instead of generating a reply, when supplied.
    observations: list[dict[str, object]]
        State and arguments captured at the time of each reply.

    """

    model_id = "chat-model"
    max_new_tokens: int | None = 8192
    last_finish_reason: str | None = None
    repetition: tuple = ()
    _last_prompt_opens_thinking = False

    def __init__(
        self,
        *,
        response: str = "<think>draft</think>Final reply.",
        reply_error: Exception | None = None,
    ) -> None:
        """Initialize a fake chat with nondefault generation settings.

        Parameters
        ----------
        response: str, optional
            Generated text. Defaults to a reply with a thinking block.
        reply_error: Exception | None, optional
            Exception raised by ``reply``. Defaults to ``None``.

        """

        self.messages = [
            {"role": SYSTEM_ROLE, "content": "Original instructions"},
            {"role": USER_ROLE, "content": "Earlier question"},
            {"role": ASSISTANT_ROLE, "content": "Earlier answer"},
        ]
        self.thinking = True
        self.temperature = 0.6
        self.response = response
        self.reply_error = reply_error
        self.observations: list[dict[str, object]] = []

    def restore_history(self, messages: list[dict[str, str]]) -> None:
        """Copy replacement messages to the mutable conversation state.

        Parameters
        ----------
        messages: list[dict[str, str]]
            Replacement chat messages.

        """

        self.messages = [dict(message) for message in messages]

    def configure_generation(self, settings: dict[str, object]) -> None:
        """Apply the generation settings supplied by ``side_reply``.

        Parameters
        ----------
        settings: dict[str, object]
            Settings containing thinking and temperature.

        """

        self.thinking = bool(settings["thinking"])
        self.temperature = float(settings["temperature"])

    def generate(
        self,
        messages,
        *,
        max_new_tokens=None,
        thinking=None,
        temperature=None,
        inherit_sampling=True,
        sampling=None,
        token_callback=None,
        language_context=(),
    ):
        """Observe explicit call inputs without mutating configured state."""

        self.observations.append(
            {
                "message": messages[-1]["content"],
                "max_new_tokens": max_new_tokens,
                "thinking": self.thinking if thinking is None else thinking,
                "temperature": (
                    self.temperature if temperature is None else temperature
                ),
                "history": [dict(item) for item in messages[:-1]],
                "token_callback": token_callback,
                "language_context": language_context,
                "inherit_sampling": inherit_sampling,
                "sampling": sampling,
            }
        )
        if self.reply_error is not None:
            raise self.reply_error
        if token_callback is not None:
            token_callback(self.response)
        result = SimpleNamespace(
            text=self.response,
            finish_reason=self.last_finish_reason,
            repetition=self.repetition,
            prompt_opens_thinking=self._last_prompt_opens_thinking,
        )
        self.last_result = result
        return result
