"""Validate model completion before treating generated text as a result.

A model can emit nonempty text while exhausting its output budget inside a
thinking block. Completion is therefore separate from text availability.
This dependency-free module is shared by chat, answering and tools so that
an incomplete model reply cannot silently become an empty search result.

Key Features
------------

- **Explicit failures**

    Carry a machine-readable reason and the backend's finish reason.

- **Final-content checks**

    Reject budget exhaustion, unfinished thinking and missing final text.

- **No extra inference**

    Validate the existing reply without retries or additional model calls.

Module Structure
----------------

- ``IncompleteModelResponse``

    An operation has no complete, usable model result.

- ``GenerationCancelled``

    The user stopped the answer before the model finished.

- ``extract_thinking``, ``strip_thinking`` and ``thinking_is_open``

    Separate final text from model-specific thinking delimiters.

- ``require_complete_reply``

    Check completion before a tool consumes or publishes generated text.

Examples
--------
>>> from kilin._model_completion import require_complete_reply
>>> require_complete_reply("<think>Check</think>Result", "stop")
>>> require_complete_reply("NONE", "stop")

"""

from __future__ import annotations

import re

__all__ = [
    "GenerationCancelled",
    "IncompleteModelResponse",
    "extract_thinking",
    "require_complete_reply",
    "strip_thinking",
    "thinking_is_open",
]


class GenerationCancelled(BaseException):
    """Report that the user stopped the answer before the model finished.

    It derives from ``BaseException`` so that handlers turning ordinary
    errors into answers or notes never mistake a Stop for a result; callers
    that end an answer on Stop catch it by name.

    """


class IncompleteModelResponse(RuntimeError):
    """Report a model reply that must not be interpreted as a result.

    Parameters
    ----------
    message: str
        Human-readable description of the rejected generation.
    reason: str
        Machine-readable failure category.
    finish_reason: str | None, optional
        Backend termination reason. Defaults to ``None``.
    raw_text: str, optional
        Rejected model response. Defaults to ``""``.

    Attributes
    ----------
    reason: str
        Machine-readable failure category, such as ``token_limit``,
        ``unfinished_thinking``, ``empty_answer`` or ``invalid_output``.
    finish_reason: str | None
        Backend termination reason, when available.
    raw_text: str
        Reply for diagnostics and streaming cleanup, possibly prefixed
        with a reconstructed thinking opener. Never use it as a successful
        answer or as evidence of a negative result.

    """

    reason: str
    finish_reason: str | None
    raw_text: str

    def __init__(
        self,
        message: str,
        *,
        reason: str,
        finish_reason: str | None = None,
        raw_text: str = "",
    ) -> None:
        """Initialize a failure without discarding its generation status.

        Parameters
        ----------
        message: str
            Human-readable explanation of the failed check.
        reason: str
            Stable diagnostic category.
        finish_reason: str | None, optional
            Backend termination reason. Defaults to ``None``.
        raw_text: str, optional
            Rejected text, possibly with a reconstructed thinking opener.
            Defaults to ``""``.

        """

        super().__init__(message)
        self.reason = reason
        self.finish_reason = (
            finish_reason if isinstance(finish_reason, str) else None
        )
        self.raw_text = raw_text

    def to_dict(self) -> dict[str, object]:
        """Return safe completion metadata, without the raw model text.

        Returns
        -------
        dict[str, object]
            JSON-compatible failure status for traces and saved turns.

        """

        return {
            "status": "incomplete",
            "reason": self.reason,
            "finish_reason": self.finish_reason,
            "message": str(self),
        }


def extract_thinking(text: str) -> str:
    """Extract model thinking while leaving the original reply untouched.

    Parameters
    ----------
    text: str
        Model output, including possible thinking delimiters.

    Returns
    -------
    str
        Thinking text, or an empty string when there is none. Supports
        multiple blocks and a closing tag opened by the chat template.

    """

    raw = str(text)
    parts: list[str] = []
    first_close = raw.find("</think>")
    first_open = raw.find("<think>")
    if first_close != -1 and (first_open == -1 or first_close < first_open):
        parts.append(raw[:first_close])
        raw = raw[first_close + len("</think>"):]

    for match in re.finditer(r"<think>(.*?)</think>", raw, flags=re.S):
        parts.append(match.group(1))

    last_open = raw.rfind("<think>")
    last_close = raw.rfind("</think>")
    if last_open > last_close:
        parts.append(raw[last_open + len("<think>"):])

    return "\n\n".join(part.strip() for part in parts if part.strip())


def strip_thinking(text: str) -> str:
    """Remove thinking blocks, including one opened by the chat template.

    Parameters
    ----------
    text: str
        Generated model output.

    Returns
    -------
    str
        Final text with surrounding whitespace removed.

    """

    text = re.sub(r"<think>.*?</think>", "", str(text), flags=re.S)
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.split("<think>", 1)[0].strip()


def thinking_is_open(text: str) -> bool:
    """Check whether the final thinking block lacks a closing delimiter.

    Parameters
    ----------
    text: str
        Generated text, which may start inside a template-opened block.

    Returns
    -------
    bool
        True if a visible opening delimiter has no subsequent close.
        A closing delimiter alone is valid for template-opened thinking.

    """

    depth = 0
    for tag in re.findall(r"</?think>", text):
        depth = depth + 1 if tag == "<think>" else max(0, depth - 1)
    return depth > 0


def require_complete_reply(
    text: str, finish_reason: str | None = None,
    *, prompt_opens_thinking: bool = False,
    repetition_phase: str | None = None,
) -> None:
    """Require a complete final response before parsing or publishing it.

    Parameters
    ----------
    text: str
        Full generated text, before stripping any thinking.
    finish_reason: str | None, optional
        Backend reason. ``length`` means the output budget was exhausted.
        ``None`` supports adapters without termination metadata, but still
        checks the text. Defaults to ``None``.
    prompt_opens_thinking: bool, optional
        Whether the rendered generation prompt ends in a thinking opener.
        Untagged output then belongs to an unfinished thinking block.
        Defaults to ``False``.
    repetition_phase: str | None, optional
        Observed phase when repetition stopped decoding, even if the native
        decoder removed the thinking delimiter from the returned text.

    Raises
    ------
    IncompleteModelResponse
        If generation exhausted its budget, left thinking unfinished or
        produced no final text. This also rejects a truncated reply which
        happens to contain parseable numbers or JSON.

    Notes
    -----
    This verifies completion, not factual correctness or a tool's output
    schema. Tool-specific validators must still check the returned text.
    An implicit, unclosed template thinking block requires information
    from the rendered prompt. Reconstruct its opener for diagnostics and
    streaming cleanup, without modifying the actual model-output trace.
    A backend stop alone is not proof of completion.

    """

    if (
        (prompt_opens_thinking or (finish_reason == "repetition"
                                   and repetition_phase == "thinking"))
        and "<think>" not in text and "</think>" not in text
    ):
        text = "<think>" + text
    if finish_reason == "repetition":
        phase = ("thinking" if repetition_phase == "thinking" or
                 thinking_is_open(text) else "output")
        raise IncompleteModelResponse(
            f"Generation stopped because repetitive {phase} was detected. "
            "The partial output has been preserved.",
            reason="repetition", finish_reason=finish_reason, raw_text=text,
        )
    if finish_reason == "length":
        raise IncompleteModelResponse(
            "The model reached its output-token limit before finishing.",
            reason="token_limit", finish_reason=finish_reason, raw_text=text,
        )
    if thinking_is_open(text):
        raise IncompleteModelResponse(
            "The model did not finish its thinking block.",
            reason="unfinished_thinking", finish_reason=finish_reason,
            raw_text=text,
        )
    if not strip_thinking(text):
        raise IncompleteModelResponse(
            "The model returned no final answer text.",
            reason="empty_answer", finish_reason=finish_reason, raw_text=text,
        )
