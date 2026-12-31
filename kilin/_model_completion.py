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

- **Text before a repetition**

    Cut a reply at the place from which it says nothing new.

- **No extra inference**

    Validate the reply as it is, without retries or additional model calls.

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

- ``before_repetition``

    The part of a stopped reply that can still be shown as an answer.

Examples
--------
>>> from kilin._model_completion import require_complete_reply
>>> require_complete_reply("<think>Check</think>Result", "stop")
>>> require_complete_reply("NONE", "stop")

"""

from __future__ import annotations

import re
from typing import Final

from kilin.languages import MESSAGES

__all__ = [
    "GenerationCancelled",
    "IncompleteModelResponse",
    "before_repetition",
    "extract_thinking",
    "require_complete_reply",
    "strip_thinking",
    "thinking_is_open",
]

_TEXTS: Final = MESSAGES.incomplete_answers

# A sentence or line is new if it has this many letters that are in no earlier
# passage of so many characters: about one new word.
_NEW_LETTERS: Final[int] = 4
_PASSAGE_CHARACTERS: Final[int] = 30
# The end of a line, or of a sentence with the citations behind it. The bounds
# keep the search short in a loop of full stops or open brackets.
_SENTENCE_END: Final[re.Pattern[str]] = re.compile(
    r"[.!?][^\s\w\[]{0,5}(?: ?\[\d[^\]\n]{0,80}\])*(?=\s)|\n"
)
_CODE_FENCE: Final[re.Pattern[str]] = re.compile(r"^[ \t]*```", re.MULTILINE)


class GenerationCancelled(BaseException):
    """Report that the user stopped the answer before the model finished.

    It derives from ``BaseException`` so that handlers turning ordinary
    errors into answers or notes never mistake a Stop for a result; callers
    that end an answer on Stop catch it by name.

    """


class IncompleteModelResponse(RuntimeError):
    """Report a model reply that must not be interpreted as a result.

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
        answer or as evidence of a negative result; only what
        ``before_repetition`` leaves of it can be shown as an answer.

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
        raise IncompleteModelResponse(
            _TEXTS.REPEATED_THINKING if repetition_phase == "thinking"
            or thinking_is_open(text) else _TEXTS.REPEATED,
            reason="repetition", finish_reason=finish_reason, raw_text=text,
        )
    if finish_reason == "length":
        raise IncompleteModelResponse(
            _TEXTS.TOO_LONG,
            reason="token_limit", finish_reason=finish_reason, raw_text=text,
        )
    if thinking_is_open(text):
        raise IncompleteModelResponse(
            _TEXTS.STILL_THINKING,
            reason="unfinished_thinking", finish_reason=finish_reason,
            raw_text=text,
        )
    if not strip_thinking(text):
        raise IncompleteModelResponse(
            _TEXTS.NO_ANSWER,
            reason="empty_answer", finish_reason=finish_reason, raw_text=text,
        )


def before_repetition(reply: str) -> str:
    """Return a reply without the end in which it only repeats itself.

    Parameters
    ----------
    reply: str
        Text of a reply that was stopped because the model repeated itself,
        possibly with its thinking in front.

    Returns
    -------
    str
        The thinking, and the text up to the last sentence or line that says
        something new. Empty if this leaves no text, or if the model was
        still thinking.

    Notes
    -----
    A sentence that differs from an earlier one only in a number, such as
    that of a citation or a heading, says nothing new. Neither does a heading
    by itself, nor the sentence in which the reply was cut off.

    """

    if thinking_is_open(reply):
        return ""
    thinking, closing, text = reply.rpartition("</think>")
    new = [character.isalpha() for character in text]
    # A list goes on counting although its text returns.
    comparable = re.sub(r"\d+", "0", text)
    positions = [match.start() for match in re.finditer(r"\d+|\D", text)]
    seen = set()
    for index in range(len(comparable) - _PASSAGE_CHARACTERS + 1):
        passage = comparable[index:index + _PASSAGE_CHARACTERS]
        if passage in seen:
            for position in positions[index:index + _PASSAGE_CHARACTERS]:
                new[position] = False
        seen.add(passage)
    start = end = 0
    for match in _SENTENCE_END.finditer(text):
        if (sum(new[start:match.end()]) >= _NEW_LETTERS
                and not text.startswith("#", text.rfind("\n", 0, start) + 1)):
            end = match.end()
        start = match.end()
    kept = text[:end].rstrip()
    if len(_CODE_FENCE.findall(kept)) % 2:
        kept += "\n```"
    return thinking + closing + kept if kept else ""
