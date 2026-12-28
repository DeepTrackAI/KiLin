"""Detect sustained token repetition inside identifiable generation phases.

The policy is conservative and independent of sampling and backend timing.
Only generated tokens enter the rolling window; prompt tokens, phase changes
and independent calls cannot contribute evidence to a later phase.

Key Features
------------
- Bounded token windows and deterministic periodic checks.
- Repeated short and longer token sequences, including nonadjacent repeats.
- Phase tracking through reliable tokenizer-specific thinking markers.
- Stricter evidence outside thinking, where repetition can be requested.

Module Structure
----------------
``RepetitionPolicy`` defines internal thresholds. ``RepetitionMonitor`` owns
one call's phase and rolling statistics. ``thinking_markers`` obtains reliable
single-token delimiters without guessing from a model name.

Examples
--------
>>> from kilin.llm._repetition import RepetitionMonitor, RepetitionPolicy
>>> monitor = RepetitionMonitor(RepetitionPolicy(), (1, 2), True, True, False)
>>> monitor.observe(10)
False

"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import asdict, dataclass

__all__ = []


@dataclass(frozen=True, slots=True)
class RepetitionPolicy:
    """Define conservative internal thresholds, overridable by an LLM class.

    Parameters
    ----------
    window: int, optional
        Number of recent generated tokens in each phase.
    stride: int, optional
        Tokens between density checks.
    patterns: tuple, optional
        Pairs of n-gram length and minimum occurrence count that are evidence
        while the model is thinking.
    density: float, optional
        Minimum fraction of window tokens covered by repeated n-grams while
        the model is thinking.
    answer_patterns: tuple, optional
        The pairs that are evidence outside identifiable thinking.
    answer_density: float, optional
        The minimum fraction outside identifiable thinking.
    persistence: int, optional
        Consecutive positive windows required to stop generation.

    Notes
    -----
    A complete answer can repeat its wording on purpose. Tables, JSON and
    numbered lines share short sequences, and a tokenizer that splits numbers
    into digits makes a list of numbers look even more repetitive. Outside
    thinking, only whole passages that occur again are evidence, and they
    must cover almost the complete window.

    """

    window: int = 512
    stride: int = 64
    patterns: tuple[tuple[int, int], ...] = ((3, 4), (8, 3), (16, 2))
    density: float = 0.65
    answer_patterns: tuple[tuple[int, int], ...] = ((16, 2),)
    answer_density: float = 0.9
    persistence: int = 3

    def __post_init__(self) -> None:
        """Reject invalid internal policies before they reach decoding.

        """

        if (any(type(n) is not int or n < 1 for n in
                (self.window, self.stride, self.persistence))
                or self.stride > self.window
                or not self.patterns or not self.answer_patterns
                or any(type(share) not in (float, int) or not 0 < share <= 1
                       for share in (self.density, self.answer_density))):
            raise ValueError("Invalid repetition policy.")
        for name in ("patterns", "answer_patterns"):
            pairs = tuple(tuple(pattern) for pattern in getattr(self, name))
            object.__setattr__(self, name, pairs)
            for size, occurrences in pairs:
                if (type(size) is not int or type(occurrences) is not int
                        or not 1 <= size <= self.window
                        or not 2 <= occurrences <= self.window - size + 1):
                    raise ValueError("Invalid repetition pattern.")


def thinking_markers(tokenizer: object) -> tuple[int, int] | None:
    """Find the tokens that open and close thinking.

    Parameters
    ----------
    tokenizer: object
        Loaded tokenizer, possibly a backend wrapper.

    Returns
    -------
    tuple[int, int] | None
        Opening and closing token IDs, or None if the tokenizer has no
        tokens of their own for them. Ordinary text tokenizations can merge
        with neighbors, so they would not be reliable.

    """

    try:
        vocabulary = tokenizer.get_added_vocab()
        opening = vocabulary.get("<think>")
        closing = vocabulary.get("</think>")
        if (type(opening) is int and type(closing) is int
                and opening >= 0 and closing >= 0 and opening != closing):
            return opening, closing
    except (AttributeError, TypeError, ValueError):
        pass
    return None


class RepetitionMonitor:
    """Observe one generated sequence without retaining its entire history.

    Parameters
    ----------
    policy: RepetitionPolicy
        Internal thresholds from the selected LLM class.
    markers: tuple[int, int] | None
        Reliable thinking opener/closer IDs.
    prompt_opens: bool | None
        Whether the rendered prompt opens thinking; None means unknown.
    detect_thinking: bool
        Monitor identifiable thinking phases.
    detect_answer: bool
        Explicitly monitor other output, including unclassified output.

    Attributes
    ----------
    detected: bool
        Whether the repetition was sustained enough to stop the generation.
    unavailable: str | None
        Why nothing is monitored, or None.

    """

    def __init__(self, policy, markers, prompt_opens, detect_thinking,
                 detect_answer):
        """Initialize an empty phase-local window.

        Parameters
        ----------
        policy: RepetitionPolicy
            Internal detector policy.
        markers: tuple[int, int] | None
            Reliable delimiter IDs.
        prompt_opens: bool | None
            Observed initial thinking state.
        detect_thinking: bool
            Enable thinking detection.
        detect_answer: bool
            Enable detection outside identifiable thinking.

        """

        self.policy = policy
        self.markers = markers
        self.detect_thinking = detect_thinking
        self.detect_answer = detect_answer
        self.phase = ("unknown" if markers is None or prompt_opens is None
                      else "thinking" if prompt_opens else "answer")
        self.tokens = deque(maxlen=policy.window)
        self.generated = 0
        self.phase_tokens = 0
        self.checked = 0
        self.consecutive = 0
        self.peak_density = 0.0
        self.last_density = 0.0
        self.detected = False
        self.unavailable = None

    def disable(self, reason: str) -> None:
        """Disable detection when the adapter cannot observe one sequence.

        Parameters
        ----------
        reason: str
            Diagnostic explanation.

        """

        self.unavailable = reason
        self.tokens.clear()
        self.consecutive = 0

    def observe(self, token: int) -> bool:
        """Observe one generated token and decide whether to terminate.

        Parameters
        ----------
        token: int
            Next native generated token ID, excluding the input prompt.

        Returns
        -------
        bool
            True only after sustained repetition in an enabled phase.

        """

        if self.unavailable is not None:
            return False
        if self.detected:
            return True
        self.generated += 1
        if self.markers is not None and token in self.markers:
            self.phase = "thinking" if token == self.markers[0] else "answer"
            self.tokens.clear()
            self.phase_tokens = self.consecutive = 0
            self.last_density = 0.0
            return False
        enabled = (self.detect_thinking if self.phase == "thinking"
                   else self.detect_answer)
        if not enabled:
            return False
        self.phase_tokens += 1
        self.tokens.append(token)
        policy = self.policy
        if (len(self.tokens) < policy.window
                or (self.phase_tokens - policy.window) % policy.stride):
            return False
        self.checked += 1
        patterns, threshold = (
            (policy.patterns, policy.density) if self.phase == "thinking"
            else (policy.answer_patterns, policy.answer_density)
        )
        window = tuple(self.tokens)
        scores = []
        for size, occurrences in patterns:
            grams = [window[i:i + size]
                     for i in range(len(window) - size + 1)]
            count = Counter(grams)
            # Count the union of repeated spans, not just their starting
            # positions. Short intervening text should not hide a loop.
            covered_until = 0
            covered = 0
            for index, gram in enumerate(grams):
                if count[gram] >= occurrences:
                    end = index + size
                    covered += end - max(index, covered_until)
                    covered_until = end
            scores.append(covered / len(window))
        self.last_density = max(scores)
        self.peak_density = max(self.peak_density, self.last_density)
        self.consecutive = (self.consecutive + 1
                            if self.last_density >= threshold else 0)
        self.detected = self.consecutive >= policy.persistence
        return self.detected

    def report(self) -> dict:
        """Return bounded, JSON-compatible diagnostic observations.

        Returns
        -------
        dict
            Policy, phase, check statistics and stop observation.

        """

        return {
            "policy": asdict(self.policy), "markers_known": self.markers
            is not None, "phase": self.phase, "detected": self.detected,
            "generated_tokens_observed": self.generated,
            "phase_tokens_monitored": self.phase_tokens,
            "windows_checked": self.checked,
            "consecutive_positive_windows": self.consecutive,
            "peak_density": self.peak_density,
            "last_density": self.last_density,
            "unavailable": self.unavailable,
        }
