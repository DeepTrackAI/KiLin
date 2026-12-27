"""Manage conversations over independently owned language models.

A ChatSession retains messages, configured conversation preferences, and usage
for one conversation. It borrows an LLM supplied by its caller. Model loading,
tokenization, backend generation, and model cleanup belong to ``kilin.llm``.

Key Features
------------
- Keep independent histories over a shared loaded model.
- Resolve conversation and call settings without mutating the shared LLM.
- Count the tokens, check for cancellation and trace the calls of each
  conversation on its own.
- Generate side-call results without temporarily replacing conversation state.

Module Structure
----------------
- Role constants identify system, user, and assistant messages.
- ``ChatSession`` manages conversation state over a borrowed LLM.
- Private helpers distinguish omitted call settings and validate prompts.

Examples
--------
>>> import kilin
>>> llm = kilin.create_llm("/path/to/model", allow_download=False)
>>> conversation = kilin.ChatSession(llm, system_prompt="Answer briefly.")
>>> try:
...     answer = conversation.reply("Explain Brownian motion.")
... finally:
...     conversation.close()
...     llm.close()

The illustrative path must identify an available compatible model. The caller
owns the LLM and any trace sink. Closing one conversation never closes either.

"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from enum import Enum
from pathlib import Path
from typing import Final, Literal, TypeAlias

from kilin._model_completion import require_complete_reply
from kilin._seeds import MAX_SEED
from kilin.llm import GenerationResult, GenerationSettings, LLM
from kilin.llm._core import _CompactContextPreflight
from kilin.llm._preferences import read_llm_overrides, resolve_overrides
from kilin.llm._sampling import normalize
from kilin.runtime import SelectedBackend
from kilin.trace_logging import NullTraceLogger, TraceSink

__all__ = ["SYSTEM_ROLE", "USER_ROLE", "ASSISTANT_ROLE", "ChatSession"]

Role: TypeAlias = Literal["system", "user", "assistant"]
SYSTEM_ROLE: Final[Role] = "system"
USER_ROLE: Final[Role] = "user"
ASSISTANT_ROLE: Final[Role] = "assistant"
_ROLES: Final[frozenset[Role]] = frozenset(
    (SYSTEM_ROLE, USER_ROLE, ASSISTANT_ROLE)
)


class _Unset(Enum):
    """Distinguish omitted arguments from explicit Auto or no cancellation."""

    VALUE = "unset"


_UNSET: Final = _Unset.VALUE


class ChatSession:
    """Retain one conversation using a caller-owned LLM.

    Parameters
    ----------
    llm: LLM
        Loaded language model borrowed by this conversation. Its current
        configured settings initialize an independent conversation snapshot.
    system_prompt: str | None, optional
        Nonblank initial system instruction. Reset restores this instruction.
        Defaults to None.
    trace: TraceSink | None, optional
        Caller-owned sink for this conversation and its model calls. Defaults
        to a NullTraceLogger. It does not inherit a model-loading trace sink.

    Attributes
    ----------
    llm: LLM
        Borrowed runtime. The caller remains responsible for closing it.
    messages: list[dict[str, str]]
        Retained system, user, and assistant messages.
    last_result: GenerationResult | None
        Most recent successful generation result from this wrapper. Cleared
        before a new generation attempt; never stored on the shared LLM.
    input_token_total: int
        Prompt tokens consumed by this wrapper, including side calls.
    output_token_total: int
        Generated tokens counted for this wrapper, including partial streams.
    stop_requested: Callable[[], bool] | None
        Default cancellation predicate, copied into each call context.
    sampled_calls: int
        Calls of the current or last turn that were sampled with its seed.

    Notes
    -----
    Conversation settings do not follow later edits to LLM defaults. Call
    overrides change neither conversation preferences nor LLM preferences.
    Shared LLM generation is sequential; overlapping calls are rejected by the
    runtime. Change history or close this conversation only after its active
    call has finished; use the cancellation predicate to stop generation.
    A backend stop does not prove that a final answer is complete.

    """

    def __init__(
        self,
        llm: LLM,
        *,
        system_prompt: str | None = None,
        trace: TraceSink | None = None,
    ) -> None:
        """Initialize history and preferences without loading another model.

        Parameters
        ----------
        llm: LLM
            Caller-owned loaded language model.
        system_prompt: str | None, optional
            Initial system instruction. Defaults to None.
        trace: TraceSink | None, optional
            Conversation trace sink. Defaults to a NullTraceLogger.

        Raises
        ------
        TypeError
            If llm is not an LLM instance.
        ValueError
            If the system instruction is invalid.
        RuntimeError
            If the supplied LLM is already closed.

        """

        if not isinstance(llm, LLM):
            raise TypeError("ChatSession requires an LLM instance.")
        self._system_prompt = _check_system_prompt(system_prompt)
        if llm.closed:
            raise RuntimeError("The supplied LLM is closed.")
        self.llm = llm
        settings = replace(llm.settings)
        self._configuration = (
            settings, tuple((key, "instance") for key in settings.to_dict())
        )
        self.trace = trace if trace is not None else NullTraceLogger()
        self.messages = self._new_history()
        self.last_result: GenerationResult | None = None
        self.input_token_total = 0
        self.output_token_total = 0
        self.stop_requested: Callable[[], bool] | None = None
        self._closed = False
        self._project_root: Path | None = None
        self._mode_temperatures: tuple[float, float] | None = None
        self._mode_temperature_sources = ("project", "project")
        self._turn_seed: int | None = None
        self._turn_seed_source = "turn"
        self._sampled_calls = 0

    @property
    def settings(self) -> GenerationSettings:
        """The immutable configured preferences for this conversation."""

        return self._configuration[0]

    @property
    def model_id(self) -> str:
        """The identifier of the borrowed model."""

        return self.llm.model_id

    @property
    def model_source(self) -> str:
        """The resolved source used to load the borrowed model."""

        return self.llm.model_source

    @property
    def backend(self) -> SelectedBackend:
        """The selected computation backend."""

        return self.llm.backend

    @property
    def device(self) -> str:
        """The device used by the borrowed model."""

        return self.llm.device

    @property
    def thinking(self) -> bool:
        """The configured thinking request for this conversation."""

        return self.settings.thinking

    @property
    def temperature(self) -> float:
        """Return the configured temperature for the selected mode.

        Project-bound sessions expose a standard temperature; standalone
        sessions expose the native temperature.

        """

        return self.settings.temperature

    @property
    def max_new_tokens(self) -> int | None:
        """The configured output ceiling, or None for remaining context."""

        return self.settings.max_new_tokens

    @property
    def block_unrequested_cjk(self) -> bool:
        """Whether original user language controls CJK token suppression."""

        return self.settings.block_unrequested_cjk

    @property
    def last_finish_reason(self) -> str | None:
        """The finish reason from this wrapper's latest successful call."""

        return (
            None
            if self.last_result is None
            else self.last_result.finish_reason
        )

    @property
    def last_thinking_observed(self) -> bool | None:
        """Observed thinking for the latest result, or None after failure."""

        return (
            None
            if self.last_result is None
            else self.last_result.thinking_observed
        )

    @property
    def _last_prompt_opens_thinking(self) -> bool:
        """Whether the latest generation prompt supplied a thinking opener."""

        return (
            False
            if self.last_result is None
            else self.last_result.prompt_opens_thinking
        )

    @property
    def project_generation_settings(self) -> dict[str, object]:
        """Return both project temperatures and the shared answer controls."""

        temperatures = self._mode_temperatures or (
            self.temperature, self.temperature,
        )
        return {
            "temperature": temperatures[0],
            "thinking_temperature": temperatures[1],
            "thinking": self.thinking,
            "max_new_tokens": self.max_new_tokens,
        }

    def bind_project_generation(
        self, root: Path, settings: Mapping[str, object],
    ) -> None:
        """Bind independent project temperatures and model-local overrides.

        Parameters
        ----------
        root: pathlib.Path
            Project directory containing the profile and optional overrides.
        settings: Mapping[str, object]
            Nonthinking ``temperature``, ``thinking_temperature``, thinking
            preference and shared ``max_new_tokens`` from the profile.

        Raises
        ------
        ValueError
            If a value is invalid.

        Notes
        -----
        This does not load weights, mutate LLM defaults, or rewrite the
        profile. Saved mode overrides are resolved independently per call.

        """

        nonthinking = LLM.map_temperature(settings["temperature"], False)
        thinking = LLM.map_temperature(settings["thinking_temperature"], True)
        temperatures = (nonthinking, thinking)
        if type(settings["thinking"]) is not bool:
            raise ValueError("Thinking must be a boolean.")
        requested = self.settings.updated({
            "thinking": settings["thinking"],
            "max_new_tokens": settings["max_new_tokens"],
            "temperature": temperatures[int(settings["thinking"])],
        })
        before = self.project_generation_settings
        source_map = dict(self._configuration[1])
        for name in ("temperature", "thinking", "max_new_tokens"):
            source_map[name] = "project"
        self._configuration = (requested, tuple(source_map.items()))
        self._mode_temperatures = temperatures
        self._mode_temperature_sources = ("project", "project")
        self._project_root = Path(root)
        self.trace.settings_changed(
            "generation.settings.changed", component="chat",
            before=before, after=self.project_generation_settings,
        )

    def configure_generation(
        self,
        settings: dict[str, object],
        *,
        trace_turn_id: str | None = None,
    ) -> None:
        """Validate and replace conversation preferences without model work.

        Parameters
        ----------
        settings: dict[str, object]
            Temperature, thinking, and maximum output-token updates. Omitted
            fields retain their current values. None means Auto for tokens.
        trace_turn_id: str | None, optional
            Turn associated with the settings change. Defaults to None.

        Raises
        ------
        ValueError
            If a key, value, or the settings container is invalid.

        Notes
        -----
        All values are checked before assignment. A subsequent trace failure
        does not roll back the new preferences. History and LLM defaults stay
        unchanged.

        """

        if not isinstance(settings, dict):
            raise ValueError("Generation settings must be a dictionary.")
        unknown = settings.keys() - {
            "temperature",
            "thinking",
            "max_new_tokens",
        }
        if unknown:
            raise ValueError(
                f"Unknown generation setting: {sorted(unknown)[0]}"
            )
        current, origins = self._configuration
        before = (self.project_generation_settings if
                  self._mode_temperatures is not None else {
                      key: getattr(current, key) for key in
                      ("temperature", "thinking", "max_new_tokens")
                  })
        updated = current.updated(settings)
        temperatures = self._mode_temperatures
        mode_sources = list(self._mode_temperature_sources)
        if temperatures is not None:
            values = list(temperatures)
            if "temperature" in settings:
                if updated.temperature != values[int(updated.thinking)]:
                    mode_sources[int(updated.thinking)] = "conversation"
                values[int(updated.thinking)] = LLM.map_temperature(
                    updated.temperature, updated.thinking,
                )
            updated = updated.updated({
                "temperature": values[int(updated.thinking)],
            })
            temperatures = tuple(values)
        source_map = dict(origins)
        changes = {
            key: "conversation" for key in settings
            if source_map[key] != "conversation"
            and (temperatures is None
                 or getattr(current, key) != getattr(updated, key))
        }
        source_map.update(changes)
        self._configuration = (updated, tuple(source_map.items()))
        self._mode_temperatures = temperatures
        self._mode_temperature_sources = tuple(mode_sources)
        after = (self.project_generation_settings if
                 temperatures is not None else {
                     key: getattr(updated, key) for key in before
                 })
        self.trace.settings_changed(
            "generation.settings.changed",
            component="chat",
            before=before,
            after=after,
            turn_id=trace_turn_id,
        )
        if changes:
            self.trace.emit(
                "generation.settings.overrides.changed", component="chat",
                data={"sources": source_map, "changed": sorted(changes)},
                turn_id=trace_turn_id,
            )

    @property
    def sampled_calls(self) -> int:
        """Number of the turn's calls that were sampled with its seed."""

        return self._sampled_calls

    def start_turn(
        self, seed: int | None, *, source: str = "turn",
    ) -> None:
        """Set the seed from which the next calls count on.

        The first sampled call takes the seed itself and each further one the
        next number. With the same seed for all of them, the many small
        decisions of one turn would tend to come out alike.

        Parameters
        ----------
        seed: int | None
            Seed of the turn. None ends it: later calls keep the randomness
            of the backend, or the seed that is set for the model.
        source: str, optional
            Recorded origin of the seed in these calls. Defaults to
            ``"turn"``.

        Notes
        -----
        A call at temperature zero needs no seed and does not count, and a
        call that brings its own seed keeps it.

        """

        self._turn_seed = seed
        self._turn_seed_source = source
        if seed is not None:
            self._sampled_calls = 0

    def saved_seed(self, thinking: bool | None = None) -> int | None:
        """Return the seed that the project sets for the loaded model.

        Parameters
        ----------
        thinking: bool | None, optional
            Thinking request of the calls. None reads the settings of the
            conversation's own request. Defaults to None.

        Returns
        -------
        int | None
            Seed from the project's settings for this model and mode, or None
            without one or outside a project.

        """

        if self._project_root is None:
            return None
        mode = self.llm.sampling_mode(
            self.llm.signature,
            self.thinking if thinking is None else thinking,
        )
        saved, _ = resolve_overrides(read_llm_overrides(
            self._project_root, self.model_id, self.backend, mode,
        ), self.backend)
        return saved.get("seed")

    def _preflight_compact_context(
        self,
        baseline: list[dict[str, str]],
        candidate: list[dict[str, str]],
        *,
        thinking: bool | None,
        max_tokens: int,
    ) -> _CompactContextPreflight:
        """Check a direct answer's optional input using this session.

        Parameters
        ----------
        baseline: list[dict[str, str]]
            Complete baseline messages including the pending request.
        candidate: list[dict[str, str]]
            Complete candidate messages including the pending request.
        thinking: bool | None
            The same intent override as the subsequent reply.
        max_tokens: int
            Maximum additional input tokens.

        Returns
        -------
        _CompactContextPreflight
            Template and context-window comparison without mutating history.

        """

        settings = self.settings
        if thinking is not None:
            settings = settings.updated({"thinking": thinking})

        # Match restore_history and reply's stripping of actual messages.
        def stripped(
            messages: list[dict[str, str]],
        ) -> list[dict[str, str]]:
            """Normalize a copy without mutating the session.

            Parameters
            ----------
            messages: list[dict[str, str]]
                Complete messages to normalize.

            Returns
            -------
            list[dict[str, str]]
                Independent messages with stripped content.

            """

            return [
                {"role": item["role"], "content": item["content"].strip()}
                for item in messages
            ]

        return self.llm._preflight_compact_context(
            stripped(baseline), stripped(candidate), settings, max_tokens
        )

    def reply(
        self,
        message: str,
        *,
        max_new_tokens: int | None | _Unset = _UNSET,
        thinking: bool | None = None,
        temperature: float | None = None,
        native_temperature: float | None = None,
        sampling: Mapping[str, object] | None = None,
        trace_turn_id: str | None = None,
        token_callback: Callable[[str], None] | None = None,
        language_context: Sequence[str] | None = None,
        stop_requested: Callable[[], bool] | None | _Unset = _UNSET,
    ) -> str:
        """Generate and retain one reply, returning its stripped text.

        Parameters
        ----------
        message: str
            Nonblank user message appended to the retained history.
        max_new_tokens: int | None, optional
            Positive output limit or None for Auto. Omission inherits the
            conversation setting. Explicit limits are not context-clamped.
        thinking: bool | None, optional
            Thinking request for this reply. None inherits the configured
            preference. Defaults to None.
        temperature: float | None, optional
            Standard temperature in a project; native when standalone.
            None inherits the conversation value.
        native_temperature: float | None, optional
            Explicit native override, mutually exclusive with temperature.
        sampling: Mapping[str, object] | None, optional
            Explicit advanced native parameters for this call only.
        trace_turn_id: str | None, optional
            Trace turn identity. Defaults to None.
        token_callback: Callable[[str], None] | None, optional
            Live decoded fragments on MLX or the complete Torch output.
            Defaults to None. Callback exceptions propagate.
        language_context: Sequence[str] | None, optional
            Original user-authored messages for the language policy. None uses
            user-role messages from this conversation. Defaults to None.
        stop_requested: Callable[[], bool] | None, optional
            Cancellation predicate. Omission inherits the wrapper predicate;
            explicit None disables it for this call.

        Returns
        -------
        str
            Stripped generated text, which may still require completion or
            application-specific validation.

        Raises
        ------
        IncompleteModelResponse
            If repetition detection stopped this call. The rejected result
            remains available as ``last_result`` without a history commit.
        RuntimeError
            If this conversation is closed.
        ValueError
            If the message is empty or a setting is invalid.

        Notes
        -----
        Failures before a result leave history unchanged. History is committed
        before the final output trace, so an answer stays in it even if the
        trace fails. Cancellation propagates and never commits an answer.

        """

        if not isinstance(message, str) or not message.strip():
            raise ValueError("Enter a non-empty message.")
        messages = [
            *self.messages,
            {"role": USER_ROLE, "content": message.strip()},
        ]

        def commit(result: GenerationResult) -> None:
            """Commit only a completed generation result before its trace.

            Parameters
            ----------
            result: GenerationResult
                Normalized successful output to append to this conversation.

            """

            self.last_result = result
            if result.finish_reason == "repetition":
                return
            self.messages = [
                *messages,
                {"role": ASSISTANT_ROLE, "content": result.text},
            ]

        result = self._generate(
            messages,
            max_new_tokens=max_new_tokens,
            thinking=thinking,
            temperature=temperature,
            native_temperature=native_temperature,
            sampling=sampling,
            trace_turn_id=trace_turn_id,
            token_callback=token_callback,
            language_context=language_context,
            stop_requested=stop_requested,
            result_callback=commit,
        )
        if result.finish_reason == "repetition":
            require_complete_reply(
                result.text, result.finish_reason,
                prompt_opens_thinking=result.prompt_opens_thinking,
                repetition_phase=dict(result.repetition).get("phase"),
            )
        return result.text

    def generate(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        max_new_tokens: int | None | _Unset = _UNSET,
        thinking: bool | None = None,
        temperature: float | None = None,
        native_temperature: float | None = None,
        sampling: Mapping[str, object] | None = None,
        inherit_sampling: bool = True,
        trace_turn_id: str | None = None,
        token_callback: Callable[[str], None] | None = None,
        language_context: Sequence[str] | None = None,
        stop_requested: Callable[[], bool] | None | _Unset = _UNSET,
    ) -> GenerationResult:
        """Generate from explicit messages without changing retained history.

        Parameters
        ----------
        messages: Sequence[Mapping[str, str]]
            Complete call messages; conversation history is not added.
        max_new_tokens: int | None, optional
            Output limit or explicit Auto. Omission inherits the conversation.
        thinking: bool | None, optional
            Thinking request; None inherits. Defaults to None.
        temperature: float | None, optional
            Standard temperature in a project; native when standalone.
            None inherits the conversation value.
        native_temperature: float | None, optional
            Explicit native override, mutually exclusive with temperature.
        sampling: Mapping[str, object] | None, optional
            Explicit advanced native parameters for this call only.
        inherit_sampling: bool, optional
            False excludes the conversation's advanced sampling overrides
            and retains the independent native policy. Defaults to True.
        trace_turn_id: str | None, optional
            Trace turn identity. Defaults to None.
        token_callback: Callable[[str], None] | None, optional
            Output callback. Defaults to None.
        language_context: Sequence[str] | None, optional
            Original user language context. None uses supplied user messages.
            Defaults to None.
        stop_requested: Callable[[], bool] | None, optional
            Cancellation predicate; omission inherits, explicit None disables.

        Returns
        -------
        GenerationResult
            Immutable result, also retained as this wrapper's last_result.

        Raises
        ------
        RuntimeError
            If this conversation is closed.
        ValueError
            If a message or a setting is invalid.

        Notes
        -----
        This is the side-call path for tools and bounded internal operations.
        It updates usage and result observations without replacing history or
        temporarily changing conversation settings. Unlike in ``reply``,
        answer repetition detection is off unless a setting turns it on.

        """

        return self._generate(
            messages,
            max_new_tokens=max_new_tokens,
            thinking=thinking,
            temperature=temperature,
            native_temperature=native_temperature,
            sampling=sampling,
            inherit_sampling=inherit_sampling,
            trace_turn_id=trace_turn_id,
            token_callback=token_callback,
            language_context=language_context,
            stop_requested=stop_requested,
            side_call=True,
        )

    def _generate(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        max_new_tokens: int | None | _Unset,
        thinking: bool | None,
        temperature: float | None,
        native_temperature: float | None,
        sampling: Mapping[str, object] | None,
        trace_turn_id: str | None,
        token_callback: Callable[[str], None] | None,
        language_context: Sequence[str] | None,
        stop_requested: Callable[[], bool] | None | _Unset,
        result_callback: Callable[[GenerationResult], None] | None = None,
        inherit_sampling: bool = True,
        side_call: bool = False,
    ) -> GenerationResult:
        """Snapshot wrapper preferences and dispatch one isolated call.

        Parameters
        ----------
        messages: Sequence[Mapping[str, str]]
            Complete messages for this call.
        max_new_tokens: int | None | _Unset
            Output allowance; omission inherits and explicit None selects Auto.
        thinking: bool | None
            Thinking request; None inherits the conversation preference.
        temperature: float | None
            Standard temperature in a project; native when standalone.
            None inherits the conversation preference.
        native_temperature: float | None
            Explicit native override, mutually exclusive with temperature.
        sampling: Mapping[str, object] | None, optional
            Explicit advanced native parameters for this call only.
        trace_turn_id: str | None
            Trace turn identity.
        token_callback: Callable[[str], None] | None
            Output callback passed to the runtime.
        language_context: Sequence[str] | None
            Original user language context.
        stop_requested: Callable[[], bool] | None | _Unset
            Explicit or inherited cancellation predicate.
        result_callback: Callable[[GenerationResult], None] | None, optional
            History commit hook. Defaults to retaining only result metadata.
        inherit_sampling: bool, optional
            Whether to retain the configured advanced sampling overrides.
        side_call: bool, optional
            Whether the call is not a conversation reply. Defaults to False.

        Returns
        -------
        GenerationResult
            Runtime output for this invocation.

        Raises
        ------
        RuntimeError
            If this conversation is closed.
        ValueError
            If a message or a setting is invalid.

        """

        if self._closed:
            raise RuntimeError("This chat is closed. Create a new session.")
        self.last_result = None
        changes: dict[str, object] = {}
        if max_new_tokens is not _UNSET:
            changes["max_new_tokens"] = max_new_tokens
        if thinking is not None:
            changes["thinking"] = thinking
        if temperature is not None and native_temperature is not None:
            raise ValueError(
                "Specify standard or native temperature, not both."
            )
        if temperature is not None:
            changes["temperature"] = temperature
        if native_temperature is not None:
            changes["temperature"] = native_temperature
        current, origins = self._configuration
        if type(inherit_sampling) is not bool:
            raise ValueError("inherit_sampling must be a bool.")
        if not inherit_sampling:
            current = replace(current, sampling=())
        settings = current.updated(changes)
        source_map = dict(origins)
        sources = {
            key: "call" if key in changes else source_map[key]
            for key in settings.to_dict()
        }
        project_context = None
        if inherit_sampling and self._mode_temperatures is not None:
            mode = self.llm.sampling_mode(
                self.llm.signature, settings.thinking,
            )
            standard = (
                temperature if temperature is not None
                else self._mode_temperatures[int(mode)]
            )
            # Validate the standard value before applying a family mapping.
            standard = LLM.map_temperature(standard, mode)
            stored = read_llm_overrides(
                self._project_root, self.model_id, self.backend, mode,
            )
            saved, diagnostics = resolve_overrides(stored, self.backend)
            override = saved.pop("native_temperature", None)
            native = self.llm.map_temperature(standard, mode)
            if native_temperature is not None:
                native = native_temperature
                source = "call"
            elif temperature is None and override is not None:
                native = override
                source = "project_override"
            else:
                source = ("call" if temperature is not None else
                          self._mode_temperature_sources[int(mode)])
            settings = settings.updated({**saved, "temperature": native})
            sources.update({key: "project_override" for key in saved})
            sources["temperature"] = source
            project_context = {
                "standard_temperature": standard,
                "standard_temperature_source": (
                    "call" if temperature is not None else
                    self._mode_temperature_sources[int(mode)]
                ),
                "sampling_mode": mode,
                "native_temperature_override": (
                    native_temperature if native_temperature is not None
                    else override if source == "project_override" else None
                ),
                "native_temperature": native,
                "saved_override_keys": sorted(stored),
                "diagnostics": list(diagnostics),
            }
        if sampling is not None:
            if not isinstance(sampling, Mapping):
                raise ValueError("Sampling overrides must be a mapping.")
            advanced = dict(sampling)
            language = {}
            if "block_unrequested_cjk" in advanced:
                language["block_unrequested_cjk"] = advanced.pop(
                    "block_unrequested_cjk"
                )
            explicit = {**normalize(advanced, self.backend), **language}
            settings = settings.updated(explicit)
            sources.update({key: "call" for key in explicit})
        if (
            self._turn_seed is not None and settings.temperature > 0
            and sources.get("seed") != "call"
        ):
            settings = settings.updated({
                "seed": (self._turn_seed + self._sampled_calls)
                % (MAX_SEED + 1),
            })
            sources["seed"] = self._turn_seed_source
            self._sampled_calls += 1
        stop = (
            self.stop_requested if stop_requested is _UNSET else stop_requested
        )

        def retain(result: GenerationResult) -> None:
            """Keep observations on the wrapper rather than the shared LLM.

            Parameters
            ----------
            result: GenerationResult
                Successful call observations retained by this conversation.

            """

            self.last_result = result

        def usage(input_delta: int, output_delta: int) -> None:
            """Aggregate only this wrapper's call usage, including streams.

            Parameters
            ----------
            input_delta: int
                Newly consumed prompt tokens for the current call.
            output_delta: int
                Newly generated tokens, including partial streaming output.

            """

            self.input_token_total += input_delta
            self.output_token_total += output_delta

        return self.llm.generate(
            messages,
            settings=settings,
            inherit_sampling=inherit_sampling,
            _settings_sources=sources,
            _project_context=project_context,
            _side_call=side_call,
            trace=self.trace,
            trace_turn_id=trace_turn_id,
            token_callback=token_callback,
            language_context=language_context,
            stop_requested=stop,
            usage_callback=usage,
            result_callback=result_callback or retain,
        )

    def close(self) -> None:
        """Close this conversation without closing its borrowed model.

        Clear retained history back to the initial system instruction. The
        owning caller must close the LLM separately. Call this after this
        conversation's active generation has finished. Repeated close is safe;
        further generation through this conversation raises RuntimeError.

        """

        if not self._closed:
            self._closed = True
            self.reset()

    def reset(self: ChatSession) -> None:
        """Reset the conversation while keeping the model loaded.

        The history is replaced with its initial state: an empty list when no
        system prompt is configured, or a single system message otherwise.
        Generation settings and loaded runtime objects are unchanged.

        """

        self.messages = self._new_history()

    def restore_history(
        self: ChatSession,
        messages: list[dict[str, str]],
    ) -> None:
        """Replace the in-memory conversation with validated messages.

        Parameters
        ----------
        messages: list[dict[str, str]]
            List of dictionaries containing role and nonblank content. Accepted
            role values are SYSTEM_ROLE, USER_ROLE, and ASSISTANT_ROLE; a
            system message can appear only at index zero. An empty list is
            allowed.

        Raises
        ------
        ValueError
            If the supplied list, message dictionaries, recognized role values,
            placement, or text content is invalid.
        TypeError
            If a supplied role is unhashable and therefore cannot be checked
            against the role set.

        Notes
        -----
        The method copies role/content only and strips content. Additional
        fields are discarded, and role alternation is not enforced. It does not
        insert or update the constructor system prompt; a later reset restores
        the original constructor instruction. Direct external mutations of the
        public messages list bypass these checks.

        """

        if not isinstance(messages, list):
            raise ValueError("Saved chat history must be a list.")

        checked: list[dict[str, str]] = []
        for index, message in enumerate(messages):
            if not isinstance(message, dict):
                raise ValueError("Every saved chat message must be a mapping.")

            role = message.get("role")

            if role not in _ROLES:
                raise ValueError("A saved chat message has an invalid role.")
            if role == SYSTEM_ROLE and index != 0:
                raise ValueError("A system message can only appear first.")

            content = message.get("content")

            if not isinstance(content, str) or not content.strip():
                raise ValueError("A saved chat message has empty content.")

            checked.append(
                {
                    "role": role,
                    "content": content.strip(),
                }
            )

        self.messages = checked

    def _new_history(self: ChatSession) -> list[dict[str, str]]:
        """Create the initial conversation history.

        Returns
        -------
        list[dict[str, str]]
            Empty history when no system prompt is configured, otherwise a
            single normalized ``SYSTEM_ROLE`` message.

        """

        if self._system_prompt is None:
            return []

        return [
            {
                "role": SYSTEM_ROLE,
                "content": self._system_prompt,
            }
        ]


def _check_system_prompt(value: str | None) -> str | None:
    """Validate and normalize an optional system instruction.

    Parameters
    ----------
    value: str | None
        System instruction to validate.

    Returns
    -------
    str | None
        Stripped non-empty instruction or ``None``.

    Raises
    ------
    ValueError
        If ``value`` is not ``None`` or non-empty text.

    """

    if value is None:
        return None

    if not isinstance(value, str) or not value.strip():
        raise ValueError("system_prompt must be non-empty text or None.")

    return value.strip()
