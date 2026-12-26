"""Run repository and model operations behind the desktop interface.

``ChatEngine`` converts frontend requests into synchronous KíLín operations
and emits structured status, progress, result, and error events. The module's
entry point reads newline-delimited JSON commands from standard input and
writes newline-delimited JSON events to standard output. Backend diagnostic
output is redirected into trace events so it does not corrupt that protocol.

A workspace is a managed directory containing copied sources, configuration,
indexes, and conversations. It is not an operating-system execution sandbox.
The engine can download a catalog model when explicitly requested and can
load models according to project settings. The process entry point enables
complete diagnostic tracing, which can retain conversation and source
content.

Ordinary commands are processed sequentially. A dedicated input thread
signals answer cancellation immediately while dispatch and interactive tool
choices consume commands from a shared queue. Cooperative cancellation keeps
loaded models available; a process-level stop terminates the engine instead.

Key Features
------------

- **Workspace preparation**

    Preview sources, copy selected files, and create or resume configured
    projects.

- **Conversation management**

    Reuse loaded sessions when switching or branching stored conversations.

- **Event protocol**

    Report operations through an injected event sink or the JSON-line process
    protocol.

Module Structure
----------------

- ``ChatEngine``

    Coordinate synchronous backend operations for the desktop frontend.

- ``main``

    Read one JSON command per line and emit one JSON event per line.

Examples
--------
>>> import kilin.gui.engine
>>> from pathlib import Path
>>> events = []
>>> engine = kilin.gui.engine.ChatEngine(
...     Path("/path/to/workspaces"), events.append,
... )
>>> engine.close()

This constructs the coordinator without loading a model. Use the desktop
interface or the documented engine methods to open a project.

"""

from __future__ import annotations

from configparser import ConfigParser, Error as ConfigError
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import asdict, replace
import json
from pathlib import Path
import math
from queue import Queue
import re
import sys
from threading import Event, Lock, Thread
from time import perf_counter
from typing import Callable, Final
from uuid import uuid4

from kilin._evidence_provenance import _source_location
from kilin._model_completion import GenerationCancelled
from kilin._trace_project import OPERATION_RECORDING_VERSION
from kilin.llm import (
    GenerationSettings, inspect_llm_settings, read_llm_settings,
    read_llm_overrides, write_llm_overrides,
)
from kilin.llm._inspection import apply_editor_edits
from kilin.llm._preferences import (
    initialize_llm_settings, resolve_overrides, validate_initial_overrides,
)
from kilin.model_settings import (
    SourceCardGenerationSettings,
    read_source_card_generation_settings,
    write_source_card_generation_settings,
)
from kilin.source_card_policy import (
    SourceCardPolicy,
    read_source_card_policy,
    write_source_card_policy,
)
from kilin.atomic_writes import atomic_write_text
from kilin.gui._outline import outline_data, remembered_data
from kilin.gui._paths import (
    default_workspace_directory,
    gui_install_command,
    projects_folder_confirmed,
)
from kilin.gui.preferences import (
    TERMS_VERSION,
    copyright_notice,
    default_appearance,
    default_backend,
    default_effort_levels,
    default_embedding_model,
    default_query_format,
    default_router_model,
    default_search_depth,
    required_models,
    terms_accepted,
    terms_text,
    validate_effort_levels,
    validate_model_id,
    validate_search_depth,
    write_defaults,
)
from kilin.gui._report_pdf import write_report_pdf
from kilin.gui._source_organization import (
    SourceOrganizationCommands,
    inspect_payload,
    lifecycle_payload,
    record,
)
from kilin.source_manifest import SourceLifecycleResult, read_source_manifest
from kilin.gui.model_settings import (
    DEFAULT_LEVEL,
    LEVEL_COUNT,
    PROFILE_FILE,
    read_effort_levels,
    read_router_model,
    read_search_depth,
    save_project_settings,
    write_effort_levels,
    write_router_model,
    write_search_depth,
)
from kilin.gui.model_catalog import (
    MODEL_CHOICES,
    cached_model_roles,
    downloaded_models,
    installed_backends,
    model_choices,
    thinking_switches,
)
from kilin import ConversationTurn, RAGSession, prepare_sources_workspace
from kilin.workspace import (
    _source_records,
    add_project_sources,
    default_workspace_path,
    find_source_changes,
    preview_project_sources,
    _filter_source_formats,
    remove_workspace_sources,
    sync_project_sources,
)
from kilin.tool_settings import project_tool_settings, save_tool_settings
from kilin.plugins import _project_plugin_snapshot
from kilin.settings_info import get_settings_info
from kilin.project_behavior import (
    PROJECT_BEHAVIOR_FILE,
    effective_project_type,
    project_behavior_settings,
    save_project_behavior,
)
from kilin.workspace_resources import PROJECT_SOURCES_DIRECTORY
from kilin.project_files import (
    add_project_files,
    create_project_folder,
    list_project_files,
    remove_project_files,
    replace_project_file,
)
from kilin.conversation_format import (
    conversation_state,
    read_conversation_json,
)
from kilin.conversation_memory.feedback import (
    FeedbackSnapshot, FeedbackStore,
)
from kilin.conversation_memory.remembered import RememberedStore
from kilin.conversation_memory.inspection import (
    inspect_memory_messages,
    read_memory_summaries,
)
from kilin.conversation_memory.persistence import (
    memory_index_path,
    read_memory_index,
)
from kilin.conversation_ownership import ConversationFileLock
from kilin.conversations import ConversationInfo, ConversationStore
from kilin.huggingface import download_model
from kilin.languages import MESSAGES
from kilin._seeds import new_seed, parse_seed
from kilin.project_type import (
    _ID_PATTERN, load_project_types, project_type, project_type_catalog,
)
from kilin.project import (
    project_type_ids,
    ProjectAlreadyExistsError,
    WorkspaceOccupiedError,
    QAProject,
    ProjectProfile,
    configure_project,
    default_project_profile,
    delete_project,
    open_project,
)
from kilin.project_layout import validate_project_sources
from kilin.remember_message import remember_message
from kilin.remembering import REMEMBERING
from kilin.repository import (
    DEFAULT_EXTENSIONS, _source_access_error, scan_repository,
)
from kilin.repository_reason_codes import (
    SELECTION_REASON_CODES,
    SELECTION_REASON_EMPTY_FILE,
    SELECTION_REASON_FILE_TOO_LARGE,
    SELECTION_REASON_UNSUPPORTED_SOURCE_FORMAT,
)
from kilin.runtime import (
    BACKEND_AUTO,
    BACKEND_MLX,
    BACKEND_TORCH,
    choose_backend,
)
from kilin.sources.sources import _unsupported_format_reason
from kilin.sources._text_cache import _ocr_available
from kilin.tools import (
    PLAN_CHOICE_CANCEL,
    PLAN_CHOICE_CHOICES,
    PlanChoice,
    ToolPlan,
)
from kilin.trace_logging import (
    FAILURE_POLICY_WARN,
    NullTraceLogger,
    TraceConfig,
    TraceLogger,
    TraceSink,
    TraceTextStream,
    _project_trace_logger,
)

__all__ = [
    "ChatEngine",
    "main",
]

ROOT = Path(__file__).resolve().parents[2]
# The engine adds this phase to RAGSession's answer phases while it switches
# the chat model before a question; the page shows it as its own step.
ENGINE_PHASE_LOADING_MODEL: Final[str] = "loading_model"
# Settings the index records: changing any of them rebuilds the index.
_INDEXING_SETTINGS: Final[frozenset[str]] = frozenset(
    ("extensions", "max_file_bytes", "target_tokens", "max_tokens",
     "overlap_tokens", "ocr_mode")
)
EventSink = Callable[[dict[str, object]], None]
_WORDS: Final = MESSAGES.chats


class _AnswerStream:
    """Batch generated text into a few frontend events per second.

    Parameters
    ----------
    send: Callable[..., None]
        Callback publishing accumulated text to the frontend.
    interval: float, optional
        Minimum interval between progress notifications in seconds.
        Defaults to ``0.08``.

    """

    def __init__(
        self, send: Callable[..., None], interval: float = 0.08
    ) -> None:
        """Initialize buffered answer text and its notification interval.

        Parameters
        ----------
        send: Callable[..., None]
            Callback used to emit streamed text events.
        interval: float, optional
            Minimum time in seconds between streamed updates. Defaults
            to 0.08.

        """

        self._send = send
        self._interval = interval
        self._pieces: list[str] = []
        self._last = 0.0

    def add(self, text: str) -> None:
        """Buffer new answer text and emit it after the time threshold.

        Parameters
        ----------
        text: str
            Newly generated assistant text to append to the stream.

        """

        self._pieces.append(text)
        if perf_counter() - self._last >= self._interval:
            self.flush()

    def flush(self) -> None:
        """Emit buffered answer text and update the last-flush time."""

        if self._pieces:
            self._send("answer_delta", text="".join(self._pieces))
            self._pieces.clear()
        self._last = perf_counter()


def _answer_settings_payload(profile: ProjectProfile) -> dict[str, object]:
    """Return the active quick control and both project temperatures.

    Parameters
    ----------
    profile: ProjectProfile
        Authoritative saved project profile.

    Returns
    -------
    dict[str, object]
        GUI snapshot, including the inactive mode for correlated saves. The
        seed is text, because JavaScript rounds large numbers.

    """

    return {
        "temperature": profile.temperature_for(profile.thinking),
        "nonthinking_temperature": profile.temperature,
        "thinking_temperature": profile.thinking_temperature,
        "thinking": profile.thinking,
        "max_new_tokens": profile.max_new_tokens,
        "seed": _seed_text(profile.seed),
    }


def _seed_text(seed: int | None) -> str | None:
    """Write a seed for the page, which would round a large number.

    Parameters
    ----------
    seed: int | None
        Seed of a project or a turn.

    Returns
    -------
    str | None
        Its decimal digits, or None without a seed.

    """

    return None if seed is None else str(seed)


class ChatEngine:
    """Coordinate synchronous backend operations for the desktop frontend.

    Parameters
    ----------
    sandbox: pathlib.Path
        Parent directory for default workspaces and saved-project discovery.
        This name does not imply execution isolation.
    emit: EventSink
        Callable receiving one structured event dictionary at a time.
    trace_enabled: bool, optional
        Whether activated conversations use detailed tracing. The process entry
        point passes True even though the constructor default is False.
    read_command: Callable[[], dict[str, object] | None] | None, optional
        Reads the next frontend command while an answer waits for the user to
        confirm a tool plan; None runs plans without asking. Defaults to None.

    Attributes
    ----------
    session: RAGSession | None
        Currently loaded project/model coordinator, or None before
        activation/after close.
    conversation_store: ConversationStore | None
        Registry of named conversations for the current project.
    active_conversation: ConversationInfo | None
        Metadata for the active conversation.
    project_trace: TraceSink
        Shared project-level diagnostic sink, or a null sink.
    conversation_trace: TraceSink
        Active conversation diagnostic and checkpoint sink, or a null sink.
    active_trace: TraceSink
        Property exposing the active conversation trace to backend output.

    Methods
    -------

    **Startup and model configuration.**

    readiness()
        Report runtime packages and the preferred models' availability.
    use_installed_models()
        Use installed models in place of missing preferred ones.
    install_required_models()
        Download missing GUI models with live byte progress and timing.
    settings(type_id, workspace)
        Emit saved or default settings and cached model IDs.
    download(model_id)
        Download only a model explicitly chosen from the GUI catalog.
    model_generation_settings(request)
        Inspect or save one mode of model-specific generation settings.
    apply_model_settings(request)
        Apply confirmed model edits and retain the active chat.
    save_answer_settings(settings)
        Save answer settings changed outside a question, e.g. Thinking.

    **Project discovery and sources.**

    list_saved_projects(workspace)
        Report recognized projects, including unavailable types, newest first.
    resume_project(directory, conversation_id=None)
        Reopen a saved project and optionally restore its exact chat.
    preview(sources, extensions, max_file_bytes, workspace)
        List eligible files before copying any source.
    open_project(sources, type_id, workspace, ...)
        Create and activate a new, independently owned workspace.
    check_sources(sources)
        Tell the user what adding these sources would copy.
    add_project_sources(sources, decisions)
        Add confirmed sources and restore the active chat.
    remove_project_sources(paths)
        Delete managed source copies through the core and reindex.
    sync_sources(decisions)
        Apply the user's choice for each changed source, then reindex.
    source_organization(request)
        Inspect or explicitly edit accepted semantic source organization.
    edit_folder(folder, operation)
        Delegate editing outputs/ and templates/ to the core API.
    rename_project(name)
        Rename the active workspace folder, then reopen the same chat.
    delete_project(directory)
        Move a closed project into the deleted folder beside it.
    apply_indexing_settings(settings)
        Save the open project's indexing settings and rebuild its index.
    save_source_card_settings(request)
        Save the project-owned policy and independent card-model settings.
    regenerate_source_cards()
        Regenerate only source cards using the dedicated model.

    **Answering and evidence.**

    ask(question, retrieval_count=None, ...)
        Emit progress, saved answer, and evidence events.
    regenerate(turn_uuid, retrieval_count=None, ...)
        Answer the last question again and replace its answer.
    regeneration(request)
        Tell the page whether the last answer can be regenerated.
    outline(request)
        Send the page the outline of the open conversation.
    cancel_answer()
        Stop the running answer at its next generated token.

    **Application plugins and project tools.**

    plugin_management(request)
        Handle a correlated application-level plugin management request.
    versions(request_id)
        Report the application inventory and active project origin.
    tool_settings()
        Send the tools the open project can use, with their settings.
    save_tool_settings(name, settings)
        Save one tool's settings for the open project.

    **Setting descriptions.**

    settings_info()
        Return core- and tool-owned setting metadata for clients.

    **Project behavior.**

    behavior_settings()
        Send the project-wide and intent editors for the open project.
    conversation_feedback(project)
        Return a revisioned snapshot of user feedback for a project.
    save_message_feedback(request)
        Update one saved question or answer with revision checking.
    change_remembered(request)
        Remember a message, change or remove what KíLín remembers, or keep a
        chat out of the project overview.
    memory_messages(project, offset=0)
        Inspect saved messages and their current memory eligibility.
    memory_summaries(project, request)
        Read the latest saved trace summaries for remembered messages.
    set_memory_exclusion(request)
        Exclude or restore one memory without changing its rating.
    memory_status(project)
        Report persisted memory-index counts without loading models.
    sync_memory_index(project)
        Update the project's derived memory index without source indexing.
    save_behavior_settings(project, scope, intent_id, ...)
        Save validated behavior overrides with revision checking.

    **Conversations.**

    create_conversation(branch=False, ...)
        Create an empty conversation or branch the selected conversation.
    select_conversation(conversation_id)
        Switch conversations while retaining loaded project resources.
    rename_conversation(conversation_id, name)
        Rename one conversation without changing its saved state.
    delete_conversation(conversation_id)
        Archive one conversation and select a remaining conversation.
    reset()
        Always create a new conversation for recorded-experiment replay.

    **Lifecycle.**

    close()
        Release the loaded backend session.

    Notes
    -----
    Most public action methods catch operation failures and emit error events
    rather than raising them to the frontend. Errors in the event sink or
    error-reporting path can still propagate. Calls are sequential in the
    child-process protocol, not independently scheduled jobs.

    """

    def __init__(
        self,
        sandbox: Path,
        emit: EventSink,
        *,
        trace_enabled: bool = False,
        read_command: Callable[[], dict[str, object] | None] | None = None,
    ) -> None:
        """Keep one session and send structured updates to the window.

        Parameters
        ----------
        sandbox: pathlib.Path
            Default parent folder for local project workspaces.
        emit: EventSink
            Callback that forwards an event to the web page.
        trace_enabled: bool, optional
            Whether each opened project receives its own detailed trace.
            Defaults to ``False``.
        read_command: Callable[[], dict[str, object] | None] | None, optional
            Returns the next frontend command, or None when input ended.
            Used only while a tool plan waits for the user's choice.
            Defaults to ``None`` (plans run without asking).

        Raises
        ------
        ValueError
            If trace_enabled is not an exact Boolean.

        """

        self.sandbox = sandbox
        self.emit = emit
        if type(trace_enabled) is not bool:
            raise ValueError("trace_enabled must be True or False.")
        self.trace_enabled = trace_enabled
        self.read_command = read_command
        # Set from the input thread by Stop; checked by every model call.
        self._answer_stop = Event()
        self._answering = False
        self._source_organization_commands = SourceOrganizationCommands()
        self.project_trace: TraceSink = NullTraceLogger()
        self._creation_defaults: tuple[str, dict[str, object]] | None = None
        self.conversation_trace: TraceSink = NullTraceLogger()
        self.session: RAGSession | None = None
        self.conversation_store: ConversationStore | None = None
        self.active_conversation: ConversationInfo | None = None

    @property
    def active_trace(self) -> TraceSink:
        """Return the active conversation trace or a harmless no-op trace.

        Returns
        -------
        TraceSink
            The active conversation trace or a harmless no-op trace.

        """

        return self.conversation_trace

    def _start_conversation_trace(
        self,
        project_directory: Path,
        conversation: ConversationInfo | None = None,
    ) -> None:
        """Open a conversation trace and its shared project trace.

        Parameters
        ----------
        project_directory: pathlib.Path
            Managed project owning both trace files.
        conversation: ConversationInfo | None, optional
            Registered conversation metadata for the state to activate.
            Defaults to None.

        Raises
        ------
        RuntimeError
            If no conversation store is open, or if the project trace belongs
            to another project. The previous traces stay in use.

        Notes
        -----
        The conversation file has an exclusive session lease. The shared
        project file survives conversation switches and takes only short
        write leases. Both use the same project sequence.

        """

        if not self.trace_enabled:
            self.conversation_trace = NullTraceLogger()
            return
        if conversation is None or self.conversation_store is None:
            raise RuntimeError("Conversation store is not open.")
        trace_path = self.conversation_store.state_path(conversation)
        project_path = project_directory / "logs" / "traces" / "project.json"
        old_conversation = self.conversation_trace
        old_project = self.project_trace
        conversation_trace = TraceLogger(
            TraceConfig(
                enabled=True,
                output_path=trace_path,
                failure_policy=FAILURE_POLICY_WARN,
            ),
            default_directory=trace_path.parent,
            project_directory=project_directory,
        )
        project_trace = old_project
        try:
            if not project_trace.enabled:
                project_trace = _project_trace_logger(
                    TraceConfig(
                        enabled=True, failure_policy=FAILURE_POLICY_WARN
                    ),
                    project_directory,
                )
            elif Path(project_trace.output_path).resolve() != (
                project_path.resolve()
            ):
                raise RuntimeError("The project trace belongs elsewhere.")
            self.conversation_trace = conversation_trace
            self.project_trace = project_trace
            conversation_trace.emit(
                "conversation.trace.started",
                component="gui_engine",
                data={
                    "scope": "conversation",
                    "entrypoint": "gui",
                    "project_directory": str(project_directory),
                    "conversation": asdict(conversation),
                },
            )
            self._send(
                "trace_ready",
                trace_path=str(conversation_trace.readable_path),
                scope="conversation",
                conversation_id=conversation.conversation_id,
            )
        except BaseException:
            self.conversation_trace = old_conversation
            self.project_trace = old_project
            try:
                conversation_trace.close(emit_event=False)
            finally:
                if project_trace is not old_project:
                    project_trace.close()
            raise

    def _close_conversation_trace(self) -> None:
        """Close the current conversation trace and release its lease."""

        trace = self.conversation_trace
        self.conversation_trace = NullTraceLogger()
        trace.close()

    def _close_traces(self) -> None:
        """Close both owned sinks, even if conversation cleanup fails."""

        try:
            self._close_conversation_trace()
        finally:
            trace = self.project_trace
            self.project_trace = NullTraceLogger()
            trace.close()

    def _detach_conversation_trace(self) -> None:
        """Release the already archived conversation trace without writing.

        Its numbered events remain in the archive. The project trace stays
        open for the replacement conversation.

        """

        if isinstance(self.conversation_trace, TraceLogger):
            self.conversation_trace.close(emit_event=False)
        self.conversation_trace = NullTraceLogger()

    def _store_ownership(
        self, conversation_id: str
    ) -> ConversationFileLock | None:
        """Borrow the active trace or RAG file lease for store mutations.

        Parameters
        ----------
        conversation_id: str
            Conversation being modified by the store.

        Returns
        -------
        ConversationFileLock | None
            Held ownership of the currently active file, or None when the
            operation targets another conversation.

        Notes
        -----
        The store validates borrowed ownership and never releases it. This
        permits GUI metadata changes and archival while RAG or a trace logger
        holds the active conversation's exclusive lock. The trace itself can
        own the lease before RAG model initialization finishes.

        """

        if (
            self.active_conversation is None
            or conversation_id != self.active_conversation.conversation_id
        ):
            return None
        if isinstance(self.conversation_trace, TraceLogger):
            return self.conversation_trace._file_lock
        if self.session is not None:
            return self.session._active_conversation_lock()
        return None

    def _store_state_writer(
        self, conversation_id: str
    ) -> Callable[[Mapping[str, object]], None] | None:
        """Return the current trace writer for active GUI metadata.

        Parameters
        ----------
        conversation_id: str
            Registered conversation whose metadata will be changed.

        Returns
        -------
        Callable[[Mapping[str, object]], None] | None
            The active trace state writer, or None for a nonactive
            conversation or when tracing is disabled.

        Notes
        -----
        The store invokes this writer once, under the borrowed trace
        ownership token, instead of separately replacing the JSON.

        """

        if (
            self.active_conversation is not None
            and conversation_id == self.active_conversation.conversation_id
            and isinstance(self.active_trace, TraceLogger)
        ):
            return self.active_trace.update_conversation
        return None

    def _store_name(
        self, conversation_id: str, name: str
    ) -> ConversationInfo:
        """Save the name of a conversation, also of the open one.

        Parameters
        ----------
        conversation_id: str
            Registered conversation.
        name: str
            Its new name.

        Returns
        -------
        ConversationInfo
            Conversation with the name as it was saved.

        """

        renamed = self.conversation_store.rename(
            conversation_id,
            name,
            ownership=self._store_ownership(conversation_id),
            state_writer=self._store_state_writer(conversation_id),
        )
        if (
            self.active_conversation is not None
            and conversation_id == self.active_conversation.conversation_id
        ):
            self.active_conversation = renamed
        return renamed

    def _send(self, event: str, **data: object) -> None:
        """Pass one named event dictionary to the configured frontend sink.

        Parameters
        ----------
        event: str
            Frontend event name stored under the event key.
        **data: object
            Additional fields merged into the emitted frontend event.

        Notes
        -----
        The event dictionary is constructed synchronously. Sink exceptions are
        not suppressed.

        """

        self.emit({"event": event, **data})

    def _report_error(
        self,
        event_type: str,
        error: BaseException,
        message: str,
        **event_fields: object,
    ) -> None:
        """Trace one backend failure and show a short GUI message.

        Parameters
        ----------
        event_type: str
            Structured trace event name describing the failed engine operation.
        error: BaseException
            Caught backend exception to record before reporting the frontend
            error.
        message: str
            User-facing explanation included in the error event.
        **event_fields: object
            Optional operation-specific recovery information for the GUI.

        Notes
        -----
        Records the traceback through the active sink and sends an error event
        containing the readable trace path when available. A failure while
        tracing or emitting this error can propagate.

        """

        project_event = event_type.startswith((
            "gui.project.", "gui.project_", "gui.sources.",
            "gui.indexing.", "gui.models.", "gui.model.", "gui.folder.",
            "gui.tool_settings.", "gui.source_cards.",
            "gui.answer_settings.", "gui.conversation_",
        ))
        trace = (
            self.project_trace if project_event and self.project_trace.enabled
            else self.active_trace
        )
        trace.exception(
            event_type,
            error,
            component="gui_engine",
        )
        self._send(
            "error",
            message=message,
            trace_path=(
                str(trace.readable_path)
                if trace.readable_path is not None
                else None
            ),
            **event_fields,
        )

    def readiness(self) -> None:
        """Report runtime packages and the preferred models' availability.

        Notes
        -----
        The required models are those for the saved preferred backend,
        resolved by platform policy only when the preference is ``auto``.
        An unsupported explicit backend is reported as unavailable without
        choosing a replacement backend. For each missing model, the closest
        installed model of the same role may be offered as a replacement;
        ``can_use_installed`` also requires a usable backend runtime.
        ``ready`` covers the runtime and models; setup also needs the
        projects folder confirmed (``folder_confirmed``) and the current
        terms of use accepted (``terms_accepted``).

        """

        try:
            try:
                backend = _setup_backend()
                unavailable_reason = ""
            except ValueError as error:
                # Preserve an explicit unsupported choice for a useful
                # readiness report; never substitute another backend.
                backend = default_backend()
                if backend not in (BACKEND_MLX, BACKEND_TORCH):
                    raise
                unavailable_reason = str(error)
            packages = installed_backends()
            environment_ready = (
                packages.get(backend, False) and not unavailable_reason
            )
            entries = downloaded_models()
            cached = {str(item["model_id"]) for item in entries}
            required = required_models(backend)
            missing = [
                model_id for model_id in required if model_id not in cached
            ]
            replacements = _installed_replacements(
                missing, cached_model_roles(entries), backend
            )
            self._send(
                "readiness",
                backend=backend,
                environment_ready=environment_ready,
                unavailable_reason=unavailable_reason,
                required_models=required,
                cached_models=sorted(cached),
                missing_models=missing,
                replacements=replacements,
                can_use_installed=environment_ready
                and bool(missing) and len(replacements) == len(missing),
                ready=environment_ready and not missing,
                install_command=gui_install_command(backend),
                install_commands={
                    selected: gui_install_command(selected)
                    for selected in (BACKEND_MLX, BACKEND_TORCH)
                },
                projects_folder=str(default_workspace_directory()),
                folder_confirmed=projects_folder_confirmed(),
                terms=terms_text(),
                terms_version=TERMS_VERSION,
                terms_accepted=terms_accepted(),
                copyright=copyright_notice(),
            )
        except Exception as error:
            self._report_error("gui.readiness.failed", error, str(error))

    def use_installed_models(self) -> None:
        """Use installed models in place of missing preferred ones.

        Notes
        -----
        Each missing model is replaced by the installed model of the same
        role (language or embedding) and preferred backend whose size is
        closest,
        in the effort levels, router, and embedding preferences. The
        change is saved in the app-wide preferences and reported with
        ``installed_models_used``; readiness is then checked again.

        """

        try:
            backend = _setup_backend()
            entries = downloaded_models()
            cached = {str(item["model_id"]) for item in entries}
            missing = [
                model_id
                for model_id in required_models(backend)
                if model_id not in cached
            ]
            chosen = _installed_replacements(
                missing, cached_model_roles(entries), backend
            )
            levels = [
                {**level, "model": chosen.get(level["model"], level["model"])}
                for level in default_effort_levels(backend)
            ]
            router = default_router_model(backend)
            embedding = default_embedding_model(backend)
            saved = write_defaults(
                {
                    "effort_levels": {backend: levels},
                    "router_models": {backend: chosen.get(router, router)},
                    "embedding_models": {
                        backend: chosen.get(embedding, embedding)
                    },
                }
            )
            self.active_trace.emit(
                "gui.preferences.installed_models_used",
                component="gui_engine",
                data={"replacements": chosen},
            )
            self._send(
                "installed_models_used",
                replacements=chosen,
                preferences=saved,
                **_preference_payload(),
            )
            self.readiness()
        except Exception as error:
            self._report_error(
                "gui.preferences.failed",
                error,
                f"Could not switch to installed models: {error}",
            )

    def install_required_models(self) -> None:
        """Download missing models for the selected setup backend.

        Notes
        -----
        An explicit backend choice is never replaced by ``auto``. If its
        runtime is unavailable, installation fails before downloading.

        """

        started = perf_counter()
        try:
            backend = _setup_backend()
            if not installed_backends().get(backend, False):
                raise RuntimeError(
                    f"The {backend.upper()} runtime is not installed. Install "
                    f"it with `{gui_install_command(backend)}`, then restart "
                    "KíLín."
                )
            cached = {str(item["model_id"]) for item in downloaded_models()}
            missing = [
                model_id
                for model_id in required_models(backend)
                if model_id not in cached
            ]
            total = len(missing)
            if not missing:
                self._send("installation_complete", elapsed_seconds=0.0)
                self.readiness()
                return
            # The models in download order, so the page can mark each one.
            self._send(
                "installation_started",
                total=total,
                backend=backend,
                models=missing,
            )
            for index, model_id in enumerate(missing, start=1):
                model_seconds = self._download_with_progress(
                    model_id,
                    progress_event="installation_progress",
                    index=index,
                    total=total,
                    overall_started=started,
                )
                self._send(
                    "installation_model_complete",
                    index=index,
                    total=total,
                    model_id=model_id,
                    model_seconds=model_seconds,
                    elapsed_seconds=perf_counter() - started,
                )
            self._send(
                "installation_complete",
                elapsed_seconds=perf_counter() - started,
            )
            self.readiness()
        except Exception as error:
            self._report_error(
                "gui.installation.failed",
                error,
                f"Setup could not finish: {error}",
            )

    def _download_with_progress(
        self,
        model_id: str,
        *,
        progress_event: str,
        index: int = 1,
        total: int = 1,
        overall_started: float | None = None,
    ) -> float:
        """Download one model while emitting heartbeat and byte progress.

        Parameters
        ----------
        model_id: str
            Model identifier to download.
        progress_event: str
            Frontend event name for progress updates.
        index: int, optional
            One-based position of this model in the download sequence. Defaults
            to ``1``.
        total: int, optional
            Total number of models in the download sequence. Defaults to ``1``.
        overall_started: float | None, optional
            Monotonic start time for the full download operation. Defaults to
            ``None``.

        Returns
        -------
        float
            Elapsed time for the completed model download.

        """

        model_started = perf_counter()
        overall_started = (
            model_started if overall_started is None else overall_started
        )
        stopped = Event()
        progress_lock = Lock()
        completed = 0
        expected = 0

        def record_progress(current: int, byte_total: int) -> None:
            """Record monotonic download totals under the progress lock.

            Parameters
            ----------
            current: int
                Bytes transferred according to the latest callback.
            byte_total: int
                Current reported total download size in bytes.

            """

            nonlocal completed, expected
            with progress_lock:
                completed = max(completed, current)
                expected = max(expected, byte_total)

        def send_progress() -> None:
            """Send current download speed and progress to the frontend."""

            with progress_lock:
                current = completed
                byte_total = expected
            now = perf_counter()
            model_elapsed = max(0.0, now - model_started)
            rate = (
                current / model_elapsed if current and model_elapsed else 0.0
            )
            eta = (
                max(0.0, byte_total - current) / rate
                if byte_total > current and rate > 0
                else (0.0 if byte_total and current >= byte_total else None)
            )
            self._send(
                progress_event,
                index=index,
                total=total,
                model_id=model_id,
                elapsed_seconds=max(0.0, now - overall_started),
                model_elapsed_seconds=model_elapsed,
                completed_bytes=current,
                total_bytes=byte_total,
                bytes_per_second=rate,
                eta_seconds=eta,
            )

        def heartbeat() -> None:
            """Publish periodic download progress until the event is set."""

            while not stopped.wait(0.5):
                send_progress()

        send_progress()
        ticker = Thread(
            target=heartbeat,
            name="kilin-download-progress",
            daemon=True,
        )
        ticker.start()
        try:
            download_model(model_id, progress_callback=record_progress)
        finally:
            stopped.set()
            ticker.join(timeout=1.0)
        with progress_lock:
            if expected:
                completed = expected
        send_progress()
        return perf_counter() - model_started

    def list_saved_projects(self, workspace: str) -> None:
        """List recognized projects, including unavailable types, newest first.

        Parameters
        ----------
        workspace: str
            Explicit workspace path, or an empty string to discover saved
            projects in the engine workspace root.

        """

        catalog = project_type_catalog()
        projects = []
        for updated_at, folder, type_id in self._saved_projects(workspace):
            info = catalog.get(type_id)
            reason = (
                f"Project type {type_id!r} is not installed."
                if info is None else info.error
            )
            projects.append({
                "project": str(folder),
                "name": folder.name,
                "type_id": type_id,
                "updated_at": updated_at,
                "available": reason is None,
                "unavailable_reason": reason,
            })
        self._send("projects", projects=projects)

    def _saved_projects(
        self, workspace: str
    ) -> list[tuple[float, Path, str]]:
        """Recognize saved projects independently of type availability.

        Parameters
        ----------
        workspace: str
            Explicit workspace path, or an empty string to discover saved
            projects in the engine workspace root.

        Returns
        -------
        list[tuple[float, Path, str]]
            Recognized saved projects ordered from newest to oldest.

        Notes
        -----
        Discovery checks profiles, source layouts and modification times of
        profiles and conversations without loading a model. Invalid candidate
        profiles are skipped; the full project schema is checked when opening.

        """

        if workspace.strip():
            folders = [Path(workspace).expanduser()]
        elif self.sandbox.is_dir():
            folders = list(self.sandbox.iterdir())
        else:
            return []

        projects: list[tuple[float, Path, str]] = []
        for folder in folders:
            if not folder.is_dir() or folder.is_symlink():
                continue
            marker = folder / ".kilin-creating"
            if marker.exists() or marker.is_symlink():
                continue
            profile_path = folder / "profile.ini"
            if not profile_path.is_file() or profile_path.is_symlink():
                continue
            parser = ConfigParser()
            try:
                parser.read(profile_path, encoding="utf-8")
                saved_type_id = parser.get("project", "type_id")
                source_text = parser.get("project", "source")
                if not _ID_PATTERN.fullmatch(saved_type_id):
                    continue
                if source_text != PROJECT_SOURCES_DIRECTORY:
                    continue
                validate_project_sources(folder)
                chat_records = tuple(
                    (folder / "logs" / "traces").glob("conversation_*.json")
                )
                last_chat = max(
                    (
                        record.stat().st_mtime
                        for record in chat_records
                        if record.is_file() and not record.is_symlink()
                    ),
                    default=0,
                )
                recent = max(profile_path.stat().st_mtime, last_chat)
                projects.append((recent, folder, saved_type_id))
            except (ConfigError, OSError, ValueError):
                continue
        return sorted(
            projects,
            key=lambda item: (item[0], str(item[1])),
            reverse=True,
        )

    def _preflight_source_project(
        self, directory: str | Path, message: str, *,
        allow_mirror: bool = True, **event_fields: object,
    ) -> QAProject | None:
        """Validate current source authority before GUI side effects.

        Parameters
        ----------
        directory: str | pathlib.Path
            Workspace whose profile and ownership are checked by the core.
        message: str
            Context for a frontend-only error response.
        allow_mirror: bool, optional
            Permit mirrors for activation, inspection and local removal. False
            requires cumulative-import or manual ownership. Defaults to True.
        **event_fields: object
            Additional response fields, such as resume recovery state.

        Returns
        -------
        QAProject | None
            Current project, or None after reporting a rejected operation.

        Notes
        -----
        A rejected preflight never opens a conversation, initializes GUI
        settings, changes the live session, or appends a project trace.
        Schema and filesystem policy remain entirely in the core readers.

        """
        try:
            project = open_project(directory)
            _source_records(project.root, allow_mirror=allow_mirror)
        except Exception as error:
            self._send(
                "error", message=f"{message}: {error}", trace_path=None,
                **event_fields,
            )
            return None
        return project

    def resume_project(
        self, directory: str, conversation_id: str | None = None
    ) -> None:
        """Reopen a saved project and optionally restore its exact chat.

        Parameters
        ----------
        directory: str
            Workspace containing an existing profile.ini.
        conversation_id: str | None, optional
            Saved conversation to restore. If omitted, select the most
            recently updated conversation. Defaults to ``None``.

        """

        previous_released = False
        try:
            project = self._preflight_source_project(
                directory, "Could not resume the project",
                resume_released=False,
            )
            if project is None:
                return
            # Once closing starts, the previous UI cannot assume its
            # session remains usable if a subsequent load fails.
            previous_released = True
            self.close()
            conversation = self._open_conversation_store(
                project, conversation_id
            )
            self._start_conversation_trace(project.root, conversation)
            with self.project_trace.span(
                "gui.project.open", component="gui_engine",
                data={
                    "reason": "resume",
                    "conversation_id": conversation.conversation_id,
                    "requested_conversation_id": conversation_id,
                },
            ):
                self._activate_project(project, conversation)
            self._report_source_changes(project)
        except Exception as error:
            self._report_error(
                "gui.project.resume.failed",
                error,
                f"Could not resume the project: {error}",
                resume_released=previous_released,
            )
            # An activation error can leave a partially opened session.
            # Release it rather than retaining a project the GUI cannot use.
            if previous_released:
                self.close()
            elif self.session is None:
                self._close_traces()

    def _report_source_changes(self, project: QAProject) -> None:
        """Tell the frontend which originals changed since their import.

        Parameters
        ----------
        project: QAProject
            Reopened project whose copies are compared with their originals.

        Notes
        -----
        Sends ``source_changes`` only when a file can be imported, updated
        or removed, so the user can choose per file. Copies the user edited
        are listed but always kept. A failed check is traced but not shown:
        the project is already open and usable.

        """

        try:
            changes = find_source_changes(project)
        except Exception as error:
            self.project_trace.exception(
                "gui.sources.changes.failed", error, component="gui_engine"
            )
            return
        self.project_trace.emit(
            "gui.sources.changes.found", component="gui_engine", data=changes
        )
        if changes["added"] or changes["changed"] or changes["deleted"]:
            self._send("source_changes", **changes)

    @staticmethod
    def _source_card_settings(
        root: Path | None, type_id: str,
    ) -> dict[str, object]:
        """Resolve model and policy settings using only core readers.

        Parameters
        ----------
        root: pathlib.Path | None
            Existing project directory, or None for creation defaults.
        type_id: str
            Registered type providing source-card indexing defaults.

        Returns
        -------
        dict[str, object]
            Project policy and independent backend model selections.

        """

        item = project_type(type_id)
        policy = (
            read_source_card_policy(root, item) if root is not None
            else SourceCardPolicy(
                item.source_cards_enabled, item.source_card_kind,
                item.source_cards_automatic,
            )
        )
        return {
            "policy": asdict(policy),
            "models": {
                backend: asdict(read_source_card_generation_settings(
                    root, backend
                ))
                for backend in (BACKEND_MLX, BACKEND_TORCH)
            },
        }

    @staticmethod
    def _validate_source_card_settings(
        request: object,
    ) -> tuple[SourceCardPolicy, dict[str, SourceCardGenerationSettings]]:
        """Validate an entire GUI card-settings request before writing.

        Parameters
        ----------
        request: object
            Exact policy and two-backend generation settings payload.

        Returns
        -------
        tuple[SourceCardPolicy, dict[str, SourceCardGenerationSettings]]
            Validated policy and generation settings.

        Raises
        ------
        ValueError
            If required fields are missing, extra, or invalid.

        """

        if not isinstance(request, dict) or set(request) != {
            "policy", "models"
        }:
            raise ValueError("Invalid source-card settings request.")
        options = request["policy"]
        models = request["models"]
        if not isinstance(options, dict) or set(options) != {
            "enabled", "kind", "automatic"
        }:
            raise ValueError("Invalid source-card indexing policy.")
        policy = SourceCardPolicy(**options)
        if not isinstance(models, dict) or set(models) != {
            BACKEND_MLX, BACKEND_TORCH
        }:
            raise ValueError("Specify both source-card model backends.")
        keys = {
            "model_id", "thinking", "temperature",
            "max_input_tokens", "max_new_tokens",
        }
        validated = {}
        for backend, values in models.items():
            if not isinstance(values, dict) or set(values) != keys:
                raise ValueError("Invalid source-card model settings.")
            validated[backend] = SourceCardGenerationSettings(**values)
        first = validated[BACKEND_MLX]
        second = validated[BACKEND_TORCH]
        if first.fingerprint() != second.fingerprint():
            raise ValueError(
                "Source-card inference parameters are shared by backends."
            )
        return policy, validated

    @staticmethod
    def _card_summary(session: RAGSession) -> dict[str, int]:
        """Count persisted generation outcomes for GUI status displays.

        Parameters
        ----------
        session: RAGSession
            Live project with reconciled source-card outcomes.

        Returns
        -------
        dict[str, int]
            Total, valid, ineligible, failed, and embedded-card counts.

        """

        records = getattr(
            getattr(session, "source_cards", None), "records", ()
        )
        vectors = getattr(session, "source_card_vectors", None)
        return {
            "total": len(records),
            "valid": sum(
                item.result.status == "valid" for item in records
            ),
            "not_applicable": sum(
                item.result.status == "not_applicable"
                for item in records
            ),
            "failed": sum(
                item.result.status == "failed" for item in records
            ),
            "embedded": len(vectors.records) if vectors else 0,
        }

    @staticmethod
    def _pdf_ocr_status(
        session: RAGSession | None = None,
    ) -> dict[str, object]:
        """Describe local OCR resources and the current index's outcomes.

        Parameters
        ----------
        session: RAGSession | None, optional
            Prepared project, if available. Defaults to None for new
            projects, which have no accepted source index yet.

        Returns
        -------
        dict[str, object]
            Availability, selected PDF count, recognized document and page
            counts, raw and classified diagnostics, grouped environment
            failures and missing-cache count. Availability
            verifies local resources, not binary runtime compatibility.

        """

        summary = {
            "selected_pdf_count": 0, "recognized_documents": 0,
            "recognized_pages": 0, "diagnostics": [],
            "page_diagnostics": [], "environment_diagnostics": [],
            "missing_cache_count": 0,
        }
        describe = getattr(session, "_pdf_ocr_summary", None)
        if callable(describe):
            current = describe()
            if isinstance(current, dict):
                summary.update(current)
        return {**summary, "available": _ocr_available()}

    def settings(self, type_id: str, workspace: str) -> None:
        """Emit saved or default settings and cached model IDs.

        Parameters
        ----------
        type_id: str
            Registered project-type identifier.
        workspace: str
            Existing workspace path, or blank for new-project defaults.

        Notes
        -----
        Sends a ``settings`` event; no value is returned to the caller.

        """

        try:
            # Before the page knows the types, use the first available one.
            types = load_project_types()
            if not types:
                self._creation_defaults = None
                self._send(
                    "settings", profile=None, project_types=[],
                    project_type_error="No project types are available. "
                    "Restore a valid project type and restart KíLín.",
                )
                return
            type_items = [
                {
                    "type_id": item.id,
                    "label": item.display_name,
                    "intents": {
                        intent_id: intent_id.replace("_", " ").capitalize()
                        for intent_id in item.intents
                    },
                    "welcome_prompts": list(item.welcome_prompts),
                    "suggestions": list(item.suggestions),
                }
                for item in types.values()
            ]
            type_id = type_id or next(iter(types))
            if not workspace.strip() and type_id not in types:
                self._creation_defaults = None
                try:
                    project_type(type_id)
                except ValueError as error:
                    self._send(
                        "settings", profile=None, project_types=type_items,
                        project_type_error=str(error),
                    )
                    return
            profile_path = Path(workspace).expanduser() / "profile.ini"
            profile = (
                open_project(profile_path.parent).profile
                if workspace.strip() and profile_path.is_file()
                else replace(
                    default_project_profile(type_id),
                    # Generation comes from the core project profile;
                    # the GUI selects only application-specific defaults.
                    chat_mlx=str(
                        default_effort_levels(BACKEND_MLX)[DEFAULT_LEVEL][
                            "model"
                        ]
                    ),
                    chat_torch=str(
                        default_effort_levels(BACKEND_TORCH)[DEFAULT_LEVEL][
                            "model"
                        ]
                    ),
                    embedding_mlx=default_embedding_model(BACKEND_MLX),
                    embedding_torch=default_embedding_model(BACKEND_TORCH),
                    query_format=default_query_format(),
                )
            )
            entries = downloaded_models()
            cached = {str(item["model_id"]) for item in entries}
            root = profile_path.parent if profile_path.is_file() else None
            levels = _effort_levels_by_backend(root)
            depth = read_search_depth(root)
            routers = _router_models_by_backend(root)
            cards = self._source_card_settings(root, type_id)
            backend_preference = default_backend()
            if not workspace.strip():
                defaults = {
                    **asdict(profile),
                    "backend": backend_preference,
                    "allow_download": False,
                    "max_new_tokens": profile.max_new_tokens
                    if profile.max_new_tokens is not None else "none",
                    "_gui_effort_levels": levels,
                    "_gui_search_depth": depth,
                    "_gui_router_models": routers,
                    "_gui_source_cards": cards,
                    "_gui_llm_settings": {},
                }
                self._creation_defaults = (
                    type_id, json.loads(json.dumps(defaults))
                )
            session = getattr(self, "session", None)
            self._send(
                "settings",
                profile={**asdict(profile), "seed": _seed_text(profile.seed)},
                pdf_ocr=self._pdf_ocr_status(
                    session if session is not None and
                    root == session.project.root else None
                ),
                llm_settings=read_llm_settings(root),
                effort_levels=levels,
                default_effort_levels={
                    backend: default_effort_levels(backend)
                    for backend in (BACKEND_MLX, BACKEND_TORCH)
                },
                search_depth=depth,
                appearance=default_appearance(),
                # The backend chosen in KíLín setup for new projects.
                backend_preference=backend_preference,
                preferences=_preference_payload(),
                default_search_depth=default_search_depth(),
                router_models=routers,
                default_embedding_models={
                    backend: default_embedding_model(backend)
                    for backend in (BACKEND_MLX, BACKEND_TORCH)
                },
                default_router_models={
                    backend: default_router_model(backend)
                    for backend in (BACKEND_MLX, BACKEND_TORCH)
                },
                source_cards=cards,
                project_types=type_items,
                backend=choose_backend(BACKEND_AUTO),
                installed_backends=installed_backends(),
                supported_extensions=list(DEFAULT_EXTENSIONS),
                selection_reason_codes=dict(SELECTION_REASON_CODES),
                cached_models=sorted(cached),
                model_roles=cached_model_roles(entries),
                thinking_switches=thinking_switches(entries),
                model_choices=model_choices(cached),
                workspace_files=(
                    list_project_files(open_project(profile_path.parent))
                    if profile_path.is_file()
                    else []
                ),
                workspace=(
                    str(profile_path.parent.resolve())
                    if profile_path.is_file()
                    else ""
                ),
            )
        except Exception as error:
            self._report_error(
                "gui.settings.failed",
                error,
                str(error),
            )

    def download(self, model_id: str) -> None:
        """Download only a model explicitly chosen from the GUI catalog.

        Download progress is shown as an ongoing operation. The existing Stop
        control can interrupt its child process if the user changes their mind.

        Parameters
        ----------
        model_id: str
            One of the model IDs offered in the GUI's model panel.

        Notes
        -----
        Custom Hugging Face IDs and existing local paths are accepted. This can
        contact Hugging Face and write to its cache. Success emits refreshed
        model status; download/validation failures become error events.

        """

        try:
            model_id = validate_model_id(model_id)
            self._send("model_download_started", model_id=model_id)
            elapsed = self._download_with_progress(
                model_id,
                progress_event="model_download_progress",
            )
            self._send(
                "model_downloaded",
                model_id=model_id,
                elapsed_seconds=elapsed,
                thinking_switches=thinking_switches(downloaded_models()),
            )
        except Exception as error:
            self._report_error(
                "gui.model_download.failed",
                error,
                f"Could not download {model_id}: {error}",
            )

    def apply_model_settings(self, request: dict[str, object]) -> None:
        """Apply confirmed model edits and retain the active chat.

        Parameters
        ----------
        request: dict[str, object]
            Request parameters supplied by the frontend.

        """

        root = None
        old_profile = None
        old_levels = None
        old_router = None
        old_depth = None
        old_backend = None
        conversation_id = None
        profile_text = None
        changed_profile = False
        changed_runtime = False
        levels = None
        try:
            if request.get("effort_levels") is not None:
                levels = validate_effort_levels(request["effort_levels"])
                # The middle level's model is the project's chat model.
                chat_model = str(levels[DEFAULT_LEVEL]["model"])
            else:
                chat_model = validate_model_id(request["chat_model"])
            depth = (
                validate_search_depth(request["search_depth"])
                if request.get("search_depth") is not None
                else None
            )
            embedding_model = validate_model_id(request["embedding_model"])
            router_model = (
                validate_model_id(request["router_model"])
                if request.get("router_model")
                else None
            )
            query_format = request.get("query_format", "qwen3")
            if query_format not in {"qwen3", "plain"}:
                raise ValueError("Choose a supported embedding query format.")
            ids = {
                chat_model,
                embedding_model,
                *(str(level["model"]) for level in levels or ()),
                *((router_model,) if router_model else ()),
            }
            entries = downloaded_models()
            cached = {str(item["model_id"]) for item in entries}
            missing = sorted(
                model
                for model in ids
                if model not in cached
                and not Path(model).expanduser().is_dir()
            )
            if missing and request.get("download") is not True:
                raise ValueError(
                    "Confirm the model downloads before applying."
                )
            if self.session is not None:
                root = self.session.project.root
                old_profile = self.session.project.profile
                old_backend = self.session.backend
                old_levels = read_effort_levels(root, self.session.backend)
                old_router = read_router_model(root, self.session.backend)
                profile_text = (root / "profile.ini").read_text(
                    encoding="utf-8"
                )
                conversation_id = self.active_conversation.conversation_id
            self.project_trace.emit(
                "gui.models.change.requested",
                component="gui_engine",
                data={
                    "before": asdict(old_profile) if old_profile else None,
                    "before_levels": old_levels,
                    "chat_model": chat_model,
                    "embedding_model": embedding_model,
                    "query_format": query_format,
                    "effort_levels": levels,
                    "search_depth": depth,
                    "router_model": router_model,
                    "downloads": missing,
                },
            )
            for model_id in missing:
                self.project_trace.emit(
                    "gui.model.download.started",
                    component="gui_engine",
                    data={"model_id": model_id},
                )
                self._send("model_download_started", model_id=model_id)
                elapsed = self._download_with_progress(
                    model_id, progress_event="model_download_progress"
                )
                self.project_trace.emit(
                    "gui.model.download.completed",
                    component="gui_engine",
                    data={"model_id": model_id},
                )
                self._send(
                    "model_downloaded",
                    model_id=model_id,
                    elapsed_seconds=elapsed,
                    thinking_switches=thinking_switches(downloaded_models()),
                )
            if root is None:
                # No project is open: these become the defaults new
                # projects start from (user preferences over package defaults).
                backend = request.get("backend")
                if backend not in (BACKEND_MLX, BACKEND_TORCH):
                    backend = _setup_backend()
                changes: dict[str, object] = {
                    "embedding_models": {backend: embedding_model},
                    "query_format": query_format,
                }
                if levels is not None:
                    changes["effort_levels"] = {backend: levels}
                if depth is not None:
                    changes["search_depth"] = depth
                if router_model is not None:
                    changes["router_models"] = {backend: router_model}
                write_defaults(changes)
            rebuilt = False
            if root is not None:
                backend = self.session.backend
                rebuilt = (
                    embedding_model != old_profile.embedding_model(backend)
                    or query_format != old_profile.query_format
                )
                settings = {
                    f"chat_{backend}": chat_model,
                    f"embedding_{backend}": embedding_model,
                    "query_format": query_format,
                }
                self._send(
                    "status",
                    message=(
                        "Rebuilding the embedding index…"
                        if rebuilt
                        else "Applying model settings…"
                    ),
                )
                # Explicitly confirm the change in the trace before releasing
                # the models; the replacement uses the same conversation file.
                self.project_trace.emit(
                    "gui.models.change.confirmed",
                    component="gui_engine",
                    data={**settings, "reindex_required": rebuilt},
                )
                # RAGSession switches chat models in place only on MLX;
                # other backends load the new model by reopening.
                reopen = rebuilt or (
                    chat_model != old_profile.chat_model(backend)
                    and backend != BACKEND_MLX
                )
                if not reopen and chat_model != old_profile.chat_model(
                    backend
                ):
                    self.session.use_chat_model(chat_model)
                    changed_runtime = True
                project = configure_project(
                    root, settings, trace=self.project_trace
                )
                changed_profile = True
                if levels is not None:
                    write_effort_levels(root, backend, levels)
                if depth is not None:
                    old_depth = read_search_depth(root)
                    write_search_depth(root, depth)
                if router_model is not None:
                    write_router_model(root, backend, router_model)
                if reopen:
                    self.close()
                    self._reopen_project_conversation(project, conversation_id)
                else:
                    self.session.project = project
                    if router_model is not None:
                        self.session.use_router_model(router_model)
                self.project_trace.emit(
                    "gui.models.change.applied",
                    component="gui_engine",
                    data={
                        **settings,
                        "effort_levels": levels,
                        "search_depth": depth,
                        "router_model": router_model,
                        "reindexed": rebuilt,
                    },
                )
            profile = (
                self.session.project.profile
                if self.session is not None
                else None
            )
            self._send(
                "models_applied",
                preferences=_preference_payload(),
                effort_levels=(
                    _effort_levels_by_backend(self.session.project.root)
                    if profile is not None
                    else None
                ),
                router_models=(
                    _router_models_by_backend(self.session.project.root)
                    if profile is not None
                    else None
                ),
                search_depth=(
                    read_search_depth(self.session.project.root)
                    if profile is not None
                    else None
                ),
                profile=asdict(profile) if profile is not None else None,
                cached_models=sorted(cached | set(missing)),
                model_roles=cached_model_roles(downloaded_models()),
                thinking_switches=thinking_switches(downloaded_models()),
                reindexed=rebuilt,
            )
        except Exception as error:
            if root is not None and (changed_profile or changed_runtime):
                try:
                    (root / "profile.ini").write_text(
                        profile_text, encoding="utf-8"
                    )
                    write_effort_levels(root, old_backend, old_levels)
                    write_router_model(root, old_backend, old_router)
                    if old_depth is not None:
                        write_search_depth(root, old_depth)
                    self.close()
                    self._reopen_project_conversation(
                        open_project(root), conversation_id
                    )
                except Exception:
                    self._send(
                        "backend_failed",
                        message="Reload failed. Reopen the project to retry.",
                    )
            self._report_error(
                "gui.models.change.failed",
                error,
                f"Could not apply model settings: {error}",
            )

    def preview(
        self,
        sources: list[str],
        extensions: list[str],
        max_file_bytes: int,
        workspace: str = "",
    ) -> None:
        """List eligible files before copying any source.

        The preview gives the user a chance to exclude individual files. No
        workspace files are changed by this operation.

        Parameters
        ----------
        sources: list[str]
            Files or folders the user selected.
        extensions: list[str]
            File types the new project copies: its type's own and any the
            user added. Folder files of other types are listed as skipped,
            so they cannot be ticked.
        max_file_bytes: int
            Largest file that may be copied.
        workspace: str, optional
            Chosen workspace path, used to avoid scanning itself. Defaults to
            ``''``.

        Notes
        -----
        Builds selectable and skipped source-entry lists without copying files
        or loading models. Oversized files are reported separately for frontend
        selection/limit adjustment. Directory selection uses the repository
        scanner. Direct files bypass name and suffix filters while retaining
        size and source-format checks. Errors become frontend events.

        """

        failed = []
        try:
            roots = []
            allowed_extensions = tuple(dict.fromkeys(extensions))
            destination = _workspace_path(sources, self.sandbox, workspace)
            for index, value in enumerate(sources):
                try:
                    original = Path(value).expanduser()
                    if original.is_symlink():
                        raise ValueError(
                            f"Do not add a symbolic link: {original}"
                        )
                    source = original.resolve(strict=True)
                    if source.is_file():
                        size = source.stat().st_size
                        if size == 0:
                            reason = "empty file"
                            reason_code = SELECTION_REASON_EMPTY_FILE
                        elif size > max_file_bytes:
                            reason = "larger than the file-size limit"
                            reason_code = SELECTION_REASON_FILE_TOO_LARGE
                        else:
                            with source.open("rb") as stream:
                                stream.read(1)
                            reason = _unsupported_format_reason(source)
                            reason_code = (
                                SELECTION_REASON_UNSUPPORTED_SOURCE_FORMAT
                                if reason is not None else None
                            )
                        files = [] if reason else [source.name]
                        skipped = (
                            []
                            if reason is None
                            else [
                                {
                                    "path": source.name,
                                    "reason": reason,
                                    "reason_code": reason_code,
                                    "size_bytes": size,
                                }
                            ]
                        )
                    else:
                        exclusions = (
                            (destination.relative_to(source).as_posix(),)
                            if destination.is_relative_to(source)
                            else ()
                        )
                        report = scan_repository(
                            source,
                            extensions=allowed_extensions,
                            max_file_bytes=max_file_bytes,
                            exclude_paths=exclusions,
                        )
                        if not report["complete"]:
                            raise ValueError(
                                f"Could not scan every file in {source}"
                            )
                        report = _filter_source_formats(report)
                        files = report["selected_files"]
                        skipped = [
                            {
                                "path": row["path"],
                                "reason": row["reason"],
                                "reason_code": row["reason_code"],
                                "size_bytes": row["size_bytes"],
                            }
                            for row in report["entries"]
                            if row["kind"] == "file"
                            and row["status"] != "selected"
                        ]
                    roots.append(
                        {"path": str(source), "files": files,
                         "skipped": skipped}
                    )
                except OSError as error:
                    if not _source_access_error(error):
                        raise
                    failed.append({"index": index, "path": value,
                                   "message": str(error)})
            if failed and not roots:
                raise ValueError(failed[0]["message"])
            self._send("preview", roots=roots, **(
                {"failed_sources": failed} if failed else {}
            ))
        except Exception as error:
            self._report_error(
                "gui.source_preview.failed",
                error,
                f"Could not inspect the selected files: {error}",
                source_preview_failed=True, failed_sources=failed,
            )

    def open_project(
        self,
        sources: list[str],
        type_id: str,
        workspace: str,
        selected_files: dict[str, list[str]] | None = None,
        settings: dict[str, object] | None = None,
    ) -> None:
        """Create and activate a new, independently owned workspace.

        Creation is exclusive and cannot resume an existing project. Empty
        source lists without a destination allocate a free ``new-project``
        name beneath the configured projects folder.

        Parameters
        ----------
        sources: list[str]
            Source files and folders to copy into the workspace.
        type_id: str
            Registered project-type identifier.
        workspace: str
            Explicit workspace folder, or blank to allocate a name beneath
            the configured projects folder, including for empty projects.
        selected_files: dict[str, list[str]] | None, optional
            Checked file paths within each source folder. Defaults to ``None``.
        settings: dict[str, object] | None, optional
            Preparation settings saved in profile.ini. Defaults to ``None``.

        Notes
        -----
        The core reserves the final destination and completes creation before
        the current session is closed or a new conversation is created.
        Initial imports are traced only after the core claims the destination.
        Default collisions receive a fresh name. Explicit collisions emit
        workspace_conflict without modifying the destination or current
        session; the frontend may request a separate resume operation.

        """

        switched = False
        try:
            if not type_id:
                raise ValueError("Choose a project type.")
            if type_id not in project_type_ids():
                project_type(type_id)
            settings = dict(settings or {})
            # A replay hands over the seed that the recorded project had.
            # That is not a setting somebody chose, so it is not recorded as
            # one: the comparison would then see another request.
            recorded_seed = settings.pop("_recorded_seed", None)
            # GUI drafts travel as JSON text so integer seeds survive JS.
            if isinstance(settings.get("_gui_llm_settings"), str):
                settings["_gui_llm_settings"] = validate_initial_overrides(
                    json.loads(settings["_gui_llm_settings"])
                )
            full_snapshot = settings.pop("_gui_full_snapshot", False)
            if type(full_snapshot) is not bool:
                raise ValueError("Invalid creation-settings provenance.")
            requested = dict(settings)
            explicit = requested
            provenance = "explicit_request"
            displayed_defaults = None
            if full_snapshot:
                baseline = self._creation_defaults
                if baseline is not None and baseline[0] == type_id:
                    displayed_defaults = baseline[1]
                    explicit = _creation_overrides(
                        displayed_defaults, requested
                    )
                    provenance = "displayed_defaults"
                else:
                    explicit = None
                    provenance = "unavailable"
            if parse_seed(settings.get("seed")) is None:
                # Creation draws one, unless the seed is recorded.
                settings.pop("seed", None)
                if recorded_seed is not None:
                    settings["seed"] = recorded_seed
            created_levels = settings.pop("_gui_effort_levels", None)
            created_depth = settings.pop("_gui_search_depth", None)
            created_routers = settings.pop("_gui_router_models", None)
            created_cards = settings.pop("_gui_source_cards", None)
            created_llm = validate_initial_overrides(
                settings.pop("_gui_llm_settings", {})
            )
            if created_cards is not None:
                card_policy, card_models = (
                    self._validate_source_card_settings(created_cards)
                )
            if created_routers is not None:
                if not isinstance(created_routers, dict) or any(
                    backend not in {BACKEND_MLX, BACKEND_TORCH}
                    for backend in created_routers
                ):
                    raise ValueError("Invalid intent models.")
                created_routers = {
                    backend: validate_model_id(model)
                    for backend, model in created_routers.items()
                    if model
                }
            if created_depth is not None:
                created_depth = validate_search_depth(created_depth)
            if created_levels is not None:
                if not isinstance(created_levels, dict) or any(
                    backend not in {BACKEND_MLX, BACKEND_TORCH}
                    for backend in created_levels
                ):
                    raise ValueError("Invalid effort levels.")
                created_levels = {
                    backend: validate_effort_levels(levels)
                    for backend, levels in created_levels.items()
                }
            if selected_files is not None:
                # Resolve path aliases before matching checked files.
                selected_files = {
                    str(Path(path).expanduser().resolve(strict=True)): files
                    for path, files in selected_files.items()
                }
                missing = [
                    source
                    for source in sources
                    if str(Path(source).expanduser().resolve(strict=True))
                    not in selected_files
                ]
                if missing:
                    raise ValueError("Choose files for every added source.")
            # The core reserves the destination before creating its trace.
            # Do not close the previous project until creation succeeds.
            self._send("status", message="Preparing the new project...")
            options: dict[str, object] = {}
            if selected_files is not None:
                options["selected_files"] = selected_files
            if settings:
                options["settings"] = settings
            if not workspace.strip():
                options["workspace_root"] = self.sandbox
            if self.trace_enabled:
                options["trace"] = TraceConfig(enabled=True)
            organization_outcomes = []
            options["on_organization"] = organization_outcomes.append
            project = prepare_sources_workspace(
                sources, type_id, workspace if workspace.strip() else None,
                **options,
            )
            # The profile is now published. Stop must preserve it, even
            # if Qt has not yet processed the later opened event.
            self._send("project_created", workspace=str(project.root))
            initialize_llm_settings(project.root, created_llm)
            if created_depth is not None:
                write_search_depth(project.root, created_depth)
            if created_levels:
                for backend, levels in created_levels.items():
                    write_effort_levels(project.root, backend, levels)
            for backend, model in (created_routers or {}).items():
                write_router_model(project.root, backend, model)
            if created_cards is not None:
                write_source_card_policy(project.root, card_policy)
                for backend, values in card_models.items():
                    write_source_card_generation_settings(
                        project.root, backend, values
                    )
            self.close()
            switched = True
            conversation = self._open_conversation_store(project)
            self._start_conversation_trace(project.root, conversation)
            self.project_trace.emit(
                "gui.project.creation.settings", component="gui_engine",
                data={
                    "operation_recording_version": OPERATION_RECORDING_VERSION,
                    "requested_settings": requested,
                    "explicit_settings": explicit,
                    "provenance": provenance,
                    "displayed_defaults": displayed_defaults,
                    "project_seed": project.profile.seed,
                },
            )
            for outcome in organization_outcomes:
                self._publish_source_organization(
                    project, "create", outcome
                )
            if created_levels:
                self.project_trace.emit(
                    "gui.models.effort_levels.saved",
                    component="gui_engine",
                    data=created_levels,
                )
            with self.project_trace.span(
                "gui.project.open", component="gui_engine",
                data={"reason": "create", "conversation_id":
                      conversation.conversation_id},
            ):
                self._activate_project(project, conversation)
        except WorkspaceOccupiedError as error:
            # Do not append even an error trace to the protected project.
            # Resuming requires a separate explicit frontend command.
            self._send(
                "workspace_conflict",
                workspace=str(error.directory),
                existing_project=isinstance(error, ProjectAlreadyExistsError),
                message=str(error),
            )
        except Exception as error:
            message = f"Could not prepare the project: {error}"
            if switched:
                self._report_error(
                    "gui.project.prepare.failed", error, message
                )
            else:
                self._send("error", message=message, trace_path=None)
            if self.session is None:
                self._close_traces()

    def _open_conversation_store(
        self,
        project: QAProject,
        conversation_id: str | None = None,
    ) -> ConversationInfo:
        """Open a conversation store and select the requested conversation.

        Parameters
        ----------
        project: QAProject
            Opened project whose profile, source, index, and log paths are
            ready for activation.
        conversation_id: str | None, optional
            Existing conversation to activate. If omitted, select the most
            recently updated conversation. Defaults to ``None``.

        Returns
        -------
        ConversationInfo
            Selected conversation, also assigned as the active conversation.

        Raises
        ------
        ValueError
            If the explicitly requested conversation does not exist.

        """

        store = ConversationStore(project.root)
        conversation = store.ensure()
        if conversation_id is not None:
            conversation = store.select(conversation_id)
        self.conversation_store = store
        self.active_conversation = conversation
        return conversation

    def _activate_project(
        self,
        project: QAProject,
        conversation: ConversationInfo,
    ) -> None:
        """Load models and indexes, then report the active workspace.

        Parameters
        ----------
        project: QAProject
            Opened project whose profile, source, index, and log paths are
            ready for activation.
        conversation: ConversationInfo
            Registered conversation metadata for the state to activate or
            trace.

        Raises
        ------
        RuntimeError
            If no conversation store is open.

        Notes
        -----
        Constructs RAGSession with the active sink and exact conversation path,
        then emits opened and conversation metadata. Model loading,
        source/index preparation, and state validation can raise to the public
        action wrapper.

        """

        _source_records(project.root, allow_mirror=True)
        options: dict[str, object] = {
            "progress_callback": lambda progress: self._send(
                "progress", **asdict(progress)
            )
        }
        options["trace"] = self.conversation_trace
        if self.trace_enabled:
            options["project_trace"] = self.project_trace
        if self.conversation_store is None:
            raise RuntimeError("Conversation store is not open.")
        # The project keeps every setting from now on, so it resumes as it
        # was set up even when the defaults or preferences change.
        if save_project_settings(project.root):
            self.project_trace.emit(
                "gui.project.settings.saved",
                component="gui_engine",
                data={"path": str(project.root / PROFILE_FILE)},
            )
        if self.project_trace.enabled:
            # Failure to inspect optional diagnostics must not prevent an
            # otherwise valid project from opening.
            try:
                effective = {
                    "profile": asdict(open_project(project.root).profile),
                    "llm_settings": read_llm_settings(project.root),
                    "effort_levels": _effort_levels_by_backend(project.root),
                    "router_models": _router_models_by_backend(project.root),
                    "search_depth": read_search_depth(project.root),
                    "source_cards": self._source_card_settings(
                        project.root, project.profile.type_id
                    ),
                    "behavior": project_behavior_settings(project.root),
                    "tools": project_tool_settings(project.root),
                    "plugins": _project_plugin_snapshot(
                        project.profile.type_id
                    ),
                }
            except (OSError, ValueError, TypeError, KeyError) as error:
                self.project_trace.exception(
                    "gui.project.configuration.snapshot.failed", error,
                    component="gui_engine",
                )
            else:
                self.project_trace.emit(
                    "gui.project.configuration.effective",
                    component="gui_engine", data=effective,
                )
        if self.project_trace.enabled:
            self.project_trace.emit(
                "gui.conversation.catalog.opened", component="gui_engine",
                data={
                    "active_conversation_id": conversation.conversation_id,
                    "conversations": [
                        self._conversation_trace_record(item)
                        for item in self.conversation_store.conversations()
                    ],
                },
            )
        options["conversation_path"] = self.conversation_store.state_path(
            conversation
        )
        self._source_organization_commands.clear()
        session = RAGSession(project.root, **options)
        # RAGSession resolves the same saved router setting in the core.
        self.session = session
        self._use_project_answer_settings()
        self._announce_project(project, conversation)

    def _announce_project(
        self, project: QAProject, conversation: ConversationInfo
    ) -> None:
        """Send the ``opened`` event for the prepared core project.

        Saved source-specific questions are sent before ``opened`` without
        generating a new topic pool. Opening a project never waits for an
        optional router-model suggestion generation.

        Parameters
        ----------
        project: QAProject
            Current project and its associated metadata.
        conversation: ConversationInfo
            Conversation metadata included in the frontend event.

        """

        session = self.session
        behavior = effective_project_type(project.root)
        self._send_question_suggestions(project)
        organization = inspect_payload(project)
        self._record_source_organization(project, "opened", organization)
        self._send(
            "opened",
            source_organization=organization,
            project=str(project.root),
            source=str(project.source),
            type_id=project.profile.type_id,
            behavior_presentation={
                "welcome_prompts": list(behavior.welcome_prompts),
                "suggestions": list(behavior.suggestions),
            },
            profile=asdict(project.profile),
            pdf_ocr=self._pdf_ocr_status(session),
            llm_settings=read_llm_settings(project.root),
            effort_levels=_effort_levels_by_backend(project.root),
            router_models=_router_models_by_backend(project.root),
            search_depth=read_search_depth(project.root),
            source_cards=self._source_card_settings(
                project.root, project.profile.type_id
            ),
            source_card_summary=self._card_summary(session),
            preferences=_preference_payload(),
            usage=self._usage_totals(),
            index_status=session.index_status,
            skipped_source_formats=list(session.skipped_source_formats),
            source_read_failures=list(session.source_read_failures),
            turns=_turn_payloads(session.turns),
            workspace_files=list_project_files(project),
            retrieval_count=(
                session.turns[-1].parameters.get(
                    "retrieval_count", project.profile.retrieval_count
                )
                if session.turns
                else project.profile.retrieval_count
            ),
            **_answer_settings_payload(project.profile),
            active_conversation_id=conversation.conversation_id,
            conversations=self._conversation_list(),
        )

    def _send_question_suggestions(self, project: QAProject) -> None:
        """Send example questions and headings about the project's sources.

        Parameters
        ----------
        project: QAProject
            The open project, or the one being announced; the page keeps
            the questions for its ``opened`` event.

        Notes
        -----
        Sent before ``opened`` and before ``conversation_opened`` of an
        empty chat. This path only reads saved words, never generates
        them, so a new project opens without an extra model request. An
        explicit guide request can create the saved pool for later chats.
        Empty lists retain the configured fixed prompts and suggestions.
        A failure is traced and never stops the project from opening.

        """

        try:
            questions = [
                {"intent": item.intent, "question": item.question}
                for item in self.session.question_suggestions(
                    generate=False
                )
            ]
            welcome = self.session.welcome_prompts(generate=False)
        except Exception as error:
            self.active_trace.emit(
                "gui.question_suggestions.failed",
                component="gui_engine",
                data={"error": f"{type(error).__name__}: {error}"},
            )
            questions = []
            welcome = []
        self._send(
            "question_suggestions",
            project=str(project.root),
            questions=questions,
            welcome=welcome,
        )

    def _use_project_answer_settings(self) -> None:
        """Answer every chat with the project's saved answer settings.

        Temperature, thinking, and answer length belong to the project, not
        to a chat: switching chats keeps them, and switching projects loads
        the other project's. Saved values are never substituted.

        """

        profile = self.session.project.profile
        self.session.chat_session.bind_project_generation(
            self.session.project.root, profile.answer_settings(),
        )

    def _save_answer_settings(self, settings: dict[str, object]) -> None:
        """Save changed answer settings to the project's profile.ini.

        Parameters
        ----------
        settings: dict[str, object]
            Any of ``thinking``, ``temperature``, ``nonthinking_temperature``,
            ``thinking_temperature``, ``max_new_tokens`` and ``seed``.
            ``temperature`` means that of the chosen thinking mode.

        Raises
        ------
        ValueError
            If a value is invalid, or if two temperatures contradict each
            other. Nothing is saved then.

        """

        profile = self.session.project.profile
        mode = settings.get("thinking", profile.thinking)
        if type(mode) is not bool:
            raise ValueError("Thinking must be a boolean.")
        values = {key: settings[key] for key in (
            "thinking", "max_new_tokens", "thinking_temperature",
        ) if key in settings}
        if "nonthinking_temperature" in settings:
            values["temperature"] = settings["nonthinking_temperature"]
        if "temperature" in settings:
            if type(settings["temperature"]) not in (int, float):
                raise ValueError("Temperature must be numeric.")
            key = "thinking_temperature" if mode else "temperature"
            if key in values and values[key] != settings["temperature"]:
                raise ValueError("Inconsistent answer temperature snapshot.")
            values[key] = settings["temperature"]
        for key in ("temperature", "thinking_temperature"):
            if key in values and (
                type(values[key]) not in (int, float)
                or not 0 <= values[key] <= 2
            ):
                raise ValueError("Temperature must be between zero and two.")
        limit = values.get("max_new_tokens")
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError("Output limit must be positive or Auto.")
        if "seed" in settings:
            # An empty field asks for a new random seed.
            seed = parse_seed(settings["seed"])
            values["seed"] = new_seed() if seed is None else seed
        changes = {
            key: value for key, value in values.items()
            if value != getattr(profile, key)
        }
        if not changes:
            return
        self.session.project = configure_project(
            self.session.project.root,
            {
                key: "none" if value is None else value
                for key, value in changes.items()
            },
            trace=self.project_trace,
        )

    def save_answer_settings(
        self,
        settings: object,
        request_id: int | None = None,
        project: str | None = None,
    ) -> None:
        """Persist answer settings and acknowledge the requesting project.

        A correlated GUI request carries a request ID and project path. The
        acknowledgement describes the saved profile, never merely the
        requested values. When saving fails, reread ``profile.ini`` and
        reconfigure the live chat before declaring the values verified.

        Parameters
        ----------
        settings: object
            Mapping with temperature, thinking, max_new_tokens, or seed. An
            empty seed draws a new one. Other keys are ignored.
        request_id: int | None, optional
            Positive number that the acknowledgement repeats, so that the page
            can match it. Without it, a failure is an ordinary ``error`` event.
            Defaults to None.
        project: str | None, optional
            Path of the project that the page shows. Another open project
            rejects the request. Defaults to None, for the open project.

        """

        event_project = project or ""
        try:
            if request_id is not None and (
                type(request_id) is not int or request_id < 1
            ):
                raise ValueError("Invalid answer-settings request ID.")
            _require_project(self.session)
            actual_project = str(self.session.project.root)
            if project is not None and project != actual_project:
                raise RuntimeError("The active project has changed.")
            event_project = actual_project
            if not isinstance(settings, dict):
                raise ValueError("Answer settings must be an object.")
            self._save_answer_settings(settings)
            self._use_project_answer_settings()
            profile = self.session.project.profile
            response = _answer_settings_payload(profile)
            if request_id is not None:
                response.update(
                    request_id=request_id, project=event_project
                )
            self._send("answer_settings_saved", **response)
        except Exception as error:
            if request_id is None:
                self._report_error(
                    "gui.answer_settings.failed",
                    error,
                    f"Could not save the answer settings: {error}",
                )
                return
            # configure_project may have replaced profile.ini before a
            # trace or live-session update failed. The disk state, not the
            # old in-memory profile, is authoritative after such a failure.
            verified = False
            response = {}
            if (
                self.session is not None
                and (
                    project is None
                    or project == str(self.session.project.root)
                )
            ):
                try:
                    self.session.project = open_project(
                        self.session.project.root
                    )
                    self._use_project_answer_settings()
                    profile = self.session.project.profile
                    response = _answer_settings_payload(profile)
                    verified = True
                except Exception as recovery_error:
                    self.project_trace.exception(
                        "gui.answer_settings.reconcile_failed",
                        recovery_error,
                        component="gui_engine",
                    )
            self.project_trace.exception(
                "gui.answer_settings.failed",
                error,
                component="gui_engine",
            )
            self._send(
                "answer_settings_failed",
                request_id=request_id,
                project=event_project,
                verified=verified,
                message=f"Could not save the answer settings: {error}",
                **response,
            )

    def model_generation_settings(self, request: object) -> None:
        """Inspect or save one mode's schema-driven sampling configuration.

        Parameters
        ----------
        request: object
            Correlated project/model/backend/mode identity, operation and
            optional sparse edits with an expected record revision. Before
            project creation, draft records are transported as JSON text to
            preserve exact integer values through JavaScript.

        Notes
        -----
        Inspection uses an existing runtime only when its identity matches;
        otherwise it reads cached metadata. Neither operation loads models,
        downloads files, changes the selected model, or performs inference.
        An existing project's record is replaced under its core write lock.
        Creation drafts do not write files until normal project creation.

        """

        data = request if isinstance(request, dict) else {}
        identity = {key: data.get(key) for key in (
            "project", "request_id", "model_id", "backend", "thinking",
            "operation",
        )}
        saved = False
        root = draft = None
        try:
            project = identity["project"]
            model_id = identity["model_id"]
            backend = identity["backend"]
            thinking = identity["thinking"]
            request_id = identity["request_id"]
            operation = identity["operation"]
            if (not isinstance(project, str)
                    or not isinstance(model_id, str) or not model_id.strip()
                    or backend not in ("mlx", "torch")
                    or type(thinking) is not bool
                    or type(request_id) is not int or request_id < 1
                    or operation not in ("inspect", "save")):
                raise ValueError("Invalid model settings request.")
            llm = instance = None
            mode = "thinking" if thinking else "nonthinking"
            if project:
                if (self.session is None or
                        str(self.session.project.root) != project):
                    raise ValueError("A different project is now open.")
                root = self.session.project.root
                profile = self.session.project.profile
                instance = GenerationSettings(
                    block_unrequested_cjk=profile.block_unrequested_cjk,
                )
                standard = (profile.thinking_temperature if thinking
                            else profile.temperature)
                values = read_llm_overrides(root, model_id, backend, thinking)
                chat = self.session.chat_session
                if (chat.model_id, chat.backend) == (model_id, backend):
                    llm, instance = chat.llm, chat.settings
            else:
                if self.session is not None:
                    raise ValueError(
                        "Close the project before editing a draft."
                    )
                draft = validate_initial_overrides(json.loads(
                    data.get("draft", "{}")
                ))
                standard = data.get("standard_temperature")
                instance = GenerationSettings(
                    block_unrequested_cjk=data.get(
                        "block_unrequested_cjk", True,
                    ),
                )
                values = draft.get(model_id, {}).get(backend, {}).get(mode, {})
            preview = inspect_llm_settings(
                model_id, backend, thinking, standard, values,
                llm=llm, instance_settings=instance,
            )
            if operation == "save":
                revision = data.get("revision")
                if revision != preview["record_revision"]:
                    raise ValueError("Model settings changed. Refresh first.")
                values = apply_editor_edits(
                    values, preview["parameters"],
                    data.get("changes"), data.get("remove"),
                )
                if root is not None:
                    write_llm_overrides(
                        root, model_id, backend, thinking, values,
                        expected_revision=revision, trace=self.project_trace,
                        vocabulary_size=preview["vocabulary_size"],
                    )
                    saved = True
                    values = read_llm_overrides(
                        root, model_id, backend, thinking
                    )
                else:
                    checked, diagnostics = resolve_overrides(
                        values, backend,
                        vocabulary_size=preview["vocabulary_size"],
                    )
                    if diagnostics:
                        raise ValueError(diagnostics[0])
                    draft.setdefault(model_id, {}).setdefault(
                        backend, {}
                    )[mode] = checked
                    draft = validate_initial_overrides(draft)
                    values = checked
                    saved = True
                preview = inspect_llm_settings(
                    model_id, backend, thinking, standard, values,
                    llm=llm, instance_settings=instance,
                )
            response = {"preview": preview, "saved": saved}
            if root is not None:
                response["llm_settings"] = read_llm_settings(root)
            else:
                response["draft"] = json.dumps(draft, allow_nan=False)
            self._send("model_generation_settings", **identity, **response)
        except Exception as error:
            response = {"saved": saved, "error": str(error)}
            # Reconcile a completed save even when the subsequent preview
            # fails. Never present an unverified write as a success.
            if root is not None:
                try:
                    response["llm_settings"] = read_llm_settings(root)
                except (OSError, ValueError):
                    pass
            elif saved and draft is not None:
                response["draft"] = json.dumps(draft, allow_nan=False)
            self._send("model_generation_settings", **identity, **response)

    def settings_info(self) -> None:
        """Send core- and tool-owned setting explanations to clients.

        Notes
        -----
        Descriptions are read from packaged, validated core and tool JSON
        resources. Failure affects only contextual help, not model or
        configuration operations.

        """

        try:
            self._send("settings_info", catalog=get_settings_info())
        except (OSError, ValueError) as error:
            self._send("settings_info_failed", message=str(error))

    def behavior_settings(self) -> None:
        """Send validated global and intent editors for the open project.

        Notes
        -----
        Project identity and revision let the page reject stale responses.

        """

        try:
            _require_project(self.session)
            self._send(
                "project_behavior",
                behavior=project_behavior_settings(self.session.project.root),
            )
        except Exception as error:
            self._report_error(
                "gui.project_behavior.read.failed", error,
                f"Could not read the project behavior: {error}",
            )

    def conversation_feedback(self, project: str) -> None:
        """Report feedback for the requested active project.

        Parameters
        ----------
        project: str
            Workspace identity supplied by the frontend.

        Notes
        -----
        The response is project-scoped. No conversation checkpoint or
        model state is modified by reading feedback.

        """

        try:
            root = self._memory_project(project)
            snapshot = FeedbackStore(root).load()
            self._send(
                "conversation_feedback", project=str(root),
                revision=snapshot.revision,
                entries=self._feedback_entries(snapshot),
            )
        except Exception as error:
            self._send(
                "conversation_feedback", project=project,
                error=str(error),
            )

    def _memory_project(self, project: str) -> Path:
        """Validate the active workspace of a memory-related command.

        Parameters
        ----------
        project: str
            Project identity captured by the GUI.

        Returns
        -------
        pathlib.Path
            Resolved root of the currently active project.

        Raises
        ------
        ValueError
            If the project has changed or its identity is invalid.

        """

        if (
            self.session is None or not isinstance(project, str)
            or not project
        ):
            raise ValueError("Open the requested project first.")
        root = self.session.project.root
        if Path(project).expanduser().resolve() != root:
            raise ValueError("The active project has changed.")
        return root

    @staticmethod
    def _require_feedback_revision(revision: object) -> None:
        """Require the revision returned by the project feedback reader.

        Parameters
        ----------
        revision: object
            Expected SHA-256 digest of the saved feedback bytes.

        Raises
        ------
        ValueError
            If the revision is not a lowercase SHA-256 digest.

        Notes
        -----
        GUI mutations must not opt out of the core's locked comparison.

        """

        if (not isinstance(revision, str)
                or re.fullmatch(r"[0-9a-f]{64}", revision) is None):
            raise ValueError("Feedback revision must be a SHA-256 value.")

    @staticmethod
    def _feedback_entries(
        snapshot: FeedbackSnapshot,
    ) -> dict[str, dict[str, dict]]:
        """Convert a validated feedback snapshot to a JSON object.

        Parameters
        ----------
        snapshot: FeedbackSnapshot
            Core-owned immutable feedback snapshot.

        Returns
        -------
        dict[str, dict[str, dict]]
            Feedback by UUID and message role.

        """

        return {
            turn_uuid: {
                role: {
                    "saved": value.saved, "reaction": value.reaction,
                    **({"excluded": True} if value.excluded else {}),
                }
                for role, value in ratings.items()
            }
            for turn_uuid, ratings in snapshot.entries.items()
        }

    def save_message_feedback(self, request: object) -> None:
        """Save one message rating with project and revision guards.

        Parameters
        ----------
        request: object
            JSON-decoded project, conversation, UUID, role, rating, revision,
            and request ID supplied by the frontend.

        Notes
        -----
        The core FeedbackStore owns authorization, locking and persistence.
        GUI requests must supply a revision; the core compares it under
        the feedback lock. Invalid or stale writes leave history unchanged.

        """

        identity = request if isinstance(request, dict) else {}
        project = identity.get("project")
        request_id = identity.get("request_id")
        response = {
            "project": project,
            "request_id": request_id,
            "turn_uuid": identity.get("turn_uuid"),
            "role": identity.get("role"),
        }
        try:
            if set(identity) != {
                "project", "conversation_id", "turn_uuid", "role",
                "saved", "reaction", "revision", "request_id",
            }:
                raise ValueError("Invalid message feedback request.")
            if type(request_id) is not int or request_id < 1:
                raise ValueError("Invalid message feedback request ID.")
            self._require_feedback_revision(identity["revision"])
            if self._answering:
                raise RuntimeError("Finish the current answer first.")
            root = self._memory_project(project)
            with self.project_trace.span(
                "gui.conversation.feedback", component="gui_engine",
                data={
                    "conversation_id": identity["conversation_id"],
                    "turn_uuid": identity["turn_uuid"],
                    "role": identity["role"],
                    "saved": identity["saved"],
                    "reaction": identity["reaction"],
                    "expected_revision": identity["revision"],
                },
            ):
                snapshot = FeedbackStore(root).update(
                    identity["conversation_id"], identity["turn_uuid"],
                    identity["role"], saved=identity["saved"],
                    reaction=identity["reaction"],
                    expected_revision=identity["revision"],
                )
                self.project_trace.emit(
                    "gui.conversation.feedback.saved",
                    component="gui_engine",
                    data={
                        "conversation_id": identity["conversation_id"],
                        "turn_uuid": identity["turn_uuid"],
                        "role": identity["role"],
                        "revision": snapshot.revision,
                        "rating": asdict(snapshot.get(
                            identity["turn_uuid"], identity["role"]
                        )),
                    },
                )
            self._send(
                "message_feedback", **response,
                revision=snapshot.revision,
                entries=self._feedback_entries(snapshot),
            )
            self.memory_status(project)
        except Exception as error:
            self._send("message_feedback", **response, error=str(error))

    def change_remembered(self, request: object) -> None:
        """Change what KíLín remembers, or keep a chat out of the overview.

        Parameters
        ----------
        request: object
            ``project``, ``conversation_id``, the ``operation``, the
            ``revision`` that the page shows, and a ``request_id``.
            ``keep_out`` and ``include`` concern the chat. ``remember``,
            ``forget`` and ``for_project`` concern a message and also have
            its ``turn_uuid`` and ``role``, and the ``number`` of one of its
            entries, or None for all of them.

        Notes
        -----
        The core's RememberedStore owns validation, locking and persistence.
        An invalid or late request changes nothing.

        """

        identity = request if isinstance(request, dict) else {}
        reply = {key: identity.get(key) for key in (
            "project", "conversation_id", "operation", "request_id",
        )}
        operation = identity.get("operation")
        of_message = operation in ("remember", "forget", "for_project")
        entry = ("turn_uuid", "role", "number") if of_message else ()
        try:
            if (set(identity) != {*reply, "revision", *entry}
                    or not of_message
                    and operation not in ("keep_out", "include")
                    or operation == "remember"
                    and identity["number"] is not None):
                raise ValueError("Invalid request about a chat.")
            chosen = {key: identity[key] for key in entry}
            revision = identity["revision"]
            self._require_feedback_revision(revision)
            if self._answering:
                raise RuntimeError("Finish the current answer first.")
            root = self._memory_project(identity["project"])
            change = {
                "operation": operation,
                "conversation_id": identity["conversation_id"], **chosen,
            }
            with self.project_trace.span(
                "gui.conversation.remembered", component="gui_engine",
                data={**change, "expected_revision": revision},
            ):
                store = RememberedStore(root)
                if operation == "remember":
                    saved = remember_message(
                        root, identity["conversation_id"],
                        chosen["turn_uuid"], chosen["role"],
                        expected_revision=revision)
                elif of_message:
                    saved = (store.forget if operation == "forget"
                             else store.for_project)(
                        **chosen, expected_revision=revision)
                else:
                    saved = store.keep_out(
                        identity["conversation_id"], operation == "keep_out",
                        expected_revision=revision)
                kept_out = sorted(saved.kept_out)
                # What this message has now. The words stand in the chat.
                entries = [{"number": item.number, "project": item.project}
                           for item in saved.entries if item.key[:2] == (
                               chosen.get("turn_uuid"), chosen.get("role"))]
                self.project_trace.emit(
                    "gui.conversation.remembered.saved",
                    component="gui_engine",
                    data={**change, "revision": saved.revision,
                          "kept_out": kept_out,
                          **({"entries": entries} if of_message else {})},
                )
            self._send("remembered", **reply, kept_out=kept_out, **{
                "revision": saved.revision,
                **(self._remembered_here() if of_message else {}),
            })
        except Exception as error:
            self._send("remembered", **reply, error=str(error))

    def _remembered_here(self) -> dict[str, object]:
        """Describe what KíLín remembers in the open conversation.

        Returns
        -------
        dict[str, object]
            As from ``remembered_data``. Empty if it cannot be read, because
            a saved answer has to arrive; the next outline tells why.

        """

        try:
            return remembered_data(self.session.outline())
        except Exception:
            return {}

    def memory_messages(
        self, project: str, offset: int = 0
    ) -> None:
        """Inspect active saved messages without indexing or model calls.

        Parameters
        ----------
        project: str
            Active workspace identity supplied by the frontend.
        offset: int, optional
            Starting offset in the bounded, newest-first inventory. Defaults to
            0.

        """

        try:
            root = self._memory_project(project)
            page = inspect_memory_messages(
                root, effective_project_type(root), offset=offset
            )
            self._send(
                "memory_messages", project=str(root), offset=offset,
                total=page.total, revision=page.revision,
                messages=page.messages,
            )
        except Exception as error:
            self._send(
                "memory_messages", project=project, offset=offset,
                error=str(error),
            )

    def memory_summaries(self, project: str, request: object) -> None:
        """Return current summaries from registered conversation traces.

        Parameters
        ----------
        project: str
            Active workspace identity supplied by the frontend.
        request: object
            Request identifier and bounded list of remembered message origins.

        Notes
        -----
        Read-only: no indexing, model inference, or saved preview metadata.
        The request identifier lets the frontend ignore stale replies.

        """

        identity = request if isinstance(request, dict) else {}
        request_id = identity.get("request_id")
        response = {"project": project, "request_id": request_id}
        try:
            if (set(identity) != {"request_id", "references"}
                    or type(request_id) is not int or request_id < 1):
                raise ValueError("Invalid memory summaries request.")
            self._memory_project(project)
            if self.conversation_store is None:
                raise RuntimeError("Open a conversation first.")
            summaries = read_memory_summaries(
                self.conversation_store, identity["references"]
            )
            self._send("memory_summaries", **response, summaries=summaries)
        except (OSError, ValueError, TypeError, RuntimeError) as error:
            self._send("memory_summaries", **response, error=str(error))

    def set_memory_exclusion(self, request: object) -> None:
        """Change explicit exclusion with project and revision guards.

        Parameters
        ----------
        request: object
            Validated workspace, conversation, UUID, role, boolean state,
            feedback revision and correlated request identifier.

        Notes
        -----
        An exclusion is kept in the authoritative feedback file. Existing
        Save/Like/Dislike selections are preserved under the same file lock.
        GUI requests must supply the expected feedback revision.
        The next ordinary memory sync removes excluded index records.

        """

        data = request if isinstance(request, dict) else {}
        response = {
            "project": data.get("project"),
            "turn_uuid": data.get("turn_uuid"),
            "role": data.get("role"),
            "request_id": data.get("request_id"),
        }
        try:
            if set(data) != {
                "project", "conversation_id", "turn_uuid", "role",
                "excluded", "revision", "request_id",
            }:
                raise ValueError("Invalid memory exclusion request.")
            if (type(data["request_id"]) is not int
                    or data["request_id"] < 1
                    or type(data["excluded"]) is not bool):
                raise ValueError("Invalid memory exclusion request.")
            self._require_feedback_revision(data["revision"])
            if self._answering:
                raise RuntimeError("Finish the current answer first.")
            root = self._memory_project(data["project"])
            with self.project_trace.span(
                "gui.conversation.memory_exclusion", component="gui_engine",
                data={
                    "conversation_id": data["conversation_id"],
                    "turn_uuid": data["turn_uuid"],
                    "role": data["role"],
                    "excluded": data["excluded"],
                    "expected_revision": data["revision"],
                },
            ):
                snapshot = FeedbackStore(root).update(
                    data["conversation_id"], data["turn_uuid"],
                    data["role"], saved=None, reaction=None,
                    excluded=data["excluded"],
                    expected_revision=data["revision"],
                )
                self.project_trace.emit(
                    "gui.conversation.memory_exclusion.saved",
                    component="gui_engine",
                    data={
                        "conversation_id": data["conversation_id"],
                        "turn_uuid": data["turn_uuid"],
                        "role": data["role"],
                        "revision": snapshot.revision,
                        "rating": asdict(snapshot.get(
                            data["turn_uuid"], data["role"]
                        )),
                    },
                )
            self._send(
                "memory_exclusion", **response,
                revision=snapshot.revision,
                entries=self._feedback_entries(snapshot),
            )
            self.memory_status(data["project"])
        except Exception as error:
            self._send("memory_exclusion", **response, error=str(error))

    def memory_status(self, project: str) -> None:
        """Read lightweight derived memory-index counts without embedding.

        Parameters
        ----------
        project: str
            Identity of the requested active project.

        Notes
        -----
        The index may be behind recent edits. Counts describe its last
        successful build, not necessarily every newly completed turn.

        """

        try:
            root = self._memory_project(project)
            enabled = effective_project_type(root).conversation_memory.enabled
            snapshot = FeedbackStore(root).load()
            index = read_memory_index(memory_index_path(root))
            records = index["records"] if index is not None else []
            self._send(
                "memory_status", project=str(root), enabled=enabled,
                indexed=index is not None,
                records=len(records),
                questions=sum(
                    item["role"] == "user" for item in records
                ),
                answers=sum(
                    item["role"] == "assistant" for item in records
                ),
                vectors=len(index["vectors"]) if index else 0,
                feedback_stale=bool(
                    index and index["feedback_revision"] != snapshot.revision
                ),
            )
        except Exception as error:
            self._send("memory_status", project=project, error=str(error))

    def sync_memory_index(self, project: str) -> None:
        """Update derived conversation memory without touching source indexes.

        Parameters
        ----------
        project: str
            Identity of the active project selected by the frontend.

        Notes
        -----
        This optional explicit update can embed new texts. Ordinary query
        processing already synchronizes memory when needed.

        """

        try:
            self._memory_project(project)
            if self._answering:
                raise RuntimeError("Finish the current answer first.")
            self._send("memory_sync_started", project=project)
            with self.project_trace.span(
                "gui.conversation.memory.sync", component="gui_engine",
                data={"trigger": "manual"},
            ):
                index = self.session.sync_conversation_memory()
                self.project_trace.emit(
                    "gui.conversation.memory.sync.result",
                    component="gui_engine",
                    data={
                        "model_identity": index.model_identity,
                        "record_count": len(index.records),
                        "vector_count": len(index.vectors),
                        "embedded_count": index.embedded_count,
                        "changed": index.changed,
                    },
                )
            self._send(
                "memory_synced", project=project,
                embedded_count=index.embedded_count,
                changed=index.changed,
            )
            self.memory_status(project)
        except Exception as error:
            self._send(
                "memory_sync_failed", project=project, message=str(error)
            )

    def save_behavior_settings(
        self,
        project: str,
        scope: str,
        intent_id: str | None,
        values: object,
        revision: str,
        request_id: int,
    ) -> None:
        """Save a global, intent, or index-affecting capability editor.

        Parameters
        ----------
        project: str
            Project identity captured when editing began.
        scope: str
            ``global``, ``intent``, ``capabilities``, ``memory`` or
            ``intent_memory`` editor.
        intent_id: str | None
            Target intent ID, if applicable.
        values: object
            Complete JSON editor settings, validated by the core.
        revision: str
            Revision originally received with the editor.
        request_id: int
            Frontend request ID for matching save acknowledgements.

        Notes
        -----
        Ordinary behavior edits need no index rebuild. Capability edits
        refresh the index and roll back saved configuration on failure.
        The response is scoped to the requesting project.

        """

        recovery_root = None
        previous_content = None
        try:
            _require_project(self.session)
            root = self.session.project.root
            if not isinstance(project, str) or (
                Path(project).expanduser().resolve() != root
            ):
                raise ValueError("A different project is now open.")
            if type(request_id) is not int or request_id < 1:
                raise ValueError("Invalid project behavior request ID.")
            if not isinstance(revision, str):
                raise ValueError("Invalid project behavior revision.")
            if scope == "capabilities":
                try:
                    current = open_project(root)
                    _source_records(current.root, allow_mirror=True)
                except Exception as error:
                    self._send(
                        "project_behavior", project=project, error=str(error),
                        scope=scope, intent_id=intent_id,
                        request_id=request_id,
                    )
                    return
                recovery_root = root
                path = root / PROJECT_BEHAVIOR_FILE
                previous_content = (
                    path.read_bytes() if path.is_file() else None
                )
            updated = save_project_behavior(
                root, scope, values, intent_id=intent_id,
                expected_revision=revision, trace=self.project_trace,
            )
            if scope == "capabilities":
                self._send("status", message="Rebuilding the index…")
                refreshed = open_project(root)
                self._refresh_source_indexes(refreshed, "capabilities")
                self.project_trace.emit(
                    "gui.indexing.capabilities.refreshed",
                    component="gui_engine",
                    data={"index_status": self.session.index_status},
                )
                if self.active_conversation is not None:
                    self._announce_project(
                        refreshed, self.active_conversation
                    )
            self._send(
                "project_behavior", behavior=updated, saved=True,
                scope=scope, intent_id=intent_id, request_id=request_id,
            )
        except Exception as error:
            recovery_error = None
            if recovery_root is not None:
                path = recovery_root / PROJECT_BEHAVIOR_FILE
                try:
                    current_content = (
                        path.read_bytes() if path.is_file() else None
                    )
                    if current_content != previous_content:
                        if previous_content is None:
                            path.unlink(missing_ok=True)
                        else:
                            atomic_write_text(
                                path, previous_content.decode("utf-8")
                            )
                        # Revalidate the old indexes after a failed build.
                        self._refresh_source_indexes(
                            open_project(recovery_root),
                            "capabilities_recovery",
                        )
                except Exception as failure:
                    recovery_error = failure
                    try:
                        self.close()
                    except Exception as close_error:
                        recovery_error.add_note(
                            f"Session cleanup failed: {close_error}"
                        )
                    self._send(
                        "backend_failed",
                        message=(
                            "Indexing recovery failed. Reopen the project "
                            "to revalidate its saved configuration."
                        ),
                    )
            self.project_trace.exception(
                "gui.project_behavior.save.failed", error,
                component="gui_engine",
            )
            message = str(error)
            if recovery_error is not None:
                message += (
                    f"; recovery failed: {recovery_error}. "
                    "Reopen the project."
                )
            self._send(
                "project_behavior", project=project,
                error=message, scope=scope, intent_id=intent_id,
                request_id=request_id,
            )

    def plugin_management(self, request: object) -> None:
        """Handle application-level plugin requests without a project.

        Parameters
        ----------
        request: object
            Correlated plugin management request from the local interface.

        """

        from kilin.gui._plugin_management import plugin_command

        self._send("plugins", **plugin_command(request))

    def versions(self, request_id: object) -> None:
        """Send a correlated version report without opening a workspace.

        Parameters
        ----------
        request_id: object
            Nonempty string identifying the frontend request.

        Notes
        -----
        Read the active project's captured creation provenance separately
        from the application inventory. No model or tool is run.

        """

        import kilin

        reply: dict[str, object] = {
            "request_id": request_id if isinstance(request_id, str) else "",
            "project": "", "creation_provenance": None,
        }
        try:
            if not isinstance(request_id, str) or not request_id:
                raise ValueError("Invalid version report request ID.")
            if self.session is not None:
                project = self.session.project
                reply["project"] = str(project.root)
                reply["creation_provenance"] = asdict(
                    project.creation_provenance
                )
            reply["inventory"] = kilin.version_info()
        except Exception as error:
            reply["error"] = str(error)
        self._send("versions", **reply)

    def tool_settings(self) -> None:
        """Send the tools the open project can use, with their settings.

        Notes
        -----
        Emits ``tool_settings`` with one record per tool, as
        ``project_tool_settings`` describes them.

        """

        try:
            _require_project(self.session)
            self._send(
                "tool_settings",
                tools=project_tool_settings(self.session.project.root),
            )
        except Exception as error:
            self._report_error(
                "gui.tool_settings.failed",
                error,
                f"Could not read the tool settings: {error}",
            )

    def save_tool_settings(self, name: str, settings: object) -> None:
        """Save one tool's settings for the open project.

        Parameters
        ----------
        name: str
            Tool the project type uses.
        settings: object
            Mapping of the tool's changeable settings to new values.

        Notes
        -----
        Emits ``tool_settings`` with every tool and ``tool`` set to ``name``:
        with ``saved`` True, or with ``error`` when the tool rejects a value,
        so the page shows the reason next to the tool. The next tool run
        uses the saved values; nothing is reloaded.

        """

        try:
            _require_project(self.session)
            if not isinstance(settings, dict):
                raise ValueError("Tool settings must be an object.")
            root = self.session.project.root
            try:
                tools = save_tool_settings(
                    root, name, settings, trace=self.project_trace
                )
            except ValueError as error:
                self._send(
                    "tool_settings",
                    tools=project_tool_settings(root),
                    tool=name,
                    error=str(error),
                )
                return
            self._send("tool_settings", tools=tools, tool=name, saved=True)
        except Exception as error:
            self._report_error(
                "gui.tool_settings.failed",
                error,
                f"Could not save the tool settings: {error}",
            )

    def source_organization(self, request: object) -> None:
        """Inspect, preview, apply or reconcile accepted source metadata.

        Parameters
        ----------
        request: object
            Project-scoped JSON request with operation and request ID.
            The adapter holds one validated preview until application.

        """
        self._source_organization_commands.execute(self, request)

    def _record_source_organization(
        self, project: QAProject, reason: str, payload: dict,
    ) -> None:
        """Record an observation without changing physical trace fields.

        Parameters
        ----------
        project: QAProject
            Workspace that produced the observation.
        reason: str
            Opening or lifecycle operation responsible for the outcome.
        payload: dict
            Semantic outcome, augmented with any recording failure.

        """
        inspection = payload.get("inspection")
        identity = ({key: inspection[key] for key in (
            "revision", "sha256", "source_organization",
            "source_root", "binding_matches", "selected", "pending",
            "pending_roles", "retained_versions",
        )} if inspection is not None else {})
        details = {key: value for key, value in payload.items()
                   if key != "inspection"}
        error = record(
            self.project_trace, "gui.source_organization.observed",
            {"project": str(project.root), "reason": reason,
             **identity, **details},
            status="failed" if payload.get("error") else "completed",
        )
        if error and not payload.get("trace_error"):
            payload["trace_error"] = error

    def _publish_source_organization(
        self, project: QAProject, operation: str,
        outcome: SourceLifecycleResult,
    ) -> None:
        """Publish one semantic outcome independently of indexing.

        Parameters
        ----------
        project: QAProject
            Workspace that produced the outcome.
        operation: str
            Lifecycle operation responsible for reconciliation.
        outcome: SourceLifecycleResult
            Core result, including independent semantic and trace errors.

        """
        self._source_organization_commands.clear()
        payload = lifecycle_payload(outcome)
        self._record_source_organization(project, operation, payload)
        self._send("source_organization_lifecycle", project=str(project.root),
                   operation=operation, **payload)

    def _organization_observer(
        self, project: QAProject, operation: str,
    ) -> Callable[[SourceLifecycleResult], None]:
        """Bind a lifecycle observer to the original project and command.

        Parameters
        ----------
        project: QAProject
            Workspace undergoing physical changes.
        operation: str
            Name of the triggering operation.

        Returns
        -------
        Callable[[SourceLifecycleResult], None]
            Observer called after semantic reconciliation.

        """
        return lambda result: self._publish_source_organization(
            project, operation, result,
        )

    def check_sources(self, sources: list[str]) -> None:
        """Tell the user what adding these sources would copy.

        Parameters
        ----------
        sources: list[str]
            Files and folders the user dropped or chose.

        Notes
        -----
        Sends ``sources_checked`` with the files that would be added, those
        left out for their type or size, and, for sources already in the
        project, which of their copies changed since they were copied;
        nothing is copied. The user then confirms with
        ``add_project_sources``.

        """

        try:
            _require_project(self.session)
            project = self._preflight_source_project(
                self.session.project.root, "Could not check the sources",
                allow_mirror=False,
            )
            if project is None:
                return
            _path_list(sources, "source files or folders")
            plan = preview_project_sources(
                project, sources, _skip_unreadable=True,
            )
            changes = {"added": [], "changed": [], "deleted": [], "edited": []}
            existing = [
                item["name"] for item in plan["add"]
                if item["state"] == "existing"
            ]
            if existing:
                found = find_source_changes(project)
                changes = {
                    group: [
                        path for path in paths
                        if any(
                            path == f"{PROJECT_SOURCES_DIRECTORY}/{name}"
                            or path.startswith(
                                f"{PROJECT_SOURCES_DIRECTORY}/{name}/"
                            )
                            for name in existing
                        )
                    ]
                    for group, paths in found.items()
                }
            self._send(
                "sources_checked",
                sources=[path for path in sources
                         if path not in plan.get("unreadable", ())],
                add=plan["add"],
                files=plan["files"],
                skipped_folders=[Path(path).name for path in plan["skipped"]],
                changes=changes,
            )
        except Exception as error:
            self._report_error(
                "gui.sources.check.failed",
                error,
                f"Could not check the sources: {error}",
            )

    def add_project_sources(
        self, sources: list[str], decisions: object = None,
        selected_files: dict[str, list[str]] | None = None,
    ) -> None:
        """Add confirmed sources and restore the active chat.

        Parameters
        ----------
        sources: list[str]
            Source paths approved for addition to the active project.
        decisions: object, optional
            For sources already in the project, sync actions keyed by the
            ``sources/`` paths reported by ``check_sources``. Defaults to
            ``None``: copies already in the project stay as they are.
        selected_files: dict[str, list[str]] | None, optional
            Exact file selections for new sources, as accepted by the core.
            Defaults to None, using the ordinary scan selection.

        Notes
        -----
        Only sources not yet in the project are copied; folders without any
        file to copy are skipped. The index is refreshed once at the end.

        """

        root = None
        conversation_id = None
        try:
            _require_project(self.session, self.active_conversation)
            project = self._preflight_source_project(
                self.session.project.root, "Could not finish adding sources",
                allow_mirror=False,
            )
            if project is None:
                return
            _path_list(sources, "source files or folders")
            root = project.root
            conversation_id = self.active_conversation.conversation_id
            self.project_trace.emit(
                "gui.sources.add.requested",
                component="gui_engine",
                data={
                    "sources": sources, "decisions": decisions,
                    "selected_files": selected_files,
                },
            )
            self._send(
                "status", message="Adding sources and updating the index…"
            )
            _check_decisions(decisions)
            # A folder without a single file of the project's types cannot
            # be copied, and a source already in the project changes only
            # through the user's choices; the check told the user both.
            plan = preview_project_sources(
                project, sources, _skip_unreadable=selected_files is None,
            )
            new = [
                value
                for value, item in zip(plan["sources"], plan["add"])
                if item["state"] != "existing"
            ]
            if selected_files is not None and not new:
                if selected_files:
                    raise ValueError("Selections require new sources.")
            if new:
                options = {
                    "trace": self.project_trace,
                    "on_organization": self._organization_observer(
                        project, "add"),
                }
                if selected_files is not None:
                    options["selected_files"] = selected_files
                add_project_sources(root, new, **options)
            if decisions:
                self._apply_decisions(open_project(root), decisions)
            if new or decisions:
                self._refresh_sources(open_project(root))
            else:
                self._announce_project(
                    self.session.project, self.active_conversation
                )
            if plan.get("unreadable"):
                self._send(
                    "error", source_import_warning=True,
                    message="Some selected sources could not be added: "
                    + "; ".join(
                        f"{row['path']}: {row['reason']}"
                        for row in plan["files"] if "reason" in row
                    ),
                )
            self.project_trace.emit(
                "gui.sources.add.completed", component="gui_engine",
                data={"new_sources": new, "decisions": decisions},
            )
        except Exception as error:
            # A failed copy may have written some files: index what is there,
            # so an old in-memory index is never used.
            if root is not None and self.session is not None:
                try:
                    self._refresh_sources(open_project(root))
                except Exception as recovery_error:
                    error.add_note(
                        f"Index recovery failed: {recovery_error}"
                    )
                    # No old index may remain active after failed recovery.
                    self.close()
            if root is not None and self.session is None:
                self._recover_project(root, conversation_id)
            self._report_error(
                "gui.sources.add.failed",
                error,
                f"Could not finish adding sources: {error}",
            )

    def remove_project_sources(self, paths: list[str]) -> None:
        """Delete managed source copies through the core and reindex.

        Parameters
        ----------
        paths: list[str]
            Workspace-relative source snapshots to remove.

        """

        root = None
        conversation_id = None
        try:
            _require_project(self.session, self.active_conversation)
            project = self._preflight_source_project(
                self.session.project.root, "Could not remove sources",
            )
            if project is None:
                return
            root = project.root
            conversation_id = self.active_conversation.conversation_id
            self.project_trace.emit(
                "gui.sources.remove.requested",
                component="gui_engine",
                data={"paths": paths},
            )
            self._send(
                "status", message="Removing sources and updating the index…"
            )
            removed = remove_workspace_sources(
                project, paths, trace=self.project_trace,
                on_organization=self._organization_observer(
                    project, "remove"),
            )
            self.project_trace.emit(
                "gui.sources.remove.completed", component="gui_engine",
                data={"paths": removed},
            )
            self._refresh_sources(open_project(root))
        except Exception as error:
            # Refresh after a partial deletion to match the files on disk.
            if root is not None and self.session is not None:
                try:
                    self._refresh_sources(open_project(root))
                except Exception:
                    pass
            if root is not None and self.session is None:
                self._recover_project(root, conversation_id)
            self._report_error(
                "gui.sources.remove.failed",
                error,
                f"Could not remove sources: {error}",
            )

    def sync_sources(self, decisions: object = None) -> None:
        """Apply the user's choice for each changed source, then reindex.

        Parameters
        ----------
        decisions: object, optional
            Mapping of ``sources/`` paths from ``source_changes`` to
            ``import``, ``replace``, ``keep_both``, ``delete`` or ``keep``.
            Unlisted files are left untouched. Defaults to ``None``, which
            updates changed copies, removes deleted ones and imports nothing.

        Notes
        -----
        Copies the user edited in the project are kept unless a decision
        names them. The core checks every decision before changing files.
        The index is refreshed even if a file fails, so it matches the
        files on disk.

        """

        try:
            _require_project(self.session)
            project = self._preflight_source_project(
                self.session.project.root, "Could not update sources",
                allow_mirror=False,
            )
            if project is None:
                return
            _check_decisions(decisions)
            self._send(
                "status", message="Updating sources and the index…"
            )
            try:
                self._apply_decisions(project, decisions)
            finally:
                self._refresh_sources(open_project(project.root))
        except Exception as error:
            self._report_error(
                "gui.sources.sync.failed",
                error,
                f"Could not update sources: {error}",
            )

    def _apply_decisions(self, project: QAProject, decisions: object) -> None:
        """Let the core carry out what the user chose for changed sources.

        Parameters
        ----------
        project: QAProject
            Project as it is on disk.
        decisions: object
            See ``sync_sources``.

        """

        options = {
            "decisions": decisions,
            "on_organization": self._organization_observer(project, "sync"),
        }
        if self.project_trace.enabled:
            options["trace"] = self.project_trace
        sync_project_sources(project, **options)

    def _recover_project(self, root: Path, conversation_id: str) -> None:
        """Open a project again whose index could not be made.

        If that fails too, no project stays open, and the page asks the user
        to open it.

        Parameters
        ----------
        root: pathlib.Path
            Folder of the project.
        conversation_id: str
            Conversation that was open.

        """

        try:
            self._reopen_project_conversation(
                open_project(root), conversation_id
            )
        except Exception:
            self.close()
            self._send(
                "backend_failed",
                message=(
                    "Reopen the project to finish indexing. "
                    "Your saved conversations are preserved."
                ),
            )

    def edit_folder(
        self, folder: str, operation: str, **arguments: object
    ) -> None:
        """Delegate editing outputs/ and templates/ to the core API.

        Parameters
        ----------
        folder: str
            Workspace-relative editable directory.
        operation: str
            One of ``add``, ``mkdir``, ``replace`` or ``remove``.
        **arguments: object
            File paths and optional replacement policy from the GUI.

        """

        try:
            _require_project(self.session)
            project = self.session.project
            if operation == "add":
                changed = add_project_files(
                    project,
                    folder,
                    _path_list(arguments.get("paths")),
                    replace=arguments.get("replace") is True,
                )
            elif operation == "mkdir":
                name = arguments.get("name")
                if not isinstance(name, str):
                    raise ValueError("Choose a new directory name.")
                changed = [create_project_folder(project, folder, name)]
            elif operation == "replace":
                path = arguments.get("path")
                source = arguments.get("source")
                if not isinstance(path, str) or not isinstance(source, str):
                    raise ValueError("Choose a file and its replacement.")
                if not path.startswith(folder + "/"):
                    raise ValueError(f"Only files in {folder}/ can be edited.")
                changed = [replace_project_file(project, path, source)]
            elif operation == "remove":
                values = _path_list(arguments.get("paths"))
                if any(
                    not value.startswith(folder + "/") for value in values
                ):
                    raise ValueError(
                        f"Only files in {folder}/ can be deleted."
                    )
                changed = remove_project_files(project, values)
            else:
                raise ValueError(f"Unknown operation: {operation}.")
            self.project_trace.emit(
                f"gui.folder.{operation}",
                component="gui_engine",
                data={"folder": folder, "paths": changed},
            )
            self._send(
                "folder_changed",
                folder=folder,
                operation=operation,
                paths=changed,
                workspace_files=list_project_files(project),
            )
        except Exception as error:
            self._report_error(
                "gui.folder.edit.failed",
                error,
                f"Could not change {folder}/: {error}",
            )

    def _refresh_source_indexes(
        self, project: QAProject, reason: str,
    ) -> None:
        """Publish reconciliation before physical index preparation.

        Parameters
        ----------
        project: QAProject
            Reopened project after changes to sources or settings.
        reason: str
            Triggering refresh or recovery operation.

        """
        _source_records(project.root, allow_mirror=True)
        self._source_organization_commands.clear()
        self.session.refresh_sources(
            project, on_organization=self._organization_observer(
                project, reason),
        )

    def _refresh_sources(self, project: QAProject) -> None:
        """Re-index changed sources, keeping the models and the chat.

        Only new or changed files are chunked and embedded; the models
        stay loaded, so adding or removing a file does not reload them.

        Parameters
        ----------
        project: QAProject
            Current project and its associated metadata.

        """

        self._refresh_source_indexes(project, "refresh")
        self.project_trace.emit(
            "gui.sources.refreshed",
            component="gui_engine",
            data={
                "index_status": self.session.index_status,
                "changes": self.session.source_changes,
            },
        )
        self._announce_project(project, self.active_conversation)

    def _reopen_project_conversation(
        self, project: QAProject, conversation_id: str
    ) -> None:
        """Discover records before restoring a moved or updated project.

        Parameters
        ----------
        project: QAProject
            Current project and its associated metadata.
        conversation_id: str
            Identifier of the saved conversation.

        """

        _source_records(project.root, allow_mirror=True)
        self._close_traces()
        store = ConversationStore(project.root)
        store.ensure()
        conversation = store.select(conversation_id)
        self.conversation_store = store
        self.active_conversation = conversation
        self._start_conversation_trace(project.root, conversation)
        with self.project_trace.span(
            "gui.project.open", component="gui_engine",
            data={"reason": "internal_reopen", "conversation_id":
                  conversation.conversation_id},
        ):
            self._activate_project(project, conversation)

    def _name_active_conversation(
        self, question: str, answer: str = ""
    ) -> None:
        """Generate and persist a short title from the first exchange.

        The answer, when given, lets the model resolve abbreviations and
        jargon instead of guessing what they stand for.

        Parameters
        ----------
        question: str
            Question that the chat gets its name from.
        answer: str, optional
            Its answer. Defaults to ``''``.

        """

        if (
            self.session is None
            or self.conversation_store is None
            or self.active_conversation is None
        ):
            return
        excerpt = _answer_excerpt(answer, 1200)
        prompt = f"Question: {question}\n"
        if excerpt:
            prompt += f"Answer: {excerpt}\n"
        # The router model writes titles; it stays loaded, so no switch.
        reply = self.session.router_reply(
            "Create a concise conversation title. Use three to six words. "
            "Describe the topic, not the user's request. Keep abbreviations "
            "and technical terms as the user wrote them; expand one only as "
            "the answer defines it, never by guessing. Do not use citations, "
            "brackets, labels, quotation marks, or punctuation. Return only "
            "the title.",
            f"{prompt}Title:",
            max_new_tokens=32,
            language_context=(question,),
        )
        title = _chat_title(reply, question)
        if not title:
            return
        renamed = self._store_name(
            self.active_conversation.conversation_id, title
        )
        self.active_trace.emit(
            "conversation.title.generated", component="gui_engine",
            data=asdict(renamed),
        )
        self._send_conversations("conversations")

    def ask(
        self,
        question: str,
        retrieval_count: int | None = None,
        generation_settings: dict[str, object] | None = None,
        effort: dict[str, int] | str | None = None,
        seed: int | str | None = None,
        from_documents: bool = False,
    ) -> None:
        """Ask the loaded project and emit its saved answer and evidence.

        Generation settings accompanying a question are also persisted to
        profile.ini. Retrieval effort does not rebuild the project indexes.

        Parameters
        ----------
        question: str
            Question about the active project.
        retrieval_count: int | None, optional
            Number of evidence results to use for this answer. Defaults to
            ``None``.
        generation_settings: dict[str, object] | None, optional
            Temperature, thinking, and answer length for this answer. Defaults
            to ``None``.
        effort: dict[str, int] | str | None, optional
            Effort for this answer: ``{"model": i, "search_depth": j}``
            picks the model of effort level i and search-depth step j
            (zero-based; the step is the number of passages retrieved). A
            level name such as ``"lagom"`` uses the same index for both.
            Defaults to ``None``.
        seed: int | str | None, optional
            Seed of this turn, or its decimal digits. It wins over a seed
            that is set for the model. None or blank text leaves the choice
            to the core. The page sends a typed seed as ``_seed`` among the
            generation settings. Defaults to ``None``.
        from_documents: bool, optional
            Whether to answer a question about the chat from the documents
            instead. The page sends ``_from_documents`` among the generation
            settings. Defaults to ``False``.

        Notes
        -----
        Requires an active session. Progress phases and the final serialized
        turn are emitted as events; the method does not return the answer
        string. Model/state failures become error events, potentially after
        in-memory history has advanced.

        """

        self._answer(
            question, retrieval_count, generation_settings, effort, seed,
            from_documents=from_documents,
        )

    def regenerate(
        self,
        turn_uuid: str,
        retrieval_count: int | None = None,
        generation_settings: dict[str, object] | None = None,
        effort: dict[str, int] | str | None = None,
        seed: int | str | None = None,
        *,
        check: bool = True,
    ) -> None:
        """Answer the last question of the chat again and replace its answer.

        The core decides whether that is possible, chooses the seed and takes
        the earlier answer out of use; see ``RAGSession.regenerate``. All
        settings are those of this request, not of the earlier answer.

        Parameters
        ----------
        turn_uuid: str
            Identity of the answer, which has to be the last one.
        retrieval_count: int | None, optional
            See ``ask``. Defaults to ``None``.
        generation_settings: dict[str, object] | None, optional
            See ``ask``. Defaults to ``None``.
        effort: dict[str, int] | str | None, optional
            See ``ask``. Defaults to ``None``.
        seed: int | str | None, optional
            See ``ask``. Defaults to ``None``.
        check: bool, optional
            Whether to refuse if the answer would be the same. A replay turns
            it off. Defaults to ``True``.

        Notes
        -----
        Sends the same events as a question. The new turn of ``answered``
        names the one that it replaces. After a Stop or an error, the earlier
        answer is still the last one.

        """

        self._answer(
            None, retrieval_count, generation_settings, effort, seed,
            replaces=turn_uuid, check=check,
        )

    def regeneration(self, request: object) -> None:
        """Tell the page whether the last answer can be regenerated.

        Parameters
        ----------
        request: object
            ``project``, ``conversation_id``, the ``effort`` chosen in the
            question box as for ``ask``, and a ``request_id``. The other
            settings are those saved in the project.

        Notes
        -----
        Sends ``regeneration`` with the identity of the last answer
        (``turn_uuid``), the ``reason`` why it cannot be regenerated or None,
        and the names of the settings that would differ (``changes``). No
        model is loaded or called.

        """

        request = request if isinstance(request, dict) else {}
        reply = _chat_reply(request)
        try:
            self._require_chat(reply)
            indexes = _effort_indexes(request.get("effort"))
            model_id, depth = (
                (None, None) if indexes is None
                else self._effort_choice(indexes)
            )
            settings = _answer_settings_payload(self.session.project.profile)
            state = self.session.regeneration(
                chat_model=(
                    model_id if self.session.chat_session.backend
                    == BACKEND_MLX else None
                ),
                retrieval_count=depth,
                generation_settings={
                    key: settings[key]
                    for key in ("temperature", "thinking", "max_new_tokens")
                },
            )
            self._send(
                "regeneration", **reply, turn_uuid=state.turn_uuid,
                reason=state.reason,
                changes=[change.setting for change in state.changes],
            )
        except Exception as error:
            self._send("regeneration", **reply, error=str(error))

    def outline(self, request: object) -> None:
        """Send the page the outline of the open conversation.

        Parameters
        ----------
        request: object
            ``project``, ``conversation_id`` and a ``request_id``.

        Notes
        -----
        Sends ``outline`` with the data of ``outline_data``, or with an
        ``error``. The core makes it from the saved turns: no model is
        loaded or called, and nothing is saved.

        """

        reply = _chat_reply(request if isinstance(request, dict) else {})
        try:
            self._require_chat(reply)
            self._send(
                "outline", **reply, **outline_data(self.session.outline())
            )
        except Exception as error:
            self._send("outline", **reply, error=str(error))

    def _require_chat(self, request: dict[str, object]) -> None:
        """Refuse a request about a conversation that is no longer open.

        Parameters
        ----------
        request: dict[str, object]
            ``project`` and ``conversation_id``, as the page knows them.

        Raises
        ------
        ValueError
            If another conversation is open, or none.

        """

        if (
            self.session is None or self.active_conversation is None
            or request["project"] != str(self.session.project.root)
            or request["conversation_id"]
            != self.active_conversation.conversation_id
        ):
            raise ValueError("The chat is not open.")

    def _effort_choice(self, indexes: tuple[int, int]) -> tuple[str, int]:
        """Read what an effort level and a search-depth step stand for.

        Parameters
        ----------
        indexes: tuple[int, int]
            Zero-based level and step.

        Returns
        -------
        tuple[str, int]
            Model of the level and number of passages of the step, as saved
            in the open project.

        """

        root = self.session.project.root
        levels = read_effort_levels(root, self.session.backend)
        return (
            str(levels[indexes[0]]["model"]),
            read_search_depth(root)[indexes[1]],
        )

    def _answer(
        self,
        question: str | None,
        retrieval_count: int | None,
        generation_settings: dict[str, object] | None,
        effort: dict[str, int] | str | None,
        seed: int | str | None,
        *,
        replaces: str | None = None,
        check: bool = True,
        from_documents: bool = False,
    ) -> None:
        """Ask a new question, or the last one again, and send its answer.

        Parameters
        ----------
        question: str | None
            New question. None if the last one is asked again.
        retrieval_count: int | None
            See ``ask``.
        generation_settings: dict[str, object] | None
            See ``ask``.
        effort: dict[str, int] | str | None
            See ``ask``.
        seed: int | str | None
            See ``ask``.
        replaces: str | None, optional
            Identity of the answer that is replaced; see ``regenerate``.
            Defaults to ``None``.
        check: bool, optional
            See ``regenerate``. Defaults to ``True``.
        from_documents: bool, optional
            See ``ask``. Defaults to ``False``.

        """

        try:
            if self.session is None:
                raise RuntimeError("Open a project before asking a question.")
            if question is None:
                question = (
                    self.session.turns[-1].question
                    if self.session.turns else ""
                )
            generation_settings = dict(generation_settings or {})
            full_form = "_title_question" in generation_settings
            title_question = str(
                generation_settings.pop("_title_question", question)
            )
            seed = parse_seed(generation_settings.pop("_seed", seed))
            from_documents = generation_settings.pop(
                "_from_documents", from_documents) is True
            profile = self.session.project.profile
            requested = {
                "question": question,
                "title_question": title_question,
                "retrieval_count": retrieval_count,
                "generation_settings": generation_settings,
                "profile_generation_settings": _answer_settings_payload(
                    profile
                ),
                "generation_provenance": (
                    "profile_difference" if full_form else "explicit_request"
                ),
                "explicit_generation_settings": {
                    key: value
                    for key, value in generation_settings.items()
                    if not full_form or value != _answer_settings_payload(
                        profile
                    ).get(key)
                },
                "effort": effort,
                "seed": seed,
                "conversation_id": (
                    self.active_conversation.conversation_id
                    if self.active_conversation is not None else None
                ),
                **({} if replaces is None
                   else {"replaces_turn_uuid": replaces}),
                **({"from_documents": True} if from_documents else {}),
            }
            if self.active_trace.enabled:
                try:
                    snapshot = read_source_manifest(self.session.project)
                    requested.update({
                        "source_organization_revision":
                            snapshot.manifest.revision,
                        "source_organization_sha256": snapshot.sha256,
                    })
                except (OSError, ValueError) as error:
                    requested["source_organization_error"] = str(error)
            with self.active_trace.span(
                "gui.question.request" if replaces is None
                else "gui.answer.regenerate",
                component="gui_engine", data=requested,
            ):
                self._answer_stop.clear()
                self._answering = True
                publish = self._organization_observer(
                    self.session.project, "automatic",
                )

                def observer(result: SourceLifecycleResult) -> None:
                    """Notify only meaningful semantic outcomes.

                    Parameters
                    ----------
                    result: SourceLifecycleResult
                        Outcome of source organization reconciliation.

                    """
                    if (result.changed or result.error
                            or result.trace_error):
                        publish(result)

                def synchronized(result: SourceLifecycleResult) -> None:
                    """Publish the completed source refresh.

                    Parameters
                    ----------
                    result: SourceLifecycleResult
                        Completed reconciliation and indexing outcome.

                    """
                    self._send(
                        "status", message="Project sources synchronized."
                    )
                    self._send(
                        "sources_synchronized",
                        project=str(self.session.project.root),
                        index_status=self.session.index_status,
                        changes=self.session.source_changes,
                        skipped_source_formats=list(
                            self.session.skipped_source_formats
                        ),
                        source_read_failures=list(
                            self.session.source_read_failures
                        ),
                        workspace_files=list_project_files(
                            self.session.project
                        ),
                    )
                if self._answer_stop.is_set():
                    raise GenerationCancelled("Stopped by the user.")
                if profile.seed is None:
                    # A project from before seeds gets one with its first
                    # question. Only opening it leaves it as it was.
                    self._save_answer_settings({"seed": None})
                # Answer settings belong to the project; every chat uses them.
                self._save_answer_settings(generation_settings)
                self._use_project_answer_settings()
                indexes = _effort_indexes(effort)
                is_mlx = self.session.chat_session.backend == BACKEND_MLX
                # Name a new chat from its first question and answer. What
                # only asks to remember something says little about the chat.
                name_after_answer = (
                    indexes is not None
                    and all(map(_only_remembers, self.session.turns))
                    and self.conversation_store is not None
                    and self.active_conversation is not None
                    and self.active_conversation.name.startswith(
                        "Conversation "
                    )
                )
                if indexes is not None:
                    model_id, retrieval_count = self._effort_choice(indexes)
                    # RAGSession switches chat models in place only on MLX.
                    if is_mlx:
                        if model_id != self.session.chat_session.model_id:
                            # Loading can take seconds; show its own stage.
                            self._send(
                                "answer_phase",
                                phase=ENGINE_PHASE_LOADING_MODEL,
                                model_id=model_id,
                            )
                        self.session.use_chat_model(model_id)
                if self.active_trace.enabled:
                    self.active_trace.emit(
                        "gui.question.settings.resolved",
                        component="gui_engine",
                        data={
                            "effort_indexes": (
                                list(indexes) if indexes else None
                            ),
                            "selected_model": model_id if indexes else None,
                            "model_selection_applied": bool(
                                indexes and is_mlx
                            ),
                            "retrieval_count": (
                                retrieval_count if retrieval_count is not None
                                else profile.retrieval_count
                            ),
                            "chat_model": self.session.chat_session.model_id,
                        },
                    )
                self._send("status", message="Finding evidence and answering…")
                options: dict[str, object] = {}
                if retrieval_count is not None:
                    options["retrieval_count"] = retrieval_count
                if generation_settings:
                    options["generation_settings"] = {
                        key: value
                        for key, value in generation_settings.items()
                        if key in ("temperature", "thinking", "max_new_tokens")
                    }
                # The RAG core resolves project-type and intent guidance.
                stream = _AnswerStream(self._send)
                options["token_callback"] = stream.add
                options["phase_callback"] = lambda phase, details: self._send(
                    "answer_phase",
                    phase=phase,
                    **details,
                )
                options["activity_callback"] = lambda event: self._send(
                    "answer_activity", **event
                )
                if self.read_command is not None:
                    options["confirm_callback"] = self._confirm_plan
                    options["choice_callback"] = self._choose_option
                # Reports such as research briefings also get a one-page PDF.
                options["pdf_writer"] = write_report_pdf
                options["on_organization"] = observer
                options["on_sources_synchronized"] = synchronized
                options["stop_requested"] = self._answer_stop.is_set
                if seed is not None:
                    options["seed"] = seed
                if from_documents and replaces is None:
                    options["from_documents"] = True
                try:
                    with self._live_usage():
                        if replaces is None:
                            self.session.ask(question, **options)
                        else:
                            self.session.regenerate(
                                replaces, check=check, **options,
                            )
                finally:
                    self._answering = False
                    self._answer_stop.clear()
                stream.flush()
                if (
                    self.conversation_store is not None
                    and self.active_conversation is not None
                ):
                    self.active_conversation = self.conversation_store.touch(
                        self.active_conversation.conversation_id,
                        ownership=self._store_ownership(
                            self.active_conversation.conversation_id
                        ),
                        state_writer=self._store_state_writer(
                            self.active_conversation.conversation_id
                        ),
                    )
                if self.active_trace.enabled:
                    self.active_trace.emit(
                        "gui.question.saved", component="gui_engine",
                        data={
                            "conversation_turn_uuid": (
                                self.session.turns[-1].conversation_turn_uuid
                            ),
                            "turn_count": len(self.session.turns),
                            "checkpoint_id": getattr(
                                self.session, "_checkpoint_id", None
                            ),
                            # Whatever chose it, this seed repeats the turn.
                            "seed": self.session.turns[-1].parameters.get(
                                "seed"
                            ),
                        },
                    )
                # Question events belong to the conversation trace. Finish
                # publishing any shared diagnostics before acknowledging the
                # saved answer, including with a headless engine.
                self.project_trace.flush()
                # An answer can add files (a tool's report in outputs/, the
                # conversation log), so the workspace tree is refreshed too.
                self._send(
                    "answered",
                    turn=_turn_payloads(self.session.turns[-1:])[0],
                    usage=self._usage_totals(),
                    workspace_files=list_project_files(self.session.project),
                    # The outline follows only after the title of a new chat.
                    **self._remembered_here(),
                    skipped_source_formats=list(
                        self.session.skipped_source_formats
                    ),
                    source_read_failures=list(
                        self.session.source_read_failures
                    ),
                )
        except GenerationCancelled:
            self._answering = False
            self._answer_stop.clear()
            # Stop: no turn is saved, and models and project stay loaded.
            self.active_trace.emit(
                "gui.answer.cancelled",
                component="gui_engine",
                data={"reason": "Stopped by the user."},
            )
            try:
                self.project_trace.flush()
            except Exception as error:
                self._report_error("gui.question.failed", error, str(error))
                return
            self._send("answer_cancelled", usage=self._usage_totals())
            return
        except Exception as error:
            self._answering = False
            self._answer_stop.clear()
            try:
                self.project_trace.flush()
            except Exception as trace_error:
                error.add_note(
                    f"Project trace flush failed: {trace_error!r}"
                )
            self._report_error(
                "gui.question.failed",
                error,
                str(error),
            )
            return
        if name_after_answer and not _only_remembers(self.session.turns[-1]):
            try:
                self._name_active_conversation(
                    title_question, self.session.turns[-1].answer
                )
            except Exception as error:
                # The answer is saved; a failed title keeps the default name.
                self.active_trace.emit(
                    "gui.conversation.title.failed",
                    component="gui_engine",
                    data={"error": str(error)},
                )

    def cancel_answer(self) -> None:
        """Stop the running answer at its next generated token.

        Notes
        -----
        Called from the input thread, so it works while ``ask`` is busy.
        Without a running answer it does nothing. The answer ends with an
        ``answer_cancelled`` event; no turn is saved and loaded models stay
        in memory.

        """

        if self._answering:
            self._answer_stop.set()

    @contextmanager
    def _live_usage(self) -> Iterator[None]:
        """Send the tokens used by the running answer twice a second.

        Yields
        ------
        None
            Control while periodic progress reporting runs.

        Notes
        -----
        A background thread reads the model sessions' token totals, which
        grow while a reply streams, and sends ``usage_progress`` events
        with the tokens read and generated so far for this answer.

        """

        session = self.session
        mark = session.usage_mark()
        stopped = Event()

        def tick() -> None:
            """Periodically publish token usage while the answer is active."""

            while not stopped.wait(0.5):
                self._send("usage_progress", **session.usage_since(mark))

        ticker = Thread(target=tick, name="kilin-usage", daemon=True)
        ticker.start()
        try:
            yield
        finally:
            stopped.set()
            ticker.join(timeout=1.0)

    def _usage_totals(self) -> dict[str, dict[str, int]]:
        """Tokens used by the open chat and by the whole project.

        Returns
        -------
        dict[str, dict[str, int]]
            ``chat`` and ``project``, each with ``input_tokens``,
            ``output_tokens``, and ``answers``. The project counts every
            saved chat, deleted chats included; a turn that branched chats
            share is counted once.

        """

        def add(total: dict[str, int], parameters: object) -> bool:
            """Accumulate token counts and answer count from a usage record.

            Parameters
            ----------
            total: dict[str, int]
                Mutable token counters accumulated across records.
            parameters: object
                Model usage record, expected to contain a usage dictionary.

            Returns
            -------
            bool
                True when a complete valid usage record was accumulated.

            """

            usage = (
                parameters.get("usage")
                if isinstance(parameters, dict)
                else None
            )
            if isinstance(usage, dict):
                counts = [usage.get(key) for key in (
                    "input_tokens", "output_tokens",
                )]
                if any(type(value) is not int or value < 0
                       for value in counts):
                    return False
                total["input_tokens"] += counts[0]
                total["output_tokens"] += counts[1]
                total["answers"] += 1
                return True
            return False

        empty = {"input_tokens": 0, "output_tokens": 0, "answers": 0}
        chat = dict(empty)
        project = dict(empty)
        if self.session is None:
            return {"chat": chat, "project": project}
        for turn in self.session.turns:
            add(chat, getattr(turn, "parameters", None))
        seen: set[str] = set()
        traces = self.session.project.root / "logs" / "traces"
        for path in sorted(traces.rglob("conversation_*.json")):
            try:
                state = conversation_state(
                    read_conversation_json(path.read_text(encoding="utf-8"))
                )
            except (OSError, ValueError):
                continue  # An unreadable file is left out of the total.
            for turn in state.get("turns", []):
                key = turn["conversation_turn_uuid"]
                if key not in seen and add(project, turn["parameters"]):
                    seen.add(key)
        return {"chat": chat, "project": project}

    def _wait_for_choice(
        self, kind: str, message: str
    ) -> dict[str, object] | None:
        """Read commands until the page answers what the user was asked.

        Parameters
        ----------
        kind: str
            ``plan`` or ``option``, for the trace.
        message: str
            Error for every other command. It is marked ``pending_choice``, so
            that the page keeps the question.

        Returns
        -------
        dict[str, object] | None
            The ``plan_choice`` command. None if the input has ended.

        Raises
        ------
        GenerationCancelled
            If the user stops the answer.

        """

        while True:
            command = self.read_command()
            if command is None:
                self.active_trace.emit(
                    "gui.interaction.input.ended", component="gui_engine",
                    status="failed", data={"kind": kind},
                )
                return None
            if command.get("action") == "cancel_answer":
                raise GenerationCancelled("Stopped by the user.")
            if command.get("action") == "plan_choice":
                return command
            self._send("error", message=message, pending_choice=True)

    def _confirm_plan(self, plan: ToolPlan) -> PlanChoice:
        """Wait for the user's choice on a tool plan.

        The page shows the plan from the ``processing`` answer phase that
        precedes this call and answers with a ``plan_choice`` command.

        Parameters
        ----------
        plan: ToolPlan
            The plan the page is showing.

        Returns
        -------
        PlanChoice
            ``continue``, ``quick``, or ``cancel``. Ended input cancels.

        Raises
        ------
        GenerationCancelled
            If the user stops the answer.

        Notes
        -----
        Commands are sequential, so other commands cannot run meanwhile;
        each is answered with an error event marked ``pending_choice``
        and the wait continues. The page must retain the controls.

        """

        command = self._wait_for_choice(
            "plan", "Choose Continue, Quick, or Cancel for the plan first."
        )
        if command is None:
            return PLAN_CHOICE_CANCEL
        choice = command.get("choice")
        if choice in PLAN_CHOICE_CHOICES:
            return choice
        self.active_trace.emit(
            "gui.interaction.input.invalid", component="gui_engine",
            status="failed", data={"kind": "plan", "choice": choice},
        )
        return PLAN_CHOICE_CANCEL

    def _choose_option(
        self, question: str, options: tuple[str, ...]
    ) -> int | None:
        """Wait for the user to pick one of a tool's options.

        The page shows the options from the ``processing`` answer phase
        that precedes this call and answers with a ``plan_choice`` command
        whose choice is ``option:<index>`` or ``cancel``. Rejected
        unrelated commands emit errors marked ``pending_choice``;
        they must not dismiss the question or abort the answer.

        Parameters
        ----------
        question: str
            The question the page is showing.
        options: tuple[str, ...]
            The options the page is showing.

        Returns
        -------
        int | None
            The chosen index; None for cancel, an invalid answer, or ended
            input.

        Raises
        ------
        GenerationCancelled
            If the user stops the answer.

        """

        command = self._wait_for_choice(
            "option", f"Answer the question first: {question}"
        )
        if command is None:
            return None
        choice = str(command.get("choice") or "")
        number = choice.removeprefix("option:")
        if choice.startswith("option:") and number.isdigit():
            index = int(number)
            if index < len(options):
                return index
        if choice != PLAN_CHOICE_CANCEL:
            self.active_trace.emit(
                "gui.interaction.input.invalid", component="gui_engine",
                status="failed", data={"kind": "option", "choice": choice},
            )
        return None

    def create_conversation(
        self, *, branch: bool = False, turn_count: int | None = None
    ) -> None:
        """Create an empty conversation or branch the selected conversation.

        Parameters
        ----------
        branch: bool, optional
            Whether to copy resumable state from the active conversation
            instead of creating an empty conversation. Defaults to ``False``.
        turn_count: int | None, optional
            Number of the active conversation's first turns a branch keeps.
            None keeps every turn. Defaults to ``None``.

        Notes
        -----
        Creates a new or branched store record, then activates it while reusing
        loaded models. A new empty conversation reopens an unused empty one
        instead, if any, so empty files do not pile up. The previous
        conversation remains available. Errors are reported through the
        frontend error channel.

        """

        try:
            _require_project(
                self.session, self.conversation_store,
                self.active_conversation,
            )
            with self.project_trace.span(
                "gui.conversation.create", component="gui_engine",
                data={
                    "previous_conversation_id": (
                        self.active_conversation.conversation_id
                    ),
                    "branch": branch, "turn_count": turn_count,
                },
            ):
                unused = None if branch else self._unused_empty_conversation()
                if unused is not None:
                    self.conversation_store.select(unused.conversation_id)
                    self.project_trace.emit(
                        "gui.conversation.create.result",
                        component="gui_engine",
                        data={
                            **self._conversation_trace_record(unused),
                            "reused": True,
                        },
                    )
                    self._switch_with_store_rollback(unused)
                    return
                parent_id = (
                    self.active_conversation.conversation_id
                    if branch else None
                )
                conversation = self.conversation_store.create(
                    branch_from=parent_id,
                    turn_count=turn_count,
                    ownership=(
                        self._store_ownership(parent_id)
                        if parent_id is not None
                        else None
                    ),
                )
                self.project_trace.emit(
                    "gui.conversation.create.result", component="gui_engine",
                    data={
                        **self._conversation_trace_record(conversation),
                        "reused": False,
                    },
                )
                self._switch_with_store_rollback(conversation)
        except Exception as error:
            self._report_error(
                "gui.conversation_create.failed",
                error,
                str(error),
            )

    def _conversation_trace_record(
        self, conversation: ConversationInfo
    ) -> dict[str, object]:
        """Describe a registered record without reading its saved turns.

        Parameters
        ----------
        conversation: ConversationInfo
            Registered conversation, including branch origin metadata.

        Returns
        -------
        dict[str, object]
            Metadata and its workspace-relative state path.

        """

        path = self.conversation_store.state_path(conversation)
        return {
            **asdict(conversation),
            "path": path.relative_to(
                self.conversation_store.project_directory
            ).as_posix(),
        }

    def _unused_empty_conversation(self) -> ConversationInfo | None:
        """Find an empty conversation other than the active one.

        Returns
        -------
        ConversationInfo | None
            The first such conversation in creation order, or None. Empty
            conversations are not listed, so one left unused is reopened
            rather than a new file created.

        """

        active = self.active_conversation.conversation_id
        for item in self.conversation_store.conversations():
            if item.conversation_id == active:
                continue
            try:
                if self.conversation_store.is_empty(item.conversation_id):
                    return item
            except ValueError:
                continue
        return None

    def select_conversation(self, conversation_id: str) -> None:
        """Switch conversations while retaining loaded project resources.

        Parameters
        ----------
        conversation_id: str
            Identifier of a conversation registered in the current project
            store.

        Notes
        -----
        Operation errors are caught and reported through an error event.
        A rejected target-file lock restores the previous store selection and
        keeps the existing live session active.

        """

        try:
            _require_project(self.conversation_store)
            with self.project_trace.span(
                "gui.conversation.select", component="gui_engine",
                data={"conversation_id": conversation_id},
            ):
                conversation = self.conversation_store.select(conversation_id)
                if (
                    self.active_conversation is not None
                    and conversation.conversation_id
                    == self.active_conversation.conversation_id
                ):
                    self.project_trace.emit(
                        "gui.conversation.select.unchanged",
                        component="gui_engine",
                        data={"conversation_id": conversation_id},
                    )
                    return
                self._switch_with_store_rollback(conversation)
        except Exception as error:
            self._report_error(
                "gui.conversation_select.failed",
                error,
                str(error),
            )

    def rename_conversation(self, conversation_id: str, name: str) -> None:
        """Rename one conversation without changing its saved state.

        Parameters
        ----------
        conversation_id: str
            Identifier of a conversation registered in the current project
            store.
        name: str
            Requested display name, normalized and validated by
            ConversationStore.

        Notes
        -----
        Operation errors are caught and reported through an error event. The
        method is synchronous; event-sink or error-reporting failures may still
        propagate.

        """

        try:
            _require_project(self.conversation_store)
            with self.project_trace.span(
                "gui.conversation.rename", component="gui_engine",
                data={"conversation_id": conversation_id, "name": name},
            ):
                renamed = self._store_name(conversation_id, name)
                self.project_trace.emit(
                    "gui.conversation.renamed", component="gui_engine",
                    data=self._conversation_trace_record(renamed),
                )
                self._send_conversations("conversations")
        except Exception as error:
            self._report_error(
                "gui.conversation_rename.failed",
                error,
                str(error),
            )

    def delete_conversation(self, conversation_id: str) -> None:
        """Archive one conversation and select a remaining conversation.

        The frontend is notified before trace cleanup so it can remove the
        row immediately. An active diagnostic trace is already durable after
        every accepted event, so deletion detaches it instead of appending a
        closing event that would rewrite a potentially large JSON document.

        Parameters
        ----------
        conversation_id: str
            Identifier of the saved conversation.

        """

        try:
            _require_project(
                self.session, self.conversation_store,
                self.active_conversation,
            )
            with self.project_trace.span(
                "gui.conversation.delete", component="gui_engine",
                data={"conversation_id": conversation_id},
            ):
                deleting_active = (
                    conversation_id == self.active_conversation.conversation_id
                )
                self._send(
                    "conversation_delete_started",
                    conversation_id=conversation_id,
                )
                if deleting_active and isinstance(
                    self.conversation_trace, TraceLogger
                ):
                    self.conversation_trace.flush()
                catalog_ids = {
                    item.conversation_id
                    for item in self.conversation_store.conversations()
                }
                replacement, archived_path = self.conversation_store.archive(
                    conversation_id,
                    ownership=self._store_ownership(conversation_id),
                )
                self.project_trace.emit(
                    "gui.conversation.deleted", component="gui_engine",
                    data={
                        "conversation_id": conversation_id,
                        "archived_path": archived_path.relative_to(
                            self.conversation_store.project_directory
                        ).as_posix(),
                        "replacement": self._conversation_trace_record(
                            replacement
                        ),
                        "replacement_created": (
                            replacement.conversation_id not in catalog_ids
                        ),
                        "deleted_active": deleting_active,
                    },
                )
                if deleting_active:
                    self._detach_conversation_trace()
                    self._switch_conversation(
                        replacement, close_current_trace=False
                    )
                else:
                    self._send_conversations("conversations")
        except Exception as error:
            if self.conversation_store is not None:
                try:
                    self._send_conversations("conversations")
                except Exception:
                    pass
            self._report_error(
                "gui.conversation_delete.failed", error, str(error)
            )

    def rename_project(self, name: str) -> None:
        """Rename the active workspace folder, then reopen the same chat.

        Parameters
        ----------
        name: str
            New name of the project and its folder.

        Notes
        -----
        The rename request is recorded before releasing the old trace leases.
        Its matching completion is recorded only after successful activation
        in the renamed directory. The two point events share an identity;
        no span or file lease crosses the filesystem move.

        """

        source = destination = None
        conversation_id = None
        moved = False
        try:
            _require_project(self.session, self.active_conversation)
            clean = name.strip()
            if (
                not clean
                or clean in {".", ".."}
                or Path(clean).name != clean
                or "/" in clean
                or "\\" in clean
            ):
                raise ValueError("Use a single folder name without / or \\.")
            source = self.session.project.root
            destination = source.with_name(clean)
            if destination == source:
                return
            if destination.exists():
                raise ValueError(f"A folder named {clean!r} already exists.")
            conversation_id = self.active_conversation.conversation_id
            rename = {
                "rename_id": uuid4().hex,
                "source_directory": str(source),
                "destination_directory": str(destination),
                "conversation_id": conversation_id,
            }
            self.project_trace.emit(
                "gui.project.rename.requested",
                component="gui_engine", data=rename,
            )
            self.close()
            source.rename(destination)
            moved = True
            project = open_project(destination)
            self._reopen_project_conversation(project, conversation_id)
            self.project_trace.emit(
                "gui.project.rename.completed",
                component="gui_engine", data=rename,
            )
        except Exception as error:
            if source is not None and self.session is None:
                try:
                    self._close_traces()
                    if moved:
                        destination.rename(source)
                    self._reopen_project_conversation(
                        open_project(source), conversation_id
                    )
                except Exception:
                    self.close()
                    self._send(
                        "backend_failed",
                        message=(
                            "Could not reopen the project after renaming. "
                            "Reopen it from the saved projects list."
                        ),
                    )
            self._report_error(
                "gui.project.rename.failed",
                error,
                f"Could not rename the project: {error}",
            )

    def delete_project(self, directory: str) -> None:
        """Move a closed project into the deleted folder beside it.

        Sends the updated projects list, without the deleted project.

        Parameters
        ----------
        directory: str
            Folder containing the project's profile.ini.

        """

        try:
            folder = Path(directory).expanduser()
            if (
                self.session is not None
                and self.session.project.root == folder.resolve()
            ):
                raise RuntimeError("Close the project before deleting it.")
            delete_project(folder)
            self.list_saved_projects("")
        except Exception as error:
            self._report_error(
                "gui.project.delete.failed",
                error,
                f"Could not delete the project: {error}",
            )

    def save_source_card_settings(self, request: object) -> None:
        """Save independent card settings and reconcile derived indexes.

        Parameters
        ----------
        request: object
            Fully specified and validated indexing and model settings.

        Notes
        -----
        Valid cards are not regenerated merely because the model changed.
        An incomplete write is rolled back using the previous profile text.
        Ordinary chunk and retrieval indexes are never rebuilt here.

        """

        try:
            if self.session is None or getattr(self.session, "_closed", False):
                raise RuntimeError("Open a project before changing cards.")
            current = self._preflight_source_project(
                self.session.project.root, "Could not update source cards",
            )
            if current is None:
                return
            policy, models = self._validate_source_card_settings(request)
            session = self.session
            root = session.project.root
            path = root / PROFILE_FILE
            original = path.read_text(encoding="utf-8")
            before = self._source_card_settings(
                root, session.project.profile.type_id
            )
            self._send("status", message="Updating source cards…")
            try:
                write_source_card_policy(root, policy)
                for backend, values in models.items():
                    write_source_card_generation_settings(
                        root, backend, values
                    )
                session.refresh_source_cards()
            except Exception as error:
                atomic_write_text(path, original)
                # If a failed restoration closed the model session, the
                # error must remain explicit and the project must reopen.
                if not getattr(session, "_closed", False):
                    try:
                        session.refresh_source_cards()
                    except Exception as recovery:
                        error.add_note(
                            f"Source-card recovery failed: {recovery!r}"
                        )
                raise
            effective = self._source_card_settings(
                root, session.project.profile.type_id
            )
            self.project_trace.emit(
                "gui.source_cards.settings.saved", component="gui_engine",
                data={"requested": request, "before": before,
                      "effective": effective},
            )
            self._send(
                "source_cards_applied",
                source_cards=effective,
                source_card_summary=self._card_summary(session),
            )
        except Exception as error:
            self._report_error(
                "gui.source_cards.settings.failed", error,
                f"Could not update source cards: {error}",
            )

    def regenerate_source_cards(self) -> None:
        """Force regeneration using the saved project model and policy.

        Notes
        -----
        Existing source files and normal retrieval indexes are untouched.
        The model refresh guard restores the answering conversation.

        """

        try:
            if self.session is None or getattr(self.session, "_closed", False):
                raise RuntimeError("Open a project before regenerating.")
            current = self._preflight_source_project(
                self.session.project.root, "Could not regenerate source cards",
            )
            if current is None:
                return
            self._send("status", message="Regenerating source cards…")
            self.session.regenerate_source_cards()
            self._send(
                "source_cards_regenerated",
                source_card_summary=self._card_summary(self.session),
            )
        except Exception as error:
            self._report_error(
                "gui.source_cards.regenerate.failed", error,
                f"Could not regenerate source cards: {error}",
            )

    def apply_indexing_settings(self, settings: object) -> None:
        """Save the open project's indexing settings and rebuild its index.

        The index records these settings, so reopening the project with new
        values rebuilds it. On failure, restore a changed profile atomically
        and reopen the previous conversation if the session was replaced.

        Parameters
        ----------
        settings: object
            Changed values among ``extensions``, ``max_file_bytes``,
            ``target_tokens``, ``max_tokens``, ``overlap_tokens`` and
            ``ocr_mode``.

        Notes
        -----
        ``configure_project`` can fail after publishing ``profile.ini``.
        Recovery therefore compares the saved profile to the current file,
        not only whether configuration returned successfully. Index files
        are revalidated by reopening; they are not rolled back atomically.

        """

        root = None
        profile_text = None
        conversation_id = None
        reopen_started = False
        try:
            if self.session is None:
                raise RuntimeError("Open a project before changing indexing.")
            current = self._preflight_source_project(
                self.session.project.root, "Could not apply indexing settings",
            )
            if current is None:
                return
            if (
                not isinstance(settings, dict)
                or not settings
                or not set(settings) <= _INDEXING_SETTINGS
            ):
                raise ValueError("Invalid indexing settings.")
            root = current.root
            profile_text = (root / PROFILE_FILE).read_text(encoding="utf-8")
            conversation_id = self.active_conversation.conversation_id
            self._send("status", message="Rebuilding the index…")
            # Validation precedes the core's atomic profile replacement.
            project = configure_project(
                root, settings, trace=self.project_trace
            )
            reopen_started = True
            self.close()
            self._reopen_project_conversation(project, conversation_id)
            self._send(
                "indexing_applied",
                profile=asdict(self.session.project.profile),
            )
        except Exception as error:
            recovery_error = None
            if root is not None and profile_text is not None:
                try:
                    path = root / PROFILE_FILE
                    # A post-write trace failure also needs a rollback.
                    if path.read_text(encoding="utf-8") != profile_text:
                        atomic_write_text(path, profile_text)
                    if reopen_started:
                        self.close()
                        self._reopen_project_conversation(
                            open_project(root), conversation_id
                        )
                except Exception as failure:
                    recovery_error = failure
            message = f"Could not apply indexing settings: {error}"
            if recovery_error is not None:
                try:
                    self.close()
                except Exception as close_error:
                    recovery_error = RuntimeError(
                        f"{recovery_error}; closing failed: {close_error}"
                    )
                    advice = "Restart KíLín, inspect profile.ini and reopen."
                else:
                    advice = "Inspect profile.ini and reopen the project."
                self._send(
                    "backend_failed",
                    message=(
                        "Could not complete indexing recovery. "
                        + advice
                    ),
                )
                message += f"; recovery failed: {recovery_error}. {advice}"
            self._report_error(
                "gui.indexing.change.failed",
                error,
                message,
            )

    def _switch_with_store_rollback(
        self,
        conversation: ConversationInfo,
    ) -> None:
        """Switch the active conversation or restore store selection.

        Parameters
        ----------
        conversation: ConversationInfo
            Target already selected or created by ConversationStore.

        Notes
        -----
        The store may change its active ID before the engine can acquire the
        target file. A rejected acquisition leaves the live session unchanged;
        restore the previous store selection in that case. If the session
        already switched, retain its new selection instead.

        """

        previous = self.active_conversation
        try:
            self._switch_conversation(conversation)
        except BaseException:
            if (
                previous is not None
                and self.active_conversation is previous
                and self.conversation_store is not None
            ):
                self.conversation_store.select(previous.conversation_id)
            raise

    def _switch_conversation(
        self,
        conversation: ConversationInfo,
        *,
        close_current_trace: bool = True,
    ) -> None:
        """Move the live session and trace to one conversation file.

        Parameters
        ----------
        conversation: ConversationInfo
            Registered conversation metadata for the state to activate or
            trace.
        close_current_trace: bool, optional
            Whether to append a closing event to the old trace after a
            successful switch. Deletion passes False after it already closed
            and detached its archived trace. Defaults to True.

        Raises
        ------
        RuntimeError
            If a loaded session or conversation store is unavailable.

        Notes
        -----
        Acquires the target trace before releasing the previous one. If the
        target is already owned or invalid, the old logger is retained. The
        loaded model/history reconfiguration is not a multi-step transaction.

        """

        _require_project(self.session, self.conversation_store)
        previous_trace = self.conversation_trace
        previous = self.active_conversation
        try:
            # Acquiring the target first leaves the active writer untouched
            # if the conversation is locked by another KíLín process.
            self._start_conversation_trace(
                self.session.project.root, conversation
            )
            turns = self.session.switch_conversation(
                self.conversation_store.state_path(conversation),
                trace=self.conversation_trace,
            )
        except BaseException:
            if self.conversation_trace is not previous_trace:
                if isinstance(self.conversation_trace, TraceLogger):
                    self.conversation_trace.close(emit_event=False)
                self.conversation_trace = previous_trace
            raise
        if (
            close_current_trace
            and previous_trace is not self.conversation_trace
        ):
            previous_trace.close()
        self.active_conversation = conversation
        self._use_project_answer_settings()
        self.project_trace.emit(
            "gui.conversation.selected", component="gui_engine",
            data={
                **self._conversation_trace_record(conversation),
                "previous_conversation_id": (
                    previous.conversation_id if previous is not None else None
                ),
            },
        )
        if not turns:
            # A new chat gets its own fresh suggested questions.
            self._send_question_suggestions(self.session.project)
        self._send_conversations(
            "conversation_opened",
            turns=_turn_payloads(turns),
            retrieval_count=(
                turns[-1].parameters.get(
                    "retrieval_count",
                    self.session.project.profile.retrieval_count,
                )
                if turns
                else self.session.project.profile.retrieval_count
            ),
            **_answer_settings_payload(self.session.project.profile),
            usage=self._usage_totals(),
        )

    def _conversation_list(self) -> list[dict[str, object]]:
        """Describe the conversations of the project for the page.

        Returns
        -------
        list[dict[str, object]]
            What the store knows of each, and whether it is still ``empty``.

        """

        return [
            {
                **asdict(item),
                "empty": self.conversation_store.is_empty(
                    item.conversation_id
                ),
            }
            for item in self.conversation_store.conversations()
        ]

    def _send_conversations(self, event: str, **data: object) -> None:
        """Send the catalog, active identity and project files together.

        Parameters
        ----------
        event: str
            Frontend event name stored under the event key.
        **data: object
            Additional fields merged into the emitted frontend event.

        Raises
        ------
        RuntimeError
            If no conversation store or active conversation is available.

        """

        if self.conversation_store is None or self.active_conversation is None:
            raise RuntimeError("Conversation store is not open.")
        # Creating, branching or deleting a chat adds or removes its file,
        # so the workspace tree is refreshed too.
        if self.session is not None:
            data.setdefault(
                "workspace_files", list_project_files(self.session.project)
            )
        self._send(
            event,
            active_conversation_id=(self.active_conversation.conversation_id),
            conversations=self._conversation_list(),
            **data,
        )

    def reset(self) -> None:
        """Create and activate a new empty conversation for the open project.

        Notes
        -----
        Recorded-experiment replay calls this operation directly; the
        desktop command loop uses create_conversation instead. Unlike
        create_conversation, this operation always creates a registered
        record and emits reset with archived=None. It does not call
        RAGSession.reset or archive/delete the previous conversation,
        which remains selectable.

        """

        try:
            if self.session is None or self.conversation_store is None:
                raise RuntimeError("Open a project first.")
            with self.project_trace.span(
                "gui.conversation.reset", component="gui_engine",
                data={"previous_conversation_id": (
                    self.active_conversation.conversation_id
                    if self.active_conversation is not None else None
                )},
            ):
                conversation = self.conversation_store.create()
                self.project_trace.emit(
                    "gui.conversation.reset.result", component="gui_engine",
                    data=self._conversation_trace_record(conversation),
                )
                self._switch_with_store_rollback(conversation)
                self._send("reset", archived=None)
        except Exception as error:
            self._report_error(
                "gui.conversation_reset.failed",
                error,
                str(error),
            )

    def close(self) -> None:
        """Release the loaded backend session.

        Notes
        -----
        Closes the loaded RAG session and active trace, then clears
        conversation references. Backend cleanup exceptions are not caught
        here.

        """

        self._source_organization_commands.clear()
        if self.session is not None:
            self.session.close()
            self.session = None
            self.project_trace.emit(
                "gui.project.closed", component="gui_engine",
                data={"conversation_id": (
                    self.active_conversation.conversation_id
                    if self.active_conversation is not None else None
                )},
            )
        self._close_traces()
        self.conversation_store = None
        self.active_conversation = None


def _model_size(model_id: str) -> float:
    """Parameter count in billions from a name such as "Qwen3-8B" (or 8).

    Parameters
    ----------
    model_id: str
        Model identifier from which to infer size.

    Returns
    -------
    float
        Parameter count in billions, defaulting to 8 for unknown names.

    """

    match = re.search(r"(\d+(?:\.\d+)?)B\b", model_id)
    return float(match.group(1)) if match else 8.0


def _setup_backend() -> str:
    """Resolve new-project setup from the saved backend preference.

    Returns
    -------
    str
        The selected backend, using platform policy only for ``auto``.

    Raises
    ------
    ValueError
        If an explicitly selected backend is unsupported on this platform.

    Notes
    -----
    The preference is read at the start of each setup operation. In
    particular, an explicit PyTorch choice must not become MLX merely
    because the automatic policy would select MLX.

    """

    return choose_backend(default_backend())


def _installed_replacements(
    missing: list[str], roles: dict[str, str], backend: str
) -> dict[str, str]:
    """Pick, for each missing model, the closest installed model.

    The replacement has the same role (language or embedding), suits the
    backend (MLX models have "mlx" in their name), and is closest in size.
    Missing models without such a replacement are left out.

    Parameters
    ----------
    missing: list[str]
        Identifiers of models that are not available locally.
    roles: dict[str, str]
        Model purposes associated with the missing identifiers.
    backend: str
        Backend that a replacement has to suit.

    Returns
    -------
    dict[str, str]
        Mapping from missing model IDs to installed alternatives.

    """

    presets = {choice.model_id: choice.role for choice in MODEL_CHOICES}
    chosen: dict[str, str] = {}
    for model_id in missing:
        role = presets.get(model_id) or (
            "embedding" if "embed" in model_id.lower() else "chat"
        )
        candidates = [
            candidate
            for candidate, candidate_role in roles.items()
            if candidate_role == role
            and ("mlx" in candidate.lower()) == (backend == BACKEND_MLX)
        ]
        if candidates:
            size = _model_size(model_id)
            chosen[model_id] = min(
                candidates,
                key=lambda candidate: (
                    abs(math.log(_model_size(candidate) / size)),
                    candidate,
                ),
            )
    return chosen


def _preference_payload() -> dict[str, object]:
    """App-wide preferences for the page, by backend.

    Returns
    -------
    dict[str, object]
        Default GUI preferences organized by backend.

    """

    backends = (BACKEND_MLX, BACKEND_TORCH)
    return {
        "effort_levels": {b: default_effort_levels(b) for b in backends},
        "router_models": {b: default_router_model(b) for b in backends},
        "embedding_models": {b: default_embedding_model(b) for b in backends},
        "search_depth": default_search_depth(),
        "query_format": default_query_format(),
        "appearance": default_appearance(),
    }


def _turn_payloads(turns: list[ConversationTurn]) -> list[dict]:
    """Serialize each turn, including its core-owned answer timeline.

    Parameters
    ----------
    turns: list[ConversationTurn]
        Turns of the open conversation.

    Returns
    -------
    list[dict]
        Conversation turns for the page. Each includes ``timeline``
        from its authoritative conversation record, or None when absent.
        Each evidence record also has a derived display location, and the
        turn the ``seed`` to show. Both are GUI payload fields, not part of
        saved checkpoints.

    Notes
    -----
    ``seed`` is text, or None if it had no effect: no call was sampled, and
    no tool chose something at random. Another seed would then give the same
    answer.

    """

    payloads = []
    for turn in turns:
        payload = asdict(turn)
        payload["seed"] = (
            _seed_text(turn.parameters.get("seed"))
            if turn.parameters.get("sampled_calls")
            or turn.parameters.get("random_choices") else None
        )
        for evidence, data in zip(turn.evidence, payload["evidence"]):
            data["location"] = _source_location(evidence)
        payloads.append(payload)
    return payloads


def _require_project(*parts: object) -> None:
    """Refuse a command that needs an open project.

    Parameters
    ----------
    *parts: object
        What the command uses of the engine: its session, its store of
        conversations or the active conversation. They are None as long as no
        project is open.

    Raises
    ------
    RuntimeError
        If one of them is None.

    """

    if any(part is None for part in parts):
        raise RuntimeError("Open a project first.")


def _path_list(value: object, kind: str = "files or folders") -> list[str]:
    """Return a non-empty list of path strings, or raise ValueError.

    Parameters
    ----------
    value: object
        Value to validate or convert.
    kind: str, optional
        What the user has to choose, for the message. Defaults to ``"files or
        folders"``.

    Returns
    -------
    list[str]
        Nonempty list of file path strings.

    Raises
    ------
    ValueError
        If the input is not a nonempty list of path strings.

    """

    if (
        not isinstance(value, list)
        or not value
        or not all(isinstance(item, str) and item.strip() for item in value)
    ):
        raise ValueError(f"Choose {kind}.")
    return value


def _chat_reply(request: dict[str, object]) -> dict[str, object]:
    """Start the reply to a request about one conversation.

    Parameters
    ----------
    request: dict[str, object]
        Request of the page.

    Returns
    -------
    dict[str, object]
        ``project``, ``conversation_id`` and ``request_id`` of the request, by
        which the page finds out whether it still waits for this reply.

    """

    return {
        key: request.get(key)
        for key in ("project", "conversation_id", "request_id")
    }


def _check_decisions(decisions: object) -> None:
    """Refuse choices for changed sources that the core could not read.

    Parameters
    ----------
    decisions: object
        See ``ChatEngine.sync_sources``. The core checks the paths and the
        actions themselves.

    Raises
    ------
    ValueError
        If there are choices, but not as a mapping of texts to texts.

    """

    if decisions is not None and not (
        isinstance(decisions, dict)
        and all(
            isinstance(path, str) and isinstance(action, str)
            for path, action in decisions.items()
        )
    ):
        raise ValueError("Source decisions must map paths to actions.")


_LEVEL_KEYS = ("light", "instant", "lagom", "thorough", "deep")


def _only_remembers(turn: ConversationTurn) -> bool:
    """Tell whether a turn only asks to remember something.

    Parameters
    ----------
    turn: ConversationTurn
        Turn of the open conversation.

    Returns
    -------
    bool
        True if KíLín has confirmed it instead of answering a question.

    """

    return turn.parameters.get("intent") == REMEMBERING.intent_id


def _chat_title(reply: str, question: str) -> str:
    """Make the title of a chat from what the model wrote.

    Parameters
    ----------
    reply: str
        Reply of the model to the prompt for a title.
    question: str
        First question of the chat. It gives the title if the reply is empty,
        a sentence, or about the user.

    Returns
    -------
    str
        At most six words and 80 characters. Empty if there are none.

    """

    lines = reply.splitlines()
    title = _WORDS.TITLE_LABEL.sub("", lines[0] if lines else "")
    title = re.sub(r"^\[[0-9, ]+\]\s*", "", title)
    title = _named_topic(
        " ".join(title.strip().strip("\"'").split()), _WORDS.HELP_ME
    )
    if (
        not title
        # A sentence would be cut in the middle.
        or len(title.split()) > 6
        or _WORDS.ABOUT_ME.search(title)
    ):
        title = " ".join(question.strip().rstrip("?.!").split())
        for request in (_WORDS.HELP_ME, _WORDS.WHAT_IS):
            title = _named_topic(title, request)
    return " ".join(title.split()[:6])[:80]


def _named_topic(title: str, request: re.Pattern[str]) -> str:
    """Name the topic of a request instead of the request.

    Parameters
    ----------
    title: str
        Title, or a question that becomes one.
    request: re.Pattern[str]
        Request with its ``topic``, for example "Help me understand ...".

    Returns
    -------
    str
        "Understanding ..." with the topic, or the text itself if it is no
        such request.

    """

    found = request.search(title)
    return title if found is None else _WORDS.UNDERSTANDING.format(
        topic=found["topic"]
    )


def _answer_excerpt(answer: str, limit: int) -> str:
    """Return answer text without thinking or citation markers.

    Parameters
    ----------
    answer: str
        Answer text to inspect.
    limit: int
        Maximum number of characters.

    Returns
    -------
    str
        The first characters of what the user reads.

    """

    text = re.sub(r"<think>.*?</think>", "", str(answer), flags=re.S)
    text = re.sub(r"\s*\[[0-9, ]+\]", "", text)
    return text.strip()[:limit]


def _router_models_by_backend(root: Path | None) -> dict[str, str]:
    """Return a project's router model (or the preferences) by backend.

    Parameters
    ----------
    root: Path | None
        Project folder. None for the preferences.

    Returns
    -------
    dict[str, str]
        Model ID for each backend.

    """

    if root is None:
        return _preference_payload()["router_models"]
    return {
        backend: read_router_model(root, backend)
        for backend in (BACKEND_MLX, BACKEND_TORCH)
    }


def _effort_levels_by_backend(
    root: Path | None
) -> dict[str, list[dict[str, object]]]:
    """Return a project's effort levels (or the preferences) by backend.

    Parameters
    ----------
    root: Path | None
        Project folder. None for the preferences.

    Returns
    -------
    dict[str, list[dict[str, object]]]
        Five levels, each with ``name`` and ``model``, for each backend.

    """

    if root is None:
        return _preference_payload()["effort_levels"]
    return {
        backend: read_effort_levels(root, backend)
        for backend in (BACKEND_MLX, BACKEND_TORCH)
    }


def _creation_overrides(
    defaults: dict[str, object], requested: dict[str, object]
) -> dict[str, object]:
    """Return the sparse differences from displayed creation defaults.

    Parameters
    ----------
    defaults: dict[str, object]
        JSON-compatible settings sent to the new-project screen.
    requested: dict[str, object]
        Full settings snapshot supplied by the frontend.

    Returns
    -------
    dict[str, object]
        Changed or additional fields, preserving nested mapping structure.
        Lists are atomic settings (for example the five effort levels).

    Notes
    -----
    A value equal to the displayed default is inherited. An API caller
    supplying an explicit mapping does not use this comparison.

    """

    changes = {}
    for key, value in requested.items():
        previous = defaults.get(key)
        if isinstance(value, dict) and isinstance(previous, dict):
            nested = _creation_overrides(previous, value)
            if nested:
                changes[key] = nested
        elif key not in defaults or value != previous:
            changes[key] = value
    return changes


def _effort_indexes(effort: object) -> tuple[int, int] | None:
    """Read the effort level and search-depth step chosen for one answer.

    Parameters
    ----------
    effort: object
        None, the name of a level, or a mapping with ``model`` and
        ``search_depth``, also as JSON text.

    Returns
    -------
    tuple[int, int] | None
        Zero-based effort and search-depth positions, or None.

    Raises
    ------
    ValueError
        If the supplied effort selection is invalid or out of range.

    """

    if effort is None:
        return None
    if isinstance(effort, str):
        if effort in _LEVEL_KEYS:
            index = _LEVEL_KEYS.index(effort)
            return index, index
        try:
            effort = json.loads(effort)
        except ValueError:
            effort = None
    if isinstance(effort, dict):
        # "retrieval" is the name earlier pages used for search depth.
        depth = effort.get("search_depth", effort.get("retrieval"))
        indexes = (effort.get("model"), depth)
        if all(
            type(index) is int and 0 <= index < LEVEL_COUNT
            for index in indexes
        ):
            return indexes
    raise ValueError("Choose an effort level and a search depth.")


def _workspace_path(sources: list[str], sandbox: Path, chosen: str) -> Path:
    """Suggest a preview location without reserving or reusing a workspace.

    Parameters
    ----------
    sources: list[str]
        Original source-path strings supplied by the frontend.
    sandbox: pathlib.Path
        Parent directory for default managed workspaces; it is not an execution
        sandbox.
    chosen: str
        Explicit workspace path string, or an empty string to derive one
        from the first source or use ``new-project`` for an empty project.

    Returns
    -------
    pathlib.Path
        Resolved explicit destination, or a deterministic default name
        beneath sandbox.

    Notes
    -----
    Deriving a default uses the core naming helper, including for empty
    projects. Creation may select a numbered sibling. Preview does not
    reserve a path.

    """

    if chosen.strip():
        return Path(chosen).expanduser().resolve()
    return default_workspace_path(sources, sandbox)


def main() -> None:
    """Read one JSON command per line and emit one JSON event per line.

    Notes
    -----
    Reads one JSON object per input line and dispatches known actions
    sequentially. Unknown actions and ordinary exceptions are emitted as error
    events. Standard output is reserved for JSON; backend stdout/stderr are
    redirected into trace events. The engine is closed when input ends or the
    loop exits.

    """

    protocol_output = sys.stdout
    protocol_lock = Lock()

    def emit(data: dict[str, object]) -> None:
        """Write one frontend event as a flushed JSON line.

        Parameters
        ----------
        data: dict[str, object]
            Event dictionary serialized to the original protocol output stream.

        Notes
        -----
        This closure bypasses redirected diagnostic stdout so protocol framing
        is preserved. JSON conversion uses string fallback for unsupported
        objects.

        """

        with protocol_lock:
            protocol_output.write(json.dumps(data, default=str) + "\n")
            protocol_output.flush()

    from kilin.plugins._lifecycle import _ensure_runtime

    # A standalone protocol process is also a runtime, even before its
    # first command. A desktop parent already holds its own independent
    # lease so replacing this child cannot change the active installation.
    try:
        _ensure_runtime()
    except (OSError, RuntimeError, ValueError) as error:
        emit({"event": "error", "message": str(error)})
        return

    sandbox = default_workspace_directory()
    # A reader thread passes stdin lines on through this queue (None ends
    # input), so Stop reaches a busy answer at once. One iterator over the
    # queue lets a tool plan waiting for the user's choice read the next
    # command from the same stream.
    commands: Queue[str | None] = Queue()

    def queued_lines() -> Iterator[str]:
        """Yield queued input lines until input ends.

        Yields
        ------
        str
            One raw command line.

        """

        while (line := commands.get()) is not None:
            yield line

    lines = queued_lines()

    def read_command() -> dict[str, object] | None:
        """Return the next JSON command, or None when input ended.

        Returns
        -------
        dict[str, object] | None
            The decoded command. None if there is no further one.

        """

        for line in lines:
            try:
                command = json.loads(line)
            except ValueError:
                emit({"event": "error", "message": "Unreadable command."})
                continue
            if isinstance(command, dict):
                return command
        return None

    engine = ChatEngine(
        sandbox, emit, trace_enabled=True, read_command=read_command
    )

    def read_input() -> None:
        """Queue stdin lines; apply Stop at once, even during an answer.

        Notes
        -----
        ``cancel_answer`` is also queued: a wait for a plan choice ends on
        it, and the main loop ignores it.

        """

        for line in sys.stdin:
            try:
                command = json.loads(line)
            except ValueError:
                command = None
            if (
                isinstance(command, dict)
                and command.get("action") == "cancel_answer"
            ):
                engine.cancel_answer()
            commands.put(line)
        commands.put(None)

    Thread(target=read_input, name="kilin-input", daemon=True).start()
    standard_output = TraceTextStream(
        lambda: engine.active_trace,
        stream_name="backend.stdout",
    )
    standard_error = TraceTextStream(
        lambda: engine.active_trace,
        stream_name="backend.stderr",
    )
    try:
        for line in lines:
            try:
                command = json.loads(line)
                if not isinstance(command, dict):
                    raise ValueError("A GUI command must be an object.")
                with (
                    redirect_stdout(standard_output),
                    redirect_stderr(standard_error),
                ):
                    action = command.get("action")
                    if action == "cancel_answer":
                        # Applied by the input thread when it arrived.
                        pass
                    elif action == "open":
                        engine.open_project(
                            command["sources"],
                            command["type_id"],
                            command["workspace"],
                            command.get("selected_files"),
                            command.get("settings"),
                        )
                    elif action == "settings":
                        engine.settings(
                            command["type_id"], command["workspace"]
                        )
                    elif action == "model_generation_settings":
                        engine.model_generation_settings(
                            command.get("request")
                        )
                    elif action == "apply_models":
                        engine.apply_model_settings(command["settings"])
                    elif action == "download_model":
                        engine.download(command["model_id"])
                    elif action == "readiness":
                        engine.readiness()
                    elif action == "install_required_models":
                        engine.install_required_models()
                    elif action == "use_installed_models":
                        engine.use_installed_models()
                    elif action == "saved_projects":
                        engine.list_saved_projects(command["workspace"])
                    elif action == "resume":
                        engine.resume_project(
                            command["project"], command.get("conversation_id")
                        )
                    elif action == "close":
                        engine.close()
                    elif action == "preview":
                        engine.preview(
                            command["sources"],
                            command["extensions"],
                            command["max_file_bytes"],
                            command.get("workspace", ""),
                        )
                    elif action == "ask":
                        engine.ask(
                            command["question"],
                            command.get("retrieval_count"),
                            command.get("generation_settings"),
                            command.get("effort"),
                        )
                    elif action == "regenerate":
                        engine.regenerate(
                            command["turn_uuid"],
                            command.get("retrieval_count"),
                            command.get("generation_settings"),
                            command.get("effort"),
                        )
                    elif action == "regeneration":
                        engine.regeneration(command.get("request"))
                    elif action == "outline":
                        engine.outline(command.get("request"))
                    elif action == "new_conversation":
                        engine.create_conversation()
                    elif action == "branch_conversation":
                        engine.create_conversation(
                            branch=True, turn_count=command.get("turn_count")
                        )
                    elif action == "select_conversation":
                        engine.select_conversation(command["conversation_id"])
                    elif action == "rename_conversation":
                        engine.rename_conversation(
                            command["conversation_id"],
                            command["name"],
                        )
                    elif action == "delete_conversation":
                        engine.delete_conversation(command["conversation_id"])
                    elif action == "check_sources":
                        engine.check_sources(command["sources"])
                    elif action == "add_project_sources":
                        engine.add_project_sources(
                            command["sources"], command.get("decisions"),
                            command.get("selected_files"),
                        )
                    elif action == "remove_project_sources":
                        engine.remove_project_sources(command["paths"])
                    elif action == "sync_sources":
                        engine.sync_sources(command.get("decisions"))
                    elif action == "edit_folder":
                        arguments = dict(command)
                        del arguments["action"]
                        engine.edit_folder(
                            str(arguments.pop("folder", "")),
                            str(arguments.pop("operation", "")),
                            **arguments,
                        )
                    elif action == "rename_project":
                        engine.rename_project(command["name"])
                    elif action == "delete_project":
                        engine.delete_project(command["project"])
                    elif action == "apply_indexing":
                        engine.apply_indexing_settings(command["settings"])
                    elif action == "save_source_cards":
                        engine.save_source_card_settings(
                            command.get("settings")
                        )
                    elif action == "regenerate_source_cards":
                        engine.regenerate_source_cards()
                    elif action == "save_answer_settings":
                        engine.save_answer_settings(
                            command.get("settings"),
                            command.get("request_id"),
                            command.get("project"),
                        )
                    elif action == "settings_info":
                        engine.settings_info()
                    elif action == "source_organization":
                        engine.source_organization(command.get("request"))
                    elif action == "project_behavior":
                        engine.behavior_settings()
                    elif action == "save_project_behavior":
                        engine.save_behavior_settings(
                            command.get("project"),
                            command.get("scope"),
                            command.get("intent_id"),
                            command.get("values"),
                            command.get("revision"),
                            command.get("request_id"),
                        )
                    elif action == "conversation_feedback":
                        engine.conversation_feedback(command.get("project"))
                    elif action == "save_message_feedback":
                        engine.save_message_feedback(command.get("request"))
                    elif action == "change_remembered":
                        engine.change_remembered(command.get("request"))
                    elif action == "memory_messages":
                        engine.memory_messages(
                            command.get("project"), command.get("offset", 0)
                        )
                    elif action == "memory_summaries":
                        engine.memory_summaries(
                            command.get("project"), command.get("request")
                        )
                    elif action == "set_memory_exclusion":
                        engine.set_memory_exclusion(command.get("request"))
                    elif action == "memory_status":
                        engine.memory_status(command.get("project"))
                    elif action == "sync_memory_index":
                        engine.sync_memory_index(command.get("project"))
                    elif action == "plugin_management":
                        engine.plugin_management(command.get("request"))
                    elif action == "versions":
                        engine.versions(command.get("request_id"))
                    elif action == "tool_settings":
                        engine.tool_settings()
                    elif action == "save_tool_settings":
                        engine.save_tool_settings(
                            command["tool"], command.get("settings")
                        )
                    elif action == "plan_choice":
                        # Only meaningful while a plan waits; ignore late
                        # clicks after the answer finished.
                        pass
                    else:
                        emit({"event": "error", "message": "Unknown command."})
                standard_output.flush()
                standard_error.flush()
            except Exception as error:
                engine.active_trace.exception(
                    "gui.command.failed",
                    error,
                    component="gui_engine",
                )
                emit(
                    {
                        "event": "error",
                        "message": f"The background task failed: {error}",
                    }
                )
    finally:
        standard_output.flush()
        standard_error.flush()
        engine.close()


if __name__ == "__main__":
    main()
