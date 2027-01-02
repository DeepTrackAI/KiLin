"""Define what KíLín gives a tool and what the tool returns.

A tool performs one explicit operation for an intent, such as listing every
mention of a term. An intent in a project type names its tool and settings
(``"tool": {"name": "scan_and_list", ...}``); the router selects the
intent, and KíLín runs the tool instead of retrieval and the answering
model. A tool receives the question as a ``ToolRequest`` and KíLín's
services as a ``ToolContext``, and returns a ``ToolResult``: the answer,
the evidence it cites, and a summary saved with the turn.

Tools never import ``kilin.rag``. Everything they may use (indexed
chunks, ranking, the router and answering models, progress, confirmation,
tracing) arrives through the context, so a tool can be tested with plain
functions in place of models. The context does not check what a tool does
with these services; a tool is trusted code registered in
``kilin.tools._registry``.

The settings checks raise ``ValueError`` with the intent location and the
field name, so a mistake in a project type file points at its line of
configuration. They check types and ranges only; each tool decides which
settings it has.

Key Features
------------

- **Request**

    The question and the user's own words to take terms from, with the
    earlier turns the question points back to.

- **Context**

    KíLín's services as plain callables, among them the ranking of all
    passages and, where the host offers it, a bounded retrieval.

- **Scoped sources**

    Bind an immutable source view to original passages, ranking, cards,
    verified raw bytes, and bounded retrieval services.

- **Result**

    Answer, evidence fields, and a JSON-compatible summary.

- **Settings checks**

    Configuration errors that name the field, so typos are not silently
    ignored.

Module Structure
----------------

- ``PLUGIN_API_VERSION`` and ``ToolName``

    Independent API generation and extensible tool identifier type.

- ``Tool`` and ``ToolUse``

    A registration descriptor and an intent's validated settings.

- ``EarlierTurn``

    An earlier turn the question points back to.

- ``ToolRequest``

    What the user asked.

- ``ToolContext`` and ``ToolTrace``

    KíLín's services and the tool-facing trace interface.

- ``ToolSourceServices`` and ``require_source_services``

    View-bound source access without unscoped fallback.

- ``ToolResult``

    What a tool returns.

- ``ToolRouting``

    Routing a tool adds for one project, from the project's own files.

- ``reject_unknown``

    Reject settings a tool does not have.

- ``check_bool``

    Return a true/false setting, or its default.

- ``check_int``

    Return a whole-number setting within a range, or its default.

- ``check_choice``

    Return a setting that must be one of fixed values, or its default.

- ``check_source_ids``

    Return a list of distinct role or relation identifiers, or its default.

Examples
--------
>>> from kilin.tools import ToolRequest, check_int
>>> question = "list every mention of MRI"
>>> request = ToolRequest(question, question)
>>> check_int("code.intents.x.tool", {"max_calls": 5}, "max_calls", 10, 1, 50)
5

"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path
from random import Random
from typing import TYPE_CHECKING, Final, Protocol, TypeAlias

from kilin._instructions import InstructionContext
from kilin.source_organization import SourceOrganization, _identifier
from kilin.source_views import (
    SourceFileState, SourcePolicy, SourceScope, SourceView,
    validate_source_policy,
)
from kilin.tools._defaults import load_tool_defaults
from kilin.tools._model_calls import (
    ModelCallSettings,
    load_model_call_settings,
)
from kilin.workspace_resources import WorkspaceResource

if TYPE_CHECKING:
    from kilin._document_resolution import DocumentResolution
    from kilin.chunking import Chunk
    from kilin.sources import SourceFile
    from kilin.sources._extraction import PdfPageExtraction
    from kilin.retrievals import CodeGraph, HybridResult
    from kilin.retrievals.requests import RetrievalRequest, RetrievalResult
    from kilin.tools._shared.planning import ToolPlan
    from kilin.question_suggestions import Suggestion

__all__ = [
    "PLUGIN_API_VERSION",
    "Tool",
    "ToolName",
    "ToolUse",
    "EarlierTurn",
    "ToolContext",
    "ToolSourceServices",
    "require_source_services",
    "check_source_ids",
    "ToolRequest",
    "ToolTrace",
    "ToolResult",
    "ToolRouting",
    "check_bool",
    "check_choice",
    "check_int",
    "reject_unknown",
]


# The API generation does not track the KíLín distribution version.
PLUGIN_API_VERSION: Final[int] = 1
ToolName: TypeAlias = str


@dataclass(frozen=True, slots=True)
class EarlierTurn:
    """An earlier turn the question points back to.

    Attributes
    ----------
    number: int
        One-based turn number in the chat.
    question: str
        The question asked in that turn.
    paths: tuple[pathlib.Path, ...], optional
        Paths of the evidence that turn used, one per evidence passage.
        Defaults to ``()``.
    texts: tuple[str, ...], optional
        The evidence passages' texts, in the same order. Defaults to
        ``()``.
    lines: tuple[int, ...], optional
        The evidence passages' first lines, in the same order. Defaults to
        ``()``.
    linked: bool, optional
        True when the router related the question to this turn (or to a
        turn related to it); False for the last turn, and the last one that
        is based on documents, added only because "that paper" usually means
        the paper just discussed. Defaults to ``True``.
    answer: str, optional
        The answer given in that turn. Defaults to ``""``.
    pages: tuple[int | None, ...], optional
        Physical PDF pages of the saved passages, in the same order.
    cells: tuple[int | None, ...], optional
        Notebook cells of the saved passages, in the same order.
    end_lines: tuple[int, ...], optional
        Inclusive last lines of the saved passages, in the same order.
    kinds, sections, symbols: tuple[str | None, ...], optional
        Recorded source-unit metadata for each saved passage, in the same
        order. Empty tuples mean that the metadata was not supplied.
    pdf_extractions: tuple[PdfPageExtraction | None, ...], optional
        Original PDF page extraction metadata for the saved passages.
        Defaults to an empty tuple when not supplied.
    source_resolution: Mapping[str, object] | None, optional
        The saved decision on which documents the turn used. It gives no
        access: the next operation checks every document in it again.
        Defaults to ``None``.
    citations: tuple[int, ...], optional
        The numbers by which ``answer`` cites the saved passages, in the same
        order. Defaults to an empty tuple when not supplied.

    """

    number: int
    question: str
    paths: tuple[Path, ...] = ()
    texts: tuple[str, ...] = ()
    lines: tuple[int, ...] = ()
    linked: bool = True
    answer: str = ""
    pages: tuple[int | None, ...] = ()
    cells: tuple[int | None, ...] = ()
    end_lines: tuple[int, ...] = ()
    kinds: tuple[str | None, ...] = ()
    sections: tuple[str | None, ...] = ()
    symbols: tuple[str | None, ...] = ()
    pdf_extractions: tuple[PdfPageExtraction | None, ...] = ()
    source_resolution: Mapping[str, object] | None = None
    citations: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class ToolRequest:
    """What the user asked.

    Attributes
    ----------
    question: str
        The question as typed.
    text: str
        The user's own words a tool may take values from: the question,
        followed by the questions of earlier turns it points back to.
    guidance: str | None, optional
        Answer guidance (such as a length target) and what the user asked
        KíLín to remember, for tools whose answer the model writes. It
        belongs next to the question, once. Defaults to ``None``.
    earlier: tuple[EarlierTurn, ...], optional
        The earlier turns the question points back to, newest first,
        including the turns those turns pointed back to ("turn this into a
        briefing" after "summarize that" after "walk me through Smith's
        paper"). Defaults to ``()``.
    wishes: str, optional
        Only the user's wishes about the answers, such as their language,
        for tools that explain what a document says instead of using
        ``guidance``. Defaults to ``""``.
    another_way: bool, optional
        True when the user has asked the same question again and wants it
        answered in another way. Defaults to ``False``.
    related: tuple[EarlierTurn, ...], optional
        The turns that the router relates to the question, newest first,
        also if nothing in its words points back to them ("Who paid for the
        study?"). They only tell which document the question can be about.
        Defaults to ``()``.

    """

    question: str
    text: str
    guidance: str | None = None
    earlier: tuple[EarlierTurn, ...] = ()
    wishes: str = ""
    another_way: bool = False
    related: tuple[EarlierTurn, ...] = ()


class ToolTrace(Protocol):
    """The subset of the conversation trace supported for tool authors.

    The host owns the trace lifetime, persistence, and turn correlation.
    A disabled trace supports the same operations without writing events.

    """

    @property
    def include_content(self) -> bool:
        """Whether the user's trace policy permits content in diagnostics.

        Returns
        -------
        bool
            True when tool diagnostics may include source or prompt text.

        """

        ...

    def emit(
        self,
        event_type: str,
        *,
        component: str,
        data: Mapping[str, object] | None = None,
        status: str = "completed",
        turn_id: str | None = None,
    ) -> None:
        """Record an event through the host's trace sink.

        Parameters
        ----------
        event_type: str
            Nonempty, conventionally dot-separated event name.
        component: str
            Nonempty subsystem identifier, normally ``"tool"``.
        data: Mapping[str, object] | None, optional
            JSON-compatible diagnostic fields. Defaults to ``None``.
        status: str, optional
            Event status. Defaults to ``"completed"``.
        turn_id: str | None, optional
            Active turn identifier, normally ``context.trace_turn_id``.

        """

        ...

    def span(
        self,
        event_type: str,
        *,
        component: str,
        data: Mapping[str, object] | None = None,
        turn_id: str | None = None,
    ) -> AbstractContextManager[str]:
        """Record the lifetime of an operation and propagate its failures.

        Parameters
        ----------
        event_type: str
            Nonempty operation name, conventionally dot-separated.
        component: str
            Nonempty subsystem identifier, normally ``"tool"``.
        data: Mapping[str, object] | None, optional
            JSON-compatible diagnostic fields. Defaults to ``None``.
        turn_id: str | None, optional
            Active turn identifier, normally ``context.trace_turn_id``.

        Returns
        -------
        contextlib.AbstractContextManager[str]
            Context manager yielding the span identifier.

        """

        ...


@dataclass(frozen=True, slots=True)
class ToolSourceServices:
    """Bind source operations to one immutable, host-resolved view.

    Attributes
    ----------
    view: SourceView
        Accepted semantic and physical generation and allowed members.
    chunks: tuple[Chunk, ...]
        Original indexed passages for the view's ranking purpose, in
        physical index order. Raw-only views expose no indexed passages.
    rank: Callable[[str], list[HybridResult]]
        Rank only authorized original passages before rank fusion.
    retrieve: Callable[[RetrievalRequest], RetrievalResult]
        Bounded retrieval; requests must use this view and its scope.
    card: Callable[[pathlib.Path], Mapping[str, str] | None]
        Read indexed metadata for an eligible independent anchor.
    read_bytes: Callable[[pathlib.Path], bytes]
        Return content-verified bytes of an evidence or lookup member.
    validate: Callable[[], None]
        Reject an operation whose semantic or physical state has changed.
        Call before publishing any derived output.
    read_pdf_text: Callable[[pathlib.Path], SourceFile | None] | None
        Optional host service returning indexed PDF text and page metadata
        after validating the authorized physical file and generation. None
        denotes native-only reading or a host without this capability.

    Notes
    -----
    The host provides the callbacks. This is a provenance contract for
    trusted tools, not a sandbox for arbitrary Python plugins.

    """

    view: SourceView
    chunks: tuple[Chunk, ...]
    rank: Callable[[str], list[HybridResult]]
    retrieve: Callable[[RetrievalRequest], RetrievalResult]
    card: Callable[[Path], Mapping[str, str] | None]
    read_bytes: Callable[[Path], bytes]
    validate: Callable[[], None]
    read_pdf_text: Callable[[Path], SourceFile | None] | None = None

    @property
    def files(self) -> tuple[SourceFileState, ...]:
        """Return the files of the view, including those without an index.

        Returns
        -------
        tuple[SourceFileState, ...]
            State of every evidence and lookup member, in inventory order.

        """

        names = {path.as_posix() for path in
                 (*self.view.evidence, *self.view.lookup)}
        return tuple(item for item in self.view.operation.inventory.files
                     if item.path.as_posix() in names)


@dataclass(frozen=True, slots=True)
class ToolContext:
    """KíLín's services, as a tool may use them.

    Attributes
    ----------
    project_root: pathlib.Path
        The project folder (``outputs/`` and ``templates/`` live here; see
        ``kilin.tools._shared.outputs`` and the report-summary tool).
    chunks: Sequence[Chunk]
        Every indexed chunk, in index order, for physical inventory tools.
        Scoped consumers use ``source_view`` instead.
    graph: CodeGraph
        The project's code graph (empty without code).
    rank: Callable[[str], list[HybridResult]]
        Ranks every chunk for a text with the fused search channels.
        This physical service is not appropriate for a scoped operation.
    retrieval_count: int
        The project's retrieval count, for "top results" decisions.
    unsearchable: Callable[[list[pathlib.Path]], list[pathlib.Path]]
        Given the indexed files, returns selected source files that have
        no indexed text (for coverage reports).
    source_files: Callable[[], dict[pathlib.Path, int]]
        Every selected source file (as in the source manifest) with its
        size in bytes. This is intentionally the full physical inventory.
        Required callback; returns an empty mapping without selected files.
    ask_router: Callable[[str, str, int], str]
        Asks the router model ``(system, prompt, max_new_tokens)`` with
        thinking off and greedy decoding; the conversation is untouched.
    ask_model: Callable[[str, str, int | None], str]
        Asks the selected answering model with inherited temperature and
        the tool-owned MODEL_CALLS thinking policy. Returns only the
        parsed-answer text; any thinking is captured by the coordinator
        for display, not returned to the tool. ``None`` inherits the
        session maximum. Explicit caps apply only when effective thinking
        is off, never exceeding that maximum.
        A thinking call that exhausts its allowance inside unfinished
        thinking is retried once without thinking, with the same request
        and user allowance. Other failures, or a failed retry, raise
        ``IncompleteModelResponse`` rather than returning empty data.
        Independent item loops can retain checked results and report gaps.
    write: Callable[[str, str, int | None], str]
        Inherits session thinking and temperature, independently of the
        internal MODEL_CALLS policy. Preserves thinking in the returned
        answer and streams the complete reply to the user; a tool using it
        returns ``streamed=True``. Completion is validated before the reply
        can become a successful tool result. A reply that repeats itself
        ends before the repetition, with a notice, and KíLín marks the
        result as partial. ``None`` inherits the user limit; a smaller cap
        applies only without thinking.
    model_id: str
        The answering model's ID, for plans and summaries.
    progress: Callable[..., None]
        Reports a step: ``progress(message, **details)``.
    done: Callable[..., None]
        Reports the result before the answer is shown:
        ``done(message, **details)``.
    confirm: Callable[[ToolPlan], str] | None
        Asks the user to confirm a plan and returns ``continue``,
        ``quick``, or ``cancel``; None runs every plan.
    trace: ToolTrace
        The conversation's trace; emit events with ``trace_turn_id``.
    trace_turn_id: str | None
        The turn the tool runs for.
    write_pdf: Callable[..., int] | None, optional
        ``write_pdf(markdown, path, label=...)`` attempts a one-page PDF
        and returns the actual page count. ``None`` when no renderer is
        available (for example notebooks without Qt). Defaults to ``None``.
    choose: Callable[[str, tuple[str, ...]], int | None] | None, optional
        ``choose(question, options)`` asks the user to pick one option and
        returns its index, or None when they cancel; None where nobody can
        be asked, such as in a notebook. A tool then says what the question
        has to name instead of guessing. Defaults to ``None``.
    retrieve: Callable[[RetrievalRequest], RetrievalResult] | None, optional
        Return bounded original evidence with source-first discovery and
        coverage reporting. None for contexts that provide ranking only.
        Tool-owned limits do not inherit answering-intent budgets.
    model_attempt_count: Callable[[], int] | None, optional
        Cumulative number of internal answering-model generation attempts,
        including incomplete attempts and bounded recovery, for this tool
        run. ``None`` when the context cannot expose attempt accounting.
        The count can be sampled around ``ask_model`` without an extra call.
    source_root: pathlib.Path | None, optional
        Saved project source directory. The selected-source reader rejects
        this path when it is outside the project workspace. Defaults to
        ``None`` when no source directory is supplied.
    card: Callable[[pathlib.Path], Mapping[str, str] | None] | None, optional
        ``card(path)`` returns the fields of the indexed source's valid
        card by name: its metadata (``title``, ``authors``, ``year``,
        ``venue``, ``identifiers``) and statements (such as ``abstract``,
        ``aim``, ``methods``, ``findings``, ``limitations``), as indexed;
        None when the source has no valid card. Reading a card calls no
        model. None for contexts without cards. Defaults to ``None``.
    ask_check: Callable[[str, str, int], str] | None, optional
        Asks the selected answering model a short check
        ``(system, prompt, max_new_tokens)`` with thinking off and greedy
        decoding, such as whether the passages found answer the question;
        the conversation is untouched. None for contexts without it, where
        tools fall back to ``ask_router``. Defaults to ``None``.
    ask_judge: Callable[[str, str, int], str] | None, optional
        Asks the larger one of the answering model and the router model in
        the same way. For a question that decides which files are searched,
        because a small model says yes too easily. None for contexts without
        it, where tools fall back to ``ask_check``. Defaults to ``None``.
    suggestions: Callable[[], Sequence[Suggestion]] | None, optional
        Returns the project's suggested questions, each with ``intent`` and
        ``question`` (``kilin.question_suggestions.Suggestion``), possibly
        several per intent, without those of the intent being answered;
        empty without sources. None for contexts without them. Defaults to
        ``None``.
    fixed_suggestions: tuple[str, ...], optional
        The project type's fixed example requests, for a project without
        sources, without those that a shortcut of the intent being answered
        recognizes. Defaults to ``()``.
    source_view: Callable | None, optional
        ``source_view(policy, scope)`` returns the ``ToolSourceServices``
        of one captured generation for this tool run. None when the host
        cannot provide them. A tool requiring them must fail explicitly,
        not fall back to ``rank`` or ``chunks``.
    validate_publication: Callable[[], None] | None, optional
        Revalidate the operation, including accepted source bytes on systems
        without reliable change timestamps, immediately before publishing a
        durable output. None denotes a host without this additional service.
    source_discovery: Callable | None, optional
        ``source_discovery(policy)`` returns the accepted view, the selected
        files, and the identifying card fields of each file, without binding
        passage services or ranking.
    record_source_resolution: Callable | None, optional
        ``record_source_resolution(resolution)`` records which documents
        the tool uses, with the captured source generation. The record
        never authorizes a later use of the evidence.
    instructions: InstructionContext, optional
        Request-local resolved project and intent prompts. Empty for hosts
        without behavioral configuration. Use ``instruct(system)`` for
        model calls that write text for the user; the model callbacks
        themselves do not inject behavioral instructions.
    rng: random.Random, optional
        The only source of a tool's random choices. KíLín starts it from the
        seed of the turn, so the same question with the same seed repeats
        them. For a library that takes a seed of its own, draw one:
        ``rng.getrandbits(32)``. Defaults to an unseeded generator, for a
        context made without a turn.

    """

    project_root: Path
    chunks: Sequence[Chunk]
    graph: CodeGraph
    rank: Callable[[str], list[HybridResult]]
    retrieval_count: int
    unsearchable: Callable[[list[Path]], list[Path]]
    source_files: Callable[[], dict[Path, int]]
    ask_router: Callable[[str, str, int], str]
    ask_model: Callable[[str, str, int | None], str]
    write: Callable[[str, str, int | None], str]
    model_id: str
    progress: Callable[..., None]
    done: Callable[..., None]
    confirm: Callable[[ToolPlan], str] | None
    trace: ToolTrace
    trace_turn_id: str | None
    write_pdf: Callable[..., int] | None = None
    choose: Callable[[str, tuple[str, ...]], int | None] | None = None
    retrieve: Callable[[RetrievalRequest], RetrievalResult] | None = None
    model_attempt_count: Callable[[], int] | None = None
    source_root: Path | None = None
    card: Callable[[Path], Mapping[str, str] | None] | None = None
    ask_check: Callable[[str, str, int], str] | None = None
    ask_judge: Callable[[str, str, int], str] | None = None
    suggestions: Callable[[], Sequence[Suggestion]] | None = None
    fixed_suggestions: tuple[str, ...] = ()
    source_view: (
        Callable[[SourcePolicy, SourceScope], ToolSourceServices] | None
    ) = None
    validate_publication: Callable[[], None] | None = None
    source_discovery: Callable[[
        SourcePolicy,
    ], tuple[SourceView, tuple[Path, ...],
             Mapping[Path, Mapping[str, str]]]] | None = None
    record_source_resolution: Callable[[DocumentResolution], None] | None = (
        None
    )
    instructions: InstructionContext = InstructionContext()
    rng: Random = field(default_factory=Random)

    def instruct(
        self, system: str, *, source_count: int | None = None,
        incomplete_coverage: bool = False,
    ) -> str:
        """Opt a model call that writes for the user into the instructions.

        Use it for answers, report sections, headlines and their repairs,
        source explanations and rewrites. Calls that find something keep
        their own system prompt: reading notes, per-document notes and
        checks, grammar and style findings, selection, classification and
        routing. Instructions about the answer change what a small model
        lists there, or how, and a parser reads those replies.

        Compose before any operation-owned prompt-size checks. Use the
        result as the system prompt of ``ask_model`` or ``write``.

        Parameters
        ----------
        system: str
            Nonempty operation-specific system prompt.
        source_count: int | None, optional
            Distinct physical sources actually citable in this call. None
            leaves conditional instructions off; zero means unavailable.
        incomplete_coverage: bool, optional
            Incomplete or unestablished original-document coverage.

        Returns
        -------
        str
            The composed system prompt, unchanged in a context without
            behavioral instructions.

        Raises
        ------
        ValueError
            If the operation-specific system prompt is empty.

        """

        if not isinstance(system, str) or not system.strip():
            raise ValueError("Tool system prompt must be nonempty.")
        facts = dict(source_count=source_count,
                     incomplete_coverage=incomplete_coverage)
        active = self.instructions.active(**facts)
        composed = self.instructions.compose(system, **facts)
        self.trace.emit(
            "tool.instructions.prepared",
            component="tool",
            data={
                "project": bool(self.instructions.project.strip()),
                "intent": bool(self.instructions.intent.strip()),
                "added_characters": len(composed) - len(system),
                "conditional_prompts": [name for name, _ in active],
                "conditional_source_count": source_count,
                "conditional_incomplete_coverage": incomplete_coverage,
            },
            turn_id=self.trace_turn_id,
        )
        return composed


def require_source_services(
    context: ToolContext, policy: SourcePolicy = SourcePolicy(),
    scope: SourceScope = SourceScope(),
) -> ToolSourceServices:
    """Request a scoped service, never an implicit physical fallback.

    Parameters
    ----------
    context: ToolContext
        Active tool host services.
    policy: SourcePolicy, optional
        Effective source policy, document discovery by default.
    scope: SourceScope, optional
        Explicit scope, project-wide by default.

    Returns
    -------
    ToolSourceServices
        Bound source services for this operation.

    Raises
    ------
    RuntimeError
        If the host does not supply the requested policy and scope.

    """

    if context.source_view is None:
        raise RuntimeError("Scoped access requires ToolContext.source_view.")
    result = context.source_view(policy, scope)
    if not isinstance(result, ToolSourceServices):
        raise RuntimeError("Host did not return scoped source services.")
    operation = result.view.operation
    if (operation.policy != policy or operation.scope.mode != scope.mode
            or tuple(p.as_posix() for p in operation.scope.paths)
            != tuple(p.as_posix() for p in scope.paths)):
        raise RuntimeError("Host returned a different policy or scope.")
    return result


@dataclass(frozen=True, slots=True)
class ToolResult:
    """What a tool returns.

    Attributes
    ----------
    answer: str
        Markdown answer; ``[n]`` cites evidence ``n``.
    evidence: tuple[dict[str, object], ...]
        Evidence fields (``citation``, ``path``, ``start_line``,
        ``end_line``, ``symbol``, ``text``, ``cell``), numbered from one.
        Include optional ``page``, ``kind`` and ``section`` metadata when
        available. The optional source-owned ``pdf_extraction`` record
        describes how a physical PDF page supplied its text. The registry
        validates and encodes this record; other evidence values must be
        JSON-compatible apart from ``path``. ``text`` must retain the
        original source excerpt so that previews can verify its location.
    summary: dict[str, object]
        JSON-compatible facts saved with the turn under ``"tool"``.
        Partial operations set ``status="partial"`` and ``incomplete_items``;
        operations without usable results set ``status="incomplete"``.
        An unassessed item is never a negative finding.
    streamed: bool, optional
        True when the answer already reached the user through
        ``ToolContext.write``. Defaults to ``False``.

    """

    answer: str
    evidence: tuple[dict[str, object], ...]
    summary: dict[str, object]
    streamed: bool = False


@dataclass(frozen=True, slots=True)
class ToolRouting:
    """Routing a tool adds to its intent for one project.

    A tool whose use depends on the project's own files (the report
    templates under ``templates/<tool_name>/``) describes them for routing,
    so a new file is routed to without editing the project type.

    Attributes
    ----------
    cues: tuple[str, ...]
        Regular expressions (case-insensitive) added to the intent's cues.
    description: str
        Text added to the intent's description for the router, such as
        the templates the project has; ``""`` adds nothing.

    """

    cues: tuple[str, ...] = ()
    description: str = ""


@dataclass(frozen=True, slots=True)
class Tool:
    """Describe one tool for registration.

    Attributes
    ----------
    name: ToolName
        Name used in project types.
    summary: str
        What the tool does, for documentation and listings.
    parse_settings: Callable[[dict, str], object]
        Validates the tool's settings from a project type and returns a
        dataclass with JSON-compatible fields.
    run: Callable[[object, ToolRequest, ToolContext], ToolResult]
        Runs the tool with validated settings.
    follows_up: bool
        True when the tool works on an earlier answer, so a question
        routed to it always relates to an earlier turn. Automatic routing
        omits the tool's intents when no eligible earlier turn exists.
    follows_up_when: Callable[[str], bool] | None
        For a tool that works on an earlier answer only for some
        questions: True for those questions, which then relate to an
        earlier turn like ``follows_up`` when one exists. Conditional
        follow-ups remain available without earlier turns and are not
        ruled out for naming a file.
    second_opinion: bool
        True for a tool that lists, counts or quotes, because such a report
        does not answer a question. When the router chooses it, the larger
        of the router model and the answering model is asked whether an
        ordinary answer fits the message better. Wording rules of the
        project type need no second opinion.
    repetitive_replies: bool
        True for a tool that asks the model for replies which repeat
        themselves rightly, such as a label for each of many items. Its own
        requests (``ToolContext.ask_model``) are then not stopped when the
        reply looks like that of a model that is caught in a loop.
    routing: Callable[[object, Path, tuple[object, ...]], ToolRouting | None]
        Optional ``routing(settings, project_root, others)``: cues and a
        router description from the project's own files, added to the
        intent before routing (``with_project_routing``); ``others`` are
        the settings of the project type's other intents using the same
        tool, whose cases the routing can leave to them.
    workspace_resources: Callable | None
        Optional ``workspace_resources(settings)``: the packaged files, as
        a tuple of ``WorkspaceResource``, that a new project gets, such as
        report templates.
    source_policies: Callable[[object], tuple[SourcePolicy, ...]] | None
        Optional pure declaration of policies used by validated settings.
        The core validates their identifiers against the project type and
        the project's accepted vocabulary before running the tool.
    version: str
        Required independent implementation version (SemVer 2.0.0).
    api_version: int
        Required integer API generation implemented by the tool,
        validated against the supported generation during registration.

    Notes
    -----
    A registered tool also has a ``resource_root``, its package directory,
    and from the ``defaults.json`` there ``model_calls`` and
    ``internal_defaults``. The registry assigns them, not the author.

    """

    name: ToolName
    summary: str
    parse_settings: Callable[[dict, str], object]
    run: Callable[[object, ToolRequest, ToolContext], ToolResult]
    follows_up: bool = False
    follows_up_when: Callable[[str], bool] | None = None
    second_opinion: bool = False
    repetitive_replies: bool = False
    routing: (
        Callable[[object, Path, tuple[object, ...]], ToolRouting | None]
        | None
    ) = None
    workspace_resources: (
        Callable[[object], tuple[WorkspaceResource, ...]] | None
    ) = None
    source_policies: (
        Callable[[object], tuple[SourcePolicy, ...]] | None
    ) = None
    version: str = field(kw_only=True)
    api_version: int = field(kw_only=True)

    @property
    def resource_root(self) -> Path:
        """Return the package root assigned by the registry.

        Returns
        -------
        pathlib.Path
            Absolute directory containing this registered tool's resources.

        Raises
        ------
        RuntimeError
            If the descriptor has not been bound to an installed package.

        """

        raise RuntimeError(f"Tool {self.name!r} is not registered.")

    @property
    def model_calls(self) -> ModelCallSettings:
        """Return the registered tool's validated internal thinking policy.

        Returns
        -------
        ModelCallSettings
            Cached policy from this tool's own packaged defaults.

        """

        return load_model_call_settings(
            self.resource_root / "defaults.json"
        )

    @property
    def internal_defaults(self) -> dict[str, object]:
        """Return the tool's packaged defaults other than ``SETTINGS``.

        These sections, such as ``MODEL_CALLS`` or ``ESTIMATES``, belong to
        the tool: project types and users cannot change them.

        Returns
        -------
        dict[str, object]
            The sections by name, empty when the tool has no defaults file.

        """

        path = self.resource_root / "defaults.json"
        if not path.is_file():
            return {}
        defaults = load_tool_defaults(path)
        defaults.pop("SETTINGS", None)
        return defaults


@dataclass(frozen=True, slots=True)
class ToolUse:
    """An intent's tool with its validated settings.

    Attributes
    ----------
    name: ToolName
        The tool.
    settings: object
        The tool's settings dataclass, such as ``ScanSettings``.

    """

    name: ToolName
    settings: object


def reject_unknown(where: str, data: dict, known: Collection[str]) -> None:
    """Reject settings a tool does not have.

    Parameters
    ----------
    where: str
        Location for the error, such as ``"code.intents.x.tool"``.
    data: dict
        The settings.
    known: Collection[str]
        Setting names the tool accepts.

    Raises
    ------
    ValueError
        Naming the unknown settings, so typos are not silently ignored.

    """

    unknown = sorted(set(data) - set(known))

    if unknown:
        raise ValueError(
            f"{where!r} has unknown settings: {', '.join(unknown)}."
        )


def check_bool(where: str, data: dict, name: str, default: bool) -> bool:
    """Return a true/false setting, or its default.

    Parameters
    ----------
    where: str
        Location for the error.
    data: dict
        The settings.
    name: str
        Setting name.
    default: bool
        Value when the setting is absent.

    Returns
    -------
    bool
        The setting.

    Raises
    ------
    ValueError
        If the value is not true or false.

    """

    value = data.get(name, default)
    if type(value) is not bool:
        raise ValueError(f"{where!r} {name} must be true or false.")

    return value


def check_int(
    where: str, data: dict, name: str, default: int, low: int, high: int
) -> int:
    """Return a whole-number setting within a range, or its default.

    Parameters
    ----------
    where: str
        Location for the error.
    data: dict
        The settings.
    name: str
        Setting name.
    default: int
        Value when the setting is absent.
    low: int
        Smallest allowed value.
    high: int
        Largest allowed value.

    Returns
    -------
    int
        The setting.

    Raises
    ------
    ValueError
        If the value is not a whole number from ``low`` to ``high``.

    """

    value = data.get(name, default)
    if type(value) is not int or not low <= value <= high:
        raise ValueError(
            f"{where!r} {name} must be a whole number from {low} to {high}."
        )

    return value


def check_choice(
    where: str, data: dict, name: str, default: str, choices: Sequence[str]
) -> str:
    """Return a setting that must be one of fixed values, or its default.

    Parameters
    ----------
    where: str
        Location for the error.
    data: dict
        The settings.
    name: str
        Setting name.
    default: str
        Value when the setting is absent.
    choices: Sequence[str]
        Allowed values.

    Returns
    -------
    str
        The setting.

    Raises
    ------
    ValueError
        If the value is not one of ``choices``.

    """

    value = data.get(name, default)
    if value not in choices:
        raise ValueError(
            f"{where!r} {name} must be one of: {', '.join(choices)}."
        )

    return value


def check_source_ids(
    where: str, data: Mapping[str, object], key: str,
    default: tuple[str, ...] = (),
) -> tuple[str, ...]:
    """Return a list of role or relation identifiers, or its default.

    Parameters
    ----------
    where: str
        Diagnostic location of the settings.
    data: Mapping[str, object]
        Raw JSON-compatible tool settings.
    key: str
        Setting containing a list of identifiers.
    default: tuple[str, ...], optional
        Immutable value used when the key is absent. Defaults to empty.

    Returns
    -------
    tuple[str, ...]
        The identifiers as written and in their order. Whether the project
        type has them is checked with the tool's policies.

    Raises
    ------
    ValueError
        If the value is not a list, or an identifier is malformed or
        repeated.

    """

    values = data.get(key, default)
    if not isinstance(values, (list, tuple)):
        raise ValueError(f"{where}.{key} requires a list of identifiers.")
    result = tuple(_identifier(value, f"{where}.{key}") for value in values)
    if len(set(result)) != len(result):
        raise ValueError(f"{where}.{key} contains duplicate identifiers.")
    return result


def _validate_tool_policies(
    tool: Tool, settings: object, organization: SourceOrganization,
) -> None:
    """Validate the policies declared by a tool's effective settings.

    Parameters
    ----------
    tool: Tool
        Registered descriptor, with optional policy declaration.
    settings: object
        Validated settings from the type or project overrides.
    organization: SourceOrganization
        Vocabulary for the configuration boundary being checked.

    Raises
    ------
    ValueError
        If the tool does not declare a tuple of policies, or a policy names
        a role or relation that the vocabulary does not have.

    """

    if tool.source_policies is not None:
        policies = tool.source_policies(settings)
        if not isinstance(policies, tuple) or any(
            not isinstance(policy, SourcePolicy) for policy in policies
        ):
            raise ValueError(f"{tool.name}: invalid source policies.")
        for policy in policies:
            validate_source_policy(policy, organization)
