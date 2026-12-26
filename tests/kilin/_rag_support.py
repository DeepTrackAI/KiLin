"""Reusable RAG session, evidence, and orchestration test fixtures.

These helpers intentionally avoid model downloads and disk writes.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import (
    DEFAULT, MagicMock, Mock, PropertyMock, patch, sentinel,
)
from kilin import rag
from kilin.answering import RouteDecision
from kilin.project import (
    QAProject, ProjectProfile, _creation_provenance, default_project_profile,
)
from kilin.project_type import (
    CompactContextSettings,
    HISTORY_POLICY_RECENT,
    Intent,
    ConversationMemorySettings,
    RETRIEVAL_MODE_SEARCH,
)
from kilin.retrievals import ContextExpansionPlan, build_lexical_index
from kilin.retrievals.code_graph import CodeGraph
from kilin.retrievals.source_cards.index import (
    SourceCardVector, SourceCardVectorIndex,
)
from kilin.runtime import BACKEND_MLX
from kilin.tools import ToolResult, ToolUse
from kilin.trace_logging import NullTraceLogger
from tests.kilin._answering_support import _FakeChat
from tests.kilin.retrievals._support import chunk


class _Profile(SimpleNamespace):
    """Mutable stand-in for tests that edit project fields in place."""

    answer_settings = ProjectProfile.answer_settings
    temperature_for = ProjectProfile.temperature_for


def _profile() -> SimpleNamespace:
    """Return a profile exposing the fields used by the RAG coordinator."""
    return _Profile(
        type_id="code",
        backend="mlx",
        allow_download=False,
        query_format="plain",
        retrieval_count=5,
        thinking=False,
        temperature=0.2,
        thinking_temperature=1.0,
        max_new_tokens=128,
        block_unrequested_cjk=True,
        seed=None,
        extensions=(".py",),
        max_file_bytes=10000,
        target_tokens=100,
        max_tokens=200,
        overlap_tokens=20,
        embedding_model=lambda backend: "embedding-model",
        chat_model=lambda backend: "chat-model",
    )


def _source_project(root: Path) -> QAProject:
    """Build a canonical project for tests that access real source files.

    Parameters
    ----------
    root: Path
        Temporary project directory whose subdirectories the caller creates.

    Returns
    -------
    QAProject
        Current project and profile types with the isolated RAG settings.

    """

    settings = vars(_profile()).copy()
    embedding_model = settings.pop("embedding_model")
    chat_model = settings.pop("chat_model")
    profile = replace(
        default_project_profile("code"),
        **settings,
        embedding_mlx=embedding_model("mlx"),
        embedding_torch=embedding_model("torch"),
        chat_mlx=chat_model("mlx"),
        chat_torch=chat_model("torch"),
    )
    directory = root.resolve()
    return QAProject(
        root=directory,
        source=directory / "sources",
        indexes=directory / "indexes",
        logs=directory / "logs",
        profile=profile,
        creation_provenance=_creation_provenance("code"),
    )


def _session(root: Path | None = None) -> rag.RAGSession:
    """Create a coordinator without initializing or downloading models."""
    directory = root or Path("/unused-kilin-test-project")
    session = rag.RAGSession.__new__(rag.RAGSession)
    session.project = SimpleNamespace(
        root=directory,
        source=directory / "sources",
        indexes=directory / "indexes",
        logs=directory / "logs",
        profile=_profile(),
    )
    session.backend = BACKEND_MLX
    session.trace = NullTraceLogger()
    session._owns_trace = False
    session._progress_last_emit = {}
    session._progress_last_trace_percent = {}
    session.progress_callback = None
    session.conversation_path = (
        directory / "logs" / "traces" / "conversation_test.json"
    )
    session.embedding_session = MagicMock()
    session.embedding_session.model_id = "embedding-model"
    session.embedding_session.model_source = "embedding-source"
    session.chat_session = MagicMock()
    session.chat_session.model_id = "chat-model"
    session.chat_session.model_source = "chat-source"
    session.chat_session.messages = [
        {"role": "system", "content": "system"}
    ]
    session.chat_session.reply.return_value = "model answer"

    def generate(messages, **options):
        """Use the same fake output for independent generation requests."""

        chat = session.chat_session
        text = chat.reply.return_value
        callback = options.get("token_callback")
        if callback is not None:
            callback(text)
        return SimpleNamespace(
            text=text, finish_reason=chat.last_finish_reason,
            prompt_opens_thinking=(
                getattr(chat, "_last_prompt_opens_thinking", False) is True
            ),
        )

    session.chat_session.generate.side_effect = generate
    session.chat_session.temperature = 0.2
    session.chat_session.sampled_calls = 0
    session.chat_session.saved_seed.return_value = None
    session.chat_session.thinking = False
    session.chat_session.max_new_tokens = 128
    type(session.chat_session).project_generation_settings = PropertyMock(
        side_effect=lambda: {
            "temperature": session.chat_session.temperature,
            "thinking_temperature": (
                session.project.profile.thinking_temperature
            ),
            "thinking": session.chat_session.thinking,
            "max_new_tokens": session.chat_session.max_new_tokens,
        }
    )
    session.chat_session.input_token_total = 10
    session.chat_session.output_token_total = 5
    session.chat_session.last_finish_reason = None
    session.router_model = "chat-model"
    session._router_session = None
    session.chunks = []
    session.indexes = SimpleNamespace(
        semantic=sentinel.semantic_index,
        lexical=sentinel.lexical_index,
        code_graph=CodeGraph((), ()),
        fingerprint="index-fingerprint",
    )
    session.index_status = "rebuilt"
    session.source_changes = {}
    session.turns = []
    session._checkpoint_id = None
    session._chat_number = None
    session._closed = False
    return session


def _evidence(
    citation: int = 1,
    *,
    path: str = "src/a.py",
    start: int = 1,
    text: str = "source text",
) -> rag.Evidence:
    """Create a source reference with stable line and path provenance."""
    return rag.Evidence(
        citation, Path(path), start, start + 2, "func", text
    )


def _turn(
    question: str = "earlier question",
    answer: str = "earlier answer [1]",
    evidence: tuple[rag.Evidence, ...] = (),
    parameters: dict[str, object] | None = None,
) -> rag.ConversationTurn:
    """Create a complete earlier turn for history and persistence tests."""
    return rag.ConversationTurn(
        "2026-01-01T00:00:00+00:00",
        question,
        answer,
        evidence,
        {} if parameters is None else parameters,
    )


def _intent(
    mode: str = RETRIEVAL_MODE_SEARCH,
    *,
    tool: object = None,
    related: bool = False,
    guidance: str | None = None,
    policy: str = HISTORY_POLICY_RECENT,
) -> Intent:
    """Construct an intent independently of packaged project-type data."""
    return Intent(
        intent_id="test_intent",
        description="Test intent",
        system_prompt="Intent instruction",
        answer_guidance=guidance,
        history_policy=policy,
        retrieval_mode=mode,
        retrieval_strategy="hybrid",
        include_related_evidence=related,
        max_tokens=1200,
        tool=tool,
    )


def _type_config(
    intent: Intent, *, guidance: str = ""
) -> SimpleNamespace:
    """Provide the minimum project-type contract for an answer turn."""
    return SimpleNamespace(
        id="code",
        default_intent=intent.intent_id,
        intents={intent.intent_id: intent},
        recent_turns=2,
        compact_context=CompactContextSettings(),
        exclude_disliked_answers=True,
        conversation_memory=ConversationMemorySettings(
            enabled=False,
            questions="all",
            answers="selected",
            max_hits=4,
            max_tokens=2000,
        ),
        system_prompt="Project instruction",
        conditional_prompts=(),
        conditional_answer_guidance=(),
        code_graph=True,
        document_headers=False,
        answer_guidance=guidance,
        suggestions=(),
        suggestion_templates=(),
    )


@contextmanager
def _search_patches():
    """Replace search channels while preserving the real RAG coordinator."""
    with patch.multiple(
        rag,
        semantic_search=DEFAULT,
        lexical_search=DEFAULT,
        code_search=DEFAULT,
        hybrid_search=DEFAULT,
        plan_context_expansion=DEFAULT,
        expand_retrieval_context=DEFAULT,
    ) as mocks:
        for name in (
            "semantic_search", "lexical_search", "code_search",
            "hybrid_search", "expand_retrieval_context",
        ):
            mocks[name].return_value = []
        mocks["plan_context_expansion"].return_value = ContextExpansionPlan(
            (), (), False, (), ()
        )
        yield mocks


@contextmanager
def _answer_patches(
    session: rag.RAGSession,
    intent: Intent,
    decision: RouteDecision | None = None,
):
    """Isolate the real answer state machine from models and disk writes."""
    decision = decision or RouteDecision(intent.intent_id, True)
    with patch.object(
        rag, "project_type", return_value=_type_config(intent)
    ), \
        patch.object(rag, "resolve_documents",
                     return_value=rag.DocumentResolution("project")), \
        patch.object(session, "_route", return_value=decision) as route, \
        patch.object(
            session, "_retrieve", return_value=(_evidence(),)
        ) as retrieve, \
        patch.object(session, "_read_document") as read, \
        patch.object(session, "_run_tool") as run, \
        patch.object(session, "_save_conversation") as save:
        read.return_value = None
        run.return_value = ToolResult(
            "tool answer", (asdict(_evidence()),), {"name": "tool"}
        )
        # A mocked successful persistence call still commits the pending
        # turn, without touching the filesystem.
        save.side_effect = lambda pending_turn, **options: (
            session.turns.append(pending_turn)
        )
        yield SimpleNamespace(
            route=route, retrieve=retrieve, read=read,
            run=run, save=save,
        )


def _source_first_session(*, cards: bool = True) -> rag.RAGSession:
    """Return a session with a card-ranked but passage-distant source.

    Parameters
    ----------
    cards: bool, optional
        Whether the distant source has a matching stored card.

    Returns
    -------
    RAGSession
        Deterministic in-memory index and one mocked query embedding.

    """

    session = _session()
    session.chunks = [
        chunk("a1", "memory experiments", path="a.pdf"),
        chunk("a2", "memory tests", path="a.pdf"),
        chunk("b1", "memory control", path="b.pdf"),
        chunk("b2", "memory assessment", path="b.pdf"),
        chunk("c1", "unrelated glucose", path="c.pdf"),
    ]
    session._current_index_source_state = {
        "files": {chunk.path.as_posix(): {"size_bytes": len(chunk.text)}
                  for chunk in session.chunks}
    }
    session.indexes = SimpleNamespace(
        semantic=rag.SemanticIndex(
            tuple(session.chunks),
            (
                (1.0, 0.0), (0.9, 0.1),
                (0.8, 0.2), (0.7, 0.3), (0.0, 1.0),
            ),
        ),
        lexical=build_lexical_index(session.chunks),
        code_graph=CodeGraph((), ()),
    )
    session.embedding_session = Mock()
    session.embedding_session.embed_query.return_value = [1.0, 0.0]
    session.source_card_vectors = SourceCardVectorIndex(
        "embed:test",
        (
            SourceCardVector(
                Path("c.pdf"), "scientific_paper", "a" * 64,
                "b" * 64, ((1.0, 0.0),),
            ),
        ) if cards else (),
    )
    return session


def _run_tool_plan(name, budgets, *, chat=None, write=False):
    """Run actual side adapters under a deterministic tool plan.

    Parameters
    ----------
    name: str
        Registered tool whose policy applies.
    budgets: list[int | None]
        Requested limits for internal calls.
    chat: _FakeChat | None, optional
        Chat implementation; defaults to a successful one.
    write: bool, optional
        Also generate a final answer with ``context.write``.

    Returns
    -------
    tuple[ToolResult, _FakeChat]
        Result metadata and observed model calls.

    """

    session = _session()
    session.chat_session = chat or _FakeChat(response="Result")
    if not hasattr(session.chat_session, "max_new_tokens"):
        session.chat_session.max_new_tokens = 8192

    def run(use, request, context):
        """Call the supplied model services as a real tool would."""

        for budget in budgets:
            context.ask_model("system", "prompt", budget)
        answer = context.write("system", "answer", 1024) if write else "Done"
        return ToolResult(answer, (), {"name": use.name, "model_calls": 7})

    with patch.object(rag, "run_tool", side_effect=run):
        result = session._run_tool(
            ToolUse(name, object()), "Question", RouteDecision("test", True),
            trace_turn_id=None, report_phase=Mock(),
        )
    return result, session.chat_session
