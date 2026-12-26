"""Provide a model-free engine session backed by real workspace records.

The fake preserves the project and conversation lifecycle contracts while
avoiding model loading. Tests can inspect source refreshes, generation
settings and session closure independently of native GUI availability.

"""

from collections import deque
from dataclasses import dataclass, field
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from kilin import rag
from kilin._trace_project import OPERATION_RECORDING_VERSION
from kilin.answering import RouteDecision
from kilin.conversation_format import conversation_state
from kilin.conversation_memory.feedback import FeedbackStore
from kilin.conversation_memory.remembered import RememberedStore
from kilin.gui.engine import ChatEngine
from kilin.project import open_project
from kilin.project_type import RETRIEVAL_MODE_NONE
from kilin.tools import ToolResult, ToolUse
from kilin.tools._shared.planning import (
    CONFIRMATION_ALWAYS, ToolPlan, ask_choice, confirm_plan,
)
from tests.kilin._rag_support import _answer_patches, _intent, _session


@dataclass
class Turn:
    """Represent a saved turn without constructing a model session."""

    question: str
    answer: str
    parameters: dict = field(default_factory=dict)
    evidence: tuple = ()
    timestamp: str = "2026-01-01T00:00:00Z"
    conversation_turn_uuid: str = ""
    timeline: dict | None = None


class FakeSession:
    """Use real workspace/history files without loading model weights."""

    def __init__(self, directory, *, conversation_path, **_options):
        """Initialize a fake RAG session from saved project state."""
        self.project = open_project(directory)
        self.conversation_path = conversation_path
        self.turns = [
            Turn(**turn)
            for turn in conversation_state(
                json.loads(conversation_path.read_text(encoding="utf-8"))
            ).get("turns", [])
        ]
        self.index_status = "rebuilt"
        self.skipped_source_formats = self.source_read_failures = ()
        self.chat_session = SimpleNamespace(
            temperature=0.1,
            thinking=False,
            max_new_tokens=self.project.profile.max_new_tokens,
            configure_generation=self.configure,
            bind_project_generation=self.bind_project_generation,
        )
        self.closed = False
        self.backend = "mlx"
        self.router_model = None

    def use_router_model(self, model_id):
        """Record the router selected for the fake session."""
        self.router_model = model_id

    def refresh_sources(self, project, *, on_organization=None):
        """Index the copied sources again: one stand-in chunk per file."""

        from kilin.source_manifest import refresh_source_manifest

        self.project = project
        outcome = refresh_source_manifest(project)
        if on_organization is not None:
            on_organization(outcome)
        self.refreshed = getattr(self, "refreshed", 0) + 1
        self.source_changes = {}
        self.chunks = [
            SimpleNamespace(path=path.relative_to(project.source))
            for path in project.source.rglob("*")
            if path.is_file()
        ]

    def bind_project_generation(self, root, settings):
        """Use the active mode's project temperature without loading."""
        values = dict(settings)
        values["temperature"] = values.pop("thinking_temperature") if (
            values["thinking"]
        ) else values["temperature"]
        self.configure(values)

    def configure(self, settings):
        """Apply generation settings to the fake chat session."""
        for key, value in settings.items():
            setattr(self.chat_session, key, value)

    def close(self):
        """Record that the fake session has closed."""
        self.closed = True


def _nodes(path):
    """Inspect only diagnostic hierarchy, never details or saved state."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    for session in payload["sessions"].values():
        yield from session.get("operations", {}).values()
        for turn in session.get("turns", {}).values():
            for stage in turn["stages"].values():
                yield from stage["operations"].values()
        for progress in session.get("progress_checkpoints", {}).values():
            yield {"event": progress}


class EngineRecordingFixture(unittest.TestCase):
    """Record actual engine operations with deterministic model doubles."""

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.workspace = self.root / "recorded"
        self.events = []
        self.commands = deque()
        self.engine = ChatEngine(
            self.root, self.events.append, trace_enabled=True,
            read_command=self.commands.popleft,
        )
        patcher = patch("kilin.gui.engine.RAGSession", self._activate)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.engine.close)
        source = self.root / "source.txt"
        source.write_text("Original evidence.\n", encoding="utf-8")
        self.engine.open_project(
            [str(source)], "writing", str(self.workspace)
        )
        self.assertEqual(self.events[-1]["event"], "opened", self.events)
        self.traces = self.workspace / "logs" / "traces"

    def _activate(self, directory, *, conversation_path, trace,
                  project_trace, **options):
        """Replace model/index initialization, keeping real turn operations."""
        session = _session(Path(directory))
        session.project = open_project(directory)
        session.conversation_path = conversation_path
        session.trace = trace
        session.project_trace = project_trace
        session._conversation_ownership = None
        session.chat_session.backend = "mlx"
        session.embedding_session.trace = trace
        session.chat_session.trace = trace
        session.question_suggestions = Mock(return_value=[])
        session.welcome_prompts = Mock(return_value=[])
        session.router_reply = Mock(return_value="Generated title")
        session._router_chat = Mock(return_value=session.chat_session)

        def configure(settings, **kwargs):
            for name, value in settings.items():
                setattr(session.chat_session, name, value)

        session.chat_session.configure_generation.side_effect = configure

        def bind(root, settings):
            values = dict(settings)
            if values["thinking"]:
                values["temperature"] = values["thinking_temperature"]
            configure(values)

        session.chat_session.bind_project_generation.side_effect = bind
        session.use_chat_model = Mock(side_effect=lambda model: setattr(
            session.chat_session, "model_id", model
        ))
        session.embedding_session.embed_documents.side_effect = (
            lambda texts, **kwargs: [[1.0, 0.0] for _ in texts]
        )
        messages, turns, checkpoint = session._load_conversation()
        session.turns = turns
        session._checkpoint_id = checkpoint
        session.chat_session.messages = messages
        session.trace.emit(
            "conversation.restored", component="rag",
            data={
                "turn_uuids": [turn.conversation_turn_uuid for turn in turns],
                "turn_count": len(turns), "checkpoint_id": checkpoint,
            },
        )
        return session

    def project_details(self, event):
        return [node.get("details", {}) for node in sorted(
            _nodes(self.traces / "project.json"),
            key=lambda node: node["event"]["sequence"],
        ) if node["event"]["event_type"] == event]

    def _ask(self, question, *, interactive=False, tool=False, replaces=None,
             **options):
        """Use the real question and save boundaries with fake inference."""
        session = self.engine.session
        use = ToolUse("project_inventory", object()) if tool else None
        intent = _intent(RETRIEVAL_MODE_NONE, tool=use)
        decision = RouteDecision(intent.intent_id, True)

        def route(*args, **kwargs):
            if interactive:
                self.assertEqual(kwargs["choose"](
                    "How should I answer?", ("Same", "Other")
                ), 1)
            return decision

        def run(use, request, context):
            plan = ToolPlan(
                "project_inventory", "Inspect sources", "All files",
                2, 2, 2, 2.0, 1, 1.0,
            )
            self.assertEqual(confirm_plan(
                plan, CONFIRMATION_ALWAYS, 1, context
            ), ("quick", True))
            self.assertEqual(ask_choice(
                "Which source?", ("alpha", "beta"), context
            ), 0)
            return ToolResult("Tool answer", (), {"name": use.name})

        with _answer_patches(session, intent, decision) as mocks:
            mocks.route.side_effect = route
            mocks.save.side_effect = lambda **kw: (
                rag.RAGSession._save_conversation(session, **kw)
            )
            if tool:
                mocks.run.side_effect = lambda *args, **kw: (
                    rag.RAGSession._run_tool(session, *args, **kw)
                )
            with patch.object(
                rag, "run_tool", side_effect=run
            ), patch.object(rag, "summarize_answer", return_value="Summary"):
                if replaces is None:
                    self.engine.ask(question, **options)
                else:
                    self.engine.regenerate(replaces, **options)
        self.assertFalse(any(event["event"] == "error"
                             for event in self.events), self.events)
        return session.turns[-1]

    def _regenerate(self, **options):
        """Regenerate the last answer like the page does."""
        turn = self.engine.session.turns[-1]
        return self._ask(turn.question, replaces=turn.conversation_turn_uuid,
                         **options)

    def _record_complete_lifecycle(self):
        """Preserve identity, selections, and feedback across an archive."""
        engine = self.engine
        parent = engine.active_conversation
        original_path = engine.conversation_store.state_path(parent)
        profile = engine.session.project.profile
        self.commands.extend([
            {"action": "plan_choice", "choice": "option:1"},
            {"action": "plan_choice", "choice": "quick"},
            {"action": "plan_choice", "choice": "option:0"},
        ])
        turn = self._ask(
            "Inspect the source", interactive=True, tool=True,
            effort={"model": 1, "search_depth": 2},
            generation_settings={
                "temperature": profile.temperature,
                "thinking": profile.thinking,
                "max_new_tokens": profile.max_new_tokens,
                "_title_question": "Inspect",
            },
        )
        self.assertEqual(len(self.commands), 0)
        uuid = turn.conversation_turn_uuid
        self.assertEqual(engine.active_conversation.name, "Generated title")
        engine.create_conversation(branch=True, turn_count=1)
        branch = engine.active_conversation
        self.assertEqual(engine.session.turns[0].conversation_turn_uuid, uuid)
        engine.rename_conversation(branch.conversation_id, "My branch")
        request = {
            "project": str(self.workspace),
            "conversation_id": branch.conversation_id,
            "turn_uuid": uuid, "role": "assistant", "saved": True,
            "reaction": "liked", "request_id": 1,
            "revision": FeedbackStore(self.workspace).load().revision,
        }
        engine.save_message_feedback(request)
        rating = FeedbackStore(self.workspace).load()
        self.assertTrue(rating.get(uuid, "assistant").saved)
        engine.set_memory_exclusion({
            key: request[key] for key in (
                "project", "conversation_id", "turn_uuid", "role",
            )
        } | {"excluded": True, "revision": rating.revision,
             "request_id": 2})
        engine.change_remembered({
            "project": str(self.workspace), "operation": "keep_out",
            "conversation_id": branch.conversation_id, "request_id": 3,
            "revision": RememberedStore(self.workspace).load().revision,
        })
        self.assertEqual(RememberedStore(self.workspace).load().kept_out,
                         {branch.conversation_id})
        engine.sync_memory_index(str(self.workspace))
        self.assertTrue(FeedbackStore(self.workspace).load().get(
            uuid, "assistant"
        ).excluded)
        engine.select_conversation(parent.conversation_id)
        engine.select_conversation(parent.conversation_id)
        engine.create_conversation()
        empty = engine.active_conversation
        engine.select_conversation(parent.conversation_id)
        engine.create_conversation()
        self.assertEqual(engine.active_conversation, empty)
        engine.reset()
        self.assertNotEqual(engine.active_conversation, empty)
        engine.delete_conversation(branch.conversation_id)
        engine.select_conversation(parent.conversation_id)
        self.assertEqual(engine.session.turns[0].conversation_turn_uuid, uuid)
        engine.close()
        engine.resume_project(str(self.workspace), parent.conversation_id)
        self.assertEqual(engine.session.turns[0].conversation_turn_uuid, uuid)
        engine.close()
        self.assertFalse(any(event["event"] == "error"
                             for event in self.events), self.events)

        creation = self.project_details("gui.project.creation.settings")[0]
        self.assertEqual(creation["operation_recording_version"],
                         OPERATION_RECORDING_VERSION)
        catalog = self.project_details("gui.conversation.catalog.opened")
        self.assertEqual(len(catalog), 2)
        self.assertEqual(catalog[0]["active_conversation_id"],
                         parent.conversation_id)
        creates = self.project_details("gui.conversation.create.result")
        self.assertEqual([item["reused"] for item in creates],
                         [False, False, True])
        self.assertEqual(creates[0]["parent_conversation_id"],
                         parent.conversation_id)
        self.assertEqual(creates[0]["origin_turn_count"], 1)
        self.assertEqual(creates[2]["conversation_id"], empty.conversation_id)
        self.assertEqual(self.project_details(
            "gui.conversation.renamed"
        )[0]["name"], "My branch")
        self.assertEqual(len(self.project_details(
            "gui.conversation.select.unchanged"
        )), 1)
        self.assertEqual(len(self.project_details(
            "gui.conversation.reset.result"
        )), 1)
        deleted = self.project_details("gui.conversation.deleted")[0]
        self.assertEqual(deleted["conversation_id"], branch.conversation_id)
        self.assertFalse(deleted["deleted_active"])
        archived = self.workspace / deleted["archived_path"]
        saved = conversation_state(json.loads(archived.read_text()))
        self.assertEqual(saved["turns"][0]["conversation_turn_uuid"], uuid)
        self.assertEqual(self.project_details(
            "gui.conversation.feedback.saved"
        )[0]["rating"], {"saved": True, "reaction": "liked",
                          "excluded": False})
        self.assertTrue(self.project_details(
            "gui.conversation.memory_exclusion.saved"
        )[0]["rating"]["excluded"])
        self.assertEqual(len(self.project_details(
            "project.memory.sync.result"
        )), 1)
        operations = {node["event"]["event_type"]: node
                      for node in _nodes(original_path)}
        request = operations["gui.question.request.started"]
        self.assertEqual(request["details"]["effort"],
                         {"model": 1, "search_depth": 2})
        self.assertEqual(request["details"]["explicit_generation_settings"],
                         {})
        self.assertEqual(request["details"]["title_question"], "Inspect")
        core = operations["turn.started"]
        self.assertEqual(core["event"]["parent_span_id"],
                         request["event"]["span_id"])
        self.assertEqual(operations["state.checkpoint.committed"]["details"]
                         ["conversation_turn_uuid"], uuid)
        self.assertEqual(operations["gui.question.saved"]["details"]
                         ["conversation_turn_uuid"], uuid)
        for prefix, label in (("routing.choice", "Other"),
                              ("tool.choice", "alpha")):
            proposed = operations[prefix + ".proposed"]["details"]
            decided = operations[prefix + ".decided"]["details"]
            self.assertEqual(proposed["interaction_id"],
                             decided["interaction_id"])
            self.assertEqual(decided["selected_option"], label)
            self.assertTrue(decided["asked"])
        plan = operations["tool.plan.decided"]["details"]
        self.assertEqual(plan["choice"], "quick")
        self.assertEqual(plan["interaction_id"], operations[
            "tool.plan.proposed"
        ]["details"]["interaction_id"])
        # Every event, including terminal span metadata, survives exactly
        # once across all conversation and project files and archives.
        sequences = []
        for path in [self.traces / "project.json",
                     *self.traces.rglob("conversation_*.json")]:
            for node in _nodes(path):
                sequences.append(node["event"]["sequence"])
                if "completion" in node:
                    sequences.append(node["completion"]["sequence"])
        high = json.loads((self.traces / ".sequence.json").read_text())
        self.assertEqual(sorted(sequences),
                         list(range(1, high["last_sequence"] + 1)))
        self.assertFalse(high["incomplete"])
