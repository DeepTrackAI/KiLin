"""Provide deterministic experiment and replay fixtures.

The shared scenarios record real workspaces, indexes, conversations and
trace events with model-free responses. They retain their assertions while
remaining independent of discoverable test classes.

"""

from copy import deepcopy
import json
import unittest
from unittest.mock import patch

from kilin import rag
from kilin.answering import RouteDecision
from kilin.project_type import RETRIEVAL_MODE_NONE
from kilin.source_manifest import read_source_manifest
from kilin.system_testing import Experiment, InvalidRecordingError
from kilin.tools import ToolResult, ToolUse
from kilin.tools._shared.planning import (
    CONFIRMATION_ALWAYS, ToolPlan, ask_choice, confirm_plan,
)
from tests.kilin._rag_support import _answer_patches, _intent
from tests.kilin.gui._engine_support import EngineRecordingFixture


def _snapshot(root):
    """Inventory all paths and contents without relying on access times."""
    return {
        p.relative_to(root).as_posix(): (p.read_bytes() if p.is_file()
                                        else None)
        for p in root.rglob("*")
    }


class ExperimentFixture(unittest.TestCase):
    """Provide a recorded workspace with real source and index handling."""

    def setUp(self):
        fixture = EngineRecordingFixture()
        self.addCleanup(fixture.doCleanups)
        activate = fixture._activate

        def with_indexes(directory, **kwargs):
            session = activate(directory, **kwargs)
            # Only the model identity and tokenizer are substituted. Keep
            # real source reading, chunking, hashing and index persistence.
            embedding = session.embedding_session
            embedding._retrieval_model_identity = "hf:fixture"
            embedding.count_tokens.side_effect = (
                lambda text: len(text.split())
            )
            with session._project_embedding_diagnostics(), (
                session.project_trace.span("indexing", component="rag")
            ):
                (session.chunks, session.indexes, session.index_status,
                 session.source_changes) = session._prepare_retrieval(
                    embedding
                )
            session.source_cards, session.source_card_vectors = (
                session._prepare_source_cards(
                    session.chunks, session.indexes, embedding
                )
            )
            return session

        fixture._activate = with_indexes
        fixture.setUp()
        self.fixture = fixture
        self.root = fixture.workspace
        self.engine = fixture.engine
        self.experiment = Experiment(self.root)

    def assertValid(self, experiment=None):
        report = (experiment or self.experiment).validate()
        self.assertTrue(report.valid, report.issues)
        return report

    def assertInvalid(self, code, experiment=None):
        experiment = experiment or self.experiment
        report = experiment.validate()
        self.assertFalse(report.valid)
        self.assertIn(code, {issue.code for issue in report.issues},
                      report.issues)
        with self.assertRaises(InvalidRecordingError) as raised:
            experiment.timeline()
        self.assertFalse(raised.exception.report.valid)
        return report

    def _change(self, path, event_type, change):
        """Change the first event of a kind in a trace file."""
        data = json.loads(path.read_text(encoding="utf-8"))

        def visit(value):
            if isinstance(value, dict):
                if value.get("event", {}).get("event_type") == event_type:
                    change(value)
                    return True
                return any(visit(child) for child in value.values())
            if isinstance(value, list):
                return any(visit(child) for child in value)
            return False

        self.assertTrue(visit(data), event_type)
        path.write_text(json.dumps(data), encoding="utf-8")

    def _record_semantic_edit(self):
        snapshot = read_source_manifest(self.engine.session.project)
        request = {"project": str(self.root), "request_id": 1,
                   "operation": "preview",
                   "revision": snapshot.manifest.revision,
                   "sha256": snapshot.sha256, "edits": [
                       {"kind": "role", "path": "source.txt", "role": "draft"},
                   ]}
        self.engine.source_organization(request)
        preview = self.fixture.events[-1]
        self.assertTrue(preview["changed"], preview)
        self.engine.source_organization({
            "project": str(self.root), "request_id": 2,
            "operation": "apply", "preview_id": preview["preview_id"],
        })
        self.assertTrue(self.fixture.events[-1]["changed"])
        self.fixture._ask("After semantic edit")
        self.engine.close()
        return self.assertValid()

    def _record_additive_sources(self):
        folder = self.fixture.root / "folder"
        folder.mkdir()
        (folder / "first.txt").write_text("First source", encoding="utf-8")
        (folder / "later.txt").write_text("Later source", encoding="utf-8")
        self.engine.add_project_sources(
            [str(folder)], selected_files={str(folder): ["first.txt"]}
        )
        self.engine.sync_sources({"sources/folder/later.txt": "import"})
        self.engine.add_project_sources([str(folder)])
        self.engine.delete_conversation(
            self.engine.active_conversation.conversation_id
        )
        self.engine.close()
        # The external originals are no longer required for validation.
        (folder / "first.txt").unlink()
        (folder / "later.txt").unlink()
        (self.fixture.root / "source.txt").unlink()
        report = self.assertValid()
        self.assertEqual([op.kind for op in report.operations], [
            "create_project", "add_sources", "sync_sources", "add_sources",
            "delete_conversation", "close_project",
        ])
        counts = [len(e.details["source_manifest"]["files"])
                  for e in report.events
                  if e.event_type == "index.check.completed"]
        self.assertEqual(counts, [1, 2, 3])
        archived = self.root / report.operations[-2].matching(
            "gui.conversation.deleted"
        )[0].details["archived_path"]
        self.assertTrue(archived.is_file())


class ReplayFixture(unittest.TestCase):
    """Replay recorded workspaces using deterministic model responses."""

    def setUp(self):
        self.original = ExperimentFixture()
        self.addCleanup(self.original.doCleanups)
        self.original.setUp()
        self.fixture = self.original.fixture
        self.engine = self.fixture.engine
        self.experiment = self.original.experiment
        self.target = self.experiment.workspace.with_name("recorded_replay")
        self.seen = []

    def _model(self, mode="normal"):
        real_ask = rag.RAGSession.ask

        def ask(session, question, **options):
            self.seen.append((question, sorted(
                p.relative_to(session.project.source).as_posix()
                for p in session.project.source.rglob("*") if p.is_file()
            )))
            interactive = question == "Inspect the source"
            diagnostic = mode == "diagnostic_plan" and question == "First"
            use = (ToolUse("project_inventory", object())
                   if interactive or diagnostic else None)
            intent = _intent(RETRIEVAL_MODE_NONE, tool=use)
            decision = RouteDecision(intent.intent_id, True)

            def route(*args, **kwargs):
                if interactive and mode != "missing":
                    label = "Other" if mode != "changed" else "Unknown"
                    self.assertEqual(kwargs["choose"](
                        "How should I answer?", (label, "Same")
                    ), 0)
                elif mode == "extra":
                    kwargs["choose"]("Unexpected?", ("Yes", "No"))
                return decision

            def run(use, request, context):
                plan = ToolPlan(
                    "project_inventory", "Inspect sources",
                    "Changed scope" if mode == "plan" else "All files",
                    2, 2, 2, 2.0, 1, 1.0,
                )
                if diagnostic:
                    self.assertEqual(confirm_plan(
                        plan, CONFIRMATION_ALWAYS, 1, context
                    ), ("continue", True))
                    return ToolResult("Replayed answer", (),
                                      {"name": use.name})
                self.assertEqual(confirm_plan(
                    plan, CONFIRMATION_ALWAYS, 1, context
                ), ("quick", True))
                self.assertEqual(ask_choice(
                    "Which source?", ("beta", "alpha"), context
                ), 1)
                return ToolResult("Replayed answer", (), {"name": use.name})

            with _answer_patches(session, intent, decision) as mocks:
                mocks.route.side_effect = route
                mocks.save.side_effect = lambda **kw: (
                    rag.RAGSession._save_conversation(session, **kw)
                )
                if use:
                    mocks.run.side_effect = lambda *args, **kw: (
                        rag.RAGSession._run_tool(session, *args, **kw)
                    )
                if mode == "incomplete":
                    truncated = question == "Truncated"
                    session.chat_session.last_finish_reason = (
                        "length" if truncated else None
                    )
                    session.chat_session.reply.return_value = (
                        "Partial draft" if truncated else "model answer"
                    )
                with patch.object(rag, "run_tool", side_effect=run), (
                    patch.object(rag, "summarize_answer", return_value="New")
                ):
                    return real_ask(session, question, **options)

        return patch.object(rag.RAGSession, "ask", ask)

    def _replay_with_evidence(self, *answers):
        """Replay a question that finds passages and cites the first one."""
        real_ask, real_retrieve = rag.RAGSession.ask, rag.RAGSession._retrieve
        intent = _intent()
        decision = RouteDecision(intent.intent_id, True)
        replies = iter(answers or ("Evidence [1]", "Evidence [1]"))

        def ask(session, question, **options):
            session.embedding_session.embed_query.return_value = [1., 0.]
            session.chat_session.reply.return_value = next(replies)
            with _answer_patches(session, intent, decision) as mocks:
                mocks.retrieve.side_effect = lambda *args, **kw: (
                    real_retrieve(session, *args, **kw)
                )
                mocks.save.side_effect = lambda **kw: (
                    rag.RAGSession._save_conversation(session, **kw)
                )
                with patch.object(rag, "summarize_answer",
                                  return_value="Summary"), patch.object(
                    session, "_format_query", side_effect=lambda text: text
                ):
                    return real_ask(session, question, **options)

        with patch.object(rag.RAGSession, "ask", ask):
            self.engine.ask("What is the evidence?")
            self.assertEqual(self.fixture.events[-1]["event"], "answered",
                             self.fixture.events[-1])
            self.engine.close()
            return self.experiment.replay()

    def _semantic(self, operation, **fields):
        request = {"project": str(self.engine.session.project.root),
                   "request_id": len(self.fixture.events) + 1,
                   "operation": operation, **fields}
        if operation == "preview":
            snapshot = read_source_manifest(self.engine.session.project)
            request.update(revision=snapshot.manifest.revision,
                           sha256=snapshot.sha256)
        self.engine.source_organization(request)
        result = self.fixture.events[-1]
        self.assertEqual(result["event"], "source_organization")
        self.assertFalse(result.get("error"), result)
        return result

    def _replay_sources_in_order(self):
        self.fixture._ask("First")
        folder = self.fixture.root / "folder"
        folder.mkdir()
        (folder / "first.txt").write_text("First file", encoding="utf-8")
        (folder / "later.txt").write_text("Later file", encoding="utf-8")
        self.engine.add_project_sources(
            [str(folder)], selected_files={str(folder): ["first.txt"]}
        )
        self.fixture._ask("Second")
        self.engine.create_conversation()
        self.engine.sync_sources({"sources/folder/later.txt": "import"})
        self.fixture._ask("Third")
        self.engine.close()
        for p in (folder / "first.txt", folder / "later.txt",
                  self.fixture.root / "source.txt"):
            p.unlink()
        before = _snapshot(self.experiment.workspace)
        with self._model():
            result = self.experiment.replay(self.target)
        self.assertEqual(self.seen, [
            ("First", ["source.txt"]),
            ("Second", ["folder/first.txt", "source.txt"]),
            ("Third", ["folder/first.txt", "folder/later.txt", "source.txt"]),
        ])
        self.assertEqual(len(result.turn_uuids), 3)
        self.assertEqual(before, _snapshot(
            self.experiment.workspace
        ))

    def _replay_collision_and_branch(self):
        self.fixture._ask("Before")
        folder = self.fixture.root / "second"
        folder.mkdir()
        source = folder / "source.txt"
        source.write_text("Another source", encoding="utf-8")
        self.engine.add_project_sources([str(source)])
        self.fixture._ask("After")
        self.engine.create_conversation(branch=True, turn_count=1)
        self.fixture._ask("Branch")
        self.engine.close()
        names = sorted(p.name for p in
                       (self.experiment.workspace / "sources").iterdir())
        self.assertEqual(len(names), 2)
        source.unlink()
        with self._model():
            result = self.experiment.replay()
        self.assertEqual(self.seen, [("Before", ["source.txt"]),
                                    ("After", names), ("Branch", names)])
        self.assertEqual(len(result.turn_uuids), 3)

    def _replay_empty_and_sync(self):
        self.engine.close()
        root = self.fixture.root / "blank_original"
        self.engine.open_project([], "writing", str(root))
        self.engine.sync_sources(None)
        self.engine.close()
        result = Experiment(root).replay()
        self.assertEqual(result.workspace.name, "blank_replay")
        self.assertEqual(result.operation_count, 3)
        self.assertEqual(result.turn_uuids, {})

    def _replay_manual_card_regeneration(self):
        self.engine.close()
        root = self.fixture.root / "cards_original"
        self.engine.settings("writing", "")
        cards = deepcopy(
            self.engine._creation_defaults[1]["_gui_source_cards"]
        )
        cards["policy"].update(enabled=True, automatic=False)
        self.engine.open_project([], "writing", str(root), settings={
            "_gui_source_cards": cards,
        })
        self.assertEqual(self.fixture.events[-1]["event"], "opened")
        self.engine.regenerate_source_cards()
        self.assertEqual(self.fixture.events[-1]["event"],
                         "source_cards_regenerated")
        self.engine.close()
        result = Experiment(root).replay()
        self.assertEqual([op.kind for op in result.validation.operations], [
            "create_project", "regenerate_source_cards", "close_project",
        ])
