"""Reject unsafe source ownership before GUI persistence and activation.

Use real profiles and ownership files with model-free engine sessions.
Whole-tree comparisons include conversations, trace sidecars and GUI settings,
so a rejected operation cannot appear safe merely because sources survived.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from kilin.conversation_format import conversation_state
from kilin.conversations import ConversationStore
from kilin.rag import Evidence
from kilin.gui import engine as gui_engine
from kilin.project import initialize_project
from kilin.repository import _MANIFEST_VERSION
from kilin.source_manifest import read_source_manifest
from kilin.workspace import SOURCE_MANIFEST_VERSION
from tests.kilin._conversation_support import resumable_state, saved_turn


class TestEngineSourceOwnership(unittest.TestCase):
    """Exercise real ownership checks at GUI persistence boundaries."""

    INVALID_STATES = (
        "corrupt_import", "unsupported_import", "invalid_import_record",
        "corrupt_mirror", "conflict", "linked_import", "linked_mirror",
    )

    def setUp(self):
        """Create a current project and independent original source."""

        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.project = initialize_project(self.root / "project", "code")
        (self.project.source / "note.py").write_text("current source\n")
        self.original = self.root / "original"
        self.original.mkdir()
        self.new_source = self.original / "new.py"
        self.new_source.write_text("new original\n")
        self.imports = self.project.root / "sources.json"
        self.mirror = self.project.root / "source_snapshot.json"

    @staticmethod
    def inventory(root):
        """Capture files, folders and link targets without following links."""

        entries = {}
        for path in root.rglob("*"):
            name = path.relative_to(root).as_posix()
            if path.is_symlink():
                entries[name] = ("link", str(path.readlink()))
            elif path.is_dir():
                entries[name] = ("directory",)
            else:
                entries[name] = ("file", path.read_bytes())
        return entries

    def ownership(self, state):
        """Install one explicit valid or invalid ownership fixture."""

        self.imports.unlink(missing_ok=True)
        self.mirror.unlink(missing_ok=True)
        imports = {"version": SOURCE_MANIFEST_VERSION, "sources": []}
        mirror = {
            "format_version": _MANIFEST_VERSION, "files": {},
            "source_directory": str(self.original),
        }
        if state in {"imports", "conflict"}:
            self.imports.write_text(json.dumps(imports))
        if state in {"mirror", "conflict"}:
            self.mirror.write_text(json.dumps(mirror))
        if state == "corrupt_import":
            self.imports.write_text("{broken")
        if state == "unsupported_import":
            self.imports.write_text(json.dumps({
                **imports, "version": SOURCE_MANIFEST_VERSION + 100,
            }))
        if state == "invalid_import_record":
            self.imports.write_text(json.dumps({
                **imports, "sources": [{"name": "unowned"}],
            }))
        if state == "corrupt_mirror":
            self.mirror.write_text("{broken")
        if state in {"linked_import", "linked_mirror"}:
            target = self.root / "linked-owner.json"
            target.write_text(json.dumps(imports if state == "linked_import"
                                         else mirror))
            path = self.imports if state == "linked_import" else self.mirror
            try:
                path.symlink_to(target)
            except (OSError, NotImplementedError):
                self.skipTest("Creating file symlinks is unavailable")

    def engine(self):
        """Build a model-free engine with captured protocol events."""

        events = []
        engine = gui_engine.ChatEngine(self.root, events.append)
        self.addCleanup(engine.close)
        return engine, events

    def active_engine(self):
        """Attach an existing session and spies for all writable services."""

        engine, events = self.engine()
        session = SimpleNamespace(
            project=self.project, _closed=False, close=Mock(),
            refresh_sources=Mock(), refresh_source_cards=Mock(),
            regenerate_source_cards=Mock(), turns=[],
        )
        engine.session = session
        engine.active_conversation = SimpleNamespace(
            conversation_id="conversation_existing",
        )
        engine.conversation_store = Mock()
        engine.project_trace = Mock(enabled=True)
        engine.conversation_trace = Mock(enabled=True)
        return engine, events, session

    def test_resume_rejects_before_profiles_conversations_or_traces_change(
        self,
    ):
        for state in self.INVALID_STATES:
            for tracing in (False, True):
                with self.subTest(state=state, tracing=tracing):
                    self.ownership(state)
                    engine, events = self.engine()
                    engine.trace_enabled = tracing
                    before = self.inventory(self.project.root)
                    with patch.object(engine, "_open_conversation_store",
                                      wraps=engine._open_conversation_store) \
                            as store, patch.object(
                                engine, "_start_conversation_trace",
                                wraps=engine._start_conversation_trace,
                            ) as trace, patch(
                                "kilin.gui.engine.save_project_settings",
                                wraps=gui_engine.save_project_settings,
                            ) as settings, patch(
                                "kilin.gui.engine.RAGSession",
                                side_effect=AssertionError("Unexpected RAG"),
                            ) as rag:
                        engine.resume_project(str(self.project.root))
                    store.assert_not_called()
                    trace.assert_not_called()
                    settings.assert_not_called()
                    rag.assert_not_called()
                    self.assertEqual(self.inventory(self.project.root), before)
                    self.assertIsNone(engine.session)
                    self.assertIsNone(engine.active_conversation)
                    self.assertEqual(events[-1]["event"], "error")
                    self.assertFalse(events[-1]["resume_released"])

    def test_failed_resume_preserves_the_existing_live_session(self):
        engine, events, session = self.active_engine()
        active = engine.active_conversation
        store = engine.conversation_store
        self.ownership("conflict")
        before = self.inventory(self.project.root)
        engine.resume_project(str(self.project.root))
        self.assertIs(engine.session, session)
        self.assertIs(engine.active_conversation, active)
        self.assertIs(engine.conversation_store, store)
        session.close.assert_not_called()
        engine.project_trace.assert_not_called()
        self.assertEqual(engine.project_trace.mock_calls, [])
        self.assertEqual(engine.conversation_trace.mock_calls, [])
        self.assertEqual(self.inventory(self.project.root), before)
        self.assertFalse(events[-1]["resume_released"])

    def test_private_activation_and_reopen_validate_before_side_effects(self):
        self.ownership("corrupt_import")
        engine, _events, session = self.active_engine()
        before = self.inventory(self.project.root)
        with patch("kilin.gui.engine.save_project_settings") as settings, \
                patch("kilin.gui.engine.RAGSession") as rag, \
                patch.object(engine, "_close_traces") as close_traces, \
                patch("kilin.gui.engine.ConversationStore") as store:
            with self.assertRaises(ValueError):
                engine._activate_project(
                    self.project, engine.active_conversation,
                )
            with self.assertRaises(ValueError):
                engine._reopen_project_conversation(
                    self.project, "conversation_existing",
                )
        settings.assert_not_called()
        rag.assert_not_called()
        close_traces.assert_not_called()
        store.assert_not_called()
        self.assertIs(engine.session, session)
        self.assertEqual(self.inventory(self.project.root), before)

    def test_source_actions_reject_before_trace_or_recovery_refresh(self):
        engine, events, session = self.active_engine()
        actions = (
            lambda: engine.check_sources([str(self.new_source)]),
            lambda: engine.add_project_sources([str(self.new_source)]),
            lambda: engine.remove_project_sources(["sources/note.py"]),
            lambda: engine.sync_sources(),
            lambda: engine.apply_indexing_settings({"max_file_bytes": 100}),
            lambda: engine.save_source_card_settings({}),
            engine.regenerate_source_cards,
        )
        for state in self.INVALID_STATES:
            with self.subTest(state=state):
                self.ownership(state)
                for index, action in enumerate(actions):
                    with self.subTest(state=state, action=index):
                        events.clear()
                        before = self.inventory(self.project.root)
                        with patch.object(
                            engine, "_refresh_sources",
                        ) as refresh:
                            action()
                        refresh.assert_not_called()
                        self.assertEqual(events[-1]["event"], "error")
                        self.assertEqual(engine.project_trace.mock_calls, [])
                        self.assertEqual(
                            engine.conversation_trace.mock_calls, [],
                        )
                        self.assertEqual(
                            self.inventory(self.project.root), before,
                        )
                        self.assertIs(engine.session, session)
                        session.close.assert_not_called()
                        session.refresh_sources.assert_not_called()
                        session.refresh_source_cards.assert_not_called()
                        session.regenerate_source_cards.assert_not_called()

    def test_mirror_rejects_cumulative_actions_without_refreshing_indexes(
        self,
    ):
        self.ownership("mirror")
        engine, events, _session = self.active_engine()
        before = self.inventory(self.project.root)
        for action in (
            lambda: engine.check_sources([str(self.new_source)]),
            lambda: engine.add_project_sources([str(self.new_source)]),
            engine.sync_sources,
        ):
            events.clear()
            with patch.object(engine, "_refresh_sources") as refresh:
                action()
            refresh.assert_not_called()
            self.assertIn("Cumulative imports", events[-1]["message"])
            self.assertEqual(engine.project_trace.mock_calls, [])
            self.assertEqual(self.inventory(self.project.root), before)

    def test_valid_mirror_still_allows_explicit_local_source_removal(self):
        self.ownership("mirror")
        engine, events, _session = self.active_engine()
        before = self.mirror.read_bytes()
        with patch.object(engine, "_refresh_sources") as refresh:
            engine.remove_project_sources(["sources/note.py"])
        self.assertFalse((self.project.source / "note.py").exists())
        self.assertEqual(self.mirror.read_bytes(), before)
        self.assertFalse(self.imports.exists())
        refresh.assert_called_once()
        self.assertFalse(any(event["event"] == "error" for event in events))

    def test_metadata_commands_reject_without_recording_or_mutation(self):
        engine, events, _session = self.active_engine()
        for state in self.INVALID_STATES:
            with self.subTest(state=state):
                self.ownership(state)
                for operation in ("inspect", "preview", "initialize",
                                  "reconcile", "apply"):
                    with self.subTest(state=state, operation=operation):
                        before = self.inventory(self.project.root)
                        engine.source_organization({
                            "operation": operation,
                            "project": str(self.project.root), "request_id": 7,
                        })
                        self.assertEqual(events[-1]["event"],
                                         "source_organization")
                        self.assertEqual(events[-1]["request_id"], 7)
                        self.assertIn("error", events[-1])
                        self.assertEqual(engine.project_trace.mock_calls, [])
                        self.assertEqual(
                            self.inventory(self.project.root), before,
                        )

    def test_capability_settings_keep_the_correlated_failure_response(self):
        engine, events, session = self.active_engine()
        self.ownership("unsupported_import")
        before = self.inventory(self.project.root)
        with patch("kilin.gui.engine.save_project_behavior") as save:
            engine.save_behavior_settings(
                str(self.project.root), "capabilities", None, {}, "revision",
                23,
            )
        save.assert_not_called()
        self.assertEqual(events[-1]["event"], "project_behavior")
        self.assertEqual(events[-1]["request_id"], 23)
        self.assertEqual(events[-1]["scope"], "capabilities")
        self.assertIn("error", events[-1])
        self.assertEqual(engine.project_trace.mock_calls, [])
        self.assertEqual(self.inventory(self.project.root), before)
        self.assertIs(engine.session, session)

    def test_reference_preview_falls_back_to_saved_evidence_without_reading(
        self,
    ):
        engine, events, session = self.active_engine()
        evidence = Evidence(1, Path("note.py"), 1, 1, None, "saved passage")
        session.turns = [SimpleNamespace(evidence=(evidence,))]
        session._reads_as_code = lambda: True
        for state in self.INVALID_STATES:
            with self.subTest(state=state):
                self.ownership(state)
                before = self.inventory(self.project.root)
                with patch("kilin.gui.engine.read_repository_files",
                           side_effect=AssertionError("Unexpected read")):
                    engine.preview_reference(0, 1)
                self.assertEqual(events[-1]["event"], "reference_preview")
                self.assertIn("saved passage", events[-1]["note"])
                self.assertEqual(events[-1]["lines"][0]["text"],
                                 "saved passage")
                self.assertEqual(self.inventory(self.project.root), before)
                self.assertEqual(engine.project_trace.mock_calls, [])

    def test_valid_modes_keep_current_reference_context_available(self):
        engine, events, session = self.active_engine()
        evidence = Evidence(1, Path("note.py"), 1, 1, None, "current source")
        session.turns = [SimpleNamespace(evidence=(evidence,))]
        session._reads_as_code = lambda: True
        for state in ("manual", "imports", "mirror"):
            with self.subTest(state=state):
                self.ownership(state)
                before = self.inventory(self.project.root)
                engine.preview_reference(0, 1)
                self.assertEqual(events[-1]["event"], "reference_preview")
                self.assertEqual(events[-1]["note"], "")
                self.assertEqual(events[-1]["lines"][0]["text"],
                                 "current source")
                self.assertEqual(self.inventory(self.project.root), before)

    def test_saved_conversations_and_metadata_remain_readable(self):
        store = ConversationStore(self.project.root)
        conversation = store.ensure()
        path = store.state_path(conversation)
        value = json.loads(path.read_text())
        conversation_state(value).update(resumable_state([
            saved_turn("Saved question", "Saved answer"),
        ]))
        path.write_text(json.dumps(value))
        saved = read_source_manifest(self.project)
        self.ownership("conflict")
        before = self.inventory(self.project.root)
        engine, events = self.engine()
        engine.list_saved_projects(str(self.project.root))
        self.assertEqual(events[-1]["projects"][0]["project"],
                         str(self.project.root))
        self.assertEqual(read_source_manifest(self.project), saved)
        reader = ConversationStore(self.project.root)
        self.assertEqual(reader.ensure().conversation_id,
                         conversation.conversation_id)
        self.assertEqual(conversation_state(json.loads(path.read_text()))
                         ["turns"][0]["answer"], "Saved answer")
        self.assertEqual(self.inventory(self.project.root), before)


if __name__ == "__main__":
    unittest.main()
