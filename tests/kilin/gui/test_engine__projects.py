"""Exercise GUI project rename, delete and source-import recovery.

Use real project and conversation files with a fake RAG session.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name


from dataclasses import dataclass, field
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch


from kilin.atomic_writes import atomic_write_text
from kilin.conversation_format import conversation_state
from kilin.conversations import ConversationStore
from kilin.gui.engine import ChatEngine
from kilin.project import configure_project, open_project

from kilin.workspace import prepare_sources_workspace
from tests.kilin._conversation_support import saved_turn


@dataclass
class Turn:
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


class TestEngineProjectRecovery(unittest.TestCase):
    """Keep active conversations valid across project changes."""
    def setUp(self):
        """Prepare disposable project files and mocked model sessions."""
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        source = self.root / "original.txt"
        source.write_text("Original source text.", encoding="utf-8")
        self.project = prepare_sources_workspace(
            [source], "literature", self.root / "project"
        )
        store = ConversationStore(self.project.root)
        self.active = store.ensure()
        self.history_path = store.state_path(self.active)
        payload = json.loads(self.history_path.read_text(encoding="utf-8"))
        conversation_state(payload)["system_prompt"] = "Use project sources."
        conversation_state(payload)["turns"] = [
            saved_turn("Original question", "Original answer.")
        ]
        self.history_path.write_text(json.dumps(payload), encoding="utf-8")
        # Ensure the selected chat is not the most recently created one.
        store.create()
        store.select(self.active.conversation_id)
        self.events = []
        self.engine = ChatEngine(self.root, self.events.append)
        self.addCleanup(self.engine.close)
        patcher = patch("kilin.gui.engine.RAGSession", FakeSession)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.engine.conversation_store = store
        self.engine.active_conversation = self.active
        self.engine._activate_project(self.project, self.active)
        self.events.clear()

    def assert_chat_preserved(self, expected_root):
        """Check that current project identity and history survived."""
        self.assertEqual(self.engine.session.project.root, expected_root)
        self.assertEqual(
            self.engine.active_conversation.conversation_id,
            self.active.conversation_id,
        )
        self.assertEqual(
            self.engine.session.turns[0].answer, "Original answer."
        )
        self.assertEqual(
            len(self.engine.conversation_store.conversations()), 2
        )

    def test_rename_discovers_and_restores_selected_chat(self):
        """Keep the selected conversation after a workspace rename."""
        self.engine.trace_enabled = True
        old_session = self.engine.session
        self.engine.rename_project("renamed")
        self.assertTrue(old_session.closed)
        self.assertFalse(self.project.root.exists())
        self.assert_chat_preserved(self.root / "renamed")
        self.assertEqual(self.events[-1]["event"], "opened")
        self.assertTrue(self.engine.session.conversation_path.is_file())

    def test_rename_collision_keeps_current_session(self):
        """Reject conflicting names without closing the current session."""
        (self.root / "occupied").mkdir()
        old_session = self.engine.session
        self.engine.rename_project("occupied")
        self.assertIs(self.engine.session, old_session)
        self.assertFalse(old_session.closed)
        self.assert_chat_preserved(self.project.root)
        self.assertEqual(self.events[-1]["event"], "error")

    def test_failed_reopen_rolls_back_rename(self):
        """Roll back a rename when reactivation fails."""
        activate = self.engine._activate_project
        calls = 0

        def fail_once(*args):
            """Simulate one failed project reopening."""
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("Failed loading model")
            return activate(*args)

        with patch.object(self.engine, "_activate_project", fail_once):
            self.engine.rename_project("renamed")
        self.assertFalse((self.root / "renamed").exists())
        self.assert_chat_preserved(self.project.root)
        self.assertEqual(self.events[-1]["event"], "error")

    def test_delete_moves_the_closed_project_to_deleted(self):
        """Refuse while open; once closed, move it and list the rest."""
        self.engine.delete_project(str(self.project.root))
        self.assertTrue(self.project.root.is_dir())
        self.assertEqual(self.events[-1]["event"], "error")
        self.assertIn("Close the project", self.events[-1]["message"])
        self.engine.close()
        self.events.clear()
        self.engine.delete_project(str(self.project.root))
        self.assertFalse(self.project.root.exists())
        self.assertTrue(
            (self.root / ".deleted" / "project" / "profile.ini").is_file()
        )
        self.assertEqual(self.events, [{"event": "projects", "projects": []}])

    def test_indexing_change_saves_and_reopens_the_project(self):
        """Save to profile.ini, then reopen, which rebuilds the index."""
        old_session = self.engine.session
        self.engine.apply_indexing_settings({"target_tokens": 350})
        self.assertTrue(old_session.closed)
        self.assert_chat_preserved(self.project.root)
        profile = self.engine.session.project.profile
        self.assertEqual(profile.target_tokens, 350)
        saved = open_project(self.project.root).profile
        self.assertEqual(saved.target_tokens, 350)
        self.assertEqual(self.events[-1]["event"], "indexing_applied")
        self.assertEqual(self.events[-1]["profile"]["target_tokens"], 350)

    def test_invalid_indexing_change_keeps_the_session(self):
        """Refuse other keys or bad sizes before touching profile.ini."""
        profile = (self.project.root / "profile.ini").read_text(
            encoding="utf-8"
        )
        old_session = self.engine.session
        for settings in ({"backend": "torch"}, {"overlap_tokens": 10_000}):
            self.events.clear()
            self.engine.apply_indexing_settings(settings)
            self.assertEqual(self.events[-1]["event"], "error")
        self.assertIs(self.engine.session, old_session)
        self.assertFalse(old_session.closed)
        self.assertEqual(
            (self.project.root / "profile.ini").read_text(encoding="utf-8"),
            profile,
        )

    def test_indexing_post_write_failure_restores_profile(self):
        """Restore an atomically published profile after a trace error."""
        profile_path = self.project.root / "profile.ini"
        original = profile_path.read_text(encoding="utf-8")
        old_session = self.engine.session

        def fail_after_write(*args, **kwargs):
            """Simulate a failure after configure_project commits."""
            configure_project(*args, **kwargs)
            raise RuntimeError("Trace failed after the write")

        with (
            patch(
                "kilin.gui.engine.configure_project",
                side_effect=fail_after_write,
            ),
            patch(
                "kilin.gui.engine.atomic_write_text",
                wraps=atomic_write_text,
            ) as restore,
        ):
            self.engine.apply_indexing_settings({"target_tokens": 350})
        restore.assert_called_once_with(profile_path, original)
        self.assertEqual(profile_path.read_text(encoding="utf-8"), original)
        self.assertIs(self.engine.session, old_session)
        self.assertFalse(old_session.closed)
        self.assert_chat_preserved(self.project.root)
        self.assertEqual(self.events[-1]["event"], "error")
        self.assertNotIn(
            "backend_failed", [event["event"] for event in self.events]
        )

    def test_indexing_failed_reopen_restores_atomically(self):
        """Use atomic rollback and reactivate the old saved conversation."""
        profile_path = self.project.root / "profile.ini"
        original = profile_path.read_text(encoding="utf-8")
        old_session = self.engine.session
        activate = self.engine._activate_project
        calls = 0

        def fail_once(*args):
            """Simulate a failed index rebuild on the first reopen."""
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("Index rebuild failed")
            return activate(*args)

        with (
            patch.object(self.engine, "_activate_project", fail_once),
            patch(
                "kilin.gui.engine.atomic_write_text",
                wraps=atomic_write_text,
            ) as restore,
        ):
            self.engine.apply_indexing_settings({"target_tokens": 350})
        restore.assert_called_once_with(profile_path, original)
        self.assertTrue(old_session.closed)
        self.assertEqual(profile_path.read_text(encoding="utf-8"), original)
        self.assert_chat_preserved(self.project.root)
        self.assertEqual(self.engine.session.project.profile.target_tokens,
                         self.project.profile.target_tokens)
        self.assertEqual(self.events[-1]["event"], "error")
        self.assertIn("opened", [event["event"] for event in self.events])
        self.assertNotIn(
            "indexing_applied", [event["event"] for event in self.events]
        )

    def test_indexing_atomic_rollback_failure_closes_project(self):
        """Never claim a safe session if atomic restoration fails."""
        profile_path = self.project.root / "profile.ini"
        original = profile_path.read_text(encoding="utf-8")
        activate = self.engine._activate_project
        calls = 0

        def fail_once(*args):
            """Reject only the first attempt to reopen the project."""
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("Index rebuild failed")
            return activate(*args)

        with (
            patch.object(self.engine, "_activate_project", fail_once),
            patch(
                "kilin.gui.engine.atomic_write_text",
                side_effect=OSError("Atomic replace denied"),
            ) as restore,
        ):
            self.engine.apply_indexing_settings({"target_tokens": 350})
        restore.assert_called_once_with(profile_path, original)
        self.assertIsNone(self.engine.session)
        self.assertEqual(open_project(self.project.root).profile.target_tokens,
                         350)
        self.assertIn(
            "backend_failed", [event["event"] for event in self.events]
        )
        self.assertIn("recovery failed",
                      self.events[-1]["message"].lower())
        self.assertIn("profile.ini", self.events[-1]["message"])
        self.assertEqual(list(self.project.root.glob(".profile.ini.*.tmp")),
                         [])

    def test_indexing_atomic_replace_failure_preserves_whole_file(self):
        """A rejected rollback rename must not truncate profile.ini."""
        profile_path = self.project.root / "profile.ini"
        replace = Path.replace
        calls = 0

        def fail_rollback_replace(source, destination):
            """Allow configure_project to commit but reject restoration."""
            nonlocal calls
            if destination == profile_path:
                calls += 1
                if calls == 2:
                    raise OSError("Replacement interrupted")
            return replace(source, destination)

        def fail_after_write(*args, **kwargs):
            """Trigger rollback after the profile has been committed."""
            configure_project(*args, **kwargs)
            raise RuntimeError("Trace failed after the write")

        with (
            patch.object(Path, "replace", fail_rollback_replace),
            patch(
                "kilin.gui.engine.configure_project",
                side_effect=fail_after_write,
            ),
        ):
            self.engine.apply_indexing_settings({"target_tokens": 350})
        self.assertEqual(calls, 2)
        self.assertIsNone(self.engine.session)
        self.assertEqual(open_project(self.project.root).profile.target_tokens,
                         350)
        self.assertEqual(list(self.project.root.glob(".profile.ini.*.tmp")),
                         [])
        self.assertIn(
            "backend_failed", [event["event"] for event in self.events]
        )
        self.assertIn("profile.ini", self.events[-1]["message"])

    def test_indexing_rollback_reopen_failure_reports_inactive(self):
        """Restore the profile even when the original session cannot load."""
        profile_path = self.project.root / "profile.ini"
        original = profile_path.read_text(encoding="utf-8")
        with (
            patch.object(
                self.engine, "_activate_project",
                side_effect=RuntimeError("Models unavailable"),
            ),
            patch(
                "kilin.gui.engine.atomic_write_text",
                wraps=atomic_write_text,
            ) as restore,
        ):
            self.engine.apply_indexing_settings({"target_tokens": 350})
        restore.assert_called_once_with(profile_path, original)
        self.assertEqual(profile_path.read_text(encoding="utf-8"), original)
        self.assertIsNone(self.engine.session)
        self.assertIn(
            "backend_failed", [event["event"] for event in self.events]
        )
        self.assertIn("reopen", self.events[-1]["message"].lower())
        self.assertNotIn(
            "indexing_applied", [event["event"] for event in self.events]
        )

    def test_indexing_prewrite_failure_retains_active_chat(self):
        """Do not reload or rewrite when configuration did not commit."""
        profile_path = self.project.root / "profile.ini"
        original = profile_path.read_text(encoding="utf-8")
        old_session = self.engine.session
        with (
            patch(
                "kilin.gui.engine.configure_project",
                side_effect=OSError("Cannot configure"),
            ),
            patch("kilin.gui.engine.atomic_write_text") as restore,
        ):
            self.engine.apply_indexing_settings({"target_tokens": 350})
        restore.assert_not_called()
        self.assertEqual(profile_path.read_text(encoding="utf-8"), original)
        self.assertIs(self.engine.session, old_session)
        self.assertFalse(old_session.closed)
        self.assertEqual(self.events[-1]["event"], "error")

    def test_indexing_unreadable_profile_recovery_fails_closed(self):
        """Do not assume the profile was unchanged when rereading fails."""
        profile_path = self.project.root / "profile.ini"
        original_read = Path.read_text
        reads = 0

        def fail_recovery(path, *args, **kwargs):
            """Permit the snapshot, then refuse recovery verification."""
            nonlocal reads
            if path == profile_path:
                reads += 1
                if reads > 1:
                    raise OSError("Cannot read saved profile")
            return original_read(path, *args, **kwargs)

        def fail_after_write(*args, **kwargs):
            """Write the profile before a trace failure is raised."""
            configure_project(*args, **kwargs)
            raise RuntimeError("Trace failed after the write")

        with (
            patch.object(Path, "read_text", fail_recovery),
            patch(
                "kilin.gui.engine.configure_project",
                side_effect=fail_after_write,
            ),
        ):
            self.engine.apply_indexing_settings({"target_tokens": 350})
        self.assertIsNone(self.engine.session)
        self.assertEqual(open_project(self.project.root).profile.target_tokens,
                         350)
        self.assertIn(
            "backend_failed", [event["event"] for event in self.events]
        )
        self.assertIn("profile.ini", self.events[-1]["message"])

    def test_add_file_and_folder_preserves_sources_and_chat(self):
        """Add new sources without reloading the active chat."""
        file = self.root / "new.txt"
        file.write_text("New source text.", encoding="utf-8")
        folder = self.root / "papers"
        folder.mkdir()
        (folder / "paper.md").write_text("# New paper", encoding="utf-8")
        old_session = self.engine.session
        self.engine.add_project_sources([str(file), str(folder)])
        # The models stay loaded; only the indexes are updated.
        self.assertIs(self.engine.session, old_session)
        self.assertFalse(old_session.closed)
        indexed = {chunk.path.name for chunk in old_session.chunks}
        self.assertTrue({"new.txt", "paper.md"} <= indexed, indexed)
        self.assert_chat_preserved(self.project.root)
        sources = self.project.root / "sources"
        self.assertEqual(
            (sources / "new.txt").read_text(encoding="utf-8"),
            "New source text.",
        )
        self.assertTrue((sources / "papers" / "paper.md").is_file())
        self.assertTrue((sources / "original.txt").is_file())
        self.assertEqual(file.read_text(encoding="utf-8"), "New source text.")
        self.assertEqual(self.events[-1]["event"], "opened")

    def test_failed_import_restores_usable_chat(self):
        """Keep the current conversation accessible after import failure."""
        self.engine.add_project_sources([str(self.root / "missing.txt")])
        self.assert_chat_preserved(self.project.root)
        self.assertEqual(self.events[-1]["event"], "error")


class TestEngineEmptyProjects(unittest.TestCase):
    """Create empty workspaces through the normal GUI-to-core boundary."""

    def test_reviewing_lifecycle_reports_actual_pending_and_retained_files(
        self,
    ):
        """Observe real creation, import, sync and removal before indexing."""
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            events = []
            original = root / "manuscript.md"
            original.write_text("Manuscript", encoding="utf-8")
            additional = root / "supplement.md"
            additional.write_text("Supplement", encoding="utf-8")
            engine = ChatEngine(root, events.append)
            try:
                with patch("kilin.gui.engine.RAGSession", FakeSession):
                    engine.open_project([str(original)], "reviewing",
                                        str(root / "review"))
                    creation = next(item for item in events
                                    if item["event"] ==
                                    "source_organization_lifecycle")
                    self.assertEqual(creation["operation"], "create")
                    self.assertEqual(creation["new_pending_roles"],
                                     ["manuscript.md"])
                    self.assertEqual(events[-1]["event"], "opened")
                    session = engine.session
                    events.clear()
                    engine.add_project_sources([str(additional)])
                    added = next(item for item in events
                                 if item["event"] ==
                                 "source_organization_lifecycle")
                    self.assertEqual(added["operation"], "add")
                    self.assertEqual(added["new_pending_roles"],
                                     ["supplement.md"])
                    self.assertTrue(added["changed"])
                    self.assertIs(engine.session, session)
                    self.assertEqual(events[-1]["event"], "opened")
                    additional.write_text("New version", encoding="utf-8")
                    events.clear()
                    engine.sync_sources({"sources/supplement.md":
                                         "keep_both"})
                    synced = next(item for item in events
                                  if item["event"] ==
                                  "source_organization_lifecycle")
                    self.assertEqual(synced["operation"], "sync")
                    inspection = synced["inspection"]
                    self.assertEqual(len(inspection["retained_versions"]), 1)
                    self.assertFalse(set(inspection["retained_versions"]) &
                                     set(inspection["pending_roles"]))
                    self.assertEqual(synced["new_pending_roles"], [])
                    self.assertIs(engine.session, session)
                    events.clear()
                    engine.remove_project_sources(["sources/supplement.md"])
                    removed = next(item for item in events
                                   if item["event"] ==
                                   "source_organization_lifecycle")
                    self.assertEqual(removed["operation"], "remove")
                    self.assertTrue(removed["changed"])
                    self.assertIn("supplement.md", {item["path"] for item in
                                  removed["inspection"]["inactive_files"]})
                    self.assertTrue(additional.is_file())
                    self.assertIs(engine.session, session)
                    self.assertEqual(events[-1]["event"], "opened")
                    self.assertFalse(any(item["event"] == "error"
                                         for item in events))
            finally:
                engine.close()

    def test_empty_creation_allocates_name_and_imports_later(self):
        """Allocate a default without demo paths; allow explicit paths."""

        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            events = []
            engine = ChatEngine(root, events.append)
            try:
                with patch("kilin.gui.engine.RAGSession", FakeSession):
                    engine.open_project([], "code", "")
                    self.assertEqual(events[-1]["event"], "opened")
                    default = engine.session.project
                    self.assertEqual(default.root, root / "new-project")
                    self.assertEqual(list(default.source.iterdir()), [])
                    self.assertEqual(list(default.indexes.iterdir()), [])
                    engine.open_project([], "code", str(root / "empty"))
                    self.assertEqual(events[-1]["event"], "opened")
                    self.assertEqual(events[-1]["type_id"], "code")
                    self.assertNotIn("kind", events[-1])
                    self.assertEqual(events[-1]["profile"]["type_id"],
                                     "code")
                    project = engine.session.project
                    self.assertEqual(list(project.source.iterdir()), [])
                    self.assertEqual(list(project.indexes.iterdir()), [])
                    original = root / "new.py"
                    original.write_text("value = 3\n", encoding="utf-8")
                    engine.add_project_sources([str(original)])
                    self.assertEqual(events[-1]["event"], "opened")
                    self.assertTrue((project.source / "new.py").is_file())
                    self.assertEqual(engine.session.refreshed, 1)
                    self.assertEqual(original.read_text(encoding="utf-8"),
                                     "value = 3\n")
            finally:
                engine.close()
