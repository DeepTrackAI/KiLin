"""Check what each slot of the bridge sends to the engine.

The page calls the slots with plain values and JSON text. The tests need
PySide6, but no Qt application. The engine's own loop reads the same commands
with a stand-in for its work, so that both sides agree on them.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from kilin.gui import engine
from tests.kilin.gui._window_support import BridgeFixture

VALUE = {"name": "Älg", "number": 9007199254740993}
TEXT = json.dumps(VALUE)
LIST = ["/a/one.md", "/a/två.md"]

# Slot, its arguments, action of the command, and the other fields.
SLOTS = (
    ("requestSettings", ("code", "/p"), "settings",
     {"type_id": "code", "workspace": "/p"}),
    ("requestReadiness", (), "readiness", {}),
    ("installRequiredModels", (), "install_required_models", {}),
    ("useInstalledModels", (), "use_installed_models", {}),
    ("downloadModel", ("a/model",), "download_model",
     {"model_id": "a/model"}),
    ("previewSources", (json.dumps(LIST), '[".md"]', 5, "/p"), "preview",
     {"sources": LIST, "extensions": [".md"], "max_file_bytes": 5,
      "workspace": "/p"}),
    ("openProject", (json.dumps(LIST), "code", "", "{}", TEXT), "open",
     {"sources": LIST, "type_id": "code", "workspace": "",
      "selected_files": {}, "settings": VALUE}),
    ("askQuestion", ("Why?", '{"model": 1}', TEXT), "ask",
     {"question": "Why?", "effort": '{"model": 1}',
      "generation_settings": VALUE}),
    ("regenerateAnswer", ("turn", '{"model": 1}', TEXT), "regenerate",
     {"turn_uuid": "turn", "effort": '{"model": 1}',
      "generation_settings": VALUE}),
    ("requestRegeneration", (TEXT,), "regeneration", {"request": VALUE}),
    ("requestOutline", (TEXT,), "outline", {"request": VALUE}),
    ("choosePlan", ("quick",), "plan_choice", {"choice": "quick"}),
    ("newConversation", (), "new_conversation", {}),
    ("branchConversation", (2,), "branch_conversation", {"turn_count": 2}),
    ("selectConversation", ("chat",), "select_conversation",
     {"conversation_id": "chat"}),
    ("renameConversation", ("chat", "Älg"), "rename_conversation",
     {"conversation_id": "chat", "name": "Älg"}),
    ("deleteConversation", ("chat",), "delete_conversation",
     {"conversation_id": "chat"}),
    ("modelGenerationSettings", (TEXT,), "model_generation_settings",
     {"request": VALUE}),
    ("applyModelSettings", (TEXT,), "apply_models", {"settings": VALUE}),
    ("checkProjectSources", (json.dumps(LIST),), "check_sources",
     {"sources": LIST}),
    ("saveAnswerSettings", (TEXT,), "save_answer_settings",
     {"settings": VALUE}),
    ("requestSettingsInfo", (), "settings_info", {}),
    ("requestProjectBehavior", (), "project_behavior", {}),
    ("requestConversationFeedback", ("/p",), "conversation_feedback",
     {"project": "/p"}),
    ("saveMessageFeedback", (TEXT,), "save_message_feedback",
     {"request": VALUE}),
    ("changeRemembered", (TEXT,), "change_remembered", {"request": VALUE}),
    ("requestMemoryMessages", ("/p", 100), "memory_messages",
     {"project": "/p", "offset": 100}),
    ("requestMemorySummaries", ("/p", TEXT), "memory_summaries",
     {"project": "/p", "request": VALUE}),
    ("setMemoryExclusion", (TEXT,), "set_memory_exclusion",
     {"request": VALUE}),
    ("requestMemoryStatus", ("/p",), "memory_status", {"project": "/p"}),
    ("syncConversationMemory", ("/p",), "sync_memory_index",
     {"project": "/p"}),
    ("saveProjectBehavior", ("/p", "intent", "search", TEXT, "r", 3),
     "save_project_behavior",
     {"project": "/p", "scope": "intent", "intent_id": "search",
      "values": VALUE, "revision": "r", "request_id": 3}),
    # A scope without an intent has none, not an empty one.
    ("saveProjectBehavior", ("/p", "memory", "", TEXT, "r", 4),
     "save_project_behavior",
     {"project": "/p", "scope": "memory", "intent_id": None,
      "values": VALUE, "revision": "r", "request_id": 4}),
    ("managePlugins", (TEXT,), "plugin_management", {"request": VALUE}),
    ("requestVersions", ("7",), "versions", {"request_id": "7"}),
    ("requestToolSettings", (), "tool_settings", {}),
    ("saveToolSettings", ("find_fact", TEXT), "save_tool_settings",
     {"tool": "find_fact", "settings": VALUE}),
    ("addProjectSources", (json.dumps(LIST), TEXT), "add_project_sources",
     {"sources": LIST, "decisions": VALUE}),
    ("removeProjectSources", (json.dumps(LIST),), "remove_project_sources",
     {"paths": LIST}),
    ("syncProjectSources", (TEXT,), "sync_sources", {"decisions": VALUE}),
    ("sourceOrganization", (TEXT,), "source_organization",
     {"request": VALUE}),
    ("editFolder", ('{"folder": "outputs", "operation": "add"}',),
     "edit_folder", {"folder": "outputs", "operation": "add"}),
    ("renameProject", ("Älg",), "rename_project", {"name": "Älg"}),
    ("listSavedProjects", ("",), "saved_projects", {"workspace": ""}),
    ("resumeProject", ("/p",), "resume", {"project": "/p"}),
    ("resumeProjectConversation", ("/p", "chat"), "resume",
     {"project": "/p", "conversation_id": "chat"}),
    ("closeProject", (), "close", {}),
    ("deleteProject", ("/p",), "delete_project", {"project": "/p"}),
    ("saveSourceCardSettings", (TEXT,), "save_source_cards",
     {"settings": VALUE}),
    ("regenerateSourceCards", (), "regenerate_source_cards", {}),
    ("applyIndexingSettings", (TEXT,), "apply_indexing",
     {"settings": VALUE}),
    ("cancelAnswer", (), "cancel_answer", {}),
)


class TestCommands(BridgeFixture):

    def test_each_slot_sends_one_command(self) -> None:
        for name, arguments, action, fields in SLOTS:
            with self.subTest(slot=name):
                self.commands.clear()
                getattr(self.bridge, name)(*arguments)
                self.assertEqual(self.commands,
                                 [{"action": action, **fields}])
                self.assertEqual(self.events, [])

    def test_engine_knows_each_command(self) -> None:
        for name, arguments, _, _ in SLOTS:
            getattr(self.bridge, name)(*arguments)
        lines = "".join(json.dumps(line) + "\n" for line in self.commands)
        output = io.StringIO()
        with patch.object(engine, "ChatEngine", return_value=MagicMock()), \
                patch.object(engine, "default_workspace_directory",
                             return_value=Path("/unused")), \
                patch("sys.stdin", io.StringIO(lines)), \
                patch("sys.stdout", output):
            engine.main()
        # An unknown action or a missing field would be an error event.
        self.assertEqual(output.getvalue(), "")


class TestDialogs(BridgeFixture):

    def _dialog(self, method: str, answer):
        return patch.object(self.window.QFileDialog, method,
                            return_value=answer)

    def test_attachments_are_not_sources_yet(self) -> None:
        attached = self.received(self.bridge.attachmentsSelected)
        sources = self.received(self.bridge.pathsSelected)
        with self._dialog("getExistingDirectory", "/a"):
            self.bridge.chooseAttachmentFolder()
        with self._dialog("getOpenFileNames", (LIST, "")):
            self.bridge.chooseAttachmentFiles()
        with self._dialog("getExistingDirectory", ""), \
                self._dialog("getOpenFileNames", ([], "")):
            self.bridge.chooseAttachmentFolder()
            self.bridge.chooseAttachmentFiles()
        self.assertEqual(attached, [(["/a"],), (LIST,)])
        self.assertEqual(sources, [])

    def test_files_for_a_folder_of_the_workspace(self) -> None:
        chosen = self.received(self.bridge.folderFilesSelected)
        with self._dialog("getOpenFileNames", (LIST, "")):
            self.bridge.chooseFolderFiles("outputs", "add")
        with self._dialog("getOpenFileName", ("/a/new.md", "")):
            self.bridge.chooseFolderFiles("templates", "templates/old.md")
        with self._dialog("getOpenFileName", ("", "")):
            self.bridge.chooseFolderFiles("templates", "templates/old.md")
        self.bridge.folderDropped("outputs/deep", ["/a/dropped.md"])
        self.assertEqual(chosen, [
            ("outputs", "add", LIST),
            ("templates", "templates/old.md", ["/a/new.md"]),
            ("outputs/deep", "add", ["/a/dropped.md"]),
        ])

    def test_plugin_candidate(self) -> None:
        with self._dialog("getExistingDirectory", "/tool"), \
                self._dialog("getOpenFileName", ("/type.json", "")):
            self.assertEqual(self.bridge.choosePluginPath("tool"), "/tool")
            self.assertEqual(self.bridge.choosePluginPath("project_type"),
                             "/type.json")
            self.assertEqual(self.bridge.choosePluginPath("other"), "")


class TestProjectsFolder(BridgeFixture):

    def test_folder_in_use_can_be_confirmed(self) -> None:
        chosen = self.received(self.bridge.projectsFolderChosen)
        with patch.object(self.window, "default_workspace_directory",
                          return_value=Path("/projects")):
            self.bridge.confirmProjectsFolder()
        self.assertEqual(chosen, [(str(Path("/projects")),)])
        self.assertEqual(self.events, [])

    def test_invalid_override_is_reported(self) -> None:
        chosen = self.received(self.bridge.projectsFolderChosen)
        error = ValueError("KILIN_WORKSPACES_DIR must be absolute.")
        with patch.object(self.window, "default_workspace_directory",
                          side_effect=error), \
                patch.object(self.window, "standard_workspace_directory",
                             side_effect=error):
            self.bridge.confirmProjectsFolder()
            self.bridge.useDefaultProjectsFolder()
            self.bridge.requestProjectsFolder()
        self.assertEqual(chosen, [])
        self.assertEqual([event["event"] for event in self.events],
                         ["projects_folder_failed"] * 2 + ["error"])
        for event in self.events:
            self.assertEqual(event["message"], str(error))


class TestOpeningFiles(BridgeFixture):

    def setUp(self) -> None:
        super().setUp()
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        folder = Path(temporary.name).resolve()
        self.root = folder / "project"
        (self.root / "outputs").mkdir(parents=True)
        self.report = self.root / "outputs" / "report.md"
        self.report.write_text("# Report\n", encoding="utf-8")
        (folder / "private.txt").write_text("private", encoding="utf-8")
        self.opened: list = []
        patcher = patch.object(
            self.window.QDesktopServices, "openUrl",
            side_effect=self.opened.append)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_only_files_of_the_open_project(self) -> None:
        self.bridge.openWorkspaceFile("outputs/report.md")
        self.assertEqual((self.opened, self.events), ([], []))
        self.bridge.project_root = self.root
        self.bridge.openWorkspaceFile("outputs/report.md")
        self.assertEqual([Path(url.toLocalFile()) for url in self.opened],
                         [self.report])
        for path in ("../private.txt", "outputs", "outputs/missing.md"):
            with self.subTest(path=path):
                self.events.clear()
                self.bridge.openWorkspaceFile(path)
                self.assertEqual(self.events, [{
                    "event": "error",
                    "message": "Could not open that project file."}])
        self.assertEqual(len(self.opened), 1)

    def test_only_plain_secure_links(self) -> None:
        for url in ("http://example.org/", "file:///etc/hosts", "https://",
                    "https://user@example.org/", "javascript:alert(1)",
                    "https://user:word@example.org/", "not a link"):
            self.bridge.openExternalLink(url)
        self.assertEqual(self.opened, [])
        self.bridge.openExternalLink("https://doi.org/10.1000/182")
        self.assertEqual([url.toString() for url in self.opened],
                         ["https://doi.org/10.1000/182"])


class TestSignals(BridgeFixture):

    def test_what_the_window_does_itself(self) -> None:
        for signal, slot, arguments in (
            ("appearanceChanged", "setAppearance", ("dark",)),
            ("sourceDropTargetChanged", "setSourceDropTarget", ("{}",)),
            ("stopRequested", "stopOperation", ()),
        ):
            with self.subTest(signal=signal):
                found = self.received(getattr(self.bridge, signal))
                getattr(self.bridge, slot)(*arguments)
                self.assertEqual(found, [arguments])
        self.assertEqual(self.commands, [])

    def test_damaged_command_of_the_source_editor(self) -> None:
        self.bridge.sourceOrganization("{")
        self.assertEqual(self.commands, [])
        self.assertEqual(self.events, [{
            "event": "error", "message": "Invalid source command JSON."}])
