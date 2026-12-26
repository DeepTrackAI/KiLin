"""Host KíLín's local web interface in a Qt desktop window.

``ChatWindow`` connects a local HTML page to ``ChatBridge`` through Qt's web
channel and routes bridge commands to a separate Python engine process.
``SourceDropView`` forwards local drag-and-drop paths to the page. The engine
owns repository access for inference, model loading, generation, and
conversation storage. A separate read-only worker serves saved references
without blocking the engine's command queue or the Qt event thread.

The page's local-content access to remote URLs is disabled. This setting is
not a network prohibition for the engine, which may download model files.
Stopping an answer requests cooperative cancellation, retaining the engine
and loaded models when cancellation succeeds. If no terminal answer event
arrives within the grace period, the window stops and restarts the engine.
A process-level stop kills the engine, discards queued commands, and starts
a fresh process; it is not a resumable model-generation pause.

Key Features
------------

- **Qt/web bridge**

    Translate JavaScript slot calls into structured engine commands and relay
    event signals back to the page.

- **Local source selection**

    Support native file dialogs and drag-and-drop of local paths.

- **Reference previews**

    Resolve committed citations and read source context on a single worker.

- **Process lifecycle**

    Buffer JSON-line responses and manage launch, stop, restart, and shutdown.

Module Structure
----------------

- ``ChatBridge``

    Expose Qt signals and slots connecting the page to backend commands.

- ``_ReferencePreviewJob``

    Read one authorized citation away from the Qt event thread.

- ``SourceDropView``

    Accept only local files and folders dropped onto the window.

- ``ChatWindow``

    Display the web page while owning one stoppable backend process.

Examples
--------
Start the window through the application entry point rather than constructing
Qt widgets without an application:

>>> import kilin.gui.app
>>> exit_code = kilin.gui.app.main(["kilin"])

"""

from __future__ import annotations

from collections.abc import Callable
import json
from pathlib import Path
import sys

from PySide6.QtCore import (
    QObject,
    QProcess,
    QProcessEnvironment,
    QRectF,
    QRunnable,
    Qt,
    QThreadPool,
    QTimer,
    QUrl,
    Signal,
    Slot,
)
from PySide6.QtGui import (
    QCloseEvent,
    QCursor,
    QDesktopServices,
    QDragEnterEvent,
    QDragMoveEvent,
    QDragLeaveEvent,
    QDropEvent,
    QGuiApplication,
    QIcon,
)
from PySide6.QtWebChannel import QWebChannel
from PySide6.QtWebEngineCore import QWebEngineSettings
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import QFileDialog, QMainWindow, QMenu, QWidget

from kilin._paths import is_linked
from kilin._project_creation import cleanup_stopped_creation
from kilin.conversation_format import (
    conversation_state,
    read_conversation_json,
)
from kilin.plugins._lifecycle import _ensure_runtime
from kilin.project_overview import outline_project
from kilin.gui._outline import overview_data, saved_outline
from kilin.gui._paths import (
    default_workspace_directory,
    saved_workspace_folder,
    standard_workspace_directory,
)
from kilin.gui._reference_preview import (
    _PreviewTurns, _ReferencePreviewCache, _preview_saved_evidence,
)
from kilin.rag import Evidence
from kilin.gui.preferences import (
    BACKEND_CHOICES,
    TERMS_VERSION,
    default_appearance,
    write_defaults,
)

__all__ = [
    "ChatBridge",
    "SourceDropView",
    "ChatWindow",
    "saved_conversation_turns",
]

ROOT = Path(__file__).resolve().parents[2]
# How long Stop waits for the engine to end an answer before restarting it,
# as a last resort for an engine that no longer responds.
CANCEL_GRACE_MS = 30_000
# Let the engine finalize its project on EOF before forceful termination.
SHUTDOWN_GRACE_MS = 3000
ICONS = Path(__file__).resolve().parent / "icons"


class _ReferencePreviewJob(QRunnable):
    """Read a saved citation on the dedicated single preview worker.

    Parameters
    ----------
    root: pathlib.Path
        Captured active project root.
    evidence: Evidence
        Validated evidence selected on the desktop thread.
    cache: _ReferencePreviewCache
        Project-local cache used only by the sequential worker.
    identity: dict[str, object]
        Project, conversation, turn, citation and request identity.
    complete: callable
        Qt signal emitter; delivery to the bridge is queued.

    """

    def __init__(
        self, root: Path, evidence: Evidence,
        cache: _ReferencePreviewCache, identity: dict[str, object],
        complete: Callable[[dict], None],
    ) -> None:
        """Capture the authorized request without reading on the UI thread.

        Parameters
        ----------
        root: pathlib.Path
            Captured active workspace.
        evidence: Evidence
            Immutable saved evidence selected by the bridge.
        cache: _ReferencePreviewCache
            Sequential worker's project-local source cache.
        identity: dict[str, object]
            Correlation fields echoed on success and failure.
        complete: callable
            Queued completion signal emitter.

        """

        super().__init__()
        self._root = root
        self._evidence = evidence
        self._cache = cache
        self._identity = dict(identity)
        self._complete = complete

    def run(self) -> None:
        """Return a correlated preview result without touching GUI state."""

        try:
            preview = _preview_saved_evidence(
                self._cache, self._root, self._evidence,
            )
            result = {"event": "reference_preview", **preview}
        except Exception:
            # Reader-specific failures must not abort the running answer.
            result = {"event": "reference_error",
                      "message": "Could not load reference preview."}
        self._complete({**result, **self._identity})


class _OverviewJob(QRunnable):
    """Read the chats of a project away from the desktop thread.

    Parameters
    ----------
    root: pathlib.Path
        Active project root.
    order: list[str]
        Identifiers of the chats, as the page lists them.
    identity: dict[str, object]
        Project and request number, returned with the result.
    complete: callable
        Qt signal emitter; delivery to the bridge is queued.

    """

    def __init__(
        self, root: Path, order: list[str], identity: dict[str, object],
        complete: Callable[[dict], None],
    ) -> None:
        """Keep the request without reading anything.

        Parameters
        ----------
        root: pathlib.Path
            Active project root.
        order: list[str]
            Identifiers of the chats, as the page lists them.
        identity: dict[str, object]
            Project and request number, returned with the result.
        complete: callable
            Qt signal emitter; delivery to the bridge is queued.

        """

        super().__init__()
        self._root = root
        self._order = order
        self._identity = identity
        self._complete = complete

    def run(self) -> None:
        """Return the overview, or why it could not be made."""

        try:
            result = overview_data(
                outline_project(self._root, order=self._order))
        except Exception as error:
            # A damaged file must not abort a running answer.
            result = {"error": str(error)}
        self._complete({
            "event": "project_overview", **result, **self._identity})


class ChatBridge(QObject):
    """Expose Qt signals and slots connecting the page to backend commands.

    Parameters
    ----------
    parent: QObject | None, optional
        Parent Qt object for the bridge. Defaults to ``None``.

    Attributes
    ----------
    event: Signal(str)
        Serialized engine or desktop event sent back to the web page.
    _reference_ready: Signal(dict)
        Internal queued completion from the single preview worker.
    _overview_ready: Signal(dict)
        Internal queued completion of an overview of the project.
    pathsSelected: Signal(list)
        Local source paths chosen using native dialogs.
    attachmentsSelected: Signal(list)
        Local chat attachment paths chosen in native dialogs.
    folderFilesSelected: Signal(str, str, list)
        Editable folder (outputs or templates), purpose ("add" or the path
        to replace), and the chosen files.
    sourceDropTargetChanged: Signal(str)
        Serialized bounds used to align native source drop targets.
    sourceDragChanged: Signal(bool)
        Whether a local source is being dragged over the drop region.
    appearanceChanged: Signal(str)
        Requested ``system``, ``light``, or ``dark`` appearance mode.
    projectsFolderChosen: Signal(str)
        Folder chosen or confirmed to hold the projects.
    commandRequested: Signal(dict)
        Backend command handed to the window process controller.
    stopRequested: Signal()
        Request to terminate the active engine process.
    answerCancelRequested: Signal()
        Stop was pressed for a running answer.
    project_root: pathlib.Path | None
        Active project root used by desktop file-opening slots, or None.

    Methods
    -------

    **Native dialogs, files, and desktop integration.**

    chooseSources()
        Offer files and folders through one browse control.
    chooseAttachmentFolder()
        Choose one folder for the current chat message.
    chooseAttachmentFiles()
        Choose one or more files for the current chat message.
    chooseFolderFiles(folder, purpose)
        Choose files for ``outputs/`` or ``templates/``.
    folderDropped(folder, paths)
        Offer files dropped on ``outputs`` or ``templates`` to the page.
    editFolder(request_json)
        Add, replace, or delete files in outputs or templates.
    chooseProjectsFolder()
        Choose the folder where KíLín keeps its projects.
    useDefaultProjectsFolder()
        Choose the standard projects folder.
    confirmProjectsFolder()
        Confirm the projects folder in use, as KíLín setup asks.
    acceptTerms(version)
        Record that the user agreed to the terms of use shown in setup.
    requestProjectsFolder()
        Report the projects folder in use and the one saved in Settings.
    setSourceDropTarget(bounds_json)
        Align the native drop region with the visible sources tree.
    openWorkspaceFile(relative_path)
        Open a validated project file in its desktop app.
    copyText(text)
        Put text on the system clipboard for the page's Copy buttons.
    openExternalLink(url)
        Open an approved HTTPS link only after the user clicks it.

    **Preferences and model availability.**

    requestSettings(type_id, workspace)
        Read the existing profile or new-project defaults.
    requestReadiness()
        Ask the backend to check runtime and required model availability.
    installRequiredModels()
        Ask the backend to download all missing default models.
    downloadModel(model_id)
        Download one suggested model only after the user chooses it.
    useInstalledModels()
        Use installed models in place of missing preferred ones.
    applyModelSettings(settings_json)
        Send the JSON-decoded model settings to the backend.
    modelGenerationSettings(request_json)
        Inspect or save a correlated mode-specific sampling record.
    setAppearance(mode)
        Report the page's color mode: system, light, or dark.
    setBackendPreference(backend)
        Save the backend new projects are made with.
    saveAnswerSettings(settings_json)
        Save answer settings to the open project right away.

    **Projects and source management.**

    previewSources(sources_json, extensions_json, ...)
        Scan selected roots without copying them.
    openProject(sources_json, type_id, workspace, ...)
        Request exclusive new-project creation in the backend process.
    checkProjectSources(sources_json)
        Ask what adding these sources would copy, before adding.
    addProjectSources(sources_json, decisions_json)
        Import sources after the user confirmed the check.
    removeProjectSources(paths_json)
        Delete confirmed workspace source copies and reindex.
    syncProjectSources(decisions_json)
        Apply the user's choice for each changed source and reindex.
    sourceOrganization(request_json)
        Forward a correlated semantic source command to the engine.
    renameProject(name)
        Ask the backend to rename the active project directory.
    listSavedProjects(workspace)
        List recognized saved projects without loading their models.
    resumeProject(directory)
        Open a saved project without changing its source snapshot.
    resumeProjectConversation(directory, conversation_id)
        Reopen a project at the exact conversation active before a stop.
    closeProject()
        Release models when the user chooses a different project.
    deleteProject(directory)
        Move a closed project into the deleted folder beside it.
    applyIndexingSettings(settings_json)
        Save the open project's indexing settings and rebuild its index.
    saveSourceCardSettings(settings_json)
        Save the source-card policy and both model configurations.
    regenerateSourceCards()
        Regenerate source cards without rebuilding passage indexes.

    **Answering and conversation management.**

    askQuestion(question, effort, settings_json)
        Request one answer with the current conversation settings.
    regenerateAnswer(turn_uuid, effort, settings_json)
        Request another answer to the last question, in place of this one.
    requestRegeneration(request_json)
        Ask the core whether the last answer can be regenerated.
    requestOutline(request_json)
        Ask the core for the outline of the open conversation.
    requestOverview(request_json)
        Read the outlines of all chats of the project.
    choosePlan(choice)
        Answer a tool plan that waits for the user's choice.
    previewReference(conversation_id, turn_uuid, turn_index, citation,
                          request_id)
        Request an authorized saved citation on the independent worker.
    newConversation()
        Open an unused empty conversation, creating one if needed.
    branchConversation(turn_count)
        Branch the active conversation, keeping its first turns.
    viewConversation(conversation_id)
        Show a saved conversation read-only while an answer is generated.
    selectConversation(conversation_id)
        Open a saved conversation without reloading project resources.
    renameConversation(conversation_id, name)
        Rename a saved conversation in the project catalog.
    deleteConversation(conversation_id)
        Archive a conversation and remove it from the visible catalog.
    cancelAnswer()
        Stop the running answer while the engine and models stay loaded.
    stopOperation()
        Terminate the active backend process immediately.

    **Setting descriptions.**

    requestSettingsInfo()
        Request shared metadata independently of projects and models.

    **Project behavior.**

    requestProjectBehavior()
        Request editable project-wide and intent configuration.
    requestConversationFeedback(project)
        Request revisioned feedback for the active project.
    saveMessageFeedback(request_json)
        Forward a validated feedback write to the backend engine.
    changeRemembered(request_json)
        Remember a message, change or remove what KíLín remembers, or keep a
        chat out of the project overview.
    requestMemoryMessages(project, offset)
        Inspect saved messages and their current memory status.
    requestMemorySummaries(project, request_json)
        Request current remembered summaries from conversation traces.
    setMemoryExclusion(request_json)
        Exclude or restore one message without changing its rating.
    requestMemoryStatus(project)
        Query stored memory-index counts for the active project.
    syncConversationMemory(project)
        Request manual synchronization of the derived memory index.
    saveProjectBehavior(project, scope, intent_id, ...)
        Submit one revision-checked project behavior editor.

    **Application plugins and project tool settings.**

    choosePluginPath(kind)
        Select a tool package folder or project-type JSON file.
    managePlugins(request_json)
        Forward a correlated application-level plugin management request.
    applicationVersion()
        Return the executing application version.
    requestVersions(request_id)
        Request the complete version inventory and active project origin.
    requestToolSettings()
        Ask for the open project's tools and their settings.
    saveToolSettings(name, settings_json)
        Save one tool's settings for the open project.

    Notes
    -----
    Slots preserve JavaScript-facing camelCase names. They primarily decode
    JSON and emit commands; model and filesystem policy is enforced in the
    engine. Invalid JSON may propagate from decoding rather than becoming a
    frontend error here.

    """

    event = Signal(str)
    _reference_ready = Signal(dict)
    _overview_ready = Signal(dict)
    pathsSelected = Signal(list)
    attachmentsSelected = Signal(list)
    folderFilesSelected = Signal(str, str, list)
    commandRequested = Signal(dict)
    stopRequested = Signal()
    answerCancelRequested = Signal()
    sourceDropTargetChanged = Signal(str)
    sourceDragChanged = Signal(bool)
    appearanceChanged = Signal(str)
    projectsFolderChosen = Signal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        """Keep the project identity and its displayed evidence snapshots.

        Parameters
        ----------
        parent: QObject | None, optional
            Optional parent Qt widget. Defaults to ``None``.

        """

        super().__init__(parent)
        self.project_root: Path | None = None
        self._preview_turns = _PreviewTurns()
        self._preview_cache = _ReferencePreviewCache()
        self._preview_pool = QThreadPool(self)
        self._preview_pool.setMaxThreadCount(1)
        self._preview_request: dict[str, object] | None = None
        self._reference_ready.connect(
            self._deliver_reference, Qt.ConnectionType.QueuedConnection,
        )
        self._overview_pool = QThreadPool(self)
        self._overview_pool.setMaxThreadCount(1)
        self._overview_request: dict[str, object] | None = None
        self._overview_ready.connect(
            self._deliver_overview, Qt.ConnectionType.QueuedConnection,
        )

    def _invalidate_reference(self) -> None:
        """Discard queued requests and ignore any running request's reply."""

        self._preview_request = None
        self._preview_pool.clear()

    def _clear_reference_project(self) -> None:
        """Release displayed evidence and detach the old project cache."""

        self._invalidate_reference()
        self._preview_turns = _PreviewTurns()
        # A running job keeps its old cache; never clear it across threads.
        self._preview_cache = _ReferencePreviewCache()
        self.project_root = None

    def _shutdown_reference_previews(self) -> None:
        """Join the current readers after invalidating the project."""

        self._preview_pool.waitForDone()
        self._overview_pool.clear()
        self._overview_pool.waitForDone()

    def _capture_reference_event(self, event: dict) -> None:
        """Retain committed evidence already delivered to the desktop.

        Parameters
        ----------
        event: dict
            Trusted engine event, before forwarding it to the browser.

        """

        name = event.get("event")
        if name == "opened":
            self._clear_reference_project()
            self.project_root = Path(event["project"])
        if name in ("opened", "conversation_opened"):
            self._invalidate_reference()
            self._preview_turns = _PreviewTurns()
            self._preview_turns.set_active(
                event["active_conversation_id"], event["turns"],
            )
        elif name == "answered":
            self._preview_turns.append_active(event["turn"])
        elif name == "conversations":
            # Catalog-only events must not silently rebind old turns.
            if (event.get("active_conversation_id")
                    != self._preview_turns.active_id):
                self._invalidate_reference()
                self._preview_turns = _PreviewTurns()
        elif name == "conversation_delete_started":
            if event.get("conversation_id") == self._preview_turns.viewed_id:
                self._invalidate_reference()
                self._preview_turns.set_viewed("", None)

    @Slot(dict)
    def _deliver_reference(self, result: dict) -> None:
        """Forward only the latest request's correlated result.

        Parameters
        ----------
        result: dict
            Worker result or preview-local error with request identity.

        """

        request = self._preview_request
        if request is None or any(result.get(key) != value
                                  for key, value in request.items()):
            return
        self._preview_request = None
        self.event.emit(json.dumps(result))

    @Slot(dict)
    def _deliver_overview(self, result: dict) -> None:
        """Forward the overview that was asked for last.

        Parameters
        ----------
        result: dict
            Event of the worker, with the project and number of its request.

        """

        request = self._overview_request
        if request is None or any(
                result.get(key) != value for key, value in request.items()):
            return
        self._overview_request = None
        self.event.emit(json.dumps(result))

    @Slot()
    def chooseSources(self) -> None:
        """Offer files and folders through one browse control."""

        menu = QMenu()
        folder = menu.addAction("Choose a folder…")
        files = menu.addAction("Choose files…")
        chosen = menu.exec(QCursor.pos())
        if chosen == folder:
            self._choose_folder()
        elif chosen == files:
            self._choose_files()

    def _choose_folder(self) -> None:
        """Show the native folder picker on the GUI thread."""

        path = QFileDialog.getExistingDirectory(None, "Choose project folder")
        if path:
            self.pathsSelected.emit([path])

    def _choose_files(self) -> None:
        """Add one or more individual files."""

        paths, _ = QFileDialog.getOpenFileNames(None, "Choose source files")
        if paths:
            self.pathsSelected.emit(paths)

    @Slot()
    def chooseAttachmentFolder(self) -> None:
        """Choose one folder for the current chat message."""

        path = QFileDialog.getExistingDirectory(None, "Attach folder")
        if path:
            self.attachmentsSelected.emit([path])

    @Slot()
    def chooseAttachmentFiles(self) -> None:
        """Choose one or more files for the current chat message."""

        paths, _ = QFileDialog.getOpenFileNames(None, "Attach files")
        if paths:
            self.attachmentsSelected.emit(paths)

    @Slot(str, str)
    def chooseFolderFiles(self, folder: str, purpose: str) -> None:
        """Choose files for ``outputs/`` or ``templates/``.

        ``purpose`` is ``"add"`` (any number of files) or a path to replace
        (one file); folder and purpose are echoed back with the paths.

        Parameters
        ----------
        folder: str
            Workspace-relative directory whose files are requested.
        purpose: str
            Reason for choosing the files, supplied to the page.

        """

        if purpose == "add":
            paths, _ = QFileDialog.getOpenFileNames(None, f"Add to {folder}")
        else:
            path, _ = QFileDialog.getOpenFileName(None, "Replace with")
            paths = [path] if path else []
        if paths:
            self.folderFilesSelected.emit(folder, purpose, paths)

    @Slot(str, list)
    def folderDropped(self, folder: str, paths: list) -> None:
        """Offer files dropped on ``outputs`` or ``templates`` to the page.

        Parameters
        ----------
        folder: str
            Target workspace folder for the incoming files.
        paths: list
            Local file paths that were dropped on the folder.

        """

        self.folderFilesSelected.emit(folder, "add", paths)

    @Slot(str)
    def editFolder(self, request_json: str) -> None:
        """Edit entries within the user-editable workspace directories.

        Parameters
        ----------
        request_json: str
            JSON command specifying the folder and requested edit.

        """

        request = json.loads(request_json)
        self.commandRequested.emit({**request, "action": "edit_folder"})

    @Slot()
    def chooseProjectsFolder(self) -> None:
        """Choose the folder where KíLín keeps its projects."""

        path = QFileDialog.getExistingDirectory(
            None, "Choose where KíLín keeps projects"
        )
        if path:
            self.projectsFolderChosen.emit(path)
        else:
            self.event.emit(json.dumps({
                "event": "projects_folder_cancelled",
            }))

    @Slot()
    def useDefaultProjectsFolder(self) -> None:
        """Choose the standard projects folder.

        Notes
        -----
        The standard folder is saved by its path, like a folder chosen with
        Browse, so choosing it also confirms it in KíLín setup.

        """

        try:
            folder = str(standard_workspace_directory())
        except ValueError as error:
            self.event.emit(
                json.dumps({
                    "event": "projects_folder_failed",
                    "message": str(error),
                })
            )
            return
        self.projectsFolderChosen.emit(folder)

    @Slot()
    def confirmProjectsFolder(self) -> None:
        """Confirm the projects folder in use, as KíLín setup asks."""

        try:
            folder = str(default_workspace_directory())
        except ValueError as error:
            self.event.emit(
                json.dumps({
                    "event": "projects_folder_failed",
                    "message": str(error),
                })
            )
            return
        self.projectsFolderChosen.emit(folder)

    @Slot(str)
    def acceptTerms(self, version: str) -> None:
        """Record that the user agreed to the terms of use shown in setup.

        Parameters
        ----------
        version: str
            Version of the terms the page showed. Only the current
            ``TERMS_VERSION`` is saved; an outdated version is rejected.

        Notes
        -----
        Qt acknowledges successful persistence before requesting readiness.
        Failures are reported to the welcome dialog for user-controlled retry.

        """

        if version != TERMS_VERSION:
            self.event.emit(json.dumps({
                "event": "terms_acceptance_failed",
                "version": version,
                "reason": "outdated_version",
                "current_version": TERMS_VERSION,
                "message": (
                    "The terms of use have changed. Review the current "
                    "version and accept it again."
                ),
            }))
            return
        try:
            write_defaults({"terms_accepted": version})
        except (OSError, ValueError) as error:
            self.event.emit(json.dumps({
                "event": "terms_acceptance_failed",
                "version": version,
                "reason": "save_failed",
                "message": f"Could not save the agreement: {error}",
            }))
            return
        self.event.emit(json.dumps({
            "event": "terms_acceptance_saved",
            "version": version,
        }))
        self.commandRequested.emit({"action": "readiness"})

    @Slot()
    def requestProjectsFolder(self) -> None:
        """Report the projects folder in use and the one saved in Settings.

        Notes
        -----
        Sends ``projects_folder`` with the effective, standard, and saved
        folders; ``missing`` reports an unavailable saved folder. No
        project is moved or selected without user confirmation.

        """

        try:
            folder = str(default_workspace_directory())
            standard = str(standard_workspace_directory())
        except ValueError as error:
            self.event.emit(
                json.dumps({"event": "error", "message": str(error)})
            )
            return
        saved = saved_workspace_folder()
        self.event.emit(
            json.dumps(
                {
                    "event": "projects_folder",
                    "folder": folder,
                    "standard": standard,
                    "saved": saved,
                    "missing": bool(saved)
                    and not Path(saved).expanduser().is_dir(),
                }
            )
        )

    @Slot(str, str)
    def requestSettings(self, type_id: str, workspace: str) -> None:
        """Read the existing profile or new-project defaults.

        ``workspace`` is blank when the user is preparing a new project.

        Parameters
        ----------
        type_id: str
            Project category string forwarded to the backend engine.
        workspace: str
            Workspace path string, possibly empty when the engine should
            discover or allocate a default.

        """

        self.commandRequested.emit(
            {"action": "settings", "type_id": type_id, "workspace": workspace}
        )

    @Slot()
    def requestReadiness(self) -> None:
        """Ask the backend to check runtime and required model availability."""

        self.commandRequested.emit({"action": "readiness"})

    @Slot()
    def installRequiredModels(self) -> None:
        """Ask the backend to download all missing default models."""

        self.commandRequested.emit({"action": "install_required_models"})

    @Slot(str)
    def downloadModel(self, model_id: str) -> None:
        """Download one suggested model only after the user chooses it.

        Parameters
        ----------
        model_id: str
            Catalog model identifier forwarded for explicit download.

        """

        self.commandRequested.emit(
            {"action": "download_model", "model_id": model_id}
        )

    @Slot(str, str, int, str)
    def previewSources(
        self,
        sources_json: str,
        extensions_json: str,
        max_file_bytes: int,
        workspace: str,
    ) -> None:
        """Scan selected roots without copying them.

        The source and extension lists arrive as JSON from the web page.

        Parameters
        ----------
        sources_json: str
            JSON-encoded list of source-path strings from the web page.
        extensions_json: str
            JSON-encoded list of literal source filename suffixes.
        max_file_bytes: int
            File-size selection limit in bytes forwarded to source preview.
        workspace: str
            Workspace path string, possibly empty when the engine should
            discover or allocate a default.

        Raises
        ------
        json.JSONDecodeError
            If a supplied JSON string cannot be decoded.

        Notes
        -----
        Decoding and signal emission occur in the GUI process. The engine
        performs the operation later. The openProject slot separately emits an
        error for a decoded source value that is not a list of strings.

        """

        self.commandRequested.emit(
            {
                "action": "preview",
                "sources": json.loads(sources_json),
                "extensions": json.loads(extensions_json),
                "max_file_bytes": max_file_bytes,
                "workspace": workspace,
            }
        )

    @Slot(str, str, str, str, str)
    def openProject(
        self,
        sources_json: str,
        type_id: str,
        workspace: str,
        selected_json: str,
        settings_json: str,
    ) -> None:
        """Request exclusive new-project creation in the backend process.

        An occupied explicit destination produces workspace_conflict, not an
        implicit reopen. resumeProject is the separate existing-project action.

        Parameters
        ----------
        sources_json: str
            JSON-encoded list of source-path strings from the web page.
        type_id: str
            Project category string forwarded to the backend engine.
        workspace: str
            Workspace path string, possibly empty when the engine should
            discover or allocate a default.
        selected_json: str
            JSON-encoded mapping from original source paths to selected
            relative files.
        settings_json: str
            JSON-encoded profile or generation-settings dictionary for the
            requested operation.

        Raises
        ------
        json.JSONDecodeError
            If a supplied JSON string cannot be decoded.

        Notes
        -----
        Decoding and signal emission occur in the GUI process. The engine
        performs the operation later. The openProject slot separately emits an
        error for a decoded source value that is not a list of strings.

        """

        sources = json.loads(sources_json)
        if not isinstance(sources, list) or not all(
            isinstance(path, str) for path in sources
        ):
            self.event.emit(
                json.dumps({"event": "error", "message": "Invalid sources."})
            )
            return
        self.commandRequested.emit(
            {
                "action": "open",
                "sources": sources,
                "type_id": type_id,
                "workspace": workspace,
                "selected_files": json.loads(selected_json),
                "settings": json.loads(settings_json),
            }
        )

    @Slot(str, str, str)
    def askQuestion(
        self, question: str, effort: str, settings_json: str
    ) -> None:
        """Request one answer with the current conversation settings.

        These settings affect generation but do not change profile.ini or the
        saved retrieval indexes.

        Parameters
        ----------
        question: str
            User question forwarded to the loaded RAG session.
        effort: str
            Light, instant, lagom, thorough, or deep GUI effort preset.
        settings_json: str
            JSON-encoded profile or generation-settings dictionary for the
            requested operation.

        Raises
        ------
        json.JSONDecodeError
            If a supplied JSON string cannot be decoded.

        Notes
        -----
        Decoding and signal emission occur in the GUI process. The engine
        performs the operation later. The openProject slot separately emits an
        error for a decoded source value that is not a list of strings.

        """

        self.commandRequested.emit(
            {
                "action": "ask",
                "question": question,
                "effort": effort,
                "generation_settings": json.loads(settings_json),
            }
        )

    @Slot(str, str, str)
    def regenerateAnswer(
        self, turn_uuid: str, effort: str, settings_json: str
    ) -> None:
        """Request another answer to the last question of the open chat.

        Parameters
        ----------
        turn_uuid: str
            Identity of the answer that is replaced.
        effort: str
            Effort chosen in the question box, as for ``askQuestion``.
        settings_json: str
            JSON-encoded answer settings, as for ``askQuestion``.

        Raises
        ------
        json.JSONDecodeError
            If the settings cannot be decoded.

        """

        self.commandRequested.emit(
            {
                "action": "regenerate",
                "turn_uuid": turn_uuid,
                "effort": effort,
                "generation_settings": json.loads(settings_json),
            }
        )

    @Slot(str)
    def requestRegeneration(self, request_json: str) -> None:
        """Ask the core whether the last answer can be regenerated.

        Parameters
        ----------
        request_json: str
            Serialized project and chat identity, chosen effort and request
            number.

        """

        self.commandRequested.emit({
            "action": "regeneration",
            "request": json.loads(request_json),
        })

    @Slot(str)
    def requestOutline(self, request_json: str) -> None:
        """Ask the core for the outline of the open conversation.

        Parameters
        ----------
        request_json: str
            Serialized project and chat identity, and request number.

        """

        self.commandRequested.emit({
            "action": "outline", "request": json.loads(request_json),
        })

    @Slot(str)
    def requestOverview(self, request_json: str) -> None:
        """Read the outlines of all chats of the project.

        Parameters
        ----------
        request_json: str
            Serialized project identity, order of the chats, and request
            number.

        Notes
        -----
        The saved files are read here, on a worker, and not by the engine,
        which can be busy with an answer. Emits ``project_overview`` for the
        latest request.

        """

        request = json.loads(request_json)
        identity = {key: request.get(key) for key in ("project",
                                                      "request_id")}
        self._overview_request = identity
        self._overview_pool.clear()
        if self.project_root is None or (
                identity["project"] != str(self.project_root)):
            self._deliver_overview({
                "event": "project_overview", **identity,
                "error": "The project is not open."})
            return
        self._overview_pool.start(_OverviewJob(
            self.project_root, request.get("order") or [], identity,
            self._overview_ready.emit,
        ))

    @Slot()
    def useInstalledModels(self) -> None:
        """Use installed models in place of missing preferred ones."""

        self.commandRequested.emit({"action": "use_installed_models"})

    @Slot(str)
    def choosePlan(self, choice: str) -> None:
        """Answer a tool plan that waits for the user's choice.

        Parameters
        ----------
        choice: str
            ``continue``, ``quick``, or ``cancel`` for a plan, or
            ``option:<index>`` for a tool's question; the engine treats any
            other value as cancel.

        Notes
        -----
        The engine reads this command while the answer that proposed the
        plan is still running.

        """

        self.commandRequested.emit({"action": "plan_choice", "choice": choice})

    @Slot(str, str, int, int, int)
    def previewReference(
        self, conversation_id: str, turn_uuid: str, turn_index: int,
        citation: int, request_id: int,
    ) -> None:
        """Request a source preview without entering the engine queue.

        Parameters
        ----------
        conversation_id: str
            Active or separately viewed registered conversation ID.
        turn_uuid: str
            UUID of the committed turn shown in that conversation.
        turn_index: int
            Zero-based position of that exact saved turn.
        citation: int
            Original one-based citation number in the saved evidence.
        request_id: int
            Browser-generated correlation ID for this particular click.

        """

        self._invalidate_reference()
        root = self.project_root
        identity = {
            "project": str(root) if root is not None else "",
            "conversation_id": conversation_id, "turn_uuid": turn_uuid,
            "turn_index": turn_index, "citation": citation,
            "request_id": request_id,
        }
        self._preview_request = identity
        try:
            if root is None or type(request_id) is not int or request_id < 1:
                raise ValueError("Reference not found.")
            evidence = self._preview_turns.evidence(
                conversation_id, turn_uuid, turn_index, citation,
            )
        except (KeyError, TypeError, ValueError):
            self._deliver_reference({
                "event": "reference_error", "message": "Reference not found.",
                **identity,
            })
            return
        self._preview_pool.start(_ReferencePreviewJob(
            root, evidence, self._preview_cache, identity,
            self._reference_ready.emit,
        ))

    @Slot()
    def newConversation(self) -> None:
        """Open an unused empty conversation, creating one if needed."""

        self.commandRequested.emit({"action": "new_conversation"})

    @Slot(int)
    def branchConversation(self, turn_count: int) -> None:
        """Branch the active conversation, keeping its first turns.

        Parameters
        ----------
        turn_count: int
            Number of saved turns the branch keeps.

        """

        self.commandRequested.emit(
            {"action": "branch_conversation", "turn_count": turn_count}
        )

    @Slot(str)
    def viewConversation(self, conversation_id: str) -> None:
        """Show a saved conversation read-only while an answer is generated.

        Parameters
        ----------
        conversation_id: str
            Saved conversation to read.

        Notes
        -----
        The engine is busy answering, so the conversation file is read here,
        without the engine. Emits ``conversation_viewed`` with its saved
        turns and their outline, or with ``turns`` None when it cannot be
        read.

        """

        turns = (
            None if self.project_root is None
            else saved_conversation_turns(self.project_root, conversation_id)
        )
        self._invalidate_reference()
        try:
            self._preview_turns.set_viewed(conversation_id, turns)
        except (KeyError, TypeError, ValueError):
            turns = None
            self._preview_turns.set_viewed("", None)
        # Not an ``error`` event, which would end the running answer.
        self.event.emit(
            json.dumps(
                {
                    "event": "conversation_viewed",
                    "conversation_id": conversation_id,
                    "turns": turns,
                    "outline": (
                        None if self.project_root is None
                        else saved_outline(self.project_root, turns)
                    ),
                }
            )
        )

    @Slot(str)
    def selectConversation(self, conversation_id: str) -> None:
        """Open a saved conversation without reloading project resources.

        Parameters
        ----------
        conversation_id: str
            Registered conversation identifier forwarded to the engine.

        """

        self.commandRequested.emit(
            {
                "action": "select_conversation",
                "conversation_id": conversation_id,
            }
        )

    @Slot(str, str)
    def renameConversation(self, conversation_id: str, name: str) -> None:
        """Rename a saved conversation in the project catalog.

        Parameters
        ----------
        conversation_id: str
            Registered conversation identifier forwarded to the engine.
        name: str
            Requested conversation display name, validated by the backend
            store.

        """

        self.commandRequested.emit(
            {
                "action": "rename_conversation",
                "conversation_id": conversation_id,
                "name": name,
            }
        )

    @Slot(str)
    def deleteConversation(self, conversation_id: str) -> None:
        """Archive a conversation and remove it from the visible catalog.

        Parameters
        ----------
        conversation_id: str
            Identifier of the saved conversation.

        """

        self.commandRequested.emit(
            {
                "action": "delete_conversation",
                "conversation_id": conversation_id,
            }
        )

    @Slot(str)
    def modelGenerationSettings(self, request_json: str) -> None:
        """Forward one correlated model-generation editor request.

        Parameters
        ----------
        request_json: str
            JSON request containing identity, operation and sparse edits.

        """

        self.commandRequested.emit({
            "action": "model_generation_settings",
            "request": json.loads(request_json),
        })

    @Slot(str)
    def applyModelSettings(self, settings_json: str) -> None:
        """Send the JSON-decoded model settings to the backend.

        Parameters
        ----------
        settings_json: str
            JSON object containing the selected model settings.

        """

        self.commandRequested.emit(
            {"action": "apply_models", "settings": json.loads(settings_json)}
        )

    @Slot(str)
    def setAppearance(self, mode: str) -> None:
        """Report the page's color mode: system, light, or dark.

        Parameters
        ----------
        mode: str
            Appearance or operating mode selected by the page.

        """

        self.appearanceChanged.emit(mode)

    @Slot(str)
    def setBackendPreference(self, backend: str) -> None:
        """Persist a new-project backend and refresh setup after success.

        Parameters
        ----------
        backend: str
            ``auto``, ``mlx``, or ``torch``; anything else is ignored.

        Notes
        -----
        Qt owns preference writes. A failed write must not update readiness
        or leave the page believing an uncommitted backend was saved.

        """

        if backend not in BACKEND_CHOICES:
            return
        try:
            write_defaults({"backend": backend})
        except (OSError, ValueError) as error:
            self.event.emit(json.dumps({
                "event": "backend_preference_failed",
                "backend": backend,
                "message": f"Could not save the backend preference: {error}",
            }))
            return
        self.event.emit(json.dumps({
            "event": "backend_preference_saved", "backend": backend,
        }))
        self.commandRequested.emit({"action": "readiness"})

    @Slot(str)
    def setSourceDropTarget(self, bounds_json: str) -> None:
        """Align the native drop region with the visible sources tree.

        Parameters
        ----------
        bounds_json: str
            JSON bounds supplied by the web page.

        """

        self.sourceDropTargetChanged.emit(bounds_json)

    @Slot(str)
    def checkProjectSources(self, sources_json: str) -> None:
        """Ask what adding these sources would copy, before adding.

        Parameters
        ----------
        sources_json: str
            JSON-encoded source paths dropped or chosen in the page.

        """

        self.commandRequested.emit(
            {
                "action": "check_sources",
                "sources": json.loads(sources_json),
            }
        )

    @Slot(str)
    def saveAnswerSettings(self, settings_json: str) -> None:
        """Submit a correlated answer-settings save to the engine.

        Parameters
        ----------
        settings_json: str
            JSON settings object, or a GUI request envelope containing
            ``settings``, ``request_id``, and ``project``. The envelope
            permits matching asynchronous acknowledgements to the project.

        """

        payload = json.loads(settings_json)
        command = {"action": "save_answer_settings", "settings": payload}
        if isinstance(payload, dict) and "request_id" in payload:
            command = {
                "action": "save_answer_settings",
                "settings": payload.get("settings"),
                "request_id": payload["request_id"],
                "project": payload.get("project"),
            }
        self.commandRequested.emit(command)

    @Slot()
    def requestSettingsInfo(self) -> None:
        """Request core- and tool-owned setting descriptions."""

        self.commandRequested.emit({"action": "settings_info"})

    @Slot()
    def requestProjectBehavior(self) -> None:
        """Request project-wide and individual intent settings."""

        self.commandRequested.emit({"action": "project_behavior"})

    @Slot(str)
    def requestConversationFeedback(self, project: str) -> None:
        """Request feedback for one explicitly named open project.

        Parameters
        ----------
        project: str
            Frontend's currently displayed workspace identity.

        """

        self.commandRequested.emit({
            "action": "conversation_feedback", "project": project,
        })

    @Slot(str)
    def saveMessageFeedback(self, request_json: str) -> None:
        """Forward a message rating to the validated core store.

        Parameters
        ----------
        request_json: str
            Serialized feedback request with revision and target identity.

        """

        self.commandRequested.emit({
            "action": "save_message_feedback",
            "request": json.loads(request_json),
        })

    @Slot(str)
    def changeRemembered(self, request_json: str) -> None:
        """Forward a change of what KíLín remembers, or about a chat.

        Parameters
        ----------
        request_json: str
            Serialized project, chat, operation, revision and request number.
            For an entry also its message and its position there.

        """

        self.commandRequested.emit({
            "action": "change_remembered",
            "request": json.loads(request_json),
        })

    @Slot(str, int)
    def requestMemoryMessages(self, project: str, offset: int) -> None:
        """Inspect project memory without loading embeddings.

        Parameters
        ----------
        project: str
            Currently displayed project identity.
        offset: int
            Zero-based page offset.

        """

        self.commandRequested.emit({
            "action": "memory_messages", "project": project,
            "offset": offset,
        })

    @Slot(str, str)
    def requestMemorySummaries(
        self, project: str, request_json: str
    ) -> None:
        """Request current remembered summaries from conversation traces.

        Parameters
        ----------
        project: str
            Currently displayed project identity.
        request_json: str
            Correlated remembered-message origin references.

        """

        self.commandRequested.emit({
            "action": "memory_summaries", "project": project,
            "request": json.loads(request_json),
        })

    @Slot(str)
    def setMemoryExclusion(self, request_json: str) -> None:
        """Forward a revision-checked exclusion update to the core.

        Parameters
        ----------
        request_json: str
            Serialized exclusion envelope.

        """

        self.commandRequested.emit({
            "action": "set_memory_exclusion",
            "request": json.loads(request_json),
        })

    @Slot(str)
    def requestMemoryStatus(self, project: str) -> None:
        """Read stored memory-index counts without running embeddings.

        Parameters
        ----------
        project: str
            Frontend's currently displayed workspace identity.

        """

        self.commandRequested.emit({
            "action": "memory_status", "project": project,
        })

    @Slot(str)
    def syncConversationMemory(self, project: str) -> None:
        """Request explicit project-local memory synchronization.

        Parameters
        ----------
        project: str
            Frontend's currently displayed workspace identity.

        """

        self.commandRequested.emit({
            "action": "sync_memory_index", "project": project,
        })

    @Slot(str, str, str, str, str, int)
    def saveProjectBehavior(
        self, project: str, scope: str, intent_id: str,
        values_json: str, revision: str, request_id: int,
    ) -> None:
        """Submit a revision-checked project behavior editor.

        Parameters
        ----------
        project: str
            Open project path captured by the page.
        scope: str
            ``global``, ``intent``, ``capabilities``, ``memory``, or
            ``intent_memory`` editor.
        intent_id: str
            Intent ID, empty for global or indexing settings.
        values_json: str
            JSON object with the editor's complete settings.
        revision: str
            Last acknowledged project behavior revision.
        request_id: int
            Frontend sequence number for matching the acknowledgement.

        """

        self.commandRequested.emit({
            "action": "save_project_behavior", "project": project,
            "scope": scope, "intent_id": intent_id or None,
            "values": json.loads(values_json), "revision": revision,
            "request_id": request_id,
        })

    @Slot(str, result=str)
    def choosePluginPath(self, kind: str) -> str:
        """Select a candidate without importing or installing its code.

        Parameters
        ----------
        kind: str
            Tool package folder or project_type JSON file.

        Returns
        -------
        str
            Selected source path, or an empty string on cancellation.

        """

        if kind == "tool":
            return QFileDialog.getExistingDirectory(
                None, "Choose a tool package folder"
            )
        if kind == "project_type":
            path, _ = QFileDialog.getOpenFileName(
                None, "Choose a project type", "", "JSON files (*.json)"
            )
            return path
        return ""

    @Slot(str)
    def managePlugins(self, request_json: str) -> None:
        """Forward one plugin management request to the engine.

        Parameters
        ----------
        request_json: str
            JSON request envelope with its operation and explicit trust.

        """

        self.commandRequested.emit({
            "action": "plugin_management",
            "request": json.loads(request_json),
        })

    @Slot(result=str)
    def applicationVersion(self) -> str:
        """Return the application version without initializing catalogs.

        Returns
        -------
        str
            Authoritative version of the executing KíLín application.

        """

        import kilin

        return kilin.__version__

    @Slot(str)
    def requestVersions(self, request_id: str) -> None:
        """Forward a read-only version report request to the engine.

        Parameters
        ----------
        request_id: str
            Frontend correlation identifier.

        """

        self.commandRequested.emit({
            "action": "versions", "request_id": request_id,
        })

    @Slot()
    def requestToolSettings(self) -> None:
        """Ask for the open project's tools and their settings."""

        self.commandRequested.emit({"action": "tool_settings"})

    @Slot(str, str)
    def saveToolSettings(self, name: str, settings_json: str) -> None:
        """Save one tool's settings for the open project.

        Parameters
        ----------
        name: str
            Tool the project type uses.
        settings_json: str
            JSON object of the tool's changeable settings.

        """

        self.commandRequested.emit(
            {
                "action": "save_tool_settings",
                "tool": name,
                "settings": json.loads(settings_json),
            }
        )

    @Slot(str, str)
    def addProjectSources(
        self, sources_json: str, decisions_json: str
    ) -> None:
        """Import sources after the user confirmed the check.

        Parameters
        ----------
        sources_json: str
            JSON-encoded source paths selected in the page.
        decisions_json: str
            JSON object of sync actions for copies already in the project.

        """

        self.commandRequested.emit(
            {
                "action": "add_project_sources",
                "sources": json.loads(sources_json),
                "decisions": json.loads(decisions_json),
            }
        )

    @Slot(str)
    def removeProjectSources(self, paths_json: str) -> None:
        """Delete confirmed workspace source copies and reindex.

        Parameters
        ----------
        paths_json: str
            JSON-encoded paths selected in the page.

        """

        self.commandRequested.emit(
            {
                "action": "remove_project_sources",
                "paths": json.loads(paths_json),
            }
        )

    @Slot(str)
    def syncProjectSources(self, decisions_json: str) -> None:
        """Apply the user's choice for each changed source and reindex.

        Parameters
        ----------
        decisions_json: str
            JSON object mapping ``sources/`` paths to sync actions.

        """

        self.commandRequested.emit(
            {
                "action": "sync_sources",
                "decisions": json.loads(decisions_json),
            }
        )

    @Slot(str)
    def sourceOrganization(self, request_json: str) -> None:
        """Forward semantic source commands without interpreting edits.

        Parameters
        ----------
        request_json: str
            JSON-encoded project-bound command from the editor.

        """
        try:
            request = json.loads(request_json)
        except (ValueError, TypeError):
            self.event.emit(json.dumps({
                "event": "error", "message": "Invalid source command JSON.",
            }))
            return
        self.commandRequested.emit({
            "action": "source_organization", "request": request,
        })

    @Slot(str)
    def renameProject(self, name: str) -> None:
        """Ask the backend to rename the active project directory.

        Parameters
        ----------
        name: str
            Filename or project name to use.

        """

        self.commandRequested.emit({"action": "rename_project", "name": name})

    @Slot(str)
    def openWorkspaceFile(self, relative_path: str) -> None:
        """Open one validated project file with its desktop application.

        Parameters
        ----------
        relative_path: str
            Path relative to the active workspace.

        """

        if self.project_root is None:
            return
        try:
            root = self.project_root.resolve(strict=True)
            path = (root / relative_path).resolve(strict=True)
            if not path.is_file() or not path.is_relative_to(root):
                raise ValueError("File is outside the open project.")
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))
        except (OSError, ValueError):
            self.event.emit(
                json.dumps(
                    {
                        "event": "error",
                        "message": "Could not open that project file.",
                    }
                )
            )

    @Slot(str)
    def copyText(self, text: str) -> None:
        """Put text on the system clipboard for the page's Copy buttons.

        Qt WebEngine does not let the page write to the clipboard itself.

        Parameters
        ----------
        text: str
            Text to copy.

        """

        QGuiApplication.clipboard().setText(text)

    @Slot(str)
    def listSavedProjects(self, workspace: str) -> None:
        """List recognized saved projects without loading their models.

        Parameters
        ----------
        workspace: str
            Explicit workspace path, or an empty string to discover saved
            projects in the engine workspace root.

        """

        self.commandRequested.emit(
            {"action": "saved_projects", "workspace": workspace}
        )

    @Slot(str)
    def resumeProject(self, directory: str) -> None:
        """Open a saved project without changing its source snapshot.

        Parameters
        ----------
        directory: str
            Folder containing the saved KíLín profile.ini.

        """

        self.commandRequested.emit({"action": "resume", "project": directory})

    @Slot(str, str)
    def resumeProjectConversation(
        self,
        directory: str,
        conversation_id: str,
    ) -> None:
        """Reopen a project at the exact conversation active before a stop.

        Parameters
        ----------
        directory: str
            Directory in which to find or create the file.
        conversation_id: str
            Identifier of the saved conversation.

        """

        self.commandRequested.emit(
            {
                "action": "resume",
                "project": directory,
                "conversation_id": conversation_id,
            }
        )

    @Slot()
    def closeProject(self) -> None:
        """Release models when the user chooses a different project."""

        self._clear_reference_project()
        self.commandRequested.emit({"action": "close"})

    @Slot(str)
    def deleteProject(self, directory: str) -> None:
        """Move a closed project into the deleted folder beside it.

        Parameters
        ----------
        directory: str
            Folder containing the project's profile.ini.

        """

        self.commandRequested.emit(
            {"action": "delete_project", "project": directory}
        )

    @Slot(str)
    def saveSourceCardSettings(self, settings_json: str) -> None:
        """Persist core-owned card settings for the active project.

        Parameters
        ----------
        settings_json: str
            JSON containing policy and both backend generation settings.

        """

        self.commandRequested.emit({
            "action": "save_source_cards",
            "settings": json.loads(settings_json),
        })

    @Slot()
    def regenerateSourceCards(self) -> None:
        """Rebuild source cards without rebuilding ordinary indexes."""

        self.commandRequested.emit({
            "action": "regenerate_source_cards",
        })

    @Slot(str)
    def applyIndexingSettings(self, settings_json: str) -> None:
        """Save the open project's indexing settings and rebuild its index.

        Parameters
        ----------
        settings_json: str
            JSON object of the changed indexing settings.

        """

        self.commandRequested.emit(
            {"action": "apply_indexing", "settings": json.loads(settings_json)}
        )

    @Slot(str)
    def openExternalLink(self, url: str) -> None:
        """Open an approved HTTPS link only after the user clicks it.

        Parameters
        ----------
        url: str
            HTTPS publication or bibliographic search URL from a report.

        Notes
        -----
        No link is fetched by the embedded web view or by the backend.
        Explicit clicks open the system browser, outside KíLín.

        """

        target = QUrl(url)
        if (
            target.isValid() and target.scheme() == "https"
            and target.host() and not target.userName()
            and not target.password()
        ):
            QDesktopServices.openUrl(target)

    @Slot()
    def cancelAnswer(self) -> None:
        """Stop the running answer while the engine and models stay loaded.

        Notes
        -----
        Sends ``cancel_answer``, which the engine applies at the model's next
        token. The window restarts the engine only if no answer event follows
        within ``CANCEL_GRACE_MS``.

        """

        self.commandRequested.emit({"action": "cancel_answer"})
        self.answerCancelRequested.emit()

    @Slot()
    def stopOperation(self) -> None:
        """Terminate the active backend process immediately.

        Notes
        -----
        Signals the window to kill the engine process. It does not gracefully
        cancel a single generation while retaining loaded model state.

        """

        self.stopRequested.emit()


def saved_conversation_turns(
    root: Path, conversation_id: str
) -> list[dict[str, object]] | None:
    """Read saved turns, including core timelines, without the engine.

    Parameters
    ----------
    root: pathlib.Path
        Open project folder.
    conversation_id: str
        Saved conversation to read.

    Returns
    -------
    list[dict[str, object]] | None
        Its saved turns, including any persisted ``timeline`` fields,
        or None when no readable conversation has that ID.

    Notes
    -----
    Reads files only, so it never waits for the busy engine. Symbolic links
    and unreadable files are skipped, as conversation discovery does.

    """

    logs = root / "logs"
    traces = logs / "traces"
    if any(is_linked(folder) or not folder.is_dir()
           for folder in (logs, traces)):
        return None
    for path in sorted(traces.glob("conversation_*.json")):
        if path.is_symlink() or not path.is_file():
            continue
        try:
            state = conversation_state(
                read_conversation_json(path.read_text(encoding="utf-8"))
            )
        except (OSError, ValueError):
            continue
        turns = state.get("turns", [])
        if state.get("conversation_id") != conversation_id:
            continue
        return turns
    return None


class SourceDropView(QWebEngineView):
    """Accept local files only inside the page's visible drop targets.

    The sources folder (or the new-project drop zone) adds sources; the
    workspace's ``outputs`` and ``templates`` folders receive copies.

    Parameters
    ----------
    parent: QWidget | None, optional
        Owning Qt widget, if any. Defaults to ``None``.

    """

    pathsDropped = Signal(list)
    folderDropped = Signal(str, list)
    dragChanged = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        """Enable native file drops and initialize the drop-target regions.

        Parameters
        ----------
        parent: QWidget | None, optional
            Optional parent Qt widget. Defaults to ``None``.

        """

        super().__init__(parent)
        self.setAcceptDrops(True)
        self.drop_target = QRectF()
        self.folder_targets: list[tuple[str, QRectF]] = []

    @Slot(str)
    def set_drop_target(self, bounds_json: str) -> None:
        """Update the native drop regions from page-provided JSON bounds.

        Parameters
        ----------
        bounds_json: str
            JSON bounds supplied by the web page.

        """

        bounds = json.loads(bounds_json)

        def rect(item: dict) -> QRectF:
            """Convert an object with x, y, width, and height into a rectangle.

            Parameters
            ----------
            item: dict
                Dictionary containing the rectangle coordinates.

            Returns
            -------
            QRectF
                Rectangle specified by the supplied page bounds.

            """

            return QRectF(
                *[
                    float(item.get(key, 0))
                    for key in ("x", "y", "width", "height")
                ]
            )

        self.drop_target = rect(bounds)
        self.folder_targets = [
            (str(item.get("name")), rect(item))
            for item in bounds.get("folders", [])
            if isinstance(item, dict)
        ]

    def _target(self, event) -> str | None:
        """Return the deepest editable drop target at the event position.

        Parameters
        ----------
        event: object
            Qt drag, drop, or window event.

        Returns
        -------
        str | None
            Target folder name, ``"sources"``, or None.

        """

        position = event.position()
        if self.drop_target.contains(position):
            return "sources"
        # Parent and child rectangles overlap. Prefer the deepest visible
        # directory, independently of the order supplied by the page.
        matches = [name for name, rect in self.folder_targets
                   if rect.contains(position)]
        return max(matches, key=lambda name: name.count("/"), default=None)

    def _local_drag(self, event) -> bool:
        """Check whether the drag contains only local file URLs.

        Parameters
        ----------
        event: object
            Qt drag, drop, or window event.

        Returns
        -------
        bool
            True if every dragged URL refers to a local file.

        """

        urls = event.mimeData().urls()
        return bool(urls) and all(url.isLocalFile() for url in urls)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        # Drags inside the page (a workspace file onto sources) are the
        # page's own.
        """Accept a local file drag when the page has an active drop zone.

        Parameters
        ----------
        event: QDragEnterEvent
            Qt drag, drop, or window event.

        """

        if not event.mimeData().hasUrls():
            super().dragEnterEvent(event)
            return
        # Accept entry to continue receiving movement; the final drop is
        # restricted to the target, even when the drag entered elsewhere.
        if self._local_drag(event) and (
            not self.drop_target.isEmpty() or self.folder_targets
        ):
            self.dragChanged.emit(True)
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:
        """Accept a moving local file drag only above a drop target.

        Parameters
        ----------
        event: QDragMoveEvent
            Qt drag, drop, or window event.

        """

        if not event.mimeData().hasUrls():
            super().dragMoveEvent(event)
            return
        if self._local_drag(event) and self._target(event):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event: QDragLeaveEvent) -> None:
        """Clear the drag indicator when a dragged item leaves the view.

        Parameters
        ----------
        event: QDragLeaveEvent
            Qt drag, drop, or window event.

        """

        self.dragChanged.emit(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        """Dispatch local files to the matching drop-target signal.

        Parameters
        ----------
        event: QDropEvent
            Qt drag, drop, or window event.

        """

        self.dragChanged.emit(False)
        if not event.mimeData().hasUrls():
            super().dropEvent(event)
            return
        target = self._target(event) if self._local_drag(event) else None
        if target is None:
            event.ignore()
            return
        paths = [url.toLocalFile() for url in event.mimeData().urls()]
        if target == "sources":
            self.pathsDropped.emit(paths)
        else:
            self.folderDropped.emit(target, paths)
        event.acceptProposedAction()


class ChatWindow(QMainWindow):
    """Display the web page while owning one stoppable backend process.

    The backend writes JSON events to stdout. The window keeps the GUI
    responsive while model loading, indexing, or answering takes time.

    Methods
    -------
    closeEvent(event)
        Gracefully shut down only this window's child process on exit.

    Notes
    -----
    Requires an existing QApplication. The web channel exposes the bridge as
    "kilin". The child process uses the current Python executable and handles
    blocking source/model operations. Local-page remote URL access is disabled,
    but backend network access is governed separately by model operations.

    """

    def __init__(self) -> None:
        """Create the bridge, backend process, and local web view."""

        super().__init__()
        self.setWindowTitle("KíLín")
        self.resize(1180, 820)
        self.setMinimumSize(760, 560)
        self._closing = False
        self._stopping = False
        # A newly published project awaiting an opened event and the
        # stopped engine's PID. Neither authorizes deleting project data.
        self._unopened_project: Path | None = None
        self._stopped_pid = 0
        # Restarting the engine so that it uses a new projects folder.
        self._switching_folder = False
        self._pending: list[dict[str, object]] = []
        self._stdout = bytearray()
        self._stderr = bytearray()
        self._recovery_event: dict[str, object] | None = None

        self.bridge = ChatBridge(self)
        self.bridge.commandRequested.connect(self._send_command)
        self.bridge.stopRequested.connect(self._stop_operation)
        # A Stop the engine does not answer in time restarts it instead.
        self._cancel_timer = QTimer(self)
        self._cancel_timer.setSingleShot(True)
        self._cancel_timer.setInterval(CANCEL_GRACE_MS)
        self._cancel_timer.timeout.connect(self._stop_operation)
        self.bridge.answerCancelRequested.connect(self._cancel_timer.start)

        # The saved appearance until the page reports its choice; "system"
        # follows the OS.
        self._appearance = default_appearance()
        self.bridge.appearanceChanged.connect(self._set_appearance)
        self.bridge.projectsFolderChosen.connect(self._set_projects_folder)
        QGuiApplication.styleHints().colorSchemeChanged.connect(
            lambda _scheme: self._update_icon()
        )
        self._update_icon()

        # Model work belongs in a child process so Stop can interrupt it.
        # Keep the application, not just its replaceable engine, in the
        # runtime cohort. Engine recovery must never activate pending code.
        plugin_root = _ensure_runtime()
        self.process = QProcess(self)
        environment = QProcessEnvironment.systemEnvironment()
        environment.insert("KILIN_PLUGINS_DIR", str(plugin_root))
        self.process.setProcessEnvironment(environment)
        self.process.setWorkingDirectory(str(ROOT))
        self.process.started.connect(self._send_pending)
        self.process.started.connect(self._process_started)
        self.process.readyReadStandardOutput.connect(self._read_events)
        self.process.readyReadStandardError.connect(self._read_diagnostics)
        self.process.finished.connect(self._process_finished)
        self.process.errorOccurred.connect(self._process_error)
        self._start_engine()

        self.view = SourceDropView(self)
        self.view.pathsDropped.connect(self.bridge.pathsSelected)
        self.view.folderDropped.connect(self.bridge.folderDropped)
        self.bridge.sourceDropTargetChanged.connect(self.view.set_drop_target)
        self.view.dragChanged.connect(self.bridge.sourceDragChanged)
        settings = self.view.settings()
        settings.setAttribute(
            QWebEngineSettings.WebAttribute.LocalContentCanAccessRemoteUrls,
            False,
        )
        self.channel = QWebChannel(self.view.page())
        self.channel.registerObject("kilin", self.bridge)
        self.view.page().setWebChannel(self.channel)
        self.setCentralWidget(self.view)
        page = Path(__file__).resolve().parent / "web" / "index.html"
        self.view.load(QUrl.fromLocalFile(str(page)))

    def _set_appearance(self, mode: str) -> None:
        """Remember the page's color mode and refresh the app icon.

        The choice is saved in the app-wide preferences.

        Parameters
        ----------
        mode: str
            Appearance or operating mode selected by the page.

        """

        self._appearance = (
            mode if mode in ("system", "light", "dark") else "system"
        )
        try:
            write_defaults({"appearance": self._appearance})
        except OSError:
            pass  # An unwritable preferences file keeps today's choice.
        self._update_icon()

    def _set_projects_folder(self, folder: str) -> None:
        """Save the projects folder and restart the engine to use it.

        The engine reads the folder when it starts. The page offers this
        only on the start screen while idle, so no project or answer is
        interrupted.

        Parameters
        ----------
        folder: str
            Chosen absolute folder, created if it does not exist yet.

        """

        try:
            # A confirmed folder exists from now on, even before a project.
            if folder:
                Path(folder).expanduser().mkdir(parents=True, exist_ok=True)
            write_defaults({"workspace_folder": folder})
        except (OSError, ValueError) as error:
            self.bridge.event.emit(
                json.dumps(
                    {
                        "event": "projects_folder_failed",
                        "message": (
                            f"Could not save the projects folder: {error}"
                        ),
                    }
                )
            )
            return
        self._switching_folder = True
        self._pending.clear()
        if self.process.state() == QProcess.ProcessState.NotRunning:
            self._process_finished()
        else:
            self.process.kill()

    def _update_icon(self) -> None:
        """Show the light or dark logo in the window and Dock.

        Missing icon files leave Qt's default icon in place.

        """

        dark = self._appearance == "dark" or (
            self._appearance == "system"
            and QGuiApplication.styleHints().colorScheme()
            == Qt.ColorScheme.Dark
        )
        path = ICONS / ("kilin-dark.png" if dark else "kilin-light.png")
        if not path.is_file():
            return
        icon = QIcon(str(path))
        self.setWindowIcon(icon)
        QGuiApplication.setWindowIcon(icon)

    def _start_engine(self) -> None:
        """Start the child that owns models, indexes, and chat history."""

        self._stdout.clear()
        self._stderr.clear()
        self.process.start(sys.executable, ["-m", "kilin.gui.engine"])

    def _process_started(self) -> None:
        """Report a successful automatic restart after an unexpected exit."""

        if not self._closing and self._recovery_event is not None:
            self.bridge.event.emit(json.dumps(self._recovery_event))
            self._recovery_event = None

    def _send_command(self, command: dict[str, object]) -> None:
        """Queue a command until the child process is ready to receive it.

        Parameters
        ----------
        command: dict[str, object]
            Structured command dictionary queued for newline-delimited JSON
            transport.

        """

        if self._closing:
            return
        self._pending.append(command)
        if self.process.state() == QProcess.ProcessState.NotRunning:
            self._start_engine()
        else:
            self._send_pending()

    def _send_pending(self) -> None:
        """Write queued commands as one JSON object per line."""

        if (
            self._closing
            or self.process.state() != QProcess.ProcessState.Running
        ):
            return
        while self._pending:
            command = self._pending.pop(0)
            self.process.write((json.dumps(command) + "\n").encode())

    def _read_events(self) -> None:
        """Forward complete JSON lines without exposing backend stdout.

        Notes
        -----
        Buffers incomplete stdout lines until newline, parses complete JSON
        events, and ignores malformed lines. Events arriving during a stop or
        shutdown are discarded.

        """

        self._stdout.extend(bytes(self.process.readAllStandardOutput()))
        while b"\n" in self._stdout:
            line, _, rest = self._stdout.partition(b"\n")
            self._stdout = bytearray(rest)
            try:
                event = json.loads(line)
                if (
                    not (self._stopping or self._closing)
                    and isinstance(event, dict)
                    and "event" in event
                ):
                    if event["event"] in {
                        "answered", "answer_cancelled", "error"
                    }:
                        # The answer ended, so a pending Stop needs no
                        # restart.
                        self._cancel_timer.stop()
                    try:
                        self.bridge._capture_reference_event(event)
                    except (KeyError, TypeError, ValueError):
                        self.bridge._invalidate_reference()
                        self.bridge._preview_turns = _PreviewTurns()
                    if event["event"] == "project_created" and isinstance(
                        event.get("workspace"), str
                    ):
                        self._unopened_project = Path(event["workspace"])
                    elif event["event"] in {
                        "opened", "error", "workspace_conflict"
                    }:
                        self._unopened_project = None
                    self.bridge.event.emit(json.dumps(event))
            except (UnicodeError, ValueError):
                continue

    def _cleanup_stopped_creation(self) -> tuple[list[str], list[str]]:
        """Remove only empty claims; preserve any known project contents.

        Returns
        -------
        tuple[list[str], list[str]]
            Paths removed and paths retained for inspection or reopening.

        """

        try:
            removed, preserved = cleanup_stopped_creation(
                default_workspace_directory(),
                self._unopened_project,
                self._stopped_pid,
            )
        except OSError:
            removed = []
            preserved = (
                [str(self._unopened_project)]
                if self._unopened_project is not None else []
            )
        self._unopened_project = None
        self._stopped_pid = 0
        return removed, preserved

    def _read_diagnostics(self) -> None:
        """Drain and retain a bounded tail of backend diagnostic output."""

        self._stderr.extend(bytes(self.process.readAllStandardError()))
        if len(self._stderr) > 65_536:
            self._stderr = self._stderr[-65_536:]

    def _stop_operation(self) -> None:
        """Interrupt the child immediately and discard queued commands.

        Notes
        -----
        Clears pending commands and terminates the backend with QProcess.kill.
        On completion a fresh engine is started; previously loaded models do
        not remain available.

        """

        if self._stopping or self._closing:
            return
        self._stopping = True
        self._stopped_pid = int(self.process.processId())
        self._cancel_timer.stop()
        self._pending.clear()
        if self.process.state() == QProcess.ProcessState.NotRunning:
            self._process_finished()
        else:
            self.process.kill()

    def _process_finished(self, *_args) -> None:
        """Restart after Stop, or report an unexpected backend exit.

        Parameters
        ----------
        *_args: object
            Qt finished-signal positional arguments, ignored by this handler.

        Notes
        -----
        Suppresses notifications during application close. A requested stop
        emits stopped and restarts the engine; an unexpected exit emits
        backend_failed and requires project reopening.

        """

        if self._closing:
            return
        self.bridge._clear_reference_project()
        if self._switching_folder:
            self._switching_folder = False
            self._start_engine()
            self.bridge.requestProjectsFolder()
            return
        if self._stopping:
            self._stopping = False
            removed, preserved = self._cleanup_stopped_creation()
            self._start_engine()
            event: dict[str, object] = {"event": "stopped"}
            if removed:
                event["removed_projects"] = removed
            if preserved:
                event["preserved_projects"] = preserved
            self.bridge.event.emit(json.dumps(event))
        else:
            exit_code = int(_args[0]) if _args else self.process.exitCode()
            exit_status = _args[1] if len(_args) > 1 else None
            crashed = exit_status == QProcess.ExitStatus.CrashExit
            diagnostic_lines = (
                self._stderr.decode("utf-8", errors="replace")
                .strip()
                .splitlines()
            )
            diagnostic = (
                diagnostic_lines[-1][-1000:] if diagnostic_lines else ""
            )
            reason = (
                "The background worker crashed"
                if crashed
                else f"The background worker exited with code {exit_code}"
            )
            self._recovery_event = {
                "event": "backend_restarted",
                "message": (
                    f"{reason}, so KíLín restarted it. Downloaded model "
                    "files were kept."
                ),
                "exit_code": exit_code,
                "diagnostic": diagnostic,
            }
            self._start_engine()

    def _process_error(self, _error) -> None:
        """Forward a child-process failure to the visible interface.

        Parameters
        ----------
        _error: object
            Qt process-error signal value; the handler uses process.errorString
            instead.

        """

        if not (self._closing or self._stopping or self._switching_folder):
            self.bridge.event.emit(
                json.dumps(
                    {"event": "error", "message": self.process.errorString()}
                )
            )

    def _shutdown_engine(self) -> None:
        """End engine input and allow its existing cleanup path to finish.

        Notes
        -----
        Window closure and application exit can both invoke this method.
        Discard unsent commands, suppress restarts, and deliver EOF after
        already written input. The engine closes its session and traces in
        its command-loop finally block. An unresponsive child is killed
        after the bounded grace period; incomplete recordings remain possible.

        """

        if self._closing:
            return
        self._closing = True
        self.bridge._clear_reference_project()
        self._cancel_timer.stop()
        self._pending.clear()
        if self.process.state() != QProcess.ProcessState.NotRunning:
            self.process.closeWriteChannel()
            if not self.process.waitForFinished(SHUTDOWN_GRACE_MS):
                if self.process.state() != QProcess.ProcessState.NotRunning:
                    self.process.kill()
                    self.process.waitForFinished(SHUTDOWN_GRACE_MS)
        self.bridge._shutdown_reference_previews()

    def closeEvent(self, event: QCloseEvent) -> None:
        """Gracefully shut down the backend and close the window.

        Parameters
        ----------
        event: QCloseEvent
            Qt event delivered by the corresponding widget event handler.

        """

        self._shutdown_engine()
        super().closeEvent(event)
