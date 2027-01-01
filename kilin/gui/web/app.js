/**
 * Present the local KíLín interface inside Qt WebEngine.
 *
 * The page owns transient UI state and delegates filesystem/model operations
 * through QWebChannel. Engine events update project, conversation, evidence,
 * and progress displays. Model answers and source text are inserted as text,
 * not interpreted as HTML. Source selection is a preview, not a filesystem
 * security boundary. Stop terminates the engine rather than pausing inference.
 *
 * Completed answers arrive as complete strings. The character-by-character
 * reveal is a presentation timer, not streamed model output. Conversation
 * persistence and tracing remain backend responsibilities. Answer-settings
 * edits are provisional until the engine confirms the saved project profile.
 */

"use strict";

// Resolve fixed DOM identifiers after the deferred script can see the page.
const byId = (id) => document.getElementById(id);
// Answer phases sent by RAGSession (kilin.rag.ANSWER_PHASE_*); the strings
// are the core's wire values and must stay identical to it.
const ANSWER_PHASE_ROUTING = "routing";
const ANSWER_PHASE_ROUTED = "routed";
const ANSWER_PHASE_RETRIEVING = "retrieving";
const ANSWER_PHASE_EVIDENCE_READY = "evidence_ready";
const ANSWER_PHASE_MEMORY_RETRIEVING = "memory_retrieving";
const ANSWER_PHASE_MEMORY_READY = "memory_ready";
const ANSWER_PHASE_GENERATING = "generating";
const ANSWER_PHASE_SAVING = "saving";
const ANSWER_PHASE_COMPLETED = "completed";
const ANSWER_PHASE_PROCESSING = "processing";
// Mirrors kilin.tools.planning.PlanChoice.
const PLAN_CHOICE_CONTINUE = "continue";
const PLAN_CHOICE_QUICK = "quick";
const PLAN_CHOICE_CANCEL = "cancel";
// Phase added by the GUI engine (kilin.gui.engine.ENGINE_PHASE_*).
const ENGINE_PHASE_LOADING_MODEL = "loading_model";
const setup = byId("setup");
const chat = byId("chat");
const conversation = byId("conversation");
const conversationScroll = byId("conversation-scroll");
const activity = byId("activity");
const error = byId("error");
const shell = document.querySelector(".app-shell");
let bridge = null;
let busy = false;
let ready = false;
// The Settings status text that showError last wrote, cleared with it.
let shownErrorStatus = "";
// The setup reminder shown in the Settings status line, until it is done.
let shownSetupReminder = "";
const selectedSources = [];
const previewRoots = new Map();
const previewSkipped = new Map();
// Codes arrive from the backend's validated, packaged JSON resource.
let selectionReasonCodes = null;
const checkedFiles = new Map();
const expandedFolders = new Set();
// Workspace folders that start open but the user has folded.
const collapsedWorkspaceFolders = new Set();
// Paths shown in the workspace tree, to warn before replacing files.
let workspacePaths = new Set();
let skippedSourceFormats = new Set();
let sourceReadFailures = [];
// Local-resource status and diagnostics from the accepted index generation.
let pdfOcrStatus = { available: false, selected_pdf_count: 0, page_diagnostics: [] };
// The user's last show/hide choice for the side panels; null before any.
let sidePanelChoice = null;
// The Settings tab shown when Settings open; kept while KíLín runs.
let settingsTab = "general";
// Explanatory metadata belongs to KíLín core and registered tool packages.
// Its absence must not change how settings work or how answers are made.
let settingsCatalog = null;
let settingsHelpSequence = 0;
// Displayed tooltip lives in the document's top-level layer, outside the
// scroll-clipped Settings dialog. Never retain more than one open tooltip.
let activeSettingsHelp = null;
// The last projects_folder event, to redraw the folder's note.
let projectsFolderInfo = null;
// Workspace folders the user edits directly; neither is indexed.
const EDITABLE_FOLDERS = ["outputs", "templates"];
// Drag data for a workspace file dragged within the panel.
const WORKSPACE_DRAG_TYPE = "application/x-kilin-workspace-path";
let profile = null;
// Answer settings changed on the start screen: kept until the project is
// created, instead of being reset by the next settings event.
let answerSettingsEdited = false;
// The last engine-confirmed answer settings; the UI may show newer edits.
let savedAnswerNumbers = {
  temperature: 0, nonthinking_temperature: 0, thinking_temperature: 1,
  max_new_tokens: null, seed: "",
};
let savedAnswerThinking = false;
let savedLLMOverrides = {};
// One save at a time. Only the latest newer edit is queued, and every
// acknowledgement is checked against its request and project identity.
const answerSettingsSave = {
  nextId: 0, pending: null, queued: null, uncertain: false,
};
let cachedModels = new Set();
let modelChoices = [];
// Effort levels per backend: saved for the project, built-in defaults, and
// the Settings panel's unsaved copy for the active backend.
let savedLevels = {};
let defaultLevels = {};
let draftLevels = [];
let defaultEmbeddings = {};
// Search depth: passages retrieved at each of five steps (project-wide).
let savedDepth = null;
let defaultDepth = [5, 8, 10, 15, 20];
let draftDepth = [];
// Intent router model per backend: saved, built-in, and unsaved choice.
let savedRouters = {};
let defaultRouters = {};
let draftRouter = "";
let modelRoles = {};
// Whether the tested chat template changes its rendered prompt when
// enable_thinking changes; missing entries mean unknown.
let thinkingSwitches = {};
let modelsBaseline = null;
let applyingModels = false;
let closeAfterModelsApply = false;
// Set while the engine saves indexing settings and rebuilds the index.
let applyingIndexing = false;
// Source-card settings are project-owned and independent of answering models.
let sourceCardSettings = null;
let applyingSourceCards = false;
let downloadingModel = null;
let selectedTurn = null;
let activeReference = null;
let referenceRequestId = 0;
let installedBackends = {};
let requiredModels = [];
let readinessEnvironmentReady = false;
// Repair commands from Python, one per backend and installation type.
let installCommand = "";
let installCommands = {};
// KíLín setup also asks to confirm the projects folder and to agree to the
// current terms of use (``termsVersion``), once each.
let folderConfirmed = true;
let termsAccepted = true;
let termsVersion = "";
// The in-flight terms version identifies the Qt acknowledgement to accept.
let acceptingTerms = false;
let pendingTermsVersion = "";
// Retain a successful Qt write if an earlier readiness reply arrives late.
let acknowledgedTermsVersion = "";
// New-project readiness; saved projects use their own profiles.
let kilinReady = true;
// Required models still missing, and whether they are being downloaded.
let readinessMissingCount = 0;
let installingModels = false;
let setupCompletionVisible = false;
let supportedExtensions = new Set();
let automaticBackend = "mlx";
// The last backend acknowledged by Qt, not the page's pending selection.
let confirmedBackendPreference = "auto";
let activeBackend = "mlx";
let activeTracePath = "";
let activeConversationId = "";
// Last conversation registry, and the empty chat whose first question is
// being answered; that chat is listed before it has saved turns.
let lastConversationData = null;
// A memory popover reads current trace summaries each time it opens.
// Responses are matched to their own request; they are never persisted.
let memorySummarySequence = 0;
const memorySummaryPending = new Map();
let askingConversation = null;
let pendingTurn = null;
// What each saved turn on screen shows: the turn, its position in the saved
// chat, and the earlier answers that it replaced, oldest first.
const shownTurns = new WeakMap();
// The core's latest word on whether the last answer can be regenerated.
const regeneration = { requestId: 0, timer: null, turnUuid: "", reason: null };
// A stopped answer's partial text, shown again after the engine restarts.
let stoppedTurn = null;
// The question put back in the message box once a branch or new chat opens.
let branchDraft = null;
// The chat being answered while an answer runs; other chats can be read
// meanwhile.
let answeringConversationId = "";
// A chat read while another one is answered: its id and name, and the
// answering chat's own content, put back by returnToAnswer().
let reading = null;
// Chats whose answer finished while the user was reading another one.
const unreadConversations = new Set();
let phaseTimer = null;
let answerTimer = null;
// Tokens used by the open chat and the project, from the engine; the
// running answer's tokens are added live while it is generated.
let usageTotals = null;
let answerStageTimer = null;
let answerStageKey = null;
let answerStageQueue = [];
let selectedModelLevel = 2;
let selectedDepthStep = 2;
let resumeAfterStop = false;
let activeProjectTypeId = "";
const lastEmptyPrompt = Object.create(null);
// Suggestions shown in each type's last empty chat, so the next one
// shows another fixed example.
const lastEmptySuggestions = Object.create(null);
let messageAttachments = [];
// A question whose attached files are being added to sources; it is asked
// once the index is refreshed.
let attachedAsk = null;
// The question being answered, put back in the message box if the answer
// fails or is stopped.
let unansweredQuestion = "";
// The seed typed for it, which returns to its field with the question.
let unansweredSeed = "";
// Set while Qt restarts the engine to use another projects folder.
let switchingProjectsFolder = false;
let currentTurnCount = 0;
// Project types sent by the engine from kilin/project_types/*.json.
let projectTypes = Object.create(null);
// Saved projects last listed, shown again once the types' names arrive.
let savedProjects = [];
// Folder of the open project, highlighted in the left panel's Projects.
let openProjectPath = "";
// Used only if a type lists no welcome prompts or suggestions.
const genericEmptyChat = {
  welcome_prompts: ["What would you like to work on?"],
  suggestions: ["Explain a concept", "Develop an idea", "Compare two approaches"],
};

/**
 * Fit the chat editor to its content, up to the CSS height limit.
 *
 * Resetting the height first lets the editor contract after text is removed
 * or its available width increases.
 */
function resizeQuestionInput() {
  const input = byId("question");
  input.style.height = "auto";
  input.style.height = `${input.scrollHeight}px`;
}

/**
 * Replace a chat draft and resize, including drafts restored by KíLín.
 *
 * @param text Text to show in the chat editor.
 */
function setQuestionDraft(text) {
  byId("question").value = text;
  resizeQuestionInput();
}

/**
 * Rebuild the project type dropdown, keeping the current choice.
 *
 * @param types Project types sent by the engine.
 */
function renderProjectTypes(types) {
  if (!Array.isArray(types)) return;
  projectTypes = Object.fromEntries(types.map((item) => [item.type_id, item]));
  if (savedProjects.length) renderSavedProjects(savedProjects);
  if (openProjectPath) renderSidebarProjects(savedProjects, openProjectPath);
  const select = byId("type-id");
  const current = select.value;
  select.replaceChildren(...types.map((item) => {
    const option = document.createElement("option");
    option.value = item.type_id;
    option.textContent = item.label;
    return option;
  }));
  // The first type in registry filename order is the initial default.
  select.value = Object.hasOwn(projectTypes, current) ? current : (types[0]?.type_id || "");
  select.disabled = !types.length;
  activeProjectTypeId = ready ? activeProjectTypeId : select.value;
}

/**
 * Format the number of conversation turns for display.
 *
 * @param count Number of conversation turns.
 * @returns Singular or plural turn-count label.
 */
function turnCountLabel(count) {
  return `${count} ${count === 1 ? "turn" : "turns"}`;
}

/**
 * Refresh the chat's name and turn count in its heading and the top bar.
 *
 * @param count Latest saved count; defaults to the current count.
 */
function updateChatSummary(count = currentTurnCount) {
  currentTurnCount = Number(count) || 0;
  byId("topbar-chat-name").textContent = byId("conversation-name").textContent.trim() || "New chat";
  byId("topbar-turn-count").textContent = turnCountLabel(currentTurnCount);
  byId("conversation-detail").textContent = currentTurnCount ? turnCountLabel(currentTurnCount) : "";
}

/**
 * Keep the name of the chat, or of the project over its overview, visible
 * after scrolling.
 */
function updateFloatingHeader() {
  const overview = shell.classList.contains("overview-open");
  const scrolled = ready && (overview
    ? byId("overview").scrollTop > 48 : conversationScroll.scrollTop > 96);
  document.querySelector(".topbar").classList.toggle("floating", scrolled);
  byId("topbar-chat").classList.toggle("hidden", !scrolled || overview);
  byId("topbar-overview").classList.toggle("hidden", !scrolled || !overview);
}

/**
 * Ask the engine for a saved project only on an idle setup screen.
 */
function refreshSavedProject() {
  if (!bridge || busy || ready) return;
  bridge.listSavedProjects("");
}

/**
 * Toggle the workspace panels and their control label.
 *
 * @param visible Whether the sidebar layout should be shown.
 */
function showWorkspace(visible) {
  // Keep the workspace out of the layout until a project is actually open.
  shell.classList.toggle("sidebar-open", visible);
  byId("toggle-workspace").classList.toggle("hidden", !ready);
  const control = byId("toggle-workspace");
  control.setAttribute("aria-label", visible ? "Hide side panels" : "Show side panels");
  control.title = control.getAttribute("aria-label");
  control.classList.toggle("panels-hidden", !visible);
}

/**
 * Show the start screen in place of the project, which is no longer ready.
 */
function leaveProjectView() {
  ready = false;
  updateFloatingHeader();
  chat.classList.add("hidden");
  shell.classList.remove("chat-open");
  byId("conversations-panel").classList.add("hidden");
  byId("toggle-conversations").classList.add("hidden");
  setup.classList.remove("hidden");
  showWorkspace(false);
  clearReferences();
}

/**
 * Show or hide the side panels because the user asked, and remember it.
 *
 * Automatic layout changes (opening a project, a new chat) then follow
 * this choice instead of overriding it.
 *
 * @param visible Whether the user wants the side panels shown.
 */
function chooseSidePanels(visible) {
  sidePanelChoice = visible;
  showWorkspace(visible);
}

/**
 * Show or hide the conversations panel and synchronize its toggle.
 *
 * @param visible Whether the conversations panel should be visible.
 */
function showConversations(visible) {
  shell.classList.toggle("conversations-hidden", !visible);
  const control = byId("toggle-conversations");
  control.classList.toggle("hidden", !ready);
  control.classList.toggle("panels-hidden", !visible);
  control.setAttribute("aria-label", visible ? "Hide conversations" : "Show conversations");
  control.title = control.getAttribute("aria-label");
}

/**
 * Apply and persist the page appearance preference.
 *
 * @param value Requested theme: system, light, or dark.
 */
function applyAppearance(value) {
  const selected = ["system", "light", "dark"].includes(value) ? value : "system";
  document.documentElement.dataset.appearance = selected;
  localStorage.setItem("kilin-appearance", selected);
  if (byId("appearance")) byId("appearance").value = selected;
  bridge?.setAppearance(selected);
}

/**
 * Render the resumable projects provided by the backend.
 *
 * @param projects Saved projects ordered by recent use.
 */
function renderSavedProjects(projects) {
  savedProjects = projects;
  const host = byId("saved-projects");
  // The list is refreshed every few seconds; rebuilding it unchanged would
  // jump a scrolled list back to the top.
  const shown = JSON.stringify(projects.map((project) => [
    project.project, project.name, projectTypes[project.type_id]?.label || project.type_id,
    project.available, project.unavailable_reason,
  ]));
  if (host.dataset.shown === shown) {
    host.classList.toggle("hidden", !host.children.length);
    return;
  }
  host.dataset.shown = shown;
  const scroll = host.querySelector(".saved-project-list")?.scrollTop || 0;
  host.replaceChildren();
  if (projects.length) {
    // One list of every project type, most recently used first (engine order).
    const group = document.createElement("div");
    group.className = "saved-project-group";
    const heading = document.createElement("strong");
    heading.textContent = "Resume a previous project";
    // Five projects show; the rest scroll, so the setup card stays in view.
    const list = document.createElement("div");
    list.className = "saved-project-list";
    group.append(heading, list);
    for (const project of projects) {
      const button = document.createElement("button");
      button.type = "button";
      const name = document.createElement("span");
      name.className = "saved-project-name";
      name.textContent = project.name;
      const typeLabel = document.createElement("span");
      typeLabel.className = "saved-project-type";
      // The type's own name, or its ID until the types have arrived.
      typeLabel.textContent = projectTypes[project.type_id]?.label || project.type_id;
      const unavailable = project.available === false;
      if (unavailable) typeLabel.textContent += " (unavailable)";
      button.append(name, typeLabel);
      button.title = unavailable ? project.unavailable_reason
        : `Open ${project.type_id} project from ${project.project}`;
      button.addEventListener("click", () => {
        if (busy) return;
        if (unavailable) return showError(project.unavailable_reason);
        setBusy(true, "Opening project…");
        bridge.resumeProject(project.project);
      });
      list.append(button);
    }
    host.append(group);
    list.scrollTop = scroll;
  }
  host.classList.toggle("hidden", !host.children.length);
}

/**
 * Read a left-panel choice remembered on this computer.
 *
 * @param key Choice name, such as "projects-sort".
 * @param fallback Value when nothing is saved or storage is unavailable.
 * @returns The saved value, or ``fallback``.
 */
function sidebarPref(key, fallback) {
  try {
    const saved = localStorage.getItem(`kilin-sidebar-${key}`);
    return saved == null ? fallback : JSON.parse(saved);
  } catch {
    return fallback;
  }
}

/**
 * Remember a left-panel choice on this computer.
 *
 * @param key Choice name, such as "projects-sort".
 * @param value JSON-serializable value.
 */
function setSidebarPref(key, value) {
  try { localStorage.setItem(`kilin-sidebar-${key}`, JSON.stringify(value)); } catch {}
}

/**
 * Put items in the user's dragged order; items not yet placed come first,
 * in their given order.
 *
 * @param items Items in their default order.
 * @param idOf Returns an item's identifier.
 * @param saved Identifiers in the user's order.
 * @returns New list of the same items.
 */
function manualOrder(items, idOf, saved) {
  const rank = new Map((saved || []).map((id, index) => [id, index]));
  const fresh = items.filter((item) => !rank.has(idOf(item)));
  const placed = items.filter((item) => rank.has(idOf(item)))
    .sort((a, b) => rank.get(idOf(a)) - rank.get(idOf(b)));
  return [...fresh, ...placed];
}

/**
 * Move one identifier to the place of another, as a dropped row does.
 *
 * @param ids Identifiers in their shown order.
 * @param moved The dragged row's identifier.
 * @param target The identifier of the row it was dropped on.
 * @returns New list of identifiers.
 */
function moveInOrder(ids, moved, target) {
  const index = ids.indexOf(target);
  const rest = ids.filter((id) => id !== moved);
  rest.splice(index, 0, moved);
  return rest;
}

/**
 * Let a row be dragged onto another row of the same list.
 *
 * @param row Row element.
 * @param id The row's identifier.
 * @param ids Identifiers of the whole list, in shown order.
 * @param save Receives the new order after a drop.
 */
function makeReorderable(row, id, ids, save) {
  const type = "application/x-kilin-order";
  row.draggable = true;
  row.addEventListener("dragstart", (event) => {
    event.dataTransfer.setData(type, id);
    event.dataTransfer.effectAllowed = "move";
    row.classList.add("dragging");
  });
  row.addEventListener("dragend", () => row.classList.remove("dragging"));
  // Stop here, so the page-wide guard against file drops does not refuse it.
  row.addEventListener("dragover", (event) => {
    if (!event.dataTransfer.types.includes(type)) return;
    event.preventDefault();
    event.stopPropagation();
    event.dataTransfer.dropEffect = "move";
  });
  row.addEventListener("drop", (event) => {
    const moved = event.dataTransfer.getData(type);
    if (!moved) return;
    event.preventDefault();
    event.stopPropagation();
    if (moved !== id && ids.includes(moved)) save(moveInOrder(ids, moved, id));
  });
}

/**
 * Sort by the displayed title, ignoring case and treating numbers naturally.
 * Equal titles retain their input order (normally most recent first).
 *
 * @param items Items in their default order.
 * @param nameOf Returns an item's displayed title.
 * @returns New list of the same items.
 */
function alphabeticalOrder(items, nameOf = (item) => item.name) {
  const collator = new Intl.Collator(undefined, {
    sensitivity: "accent", numeric: true,
  });
  return [...items].sort((a, b) => collator.compare(nameOf(a), nameOf(b)));
}

/**
 * Order the projects for the left panel.
 *
 * @param projects Saved projects ordered by recent use.
 * @param current Folder of the open project, listed first when it is not
 *   among the saved projects.
 * @param currentType Project type of the open project.
 * @param mode "updated", "alphabetical", or "manual" (uses ``saved``).
 * @param saved Project folders in the user's dragged order.
 * @returns New list of projects to show.
 */
function sidebarProjectOrder(projects, current, currentType = "", mode = "updated", saved = []) {
  const listed = !current || projects.some((project) => project.project === current)
    ? [...projects]
    : [{ project: current, name: current.split(/[\\/]/).pop(), type_id: currentType }, ...projects];
  if (mode === "alphabetical") return alphabeticalOrder(listed);
  return mode === "manual" ? manualOrder(listed, (project) => project.project, saved) : listed;
}

/**
 * Order the conversations for the left panel.
 *
 * @param items Conversation records with ``updated_at_utc``.
 * @param mode "updated", "alphabetical", or "manual" (uses ``saved``).
 * @param saved Conversation identifiers in the user's dragged order.
 * @param nameOf Returns the displayed title, including provisional titles.
 * @returns New list of conversations.
 */
function sidebarConversationOrder(items, mode = "updated", saved = [], nameOf = (item) => item.name) {
  const recent = [...items].sort((a, b) =>
    (Date.parse(b.updated_at_utc) || 0) - (Date.parse(a.updated_at_utc) || 0));
  if (mode === "alphabetical") return alphabeticalOrder(recent, nameOf);
  return mode === "manual" ? manualOrder(recent, (item) => item.conversation_id, saved) : recent;
}

/**
 * List projects in the left panel, each with its type, with the open
 * project highlighted. Clicking another project switches to it.
 *
 * @param projects Saved projects ordered by recent use.
 * @param current Folder of the open project.
 */
function renderSidebarProjects(projects, current) {
  const list = byId("project-list");
  list.replaceChildren();
  const mode = sidebarPref("projects-sort", "updated");
  const ordered = sidebarProjectOrder(
    projects, current, activeProjectTypeId, mode, sidebarPref("projects-order", []));
  const ids = ordered.map((project) => project.project);
  // The list scrolls within its available height (see styles.css).
  for (const project of ordered) {
    const row = document.createElement("div");
    row.className = "project-row";
    const button = document.createElement("button");
    button.type = "button";
    button.className = "project-item";
    const name = document.createElement("span");
    name.className = "project-item-name";
    name.textContent = project.name;
    const type = document.createElement("span");
    type.className = "project-item-type";
    type.textContent = projectTypes[project.type_id]?.label || project.type_id || "";
    const unavailable = project.available === false;
    if (unavailable) type.textContent += " (unavailable)";
    button.append(name, type);
    button.title = unavailable ? project.unavailable_reason : project.project;
    const active = project.project === current;
    button.classList.toggle("active", active);
    if (active) button.setAttribute("aria-current", "true");
    button.disabled = busy;
    const open = () => {
      if (busy || active) return;
      if (unavailable) return showError(project.unavailable_reason);
      setBusy(true, `Opening ${project.name}…`);
      bridge.resumeProject(project.project);
    };
    button.addEventListener("click", () => open());
    // Settings save into the open project, so only its row has the icon.
    const settings = document.createElement("button");
    settings.type = "button";
    settings.className = "project-settings";
    settings.setAttribute("aria-label", `Settings for ${project.name}`);
    settings.title = "Project settings";
    settings.innerHTML = '<svg aria-hidden="true" viewBox="0 0 24 24"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.7 1.7 0 0 0 .3 1.8l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-1.8-.3 1.7 1.7 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.1a1.7 1.7 0 0 0-1.1-1.5 1.7 1.7 0 0 0-1.8.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1a1.7 1.7 0 0 0 .3-1.8 1.7 1.7 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.1a1.7 1.7 0 0 0 1.5-1.1 1.7 1.7 0 0 0-.3-1.8l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.7 1.7 0 0 0 1.8.3H9a1.7 1.7 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.1a1.7 1.7 0 0 0 1 1.5 1.7 1.7 0 0 0 1.8-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0-.3 1.8V9a1.7 1.7 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.1a1.7 1.7 0 0 0-1.5 1z"/></svg>';
    settings.disabled = busy;
    settings.addEventListener("click", () => openModels());
    button.addEventListener("contextmenu", (event) => {
      event.preventDefault();
      showWorkspaceMenu(event.clientX, event.clientY, active
        ? [["Rename", () => renameProjectInSidebar(button, project)], ["Settings", openModels]]
        : [[unavailable ? "Why unavailable?" : "Open", open]]);
    });
    row.append(button);
    if (active) row.append(settings);
    if (mode === "manual") {
      makeReorderable(row, project.project, ids, (order) => {
        setSidebarPref("projects-order", order);
        renderSidebarProjects(projects, current);
      });
    }
    list.append(row);
  }
}

/**
 * Edit a name in place of its button in the sidebar: Enter or leaving the
 * field saves, Escape cancels.
 *
 * @param button The button, which comes back at the end.
 * @param current The name before.
 * @param save Called with another name that is not empty, unless KíLín is
 *   busy.
 */
function editSidebarName(button, current, save) {
  const input = document.createElement("input");
  input.type = "text";
  input.className = "conversation-rename";
  input.value = current;
  input.setAttribute("aria-label", `Rename ${current}`);
  let done = false;
  const finish = (accepted) => {
    if (done) return;
    done = true;
    const name = input.value.trim();
    input.replaceWith(button);
    if (accepted && name && name !== current && !busy) save(name);
  };
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter") { event.preventDefault(); finish(true); }
    if (event.key === "Escape") { event.preventDefault(); finish(false); }
  });
  input.addEventListener("blur", () => finish(true));
  button.replaceWith(input);
  input.focus();
  input.select();
}

/**
 * Rename the open project in place.
 *
 * @param button The project's row button, replaced while editing.
 * @param project The open project.
 */
function renameProjectInSidebar(button, project) {
  editSidebarName(button, project.name, (name) => {
    if (!ready) return;
    setBusy(true, "Renaming project…");
    bridge.renameProject(name);
  });
}

/**
 * Show the ⋯ menu of a left-panel section: sort by last update, title,
 * or the user's own dragged order.
 *
 * @param anchor The ⋯ button.
 * @param section "projects" or "conversations".
 * @param refresh Redraws the section's list.
 */
function showSidebarSortMenu(anchor, section, refresh) {
  const mode = sidebarPref(`${section}-sort`, "updated");
  const heading = document.createElement("div");
  heading.className = "menu-heading";
  heading.textContent = "Sort by";
  const options = [
    ["updated", "Last updated"],
    ["alphabetical", "Alphabetical (A–Z)"],
    ["manual", "Manual order"],
  ].map(([value, label]) => {
    const button = document.createElement("button");
    button.type = "button";
    button.setAttribute("role", "menuitemradio");
    button.setAttribute("aria-checked", String(value === mode));
    button.textContent = label;
    if (value === mode) {
      const check = document.createElement("span");
      check.className = "menu-check";
      check.textContent = "✓";
      button.append(check);
    }
    button.addEventListener("click", () => {
      hideSourceMenu();
      setSidebarPref(`${section}-sort`, value);
      refresh();
    });
    return button;
  });
  sourceMenu.replaceChildren(heading, ...options);
  sourceMenu.classList.remove("hidden");
  const box = anchor.getBoundingClientRect();
  const { width, height } = sourceMenu.getBoundingClientRect();
  sourceMenu.style.left = `${Math.max(8, Math.min(box.left, window.innerWidth - width - 8))}px`;
  // A low conversation header may need its menu above the anchor.
  const top = box.bottom + 4;
  sourceMenu.style.top = `${top + height <= window.innerHeight - 8
    ? top : Math.max(8, box.top - height - 4)}px`;
}

/**
 * Check sources for an open project, or add them to a new project's preview.
 *
 * @param paths Local paths provided by a native dialog or drag-and-drop.
 */
function addSources(paths) {
  if (busy || !paths.length) return;
  if (ready) {
    // Check first: the dialog shows what would be added and left out.
    error.classList.add("hidden");
    setBusy(true, "Checking the sources…");
    bridge.checkProjectSources(JSON.stringify(paths));
    return;
  }
  for (const path of paths) {
    const clean = String(path).trim();
    if (clean && !selectedSources.includes(clean)) selectedSources.push(clean);
  }
  previewSources();
}

/**
 * Return nonempty, lowercase custom suffixes from the settings field.
 * @returns Nonempty custom suffix strings.
 */
function fileTypes() {
  return byId("extensions").value.split(",").map((value) => value.trim().toLowerCase()).filter(Boolean);
}

/**
 * List the file types the new project copies: its type's own and the extra
 * types typed in Settings. The preview offers only these, so every file the
 * user can tick is one project creation accepts.
 *
 * @returns File name endings, each once.
 */
function projectFileTypes() {
  return [...new Set([...profile.extensions, ...fileTypes()])];
}

/**
 * Request a backend metadata scan for the current source selection.
 */
function previewSources() {
  if (bridge && profile && selectedSources.length) {
    clearError();
    setBusy(true, "Scanning selected sources…");
    bridge.previewSources(
      JSON.stringify(selectedSources), JSON.stringify(projectFileTypes()),
      Number(byId("max-file-bytes").value), "",
    );
  }
}

/**
 * Forget what the preview found in one of the chosen sources.
 *
 * @param path File or folder that is no longer chosen.
 */
function forgetPreview(path) {
  previewRoots.delete(path);
  previewSkipped.delete(path);
  checkedFiles.delete(path);
}

/**
 * Empty the list of sources chosen for a new project.
 */
function clearSelectedSources() {
  selectedSources.length = 0;
  previewRoots.clear();
  previewSkipped.clear();
  checkedFiles.clear();
  renderPreview();
}

/**
 * Discard only failed or unvalidated roots after a source preview.
 *
 * @param failed Backend failure rows indexed by the requested selection.
 * @param rejected Whether the complete preview was rejected.
 */
function discardFailedPreview(failed, rejected = false) {
  const indices = new Set(failed.map((item) => item.index));
  for (let index = selectedSources.length - 1; index >= 0; index--) {
    const path = selectedSources[index];
    if (!indices.has(index) && (!rejected || previewRoots.has(path))) continue;
    selectedSources.splice(index, 1);
    forgetPreview(path);
  }
}

/**
 * Accept a successful or partial source preview without losing old checks.
 *
 * @param data The preview event containing ordered roots and failures.
 */
function receiveSourcePreview(data) {
  const failed = data.failed_sources || [];
  discardFailedPreview(failed);
  data.roots.forEach((root, index) => {
    const original = selectedSources[index];
    const previous = checkedFiles.get(original) || checkedFiles.get(root.path);
    selectedSources[index] = root.path;
    if (original !== root.path) forgetPreview(original);
    previewRoots.set(root.path, root.files);
    previewSkipped.set(root.path, root.skipped || []);
    const offered = [
      ...root.files,
      ...(root.skipped || []).filter((item) => isOversizedSkippedFile(item)).map((item) => item.path),
    ];
    checkedFiles.set(
      root.path,
      previous ? new Set(offered.filter((file) => previous.has(file))) : new Set(root.files),
    );
  });
  renderPreview();
  setBusy(false);
  if (failed.length) {
    showError("Could not inspect selected sources: " + failed.map((item) => `${item.path}: ${item.message}`).join("; "));
  } else {
    clearError();
  }
}

/**
 * Add "(1 folder, 25 files)" after a workspace folder's name: what the
 * folder directly contains, not its nested levels.
 *
 * @param folder A tree-folder element built by branch().
 */
function showFolderCount(folder) {
  const summary = folder.querySelector(":scope > summary");
  const name = [...summary.childNodes].find((node) => node.nodeType === Node.TEXT_NODE);
  if (!name) return;
  const plural = (count, word) => `${count} ${word}${count === 1 ? "" : "s"}`;
  const folders = Number(folder.dataset.folders || 0);
  const files = Number(folder.dataset.files || 0);
  const parts = [
    folders ? plural(folders, "folder") : "",
    files ? plural(files, "file") : "",
  ].filter(Boolean);
  const count = document.createElement("span");
  count.className = "tree-count";
  count.textContent = ` (${parts.join(", ") || "empty"})`;
  name.after(count);
}

/**
 * Build a nested selection tree with tri-state folder checkboxes.
 *
 * @param name Displayed folder label.
 * @param children Tree node with directory children and file paths.
 * @param paths Descendant paths used to compute folder selection.
 * @param selection Mutable Set of checked paths.
 * @param depth Nesting depth; the top-level branch starts expanded.
 * @param enabled Allowed paths, or null to enable every path.
 * @param reasons Path-to-explanation mapping for skipped entries.
 * @param selectable True gives each row a checkbox (the source preview).
 *   False gives plain rows (the workspace tree), so clicking a file's
 *   name does not also click its delete button.
 * @param workspacePath Explicit workspace path, including empty folders.
 * @returns New details element containing the branch.
 */
function branch(name, children, paths, selection, depth = 0, enabled = null, reasons = {}, selectable = true, workspacePath = null) {
  const details = document.createElement("details");
  details.className = "tree-folder";
  const ownPath = workspacePath ?? (selectable ? null : name);
  const key = `${name}|${paths[0] || ownPath || ""}`;
  if (depth < 1 || expandedFolders.has(key)) details.open = true;
  details.addEventListener("toggle", () => {
    if (!details.isConnected) return;
    details.open ? expandedFolders.add(key) : expandedFolders.delete(key);
  });
  // Root-relative trees (the workspace) can recover the folder's own path.
  if (ownPath !== null) details.dataset.path = ownPath;
  else if (paths[0]) details.dataset.path = paths[0].split("/").slice(0, depth + 1).join("/");
  // Direct contents only (not nested levels), shown by the workspace tree.
  details.dataset.folders = String(children.directories.size);
  details.dataset.files = String(children.files.length);
  const summary = document.createElement("summary");
  if (selectable) {
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    const available = enabled ? paths.filter((path) => enabled.has(path)) : paths;
    checkbox.checked = available.length > 0 && available.every((path) => selection.has(path));
    checkbox.indeterminate = available.some((path) => selection.has(path)) && !checkbox.checked;
    checkbox.disabled = available.length === 0;
    checkbox.addEventListener("click", (event) => event.stopPropagation());
    checkbox.addEventListener("change", () => {
      available.forEach((path) => checkbox.checked ? selection.add(path) : selection.delete(path));
      renderPreview();
    });
    summary.append(checkbox);
  }
  summary.append(document.createTextNode(name));
  details.append(summary);
  const content = document.createElement("div");
  content.className = "tree-children";
  for (const [folder, node] of [...children.directories].sort()) {
    const childPath = ownPath === null ? null : `${ownPath}/${folder}`;
    content.append(branch(folder, node, allFiles(node), selection, depth + 1, enabled, reasons, selectable, childPath));
  }
  for (const file of children.files.sort()) {
    // A label forwards clicks to its first control, so plain rows are divs.
    const row = document.createElement(selectable ? "label" : "div");
    row.className = "tree-file";
    row.dataset.path = file;
    if (selectable) {
      const check = document.createElement("input");
      check.type = "checkbox";
      check.checked = selection.has(file);
      check.disabled = enabled !== null && !enabled.has(file);
      check.addEventListener("change", () => {
        check.checked ? selection.add(file) : selection.delete(file);
        renderPreview();
      });
      row.append(check);
    }
    row.append(document.createTextNode(file.split("/").pop()));
    if (reasons[file]) {
      const reason = document.createElement("small");
      reason.className = "skip-reason";
      reason.textContent = reasons[file];
      row.append(reason);
    }
    content.append(row);
  }
  details.append(content);
  return details;
}

/**
 * Flatten a tree node into its descendant file paths.
 *
 * @param node Node containing files and a Map of directories.
 * @returns Flat array of descendant paths.
 */
function allFiles(node) {
  return [...node.files, ...[...node.directories.values()].flatMap(allFiles)];
}

/**
 * Group forward-slash-separated file paths into directory nodes.
 *
 * @param files Relative file paths to group; the input is not modified.
 * @returns Root tree node.
 */
function fileTree(files) {
  const root = { directories: new Map(), files: [] };
  for (const file of files) {
    // Trailing slashes represent real empty or nonempty folders, not files.
    const directory = file.endsWith("/");
    const parts = file.split("/").filter(Boolean);
    let node = root;
    const folders = directory ? parts : parts.slice(0, -1);
    for (const folder of folders) {
      if (!node.directories.has(folder)) node.directories.set(folder, { directories: new Map(), files: [] });
      node = node.directories.get(folder);
    }
    if (!directory) node.files.push(file);
  }
  return root;
}

/**
 * Identify files that may be included by explicitly raising the size limit.
 *
 * @param item Skipped-file preview row with a reason code.
 * @returns Whether explicit selection can override the size limit.
 */
function isOversizedSkippedFile(item) {
  return selectionReasonCodes !== null
    && item.reason_code === selectionReasonCodes.FILE_TOO_LARGE;
}

/**
 * Say briefly why a preview file cannot be ticked.
 *
 * @param item Skipped-file preview row with a reason code.
 * @returns Short text shown next to the file.
 */
function skippedReason(item) {
  if (isOversizedSkippedFile(item)) return "Above current limit · check to include";
  if (selectionReasonCodes !== null
      && item.reason_code === selectionReasonCodes.FILE_TYPE_NOT_SELECTED) {
    return "File type not included";
  }
  return item.reason;
}

/**
 * Rebuild source trees, counts, and removal controls from preview state.
 */
function renderPreview() {
  const tree = byId("file-tree");
  tree.replaceChildren();
  let total = 0;
  let selected = 0;
  let unavailable = 0;
  for (const rootPath of selectedSources) {
    const files = previewRoots.get(rootPath) || [];
    const skipped = previewSkipped.get(rootPath) || [];
    const oversized = skipped.filter((item) => isOversizedSkippedFile(item) && Number(item.size_bytes) > 0);
    const offered = new Set([...files, ...oversized.map((item) => item.path)]);
    const chosen = checkedFiles.get(rootPath) || new Set();
    total += files.length + skipped.length;
    unavailable += skipped.length - oversized.length;
    selected += [...chosen].filter((file) => offered.has(file)).length;
    const holder = document.createElement("div");
    holder.className = "source-root";
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "source-remove";
    remove.textContent = "Remove";
    remove.addEventListener("click", () => {
      selectedSources.splice(selectedSources.indexOf(rootPath), 1);
      forgetPreview(rootPath);
      renderPreview();
    });
    const reasons = Object.fromEntries(skipped.map((item) => [item.path, skippedReason(item)]));
    const all = [...files, ...skipped.map((item) => item.path)];
    holder.append(branch(rootPath, fileTree(all), all, chosen, 0, offered, reasons), remove);
    tree.append(holder);
  }
  byId("scope-count").textContent = `${selected} of ${total} files selected`
    + (unavailable ? ` · ${unavailable} unavailable` : "");
  byId("scope").classList.toggle("hidden", selectedSources.length === 0);
}

/**
 * Retain the current backend model fields in the local profile object.
 */
function saveModelFields() {
  if (!profile) return;
  profile[`chat_${activeBackend}`] = byId("chat-model").value.trim();
  profile[`embedding_${activeBackend}`] = byId("embedding-model").value.trim();
}

/**
 * Filter presets by role, backend, and any required query format.
 *
 * @param role Model role to show: chat or embedding.
 * @returns Matching model-preset records.
 */
function compatibleChoices(role) {
  // Chat and embedding models need not share a family. Each must support its
  // own role, the chosen backend, and (for embedding) the query format.
  return modelChoices.filter((choice) => choice.role === role
    && choice.backend === activeBackend
    && (!choice.query_format || choice.query_format === byId("query-format").value));
}

/**
 * Show whether a compatible cached chat-and-embedding pair is known.
 */
function refreshModelStatus() {
  const hasBoth = ["chat", "embedding"].every((role) =>
    compatibleChoices(role).some((choice) => cachedModels.has(choice.model_id)));
  byId("models-hint").classList.add("hidden");
  byId("open-models").classList.toggle("models-needed", !hasBoth);
}

const DEFAULT_LEVEL = 2;
const MAX_SEARCH_DEPTH = 200;

const cloneLevels = (levels) => (levels || []).map((level) => ({ ...level }));

/**
 * Return the saved effort levels for the active backend.
 *
 * @returns Five {name, model} records, or none before settings load.
 */
function currentLevels() {
  return savedLevels[activeBackend] || defaultLevels[activeBackend] || [];
}

/**
 * Return the saved search-depth steps (passages per step).
 *
 * @returns Five numbers of passages, or nothing before settings load.
 */
function currentDepth() {
  return savedDepth || defaultDepth;
}

/**
 * Return the saved intent router model for the active backend.
 *
 * @returns Model ID, or empty before settings load.
 */
function currentRouter() {
  return savedRouters[activeBackend] || defaultRouters[activeBackend] || "";
}

/**
 * Report a cached model's role: chat, embedding, or other.
 *
 * @param id Model ID.
 * @returns Role from the cache scan, the preset catalog, or the name.
 */
function modelRole(id) {
  if (modelRoles[id]) return modelRoles[id];
  const preset = modelChoices.find((choice) => choice.model_id === id);
  if (preset) return preset.role;
  return /embed/i.test(id) ? "embedding" : "other";
}

/**
 * List dropdown choices: cached models of a role plus the current value.
 *
 * @param role chat or embedding.
 * @param current Model already chosen, kept even when not downloaded.
 * @returns Sorted model IDs.
 */
function roleModelIds(role, current) {
  const ids = [...cachedModels].filter((id) => modelRole(id) === role);
  if (current && !ids.includes(current)) ids.push(current);
  return ids.sort((left, right) => left.localeCompare(right));
}

/**
 * Build a model dropdown; models that are not downloaded are marked.
 * @param ids Model IDs offered in the dropdown.
 * @param value Currently chosen model ID.
 * @param label Accessible label of the model selector.
 * @param markThinking Whether to add the template-switch probe label.
 * @returns The ``select`` element.
 */
function modelSelect(ids, value, label, markThinking = false) {
  const select = document.createElement("select");
  select.className = "model-select";
  select.setAttribute("aria-label", label);
  for (const id of ids) {
    const option = document.createElement("option");
    option.value = id;
    const name = markThinking ? `${id}${thinkingMark(id)}` : id;
    option.textContent = cachedModels.has(id) ? name : `${name} (not downloaded)`;
    select.append(option);
  }
  select.value = value;
  select.disabled = busy;
  return select;
}

/**
 * Check whether a cached model's template rendered different prompts
 * with enable_thinking on and off. This does not test model reasoning.
 *
 * Missing models or templates that could not be checked are unknown.
 *
 * @param id Model identifier or local path.
 * @returns True only for a detected template prompt difference.
 */
function modelHasThinkingSwitch(id) {
  return thinkingSwitches[id] === true;
}

/**
 * Label the template probe outcome, or return "" when unknown.
 *
 * @param id Model identifier or local path.
 * @returns A template-switch label, or "" when no result is available.
 */
function thinkingMark(id) {
  if (thinkingSwitches[id] === true) {
    return " · thinking switch detected";
  }
  return thinkingSwitches[id] === false
    ? " · no template switch detected" : "";
}

/**
 * Show a Download button under a row whose model is not cached.
 * @param id Model identifier shown by this row.
 * @param installed Whether the chosen backend is installed.
 * @returns Note with a button, or null if nothing can be downloaded.
 */
function downloadNotice(id, installed) {
  if (!id || cachedModels.has(id) || id.startsWith("/") || id.startsWith(".")) return null;
  const notice = document.createElement("div");
  notice.className = "model-missing";
  const text = document.createElement("small");
  text.textContent = "Not downloaded";
  const download = document.createElement("button");
  download.type = "button";
  download.className = "primary";
  download.textContent = "Download";
  download.disabled = busy || !installed;
  // An explicit Download click authorizes this download. On the start
  // screen it only downloads: nothing is saved before a project exists.
  download.addEventListener("click", () => (ready ? applyModelEdits(false, id) : downloadModelOnly(id)));
  notice.append(text, download);
  return notice;
}

/**
 * Build a model group heading with its Restore defaults button.
 * @param role Model role whose defaults can be restored.
 * @param title Visible model-group heading.
 * @returns The heading element.
 */
function modelGroupHeader(role, title) {
  const header = document.createElement("div");
  header.className = "model-group-header";
  const heading = document.createElement("h3");
  heading.textContent = title;
  const groupKeys = { chat: "effort_levels", depth: "search_depth",
    router: "router_models", embedding: "embedding_models" };
  heading.dataset.settingsKey = `model_settings.${groupKeys[role]}`;
  const restore = document.createElement("button");
  restore.type = "button";
  restore.className = "secondary restore-defaults";
  restore.textContent = "Restore defaults";
  restore.setAttribute("aria-label", `Restore default ${title.toLowerCase()}`);
  restore.dataset.role = role;
  restore.disabled = busy || !hasModelChanges(role);
  restore.addEventListener("click", () => restoreDefaultModels(role));
  header.append(heading, restore);
  return header;
}

/**
 * Remember a field's value when the user enters it, so a refused edit can
 * be put back.
 *
 * @param input Text or number field.
 */
function rememberValue(input) {
  input.addEventListener("focus", () => { input.dataset.before = input.value; });
}

/**
 * Check a start-screen edit at once, as Prepare project would: a refused
 * value is put back and explained; nothing is saved before the project
 * exists.
 *
 * @param input The edited field, if known.
 * @param problem Why the values are refused, or "".
 */
function keepNewProjectValue(input, problem) {
  if (problem) {
    if (input && input.dataset.before !== undefined) input.value = input.dataset.before;
    byId("model-download-status").textContent = problem;
  } else if (input && input.value !== input.dataset.before) {
    byId("model-download-status").textContent = "Kept for the new project.";
  }
}

/**
 * Save a typed field when the user presses Enter or leaves it, not on each
 * key or number-arrow click.
 *
 * @param input Text or number field.
 * @param save Function that saves the field's change.
 */
function saveOnEnter(input, save) {
  rememberValue(input);
  input.addEventListener("blur", save);
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter") { event.preventDefault(); event.target.blur(); }
  });
}

/**
 * Build the effort-level rows, the embedding choice, and the cache listing.
 */
function renderModelsPanel() {
  const host = byId("model-list");
  const focused = document.activeElement?.closest?.("[data-focus-key]")?.dataset.focusKey;
  host.replaceChildren();
  const depthHost = byId("search-depth");
  depthHost.replaceChildren();
  const installed = installedBackends[activeBackend];
  const mlx = activeBackend === "mlx";
  // Only a missing backend needs a note above the levels.
  const repair = installCommands[activeBackend] || "the KíLín installer";
  byId("models-backend").textContent = installed ? ""
    : `${activeBackend.toUpperCase()} packages are not installed. Install them with ${repair}, then restart KíLín.`;
  byId("models-backend").classList.toggle("hidden", Boolean(installed));

  const chat = document.createElement("section");
  chat.className = "model-group";
  chat.append(modelGroupHeader("chat", "Effort levels"));
  if (!mlx) {
    // PyTorch cannot switch models per question.
    const hint = document.createElement("p");
    hint.className = "hint";
    hint.textContent = "PyTorch answers every level with one model.";
    chat.append(hint);
  }
  const columns = document.createElement("div");
  columns.className = "level-row level-columns";
  columns.setAttribute("aria-hidden", "true");
  for (const label of ["Level", "Language model"]) {
    const cell = document.createElement("span");
    cell.textContent = label;
    cell.dataset.settingsKey = label === "Level"
      ? "model_settings.effort_levels.name"
      : "model_settings.effort_levels.model";
    columns.append(cell);
  }
  chat.append(columns);
  draftLevels.forEach((level, index) => {
    const row = document.createElement("div");
    row.className = "level-row";
    const name = document.createElement("input");
    name.type = "text";
    name.className = "level-name";
    name.maxLength = 24;
    name.value = level.name;
    name.disabled = busy;
    name.dataset.focusKey = `name-${index}`;
    name.setAttribute("aria-label", `Name of effort level ${index + 1}`);
    name.addEventListener("input", () => {
      level.name = name.value;
      refreshRestoreButtons();
    });
    saveOnEnter(name, saveModelEdits);
    // Answers think only with these models; routing never does.
    const select = modelSelect(roleModelIds("chat", level.model), level.model,
      `Language model for ${level.name || `level ${index + 1}`}`, true);
    select.dataset.focusKey = `model-${index}`;
    select.addEventListener("change", () => {
      // Other backends cannot switch models per level: one model for all.
      for (const target of mlx ? [level] : draftLevels) target.model = select.value;
      byId("chat-model").value = draftLevels[DEFAULT_LEVEL].model;
      renderModelsPanel();
      saveModelEdits();
    });
    row.append(name, select);
    chat.append(row);
    const notice = downloadNotice(level.model, installed);
    if (notice) chat.append(notice);
  });
  host.append(chat);

  // Search depth: how many passages each step of the composer's second
  // slider retrieves. Shown in Answers; applied with the model changes.
  const depth = document.createElement("section");
  depth.className = "model-group";
  depth.append(modelGroupHeader("depth", "Search depth"));
  const steps = document.createElement("div");
  steps.className = "depth-row";
  draftDepth.forEach((value, index) => {
    const cell = document.createElement("label");
    cell.className = "depth-step";
    const caption = document.createElement("span");
    caption.textContent = `Step ${index + 1}`;
    const input = document.createElement("input");
    input.type = "number";
    input.min = "1";
    input.max = String(MAX_SEARCH_DEPTH);
    input.step = "1";
    input.value = String(value);
    input.disabled = busy;
    input.dataset.focusKey = `depth-${index}`;
    input.setAttribute("aria-label", `Search depth step ${index + 1}, in passages`);
    input.addEventListener("input", () => {
      draftDepth[index] = Number(input.value);
      refreshRestoreButtons();
    });
    saveOnEnter(input, saveModelEdits);
    cell.append(caption, input);
    steps.append(cell);
  });
  depth.append(steps);
  depthHost.append(depth);

  const router = document.createElement("section");
  router.className = "model-group";
  router.append(modelGroupHeader("router", "Intent model"));
  const routerRow = document.createElement("div");
  routerRow.className = "model-row";
  // Marked like the levels; picking the intent runs with thinking off.
  const routerSelect = modelSelect(roleModelIds("chat", draftRouter), draftRouter, "Intent model", true);
  routerSelect.dataset.focusKey = "router";
  routerSelect.addEventListener("change", () => {
    draftRouter = routerSelect.value;
    renderModelsPanel();
    saveModelEdits();
  });
  routerRow.append(routerSelect);
  router.append(routerRow);
  const routerNotice = downloadNotice(draftRouter, installed);
  if (routerNotice) router.append(routerNotice);
  host.append(router);

  const embedding = document.createElement("section");
  embedding.className = "model-group";
  embedding.append(modelGroupHeader("embedding", "Embedding model"));
  const current = byId("embedding-model").value.trim();
  const row = document.createElement("div");
  row.className = "model-row";
  const select = modelSelect(roleModelIds("embedding", current), current, "Embedding model");
  select.dataset.focusKey = "embedding";
  select.addEventListener("change", () => {
    byId("embedding-model").value = select.value;
    renderModelsPanel();
    saveModelEdits();
  });
  row.append(select);
  embedding.append(row);
  const notice = downloadNotice(current, installed);
  if (notice) embedding.append(notice);
  host.append(embedding);
  applySettingsHelp(host);
  applySettingsHelp(depthHost);
  if (focused) {
    (host.querySelector(`[data-focus-key="${focused}"]`)
      || depthHost.querySelector(`[data-focus-key="${focused}"]`))?.focus();
  }
}

/**
 * Enable each Restore defaults button only when it would change something.
 */
function refreshRestoreButtons() {
  for (const button of document.querySelectorAll("#model-list .restore-defaults, #search-depth .restore-defaults")) {
    button.disabled = busy || !hasModelChanges(button.dataset.role);
  }
}

/**
 * Return the built-in embedding model for the active backend.
 *
 * @returns Model ID.
 */
function defaultEmbeddingModel() {
  // From defaults.json (sent by the engine); the catalog is a fallback.
  return defaultEmbeddings[activeBackend]
    || compatibleChoices("embedding")[0]?.model_id
    || backendChoices("embedding")[0]?.model_id || "";
}

/**
 * Report whether a group differs from its built-in defaults.
 *
 * @param role chat (effort levels), depth (search depth), router, or
 *   embedding.
 * @returns True when restoring defaults would change something.
 */
function hasModelChanges(role) {
  if (role === "chat") {
    return JSON.stringify(draftLevels) !== JSON.stringify(defaultLevels[activeBackend] || []);
  }
  if (role === "depth") return JSON.stringify(draftDepth) !== JSON.stringify(defaultDepth);
  if (role === "router") return draftRouter !== (defaultRouters[activeBackend] || "");
  return byId("embedding-model").value.trim() !== defaultEmbeddingModel()
    || byId("query-format").value !== "qwen3";
}

/**
 * Return a role's presets for the active backend, ignoring query format.
 *
 * @param role Model role: chat or embedding.
 * @returns Matching model-preset records.
 */
function backendChoices(role) {
  return modelChoices.filter((choice) =>
    choice.role === role && choice.backend === activeBackend);
}

/**
 * Reset a group to its built-in values; Close applies the change.
 *
 * @param role chat (effort levels) or embedding.
 */
function restoreDefaultModels(role) {
  if (busy) return;
  if (role === "chat") {
    draftLevels = cloneLevels(defaultLevels[activeBackend]);
    if (draftLevels.length) byId("chat-model").value = draftLevels[DEFAULT_LEVEL].model;
  } else if (role === "depth") {
    draftDepth = [...defaultDepth];
  } else if (role === "router") {
    draftRouter = defaultRouters[activeBackend] || draftRouter;
  } else {
    byId("query-format").value = "qwen3";
    byId("embedding-model").value = defaultEmbeddingModel();
  }
  refreshModelStatus();
  renderModelsPanel();
  saveModelEdits();
}

/**
 * Return the selected answering model and available inspection identities.
 *
 * @returns The open project, backend, chosen model, all models by backend,
 *   thinking mode and temperatures.
 */
function modelGenerationContext() {
  const levels = currentLevels();
  const selected = activeBackend === "mlx" ? levels[selectedModelLevel]?.model
    : byId("chat-model").value;
  const models = {};
  for (const backend of ["mlx", "torch"]) {
    const ids = new Set((savedLevels[backend] || defaultLevels[backend] || [])
      .map((level) => level.model));
    if (profile?.[`chat_${backend}`]) ids.add(profile[`chat_${backend}`]);
    for (const choice of modelChoices) {
      if (choice.backend === backend && choice.role === "chat") ids.add(choice.model_id);
    }
    for (const id of roleModelIds("chat", "")) ids.add(id);
    for (const [id, records] of Object.entries(savedLLMOverrides)) {
      if (records[backend]) ids.add(id);
    }
    if (backend === activeBackend && selected) ids.add(selected);
    models[backend] = [...ids].filter(Boolean).sort((a, b) => a.localeCompare(b));
  }
  const settings = answerSettingsSave.queued || answerSettingsSave.pending?.settings
    || confirmedAnswerSettings();
  return { project: ready ? openProjectPath : "", backend: activeBackend,
    model_id: selected, thinking: settings.thinking, models,
    available: Boolean(profile && bridge && !answerSettingsSave.uncertain),
    block_unrequested_cjk: profile?.block_unrequested_cjk ?? true,
    temperatures: [settings.nonthinking_temperature, settings.thinking_temperature] };
}

/**
 * Show one Settings tab and hide the sections of the others.
 *
 * @param name Project settings tab name.
 */
function showSettingsTab(name) {
  settingsTab = name;
  // The open project's tools, read fresh each time the tab is shown.
  if (name === "tools") requestToolSettings();
  if (["intents", "indexing", "memory"].includes(name)) {
    requestProjectBehavior();
  }
  if (name === "memory" && bridge && ready && openProjectPath) {
    bridge.requestMemoryStatus(openProjectPath);
    requestMemoryMessages();
  }
  for (const tab of document.querySelectorAll(".settings-tab")) {
    const selected = tab.dataset.tab === name;
    tab.classList.toggle("active", selected);
    tab.setAttribute("aria-selected", String(selected));
    // Arrow keys move between tabs; Tab moves into the shown one.
    tab.tabIndex = selected ? 0 : -1;
  }
  for (const section of document.querySelectorAll("#models-panel [data-settings-tab]")) {
    section.classList.toggle("tab-hidden", section.dataset.settingsTab !== name);
  }
  globalThis.kilinModelGenerationPanel?.refreshIfOpen();
}

/**
 * Ask for the open project's tools, or say that a project must be open.
 */
function requestToolSettings() {
  if (bridge && openProjectPath) {
    bridge.requestToolSettings();
    return;
  }
  const hint = document.createElement("p");
  hint.className = "hint";
  hint.textContent = "Open a project to see its tools.";
  byId("tool-settings").replaceChildren(hint);
}

/**
 * Close the active tooltip and return it to its setting's label.
 *
 * The tooltip is portaled to the document while visible so the scrollable
 * Settings dialog cannot clip it. Returning it preserves label ownership
 * and avoids orphaned nodes when the Settings panel is reconstructed.
 */
function dismissSettingsHelp() {
  if (!activeSettingsHelp) return;
  const { wrapper, trigger, tooltip } = activeSettingsHelp;
  tooltip.classList.remove("is-visible");
  wrapper.append(tooltip);
  wrapper.classList.remove("is-open");
  trigger.setAttribute("aria-expanded", "false");
  activeSettingsHelp = null;
}

/**
 * Keep the tooltip inside the viewport and aligned with its help icon.
 *
 * The small panel can scroll independently of the page, so screen-relative
 * coordinates must be recalculated when the page or Settings panel scrolls.
 */
function positionSettingsHelp() {
  if (!activeSettingsHelp) return;
  const { trigger, tooltip } = activeSettingsHelp;
  if (trigger.isConnected === false) {
    dismissSettingsHelp();
    return;
  }
  const icon = trigger.getBoundingClientRect();
  const card = trigger.closest?.(".models-card")?.getBoundingClientRect();
  if (card && (icon.bottom < card.top || icon.top > card.bottom)) {
    dismissSettingsHelp();
    return;
  }
  const margin = 12;
  const gap = 6;
  const width = tooltip.getBoundingClientRect().width;
  const height = tooltip.getBoundingClientRect().height;
  const rightLimit = Math.max(margin, window.innerWidth - width - margin);
  const left = Math.max(margin, Math.min(icon.left, rightLimit));
  const below = icon.bottom + gap;
  const above = icon.top - height - gap;
  const top = below + height <= window.innerHeight - margin
    ? below : above >= margin ? above
      : Math.max(margin, Math.min(below,
        window.innerHeight - height - margin));
  tooltip.style.left = `${Math.round(left)}px`;
  tooltip.style.top = `${Math.round(top)}px`;
}

/**
 * Show one core-owned setting summary outside any clipping ancestor.
 *
 * @param wrapper Help control belonging to the setting label.
 * @param trigger Small focusable information button.
 * @param tooltip Summary node to show in the top-level document.
 * @param pinned Whether a click should keep it visible after hover ends.
 */
function showSettingsHelp(wrapper, trigger, tooltip, pinned = false) {
  if (activeSettingsHelp?.trigger !== trigger) dismissSettingsHelp();
  if (!activeSettingsHelp) {
    document.body.append(tooltip);
    tooltip.classList.add("is-visible");
    wrapper.classList.add("is-open");
    activeSettingsHelp = { wrapper, trigger, tooltip, pinned };
  } else if (pinned) {
    activeSettingsHelp.pinned = true;
  }
  trigger.setAttribute("aria-expanded", "true");
  positionSettingsHelp();
}

/**
 * Add reusable explanatory popovers to controls with canonical setting IDs.
 * Labels and summaries are provided by the core, never authored in the UI.
 *
 * @param root DOM subtree to decorate, or the document on first load.
 */
function applySettingsHelp(root = document) {
  if (!settingsCatalog?.settings) return;
  for (const label of root.querySelectorAll("[data-settings-key]")) {
    if (label.querySelector(".setting-help")) continue;
    const info = settingsCatalog.settings[label.dataset.settingsKey];
    if (!info) continue;
    // Keep the title and help icon together above a nested input.
    const caption = [...label.childNodes].find((node) =>
      node.nodeType === 3 && node.textContent.trim());
    const wrapper = document.createElement("span");
    wrapper.className = "setting-help";
    const trigger = document.createElement("button");
    trigger.className = "setting-help-trigger";
    trigger.type = "button";
    trigger.textContent = "i";
    trigger.setAttribute("aria-label", `Help: ${info.title}`);
    const tooltip = document.createElement("span");
    tooltip.className = "setting-help-popup";
    tooltip.setAttribute("role", "tooltip");
    const id = `setting-help-${++settingsHelpSequence}`;
    tooltip.id = id;
    tooltip.textContent = info.summary;
    trigger.setAttribute("aria-describedby", id);
    // A button nested in a label must not edit or submit that field.
    trigger.addEventListener("click", (event) => {
      event.preventDefault();
      event.stopPropagation();
      if (activeSettingsHelp?.trigger === trigger
          && activeSettingsHelp.pinned) {
        dismissSettingsHelp();
        trigger.blur();
      } else {
        showSettingsHelp(wrapper, trigger, tooltip, true);
      }
    });
    trigger.addEventListener("pointerenter", () => {
      showSettingsHelp(wrapper, trigger, tooltip);
    });
    trigger.addEventListener("pointerleave", () => {
      if (activeSettingsHelp?.trigger === trigger
          && !activeSettingsHelp.pinned
          && document.activeElement !== trigger) dismissSettingsHelp();
    });
    trigger.addEventListener("focus", () => {
      showSettingsHelp(wrapper, trigger, tooltip);
    });
    trigger.addEventListener("blur", () => {
      if (activeSettingsHelp?.trigger === trigger
          && !trigger.matches(":hover")) dismissSettingsHelp();
    });
    trigger.addEventListener("keydown", (event) => {
      if (event.key !== "Escape") return;
      dismissSettingsHelp();
      trigger.blur();
      event.stopPropagation();
    });
    trigger.setAttribute("aria-expanded", "false");
    wrapper.append(trigger, tooltip);
    const captionGroup = document.createElement("span");
    captionGroup.className = "setting-help-caption";
    captionGroup.append(document.createTextNode(info.title), wrapper);
    if (caption) label.replaceChild(captionGroup, caption);
    else label.append(captionGroup);
  }
}

// Reposition the portaled popup as its anchor moves inside Settings.
window.addEventListener("resize", positionSettingsHelp);
document.addEventListener("scroll", positionSettingsHelp, true);
// Clicking elsewhere dismisses a tooltip opened explicitly by clicking.
document.addEventListener("click", (event) => {
  if (event.target.closest?.(".setting-help")) return;
  dismissSettingsHelp();
});

/**
 * Turn a setting name such as "max_model_calls" into "Max model calls".
 *
 * @param key Setting name from a tool's defaults.json.
 * @returns Label for the setting.
 */
function settingLabel(key) {
  const words = key.replaceAll("_", " ");
  return words.charAt(0).toUpperCase() + words.slice(1);
}

/**
 * Build the field for one tool setting, chosen by its value's type.
 *
 * @param key Setting name.
 * @param value Current value: a Boolean, number, string, or list.
 * @param toolName Registered owner of the setting.
 * @returns Label element holding the field.
 */
function toolSettingField(key, value, toolName) {
  const label = document.createElement("label");
  label.dataset.settingsKey = `tools.${toolName}.${key}`;
  const input = document.createElement("input");
  input.dataset.key = key;
  if (typeof value === "boolean") {
    label.className = "check-row";
    input.type = "checkbox";
    input.checked = value;
    input.dataset.kind = "boolean";
    label.append(input, ` ${settingLabel(key)}`);
    return label;
  }
  if (typeof value === "number") {
    input.type = "number";
    input.step = Number.isInteger(value) ? "1" : "any";
    input.value = String(value);
    input.dataset.kind = "number";
  } else if (Array.isArray(value)) {
    input.type = "text";
    input.value = value.join(", ");
    input.placeholder = "Comma-separated";
    input.dataset.kind = "list";
  } else {
    input.type = "text";
    input.value = String(value ?? "");
    input.dataset.kind = "text";
  }
  label.append(settingLabel(key), input);
  return label;
}

/**
 * Read a tool's fields back into setting values.
 *
 * @param fields Container of the tool's setting fields.
 * @returns Setting names and values to save.
 */
function toolSettingValues(fields) {
  const values = {};
  for (const input of fields.querySelectorAll("input[data-key]")) {
    const kind = input.dataset.kind;
    values[input.dataset.key] = kind === "boolean" ? input.checked
      : kind === "number" ? Number(input.value)
        : kind === "list" ? input.value.split(",").map((item) => item.trim()).filter(Boolean)
          : input.value;
  }
  return values;
}

/**
 * Show the project's tools, each with its settings built from the tool's
 * defaults.json as fields.
 *
 * @param data The ``tool_settings`` event: ``tools``, and for a save the
 *   ``tool`` with ``saved`` or ``error``.
 */
function renderToolSettings(data) {
  const holder = byId("tool-settings");
  const open = new Set([...holder.querySelectorAll("details.tool-settings[open]")].map((item) => item.dataset.tool));
  if (data.tool) open.add(data.tool);
  // Saving redraws the list; keep the field the user moved to.
  const focused = document.activeElement?.closest?.("#tool-settings") && document.activeElement.dataset.key
    ? [document.activeElement.closest("details.tool-settings").dataset.tool, document.activeElement.dataset.key]
    : null;
  holder.replaceChildren();
  if (!data.tools.length) {
    const hint = document.createElement("p");
    hint.className = "hint";
    hint.textContent = "This project type uses no tools.";
    holder.append(hint);
    return;
  }
  for (const tool of data.tools) {
    const item = document.createElement("details");
    item.className = "tool-settings";
    item.dataset.tool = tool.name;
    item.open = open.has(tool.name);
    const summary = document.createElement("summary");
    const name = document.createElement("code");
    name.textContent = tool.name;
    summary.append(name, ` ${tool.summary}`);
    const fields = document.createElement("div");
    fields.className = "tool-fields";
    // Values first, then the on/off switches together, one per row.
    const entries = Object.entries(tool.settings);
    for (const [key, value] of entries) if (typeof value !== "boolean") fields.append(toolSettingField(key, value, tool.name));
    for (const [key, value] of entries) if (typeof value === "boolean") fields.append(toolSettingField(key, value, tool.name));
    item.append(summary, fields);
    // Settings each use sets differently, such as a template, stay as set.
    const perIntent = Object.entries(tool.per_intent);
    if (perIntent.length) {
      const fixed = document.createElement("p");
      fixed.className = "hint";
      fixed.textContent = `Set by each use: ${perIntent.map(([intent, values]) =>
        `${settingLabel(intent)} (${Object.entries(values).map(([key, value]) => `${key} ${value}`).join(", ")})`).join("; ")}`;
      item.append(fixed);
    }
    const status = document.createElement("p");
    status.className = "hint tool-status";
    status.setAttribute("role", "status");
    if (data.tool === tool.name) status.textContent = data.error || (data.saved ? "Saved." : "");
    status.classList.toggle("tool-error", Boolean(data.tool === tool.name && data.error));
    // Like the other settings, a change is saved as soon as it is made.
    fields.addEventListener("change", () => {
      status.textContent = "Saving…";
      status.classList.remove("tool-error");
      bridge.saveToolSettings(tool.name, JSON.stringify(toolSettingValues(fields)));
    });
    const actions = document.createElement("div");
    actions.className = "tool-actions";
    const restore = document.createElement("button");
    restore.type = "button";
    restore.className = "secondary restore-defaults";
    restore.textContent = "Restore defaults";
    restore.setAttribute("aria-label", `Restore the default ${tool.name} settings`);
    restore.disabled = JSON.stringify(tool.settings) === JSON.stringify(tool.type_settings);
    restore.addEventListener("click", () => {
      status.textContent = "Saving…";
      bridge.saveToolSettings(tool.name, JSON.stringify(tool.type_settings));
    });
    actions.append(restore);
    item.append(actions, status);
    holder.append(item);
  }
  applySettingsHelp(holder);
  if (focused) holder.querySelector(`details[data-tool="${focused[0]}"] input[data-key="${focused[1]}"]`)?.focus();
}

// The core owns validation, persistence and revision. Only these editable
// DOM controls are local to the GUI.
let projectBehaviorData = null;
let behaviorSave = { nextId: 0, pending: null };
let projectPresentation = null;
// Ready-to-send questions about the open project's sources, as
// {intent, question}, up to three per intent, and welcome headings about
// them; empty means none. The question_suggestions event comes just before
// its project's "opened" event, which takes them from pending, and before
// each new empty chat of the open project, which uses them at once.
let sourceQuestions = [];
let sourceWelcome = [];
let pendingSourceQuestions = null;
let feedbackData = { project: "", revision: "", entries: {} };
let feedbackSave = { nextId: 0, pending: null };
let memoryIndexState = null;
let memorySyncPending = false;
let memoryMessagePage = null;
let memoryMessagesRequestedOffset = 0;
let memoryExcludeSave = {nextId: 0, pending: null};
let memoryNavigation = null;
let displayedMemoryProject = "";
let displayedMemoryRevision = "";

/**
 * Request the currently opened project's saved behavior configuration.
 * @param force Reload even when an editor already exists.
 */
function requestProjectBehavior(force = false) {
  const holder = byId("intent-settings");
  if (!bridge || !ready || !openProjectPath) {
    holder.textContent = "Open a project to customize its intents.";
    projectBehaviorData = null;
    showIndexingCapabilities();
    showMemoryPolicy();
    return;
  }
  if (!force && projectBehaviorData?.project === openProjectPath) return;
  if (behaviorSave.pending) return;
  if (force) {
    projectBehaviorData = null;
    displayedMemoryRevision = "";
  }
  holder.textContent = "Loading project behavior…";
  bridge.requestProjectBehavior();
}

/**
 * Construct a labeled form input from an effective JSON setting.
 * @param path Dotted JSON key identifying the setting.
 * @param title Human-readable field name.
 * @param value Effective setting value.
 * @param kind Field type: text, multiline, lines, number, select or checkbox.
 * @param options Optional select choices, range, and disabled flag.
 * @returns The labeled control container.
 */
function behaviorField(path, title, value, kind = "text", options = {}) {
  const label = document.createElement("label");
  label.className = kind === "checkbox" ? "check-row" : "behavior-field";
  const control = kind === "lines" || kind === "multiline"
    ? document.createElement("textarea")
    : kind === "select" ? document.createElement("select")
      : document.createElement("input");
  control.dataset.behaviorPath = path;
  control.dataset.behaviorKind = kind;
  if (kind === "select") {
    for (const [key, name] of options.choices || []) {
      const choice = document.createElement("option");
      choice.value = key;
      choice.textContent = name;
      control.append(choice);
    }
    control.value = value === null ? "inherit" : String(value);
  } else if (kind === "checkbox") {
    control.type = "checkbox";
    control.checked = Boolean(value);
  } else if (kind === "number") {
    control.type = "number";
    control.step = "1";
    if (options.min !== undefined) control.min = String(options.min);
    if (options.max !== undefined) control.max = String(options.max);
    control.value = String(value);
  } else if (kind === "lines") {
    control.value = (value || []).join("\n");
    control.rows = options.rows || 3;
  } else {
    control.value = value ?? "";
    if (kind === "multiline") control.rows = options.rows || 4;
  }
  control.disabled = Boolean(options.disabled);
  if (options.disabled) control.title = options.disabledMessage || "Not editable";
  if (kind === "checkbox") label.append(control, ` ${title}`);
  else label.append(title, control);
  return label;
}

/**
 * Display explicit inheritance or an override of answer guidance.
 * @param value Effective optional intent guidance.
 * @returns The two associated editing controls.
 */
function behaviorGuidance(value) {
  const group = document.createElement("div");
  group.className = "behavior-guidance";
  const mode = behaviorField("_guidance_mode", "Answer guidance",
    value === null ? "inherit" : "override", "select", {
      choices: [["inherit", "Inherit project guidance"],
        ["override", "Override for this intent"]],
    });
  const field = behaviorField("answer_guidance", "Override text", value ?? "",
    "multiline", { rows: 4 });
  field.querySelector("textarea").disabled = value === null;
  mode.querySelector("select").addEventListener("change", (event) => {
    field.querySelector("textarea").disabled = event.target.value === "inherit";
  });
  group.append(mode, field);
  return group;
}

/**
 * Edit named conditions without exposing runtime predicates in the GUI.
 * @param values Sparse local conditional-prompt settings.
 * @param scope Global or intent editor scope.
 * @param answer Whether editing project-owned final-answer guidance.
 * @returns Collapsed condition controls using the existing editor contract.
 */
function behaviorConditionalPrompts(values, scope, answer = false) {
  const panel = document.createElement("details");
  panel.className = "behavior-advanced";
  const heading = document.createElement("summary");
  heading.textContent = answer ? "Conditional answer guidance" : "Conditional instructions";
  const hint = document.createElement("p");
  hint.className = "hint";
  hint.textContent = answer
    ? "Project-owned text placed near the final request in ordinary answers."
    : "Applied only when the current answer has the relevant context. "
      + "Ordinary answers and opted-in tool operations use these instructions.";
  const prefix = answer ? "_conditional_answer" : "_conditional";
  panel.append(heading, hint);
  for (const [name, defaultText] of Object.entries(
    projectBehaviorData?.conditional_prompt_defaults || {})) {
    const value = values?.[name];
    const mode = value === undefined ? "inherit" : value === false ? "off"
      : value === true ? "default" : "custom";
    const choices = [["inherit", scope === "global"
      ? "Not configured" : "Inherit project setting"], ["off", "Disabled"]];
    if (!answer) choices.push(["default", "Framework default"]);
    choices.push(["custom", "Custom instruction"]);
    panel.append(behaviorField(`${prefix}_mode.${name}`, settingLabel(name),
      mode, "select", { choices }));
    panel.append(behaviorField(`${prefix}_text.${name}`, "Instruction text",
      typeof value === "string" ? value : answer ? "" : defaultText, "multiline",
      { rows: 3, disabled: mode !== "custom" }));
  }
  return panel;
}

/**
 * Turn an editor's controls into a complete JSON-compatible settings object.
 * @param editor The editor containing dotted-path controls.
 * @returns Current full values, excluding inactive source-first limits.
 */
function behaviorValues(editor) {
  const values = JSON.parse(editor.dataset.initial);
  for (const field of editor.querySelectorAll("[data-behavior-path]")) {
    const path = field.dataset.behaviorPath;
    if (path.startsWith("_conditional_mode.")
        || path.startsWith("_conditional_answer_mode.")) {
      const [prefix, name] = path.split(".");
      const key = prefix === "_conditional_answer_mode"
        ? "conditional_answer_guidance" : "conditional_prompts";
      const configured = values[key] ??= {};
      if (field.value === "inherit") delete configured[name];
      else if (field.value === "off") configured[name] = false;
      else if (field.value === "default") configured[name] = true;
      else {
        const text = editor.querySelector(
          `[data-behavior-path="${prefix.replace("_mode", "_text")}.${name}"]`).value.trim();
        if (!text) throw new Error("Custom conditional instructions cannot be empty.");
        configured[name] = text;
      }
      continue;
    }
    if (path.startsWith("_")) continue;
    const kind = field.dataset.behaviorKind;
    if (kind === "number" && (!field.value.trim()
        || !field.checkValidity() || !Number.isSafeInteger(Number(field.value)))) {
      throw new Error(`${settingLabel(path.split(".").at(-1))} must be a valid whole number.`);
    }
    const value = kind === "checkbox" ? field.checked
      : kind === "number" ? Number(field.value)
        : kind === "lines" ? field.value.split("\n").map((x) => x.trim()).filter(Boolean)
          : path === "thinking" ? field.value === "inherit" ? null : field.value === "on"
            : field.value;
    const segments = path.split(".");
    const leaf = segments.pop();
    let parent = values;
    for (const segment of segments) parent = parent[segment] ??= {};
    parent[leaf] = value;
  }
  if (editor.dataset.behaviorScope === "intent") {
    const mode = editor.querySelector('[data-behavior-path="_guidance_mode"]');
    if (mode?.value === "inherit") values.answer_guidance = null;
    if (values.retrieval.mode !== "search"
        || values.retrieval.strategy !== "source_first") {
      for (const name of ["max_sources", "passages_per_source",
        "max_passages", "evidence_tokens", "coverage", "grouped"]) {
        delete values.retrieval[name];
      }
    }
  }
  return values;
}

/**
 * Show fields whose meaning depends on the selected retrieval strategy.
 * @param editor An individual intent editor.
 */
function refreshBehaviorEditor(editor) {
  for (const mode of editor.querySelectorAll(
    '[data-behavior-path^="_conditional_mode."], [data-behavior-path^="_conditional_answer_mode."]')) {
    const path = mode.dataset.behaviorPath.replace("_mode", "_text");
    const text = editor.querySelector(
      `[data-behavior-path="${path}"]`);
    if (text) text.disabled = mode.value !== "custom";
  }
  if (editor.dataset.behaviorScope !== "intent") return;
  const mode = editor.querySelector('[data-behavior-path="retrieval.mode"]');
  const strategy = editor.querySelector('[data-behavior-path="retrieval.strategy"]');
  const limits = editor.querySelector(".behavior-source-limits");
  limits?.classList.toggle("hidden", mode?.value !== "search"
    || strategy?.value !== "source_first");
  const preview = editor.querySelector(".behavior-prompt-preview");
  if (preview) {
    const global = byId("intent-settings").querySelector(
      '[data-behavior-scope="global"] [data-behavior-path="system_prompt"]');
    const local = editor.querySelector('[data-behavior-path="system_prompt"]');
    preview.textContent = `${global?.value || ""}\n\n${local?.value || ""}`;
  }
}

/**
 * Collect all field values, including incomplete drafts.
 * @param editor The editor whose controls are captured.
 * @returns A list of path, value snapshots.
 */
function behaviorFieldDraft(editor) {
  return [...editor.querySelectorAll("[data-behavior-path]")].map((field) => ({
    path: field.dataset.behaviorPath,
    value: field.type === "checkbox" ? field.checked : field.value,
  }));
}

/**
 * Put unsaved values back into an editor that has been drawn again.
 *
 * @param editor Editor of the same scope as before.
 * @param fields Values from `behaviorFieldDraft`, if any were unsaved.
 */
function restoreBehaviorDraft(editor, fields = []) {
  for (const field of fields) {
    const control = [...editor.querySelectorAll("[data-behavior-path]")]
      .find((item) => item.dataset.behaviorPath === field.path);
    if (!control) continue;
    if (control.type === "checkbox") control.checked = field.value;
    else control.value = field.value;
  }
}

/**
 * Capture only dirty editors before refreshing after a different save.
 * @returns A map from editor identity to unsaved field snapshots.
 */
function behaviorDrafts() {
  const drafts = new Map();
  for (const editor of byId("intent-settings").querySelectorAll(
    ".behavior-editor")) {
    const values = behaviorFieldDraft(editor);
    if (JSON.stringify(values) !== editor.dataset.initialFields) {
      drafts.set(`${editor.dataset.behaviorScope}:${editor.dataset.intentId}`,
        values);
    }
  }
  return drafts;
}

/**
 * Save an independent behavior scope using the core's revision contract.
 * @param scope Memory or intent_memory.
 * @param intentId The owning intent ID, empty for project memory.
 * @param values Complete scope values.
 * @param status Result element for validation and confirmation.
 */
function saveMemoryBehavior(scope, intentId, values, status) {
  if (!bridge || !ready || !projectBehaviorData
      || projectBehaviorData.project !== openProjectPath) return;
  if (busy || behaviorSave.pending) {
    status.textContent = "Complete the current operation before saving.";
    return;
  }
  const requestId = ++behaviorSave.nextId;
  behaviorSave.pending = {
    requestId, project: openProjectPath, scope, intentId,
  };
  status.textContent = "Saving…";
  status.classList.remove("tool-error");
  bridge.saveProjectBehavior(openProjectPath, scope, intentId,
    JSON.stringify(values), projectBehaviorData.revision, requestId);
}

/**
 * Return the memory policy currently shown in Settings.
 * @returns Full project-level policy object.
 */
function memoryPolicyValues() {
  const limits = ["max-hits", "max-tokens"].map((name) => {
    const field = byId(`memory-${name}`);
    if (!field.value.trim() || !field.checkValidity()
        || !Number.isSafeInteger(Number(field.value))) {
      throw new Error("Memory limits must be positive whole numbers.");
    }
    return Number(field.value);
  });
  return {
    enabled: byId("memory-enabled").checked,
    questions: byId("memory-questions").value,
    answers: byId("memory-answers").value,
    max_hits: limits[0], max_tokens: limits[1],
    exclude_disliked_answers: byId("memory-exclude-disliked").checked,
  };
}

/**
 * Say that a part of Settings needs an open project, until one is open.
 * Another message in the same line stays.
 *
 * @param id Status line of this part.
 * @param message What the project is needed for.
 * @param opened Whether a project is open and its values are there.
 */
function showNeedsProject(id, message, opened) {
  const status = byId(id);
  if (!opened) status.textContent = message;
  else if (status.textContent === message) status.textContent = "";
}

/**
 * Present the saved memory policy without discarding unrelated draft edits.
 * @param draft Current unsaved settings, or null to render saved settings.
 */
function showMemoryPolicy(draft = null) {
  const data = projectBehaviorData?.project === openProjectPath
    ? projectBehaviorData.memory : null;
  const enabled = Boolean(ready && data);
  const ids = ["enabled", "questions", "answers", "max-hits", "max-tokens",
    "exclude-disliked"];
  const values = draft || data?.values;
  const changed = displayedMemoryProject !== openProjectPath
    || displayedMemoryRevision !== projectBehaviorData?.revision;
  if (values && (draft || changed)) {
    byId("memory-enabled").checked = values.enabled;
    byId("memory-questions").value = values.questions;
    byId("memory-answers").value = values.answers;
    byId("memory-max-hits").value = values.max_hits;
    byId("memory-max-tokens").value = values.max_tokens;
    byId("memory-exclude-disliked").checked = values.exclude_disliked_answers;
  }
  if (data) {
    displayedMemoryProject = openProjectPath;
    displayedMemoryRevision = projectBehaviorData.revision;
  }
  for (const name of ids) byId(`memory-${name}`).disabled = !enabled || busy;
  byId("save-memory-policy").disabled = !enabled || busy;
  byId("reset-memory-policy").disabled = !enabled || busy
    || JSON.stringify(data.values) === JSON.stringify(data.defaults);
  byId("sync-memory-index").disabled = !enabled || busy
    || !data.values.enabled || memorySyncPending;
  showNeedsProject("memory-policy-status",
    "Open a project to configure conversation memory.", enabled);
}

/**
 * Submit project memory settings, or restore the type's packaged defaults.
 * @param restore Whether the user selected Restore defaults.
 */
function saveMemoryPolicy(restore = false) {
  const data = projectBehaviorData?.memory;
  const status = byId("memory-policy-status");
  if (!data) return;
  try {
    const values = restore ? data.defaults : memoryPolicyValues();
    if (JSON.stringify(values) === JSON.stringify(data.values)) {
      status.textContent = "These memory settings are already saved.";
      return;
    }
    saveMemoryBehavior("memory", "", values, status);
  } catch (error) {
    status.textContent = error.message;
    status.classList.add("tool-error");
  }
}

/**
 * Construct per-intent memory controls with independent Save and Restore.
 * @param item Validated intent editor payload.
 * @returns Editable policy panel.
 */
function createIntentMemoryEditor(item) {
  const panel = document.createElement("section");
  panel.className = "intent-memory-editor";
  panel.dataset.intentId = item.id;
  panel.dataset.initial = JSON.stringify(item.memory.values);
  const heading = document.createElement("h5");
  heading.textContent = "Conversation memory";
  const mode = behaviorField("indexing", "Index this intent", item.memory.values.indexing,
    "select", { choices: [["automatic", "Use project policy"],
      ["explicit", "Only when liked"], ["never", "Never"]] });
  const read = behaviorField("read", "Retrieve earlier memory for this intent",
    item.memory.values.read, "checkbox");
  const actions = document.createElement("div");
  actions.className = "behavior-actions";
  const save = document.createElement("button");
  save.type = "button";
  save.className = "secondary";
  save.textContent = "Save memory policy";
  const restore = document.createElement("button");
  restore.type = "button";
  restore.className = "secondary";
  restore.textContent = "Restore defaults";
  restore.disabled = JSON.stringify(item.memory.values)
    === JSON.stringify(item.memory.defaults);
  const status = document.createElement("p");
  status.className = "hint behavior-status";
  status.setAttribute("role", "status");
  const current = () => ({
    indexing: mode.querySelector("select").value,
    read: read.querySelector("input").checked,
  });
  save.addEventListener("click", () => saveMemoryBehavior(
    "intent_memory", item.id, current(), status));
  restore.addEventListener("click", () => saveMemoryBehavior(
    "intent_memory", item.id, item.memory.defaults, status));
  actions.append(save, restore);
  panel.append(heading, mode, read, actions, status);
  for (const field of panel.querySelectorAll("[data-behavior-path]")) {
    field.closest("label").dataset.settingsKey =
      `project_behavior.intents.memory.${field.dataset.behaviorPath}`;
  }
  applySettingsHelp(panel);
  return panel;
}

/**
 * Save an editor with the current project identity and optimistic revision.
 * @param editor Editor whose values are being persisted.
 * @param values Complete JSON settings object.
 */
function saveBehaviorEditor(editor, values) {
  const status = editor.querySelector(".behavior-status");
  if (!bridge || !ready || !projectBehaviorData
      || projectBehaviorData.project !== openProjectPath) return;
  if (behaviorSave.pending) {
    status.textContent = "Complete the previous save first.";
    return;
  }
  const requestId = ++behaviorSave.nextId;
  const scope = editor.dataset.behaviorScope;
  const intentId = editor.dataset.intentId;
  behaviorSave.pending = { requestId, project: openProjectPath,
    scope, intentId };
  status.textContent = "Saving…";
  status.classList.remove("tool-error");
  bridge.saveProjectBehavior(openProjectPath, scope, intentId,
    JSON.stringify(values), projectBehaviorData.revision, requestId);
}

/**
 * Build one editable project-wide or individual-intent panel.
 * @param scope Either global or intent.
 * @param record Effective values, defaults, and fixed intent tool.
 * @param id Fixed intent ID, empty for global settings.
 * @returns The editor DOM subtree.
 */
function createBehaviorEditor(scope, record, id = "") {
  const editor = document.createElement("div");
  editor.className = "behavior-editor";
  editor.dataset.behaviorScope = scope;
  editor.dataset.intentId = id;
  editor.dataset.initial = JSON.stringify(record.values);
  const values = record.values;
  const descriptionLabel = scope === "global"
    ? "Project description (for routing)"
    : "Intent description (for routing)";
  editor.append(behaviorField("description", descriptionLabel,
    values.description, "multiline", { rows: 3 }));
  editor.append(behaviorField("system_prompt", "System instructions",
    values.system_prompt, "multiline", { rows: 6,
      disabled: Boolean(record.tool),
      disabledMessage: "A tool produces the answer for this intent." }));
  editor.append(behaviorConditionalPrompts(values.conditional_prompts, scope),
    behaviorConditionalPrompts(values.conditional_answer_guidance, scope, true));
  if (scope === "global") {
    editor.append(
      behaviorField("answer_guidance", "Default answer guidance",
        values.answer_guidance, "multiline"),
      behaviorField("retrieval_instruction", "Embedding query instruction",
        values.retrieval_instruction, "multiline", { rows: 3 }),
      behaviorField("history.recent_turns", "Recent conversation turns",
        values.history.recent_turns, "number", { min: 0, max: 100 }),
      behaviorField("history.compact_context.enabled", "Compact chat context",
        values.history.compact_context.enabled, "checkbox"),
      behaviorField("history.compact_context.max_tokens", "Compact context token budget",
        values.history.compact_context.max_tokens, "number", { min: 0, max: 4096 }),
      behaviorField("default_intent", "Default intent", values.default_intent,
        "select", { choices: projectBehaviorData.intents.map((item) =>
          [item.id, settingLabel(item.id)]) }),
      behaviorField("welcome_prompts", "Welcome prompts (one per line)",
        values.welcome_prompts, "lines"),
      behaviorField("suggestions", "Suggested questions (one per line)",
        values.suggestions, "lines"),
    );
  } else {
    editor.append(behaviorGuidance(values.answer_guidance));
    editor.append(behaviorField("history.policy", "Conversation history",
      values.history.policy, "select", {
        choices: [["none", "None"], ["recent", "Recent"],
          ["relevant", "Relevant"]],
      }));
    if (record.tool) {
      const hint = document.createElement("p");
      hint.className = "hint";
      hint.textContent = `Tool: ${record.tool}. Retrieval and thinking are managed by the tool.`;
      editor.append(hint);
    }
    const restricted = { disabled: Boolean(record.tool) };
    editor.append(
      behaviorField("retrieval.mode", "Retrieval mode",
        values.retrieval.mode, "select", { choices: [
          ["search", "Search"], ["document", "Document"],
          ["reuse", "Reuse evidence"], ["none", "None"]], ...restricted }),
      behaviorField("retrieval.strategy", "Search strategy",
        values.retrieval.strategy, "select", { choices: [
          ["hybrid", "Hybrid"], ["source_first", "Source first"]],
          ...restricted }),
      behaviorField("retrieval.max_tokens", "Document token budget",
        values.retrieval.max_tokens, "number", {
          min: 1000, max: 200000, ...restricted }),
      behaviorField("retrieval.include_related_evidence",
        "Include related evidence", values.retrieval.include_related_evidence,
        "checkbox", restricted),
      behaviorField("retrieval.prefer_source_code", "Prefer source code",
        values.retrieval.prefer_source_code, "checkbox", restricted),
    );
    const limits = document.createElement("div");
    limits.className = "behavior-source-limits";
    const valuesLimits = values.retrieval;
    const defaults = record.source_first_defaults;
    for (const [key, min, max, title] of [
      ["max_sources", 1, 50, "Maximum sources"],
      ["passages_per_source", 1, 10, "Passages per source"],
      ["max_passages", 1, 200, "Maximum passages"],
      ["evidence_tokens", 1000, 200000, "Evidence token budget"],
    ]) {
      limits.append(behaviorField(`retrieval.${key}`, title,
        valuesLimits[key] ?? defaults[key], "number",
        { min, max, ...restricted }));
    }
    if (!record.tool) {
      limits.append(behaviorField("retrieval.grouped", "Logical document groups",
        valuesLimits.grouped ?? false, "checkbox"));
    }
    limits.append(behaviorField("retrieval.coverage", "Coverage",
      valuesLimits.coverage ?? defaults.coverage, "select", { choices: [
        ["bounded", "Bounded"], ["exhaustive", "Exhaustive"]], ...restricted }));
    editor.append(limits);
    editor.append(behaviorField("thinking", "Thinking policy",
      values.thinking === null ? "inherit" : values.thinking ? "on" : "off",
      "select", { choices: [["inherit", "Inherit session setting"],
        ["on", "On"], ["off", "Off"]], ...restricted }));
    const advanced = document.createElement("details");
    advanced.className = "behavior-advanced";
    const advancedHeading = document.createElement("summary");
    advancedHeading.textContent = "Advanced routing patterns";
    advanced.append(advancedHeading);
    for (const [field, title] of [["shortcuts", "Shortcuts"],
      ["cues", "Cues"], ["requires", "Requirements"],
      ["needs_text", "Texts to work on"]]) {
      advanced.append(behaviorField(field, `${title} (one regex per line)`,
        values[field], "lines"));
    }
    editor.append(advanced);
    if (!record.tool) {
      const preview = document.createElement("details");
      preview.className = "behavior-preview";
      const heading = document.createElement("summary");
      heading.textContent = "Effective system prompt preview";
      const contents = document.createElement("pre");
      contents.className = "behavior-prompt-preview";
      preview.append(heading, contents);
      editor.append(preview);
    }
  }
  const actions = document.createElement("div");
  actions.className = "behavior-actions";
  const save = document.createElement("button");
  save.className = "primary";
  save.type = "button";
  save.textContent = "Save settings";
  const restore = document.createElement("button");
  restore.className = "secondary";
  restore.type = "button";
  restore.textContent = "Restore defaults";
  restore.disabled = JSON.stringify(record.values)
    === JSON.stringify(record.defaults);
  const status = document.createElement("p");
  status.className = "hint behavior-status";
  status.setAttribute("role", "status");
  save.addEventListener("click", () => {
    try { saveBehaviorEditor(editor, behaviorValues(editor)); }
    catch (error) {
      status.textContent = error.message;
      status.classList.add("tool-error");
    }
  });
  restore.addEventListener("click", () =>
    saveBehaviorEditor(editor, record.defaults));
  actions.append(save, restore);
  editor.append(actions, status);
  editor.addEventListener("input", () => {
    refreshBehaviorEditor(editor);
    if (scope === "global") {
      for (const other of byId("intent-settings").querySelectorAll(
        '[data-behavior-scope="intent"]')) refreshBehaviorEditor(other);
    }
  });
  editor.addEventListener("change", () => refreshBehaviorEditor(editor));
  for (const field of editor.querySelectorAll("[data-behavior-path]")) {
    const path = field.dataset.behaviorPath === "_guidance_mode"
      ? "answer_guidance" : field.dataset.behaviorPath.startsWith("_conditional_answer_")
        ? "conditional_answer_guidance" : field.dataset.behaviorPath.startsWith("_conditional_")
          ? "conditional_prompts" : field.dataset.behaviorPath;
    field.closest("label").dataset.settingsKey =
      `project_behavior.${scope === "global" ? "global" : "intents"}.${path}`;
  }
  applySettingsHelp(editor);
  editor.dataset.initialFields = JSON.stringify(behaviorFieldDraft(editor));
  return editor;
}

/**
 * Render a complete project editor and correlated save acknowledgment.
 * @param data GUI event with effective behavior or correlated error.
 */
function renderProjectBehavior(data) {
  const pending = behaviorSave.pending;
  if (data.request_id !== undefined && (!pending
      || pending.requestId !== data.request_id
      || (pending.project !== data.behavior?.project
          && pending.project !== data.project))) return;
  if (data.behavior && data.behavior.project !== openProjectPath) return;
  if (data.request_id !== undefined) behaviorSave.pending = null;
  if (data.error) {
    if (data.scope === "capabilities") {
      applyingIndexing = false;
      setBusy(false);
      const status = byId("index-capabilities-status");
      status.textContent = data.error;
      status.classList.add("tool-error");
      showIndexingCapabilities();
      return;
    }
    if (data.scope === "memory" || data.scope === "intent_memory") {
      const status = data.scope === "memory"
        ? byId("memory-policy-status")
        : [...byId("intent-settings").querySelectorAll(
          ".intent-memory-editor")].find((item) =>
          item.dataset.intentId === data.intent_id)?.querySelector(
            ".behavior-status");
      if (status) {
        status.textContent = data.error;
        status.classList.add("tool-error");
      }
      return;
    }
    const editor = [...byId("intent-settings").querySelectorAll(
      ".behavior-editor")].find((item) =>
        item.dataset.behaviorScope === data.scope
        && item.dataset.intentId === (data.intent_id || ""));
    const status = editor?.querySelector(".behavior-status");
    if (status) {
      status.textContent = data.error;
      status.classList.add("tool-error");
    }
    return;
  }
  if (!data.behavior) return;
  const previous = projectBehaviorData?.project === openProjectPath
    ? behaviorDrafts() : new Map();
  let memoryDraft = null;
  if (projectBehaviorData?.project === openProjectPath
      && !(data.saved && data.scope === "memory")) {
    try {
      const current = memoryPolicyValues();
      if (JSON.stringify(current)
          !== JSON.stringify(projectBehaviorData.memory.values)) {
        memoryDraft = current;
      }
    } catch { /* Invalid numeric drafts remain until the next valid save. */ }
  }
  const previousIntentMemory = new Map();
  for (const editor of byId("intent-settings").querySelectorAll(
    ".intent-memory-editor")) {
    const fields = behaviorFieldDraft(editor);
    if (JSON.stringify(Object.fromEntries(fields.map((field) =>
      [field.path, field.value]))) !== editor.dataset.initial) {
      previousIntentMemory.set(editor.dataset.intentId, fields);
    }
  }
  const prior = projectBehaviorData;
  projectBehaviorData = data.behavior;
  if (data.scope === "capabilities" && data.saved) {
    applyingIndexing = false;
    setBusy(false);
    const status = byId("index-capabilities-status");
    status.textContent = "Saved. Affected indexes have been rebuilt.";
    status.classList.remove("tool-error");
  }
  showIndexingCapabilities();
  showMemoryPolicy(memoryDraft);
  if (data.saved && data.scope === "memory") {
    byId("memory-policy-status").textContent =
      "Saved. Memory updates on the next eligible answer or manual update.";
    byId("memory-policy-status").classList.remove("tool-error");
    bridge?.requestMemoryStatus(openProjectPath);
  }
  const holder = byId("intent-settings");
  const opened = new Set([...holder.querySelectorAll(
    "details.behavior-intent[open]")].map((item) => item.dataset.intentId));
  holder.replaceChildren();
  const global = document.createElement("details");
  global.className = "behavior-intent";
  global.open = true;
  global.dataset.intentId = "";
  const heading = document.createElement("summary");
  heading.textContent = "Project-wide settings";
  global.append(heading, createBehaviorEditor("global", data.behavior.global));
  holder.append(global);
  const title = document.createElement("h4");
  title.textContent = "Individual intents";
  holder.append(title);
  for (const item of data.behavior.intents) {
    const section = document.createElement("details");
    section.className = "behavior-intent";
    section.dataset.intentId = item.id;
    section.open = opened.has(item.id)
      || Boolean(data.saved && data.scope === "intent"
        && data.intent_id === item.id)
      || Boolean(data.saved && data.scope === "intent_memory"
        && data.intent_id === item.id);
    const summary = document.createElement("summary");
    const code = document.createElement("code");
    code.textContent = item.id;
    summary.append(code, ` — ${item.values.description}`);
    section.append(summary, createBehaviorEditor("intent", item, item.id));
    section.append(createIntentMemoryEditor(item));
    holder.append(section);
  }
  for (const editor of holder.querySelectorAll(".intent-memory-editor")) {
    if (data.saved && data.scope === "intent_memory"
        && data.intent_id === editor.dataset.intentId) continue;
    restoreBehaviorDraft(editor, previousIntentMemory.get(editor.dataset.intentId));
  }
  if (prior?.project === openProjectPath) {
    for (const editor of holder.querySelectorAll(".behavior-editor")) {
      const key = `${editor.dataset.behaviorScope}:${editor.dataset.intentId}`;
      if (data.saved && data.scope === editor.dataset.behaviorScope
          && (data.intent_id || "") === editor.dataset.intentId) continue;
      restoreBehaviorDraft(editor, previous.get(key));
    }
  }
  for (const editor of holder.querySelectorAll(".behavior-editor")) {
    refreshBehaviorEditor(editor);
    const mode = editor.querySelector('[data-behavior-path="_guidance_mode"]');
    if (mode) editor.querySelector(
      '[data-behavior-path="answer_guidance"]').disabled
      = mode.value === "inherit";
  }
  if (data.saved) {
    const editor = [...holder.querySelectorAll(".behavior-editor")]
      .find((item) => item.dataset.behaviorScope === data.scope
        && item.dataset.intentId === (data.intent_id || ""));
    if (editor) editor.querySelector(".behavior-status").textContent = "Saved.";
    if (data.scope === "intent_memory") {
      const memoryEditor = [...holder.querySelectorAll(
        ".intent-memory-editor")].find((item) =>
          item.dataset.intentId === data.intent_id);
      if (memoryEditor) memoryEditor.querySelector(".behavior-status")
        .textContent = "Saved. Index updates on next use.";
      bridge?.requestMemoryStatus(openProjectPath);
    }
    if (data.scope === "global") {
      projectPresentation = {
        welcome_prompts: data.behavior.global.values.welcome_prompts,
        suggestions: data.behavior.global.values.suggestions,
      };
      if (conversation.querySelector(".conversation-empty"))
        renderConversationEmpty();
    }
  }
  refreshFeedbackControls();
}

/**
 * Populate advanced Indexing controls from the effective project behavior.
 */
function showIndexingCapabilities() {
  const data = projectBehaviorData?.project === openProjectPath
    ? projectBehaviorData.capabilities : null;
  const available = Boolean(ready && data);
  const graph = byId("code-graph");
  const headers = byId("document-headers");
  const save = byId("save-index-capabilities");
  const restore = byId("reset-index-capabilities");
  if (data && !applyingIndexing) {
    graph.value = data.values.code_graph === "auto" ? "auto"
      : data.values.code_graph ? "on" : "off";
    headers.checked = data.values.document_headers;
  }
  graph.disabled = !available || busy;
  headers.disabled = !available || busy;
  save.disabled = !available || busy;
  restore.disabled = !available || busy || JSON.stringify(data.values)
    === JSON.stringify(data.defaults);
  showNeedsProject("index-capabilities-status",
    "Open a project to edit indexing capabilities.", available);
}

/**
 * Serialize the advanced indexing fields in the core's vocabulary.
 * @returns The two capability settings.
 */
function indexingCapabilityValues() {
  return {
    code_graph: byId("code-graph").value === "auto" ? "auto"
      : byId("code-graph").value === "on",
    document_headers: byId("document-headers").checked,
  };
}

/**
 * Confirm and save index-affecting project behavior, rebuilding as needed.
 * @param restore Restore packaged defaults rather than edited controls.
 */
async function saveIndexCapabilities(restore = false) {
  const status = byId("index-capabilities-status");
  if (!bridge || !ready || !projectBehaviorData
      || projectBehaviorData.project !== openProjectPath) return;
  if (busy || behaviorSave.pending) {
    status.textContent = "Complete the current operation before saving.";
    return;
  }
  const editingProject = openProjectPath;
  const editingRevision = projectBehaviorData.revision;
  const values = restore ? projectBehaviorData.capabilities.defaults
    : indexingCapabilityValues();
  if (JSON.stringify(values)
      === JSON.stringify(projectBehaviorData.capabilities.values)) {
    status.textContent = "These settings are already saved.";
    return;
  }
  if (!await askKilin("Rebuild affected indexes?",
    "Changing code graph or document headers requires rebuilding affected indexes. "
      + "Your sources and conversations are preserved.",
    "Save and rebuild")) {
    showIndexingCapabilities();
    return;
  }
  if (!ready || busy || !projectBehaviorData
      || openProjectPath !== editingProject
      || projectBehaviorData.project !== editingProject
      || projectBehaviorData.revision !== editingRevision) return;
  const requestId = ++behaviorSave.nextId;
  behaviorSave.pending = { requestId, project: openProjectPath,
    scope: "capabilities", intentId: "" };
  applyingIndexing = true;
  setBusy(true, "Rebuilding the index…");
  status.textContent = "Saving capabilities and rebuilding the index…";
  bridge.saveProjectBehavior(openProjectPath, "capabilities", "",
    JSON.stringify(values), projectBehaviorData.revision, requestId);
}

/**
 * Render and open the models panel, then focus its close control.
 */
function openModels() {
  const opening = byId("models-panel").classList.contains("hidden");
  if (opening) {
    clearSettingsStatus();
    // An open project's saved values, not an edit left unsaved earlier.
    if (ready && profile) showIndexingFields();
    draftLevels = cloneLevels(currentLevels());
    draftDepth = [...currentDepth()];
    draftRouter = currentRouter();
    modelsBaseline = currentModelSettings();
  }
  renderModelsPanel();
  showProjectSettings();
  // The Tools tab may still be selected from another project.
  if (settingsTab === "tools") requestToolSettings();
  if (["intents", "indexing", "memory"].includes(settingsTab)) {
    requestProjectBehavior();
  }
  if (settingsTab === "memory" && bridge && ready && openProjectPath) {
    bridge.requestMemoryStatus(openProjectPath);
    requestMemoryMessages();
  }
  byId("models-panel").classList.remove("hidden");
  byId("close-models").focus();
  globalThis.kilinPluginPanel?.opened();
  globalThis.kilinVersionPanel?.opened();
  if (opening) globalThis.kilinModelGenerationPanel?.opened();
  else globalThis.kilinModelGenerationPanel?.refreshIfOpen();
}

/**
 * Clear the message under the tabs, so it only ever answers the last
 * action; one still in progress (a download or a rebuild) is kept.
 */
function clearSettingsStatus() {
  if (downloadingModel || applyingModels || applyingIndexing) return;
  byId("model-download-status").textContent = "";
}

/**
 * Collect the unsaved model, router, and retrieval choices.
 *
 * @returns Current settings object to send to the engine.
 */
function currentModelSettings() {
  return {
    chat_model: draftLevels[DEFAULT_LEVEL]?.model || byId("chat-model").value.trim(),
    embedding_model: byId("embedding-model").value.trim(),
    query_format: byId("query-format").value,
    effort_levels: cloneLevels(draftLevels),
    search_depth: [...draftDepth],
    router_model: draftRouter,
  };
}

/**
 * Report whether Settings hold edits that are not saved yet.
 *
 * @returns Whether the shown settings differ from the saved ones.
 */
function modelEditsPending() {
  const settings = currentModelSettings();
  const before = modelsBaseline || settings;
  return JSON.stringify(settings.effort_levels) !== JSON.stringify(before.effort_levels)
    || JSON.stringify(settings.search_depth) !== JSON.stringify(before.search_depth)
    || settings.embedding_model !== before.embedding_model || settings.query_format !== before.query_format
    || settings.router_model !== before.router_model;
}
/**
 * Close the model settings panel and refresh source-drop bounds.
 */
function hideModels() {
  globalThis.kilinModelGenerationPanel?.closed();
  dismissSettingsHelp();
  setupCompletionVisible = false;
  byId("models-panel").classList.add("hidden");
  syncSourceDropTarget();
}

/**
 * Explain the first invalid effort level, or return an empty string.
 * @param levels Current draft effort-level settings.
 * @param depth Current draft retrieval-depth steps.
 * @returns What is wrong, for the user, or empty.
 */
function levelProblem(levels, depth) {
  for (const [index, level] of levels.entries()) {
    if (!level.name.trim()) return `Give effort level ${index + 1} a name.`;
  }
  for (const [index, value] of depth.entries()) {
    if (!Number.isInteger(value) || value < 1 || value > MAX_SEARCH_DEPTH) {
      return `Search depth step ${index + 1} must be a whole number from 1 to ${MAX_SEARCH_DEPTH}.`;
    }
  }
  return "";
}

/**
 * Validate pending model changes and request that the engine apply them.
 *
 * @param closeAfter Whether to close Settings after applying the changes.
 * @param explicitDownload Model ID to download, or null for ordinary edits.
 * @returns Whether the engine was asked to apply them.
 */
async function applyModelEdits(closeAfter = false, explicitDownload = null) {
  if (busy || !bridge) return false;
  const settings = currentModelSettings();
  const before = modelsBaseline || settings;
  const changed = modelEditsPending();
  if (!changed && !explicitDownload) { if (closeAfter) hideModels(); return false; }
  const problem = levelProblem(settings.effort_levels, settings.search_depth);
  if (problem) {
    byId("model-download-status").textContent = problem;
    return false;
  }
  for (const level of settings.effort_levels) level.name = level.name.trim();
  if (!settings.chat_model || !settings.embedding_model) {
    byId("model-download-status").textContent = "Choose language and embedding models.";
    return false;
  }
  const requested = [...new Set([settings.embedding_model,
    ...settings.effort_levels.map((level) => level.model),
    ...(settings.router_model ? [settings.router_model] : [])])];
  const missing = requested.filter((id) => !cachedModels.has(id)
    && !id.startsWith("/") && !id.startsWith("."));
  const reindex = ready && (settings.embedding_model !== before.embedding_model
    || settings.query_format !== before.query_format);
  const warnings = [];
  if (missing.some((id) => id !== explicitDownload)) warnings.push(`KíLín downloads ${missing.join(", ")}, which may take a while.`);
  if (reindex) warnings.push("KíLín rebuilds this project's index; saved chats are kept.");
  if (warnings.length && (!await askKilin("Apply model settings?", warnings.join(" "), "Apply") || busy)) return false;
  applyingModels = true;
  closeAfterModelsApply = closeAfter;
  error.classList.add("hidden");
  byId("model-download-status").textContent = reindex ? "Applying models and rebuilding the index…" : "Applying model settings…";
  setBusy(true, byId("model-download-status").textContent);
  bridge.applyModelSettings(JSON.stringify({ ...settings, download: missing.length > 0 }));
  return true;
}

/**
 * Save a Models or Search depth change as soon as it is made, so Settings
 * always shows what is in effect. A refused or cancelled change (for
 * example a download the user declines) puts the saved values back.
 */
async function saveModelEdits() {
  if (!modelEditsPending()) return;
  if (!ready) return keepNewProjectModels();
  if (busy) {
    byId("model-download-status").textContent = "KíLín is busy. Change this again when it finishes.";
  } else if (await applyModelEdits()) {
    return;
  }
  const problem = byId("model-download-status").textContent;
  showSavedModels();
  byId("model-download-status").textContent = problem;
}

/**
 * Keep start-screen model choices on the page for the next new project,
 * which saves them in its own profile.ini. Nothing is written before a
 * project exists, so the next new project starts from the defaults again.
 */
function keepNewProjectModels() {
  const problem = levelProblem(draftLevels, draftDepth);
  if (problem) {
    showSavedModels();
    byId("model-download-status").textContent = problem;
    return;
  }
  savedLevels = { ...savedLevels, [activeBackend]: cloneLevels(draftLevels) };
  savedRouters = { ...savedRouters, [activeBackend]: draftRouter };
  savedDepth = [...draftDepth];
  saveModelFields();
  modelsBaseline = currentModelSettings();
  refreshRestoreButtons();
  byId("model-download-status").textContent = "Kept for the new project.";
}

/**
 * Download one model from the start screen, saving no settings.
 *
 * @param id Model identifier to download.
 */
function downloadModelOnly(id) {
  if (busy || !bridge) return;
  downloadingModel = id;
  setBusy(true, `Downloading ${id}…`);
  bridge.downloadModel(id);
}

/**
 * Put the saved model choices and search depth back into Settings.
 */
function showSavedModels() {
  draftLevels = cloneLevels(currentLevels());
  draftDepth = [...currentDepth()];
  draftRouter = currentRouter();
  if (modelsBaseline) {
    byId("embedding-model").value = modelsBaseline.embedding_model;
    byId("query-format").value = modelsBaseline.query_format;
  }
  if (draftLevels.length) byId("chat-model").value = draftLevels[DEFAULT_LEVEL].model;
  renderModelsPanel();
}

/**
 * Update one required model's line in the KíLín setup steps.
 *
 * @param modelId Model whose line to update; unknown models are ignored.
 * @param text New text, such as "Downloading: <model> · 40%".
 * @param complete Whether the model is now ready.
 */
function showModelStep(modelId, text, complete = false) {
  const item = [...byId("readiness-steps").children]
    .find((step) => step.dataset.model === modelId);
  if (!item) return;
  item.textContent = text;
  item.classList.toggle("complete", complete);
}

/**
 * Show the terms of use in KíLín setup, one paragraph per blank-line block.
 *
 * @param text Terms of use from the readiness check.
 */
function renderTerms(text) {
  const host = byId("terms-text");
  // Readiness is checked often; keep the reader's place in unchanged terms.
  if (host.dataset.shown === text) return;
  host.dataset.shown = text;
  host.replaceChildren(...text.split(/\n\s*\n/).filter(Boolean).map((block) => {
    const paragraph = document.createElement("p");
    // A short lead such as "Research software." is the paragraph's title.
    const [, lead, rest] = block.trim().match(/^([^.]{1,40}\.)\s+(.*)$/s) || [];
    if (lead && lead.split(" ").length <= 5) {
      const title = document.createElement("strong");
      title.textContent = lead;
      paragraph.append(title, ` ${rest}`);
    } else {
      paragraph.textContent = block.trim();
    }
    return paragraph;
  }));
}

/**
 * Show the welcome dialog with the terms of use. Until they are accepted it
 * cannot be dismissed; afterwards it only shows them again.
 */
function showWelcome() {
  const dialog = byId("welcome");
  // Do not erase a checked agreement after a failed save: retry is allowed.
  if (termsAccepted) byId("terms-agree").checked = true;
  byId("terms-agree").closest("label").classList.toggle("hidden", termsAccepted);
  byId("welcome-hint").classList.add("hidden");
  showSetupConfirmations();
  if (dialog.open) return;
  dialog.showModal();
  // Opening focuses "Read the full terms of use"; the dialog takes it.
  dialog.focus?.();
}

/**
 * Display a recoverable save error inside the non-dismissible terms dialog.
 *
 * @param message Message to display, or an empty string to clear it.
 */
function setWelcomeError(message) {
  const host = byId("welcome-error");
  host.textContent = message;
  host.classList.toggle("hidden", !message);
}

/**
 * Answer an attempt to leave the welcome dialog before the terms are
 * accepted: scroll to its end and say what is still needed there.
 */
function remindWelcome() {
  const dialog = byId("welcome");
  const hint = byId("welcome-hint");
  hint.classList.remove("hidden");
  dialog.scrollTo?.({ top: dialog.scrollHeight, behavior: "smooth" });
  byId("terms-agree").focus?.({ preventScroll: true });
  drawAttention(hint);
}

/**
 * Show Confirm projects folder until it is done, and enable Continue in the
 * welcome dialog. The folder is confirmed only on the start screen.
 */
function showSetupConfirmations() {
  const confirm = byId("confirm-workspace");
  confirm.classList.toggle("hidden", folderConfirmed);
  byId("confirm-workspace-note").classList.toggle("hidden", folderConfirmed);
  confirm.disabled = busy || ready || !bridge;
  confirm.title = ready ? "Confirm it from the start screen." : "";
  // Continue needs the box ticked; Close needs no additional confirmation.
  const continueButton = byId("accept-terms");
  continueButton.textContent = termsAccepted ? "Close"
    : acceptingTerms ? "Saving agreement…" : "Continue";
  continueButton.disabled = !termsAccepted
    && (acceptingTerms || !bridge || !termsVersion || !byId("terms-agree").checked);
}

/**
 * Show the setup buttons, Close and Prepare project for the current setup
 * state: while the required models download, Install becomes Stop and
 * new-project preparation waits for setup. Settings can always close.
 */
function showSetupLock() {
  const install = byId("install-required");
  install.textContent = installingModels ? "Stop downloading" : "Install required models";
  install.disabled = installingModels ? false : busy || !readinessEnvironmentReady || !readinessMissingCount;
  byId("use-installed").disabled = busy || !readinessEnvironmentReady;
  byId("open").disabled = busy || !bridge || !kilinReady;
  byId("close-models").disabled = false;
  byId("close-models").title = "";
  showSetupConfirmations();
}

/**
 * Require the selected default backend and models only for new projects.
 *
 * @returns Whether new-project setup still needs to be finished.
 */
function needsNewProjectSetup() {
  if (kilinReady) return false;
  openModels();
  byId("first-run-setup").open = true;
  byId("model-download-status").textContent = "Finish KíLín setup before preparing a new project.";
  return true;
}

/**
 * Keep Settings open and point to the projects folder or terms of use that
 * KíLín setup still needs.
 */
function remindSetupConfirmations() {
  byId("first-run-setup").open = true;
  if (!termsAccepted) showWelcome();
  else pointToProjectsFolder();
  byId("model-download-status").textContent = !folderConfirmed && !termsAccepted
    ? "Confirm the projects folder and accept the terms of use to continue."
    : !folderConfirmed
      ? "Confirm the projects folder to continue."
      : "Accept the terms of use to continue.";
  shownSetupReminder = byId("model-download-status").textContent;
  // The terms have their own reminder in the welcome dialog.
  if (termsAccepted) drawAttention(byId("model-download-status"));
}

/**
 * Remove the setup reminder and its highlights once it no longer applies.
 *
 * The status line is cleared only while it still shows the reminder, so a
 * later message there (such as download progress) stays.
 */
function clearSetupReminder() {
  const status = byId("model-download-status");
  if (shownSetupReminder && status.textContent === shownSetupReminder) {
    status.textContent = "";
  }
  shownSetupReminder = "";
  status.classList.remove("attention");
  byId("confirm-workspace").classList.remove("attention");
}

/**
 * Bring the Confirm projects folder button into view and highlight it.
 */
function pointToProjectsFolder() {
  const confirm = byId("confirm-workspace");
  confirm.scrollIntoView?.({ block: "center" });
  confirm.focus?.({ preventScroll: true });
  drawAttention(confirm);
}

/**
 * Briefly highlight an element (see `.attention` in the styles).
 * The class is removed when the animation ends; left on, it would replay
 * whenever the element is shown again, such as when a project opens.
 * @param element Button or message to point to.
 * @param then Called once the highlight has ended, if given.
 */
function drawAttention(element, then) {
  // Restarting the animation highlights again on every reminder.
  element.classList.remove("attention");
  void element.offsetWidth;
  element.classList.add("attention");
  const finish = (event) => {
    // Animations of child elements bubble up; wait for this one.
    if (event.target !== element) return;
    element.removeEventListener("animationend", finish);
    element.classList.remove("attention");
    then?.();
  };
  element.addEventListener("animationend", finish);
}

/**
 * After an assistant_guide answer, which explains how to add files, flash
 * the composer's + button and then the sources folder in the Workspace
 * panel.
 * @param turn The finished turn.
 */
function pointToSourceControls(turn) {
  const parameters = turn.parameters || {};
  if (parameters.tool?.name !== "assistant_guide") return;
  const attach = byId("attach-button");
  // Looked up when its turn comes: the file tree may be redrawn meanwhile.
  const flashSources = () => {
    const sources = byId("workspace-source-drop");
    if (sources) drawAttention(sources);
  };
  if (attach) drawAttention(attach, flashSources);
  else flashSources();
}

/**
 * Close Settings after immediate saves and explicit model-editor changes.
 * Until the projects folder and terms of use are confirmed, stay open.
 */
function closeModels() {
  if (!folderConfirmed || !termsAccepted) return remindSetupConfirmations();
  const editor = globalThis.kilinModelGenerationPanel;
  if (editor?.saving()) { editor.status("Saving model settings…"); return; }
  if (editor?.dirty()) {
    const selection = editor.selection;
    editor.confirmDiscard().then((discard) => {
      if (discard && selection === editor.selection) { editor.discard(); closeModels(); }
    });
    return;
  }
  if (document.activeElement?.matches(".model-id-input")) document.activeElement.blur();
  // A save still running closes Settings once it is done.
  if (applyingModels) closeAfterModelsApply = true;
  else hideModels();
}

/**
 * Return the open project's changed indexing settings, or null for none.
 *
 * The index records these, so changing any of them rebuilds it.
 *
 * @returns Changed values by profile key, or null.
 */
function indexingEdits() {
  if (!ready || !profile) return null;
  // The field lists only the types beyond the ones KíLín reads anyway.
  const extensions = [...new Set([
    ...profile.extensions.filter((extension) => supportedExtensions.has(extension)),
    ...fileTypes(),
  ])];
  const values = {
    extensions,
    max_file_bytes: Number(byId("max-file-bytes").value),
    target_tokens: Number(byId("target-tokens").value),
    max_tokens: Number(byId("max-tokens").value),
    overlap_tokens: Number(byId("overlap-tokens").value),
  };
  if (profile.ocr_mode && pdfOcrApplies(extensions)) {
    values.ocr_mode = byId("pdf-ocr-mode").value;
  }
  const same = (key, value) => (key === "extensions"
    ? JSON.stringify([...value].sort()) === JSON.stringify([...profile[key]].sort())
    : value === profile[key]);
  const edits = Object.fromEntries(Object.entries(values).filter(([key, value]) => !same(key, value)));
  return Object.keys(edits).length ? edits : null;
}

/**
 * Explain the first invalid indexing value, or return an empty string.
 *
 * @returns What is wrong, for the user, or empty.
 */
function indexingProblem() {
  const [size, target, most, overlap] = ["max-file-bytes", "target-tokens", "max-tokens", "overlap-tokens"]
    .map((id) => Number(byId(id).value));
  if (!Number.isInteger(size) || size < 1) return "The maximum file size must be a whole number of bytes.";
  if (!Number.isInteger(target) || target < 1) return "Target chunk tokens must be a whole number of at least 1.";
  if (!Number.isInteger(most) || most < target) return "Maximum chunk tokens must be at least the target.";
  if (!Number.isInteger(overlap) || overlap < 0 || overlap >= target) return "Overlap tokens must be below the target.";
  if (profile?.ocr_mode && pdfOcrApplies() && byId("pdf-ocr-mode").value === "force" && !pdfOcrStatus.available) {
    return "Always use OCR requires a working local OCR runtime. Repair the KíLín installation or choose Automatic or Disabled.";
  }
  return "";
}

/**
 * Save an open project's indexing edit once it is entered and the user
 * agrees to rebuild, so the fields always show the settings in effect.
 * The engine reopens the project, which rebuilds its index; a refused or
 * cancelled value is put back. On the start screen it is only checked.
 *
 * @param event The field's blur event.
 */
async function saveIndexingEdits(event) {
  if (!ready) return keepNewProjectValue(event?.target, indexingProblem());
  const edits = indexingEdits();
  if (!edits) return;
  const problem = busy ? "KíLín is busy. Change this again when it finishes." : indexingProblem();
  if (problem) {
    byId("model-download-status").textContent = problem;
    showIndexingFields();
    return;
  }
  if (!await askKilin(
    "Rebuild the index?",
    "The new value takes effect once the project's index is rebuilt from its files. That takes seconds for a few files and can take several minutes for a large project.",
    "Rebuild",
  )) {
    showIndexingFields();
    return;
  }
  applyingIndexing = true;
  setBusy(true, "Rebuilding the index…");
  byId("model-download-status").textContent = "Applying indexing settings and rebuilding the index…";
  bridge.applyIndexingSettings(JSON.stringify(edits));
}

/**
 * Return a size limit large enough for explicitly selected oversized files.
 * @returns Requested maximum file size in bytes.
 */
function selectedFileSizeLimit() {
  let limit = Number(byId("max-file-bytes").value);
  for (const rootPath of selectedSources) {
    const chosen = checkedFiles.get(rootPath) || new Set();
    for (const item of previewSkipped.get(rootPath) || []) {
      if (chosen.has(item.path) && isOversizedSkippedFile(item)) {
        limit = Math.max(limit, Number(item.size_bytes));
      }
    }
  }
  return limit;
}

/**
 * Resolve the selected backend and restore its profile model fields.
 */
function showModelFields() {
  if (!profile) return;
  activeBackend = byId("backend").value === "auto" ? automaticBackend : byId("backend").value;
  byId("chat-model").value = profile[`chat_${activeBackend}`];
  byId("embedding-model").value = profile[`embedding_${activeBackend}`];
  draftLevels = cloneLevels(currentLevels());
  draftDepth = [...currentDepth()];
  draftRouter = currentRouter();
  renderEffortPicker();
  refreshModelStatus();
  if (!byId("models-panel").classList.contains("hidden")) renderModelsPanel();
  globalThis.kilinModelGenerationPanel?.refreshIfOpen();
}

/**
 * Apply a settings response and refresh model and workspace controls.
 *
 * @param data Settings event with profile, catalog, cache, and backend
 *   metadata.
 */
function showSettings(data) {
  if (data.project_type_error) {
    // There is no creation profile; keep saved workspaces visible.
    if (!ready) profile = null;
    renderProjectTypes(data.project_types);
    showError(data.project_type_error);
    // A stale creation selection can now choose from the available types.
    if (!ready && data.project_types.length) {
      bridge?.requestSettings(byId("type-id").value, "");
    }
    return;
  }
  if (!data.selection_reason_codes
      || typeof data.selection_reason_codes.FILE_TOO_LARGE !== "string") {
    throw new Error("Missing file-selection codes in GUI settings.");
  }
  selectionReasonCodes = data.selection_reason_codes;
  profile = data.profile;
  if (data.pdf_ocr) pdfOcrStatus = data.pdf_ocr;
  savedLLMOverrides = data.llm_settings || {};
  savedLevels = data.effort_levels || {};
  defaultLevels = data.default_effort_levels || defaultLevels;
  savedRouters = data.router_models || {};
  defaultRouters = data.default_router_models || defaultRouters;
  defaultEmbeddings = data.default_embedding_models || defaultEmbeddings;
  savedDepth = data.search_depth || null;
  defaultDepth = data.default_search_depth || defaultDepth;
  // The appearance is an app-wide preference; a choice from before
  // preferences existed (kept by the page) is carried over once.
  const remembered = localStorage.getItem("kilin-appearance");
  if (data.appearance && data.appearance !== "system") applyAppearance(data.appearance);
  else if (remembered && remembered !== "system") applyAppearance(remembered);
  renderProjectTypes(data.project_types);
  modelRoles = data.model_roles || modelRoles;
  thinkingSwitches = data.thinking_switches || thinkingSwitches;
  automaticBackend = data.backend;
  cachedModels = new Set(data.cached_models);
  modelChoices = data.model_choices || [];
  installedBackends = data.installed_backends || {};
  supportedExtensions = new Set(data.supported_extensions);
  // Saved projects use their profile; new projects use the last
  // acknowledged user preference, independently of the automatic policy.
  confirmedBackendPreference = data.backend_preference || "auto";
  byId("backend").value = data.workspace ? profile.backend
    : confirmedBackendPreference;
  byId("query-format").value = profile.query_format;
  showIndexingFields();
  const keepAnswers = ready || answerSettingsEdited;
  if (!keepAnswers) {
    resetAnswerSettings({
      temperature: profile.thinking ? profile.thinking_temperature : profile.temperature,
      nonthinking_temperature: profile.temperature,
      thinking_temperature: profile.thinking_temperature,
      thinking: profile.thinking,
      max_new_tokens: profile.max_new_tokens,
      seed: profile.seed,
    });
  }
  showModelFields();
  if (data.source_cards) showSourceCardSettings(data.source_cards);
  if (data.workspace) {
    byId("workspace-location").textContent = data.workspace;
    renderWorkspace(data.workspace_files);
  }
  if (selectedSources.length) previewSources();
}

/**
 * Is PDF extraction relevant to the effective source-selection policy?
 * Direct imports may be accepted outside the profile's ordinary suffixes.
 * @param extensions Effective edited suffixes, or null to derive them.
 * @returns Whether to offer project-level PDF processing controls.
 */
function pdfOcrApplies(extensions = null) {
  if (!profile) return false;
  const accepted = extensions ?? (ready
    ? [...profile.extensions.filter((suffix) => supportedExtensions.has(suffix)), ...fileTypes()]
    : projectFileTypes());
  return accepted.includes(".pdf") || (ready && pdfOcrStatus.selected_pdf_count > 0);
}

/**
 * Say what to do when the saved text of PDFs is missing.
 * @param count Number of PDFs, at least one.
 * @returns The warning, for the settings and for the workspace.
 */
function missingTextWarning(count) {
  return count === 1 ? "The saved text of 1 PDF is missing. Open the project again to read it."
    : `The saved text of ${count} PDFs is missing. Open the project again to read them.`;
}

/**
 * Show local PDF resources and page outcomes without initiating extraction.
 */
function showPdfOcrFields() {
  const applicable = pdfOcrApplies();
  byId("pdf-ocr-settings").classList.toggle("hidden", !applicable);
  if (!applicable) return;
  const mode = byId("pdf-ocr-mode").value;
  byId("pdf-ocr-description").textContent = {
    auto: "Recognize scanned pages when needed; keep usable native text.",
    off: "Extract native selectable text only.",
    force: "Recognize every PDF page. This can be slower and less accurate than native text extraction.",
  }[mode] || "";
  const indexedOcr = ready && profile.ocr_mode !== "off";
  const diagnostics = indexedOcr ? pdfOcrStatus.page_diagnostics : [];
  const environment = indexedOcr ? (pdfOcrStatus.environment_diagnostics || []) : [];
  const missing = indexedOcr ? (pdfOcrStatus.missing_cache_count || 0) : 0;
  const attention = diagnostics.filter((page) => page.severity !== "info").length;
  const informational = diagnostics.length - attention;
  const affected = environment.reduce((count, issue) => count + issue.page_count, 0);
  byId("pdf-ocr-availability").textContent = environment.length
    ? "The OCR runtime failed during indexing. Native text was retained where available. Repair or update KíLín and open the project again."
    : pdfOcrStatus.available
      ? "Local OCR resources available · RapidOCR, CPU"
      : "Local OCR resources unavailable. Repair or update the KíLín installation to recognize scans.";
  byId("pdf-ocr-summary").textContent = indexedOcr
    ? `Current index: ${pdfOcrStatus.recognized_pages || 0} pages recognized in ${pdfOcrStatus.recognized_documents || 0} PDFs.`
      + (affected ? ` ${affected} pages could not be assessed or recognized because of runtime failures.` : "")
      + (attention ? ` ${attention} pages have extraction warnings or errors.` : "")
      + (informational ? ` ${informational} pages produced no recognized text; inspect them if text was expected.` : "")
      + (missing ? ` ${missingTextWarning(missing)}` : "")
    : "";
  const list = byId("pdf-ocr-diagnostics");
  list.replaceChildren();
  byId("pdf-ocr-details").classList.toggle("hidden", !diagnostics.length && !environment.length);
  // Report shared runtime failures once, retaining the affected physical
  // page numbers. Bound both the source list and individual page list.
  for (const issue of environment.slice(0, 10)) {
    const item = document.createElement("li");
    item.textContent = `Runtime error: ${issue.message} (${issue.page_count} affected pages in ${issue.sources.length} PDFs).`;
    list.append(item);
    for (const source of issue.sources.slice(0, 20)) {
      const affectedSource = document.createElement("li");
      affectedSource.textContent = `${source.path} · Pages ${source.pages.slice(0, 20).join(", ")}`
        + (source.pages.length > 20 ? ` (+${source.pages.length - 20} more)` : "");
      list.append(affectedSource);
    }
    if (issue.sources.length > 20) {
      const more = document.createElement("li");
      more.textContent = `${issue.sources.length - 20} further affected PDFs (see the source-text cache or indexing trace).`;
      list.append(more);
    }
  }
  if (environment.length > 10) {
    const more = document.createElement("li");
    more.textContent = `${environment.length - 10} further runtime errors (see the source-text cache or indexing trace).`;
    list.append(more);
  }
  // Keep page-specific diagnostic details compact, showing warnings first.
  const ordered = [...diagnostics].sort((a, b) => Number(a.severity === "info") - Number(b.severity === "info"));
  for (const diagnostic of ordered.slice(0, 50)) {
    const item = document.createElement("li");
    const severity = {info: "Info", warning: "Warning", error: "Error"}[diagnostic.severity] || "Warning";
    item.textContent = `${diagnostic.path} · Page ${diagnostic.page}: ${severity}: ${diagnostic.message}`;
    list.append(item);
  }
  if (diagnostics.length > 50) {
    const item = document.createElement("li");
    item.textContent = `${diagnostics.length - 50} further page diagnostics (see the source-text cache or indexing trace).`;
    list.append(item);
  }
}

/**
 * Show the profile's indexing settings in the Indexing tab.
 */
function showIndexingFields() {
  byId("extensions").value = profile.extensions.filter((extension) => !supportedExtensions.has(extension)).join(", ");
  for (const key of ["max_file_bytes", "target_tokens", "max_tokens", "overlap_tokens"]) {
    byId(key.replaceAll("_", "-")).value = profile[key] ?? "";
  }
  if (profile.ocr_mode) {
    byId("pdf-ocr-mode").value = profile.ocr_mode;
    showPdfOcrFields();
  }
  showIndexingCapabilities();
  showMemoryPolicy();
}

/**
 * Collect preparation settings and selected file-type/size adjustments.
 * @returns Preparation settings object for the engine.
 */
function collectSettings() {
  // Preparation settings may require a model reload or index rebuild.
  saveModelFields();
  return {
    ...newProjectAnswerSettings(),
    _gui_full_snapshot: true,
    backend: byId("backend").value,
    _gui_effort_levels: { [activeBackend]: cloneLevels(currentLevels()) },
    _gui_search_depth: [...currentDepth()],
    _gui_router_models: { [activeBackend]: currentRouter() },
    _gui_source_cards: sourceCardValues(),
    ...(globalThis.kilinModelGenerationPanel?.creationDraft !== undefined
        ? { _gui_llm_settings: globalThis.kilinModelGenerationPanel.creationDraft } : {}),
    chat_mlx: profile.chat_mlx, chat_torch: profile.chat_torch,
    embedding_mlx: profile.embedding_mlx, embedding_torch: profile.embedding_torch,
    query_format: byId("query-format").value,
    extensions: projectFileTypes(),
    ocr_mode: byId("pdf-ocr-mode").value,
    max_file_bytes: selectedFileSizeLimit(),
    target_tokens: Number(byId("target-tokens").value),
    max_tokens: Number(byId("max-tokens").value),
    overlap_tokens: Number(byId("overlap-tokens").value),
    // Models are downloaded from Settings, never silently while preparing.
    allow_download: false,
  };
}

/**
 * Display the core-owned card policy and independent backend models.
 * @param settings Validated settings supplied by the engine.
 */
function showSourceCardSettings(settings) {
  sourceCardSettings = JSON.parse(JSON.stringify(settings));
  byId("source-card-enabled").checked = settings.policy.enabled;
  byId("source-card-automatic").checked = settings.policy.automatic;
  byId("source-card-kind").value = settings.policy.kind || "";
  byId("source-card-mlx").value = settings.models.mlx.model_id;
  byId("source-card-torch").value = settings.models.torch.model_id;
  const model = settings.models[activeBackend] || settings.models.mlx;
  byId("source-card-thinking").checked = model.thinking;
  byId("source-card-temperature").value = model.temperature;
  byId("source-card-input").value = model.max_input_tokens;
  byId("source-card-output").value = model.max_new_tokens;
  byId("regenerate-source-cards").disabled = !ready || !settings.policy.enabled;
}

/**
 * Read source-card controls, with shared inference parameters per backend.
 * @returns Complete request for the core-owned settings validator.
 */
function sourceCardValues() {
  const common = {
    thinking: byId("source-card-thinking").checked,
    temperature: Number(byId("source-card-temperature").value),
    max_input_tokens: Number(byId("source-card-input").value),
    max_new_tokens: Number(byId("source-card-output").value),
  };
  return {
    policy: {
      enabled: byId("source-card-enabled").checked,
      kind: byId("source-card-kind").value || null,
      automatic: byId("source-card-automatic").checked,
    },
    models: {
      mlx: { ...common, model_id: byId("source-card-mlx").value.trim() },
      torch: { ...common, model_id: byId("source-card-torch").value.trim() },
    },
  };
}

/**
 * Reject malformed numerical card settings before submitting them to core.
 * @returns Error message, or an empty string for valid values.
 */
function sourceCardProblem() {
  const config = sourceCardValues();
  if (!config.models.mlx.model_id || !config.models.torch.model_id) {
    return "Choose valid MLX and PyTorch source-card model identifiers.";
  }
  const value = config.models.mlx;
  if (!Number.isFinite(value.temperature) || value.temperature < 0
      || byId("source-card-temperature").value.trim() === "") {
    return "Source-card temperature must be finite and nonnegative.";
  }
  for (const key of ["max_input_tokens", "max_new_tokens"]) {
    if (!Number.isInteger(value[key]) || value[key] < 1
        || value[key] > 200000) {
      return "Source-card token limits must be between 1 and 200,000.";
    }
  }
  if (config.policy.enabled && !config.policy.kind) {
    return "Choose a registered card kind when cards are enabled.";
  }
  return "";
}

/**
 * Report valid, excluded, failed and embedded cards from current indexing.
 * @param summary Core-provided persisted card outcome counts.
 */
function showSourceCardSummary(summary) {
  if (!summary) return;
  byId("source-card-summary").textContent =
    `${summary.valid} valid · ${summary.not_applicable} ineligible · `
    + `${summary.failed} failed · ${summary.embedded} embedded `
    + `(${summary.total} recorded)`;
}

/**
 * Persist card settings independently of normal model and index settings.
 */
function saveSourceCardSettings() {
  if (!bridge || busy) return;
  const problem = sourceCardProblem();
  if (problem) {
    byId("model-download-status").textContent = problem;
    return;
  }
  if (!ready) {
    sourceCardSettings = sourceCardValues();
    byId("model-download-status").textContent =
      "Source-card settings kept for the new project.";
    return;
  }
  applyingSourceCards = true;
  setBusy(true, "Updating source-card settings…");
  bridge.saveSourceCardSettings(JSON.stringify(sourceCardValues()));
}

/**
 * Request fresh cards only after confirmation; never rebuild chunk indexes.
 */
async function regenerateSourceCards() {
  if (!ready || !bridge || busy) return;
  if (!await askKilin(
    "Regenerate source cards?",
    "This replaces derived card summaries using the saved generation "
      + "model. Original sources and passage indexes are unchanged.",
    "Regenerate",
  )) return;
  applyingSourceCards = true;
  setBusy(true, "Regenerating source cards…");
  bridge.regenerateSourceCards();
}

/**
 * Return the most recently verified project-wide answer settings.
 * @returns Temperature, Thinking, and answer-token limit.
 */
function confirmedAnswerSettings() {
  return { ...savedAnswerNumbers, thinking: savedAnswerThinking };
}

/**
 * Compare two complete answer-settings snapshots.
 * @param left First settings object.
 * @param right Second settings object.
 * @returns Whether every setting is equal.
 */
function sameAnswerSettings(left, right) {
  return left.temperature === right.temperature
    && left.nonthinking_temperature === right.nonthinking_temperature
    && left.thinking_temperature === right.thinking_temperature
    && left.thinking === right.thinking
    && left.max_new_tokens === right.max_new_tokens
    && left.seed === right.seed;
}

/**
 * Explain why a typed seed is refused.
 *
 * Seeds stay text in the page: JavaScript rounds numbers of this size.
 *
 * @param seed Trimmed content of a seed field.
 * @returns The problem, or "" for a valid seed and for an empty field.
 */
function seedProblem(seed) {
  return !seed || (/^[0-9]{1,19}$/.test(seed) && BigInt(seed) < 2n ** 63n) ? ""
    : "Choose a whole number from 0 to 9223372036854775807 as the seed, or leave it blank.";
}

/**
 * Put a seed into the question box's menu, for the next question only.
 *
 * @param seed Digits of the seed, or "" for an automatic one.
 */
function setQuestionSeed(seed) {
  byId("effort-seed").value = seed || "";
  renderEffortPicker();
}

/**
 * Restore the actual or most recently verified values in both controls.
 * @param settings Complete answer-settings snapshot.
 */
function displayAnswerSettings(settings) {
  byId("temperature").value = settings.temperature;
  byId("max-new-tokens").value = settings.max_new_tokens ?? "";
  if (byId("effort-max-new-tokens")) byId("effort-max-new-tokens").value = byId("max-new-tokens").value;
  byId("project-seed").value = settings.seed ?? "";
  // A new project draws its own seed, so there is none to replace yet.
  byId("new-project-seed").classList.toggle("hidden", !ready);
  byId("thinking").checked = settings.thinking;
  renderEffortPicker();
}

/**
 * Keep the answer settings that the engine has read from the project.
 *
 * @param settings Complete settings, possibly with other fields.
 */
function confirmAnswerSettings(settings) {
  savedAnswerNumbers = {
    temperature: settings.temperature,
    nonthinking_temperature: settings.nonthinking_temperature,
    thinking_temperature: settings.thinking_temperature,
    max_new_tokens: settings.max_new_tokens ?? null,
    seed: settings.seed ?? "",
  };
  savedAnswerThinking = settings.thinking;
}

/**
 * Adopt the configuration reported by the engine after opening a project.
 * @param settings Complete settings from the opened project.
 */
function resetAnswerSettings(settings) {
  confirmAnswerSettings(settings);
  answerSettingsSave.pending = null;
  answerSettingsSave.queued = null;
  answerSettingsSave.uncertain = false;
  displayAnswerSettings(confirmedAnswerSettings());
  updateSendButton();
}

/**
 * Save an entire snapshot, or retain its latest version while saving.
 *
 * Only the engine's acknowledgement advances confirmed settings. A request
 * includes the current project so that late replies cannot affect another.
 *
 * @param settings Valid, complete answer settings.
 */
function queueAnswerSettings(settings) {
  if (!ready || !bridge || !openProjectPath) return;
  if (answerSettingsSave.uncertain) {
    displayAnswerSettings(confirmedAnswerSettings());
    byId("model-download-status").textContent =
      "Reopen the project to verify its answer settings.";
    return;
  }
  if (answerSettingsSave.pending) {
    answerSettingsSave.queued = settings;
    byId("model-download-status").textContent =
      "Saving answer settings… latest edits queued.";
    updateSendButton();
    return;
  }
  if (sameAnswerSettings(settings, confirmedAnswerSettings())) return;
  const request = {
    id: ++answerSettingsSave.nextId,
    project: openProjectPath,
    settings,
  };
  answerSettingsSave.pending = request;
  byId("model-download-status").textContent = "Saving answer settings…";
  updateSendButton();
  bridge.saveAnswerSettings(JSON.stringify({
    request_id: request.id,
    project: request.project,
    settings: request.settings,
  }));
}

/**
 * Check whether an asynchronous save result belongs to this project.
 * @param data Engine acknowledgement or operation-specific failure.
 * @returns Whether it matches the active request and project.
 */
function matchesAnswerSettingsSave(data) {
  const pending = answerSettingsSave.pending;
  return pending !== null && data.request_id === pending.id
    && data.project === pending.project && data.project === openProjectPath;
}

/**
 * Confirm a successful write, then send only the latest queued edit.
 * @param data Saved settings and correlated request identity.
 */
function answerSettingsSaved(data) {
  if (!matchesAnswerSettingsSave(data)) return;
  confirmAnswerSettings(data);
  const queued = answerSettingsSave.queued;
  answerSettingsSave.pending = null;
  answerSettingsSave.queued = null;
  if (queued && !sameAnswerSettings(queued, confirmedAnswerSettings())) {
    queueAnswerSettings(queued);
    return;
  }
  displayAnswerSettings(confirmedAnswerSettings());
  byId("model-download-status").textContent =
    "Saved in profile.ini. The next answer uses it.";
  updateSendButton();
}

/**
 * Recover the saved profile on failure and discard all unconfirmed edits.
 *
 * If the engine could not reread the file and update the live chat, the
 * project must be reopened before answering again.
 *
 * @param data Failure, verified profile (if available), and request identity.
 */
function answerSettingsFailed(data) {
  if (!matchesAnswerSettingsSave(data)) return;
  answerSettingsSave.pending = null;
  answerSettingsSave.queued = null;
  answerSettingsSave.uncertain = data.verified !== true;
  if (!answerSettingsSave.uncertain) confirmAnswerSettings(data);
  displayAnswerSettings(confirmedAnswerSettings());
  const message = answerSettingsSave.uncertain
    ? `${data.message} Reopen the project to verify its answer settings.`
    : data.message;
  byId("model-download-status").textContent = message;
  error.textContent = message;
  error.classList.remove("hidden");
  updateSendButton();
}

/**
 * Validate the Answers numbers, then save them with the current Thinking.
 *
 * The start screen retains these values for project creation. While an
 * existing project's save is pending, later changes replace the queued
 * snapshot rather than starting a second write.
 *
 * @param event Change event for an answer number, if any.
 */
function saveAnswerNumbers(event) {
  const temperature = Number(byId("temperature").value);
  const tokens = byId("max-new-tokens").value.trim();
  const maxNewTokens = tokens ? Number(tokens) : null;
  // An empty seed asks the engine for a new random one.
  const seed = byId("project-seed").value.trim();
  const invalid = !byId("temperature").value.trim() || !Number.isFinite(temperature) || (temperature < 0 || temperature > 2)
    ? "Choose a temperature between zero and two."
    : tokens && (!Number.isInteger(maxNewTokens) || maxNewTokens < 1)
      ? "Choose a positive answer-token limit or leave it blank."
      : seedProblem(seed);
  const last = answerSettingsSave.queued
    || answerSettingsSave.pending?.settings
    || confirmedAnswerSettings();
  const thinking = byId("thinking").checked;
  const snapshot = {
    ...last, temperature, max_new_tokens: maxNewTokens, thinking, seed,
    [thinking ? "thinking_temperature" : "nonthinking_temperature"]: temperature,
  };
  if (!ready) {
    keepNewProjectValue(event?.target, invalid);
    if (!invalid) {
      savedAnswerNumbers = { ...snapshot };
      delete savedAnswerNumbers.thinking;
      savedAnswerThinking = thinking;
    }
    return;
  }
  const problem = invalid || (busy ? "KíLín is busy. Change this again when it finishes." : "");
  if (problem) {
    byId("model-download-status").textContent = problem;
    byId("temperature").value = last.temperature;
    byId("effort-temperature").value = last.temperature;
    byId("max-new-tokens").value = last.max_new_tokens ?? "";
    byId("project-seed").value = last.seed;
    return;
  }
  queueAnswerSettings({ ...snapshot });
  byId("effort-temperature").value = byId("temperature").value;
  if (byId("effort-max-new-tokens")) byId("effort-max-new-tokens").value = byId("max-new-tokens").value;
}

/**
 * Return the Answers settings for a new project, so its profile starts
 * with them; later changes are saved when a question is asked.
 *
 * @returns ``thinking``, plus ``temperature`` and ``max_new_tokens`` when
 *   valid ("none" for a blank token limit), and a typed ``seed``; invalid
 *   values are left out so the project keeps its defaults. Without a seed
 *   the project draws one.
 */
function newProjectAnswerSettings() {
  const settings = {
    thinking: byId("thinking").checked,
    temperature: savedAnswerNumbers.nonthinking_temperature,
    thinking_temperature: savedAnswerNumbers.thinking_temperature,
  };
  const temperature = Number(byId("temperature").value);
  if (byId("temperature").value.trim() && Number.isFinite(temperature)
      && temperature >= 0 && temperature <= 2) {
    settings[settings.thinking ? "thinking_temperature" : "temperature"] = temperature;
  }
  const tokens = byId("max-new-tokens").value.trim();
  if (!tokens) settings.max_new_tokens = "none";
  else if (Number.isInteger(Number(tokens)) && Number(tokens) > 0) settings.max_new_tokens = Number(tokens);
  const seed = byId("project-seed").value.trim();
  if (seed && !seedProblem(seed)) settings.seed = seed;
  return settings;
}

/**
 * Tell whether the workspace tree shows a file.
 *
 * Hide dot-prefixed files and directories, including all their descendants.
 * Conversation lock files under logs/ are also hidden, even if not
 * dot-prefixed. The backend inventory is not changed.
 *
 * @param path Workspace-relative file or directory path from the backend.
 * @returns True for a visible workspace entry, false otherwise.
 */
function shownInWorkspace(path) {
  if (path.split("/").some((part) => part.startsWith("."))) return false;
  return !(path.startsWith("logs/") && path.endsWith(".json.lock"));
}

/**
 * Render the saved workspace file tree without selection checkboxes.
 *
 * @param paths Workspace-relative file paths reported by the backend.
 */
function renderWorkspace(paths) {
  workspacePaths = new Set(paths);
  const host = byId("workspace-tree");
  host.replaceChildren();
  // Keep the full inventory for file operations; filter only the tree.
  const root = fileTree(paths.filter(shownInWorkspace));
  const reasons = Object.fromEntries([...skippedSourceFormats].map(
    (path) => [`sources/${path}`, "Not indexed · unsupported source format"],
  ));
  const failures = typeof sourceReadFailures === "undefined" ? [] : sourceReadFailures;
  for (const failure of failures) {
    reasons[`sources/${failure.path}`] = `Not indexed · ${failure.message}`;
  }
  if (typeof sourceReadFailures !== "undefined") {
    const unavailable = byId("source-read-warning");
    unavailable.classList.toggle("hidden", !failures.length);
    unavailable.textContent = failures.length
      ? `${failures.length} source${failures.length === 1 ? " could" : "s could"} not be indexed. Other sources remain available. Correct the files: KíLín reads them again before your next question.` : "";
  }
  const diagnostics = pdfOcrStatus.page_diagnostics.filter((page) => page.severity !== "info");
  const environment = pdfOcrStatus.environment_diagnostics || [];
  const missing = pdfOcrStatus.missing_cache_count || 0;
  const counts = new Map();
  for (const page of diagnostics) {
    counts.set(page.path, (counts.get(page.path) || 0) + 1);
  }
  for (const [path, count] of counts) {
    reasons[`sources/${path}`] = `OCR · ${count} page${count === 1 ? " needs" : "s need"} attention`;
  }
  const affected = new Set();
  for (const issue of environment) {
    for (const source of issue.sources) affected.add(source.path);
  }
  for (const path of affected) {
    const key = `sources/${path}`;
    reasons[key] = "OCR incomplete · runtime error" + (counts.has(path)
      ? `; ${counts.get(path)} other page issue${counts.get(path) === 1 ? "" : "s"}` : "");
  }
  const warning = byId("pdf-ocr-warning");
  const hidden = !environment.length && !diagnostics.length && !missing;
  warning.classList.toggle("hidden", hidden);
  byId("pdf-ocr-open-details").classList.toggle("hidden", hidden);
  const affectedPages = environment.reduce((count, issue) => count + issue.page_count, 0);
  warning.textContent = (affectedPages
    ? `OCR runtime failed during indexing: ${affectedPages} affected pages in ${affected.size} PDFs. Native text retained where available. Repair or update KíLín and open the project again. ` : "")
    + (diagnostics.length
      ? `PDF OCR: ${diagnostics.length} page${diagnostics.length === 1 ? " needs" : "s need"} attention in ${counts.size} PDF${counts.size === 1 ? "" : "s"}. ` : "")
    + (missing ? missingTextWarning(missing) : "");
  // Every folder comes from the core's actual workspace inventory.
  for (const [name, node] of [...root.directories].sort()) {
    const files = allFiles(node);
    // Plain rows: the delete button added below must not act as a label's
    // control, or clicking a file's name would also ask to delete it.
    const item = branch(name, node, files, new Set(), 0, null, reasons, false);
    // Sources and outputs start open; the other folders stay folded.
    const key = `${name}|${files[0] || name}`;
    const startsOpen = name === "sources" || name === "outputs";
    item.open = startsOpen ? !collapsedWorkspaceFolders.has(key) : expandedFolders.has(key);
    item.addEventListener("toggle", () => {
      if (!item.isConnected || !startsOpen) return;
      item.open ? collapsedWorkspaceFolders.delete(key) : collapsedWorkspaceFolders.add(key);
    });
    [item, ...item.querySelectorAll(".tree-folder")].forEach(showFolderCount);
    item.querySelectorAll(".tree-file").forEach((line) => {
      line.tabIndex = 0;
      line.setAttribute("role", "button");
      line.addEventListener("click", () => openWorkspaceFile(line.dataset.path));
      line.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          openWorkspaceFile(line.dataset.path);
        }
      });
    });
    if (name === "sources") {
      item.id = "workspace-source-drop";
      item.classList.add("source-drop-target");
      const hint = document.createElement("p");
      hint.className = "source-drop-hint";
      hint.textContent = "Drop files or folders here to add sources";
      item.querySelector("summary").append(hint);
      item.addEventListener("dragover", (event) => {
        if (busy || !ready) return;
        event.preventDefault();
        event.dataTransfer.dropEffect = "copy";
        showNativeSourceDrag(true);
      });
      item.addEventListener("dragleave", (event) => {
        if (!item.contains(event.relatedTarget)) showNativeSourceDrag(false);
      });
      item.addEventListener("drop", (event) => {
        event.preventDefault();
        showNativeSourceDrag(false);
        // A file dragged from outputs or templates in this panel.
        const inside = event.dataTransfer.getData(WORKSPACE_DRAG_TYPE);
        if (inside) return copyToSources(inside);
        addSources(Array.from(event.dataTransfer.files, (file) => file.path).filter(Boolean));
      });
      item.addEventListener("contextmenu", (event) => {
        const row = event.target.closest(".tree-file, .tree-folder > summary");
        const path = row?.classList.contains("tree-file")
          ? row.dataset.path : row?.parentElement.dataset.path;
        // The sources folder itself is not deletable; only its contents are.
        if (!path || !path.startsWith("sources/")) return;
        event.preventDefault();
        showSourceMenu(event.clientX, event.clientY, path, row.classList.contains("tree-file"));
      });
    }
    if (EDITABLE_FOLDERS.includes(name)) {
      item.dataset.path = name;
      item.querySelectorAll(".tree-file").forEach((line) => {
        const path = line.dataset.path;
        // Drag a file onto sources to add it there (and index it).
        line.draggable = true;
        line.addEventListener("dragstart", (event) => {
          event.dataTransfer.setData(WORKSPACE_DRAG_TYPE, path);
          event.dataTransfer.effectAllowed = "copy";
        });
        const remove = document.createElement("button");
        remove.type = "button";
        remove.className = "tree-delete";
        remove.textContent = "×";
        remove.title = `Delete ${path.split("/").pop()}`;
        remove.setAttribute("aria-label", remove.title);
        remove.addEventListener("click", (event) => {
          event.stopPropagation();
          deleteFromFolder(name, path, true);
        });
        line.append(remove);
      });
      const hint = document.createElement("p");
      hint.className = "source-drop-hint";
      hint.textContent = "Right-click to add files, create folders, replace, or delete; never indexed";
      item.querySelector("summary").append(hint);
      item.addEventListener("contextmenu", (event) => {
        const row = event.target.closest(".tree-file, .tree-folder > summary");
        const isFile = Boolean(row?.classList.contains("tree-file"));
        const path = isFile ? row.dataset.path : row?.parentElement.dataset.path;
        if (!path || !(path === name || path.startsWith(`${name}/`))) return;
        event.preventDefault();
        showFolderMenu(event.clientX, event.clientY, name, path, isFile);
      });
    }
    host.append(item);
  }
  for (const file of root.files) {
    const line = document.createElement("div");
    line.className = "tree-file";
    line.textContent = file;
    line.tabIndex = 0;
    line.setAttribute("role", "button");
    line.addEventListener("click", () => openWorkspaceFile(file));
    host.append(line);
  }
  markActiveConversationFile();
  globalThis.kilinSourceOrganizationPanel?.decorateWorkspace();
}

/**
 * Bold the workspace entry of the conversation file now in use.
 *
 * The engine's trace path is the active conversation's JSON file, an
 * absolute path; workspace rows carry project-relative paths.
 */
function markActiveConversationFile() {
  const active = activeTracePath.replaceAll("\\", "/");
  byId("workspace-tree").querySelectorAll(".tree-file").forEach((row) => {
    const path = row.dataset.path;
    row.classList.toggle(
      "active-conversation",
      Boolean(active && path && active.endsWith(`/${path}`)),
    );
  });
}

// Send the visible drop rectangle to Qt; all other workspace rows reject drops.
let sourceDragActive = false;
const sourceDropSpotlight = document.createElement("div");
sourceDropSpotlight.className = "source-drop-spotlight hidden";
sourceDropSpotlight.setAttribute("aria-hidden", "true");
document.body.append(sourceDropSpotlight);
let lastSourceDropBounds = "";
/**
 * The visible part of an element, clipped by scrolling parents, or null.
 * @param target DOM element whose visible rectangle is needed.
 * @returns ``x``, ``y``, ``width`` and ``height`` in the window, or null.
 */
function visibleRect(target) {
  const rect = target?.getBoundingClientRect();
  const visible = !busy && rect?.width && rect?.height && target.getClientRects().length
    && !target.closest(".hidden") && byId("models-panel").classList.contains("hidden");
  if (!visible) return null;
  let left = Math.max(0, rect.left), top = Math.max(0, rect.top);
  let right = Math.min(innerWidth, rect.right), bottom = Math.min(innerHeight, rect.bottom);
  for (let parent = target.parentElement; parent; parent = parent.parentElement) {
    const style = getComputedStyle(parent);
    const bounds = parent.getBoundingClientRect();
    if (/(auto|scroll|hidden)/.test(style.overflowY)) {
      top = Math.max(top, bounds.top); bottom = Math.min(bottom, bounds.bottom);
    }
    if (/(auto|scroll|hidden)/.test(style.overflowX)) {
      left = Math.max(left, bounds.left); right = Math.min(right, bounds.right);
    }
  }
  return {x: left, y: top, width: Math.max(0, right - left), height: Math.max(0, bottom - top)};
}

/**
 * Tell Qt where files may be dropped: sources, and outputs or templates.
 */
function syncSourceDropTarget() {
  if (!bridge?.setSourceDropTarget) return;
  if (globalThis.kilinSourceOrganizationPanel?.dialog.open) {
    sendSourceDropBounds(JSON.stringify({folders: []}));
    return;
  }
  const sources = visibleRect(ready ? byId("workspace-source-drop") : byId("drop-zone"));
  const folders = ready ? [...document.querySelectorAll("#workspace-tree details[data-path]")].flatMap((folder) => {
    const name = folder.dataset.path;
    if (!EDITABLE_FOLDERS.some((root) => name === root || name.startsWith(`${root}/`))) return [];
    const rect = visibleRect(folder);
    return rect?.width && rect?.height ? [{ name, ...rect }] : [];
  }) : [];
  sendSourceDropBounds(JSON.stringify({ ...(sources || {}), folders }));
}
/**
 * Update the native source-drop overlay and send its bounds to Qt.
 *
 * @param bounds JSON string containing the visible target rectangle.
 */
function sendSourceDropBounds(bounds) {
  const region = JSON.parse(bounds);
  const visible = sourceDragActive && region.width > 0 && region.height > 0;
  sourceDropSpotlight.classList.toggle("hidden", !visible);
  if (visible) {
    Object.assign(sourceDropSpotlight.style, {
      left: `${region.x}px`, top: `${region.y}px`,
      width: `${region.width}px`, height: `${region.height}px`,
    });
  }
  if (bounds === lastSourceDropBounds) return;
  lastSourceDropBounds = bounds;
  bridge.setSourceDropTarget(bounds);
}
/**
 * Reflect native dragging over the editable source locations.
 *
 * @param active Whether a native file drag is currently in progress.
 */
function showNativeSourceDrag(active) {
  sourceDragActive = Boolean(active && !busy);
  const target = ready ? byId("workspace-source-drop") : byId("drop-zone");
  target?.classList.toggle("drag-over", sourceDragActive);
  for (const name of EDITABLE_FOLDERS) {
    document.querySelector(`#workspace-tree details[data-path="${name}"]`)
      ?.classList.toggle("drag-over", sourceDragActive);
  }
  syncSourceDropTarget();
}
window.addEventListener("resize", syncSourceDropTarget);
document.addEventListener("scroll", syncSourceDropTarget, true);
document.addEventListener("toggle", syncSourceDropTarget, true);
new ResizeObserver(syncSourceDropTarget).observe(shell);
new MutationObserver(() => requestAnimationFrame(syncSourceDropTarget)).observe(shell, {
  subtree: true, childList: true, attributes: true, attributeFilter: ["class", "open"],
});
// Never let a file drop navigate the page or write to indexes/profile areas.
document.addEventListener("dragover", (event) => {
  if (!event.target.closest("#workspace-source-drop, #drop-zone")) {
    event.preventDefault(); event.dataTransfer.dropEffect = "none";
  }
});
document.addEventListener("drop", (event) => {
  event.preventDefault();
  showNativeSourceDrag(false);
});
window.addEventListener("blur", () => showNativeSourceDrag(false));

// One shared right-click menu for items inside the workspace sources folder.
const sourceMenu = document.createElement("div");
sourceMenu.className = "context-menu hidden";
sourceMenu.setAttribute("role", "menu");
document.body.append(sourceMenu);

/**
 * Offer deletion for one workspace source file or folder at the pointer.
 *
 * @param x Viewport x coordinate of the right-click.
 * @param y Viewport y coordinate of the right-click.
 * @param path Workspace-relative path beginning with sources/.
 * @param isFile Whether the path is a file rather than a folder.
 */
function showSourceMenu(x, y, path, isFile) {
  const items = [];
  const panel = globalThis.kilinSourceOrganizationPanel;
  const relative = isFile ? panel?.workspaceSource(path) : null;
  if (relative) items.push(...panel.workspaceActions(relative, (choices) =>
    showWorkspaceMenu(x, y, choices)));
  items.push([isFile ? "Delete file from project…" : "Delete folder from project…",
    () => removeSource(path, isFile)]);
  showWorkspaceMenu(x, y, items);
}

/**
 * Show the shared workspace menu with labelled actions at the pointer.
 *
 * @param x Viewport x coordinate of the right-click.
 * @param y Viewport y coordinate of the right-click.
 * @param items Pairs of menu label and action.
 */
function showWorkspaceMenu(x, y, items) {
  if (busy || !ready) return;
  const buttons = items.map(([label, action]) => {
    const button = document.createElement("button");
    button.type = "button";
    button.setAttribute("role", "menuitem");
    button.textContent = label;
    button.addEventListener("click", (event) => {
      // A submenu replaces the clicked button; do not let the document's
      // outside-click handler mistake that detached node for an outside click.
      event.stopPropagation();
      hideSourceMenu();
      action();
    });
    return button;
  });
  sourceMenu.replaceChildren(...buttons);
  sourceMenu.classList.remove("hidden");
  const { width, height } = sourceMenu.getBoundingClientRect();
  sourceMenu.style.left = `${Math.max(8, Math.min(x, window.innerWidth - width - 8))}px`;
  sourceMenu.style.top = `${Math.max(8, Math.min(y, window.innerHeight - height - 8))}px`;
  buttons[0]?.focus();
}

/**
 * Offer edits in an editable folder: add files, replace a file, or delete.
 *
 * @param x Viewport x coordinate of the right-click.
 * @param y Viewport y coordinate of the right-click.
 * @param folder Editable folder: outputs or templates.
 * @param path Workspace-relative path: the folder or inside it.
 * @param isFile Whether the path is a file rather than a folder.
 */
function showFolderMenu(x, y, folder, path, isFile) {
  const destination = isFile ? path.slice(0, path.lastIndexOf("/")) : path;
  const items = [
    [`Add files to ${destination}…`, () => bridge.chooseFolderFiles(destination, "add")],
    ["Create folder…", () => createWorkspaceFolder(destination)],
  ];
  if (isFile) {
    items.push(["Replace with another file…", () => bridge.chooseFolderFiles(folder, path)]);
    items.push(["Copy to sources (and index it)…", () => copyToSources(path)]);
  }
  if (path !== folder) {
    items.push([isFile ? `Delete file from ${folder}…` : `Delete folder from ${folder}…`,
      () => deleteFromFolder(folder, path, isFile)]);
  }
  showWorkspaceMenu(x, y, items);
}

/**
 * Ask for a new directory name without leaving the workspace.
 * @param folder Existing workspace-relative editable directory.
 */
async function createWorkspaceFolder(folder) {
  if (busy || !bridge) return;
  const input = document.createElement("input");
  input.type = "text";
  input.placeholder = "Folder name";
  input.setAttribute("aria-label", "Folder name");
  byId("kilin-ask-message").after(input);
  try {
    const choice = askKilin(`Create folder in ${folder}?`, "Enter a name for the new folder.", "Create");
    input.focus();
    if (!await choice || busy) return;
    const name = input.value.trim();
    if (!name) return;
    editFolder({ folder, operation: "mkdir", name }, `Creating folder in ${folder}…`);
  } finally {
    input.remove();
  }
}

/**
 * Confirm, then delete a file or folder in outputs or templates.
 * @param folder Editable workspace folder name.
 * @param path Workspace-relative target path.
 * @param isFile Whether the target is a file.
 */
async function deleteFromFolder(folder, path, isFile) {
  const name = path.split("/").pop();
  const what = isFile ? `“${name}”` : `the folder “${name}” and everything in it`;
  if (!await askKilin(`Delete ${what}?`, "It is deleted permanently, not moved to the Trash.", "Delete")) return;
  editFolder({ folder, operation: "remove", paths: [path] }, `Deleting from ${folder}…`);
}

/**
 * Copy a workspace file (from outputs or templates) into the sources.
 *
 * @param path Workspace-relative path, such as outputs/summary.md.
 */
function copyToSources(path) {
  const root = openProjectPath.replace(/[\\/]+$/, "");
  if (!root || !EDITABLE_FOLDERS.some((name) => path.startsWith(`${name}/`))) return;
  addSources([`${root}/${path}`]);
}

/**
 * Send a folder edit; the engine only refreshes the workspace tree.
 * @param request Folder-edit request sent to the backend.
 * @param message Progress message displayed during the edit.
 */
function editFolder(request, message) {
  if (busy || !bridge) return;
  error.classList.add("hidden");
  setBusy(true, message);
  bridge.editFolder(JSON.stringify(request));
}

/**
 * Copy chosen files into an editable folder, or replace one file there.
 *
 * @param folder Editable folder: outputs or templates.
 * @param purpose "add", or the workspace path to replace.
 * @param paths Local files chosen in the native dialog.
 */
async function folderFilesChosen(folder, purpose, paths) {
  if (purpose !== "add") {
    const name = purpose.split("/").pop();
    const source = paths[0].split(/[\\/]/).pop();
    if (!await askKilin(`Replace “${name}”?`, `KíLín puts the content of ${source} in it; the name stays.`, "Replace")) return;
    editFolder({ folder, operation: "replace", path: purpose, source: paths[0] }, `Replacing a file in ${folder}…`);
    return;
  }
  const names = paths.map((path) => String(path).split(/[\\/]/).pop());
  const taken = names.filter((name) => workspacePaths.has(`${folder}/${name}`)
    || workspacePaths.has(`${folder}/${name}/`));
  let replace = false;
  if (taken.length) {
    const what = taken.length === 1 ? `“${taken[0]}” is` : `${taken.map((name) => `“${name}”`).join(", ")} are`;
    const answer = await askKilin(`${what} already in ${folder}`,
      "Keep both gives the new copies a number.", "Replace", "Keep both");
    if (!answer) return;
    replace = answer === true;
  }
  editFolder({ folder, operation: "add", paths, replace }, `Adding to ${folder}…`);
}

/**
 * Hide the context menu for workspace source files.
 */
function hideSourceMenu() {
  sourceMenu.classList.add("hidden");
}

/**
 * Confirm, then delete a workspace source copy and update the index.
 *
 * @param path Workspace-relative path beginning with sources/.
 * @param isFile Whether the path is a file rather than a folder.
 */
async function removeSource(path, isFile) {
  if (busy || !bridge) return;
  const name = path.split("/").pop();
  const what = isFile ? `“${name}”` : `the folder “${name}” and everything in it`;
  if (!await askKilin(`Delete ${what}?`, "", "Delete") || busy) return;
  error.classList.add("hidden");
  setBusy(true, "Removing sources and updating the index…");
  bridge.removeProjectSources(JSON.stringify([path]));
}

document.addEventListener("click", (event) => {
  if (!sourceMenu.contains(event.target)) hideSourceMenu();
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") hideSourceMenu();
});
window.addEventListener("blur", hideSourceMenu);
document.addEventListener("scroll", hideSourceMenu, true);

/**
 * Confirm opening a project file with its default application.
 *
 * @param path Workspace-relative path to the selected file.
 */
async function openWorkspaceFile(path) {
  if (!path || !bridge) return;
  if (!await askKilin(`Open “${path.split("/").pop()}” in its default app?`, "", "Open")) return;
  bridge.openWorkspaceFile(path);
}

/**
 * Put a question whose answer failed or was stopped back in the message
 * box, unless the user has already started typing another one.
 */
function restoreUnansweredQuestion() {
  const question = unansweredQuestion;
  const seed = unansweredSeed;
  unansweredQuestion = "";
  unansweredSeed = "";
  // A regenerated answer has no question to put back, only a typed seed.
  if (!question && seed) setQuestionSeed(seed);
  if (question && !byId("question").value.trim()) {
    setQuestionDraft(question);
    if (seed) setQuestionSeed(seed);
  }
}

/**
 * Restore the interface after an engine failure and display the error.
 *
 * @param message Error message for the user.
 * @param tracePath Path to the saved trace, if available.
 */
function showError(message, tracePath = "") {
  clearAskingConversation();
  applyingModels = false;
  closeAfterModelsApply = false;
  byId("model-download-status").textContent = message;
  stopPhaseAnimation();
  resetAnswerStages();
  if (pendingTurn) {
    if (pendingTurn.replaced) {
      restoreReplacedTurn(pendingTurn);
    } else {
      pendingTurn.answer.textContent = "Could not complete this answer.";
      pendingTurn.item.classList.add("failed");
    }
    pendingTurn = null;
    restoreUnansweredQuestion();
  }
  error.textContent = tracePath ? `${message} Trace: ${tracePath}` : message;
  error.classList.remove("hidden");
  setupCompletionVisible = false;
  byId("readiness-meter").classList.add("hidden");
  byId("readiness-meter").classList.remove("indeterminate");
  if (downloadingModel) {
    byId("model-download-status").textContent = error.textContent;
    byId("cancel-model-download").classList.add("hidden");
    downloadingModel = null;
  }
  installingModels = false;
  shownErrorStatus = byId("model-download-status").textContent;
  setBusy(false);
  byId("connection").textContent = "Error";
  requestAnimationFrame(() => error.scrollIntoView({ block: "nearest" }));
}

/**
 * Hide an error that no longer applies, such as after a project opens.
 *
 * The Settings status line is cleared only while it still shows that
 * error's text, so later messages there (such as download progress) stay.
 */
function clearError() {
  const status = byId("model-download-status");
  if (shownErrorStatus && status.textContent === shownErrorStatus) {
    status.textContent = "";
  }
  shownErrorStatus = "";
  error.classList.add("hidden");
}

/**
 * Count the files a sync can import, update or remove, and those it keeps.
 *
 * @param changes The ``source_changes`` event: lists of copy paths under
 *   ``added``, ``changed``, ``deleted`` and ``edited``.
 * @returns The sentence at the top of the sync dialog.
 */
function sourceSyncSummary(changes) {
  const files = (count) => `${count} file${count === 1 ? "" : "s"}`;
  const count = changes.added.length + changes.changed.length + changes.deleted.length;
  let text = `${files(count)} changed in the original folders since KíLín copied them.`;
  if (changes.edited.length) {
    text += ` KíLín keeps the ${files(changes.edited.length)} you edited in the project.`;
  }
  return text;
}

/**
 * List the choices for one group of files; the first one is the default.
 *
 * @param group ``added``, ``changed``, ``deleted`` or ``edited``.
 * @returns Pairs of sync action and label; empty for edited copies, which
 *   are always kept.
 */
function sourceSyncChoices(group) {
  return {
    added: [["import", "Add"], ["keep", "Skip"]],
    changed: [["replace", "Update"], ["keep_both", "Keep both"], ["keep", "Keep old"]],
    deleted: [["delete", "Remove"], ["keep", "Keep"]],
    edited: [],
  }[group];
}

/**
 * Choose the same kind of action for every file at once.
 *
 * @param changes The ``source_changes`` event.
 * @param mode ``update`` brings every change in; ``both`` also keeps the
 *   old copy of changed files and the copy of deleted ones.
 * @returns Sync actions keyed by ``sources/`` path; edited copies are left
 *   out, so they are kept.
 */
function sourceSyncPlan(changes, mode) {
  const actions = mode === "both"
    ? { added: "import", changed: "keep_both", deleted: "keep" }
    : { added: "import", changed: "replace", deleted: "delete" };
  const decisions = {};
  for (const [group, action] of Object.entries(actions)) {
    for (const path of changes[group]) decisions[path] = action;
  }
  return decisions;
}

/**
 * Group the differing files under short headings, leaving out empty groups.
 *
 * @param changes The ``source_changes`` event.
 * @returns Groups with their key, heading and ``sources/`` paths.
 */
function sourceSyncGroups(changes) {
  return [
    ["added", "New"],
    ["changed", "Changed"],
    ["deleted", "Deleted"],
    ["edited", "Edited by you"],
  ].filter(([group]) => changes[group].length).map(([group, title]) => ({
    group, title, paths: changes[group],
  }));
}

let sourceSyncChanges = null;

/**
 * Show the name of a file with its folder below it.
 *
 * @param relative Folder and file name.
 * @returns The element for a row of a source dialog.
 */
function sourceName(relative) {
  const slash = relative.lastIndexOf("/");
  const name = document.createElement("span");
  name.className = "sync-name";
  const file = document.createElement("strong");
  file.textContent = relative.slice(slash + 1);
  name.append(file);
  if (slash > 0) {
    const folder = document.createElement("small");
    folder.textContent = relative.slice(0, slash);
    name.append(folder);
  }
  return name;
}

/**
 * Build one file row: its name, folder and choices.
 *
 * @param group The file's change group.
 * @param path The copy's ``sources/`` path.
 * @param index A number that keeps each row's radio group separate.
 * @returns The list item.
 */
function sourceSyncRow(group, path, index) {
  const item = document.createElement("li");
  item.className = `sync-row ${group}`;
  const relative = path.replace(/^sources\//, "");
  item.append(sourceName(relative));
  const choices = sourceSyncChoices(group);
  if (!choices.length) {
    const note = document.createElement("span");
    note.className = "sync-kept";
    note.textContent = "Your edit is kept";
    item.append(note);
    return item;
  }
  const options = document.createElement("div");
  options.className = "segmented";
  options.setAttribute("role", "radiogroup");
  options.setAttribute("aria-label", `Action for ${relative}`);
  choices.forEach(([action, label], position) => {
    const option = document.createElement("label");
    const input = document.createElement("input");
    input.type = "radio";
    input.name = `source-sync-${index}`;
    input.value = action;
    input.dataset.path = path;
    input.checked = position === 0;
    const text = document.createElement("span");
    text.textContent = label;
    option.append(input, text);
    options.append(option);
  });
  item.append(options);
  return item;
}

/**
 * Switch the sync dialog between the quick buttons and the file list.
 *
 * @param fileByFile Whether to show the list of files with their choices.
 */
function setSourceSyncFileByFile(fileByFile) {
  byId("source-sync-files").classList.toggle("hidden", !fileByFile);
  byId("source-sync-quick").classList.toggle("hidden", fileByFile);
  byId("source-sync-manual").classList.toggle("hidden", !fileByFile);
}

/**
 * Ask what to do with the files whose originals changed.
 *
 * The quick buttons update everything, keep old and new copies, or keep
 * the old copies; "Choose file by file" lists each file with its own
 * choice. Copies the user edited are always kept.
 *
 * @param changes The ``source_changes`` event.
 */
function showSourceSync(changes) {
  sourceSyncChanges = changes;
  byId("source-sync-summary").textContent = sourceSyncSummary(changes);
  const counts = byId("source-sync-counts");
  const list = byId("source-sync-files");
  counts.replaceChildren();
  list.replaceChildren();
  let index = 0;
  for (const { group, title, paths } of sourceSyncGroups(changes)) {
    const count = document.createElement("li");
    count.className = `sync-count ${group}`;
    count.textContent = `${paths.length} ${title.toLowerCase()}`;
    counts.append(count);
    const heading = document.createElement("h3");
    heading.textContent = title;
    const items = document.createElement("ul");
    for (const path of paths) items.append(sourceSyncRow(group, path, index++));
    list.append(heading, items);
  }
  byId("source-sync-both").classList.toggle("hidden", !changes.changed.length);
  setSourceSyncFileByFile(false);
  byId("source-sync").showModal();
}

/**
 * Close the sync dialog and send the chosen actions to the core.
 *
 * @param decisions Sync actions keyed by ``sources/`` path.
 */
function syncSources(decisions) {
  byId("source-sync").close();
  if (busy || !bridge) return;
  setBusy(true, "Updating sources and the index…");
  bridge.syncProjectSources(JSON.stringify(decisions));
}

byId("source-sync-keep").addEventListener("click", () => byId("source-sync").close());
byId("source-sync-both").addEventListener("click", () => syncSources(sourceSyncPlan(sourceSyncChanges, "both")));
byId("source-sync-update").addEventListener("click", () => syncSources(sourceSyncPlan(sourceSyncChanges, "update")));
byId("source-sync-pick").addEventListener("click", () => setSourceSyncFileByFile(true));
byId("source-sync-back").addEventListener("click", () => setSourceSyncFileByFile(false));
byId("source-sync-apply").addEventListener("click", () => {
  const decisions = {};
  for (const input of byId("source-sync-files").querySelectorAll("input:checked")) {
    decisions[input.dataset.path] = input.value;
  }
  syncSources(decisions);
});

/**
 * Count the copies of already imported sources that changed.
 *
 * @param changes The check's ``changes``: ``sources/`` paths by group.
 * @returns Files the user can bring in, update or remove.
 */
function sourceAddPending(changes) {
  return changes.added.length + changes.changed.length + changes.deleted.length;
}

/**
 * Sum up what adding the checked sources would copy and leave out.
 *
 * @param check The ``sources_checked`` event: ``add`` (``name``, ``kind``,
 *   ``files``, ``state``), left-out ``files``, ``skipped_folders`` and the
 *   ``changes`` of sources already in the project.
 * @returns The sentence at the top of the add dialog.
 */
function sourceAddSummary(check) {
  const files = (count) => `${count} file${count === 1 ? "" : "s"}`;
  const adding = check.add.filter((item) => item.state !== "existing");
  const existing = check.add.filter((item) => item.state === "existing");
  const count = adding.reduce((total, item) => total + item.files, 0);
  if (!count && !existing.length) return "Nothing can be added: this project does not index these files.";
  const parts = [];
  if (count) parts.push(`KíLín will add ${files(count)}.`);
  if (existing.length) {
    const one = existing.length === 1;
    const names = existing.map((item) => item.name).join(", ");
    const pending = sourceAddPending(check.changes);
    parts.push(pending
      ? `${names} ${one ? "is" : "are"} already in the project; ${files(pending)} changed since ${one ? "it was" : "they were"} copied.`
      : `${names} ${one ? "is" : "are"} already in the project, with no changes.`);
  }
  const left = check.files.length;
  if (left) parts.push(`${files(left)} ${left === 1 ? "is" : "are"} left out because this project does not index ${left === 1 ? "it" : "them"}.`);
  return parts.join(" ");
}

/**
 * Say why a checked file is left out.
 *
 * @param file A left-out row with a reason code.
 * @returns Short text shown next to the file.
 */
function sourceAddReason(file) {
  if (file.reason_code === selectionReasonCodes?.FILE_TOO_LARGE) return "Too large";
  if (file.reason_code === selectionReasonCodes?.EMPTY_FILE) return "Empty file";
  if (file.reason_code === selectionReasonCodes?.UNSUPPORTED_SOURCE_FORMAT) return "Unsupported source format";
  if (file.reason_code === selectionReasonCodes?.INSPECTION_FAILED) return file.reason || "Cannot access source";
  return "File type not included";
}

let sourceAddPaths = [];

/**
 * Build one row of the add dialog.
 *
 * @param group ``added`` for files to add, ``left-out`` otherwise.
 * @param relative Folder and file name to show.
 * @param detail Muted text on the right.
 * @returns The list item.
 */
function sourceAddRow(group, relative, detail) {
  const item = document.createElement("li");
  item.className = `sync-row ${group}`;
  const side = document.createElement("span");
  side.className = "sync-kept";
  side.textContent = detail;
  item.append(sourceName(relative), side);
  return item;
}

/**
 * Show what adding the dropped sources would copy, and ask to go on.
 *
 * Sources already in the project are matched by their original path: an
 * unchanged one needs nothing, and files that changed since they were
 * copied get the same choices as in the sync dialog. A different file
 * with a taken name is copied under a new name.
 *
 * @param check The ``sources_checked`` event.
 */
function showSourceAdd(check) {
  sourceAddPaths = check.sources;
  const files = (count) => `${count} file${count === 1 ? "" : "s"}`;
  const adding = check.add.filter((item) => item.state !== "existing");
  const existing = check.add.filter((item) => item.state === "existing");
  const count = adding.reduce((total, item) => total + item.files, 0);
  const pending = sourceAddPending(check.changes);
  byId("source-add-summary").textContent = sourceAddSummary(check);
  const counts = byId("source-add-counts");
  const list = byId("source-add-files");
  counts.replaceChildren();
  list.replaceChildren();
  const { added, changed, deleted } = check.changes;
  const differing = (item) => [...added, ...changed, ...deleted].filter((path) => (
    path === `sources/${item.name}` || path.startsWith(`sources/${item.name}/`)
  )).length;
  const sections = [
    ["added", "To add", count ? `${count} to add` : null, adding.map((item) => sourceAddRow(
      "added", item.name, item.state === "renamed"
        ? "Same name, different file · added under a new name"
        : item.kind === "folder" ? files(item.files) : "File",
    ))],
    ["", "Already in the project", existing.length ? `${existing.length} already added` : null, existing.map((item) => sourceAddRow(
      "", item.name, differing(item) ? `${files(differing(item))} changed since copied` : "No changes",
    ))],
  ];
  // A chip only: the changed files are listed under their own headings.
  sections.push(["changed", "", pending ? `${pending} changed` : null, []]);
  // Radio names must not repeat those of the sync dialog's rows.
  let index = 100000;
  for (const { group, paths } of sourceSyncGroups(check.changes)) {
    const heading = {
      added: "New in the original", changed: "Changed in the original",
      deleted: "Deleted from the original", edited: "Edited by you",
    }[group];
    sections.push([group, heading, null, paths.map((path) => sourceSyncRow(group, path, index++))]);
  }
  sections.push(
    ["left-out", "Left out", check.files.length ? `${check.files.length} left out` : null, [
      ...check.files.slice(0, 100).map((file) => sourceAddRow("left-out", file.path, sourceAddReason(file))),
      ...(check.files.length > 100 ? [sourceAddRow("left-out", `and ${check.files.length - 100} more`, "")] : []),
    ]],
    ["left-out", "Not added", null, check.skipped_folders.map((name) => sourceAddRow(
      "left-out", name, "No files this project indexes",
    ))],
  );
  for (const [group, title, chip, rows] of sections) {
    if (chip) {
      const item = document.createElement("li");
      item.className = `sync-count ${group}`;
      item.textContent = chip;
      counts.append(item);
    }
    if (!rows.length) continue;
    const heading = document.createElement("h3");
    heading.textContent = title;
    const items = document.createElement("ul");
    items.append(...rows);
    list.append(heading, items);
  }
  const confirm = byId("source-add-confirm");
  confirm.classList.toggle("hidden", !count && !pending);
  confirm.textContent = count ? "Add" : "Update";
  byId("source-add-cancel").textContent = count || pending ? "Cancel" : "Close";
  byId("source-add").showModal();
}

byId("source-add-cancel").addEventListener("click", () => byId("source-add").close());
byId("source-add-confirm").addEventListener("click", () => {
  byId("source-add").close();
  if (busy || !bridge) return;
  const decisions = {};
  for (const input of byId("source-add-files").querySelectorAll("input:checked")) {
    decisions[input.dataset.path] = input.value;
  }
  setBusy(true, "Adding sources and updating the index…");
  bridge.addProjectSources(JSON.stringify(sourceAddPaths), JSON.stringify(decisions));
});

/**
 * Show Send, or Stop while an answer is generated. A chat read meanwhile
 * shows a disabled Send: Stop belongs to the chat being answered.
 */
function updateSendButton() {
  const answering = busy && ready && activity.classList.contains("answer-progress");
  const stop = answering && !reading;
  byId("send").disabled = !ready || (busy && !stop)
    || Boolean(answerSettingsSave.pending) || answerSettingsSave.uncertain;
  byId("send").classList.toggle("stopping", stop);
  byId("send").querySelector("span").textContent = stop ? "■" : "↑";
  const sendLabel = stop ? "Stop generation"
    : answerSettingsSave.uncertain ? "Reopen project to verify settings"
      : answerSettingsSave.pending ? "Saving answer settings…"
        : "Send message";
  byId("send").setAttribute("aria-label", sendLabel);
  byId("send").title = sendLabel;
}

/**
 * Gate operation controls and update the visible activity state.
 *
 * @param value Whether a backend operation is active.
 * @param message Activity label; the default empty string clears the old
 *   text.
 */
function setBusy(value, message = "") {
  busy = value;
  byId("backend").disabled = ready || value;
  for (const id of ["chat-model", "embedding-model", "query-format", "pdf-ocr-mode"]) byId(id).disabled = value;
  // Closing Settings is independent of new-project readiness.
  showSetupLock();
  byId("conversation-name").contentEditable = String(!value);
  syncSourceDropTarget();
  if (!value) {
    activity.classList.remove("answer-progress");
    byId("send").classList.remove("waiting");
    answeringConversationId = "";
  }
  const answering = value && ready && activity.classList.contains("answer-progress");
  byId("question-form").classList.toggle("composer-disabled", value && !answering);
  byId("question-form").setAttribute("aria-busy", String(value));
  for (const id of ["attach-button", "attach-files", "attach-folder", "effort-button", "effort-model-range", "effort-depth-range", "effort-temperature", "effort-max-new-tokens", "effort-seed"]) {
    byId(id).disabled = value || !ready
      || (id === "effort-temperature" && byId(id).dataset.nativeOverride === "true");
  }
  byId("temperature").disabled = value
    || byId("temperature").dataset.nativeOverride === "true";
  // The next question can be typed while an answer is generated; sending
  // waits until it is done (the submit handler checks busy).
  byId("question").disabled = !ready || (value && !answering);
  if (value) {
    showNativeSourceDrag(false);
    byId("attach-menu").classList.add("hidden");
    byId("effort-menu").classList.add("hidden");
  }
  updateSendButton();
  byId("stop").classList.toggle("hidden", !value || answering);
  byId("new-chat").disabled = value || !ready;
  // While an answer runs, other chats can still be read, not changed.
  document.querySelectorAll(".conversation-item").forEach((item) => { item.disabled = (value && !answering) || !ready; });
  syncGeneratingConversations();
  document.querySelectorAll(".conversation-delete, .project-item, .project-settings, .message-branch, .chat-answer-documents").forEach((item) => { item.disabled = value || !ready; });
  refreshFeedbackControls();
  requestRegeneration();
  globalThis.kilinOutlinePanel?.request();
  globalThis.kilinOverviewPage?.request();
  showMemoryPolicy();
  byId("home-logo").disabled = value;
  byId("new-project").disabled = value;
  byId("stop").disabled = !value;
  activity.classList.toggle("hidden", !value);
  byId("activity-text").textContent = message;
  byId("connection").textContent = value ? "Busy" : (ready || bridge ? "Ready" : "Init");
  if (value) {
    byId("activity-percent").textContent = "Working…";
    byId("activity-detail").textContent = "";
  }
  if (!byId("models-panel").classList.contains("hidden")) renderModelsPanel();
  if (!value) focusComposer();
  globalThis.kilinPluginPanel?.refreshIfOpen();
  globalThis.kilinVersionPanel?.refreshIfOpen();
  globalThis.kilinSourceOrganizationPanel?.updateControls();
  globalThis.kilinModelGenerationPanel?.refreshIfOpen();
}

/**
 * Format a numeric duration for display in seconds or minutes.
 *
 * @param value Elapsed or estimated seconds.
 * @returns Formatted duration text.
 */
function seconds(value) {
  const rounded = Math.max(0, Math.round(value));
  const minutes = Math.floor(rounded / 60);
  const remainder = rounded % 60;
  return minutes ? `${minutes}m ${remainder}s` : `${remainder}s`;
}

/**
 * Format a byte count using compact binary units.
 *
 * @param value Raw byte count.
 * @returns Human-readable binary-unit size.
 */
function bytes(value) {
  const amount = Math.max(0, Number(value) || 0);
  const units = ["B", "KB", "MB", "GB", "TB"];
  let size = amount;
  let unit = 0;
  while (size >= 1024 && unit < units.length - 1) {
    size /= 1024;
    unit += 1;
  }
  const digits = unit === 0 || size >= 100 ? 0 : (size >= 10 ? 1 : 2);
  return `${size.toFixed(digits)} ${units[unit]}`;
}

/**
 * Describe a model-download progress update.
 *
 * @param data Model-download heartbeat data.
 * @returns Elapsed time, progress, and estimated time details.
 */
function downloadProgress(data) {
  const downloaded = Math.max(0, Number(data.completed_bytes) || 0);
  const total = Math.max(0, Number(data.total_bytes) || 0);
  const rate = Math.max(0, Number(data.bytes_per_second) || 0);
  const elapsed = Math.max(0, Number(data.elapsed_seconds) || 0);
  const percent = total ? Math.min(100, (downloaded / total) * 100) : null;
  const parts = [`${seconds(elapsed)} elapsed`];
  if (total) parts.push(`${bytes(downloaded)} of ${bytes(total)}`);
  if (rate) parts.push(`${bytes(rate)}/s`);
  if (data.eta_seconds != null && Number.isFinite(Number(data.eta_seconds))) {
    parts.push(Number(data.eta_seconds) <= 0 ? "finishing…" : `about ${seconds(data.eta_seconds)} left`);
  } else {
    parts.push("estimating time remaining…");
  }
  return { percent, text: parts.join(" · ") };
}

/**
 * Update the setup card's download progress meter.
 *
 * @param percent Current completion percentage, or null.
 */
function updateDownloadMeter(percent) {
  const meter = byId("readiness-meter");
  meter.classList.remove("hidden");
  meter.classList.toggle("indeterminate", percent == null);
  if (percent == null) {
    meter.removeAttribute("aria-valuenow");
    meter.querySelector("span").style.width = "";
  } else {
    const value = Math.min(100, Math.max(0, percent));
    meter.setAttribute("aria-valuenow", value.toFixed(1));
    meter.querySelector("span").style.width = `${value}%`;
  }
}

/**
 * Render backend progress, elapsed time, and optional remaining time.
 *
 * @param data Progress event; percentages are presentation values, not
 *   guarantees.
 */
function showProgress(data) {
  setBusy(true, data.message);
  const percent = Math.min(100, Math.max(0, Number(data.percent)));
  byId("activity-percent").textContent = `${percent.toFixed(1)}% overall`;
  const details = [];
  if (data.current != null && data.total != null) {
    details.push(`${data.current.toLocaleString()} / ${data.total.toLocaleString()}`);
  }
  if (data.remaining != null) {
    details.push(`${data.remaining.toLocaleString()} remaining`);
  }
  if (data.elapsed_seconds != null) {
    details.push(`${seconds(data.elapsed_seconds)} elapsed`);
  }
  if (data.eta_seconds != null) {
    details.push(`about ${seconds(data.eta_seconds)} left`);
  }
  byId("activity-detail").textContent = details.join(" · ");
  if (data.stage === "building_source_cards") {
    byId("source-card-progress").textContent =
      `Generating source cards: ${data.current ?? 0} / ${data.total ?? 0}`;
  }
}

/**
 * Remove the active reference preview and reset its selection state.
 */
function clearSourcePreview() {
  activeReference?.button?.classList.remove("active");
  activeReference?.holder?.classList.remove("expanded");
  activeReference?.preview?.remove();
  activeReference = null;
}

/**
 * Clear selected-turn and reference presentation state.
 */
function clearReferences() {
  selectedTurn?.classList.remove("selected");
  selectedTurn = null;
  globalThis.kilinOutlinePanel?.select(0);
  byId("references-for").textContent = "Select an answer to see its sources.";
  byId("references-list").replaceChildren();
  clearSourcePreview();
}

/**
 * Create a source-preview container and return its DOM references.
 * @returns Object containing the preview DOM references.
 */
function makeSourcePreview() {
  const preview = document.createElement("section");
  preview.className = "source-preview";
  preview.setAttribute("aria-label", "Cited source preview");
  const heading = document.createElement("header");
  heading.className = "source-preview-heading";
  const note = document.createElement("p");
  note.className = "hint";
  const close = document.createElement("button");
  close.type = "button";
  close.className = "sidebar-toggle";
  close.textContent = "Close";
  const lines = document.createElement("pre");
  lines.className = "source-preview-lines";
  heading.append(note, close);
  preview.append(heading, lines);
  return { preview, close, note, lines };
}

/**
 * Toggle a citation preview or request it from the read-only worker.
 *
 * @param item Conversation article containing the answer.
 * @param source Evidence record carrying a citation number and provenance.
 * @param button Reference button whose active state is updated.
 * @param holder Container in which to place the preview.
 * @param turnUuid UUID of the committed turn owning the citation.
 */
function openReference(item, source, button, holder, turnUuid) {
  const conversationId = item.dataset.conversationId;
  if (conversationId !== (reading?.id || activeConversationId)) return;
  byId("references-section").open = true;
  const turnIndex = Number(item.dataset.turnIndex);
  const citation = Number(source.citation);
  if (activeReference?.conversationId === conversationId
      && activeReference?.turnUuid === turnUuid
      && activeReference?.turnIndex === turnIndex
      && activeReference?.citation === citation) {
    clearSourcePreview();
    return;
  }
  clearSourcePreview();
  const nodes = makeSourcePreview();
  nodes.note.textContent = "Loading nearby lines…";
  nodes.close.addEventListener("click", clearSourcePreview);
  holder.append(nodes.preview);
  holder.classList.add("expanded");
  button.classList.add("active");
  const requestId = ++referenceRequestId;
  activeReference = { project: openProjectPath, conversationId, turnUuid,
    turnIndex, citation, requestId, button, holder, ...nodes };
  bridge?.previewReference(conversationId, turnUuid, turnIndex,
    citation, requestId);
  nodes.preview.scrollIntoView({ block: "nearest" });
}

/**
 * Select an answer and render its evidence list, optionally opening a
 * citation.
 *
 * @param item Conversation article to mark as selected.
 * @param turn Saved or newly completed question/answer/evidence record.
 * @param citation Optional evidence number to open immediately.
 */
function selectTurn(item, turn, citation = null) {
  selectedTurn?.classList.remove("selected");
  selectedTurn = item;
  item.classList.add("selected");
  globalThis.kilinOutlinePanel?.select(Number(item.dataset.turnIndex) + 1);
  clearSourcePreview();
  const evidence = turn.evidence || [];
  const { labels, cited } = labelsForTurn(turn);
  const sources = referencedSources(evidence, labels, cited);
  // Use the summary already saved for routing; never summarize in the GUI.
  const summary = turn.parameters?.representation?.summary;
  const question = splitAttached(turn.question).question.replace(/\s+/g, " ").trim();
  const fallback = question.length > 200
    ? `${question.slice(0, 200).trimEnd()}…` : question || "Question unavailable";
  const description = typeof summary === "string" && summary.trim()
    ? summary.trim() : fallback;
  const heading = byId("references-for");
  heading.textContent = `Turn ${Number(item.dataset.turnIndex) + 1} — ${description}`;
  const detail = !evidence.length
    ? "No sources saved for this answer."
    : cited && cited < evidence.length
      ? `${cited} cited of ${evidence.length} passages read`
      : "";
  if (detail) {
    const line = document.createElement("span");
    line.className = "reference-statistics";
    line.textContent = detail;
    heading.append(line);
  }
  const list = byId("references-list");
  list.replaceChildren();
  for (const source of sources) {
    const holder = document.createElement("div");
    holder.className = "reference-entry";
    const button = document.createElement("button");
    button.type = "button";
    button.className = "reference-item";
    button.dataset.citation = String(source.citation);
    const number = document.createElement("span");
    number.className = "reference-number";
    number.textContent = String(labels.get(Number(source.citation)));
    const path = document.createElement("span");
    path.className = "reference-path";
    path.textContent = source.location;
    button.append(number, path);
    button.addEventListener("click", () => openReference(
      item, source, button, holder, turn.conversation_turn_uuid));
    holder.append(button);
    list.append(holder);
  }
  if (citation !== null) {
    const source = (turn.evidence || []).find((entry) => Number(entry.citation) === citation);
    const button = list.querySelector(`[data-citation="${citation}"]`);
    if (source && button) openReference(item, source, button,
      button.parentElement, turn.conversation_turn_uuid);
  }
}
/**
 * Reject late replies, including those from an earlier click on the same
 * citation or a different conversation with identical citation numbers.
 *
 * @param data Correlated preview success or error event.
 * @returns Whether this is still the exact displayed request.
 */
function matchesReference(data) {
  return Boolean(activeReference
    && activeReference.project === openProjectPath
    && activeReference.conversationId === (reading?.id || activeConversationId)
    && data.project === activeReference.project
    && data.conversation_id === activeReference.conversationId
    && data.turn_uuid === activeReference.turnUuid
    && data.turn_index === activeReference.turnIndex
    && data.citation === activeReference.citation
    && data.request_id === activeReference.requestId);
}

/**
 * Render numbered source lines only for the currently active reference.
 *
 * @param data Reference response with matching turn/citation identifiers
 *   and lines.
 */
function renderSourcePreview(data) {
  if (!matchesReference(data)) return;
  const location = data.location;
  activeReference.note.textContent = data.note
    ? `${location} · ${data.note}` : location;
  const host = activeReference.lines;
  host.replaceChildren();
  for (const line of data.lines) {
    const row = document.createElement("span");
    row.className = line.highlighted ? "source-line highlighted" : "source-line";
    const number = document.createElement("span");
    number.className = "source-line-number";
    number.textContent = String(line.number);
    const content = document.createElement("span");
    content.className = "source-line-text";
    content.textContent = line.text || " ";
    row.append(number, content);
    host.append(row);
  }
  activeReference.preview.scrollIntoView({ block: "nearest" });
}


/**
 * Number the cited sources 1, 2, 3… in the order the answer cites them.
 *
 * Evidence numbers count all retrieved passages, so they can be large
 * (143, 286…). Only the labels the user sees change; links still use the
 * evidence numbers.
 *
 * @param markers Evidence numbers of each linked citation marker, in
 *   reading order, such as [[143], [286, 288]].
 * @param evidence The turn's evidence records.
 * @returns Map from evidence number to shown label. Evidence the answer
 *   does not cite follows, in its saved order.
 */
function citationLabels(markers, evidence) {
  const labels = new Map();
  const label = (number) => {
    if (!labels.has(number)) labels.set(number, labels.size + 1);
  };
  markers.flat().forEach(label);
  evidence.forEach((source) => label(Number(source.citation)));
  return labels;
}

// Shown labels of each rendered turn and how many sources its answer
// cites, shared by its answer and references.
const turnCitationLabels = new WeakMap();

/**
 * Choose and order the sources the References panel lists.
 *
 * An answer may read many passages but cite only a few: list those, in
 * their label order, unless the answer cites none.
 *
 * @param evidence The turn's evidence records.
 * @param labels Map from evidence number to shown label.
 * @param cited Number of distinct sources the answer cites.
 * @returns The evidence records to list.
 */
function referencedSources(evidence, labels, cited) {
  return evidence
    .filter((source) => !cited || labels.get(Number(source.citation)) <= cited)
    .sort((a, b) => labels.get(Number(a.citation)) - labels.get(Number(b.citation)));
}

/**
 * Return the shown citation labels of a turn, numbering its evidence in
 * order when its answer has not been rendered.
 *
 * @param turn Saved question, answer, and evidence data.
 * @returns ``labels`` (evidence number to shown label) and ``cited``, the
 *   number of distinct sources the answer cites; those have labels 1 to
 *   ``cited``.
 */
function labelsForTurn(turn) {
  return turnCitationLabels.get(turn)
    || { labels: citationLabels([], turn.evidence || []), cited: 0 };
}

/**
 * Render answer text with links only for recognized numeric citations.
 *
 * @param answer Destination DOM element.
 * @param turn Answer text and its evidence records.
 * @param item Conversation article used when selecting a linked citation.
 * @param thinkingMs Time spent on thinking, or null if absent.
 */
function renderAnswer(answer, turn, item, thinkingMs = null) {
  // An answer that cites no evidence can have numbers of its own, such as
  // the references in a text of the user. They stay as they are.
  const cites = turn.parameters?.cites_evidence !== false;
  const citations = new Set((cites && turn.evidence || []).map((source) => Number(source.citation)));
  const parts = splitThinking(turn.answer);
  if (parts.thinking) {
    answer.append(thoughtsBlock(parts.thinking,
      thinkingMs == null ? "Show thinking" : `Thought for ${formatDuration(thinkingMs)}`));
  }
  // Rejected reasoning is saved separately from the answer so neither
  // history nor copied answers treat it as successful model output.
  const incompleteThinking = turn.parameters?.incomplete_thinking;
  if (typeof incompleteThinking === "string" && incompleteThinking.trim()) {
    answer.append(thoughtsBlock(incompleteThinking,
      "Thinking from incomplete generation"));
  }
  // Truncated final text is diagnostic only, like rejected reasoning.
  // Render it literally: unfinished Markdown and citations are unverified.
  const incompleteAnswer = turn.parameters?.incomplete_answer;
  if (typeof incompleteAnswer === "string" && incompleteAnswer.trim()) {
    answer.append(thoughtsBlock(incompleteAnswer,
      "Partial answer from incomplete generation"));
  }
  // Markdown and citations are both recognized; only evidence numbers that
  // belong to this answer become links.
  const markerNumbers = (marker) => {
    const numbers = marker.slice(1, -1).split(",").map((value) => Number(value.trim()));
    return numbers.every((number) => citations.has(number)) ? numbers : null;
  };
  // A first, unseen pass finds the linked markers in reading order, so
  // they can be shown as 1, 2, 3… instead of evidence numbers.
  const markers = [];
  renderMarkdown(document.createElement("div"), parts.answer, (marker) => {
    const numbers = markerNumbers(marker);
    if (numbers) markers.push(numbers);
    return null;
  });
  const labels = citationLabels(markers, turn.evidence || []);
  turnCitationLabels.set(turn, { labels, cited: new Set(markers.flat()).size });
  const body = document.createElement("div");
  body.className = "answer-body";
  renderMarkdown(body, parts.answer, (marker) => {
    const numbers = markerNumbers(marker);
    if (!numbers) return null;
    const superscript = document.createElement("sup");
    superscript.className = "answer-citation";
    numbers.forEach((number, index) => {
      if (index) superscript.append(document.createTextNode(","));
      const link = document.createElement("button");
      link.type = "button";
      link.textContent = String(labels.get(number));
      link.setAttribute("aria-label", `Show reference ${labels.get(number)}`);
      link.addEventListener("click", (event) => {
        event.stopPropagation();
        chooseSidePanels(true);
        selectTurn(item, turn, number);
      });
      superscript.append(link);
    });
    return superscript;
  });
  answer.append(body);
  globalThis.kilinChatAnswers?.show(answer, body, item, turn);
  globalThis.kilinRemembered?.below(answer, turn);
  if (turn.parameters?.finish_reason === "length") {
    const notice = document.createElement("p");
    notice.className = "answer-limit-notice";
    notice.setAttribute("role", "status");
    notice.textContent = "This answer reached the token limit and may be incomplete. Ask for a shorter answer, or raise Maximum answer tokens in Settings and retry.";
    answer.append(notice);
  }
}

/**
 * Highlight or select the destination saved turn after a referenced chat opens.
 */
function highlightMemoryOrigin() {
  if (!memoryNavigation) return;
  const shown = reading?.id || activeConversationId;
  if (shown !== memoryNavigation.conversationId) return;
  const place = `[data-turn-index="${memoryNavigation.turnNumber - 1}"]`;
  const target = conversation.querySelector(
    `.turn:not(.pending):not(.stopped)${place}, .earlier-answer${place}`);
  if (target && memoryNavigation.select) {
    selectTurn(target, shownTurns.get(target).turn);
    target.scrollIntoView({ block: "start" });
  } else if (target) {
    if (target.matches(".earlier-answer")) target.open = true;
    conversation.querySelectorAll(".memory-origin-highlight").forEach(
      (item) => item.classList.remove("memory-origin-highlight"));
    target.classList.add("memory-origin-highlight");
    target.scrollIntoView({ block: "center" });
  }
  memoryNavigation = null;
}

/**
 * Navigate to one currently active origin of a retrieved memory, or to an
 * answer of an outline.
 * @param origin Saved conversation ID and one-based turn number.
 * @param select Whether to select the answer and show it from its question
 *   on, instead of highlighting it in the middle of the page.
 */
function openMemoryOrigin(origin, select = false) {
  if (!bridge || !origin || !Number.isSafeInteger(origin.turn_number)
      || origin.turn_number < 1) return;
  const candidate = lastConversationData?.conversations?.find((item) =>
    item.conversation_id === origin.conversation_id);
  if (!candidate) return;
  memoryNavigation = {
    conversationId: origin.conversation_id,
    turnNumber: origin.turn_number,
    select,
  };
  if (origin.conversation_id === (reading?.id || activeConversationId)) {
    globalThis.kilinOverviewPage?.hide();
    highlightMemoryOrigin();
  } else if (busy && answeringConversationId) {
    readConversation(candidate);
  } else if (!busy) {
    setBusy(true, "Opening conversation…");
    bridge.selectConversation(origin.conversation_id);
  } else {
    memoryNavigation = null;
  }
}

/**
 * Go to the earlier question behind a quote or a list item of an answer.
 *
 * A branch keeps the turns before it, with their identities. The page stays
 * in the chat on screen if the question is also in this one.
 *
 * @param reference Saved chat, turn identity and position, from 1.
 */
function openChatReference(reference) {
  const here = [...conversation.querySelectorAll(".turn")].find((item) =>
    shownTurns.get(item)?.turn.conversation_turn_uuid === reference.turn_uuid);
  const origin = here ? {
    conversation_id: reading?.id || activeConversationId,
    turn_number: shownTurns.get(here).index + 1,
  } : { conversation_id: reference.conversation_id, turn_number: reference.number };
  if (!lastConversationData?.conversations?.some((item) =>
    item.conversation_id === origin.conversation_id)) {
    error.textContent = "The chat with this question is no longer in the project.";
    error.classList.remove("hidden");
    return;
  }
  openMemoryOrigin(origin, true);
}

/**
 * Request current trace summaries for the visible memory popover.
 *
 * @param entries Remembered-message identities and their preview elements.
 */
function requestMemorySummaries(entries) {
  if (!bridge || !openProjectPath || !entries.length) return;
  const requestId = ++memorySummarySequence;
  for (const entry of entries) {
    entry.preview.hidden = true;
    entry.preview.textContent = "";
    entry.preview.dataset.requestId = String(requestId);
  }
  memorySummaryPending.set(requestId, {project: openProjectPath, entries});
  // Bound pending UI state if the backend becomes unavailable.
  if (memorySummaryPending.size > 64) {
    memorySummaryPending.delete(memorySummaryPending.keys().next().value);
  }
  bridge.requestMemorySummaries(openProjectPath, JSON.stringify({
    request_id: requestId,
    references: entries.map((item) => ({
      turn_uuid: item.turnUuid, role: item.role, origins: item.origins,
    })),
  }));
}

/**
 * Update previews only from the matching project and latest trace read.
 *
 * @param data Correlated memory_summaries reply from the engine.
 */
function receiveMemorySummaries(data) {
  const pending = memorySummaryPending.get(data.request_id);
  if (!pending) return;
  memorySummaryPending.delete(data.request_id);
  if (data.project !== openProjectPath || data.project !== pending.project
      || data.error || !Array.isArray(data.summaries)) return;
  for (const entry of pending.entries) {
    if (entry.preview.dataset.requestId !== String(data.request_id)) continue;
    const found = data.summaries.find((item) =>
      item.turn_uuid === entry.turnUuid && item.role === entry.role);
    const text = typeof found?.text === "string" ? found.text : "";
    let displayed = text;
    if (entry.role === "user") {
      const characters = Array.from(text);
      if (characters.length > 160) {
        displayed = characters.slice(0, 159).join("") + "…";
      }
    }
    entry.preview.textContent = displayed;
    entry.preview.hidden = !displayed;
  }
}

/**
 * Add a compact, expandable memory reference control to the answer actions.
 * Memory origins remain separate from documentary source citations.
 * @param row Completed answer's action row.
 * @param turn Saved turn including optional memory references.
 */
function appendMemoryProvenance(row, turn) {
  const references = turn.parameters?.memory_references;
  if (!Array.isArray(references) || !references.length) return;
  const wrapper = document.createElement("div");
  wrapper.className = "memory-provenance-wrapper";
  wrapper.hidden = true;
  const panel = document.createElement("section");
  panel.className = "memory-provenance";
  panel.id = `memory-provenance-${turn.conversation_turn_uuid}`;
  panel.setAttribute("role", "region");
  panel.setAttribute("aria-label", "Earlier conversation memory (not source evidence)");
  // Group by durable turn identity so both roles use an active origin.
  const groups = new Map();
  const summaries = [];
  for (const [index, reference] of references.entries()) {
    const origins = Array.isArray(reference.origins) ? reference.origins : [];
    const origin = origins.find((item) => lastConversationData?.conversations
      ?.some((entry) => entry.conversation_id === item.conversation_id));
    const key = typeof reference.turn_uuid === "string" && reference.turn_uuid
      ? `turn:${reference.turn_uuid}`
      : origin ? `origin:${origin.conversation_id}:${origin.turn_number}`
        : `unavailable:${index}`;
    if (!groups.has(key)) groups.set(key, {origin: null, messages: []});
    const group = groups.get(key);
    if (!group.origin && origin) group.origin = origin;
    const role = reference.role === "user" ? "Question"
      : reference.role === "assistant" ? "Answer" : "Message";
    group.messages.push({
      role, turnUuid: reference.turn_uuid,
      origins: origins.filter((item) => lastConversationData?.conversations
        ?.some((entry) => entry.conversation_id === item.conversation_id)),
    });
  }
  for (const group of groups.values()) {
    const origin = group.origin;
    const details = lastConversationData?.conversations?.find((item) =>
      item.conversation_id === origin?.conversation_id);
    const item = document.createElement("section");
    item.className = "memory-turn";
    for (const message of group.messages) {
      const link = document.createElement("button");
      link.type = "button";
      const alignment = message.role === "Question" ? "memory-question"
        : message.role === "Answer" ? "memory-answer" : "memory-other";
      link.className = `memory-message ${alignment}`;
      const name = origin ? details.name : "Conversation unavailable";
      const suffix = origin ? ` · Turn ${origin.turn_number} — ${message.role}`
        : ` — ${message.role}`;
      const nameLabel = document.createElement("span");
      nameLabel.className = "memory-message-name";
      nameLabel.textContent = name;
      const roleLabel = document.createElement("span");
      roleLabel.className = "memory-message-role";
      roleLabel.textContent = suffix;
      link.append(nameLabel, roleLabel);
      if (origin && (message.role === "Question"
          || message.role === "Answer")
          && typeof message.turnUuid === "string") {
        const preview = document.createElement("span");
        preview.className = "memory-message-preview";
        preview.hidden = true;
        link.append(preview);
        summaries.push({
          turnUuid: message.turnUuid,
          role: message.role === "Question" ? "user" : "assistant",
          origins: message.origins,
          preview,
        });
      }
      link.title = origin
        ? `Open ${name}${suffix}; not source evidence.`
        : "Conversation unavailable; not source evidence.";
      link.disabled = !origin;
      if (origin) link.addEventListener("click", (event) => {
        event.stopPropagation();
        openMemoryOrigin(origin);
      });
      item.append(link);
    }
    panel.append(item);
  }
  const count = references.length;
  const description = `${count} conversation ${count === 1 ? "memory" : "memories"}`
    + ` from ${groups.size} ${groups.size === 1 ? "turn" : "turns"}`
    + " (not source evidence)";
  const toggle = document.createElement("button");
  toggle.type = "button";
  toggle.className = "message-action memory-toggle";
  toggle.title = description;
  toggle.innerHTML = '<svg aria-hidden="true" viewBox="0 0 24 24">'
    + '<path d="M4 5h16v12H9l-5 4V5z"/>'
    + '<path d="M8 9h8M8 13h5"/></svg>';
  const badge = document.createElement("span");
  badge.className = "memory-toggle-count";
  badge.textContent = String(count);
  toggle.append(badge);
  toggle.setAttribute("aria-controls", panel.id);
  const setExpanded = (expanded) => {
    wrapper.hidden = !expanded;
    row.classList.toggle("memory-expanded", expanded);
    toggle.setAttribute("aria-expanded", String(expanded));
    toggle.setAttribute("aria-label", `${expanded ? "Hide" : "Show"} ${description}`);
  };
  setExpanded(false);
  toggle.addEventListener("click", (event) => {
    event.stopPropagation();
    setExpanded(wrapper.hidden);
    if (!wrapper.hidden) requestMemorySummaries(summaries);
  });
  row.addEventListener("keydown", (event) => {
    if (event.key !== "Escape" || wrapper.hidden) return;
    event.stopPropagation();
    setExpanded(false);
    toggle.focus();
  });
  row.classList.add("memory-available");
  row.prepend(toggle);
  wrapper.append(panel);
  row.append(wrapper);
}

// Markdown blocks the renderer recognizes at the start of a line.
const MARKDOWN_FENCE = /^\s*(`{3,})[^`]*$/;
// The end of a block of code: backticks without the name of a language.
const MARKDOWN_FENCE_END = /^\s*(`{3,})(?![\w{`])\s*/;
const MARKDOWN_HEADING = /^\s{0,3}(#{1,6})\s+(.*)$/;
const MARKDOWN_RULE = /^\s{0,3}([-*_])(\s*\1){2,}\s*$/;
const MARKDOWN_QUOTE = /^\s{0,3}>\s?/;
const MARKDOWN_BULLET = /^\s{0,3}[-*+]\s+/;
const MARKDOWN_NUMBER = /^\s{0,3}\d{1,3}[.)]\s+/;
// Display maths: a line starting with $$ or \[, up to the closing $$ or \].
// If text follows in the same line, all of it is text. \[1\] is a citation.
const MARKDOWN_MATH = /^\s*(?:\$\$(?!\$|.*\$\$\s*[^\s.,;:])|\\\[(?![\d\s,]+\\\]|.*\\\]\s*[^\s.,;:]))/;
// The line under a table's header: dashes per column, colons for alignment.
const MARKDOWN_TABLE_DIVIDER = /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/;
// Lists and quotes deeper than this stay text, so that a reply that only
// repeats a mark cannot stop the page.
const MARKDOWN_DEPTH = 20;

/**
 * Split one Markdown table row into its cell texts.
 *
 * Outer pipes are optional; an escaped pipe (\|) stays inside its cell. So
 * does one in code or maths, unless the row has too few cells then.
 *
 * @param line Table row source line.
 * @param columns Number of columns of the table.
 * @returns Trimmed cell texts, left to right.
 */
function markdownTableCells(line, columns) {
  let row = line.trim();
  if (row.startsWith("|")) row = row.slice(1);
  if (row.endsWith("|") && !row.endsWith("\\|")) row = row.slice(0, -1);
  const split = (source) => source.split(/(?<!\\)\|/).map((cell) => cell.trim().replace(/\\\|/g, "|"));
  const cells = split(row);
  const whole = split(row.replace(/`[^`]+`|\$[^$]+\$|\\\(.+?\\\)/g, (part) => part.replace(/(?<!\\)\|/g, "\\|")));
  return whole.length < columns ? cells : whole;
}

/**
 * Detect a Markdown table: a header row, then a divider row with the same
 * number of columns.
 *
 * @param lines All source lines.
 * @param index Index of the candidate header row.
 * @returns Whether a table starts at this line.
 */
function isMarkdownTableStart(lines, index) {
  const header = lines[index];
  const divider = lines[index + 1];
  if (!header?.includes("|") || !divider?.includes("|") || !MARKDOWN_TABLE_DIVIDER.test(divider)) return false;
  const columns = markdownTableCells(divider, Infinity).length;
  return markdownTableCells(header, columns).length === columns;
}

/**
 * Detect Markdown lines that begin a block-level structure.
 *
 * @param line Candidate Markdown source line.
 * @returns Whether the line starts a supported Markdown block.
 */
function isMarkdownBlockStart(line) {
  return [MARKDOWN_FENCE, MARKDOWN_MATH, MARKDOWN_HEADING, MARKDOWN_RULE, MARKDOWN_QUOTE, MARKDOWN_BULLET,
    MARKDOWN_NUMBER].some((pattern) => pattern.test(line));
}

/**
 * Find the end of a block of code: a line with at least as many backticks.
 *
 * A file with code in it, such as a README, can have blocks inside: each
 * names its language, and has an end of its own.
 *
 * @param lines All source lines.
 * @param index Index of its first line.
 * @returns Index of its last line, or the number of lines if it has no end.
 */
function markdownFenceEnd(lines, index) {
  const marks = (line, pattern) => line.match(pattern)?.[1].length ?? 0;
  const own = marks(lines[index], MARKDOWN_FENCE);
  let inside = 0, first = lines.length;
  for (let end = index + 1; end < lines.length; end += 1) {
    if (marks(lines[end], MARKDOWN_FENCE_END) >= own) {
      if (!inside) return end;
      inside -= 1;
      first = Math.min(first, end);
    } else if (marks(lines[end], MARKDOWN_FENCE) >= own) inside += 1;
  }
  // The blocks do not add up, so the first end counts.
  return first;
}

/**
 * Read display maths, $$ … $$ or \[ … \], from its first line on.
 *
 * @param lines All source lines.
 * @param index Index of its first line.
 * @returns Its LaTeX as tex, its source, the index of its last line as end and
 *   the text behind it there; or null if it is none, or has no end.
 */
function displayMaths(lines, index) {
  const open = lines[index].trim().slice(0, 2);
  const close = open === "$$" ? /(?<!\\)\$\$/ : /\\\]/;
  const inside = [];
  for (let end = index; end < lines.length; end += 1) {
    const line = end > index ? lines[end].trim() : lines[end].trim().slice(2);
    const at = line.search(close);
    inside.push(at < 0 ? line : line.slice(0, at));
    if (at < 0) continue;
    const tex = inside.join("\n");
    // Nothing, or paragraphs of text, between two marks is no formula.
    if (!tex.trim() || (/\n\n/.test(tex) && MATHS_WORDS.test(tex))) return null;
    const behind = line.slice(at + 2).trim();
    const stop = /^[.,;:]$/.test(behind) ? behind : "";
    return { tex: tex + stop, source: open + tex + line.slice(at, at + 2) + stop, end, behind: stop ? "" : behind };
  }
  return null;
}

/**
 * Find the end of a text: an empty line, or the beginning of another block.
 *
 * A formula can begin at the end of a line, as in "We get: $$". The line is
 * divided there.
 *
 * @param lines All source lines.
 * @param index Index of its first line.
 * @returns Index of the first line behind it.
 */
function markdownTextEnd(lines, index) {
  let end = index;
  while (end < lines.length && lines[end].trim() && !isMarkdownTableStart(lines, end)
    && (end === index || !isMarkdownBlockStart(lines[end]))) {
    const [, text, open] = lines[end].match(/^(.*[^\s$])\s*(\$\$|\\\[)\s*$/) ?? [];
    // In "the sum $$ a + b $$", the last mark is an end.
    const maths = open && text.split("$$").length % 2 ? displayMaths([open, ...lines.slice(end + 1)], 0) : null;
    // It has no empty lines, and the line in which it ends begins with $$.
    if (maths && /^(?:\n.+)+\n$/.test(maths.tex) && !MATHS_WORDS.test(maths.tex)) lines.splice(end, 1, text, open);
    end += 1;
  }
  return end;
}

/**
 * Measure how far a line is indented; a tab counts as four spaces.
 *
 * @param line Source line.
 * @returns Number of spaces before its text.
 */
function indentation(line) {
  return line.match(/^\s*/)[0].replace(/\t/g, "    ").length;
}

/**
 * Move lines to the left. Tabs further in stay, because a Makefile needs them.
 *
 * @param lines Source lines.
 * @param width Number of spaces to take away before their text, if they are
 *   there.
 * @returns New lines.
 */
function outdent(lines, width) {
  return lines.map((line) => {
    let at = 0, left = width;
    while (left > 0 && /\s/.test(line[at] ?? "")) left -= line[at++] === "\t" ? 4 : 1;
    return " ".repeat(Math.max(0, -left)) + line.slice(at);
  });
}

/**
 * Find the end of a list item.
 *
 * What is indented belongs to it, also behind empty lines: more text, lists,
 * code, tables and maths. So does text below a line that ends with two
 * spaces, because these only break the line.
 *
 * @param lines All source lines, the first one without its mark.
 * @param index Index of the first line of the item.
 * @param width Number of spaces that the other lines have at least.
 * @returns Index of the first line behind the item.
 */
function markdownItemEnd(lines, index, width) {
  let end = index + 1;
  for (let next = index; next < lines.length; next += 1) {
    if (!lines[next].trim()) continue;
    if (next > index && indentation(lines[next]) < width && !(/\S {2,}$/.test(lines[next - 1])
      && !isMarkdownBlockStart(lines[next]) && !isMarkdownTableStart(lines, next))) break;
    // Code and maths are whole, also if their other lines are less indented.
    if (MARKDOWN_FENCE.test(lines[next])) {
      const last = markdownFenceEnd(lines, next);
      if (last < lines.length) next = last;
    } else if (MARKDOWN_MATH.test(lines[next])) next = displayMaths(lines, next)?.end ?? next;
    end = next + 1;
  }
  return end;
}

/**
 * Build what stands in a list item: its text, and then anything below it.
 *
 * @param item Element of the item.
 * @param lines Its lines, without the mark and its indentation.
 * @param linkCitation As for renderMarkdown().
 * @param depth How many lists and quotes are around it.
 */
function fillMarkdownItem(item, lines, linkCitation, depth) {
  const [box, done] = lines[0].match(/^\[([ xX])\]\s+/) ?? [""];
  if (box) {
    item.className = "task";
    lines[0] = (done === " " ? "\u2610 " : "\u2611 ") + lines[0].slice(box.length);
  }
  // An item can begin with code, maths or a heading. "# x" is a comment of
  // code there, and "> 5" a comparison.
  const isBlock = [MARKDOWN_FENCE, MARKDOWN_MATH, /^#{2,6}\s/].some((pattern) => pattern.test(lines[0]));
  const end = isBlock ? 0 : markdownTextEnd(lines, 0);
  appendInlineMarkdown(item, lines.slice(0, end).join("\n"), linkCitation);
  renderMarkdown(item, lines.slice(end).join("\n"), linkCitation, depth);
}

/**
 * Build a list, with everything that belongs to its items.
 *
 * The written numbers count. With "1." each time, the list counts on; a
 * number that goes back begins another list.
 *
 * @param host Element that receives the list.
 * @param lines All source lines.
 * @param index Index of its first line.
 * @param linkCitation As for renderMarkdown().
 * @param depth How many lists and quotes are around its items.
 * @returns Index of the first line behind the list.
 */
function appendMarkdownList(host, lines, index, linkCitation, depth) {
  const pattern = MARKDOWN_NUMBER.test(lines[index]) ? MARKDOWN_NUMBER : MARKDOWN_BULLET;
  const list = document.createElement(pattern === MARKDOWN_NUMBER ? "ol" : "ul");
  const goesOn = (at) => at < lines.length && pattern.test(lines[at]) && !MARKDOWN_RULE.test(lines[at]);
  // Bullets have no number, and nothing that is compared with NaN is true.
  let written = parseInt(lines[index], 10), shown = written - 1;
  if (shown) list.start = written;
  while (goesOn(index)) {
    const [mark] = lines[index].match(pattern);
    const item = document.createElement("li");
    const number = parseInt(mark, 10);
    if (number < written) break;
    if (number > shown + 1) item.value = number;
    shown = Math.max(number, shown + 1);
    written = number;
    lines[index] = lines[index].slice(mark.length);
    const end = markdownItemEnd(lines, index, indentation(mark) + 2);
    const more = lines.slice(index + 1, end);
    const width = indentation(more.find((line) => /^\s+\S/.test(line)) ?? "");
    fillMarkdownItem(item, [lines[index], ...outdent(more, width)], linkCitation, depth);
    list.append(item);
    // Items with empty lines between them are one list.
    index = end;
    while (index < lines.length && !lines[index].trim()) index += 1;
    if (index > end && goesOn(index)) list.className = "spaced";
  }
  host.append(list);
  return index;
}

/**
 * Build LaTeX maths as MathML, which Qt WebEngine draws natively.
 *
 * KaTeX (``katex/katex.min.js``) writes the markup itself and runs
 * without ``trust``, so commands such as \href are refused. LaTeX it
 * cannot read, or a missing KaTeX, shows the original text instead. The
 * label of an equation in a manuscript is not shown.
 *
 * @param tex LaTeX between the delimiters.
 * @param source The original text, delimiters included.
 * @param display Whether it is display maths on its own line.
 * @returns New element holding the maths.
 */
function mathNode(tex, source, display) {
  const node = document.createElement(display ? "div" : "span");
  node.className = display ? "answer-math display" : "answer-math";
  try {
    katex.render(tex, node, { displayMode: display, output: "mathml", throwOnError: true,
      macros: { "\\label": "\\@secondoftwo{#1}{}" } });
  } catch {
    node.textContent = source;
  }
  return node;
}

/**
 * Render model text as Markdown using DOM nodes only, never HTML parsing.
 *
 * Supports headings, paragraphs, lists with any of these in their items, block
 * quotes, fenced code, rules, tables and display maths;
 * appendInlineMarkdown() shows what stands inside a line. Plain text simply
 * becomes paragraphs.
 *
 * @param host Element that receives the blocks.
 * @param text Model output without thinking text.
 * @param linkCitation Turns a "[1, 2]" marker into a node, or null to keep
 *   it as text; omit while streaming.
 * @param depth How many lists and quotes are around the text.
 */
function renderMarkdown(host, text, linkCitation = null, depth = 0) {
  const lines = String(text || "").replace(/\r\n?/g, "\n").split("\n");
  let index = 0;
  // Go on behind a block. Text in its last line is a paragraph of its own.
  const goOn = (end, behind) => {
    if (behind) lines[end] = behind;
    index = behind ? end : end + 1;
  };
  while (index < lines.length) {
    const line = lines[index];
    if (!line.trim()) { index += 1; continue; }
    if (MARKDOWN_FENCE.test(line)) {
      const end = markdownFenceEnd(lines, index);
      const pre = document.createElement("pre");
      if (/^\s*`+[ \t]*latex[ \t]*$/i.test(line)) {
        pre.className = "answer-latex-source";
      }
      const element = document.createElement("code");
      element.textContent = outdent(lines.slice(index + 1, end), indentation(line)).join("\n");
      pre.append(element);
      host.append(pre);
      goOn(end, lines[end]?.replace(MARKDOWN_FENCE_END, ""));
      continue;
    }
    if (MARKDOWN_MATH.test(line)) {
      const maths = displayMaths(lines, index);
      // Never closed (or still streaming): it is text, as below.
      if (maths) {
        host.append(mathNode(maths.tex.trim(), maths.source, true));
        goOn(maths.end, maths.behind);
        continue;
      }
    }
    if (isMarkdownTableStart(lines, index)) {
      // Alignment per column comes from the colons in the divider row.
      const align = markdownTableCells(lines[index + 1], Infinity).map((cell) => (
        cell.startsWith(":") && cell.endsWith(":") ? "center"
          : cell.endsWith(":") ? "right" : cell.startsWith(":") ? "left" : ""));
      index += 2;
      const table = document.createElement("table");
      const row = (source, tag) => {
        const cells = markdownTableCells(source, align.length);
        // Short rows get empty cells; the last cell takes what is too much.
        cells.push(cells.splice(align.length - 1).join(" | "));
        const element = document.createElement("tr");
        align.forEach((side, column) => {
          const cell = document.createElement(tag);
          if (side) cell.style.textAlign = side;
          appendInlineMarkdown(cell, cells[column] || "", linkCitation);
          element.append(cell);
        });
        return element;
      };
      const head = document.createElement("thead");
      head.append(row(line, "th"));
      const body = document.createElement("tbody");
      while (index < lines.length && lines[index].trim() && lines[index].includes("|")
        && !isMarkdownBlockStart(lines[index])) {
        body.append(row(lines[index++], "td"));
      }
      table.append(head, body);
      // A wide table scrolls sideways instead of widening the chat.
      const frame = document.createElement("div");
      frame.className = "answer-table";
      frame.append(table);
      host.append(frame);
      continue;
    }
    const heading = line.match(MARKDOWN_HEADING);
    if (heading) {
      // Chat answers sit inside a page, so # starts at a small heading.
      const element = document.createElement(`h${Math.min(6, heading[1].length + 2)}`);
      // "## Title ##" may end with its mark, but "## C#" is a title.
      appendInlineMarkdown(element, heading[2].trimEnd().replace(/(?<!\s)\s+#+$/, ""), linkCitation);
      host.append(element);
      index += 1;
      continue;
    }
    if (MARKDOWN_RULE.test(line)) {
      host.append(document.createElement("hr"));
      index += 1;
      continue;
    }
    if (depth < MARKDOWN_DEPTH && MARKDOWN_QUOTE.test(line)) {
      const quoted = [];
      while (index < lines.length && MARKDOWN_QUOTE.test(lines[index])) {
        quoted.push(lines[index++].replace(MARKDOWN_QUOTE, ""));
      }
      const quote = document.createElement("blockquote");
      renderMarkdown(quote, quoted.join("\n"), linkCitation, depth + 1);
      host.append(quote);
      continue;
    }
    if (depth < MARKDOWN_DEPTH && (MARKDOWN_NUMBER.test(line) || MARKDOWN_BULLET.test(line))) {
      index = appendMarkdownList(host, lines, index, linkCitation, depth + 1);
      continue;
    }
    const end = markdownTextEnd(lines, index);
    const element = document.createElement("p");
    appendInlineMarkdown(element, lines.slice(index, end).join("\n"), linkCitation);
    host.append(element);
    index = end;
  }
}

// What stands inside a line, each with its pattern. Where several fit, the
// first one counts. isCode(), isMaths() and markdownMark() look at it again.
const MARKDOWN_INLINE = {
  // `x`, or with more backticks around code that has some itself.
  code: /(?<![\\`])(?<ticks>`+)(?!`)(?<inside>[^]+?)(?<!`)\k<ticks>(?!`)/,
  // $x$, $$x$$, \(x\) and \[x\], but \[1\] is a citation.
  maths: /(?<![\\$])(?:\$\$(?:[^$\\]|\\[^])+\$\$|\$(?:[^$\n\\]|\\[^()[\]\n])+\$)(?!\$)|\\\((?:(?!\\[()])[^])+\\\)|\\\[(?![\d\s,]+\\\])(?:(?!\\[[\]])[^])+\\\]/,
  // [text](https://…), also with a title, or for an image, which is not loaded.
  link: /!?\[(?:[^[\]]|\[[^[\]]*\])+\]\(https:\/\/(?:[^\s()]|\([^\s()]*\))+(?:\s+(?:"[^"]*"|'[^']*'))?\s*\)/,
  // Citations such as [1] or [2, 3].
  citation: /\[\d+(?:\s*,\s*\d+)*\]/,
  // The only HTML that is read: a break of the line, lowered and raised text.
  lineBreak: /(?<!\\)<[bB][rR][ \t]*\/?>/,
  script: /<sub>[^<\n]+<\/sub>|<sup>[^<\n]+<\/sup>/,
  // These stay as they are: an address, names of code such as __init__ and
  // _a_b_, and a mark behind a backslash.
  plain: /https?:\/\/[^\s<>*`[\]]+|__(?:[a-z]\w*|[A-Z][A-Z\d_]*)__|(?<!\w)_[A-Za-z\d]+_\w*_|(?<!\\)\\[*_~]/,
  // Marks of bold, italic and struck text.
  mark: /\*+|_+|(?<!~)~~(?!~)/,
};
const MARKDOWN_INLINE_PARTS = new RegExp(Object.entries(MARKDOWN_INLINE)
  .map(([name, pattern]) => `(?<${name}>${pattern.source})`).join("|"), "g");

/**
 * Tell code from backticks that mean something else.
 *
 * In LaTeX, ``x'' are quotation marks. Code between two backticks has a space
 * at its ends only to keep them apart from its own. And a backtick behind a
 * word, with a space or a full stop behind it, is an end: that of code whose
 * beginning is cut off.
 *
 * @param inside What stands between the backticks.
 * @param ticks The backticks before it.
 * @param before Sign before them, if any.
 * @returns Whether it is code.
 */
function isCode(inside, ticks, before = "") {
  if (ticks === "``") return !inside.includes("''") && (inside === inside.trim() || inside.includes("`"));
  return !(/[\p{Ll}\p{Lu}\p{N})\]}]/u.test(before) && /^[\s,.;:!?)]/.test(inside));
}

// Two words side by side. Maths would lose the space between them, so it has
// them only in braces, as in \text{dry flour}.
const MATHS_WORDS = /(?<![\\\p{L}])\p{L}{2,}[,;:]?\s+\p{L}{2,}(?![^{}]{0,99}\})/u;

/**
 * Tell maths from prices and other text with dollar signs.
 *
 * @param inside What stands between the marks.
 * @param sign The mark before it: $, $$, \( or \[.
 * @param before Text before the marks.
 * @param after Text behind them.
 * @returns Whether it is maths.
 */
function isMaths(inside, sign, before, after) {
  if (!inside.trim() || MATHS_WORDS.test(inside)) return false;
  // A command is maths whatever stands beside it: 128$\times$128, 20 $ \pm $ 5.
  if (sign !== "$" || /\\[a-z]/i.test(inside)) return true;
  const spaced = /^\s/.test(inside);
  // In ${A}/${B} and $_A/$_B, the second sign begins a name.
  if (spaced !== /\s$/.test(inside) || /^(?:\{|_[a-z])/i.test(after)) return false;
  // A number with a word is a price: "$ 40 covers $ x $ days". What begins with
  // ")", "/" or a quotation mark stands between two other signs: "price
  // ($)/cost ($)", or '$' and '$'.
  if (/^\s*(?:[\d.,]+\s+\p{L}{3,}|[)/'\p{Pi}\p{Pf}])|"/u.test(inside)) return false;
  // A raised or lowered sign is maths whatever stands beside it, too: CO$_2$.
  if (/^\s*[_^]/.test(inside)) return true;
  if (/[a-z\d]/i.test(before.at(-1) ?? "")) return false;
  // "$ 5 and $ 10" are prices, and so are "5 $ and 10 $".
  if (spaced) return !/^[a-z]/i.test(after) && !/\d/.test([before.trimEnd().at(-1), after.trimStart()[0]].join());
  // The $n$th loaf, but not $5 and $10, nor $A$1.
  return !(/^[a-z]$/i.test(inside) ? /^\d/ : /^[a-z\d]/i).test(after);
}

/**
 * Read stars, underscores or tildes: can marked text begin or end here?
 *
 * It begins and ends with something visible. Other signs are no marks: in
 * a*b, (a+b)*(c-d), 2**3, file_name, ∑_{i}, *.py, or a comment of C.
 *
 * @param marks One or more of the same sign.
 * @param before Text before them, of up to five signs.
 * @param after Text behind them.
 * @returns The sign, how many as length, and whether they open and close.
 */
function markdownMark(marks, before, after) {
  const sign = marks[0], beside = before.slice(-1) + after.slice(0, 1);
  let opens = /^[^\s)\]}]/.test(after), closes = /[^\s([{]$/.test(before);
  // The sign itself is meant in "*", a/**/b and -*-.
  if (/""|''|“”|‘’|„“|””|«»|\/\/|--/.test(beside)) opens = closes = false;
  else if (sign === "_") {
    opens &&= !/[\p{L}\p{N}]$/u.test(before);
    closes &&= !/^[\p{L}\p{N}{]/u.test(after);
  } else if (marks === "*") {
    // Letters with capitals: in Chinese, no space stands before a mark. A slash
    // is no path in *m*/*z* and and/*or*. The *n*th has a single letter.
    opens &&= !/(?:[\p{Ll}\p{Lu}\p{N}.^)\]}]'?|(?<![^\s*/]\**)\/)$/u.test(before) && !/^(?:[/,]|\.[\w*])/.test(after);
    closes &&= !/\/$/.test(before) && (!/^[\p{Ll}\p{Lu}\d]/u.test(after)
      || /(?:\p{Lo}|(?<![\p{L}\p{N}])\*\p{L})$/u.test(before));
  } else opens &&= !/^[\p{Ll}\p{Lu}\d)\]}]\d$/u.test(beside);
  return { sign, length: marks.length, opens, closes };
}

/**
 * Put what stands between two marks into bold, italic or struck text.
 *
 * @param parts Texts, elements and marks of a line in their order.
 * @returns Texts and elements. A mark without a partner is text.
 */
function pairMarkdownMarks(parts) {
  // Each mark that is still open, with what follows it. The first entry has
  // no mark: it is the line.
  const open = [{ parts: [] }];
  const add = (...added) => open.at(-1).parts.push(...added);
  const written = (mark) => mark.sign.repeat(mark.length);
  const giveUp = (from) => open.splice(from).forEach((lost) => add(written(lost.mark), ...lost.parts));
  for (const part of parts) {
    if (!part.sign) { add(part); continue; }
    for (let at = open.length - 1; at > 0 && part.closes && part.length; at -= 1) {
      const { mark } = open[at];
      // A single mark and a double one are no pair.
      if (mark.sign !== part.sign || mark.length + part.length === 3) continue;
      giveUp(at + 1);
      const width = Math.min(mark.length, part.length, 2);
      const element = document.createElement(part.sign === "~" ? "del" : width === 2 ? "strong" : "em");
      element.append(...open[at].parts);
      mark.length -= width;
      part.length -= width;
      open[at].parts = [];
      if (!mark.length) open.pop();
      add(element);
      // What is left of the mark can have another partner.
      if (mark.length) at += 1;
    }
    if (part.opens && part.length) open.push({ mark: part, parts: [] });
    else add(written(part));
  }
  giveUp(1);
  return open[0].parts;
}

/**
 * Show what stands inside a line, and optionally link evidence citations.
 *
 * @param element DOM element receiving the parsed content.
 * @param text Inline Markdown text to render.
 * @param linkCitation Callback constructing a citation link when valid.
 */
function appendInlineMarkdown(element, text, linkCitation) {
  const parts = [];
  const pattern = new RegExp(MARKDOWN_INLINE_PARTS);
  let last = 0;
  for (let match = pattern.exec(text); match; match = pattern.exec(text)) {
    const [source] = match;
    const { code, ticks, inside, maths, link, citation, lineBreak, script, mark } = match.groups;
    const after = text.slice(pattern.lastIndex);
    let before = text.slice(last, match.index);
    // "\*" means a star. "\_" stays as it is, because LaTeX needs it.
    let part = source === "\\*" ? "*" : source;
    if (code) {
      if (!isCode(inside, ticks, text[match.index - 1])) {
        pattern.lastIndex = match.index + 1;
        continue;
      }
      part = document.createElement("code");
      part.textContent = inside.replace(/^\s(.+)\s$/, "$1");
    } else if (maths) {
      const sign = /^\$(?!\$)/.test(maths) ? "$" : maths.slice(0, 2);
      const tex = maths.slice(sign.length, -sign.length);
      if (!isMaths(tex, sign, text.slice(0, match.index), after)) {
        pattern.lastIndex = match.index + 1;
        continue;
      }
      part = mathNode(tex.trim(), maths, false);
      // No line ends between a formula and a letter beside it, as in 5 $\mu$m,
      // the $n$th and CO$_2$. The other letters hold on to this one.
      const [front] = before.match(/[\p{L}\p{N}-]?$/u), [behind] = after.match(/^[\p{L}\p{N}-]?/u);
      part.prepend(front);
      part.append(behind);
      before = before.slice(0, before.length - front.length);
      pattern.lastIndex += behind.length;
    } else if (link) {
      const [, label, address] = link.match(/^!?\[(.+)\]\((https:\/\/\S+?)(?:\s.*)?\)$/s);
      let url = null;
      try { url = new URL(address); }
      catch (_) { /* Invalid external links stay plain text. */ }
      if (url && url.protocol === "https:" && url.hostname &&
          !url.username && !url.password) {
        // No href: WebEngine cannot speculatively fetch a link it only
        // displays. A deliberate click delegates opening to the browser.
        // A button would be a box, in which no line of the text can end.
        part = document.createElement("a");
        part.setAttribute("role", "link");
        part.tabIndex = 0;
        part.className = "external-link";
        // An image in the name of a link, such as a badge, is its text.
        appendInlineMarkdown(part, label.replace(/!\[([^[\]]*)\]\([^()]*\)/g, "$1"), null);
        part.title = url.href;
        const open = (event) => {
          // Another key, or a click that selects the name to copy it.
          if (event.key ? event.key !== "Enter" : window.getSelection()?.isCollapsed === false) return;
          event.preventDefault();
          event.stopPropagation();
          bridge?.openExternalLink(url.href);
        };
        part.addEventListener("click", open);
        part.addEventListener("keydown", open);
      }
    } else if (citation) {
      part = linkCitation?.(citation) ?? citation;
      // A linked citation sits right after its claim.
      if (part !== citation) before = before.replace(/[ \t]+$/, "");
    } else if (lineBreak) {
      // Recognize only the attribute-free break tag, never arbitrary HTML.
      part = document.createElement("br");
    } else if (script) {
      part = document.createElement(script.slice(1, 4));
      appendInlineMarkdown(part, script.slice(5, -6), linkCitation);
    } else if (mark) {
      part = markdownMark(mark, text.slice(Math.max(0, match.index - 5), match.index), after);
    }
    parts.push(before, part);
    last = pattern.lastIndex;
  }
  parts.push(text.slice(last));
  for (const part of pairMarkdownMarks(parts)) element.append(part);
}

const MESSAGE_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

/**
 * Format a turn's saved time for the actions under its messages.
 *
 * @param timestamp ISO 8601 time the turn was saved.
 * @param now Current time, so today's messages show only the time.
 * @returns "14:05" today, "28 Oct 14:05" this year, "28 Oct 2025 14:05"
 *   before, or "" if the time is missing or invalid.
 */
function messageTime(timestamp, now = new Date()) {
  const date = new Date(timestamp || "");
  if (!timestamp || Number.isNaN(date.getTime())) return "";
  const time = `${String(date.getHours()).padStart(2, "0")}:${String(date.getMinutes()).padStart(2, "0")}`;
  return date.toDateString() === now.toDateString() ? time : `${messageDay(timestamp, now)} ${time}`;
}

/**
 * Format the day of a saved time.
 *
 * @param timestamp ISO 8601 time.
 * @param now Current time.
 * @returns "28 Oct" this year, "28 Oct 2025" before, or "" if the time is
 *   missing or invalid.
 */
function messageDay(timestamp, now = new Date()) {
  const date = new Date(timestamp || "");
  if (!timestamp || Number.isNaN(date.getTime())) return "";
  const day = `${date.getDate()} ${MESSAGE_MONTHS[date.getMonth()]}`;
  return date.getFullYear() === now.getFullYear() ? day : `${day} ${date.getFullYear()}`;
}

/**
 * Return an answer as the user sees it, for copying: no thinking, and
 * citations with their shown numbers.
 *
 * @param turn Saved answer and its evidence.
 * @returns Answer Markdown with linked markers such as "[143, 7]" shown as
 *   "[1, 2]".
 */
function answerCopyText(turn) {
  const { labels } = labelsForTurn(turn);
  return splitThinking(turn.answer).answer.trim().replace(/\[(\d+(?:\s*,\s*\d+)*)\]/g, (marker, inner) => {
    const numbers = inner.split(",").map((value) => Number(value.trim()));
    if (!numbers.every((number) => labels.has(number))) return marker;
    return `[${numbers.map((number) => labels.get(number)).join(", ")}]`;
  });
}

/**
 * Put text on the clipboard. In the app Qt copies it, since the page may
 * not; in a plain browser use the clipboard API, falling back to a hidden
 * text box.
 *
 * @param text Text to copy.
 */
async function copyToClipboard(text) {
  if (bridge) {
    bridge.copyText(text);
    return;
  }
  try {
    await navigator.clipboard.writeText(text);
    return;
  } catch {
    // Fall back below.
  }
  const box = document.createElement("textarea");
  box.value = text;
  box.setAttribute("readonly", "");
  box.style.position = "fixed";
  box.style.opacity = "0";
  document.body.append(box);
  box.select();
  document.execCommand("copy");
  box.remove();
}

/**
 * Build the row shown under a message on hover or focus: Copy, Branch from
 * here, and the message's time.
 *
 * @param text Text the Copy button puts on the clipboard.
 * @param timestamp The turn's saved time, or "" while it is not saved.
 * @param label What is copied, for the button's accessible name.
 * @param onBranch Starts a branch from this message.
 * @returns New element placed right after the message.
 */
function messageActions(text, timestamp, label, onBranch) {
  const row = document.createElement("div");
  row.className = "message-actions";
  const copy = document.createElement("button");
  copy.type = "button";
  copy.className = "message-action";
  copy.title = "Copy";
  copy.setAttribute("aria-label", `Copy ${label}`);
  copy.innerHTML = '<svg aria-hidden="true" viewBox="0 0 24 24"><rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V6a2 2 0 0 1 2-2h8"/></svg>';
  copy.addEventListener("click", async (event) => {
    event.stopPropagation();
    await copyToClipboard(text);
    copy.title = "Copied";
    copy.classList.add("copied");
    setTimeout(() => {
      copy.title = "Copy";
      copy.classList.remove("copied");
    }, 1500);
  });
  const branch = document.createElement("button");
  branch.type = "button";
  branch.className = "message-action message-branch";
  branch.title = "Branch from here";
  branch.setAttribute("aria-label", `Branch from this ${label}`);
  branch.disabled = busy;
  branch.innerHTML = '<svg aria-hidden="true" viewBox="0 0 24 24"><path d="M3 12h5c3.5 0 4.5-6 8-6h4M17 3l3 3-3 3M8 12c3.5 0 4.5 6 8 6h4M17 15l3 3-3 3"/></svg>';
  branch.addEventListener("click", (event) => {
    event.stopPropagation();
    onBranch();
  });
  row.append(copy, branch);
  const shown = messageTime(timestamp);
  if (shown) {
    const time = document.createElement("time");
    time.dateTime = timestamp;
    time.title = new Date(timestamp).toLocaleString();
    time.textContent = shown;
    row.append(time);
  }
  return row;
}

/**
 * Return user feedback for a saved message, or its neutral default.
 * @param turnUuid UUID of the committed conversation turn.
 * @param role Message role: user or assistant.
 * @returns Save state and reaction.
 */
function messageFeedback(turnUuid, role) {
  return feedbackData.entries?.[turnUuid]?.[role]
    || { saved: false, reaction: "neutral" };
}

/**
 * Determine whether an intent forbids indexing regardless of feedback.
 * @param intentId Saved intent identifier.
 * @returns True if project-owned intent policy is never.
 */
function memoryIntentNever(intentId) {
  const record = projectBehaviorData?.intents?.find((item) =>
    item.id === intentId);
  return record?.memory?.values?.indexing === "never";
}

/**
 * Repaint button state after feedback, policy, or busy-state changes.
 */
function refreshFeedbackControls() {
  for (const button of conversation.querySelectorAll(".message-feedback")) {
    const { turnUuid, feedbackRole: role, feedbackAction: action } = button.dataset;
    const state = messageFeedback(turnUuid, role);
    const active = state.reaction === action;
    const loaded = feedbackData.project === openProjectPath
      && Boolean(feedbackData.revision);
    button.disabled = !ready || busy || !loaded || Boolean(feedbackSave.pending)
      || !turnUuid || !button.closest(".turn")?.dataset.conversationId;
    button.classList.toggle("feedback-active", active);
    button.classList.toggle("feedback-disliked", active && action === "disliked");
    button.setAttribute("aria-pressed", String(active));
    const forbidden = memoryIntentNever(button.closest(".turn")?.dataset.intentId);
    button.title = forbidden && action !== "disliked"
      ? "This intent cannot be indexed, even when liked."
      : action === "liked" ? "Like this message"
        : role === "assistant"
          ? "Dislike this answer (exclude from memory and, when enabled, context)"
          : "Dislike this question (exclude from memory indexing)";
  }
  globalThis.kilinRemembered?.refresh();
  for (const row of conversation.querySelectorAll(".message-actions")) {
    row.classList.toggle("feedback-selected", Boolean(row.querySelector(
      ".message-action.feedback-active")));
  }
}

/**
 * Load the active project's feedback and last memory-index status.
 */
function requestMemoryState() {
  if (!bridge || !ready || !openProjectPath) return;
  bridge.requestConversationFeedback(openProjectPath);
  bridge.requestMemoryStatus(openProjectPath);
}

/**
 * Accept a feedback snapshot only if it belongs to the current project.
 * @param data Response from the core.
 */
function receiveFeedback(data) {
  if (data.project !== openProjectPath) return;
  if (data.error) {
    feedbackData = { project: "", revision: "", entries: {} };
    refreshFeedbackControls();
    error.textContent = `Could not read conversation feedback: ${data.error}`;
    error.classList.remove("hidden");
    return;
  }
  if (feedbackSave.pending) return;
  feedbackData = {
    project: data.project, revision: data.revision, entries: data.entries,
  };
  refreshFeedbackControls();
}

/**
 * Match a feedback save response and restore controls on failure.
 * @param data Correlated save result.
 */
function receiveFeedbackSave(data) {
  const pending = feedbackSave.pending;
  if (!pending || pending.project !== data.project
      || pending.requestId !== data.request_id
      || pending.turnUuid !== data.turn_uuid
      || pending.role !== data.role) return;
  feedbackSave.pending = null;
  const row = [...conversation.querySelectorAll(".message-actions")].find(
    (item) => [...item.querySelectorAll(".message-feedback")].some(
      (button) => button.dataset.turnUuid === data.turn_uuid
        && button.dataset.feedbackRole === data.role));
  const status = row?.querySelector(".message-feedback-status");
  if (data.error) {
    if (status) status.textContent = data.error;
    bridge.requestConversationFeedback(openProjectPath);
  } else {
    feedbackData = {
      project: data.project, revision: data.revision, entries: data.entries,
    };
    if (status) status.textContent = "Saved.";
    // A disliked answer leaves the outline.
    globalThis.kilinOutlinePanel?.request();
  }
  refreshFeedbackControls();
}

/**
 * Describe the last built index without treating cached counts as current.
 * @param data Read-only index status from the core.
 */
function receiveMemoryStatus(data) {
  if (data.project !== openProjectPath) return;
  memoryIndexState = data;
  const status = byId("memory-index-status");
  if (data.error) {
    status.textContent = data.error;
    status.classList.add("tool-error");
  } else if (!data.enabled) {
    status.textContent = "Conversation memory is disabled. Feedback remains saved.";
    status.classList.remove("tool-error");
  } else if (!data.indexed) {
    status.textContent = "No memory index yet. It updates when needed, or use Update.";
    status.classList.remove("tool-error");
  } else {
    status.textContent = `Last index: ${data.records} messages `
      + `(${data.questions} questions, ${data.answers} answers), `
      + `${data.vectors} unique embeddings.`
      + (data.feedback_stale ? " Feedback changed; update pending." : "");
    status.classList.remove("tool-error");
  }
  showMemoryPolicy();
}

/**
 * Request an explicit memory update without reindexing scientific sources.
 */
function syncMemoryIndex() {
  if (!bridge || busy || !ready || memorySyncPending
      || projectBehaviorData?.project !== openProjectPath
      || !projectBehaviorData.memory.values.enabled) return;
  memorySyncPending = true;
  setBusy(true, "Updating conversation memory…");
  byId("memory-index-status").textContent =
    "Updating project memory; embedding new messages if needed…";
  bridge.syncConversationMemory(openProjectPath);
}

/**
 * Load an authoritative, paged list of saved messages from the core.
 * @param offset Starting offset, default zero.
 */
function requestMemoryMessages(offset = 0) {
  if (!bridge || !ready || !openProjectPath) return;
  memoryMessagesRequestedOffset = offset;
  if (memoryMessagePage?.project !== openProjectPath) {
    memoryMessagePage = null;
    renderMemoryMessages();
  }
  byId("memory-messages-status").textContent = "Loading saved messages…";
  bridge.requestMemoryMessages(openProjectPath, offset);
}

/**
 * Render text-only, project-scoped memory rows without interpreting HTML.
 */
function renderMemoryMessages() {
  const list = byId("memory-messages-list");
  list.replaceChildren();
  const page = memoryMessagePage?.project === openProjectPath
    ? memoryMessagePage : null;
  const status = byId("memory-messages-status");
  const previous = byId("memory-previous");
  const next = byId("memory-next");
  const items = Array.isArray(page?.messages) ? page.messages : [];
  previous.disabled = !page || !items.length || busy
    || memoryExcludeSave.pending || page.offset === 0;
  next.disabled = !page || !items.length || busy
    || memoryExcludeSave.pending
    || page.offset + items.length >= page.total;
  if (!page) {
    status.textContent = "Open a project to inspect saved messages.";
    return;
  }
  if (page.error) {
    status.textContent = page.error;
    status.classList.add("tool-error");
    return;
  }
  status.classList.remove("tool-error");
  if (!page.total) {
    status.textContent = "No saved messages in active conversations.";
    return;
  }
  const end = page.offset + items.length;
  status.textContent = `Showing ${page.offset + 1}–${end} of ${page.total}`;
  for (const item of items) {
    const row = document.createElement("div");
    row.className = "memory-manage-row";
    const details = document.createElement("div");
    details.className = "memory-manage-details";
    const title = document.createElement("span");
    title.className = "memory-manage-title";
    const role = item.role === "user" ? "Question" : "Answer";
    title.textContent = `${item.conversation_name} · Turn `
      + `${item.turn_number} — ${role}`;
    title.title = title.textContent;
    const preview = document.createElement("span");
    preview.className = "memory-manage-preview";
    preview.textContent = item.preview;
    const state = document.createElement("span");
    state.className = "memory-manage-state";
    state.textContent = {
      eligible: "Eligible", excluded: "Excluded",
      disliked: "Disliked", policy: "Not indexed by policy",
    }[item.status] || "Not indexed";
    details.append(title, preview, state);
    const action = document.createElement("button");
    action.type = "button";
    action.className = "secondary memory-manage-action";
    action.textContent = item.excluded ? "Restore" : "Exclude";
    action.title = item.excluded
      ? "Allow this message under current project and intent policies"
      : "Exclude this message from future memory retrieval";
    action.disabled = busy || Boolean(memoryExcludeSave.pending);
    action.addEventListener("click", () => setMemoryExclusion(item));
    row.append(details, action);
    list.append(row);
  }
}

/**
 * Accept only the requested project and page, discarding stale responses.
 * @param data Core inventory response.
 */
function receiveMemoryMessages(data) {
  if (data.project !== openProjectPath
      || data.offset !== memoryMessagesRequestedOffset) return;
  memoryMessagePage = data;
  renderMemoryMessages();
}

/**
 * Request a revision-checked explicit exclusion without changing ratings.
 * @param item Saved message from the authoritative inventory.
 */
function setMemoryExclusion(item) {
  const page = memoryMessagePage;
  if (!bridge || busy || !ready || memoryExcludeSave.pending
      || page?.project !== openProjectPath || !page.revision) return;
  const requestId = ++memoryExcludeSave.nextId;
  memoryExcludeSave.pending = {
    requestId, project: openProjectPath,
    turnUuid: item.turn_uuid, role: item.role,
  };
  renderMemoryMessages();
  byId("memory-messages-status").textContent = "Saving exclusion…";
  bridge.setMemoryExclusion(JSON.stringify({
    project: openProjectPath, conversation_id: item.conversation_id,
    turn_uuid: item.turn_uuid, role: item.role,
    excluded: !item.excluded, revision: page.revision,
    request_id: requestId,
  }));
}

/**
 * Match an exclusion acknowledgement before refreshing saved memory state.
 * @param data Correlated backend result.
 */
function receiveMemoryExclusion(data) {
  const pending = memoryExcludeSave.pending;
  if (!pending || data.project !== pending.project
      || data.request_id !== pending.requestId
      || data.turn_uuid !== pending.turnUuid
      || data.role !== pending.role) return;
  memoryExcludeSave.pending = null;
  if (data.error) {
    error.textContent = `Could not change memory exclusion: ${data.error}`;
    error.classList.remove("hidden");
    memoryMessagePage = null;
    bridge.requestConversationFeedback(openProjectPath);
  } else {
    feedbackData = {
      project: data.project, revision: data.revision,
      entries: data.entries,
    };
    refreshFeedbackControls();
    globalThis.kilinOutlinePanel?.request();
  }
  requestMemoryMessages(memoryMessagesRequestedOffset);
}

/**
 * Persist a single button action only for the matching project and turn.
 * @param button Feedback button associated with a completed turn.
 */
function setMessageFeedback(button) {
  if (!bridge || busy || feedbackSave.pending || !ready
      || feedbackData.project !== openProjectPath) return;
  const { turnUuid, feedbackRole: role, feedbackAction: action } = button.dataset;
  const conversationId = button.closest(".turn")?.dataset.conversationId;
  if (!turnUuid || !conversationId || !feedbackData.revision) return;
  // An earlier version could save a message; this stays as it is.
  const next = { ...messageFeedback(turnUuid, role) };
  next.reaction = next.reaction === action ? "neutral" : action;
  const requestId = ++feedbackSave.nextId;
  feedbackSave.pending = {
    requestId, project: openProjectPath, turnUuid, role,
  };
  const status = button.closest(".message-actions")?.querySelector(
    ".message-feedback-status");
  if (status) status.textContent = "Saving…";
  refreshFeedbackControls();
  bridge.saveMessageFeedback(JSON.stringify({
    project: openProjectPath, conversation_id: conversationId,
    turn_uuid: turnUuid, role, saved: next.saved, reaction: next.reaction,
    revision: feedbackData.revision, request_id: requestId,
  }));
}

/**
 * Attach Remember this, Like, and Dislike to one committed message.
 * @param row Existing Copy and Branch action row.
 * @param turn Saved turn including a durable UUID.
 * @param role User question or assistant answer.
 */
function appendFeedbackActions(row, turn, role) {
  if (!/^[0-9a-f]{32}$/.test(turn.conversation_turn_uuid || "")) return;
  row.append(...[globalThis.kilinRemembered?.icon(turn, role)].filter(Boolean));
  for (const [action, label, icon] of [
    ["liked", "Like", '<path d="M7 10v11H4V10h3zm3 11h8l3-10-2-2h-5l1-6-2-1-5 9v10z"/>'],
    ["disliked", "Dislike", '<path d="M7 14V3H4v11h3zm3-11h8l3 10-2 2h-5l1 6-2 1-5-9V3z"/>'],
  ]) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "message-action message-feedback";
    button.dataset.turnUuid = turn.conversation_turn_uuid;
    button.dataset.feedbackRole = role;
    button.dataset.feedbackAction = action;
    button.setAttribute("aria-label", `${label} ${role === "user" ? "question" : "answer"}`);
    button.innerHTML = `<svg aria-hidden="true" viewBox="0 0 24 24">${icon}</svg>`;
    button.addEventListener("click", (event) => {
      event.stopPropagation();
      setMessageFeedback(button);
    });
    row.append(button);
  }
  const status = document.createElement("span");
  status.className = "message-feedback-status";
  status.setAttribute("role", "status");
  row.append(status);
  refreshFeedbackControls();
}

/**
 * Add Copy, Branch from here, and time rows under a turn's question and
 * answer.
 *
 * @param item Conversation article holding the two messages.
 * @param turn Saved question and answer.
 */
function addMessageActions(item, turn) {
  // Not the answers of earlier ones that are folded in between.
  const question = item.querySelector(":scope > .user-message");
  const answer = item.querySelector(":scope > .answer-message");
  const asked = splitAttached(turn.question).question;
  if (question) {
    const row = messageActions(asked, turn.timestamp, "question", () => branchFromMessage(item, false, asked));
    row.classList.add("user-actions");
    appendFeedbackActions(row, turn, "user");
    question.after(row);
  }
  if (answer) {
    const row = messageActions(answerCopyText(turn), turn.timestamp, "answer",
      () => branchFromMessage(item, true, ""));
    appendFeedbackActions(row, turn, "assistant");
    appendMemoryProvenance(row, turn);
    answer.after(row);
  }
}

/**
 * Open an empty chat: the one on screen when it has no turns yet, otherwise
 * one the engine reuses or creates, so unused empty chats do not pile up.
 *
 * @param draft Question to put in the message box, or "".
 */
function openEmptyChat(draft) {
  if (busy) return;
  if (!conversation.querySelector(".turn")) {
    globalThis.kilinOverviewPage?.hide();
    byId("question").focus();
    return;
  }
  branchDraft = draft;
  setBusy(true, "Starting a new conversation…");
  bridge.newConversation();
}

/**
 * Branch the conversation at one message. From an answer, the branch keeps
 * every turn up to it; from a question, the turns before it, with the
 * question put back in the message box to edit and send again.
 *
 * @param item Conversation article holding the message.
 * @param withAnswer Whether the branch keeps this turn's answer.
 * @param draft Question to put back in the message box, or "".
 */
function branchFromMessage(item, withAnswer, draft) {
  // A chat being read is not the one the engine has open.
  if (busy || reading) return;
  const shown = shownTurns.get(item);
  // A stopped answer on screen was never saved.
  if (!shown) return;
  // A branch from the question leaves out every answer that it has had.
  const kept = withAnswer ? shown.index + 1 : shown.index - shown.earlier.length;
  if (kept === 0) {
    // Nothing to keep before the first question: an empty chat will do.
    openEmptyChat(draft);
    return;
  }
  branchDraft = draft;
  setBusy(true, "Branching this conversation…");
  bridge.branchConversation(kept);
}

/**
 * Count the saved turns on screen, with the replaced ones. The next turn is
 * saved at this position.
 *
 * @returns Number of saved turns.
 */
function savedTurnCount() {
  return conversation.querySelectorAll(
    ".turn:not(.pending):not(.stopped), .earlier-answer").length;
}

/**
 * Find the last answer that is saved and in use.
 *
 * @returns Its conversation article, or undefined in an empty chat.
 */
function lastSavedTurn() {
  return [...conversation.querySelectorAll(
    ".turn:not(.pending):not(.stopped)")].at(-1);
}

/**
 * List a turn and the answers it replaced, for the turn that replaces it.
 *
 * @param item Conversation article of a saved turn.
 * @returns Turns with their saved positions, oldest first.
 */
function turnWithEarlier(item) {
  const { turn, index, earlier } = shownTurns.get(item);
  return [...earlier, { turn, index }];
}

/**
 * Show an answer that was replaced by a newer one as one folded line.
 *
 * It can be opened, copied and branched from. It has no Remember this, Like
 * or Dislike, because no later answer uses it.
 *
 * @param turn Saved turn that was replaced.
 * @param index Its position in the saved chat.
 * @returns New element for the article of the answer in use.
 */
function earlierAnswer(turn, index) {
  const item = document.createElement("details");
  item.className = "earlier-answer";
  item.dataset.turnIndex = String(index);
  item.dataset.conversationId = reading?.id || activeConversationId;
  shownTurns.set(item, { turn, index, earlier: [] });
  const line = document.createElement("summary");
  line.textContent = ["Earlier answer", messageTime(turn.timestamp)].filter(Boolean).join(" · ");
  line.title = "Replaced by a newer answer. Later answers do not use it.";
  const answer = document.createElement("div");
  answer.className = "answer-message";
  bindAnswerSelection(answer, item, turn);
  renderAnswer(answer, turn, item);
  const row = messageActions(answerCopyText(turn), turn.timestamp, "earlier answer",
    () => branchFromMessage(item, true, ""));
  appendMemoryProvenance(row, turn);
  item.append(...[line, renderTimeline(turn.timeline || null, turn), answer, row].filter(Boolean));
  return item;
}

/**
 * Put the answer that was to be replaced back in place of a pending one.
 *
 * @param pending The pending turn that was stopped or failed.
 */
function restoreReplacedTurn(pending) {
  const swap = (node) => (node === pending.item ? pending.replaced : node);
  if (reading?.live) reading.live = reading.live.map(swap);
  else pending.item.replaceWith(pending.replaced);
}

/**
 * Put Regenerate under the last answer only, and show whether it can be
 * used now. The core decides; the page shows its answer. While another
 * answer is generated there is none.
 */
function refreshRegenerate() {
  const last = reading || pendingTurn ? null : lastSavedTurn();
  for (const button of conversation.querySelectorAll(".message-regenerate")) {
    if (!last?.contains(button)) button.remove();
  }
  if (!last) return;
  let button = last.querySelector(".message-regenerate");
  if (!button) {
    button = document.createElement("button");
    button.type = "button";
    button.className = "message-action message-regenerate";
    button.setAttribute("aria-label", "Regenerate this answer");
    button.innerHTML = '<svg aria-hidden="true" viewBox="0 0 24 24"><path d="M20 11a8 8 0 0 0-14.3-4.3L3 9.5M3 4v5.5h5.5M4 13a8 8 0 0 0 14.3 4.3l2.7-2.8M21 20v-5.5h-5.5"/></svg>';
    button.addEventListener("click", (event) => {
      event.stopPropagation();
      regenerateAnswer(last);
    });
    [...last.children].find((row) => row.matches(".message-actions:not(.user-actions)"))
      .querySelector(".message-branch").after(button);
  }
  const known = regeneration.turnUuid === shownTurns.get(last).turn.conversation_turn_uuid;
  const usable = known && !regeneration.reason && ready && !busy;
  // Unlike a disabled button, this one can still be focused and explained.
  button.setAttribute("aria-disabled", String(!usable));
  button.title = usable
    ? `Regenerate with the current settings: ${byId("effort-button").textContent}`
    : known && regeneration.reason === "same_answer"
      ? shownTurns.get(last).turn.parameters?.about_chat
        ? "The answer would be the same: it comes from the chat itself."
        : shownTurns.get(last).turn.parameters?.intent === "remembering"
          ? "The answer would be the same: it confirms your own words."
          : "The answer would be the same. Change a setting below to get another one."
      : "Regenerate";
}

/**
 * Ask the core whether the last answer can be regenerated with the settings
 * of the question box. Several changes in a row are asked about once.
 */
function requestRegeneration() {
  clearTimeout(regeneration.timer);
  refreshRegenerate();
  if (!bridge || !ready || busy || reading || !lastSavedTurn()) return;
  regeneration.timer = setTimeout(() => {
    if (!ready || busy) return;
    bridge.requestRegeneration(JSON.stringify({
      project: openProjectPath, conversation_id: activeConversationId,
      effort: { model: selectedModelLevel, search_depth: selectedDepthStep },
      request_id: ++regeneration.requestId,
    }));
  }, 100);
}

/**
 * Accept the core's answer to the latest request for the open chat.
 *
 * @param data The ``regeneration`` event.
 */
function receiveRegeneration(data) {
  if (data.request_id !== regeneration.requestId || data.project !== openProjectPath
      || data.conversation_id !== activeConversationId) return;
  regeneration.turnUuid = data.turn_uuid || "";
  regeneration.reason = data.reason ?? null;
  refreshRegenerate();
}

/**
 * Answer the last question again, with the settings of the question box, and
 * fold the answer that it replaces.
 *
 * @param item Conversation article of the last answer.
 */
function regenerateAnswer(item) {
  const { turn } = shownTurns.get(item);
  const button = item.querySelector(".message-regenerate");
  if (!bridge || button.getAttribute("aria-disabled") === "true") return;
  const chosen = questionSettings();
  if (!chosen) return;
  unansweredQuestion = "";
  unansweredSeed = chosen.seed;
  answeringConversationId = activeConversationId;
  // What an earlier attempt wrote before its Stop goes with the next one.
  for (const left of conversation.querySelectorAll(".turn.stopped")) {
    if (!left.querySelector(".user-message")) left.remove();
  }
  addPendingTurn(turn.question, item);
  setQuestionSeed("");
  setBusy(true, "Answering again…");
  bridge.regenerateAnswer(turn.conversation_turn_uuid, chosen.effort, JSON.stringify({
    ...chosen.settings, _title_question: turn.question,
    ...(chosen.seed ? { _seed: chosen.seed } : {}),
  }));
}

/**
 * Ask the question of a turn once more, as an ordinary one: the answer comes
 * from the documents and not from the chat. The earlier answer stays.
 *
 * @param item Conversation article of the answer from the chat.
 */
function askTheDocuments(item) {
  const { turn } = shownTurns.get(item);
  const chosen = questionSettings();
  if (!bridge || !chosen) return;
  // The question box may hold the next question already.
  unansweredQuestion = "";
  unansweredSeed = chosen.seed;
  answeringConversationId = activeConversationId;
  addPendingTurn(turn.question);
  setQuestionSeed("");
  setBusy(true, "Finding evidence and answering…");
  bridge.askQuestion(turn.question, chosen.effort, JSON.stringify({
    ...chosen.settings, _title_question: splitAttached(turn.question).question,
    _from_documents: true, ...(chosen.seed ? { _seed: chosen.seed } : {}),
  }));
}

// The list KíLín adds under a question with managed source attachments.
const ATTACHED_LIST = /\n\nAttached files:\n((?:- [^\n]+(?:\n|$))+)$/;

/**
 * Split a saved question into the user's text and its attached files.
 *
 * @param text Question as sent to the engine.
 * @returns ``question`` (the user's text) and ``files`` (attached paths).
 */
function splitAttached(text) {
  const value = String(text || "");
  const match = value.match(ATTACHED_LIST);
  if (!match) return { question: value, files: [] };
  const files = match[1].replace(/\n$/, "").split("\n").map((line) => line.slice(2));
  // Only normalized managed-relative paths may become workspace actions.
  // Keep an unsupported or malformed list as literal question text.
  if (files.some((path) => {
    const parts = path.replace(/\/$/, "").split("/");
    return parts[0] !== "sources" || parts.length < 2
      || /[\\\x00]/.test(path)
      || parts.some((part) => !part || part === "." || part === "..");
  })) return { question: value, files: [] };
  return { question: value.slice(0, match.index), files };
}

/**
 * Show a question with its attached files as chips under the text.
 *
 * A managed file or folder opens its place in the workspace tree. Text
 * without a valid current attachment list is displayed unchanged.
 *
 * @param element The question bubble.
 * @param text Question as sent to the engine.
 */
function fillQuestion(element, text) {
  const { question, files } = splitAttached(text);
  element.textContent = question;
  if (!files.length) return;
  const row = document.createElement("div");
  row.className = "question-attachments";
  for (const path of files) {
    const chip = document.createElement("button");
    chip.className = "question-attachment";
    chip.textContent = path.replace(/\/$/, "").split("/").pop();
    chip.title = `Show ${path} in the workspace`;
    chip.type = "button";
    chip.addEventListener("click", () => revealWorkspacePath(path));
    row.append(chip);
  }
  element.append(row);
}

/**
 * Open the Workspace panel at a file or folder and briefly highlight it.
 *
 * @param path Workspace-relative path; a folder ends with "/".
 */
function revealWorkspacePath(path) {
  showWorkspace(true);
  const target = path.replace(/\/$/, "");
  const tree = byId("workspace-tree");
  const row = [...tree.querySelectorAll(".tree-file")].find((line) => line.dataset.path === target)
    || [...tree.querySelectorAll(".tree-folder")].find((folder) => folder.dataset.path === target)?.querySelector("summary");
  if (!row) {
    // Only a notice: an answer may be on its way.
    error.textContent = `${target} is no longer in the workspace.`;
    error.classList.remove("hidden");
    return;
  }
  // Unfold every folder above it.
  for (let node = row.parentElement; node && node !== tree; node = node.parentElement) {
    if (node.tagName === "DETAILS") node.open = true;
  }
  row.scrollIntoView({ block: "center" });
  row.focus({ preventScroll: true });
  row.classList.remove("revealed");
  void row.offsetWidth;
  row.classList.add("revealed");
}

/**
 * Show the turns of a saved chat, each replaced answer folded above the one
 * that is in use.
 *
 * @param turns All saved turns, in their order.
 * @returns Number of answers in use.
 */
function addTurns(turns) {
  const replaced = new Set(turns.map((turn) => turn.parameters?.replaces_turn_uuid).filter(Boolean));
  let earlier = [];
  let used = 0;
  turns.forEach((turn, index) => {
    if (replaced.has(turn.conversation_turn_uuid)) {
      earlier.push({ turn, index });
      return;
    }
    addTurn(turn, index, earlier);
    earlier = [];
    used += 1;
  });
  return used;
}

/**
 * Append a completed turn and enable its answer/reference interactions.
 *
 * @param turn Saved question, answer, and evidence data.
 * @param index Its position in the saved chat.
 * @param earlier Turns that it replaced, with their positions.
 */
function addTurn(turn, index = savedTurnCount(), earlier = []) {
  const item = document.createElement("article");
  item.className = "turn";
  item.dataset.turnIndex = String(index);
  shownTurns.set(item, { turn, index, earlier });
  item.dataset.conversationId = reading?.id || activeConversationId;
  item.dataset.intentId = turn.parameters?.intent || "";
  const question = document.createElement("div");
  question.className = "user-message";
  fillQuestion(question, turn.question);
  const answer = document.createElement("div");
  answer.className = "answer-message";
  bindAnswerSelection(answer, item, turn);
  renderAnswer(answer, turn, item);
  // A saved answer shows the timing and tokens it showed when it arrived.
  const timeline = renderTimeline(turn.timeline || null, turn);
  const folded = earlier.map((entry) => earlierAnswer(entry.turn, entry.index));
  item.append(...[question, ...folded, timeline, answer].filter(Boolean));
  addMessageActions(item, turn);
  conversation.append(item);
  refreshFeedbackControls();
  selectTurn(item, turn);
  conversationScroll.scrollTop = conversationScroll.scrollHeight;
}

/**
 * Mark only the chat currently producing an answer in the sidebar.
 *
 * The answering chat stays marked while another conversation is read.
 * The marker is presentation state and never enters saved conversation data.
 */
function syncGeneratingConversations() {
  const generating = busy && activity.classList.contains("answer-progress")
    ? answeringConversationId : "";
  document.querySelectorAll(".conversation-item").forEach((item) => {
    const active = Boolean(generating)
      && item.dataset.conversationId === generating;
    item.classList.toggle("generating", active);
    item.setAttribute("aria-label", active
      ? `${item.textContent} (generating answer)` : item.textContent);
  });
}

/**
 * Replace the conversation picker using the backend registry.
 *
 * @param data Event containing conversation records and the active
 *   identifier.
 */
function renderConversations(data) {
  lastConversationData = data;
  activeConversationId = data.active_conversation_id || activeConversationId;
  const list = byId("conversation-list");
  list.replaceChildren();
  let activeName = "";
  let activeEmpty = false;
  const mode = sidebarPref("conversations-sort", "updated");
  const orderKey = `conversations-order:${openProjectPath}`;
  // Until the generated title arrives, use the question for display and sort.
  const isProvisional = (item) => askingConversation?.id === item.conversation_id
    && /^Conversation \d+$/.test(item.name);
  const nameOf = (item) => isProvisional(item)
    ? provisionalTitle(askingConversation.question) : item.name;
  const ordered = sidebarConversationOrder(
    data.conversations || [], mode, sidebarPref(orderKey, []), nameOf);
  const rows = [];
  for (const item of ordered) {
    if (item.conversation_id === activeConversationId) {
      activeName = item.name;
      activeEmpty = Boolean(item.empty);
    }
    const asking = askingConversation?.id === item.conversation_id;
    if (item.empty && !asking) continue;
    const provisional = isProvisional(item);
    const name = nameOf(item);
    const row = document.createElement("div");
    row.className = "conversation-row";
    const button = document.createElement("button");
    button.type = "button";
    const shown = reading ? reading.id : activeConversationId;
    button.className = `conversation-item${item.conversation_id === shown ? " active" : ""}${provisional ? " provisional" : ""}${unreadConversations.has(item.conversation_id) ? " unread" : ""}`;
    button.dataset.conversationId = item.conversation_id;
    button.textContent = name;
    let opening = null;
    button.addEventListener("click", () => {
      if (item.conversation_id === shown) globalThis.kilinOverviewPage?.hide();
      if (readConversation(item)) return;
      if (busy || item.conversation_id === activeConversationId) return;
      // Wait briefly so a double-click renames instead of opening.
      clearTimeout(opening);
      opening = setTimeout(() => {
        if (busy) return;
        setBusy(true, "Opening conversation…");
        bridge.selectConversation(item.conversation_id);
      }, RENAME_CLICK_DELAY_MS);
    });
    button.addEventListener("dblclick", (event) => {
      event.preventDefault();
      clearTimeout(opening);
      if (!busy && !provisional) renameInSidebar(button, item);
    });
    button.title = `${name}\nDouble-click or right-click to rename`;
    button.addEventListener("contextmenu", (event) => {
      event.preventDefault();
      if (provisional) return;
      showWorkspaceMenu(event.clientX, event.clientY, [
        ["Rename", () => renameInSidebar(button, item)],
        ["Delete…", () => remove.click()],
      ]);
    });
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "conversation-delete";
    remove.textContent = "×";
    remove.setAttribute("aria-label", `Delete ${item.name}`);
    remove.title = "Delete conversation";
    remove.addEventListener("click", async () => {
      if (busy) return;
      const deleting = await askKilin(`Delete “${item.name}”?`, "", "Delete");
      if (!deleting || busy) return;
      setBusy(true, "Deleting conversation…");
      bridge.deleteConversation(item.conversation_id);
    });
    row.append(button, remove);
    list.append(row);
    rows.push([row, item.conversation_id]);
  }
  if (mode === "manual") {
    const ids = rows.map(([, id]) => id);
    for (const [row, id] of rows) {
      makeReorderable(row, id, ids, (order) => {
        setSidebarPref(orderKey, order);
        renderConversations(lastConversationData);
      });
    }
  }
  syncGeneratingConversations();
  const heading = reading ? reading.name : activeEmpty ? "" : activeName;
  byId("conversation-name").textContent = heading;
  byId("conversation-name").classList.toggle("hidden", !heading);
  updateChatSummary();
  // It lists the chats in the same order.
  globalThis.kilinOverviewPage?.request();
}

/**
 * Show a chat read-only while another one is answered, or go back to the
 * answering chat.
 *
 * @param item The clicked chat's record from the backend.
 * @returns Whether the click was handled here; false opens the chat as
 *   usual.
 */
function readConversation(item) {
  const id = item.conversation_id;
  if (reading && id === activeConversationId) {
    returnToAnswer();
    return true;
  }
  if (!answeringConversationId || id === activeConversationId) return false;
  if (reading?.id !== id) {
    // The engine is busy answering, so Qt reads the saved file.
    reading = { ...reading, id, name: item.name };
    clearReferences();
    bridge.viewConversation(id);
  }
  return true;
}

/**
 * Show the saved turns of the chat being read, keeping the answering chat's
 * content aside.
 *
 * @param turns Saved turns from ``conversation_viewed``, or null when the
 *   chat could not be read.
 * @param outline Their outline, or null.
 */
function showReadConversation(turns, outline = null) {
  if (!reading.live) {
    reading.live = [...conversation.childNodes];
    reading.scroll = conversationScroll.scrollTop;
    reading.count = currentTurnCount;
  }
  conversation.replaceChildren();
  clearReferences();
  globalThis.kilinOutlinePanel?.show(outline);
  globalThis.kilinOverviewPage?.hide();
  let used = 0;
  if (turns) {
    used = addTurns(turns);
  } else {
    const note = document.createElement("p");
    note.className = "reading-failed";
    note.textContent = "KíLín could not read this conversation.";
    conversation.append(note);
  }
  renderConversations(lastConversationData);
  highlightMemoryOrigin();
  updateChatSummary(used);
  updateSendButton();
}

/**
 * Leave the chat being read and show the answering chat again.
 */
function returnToAnswer() {
  if (!reading) return;
  const { live, scroll, count } = reading;
  reading = null;
  if (live) {
    conversation.replaceChildren(...live);
    clearReferences();
    conversationScroll.scrollTop = scroll;
    updateChatSummary(count);
  }
  globalThis.kilinOverviewPage?.hide();
  unreadConversations.delete(activeConversationId);
  renderConversations(lastConversationData);
  highlightMemoryOrigin();
  updateSendButton();
  requestRegeneration();
  globalThis.kilinOutlinePanel?.returned();
}

/**
 * Ask a yes/no question in a KíLín dialog instead of the system pop-up.
 *
 * Cancel has focus first, so Enter does not confirm by accident; Escape
 * also cancels.
 *
 * @param title Short question, such as "Delete “Notes”?".
 * @param message One sentence on what KíLín will do; empty hides it.
 * @param action Label of the confirming button, such as "Delete".
 * @param other Label of an optional third button, such as "Keep both".
 * @returns Promise of true when the user confirms, "other" for the third
 *   button, false otherwise.
 */
function askKilin(title, message, action, other = "") {
  const dialog = byId("kilin-ask");
  byId("kilin-ask-title").textContent = title;
  byId("kilin-ask-message").textContent = message;
  byId("kilin-ask-message").classList.toggle("hidden", !message);
  byId("kilin-ask-confirm").textContent = action;
  byId("kilin-ask-other").textContent = other;
  byId("kilin-ask-other").classList.toggle("hidden", !other);
  return new Promise((resolve) => {
    dialog.addEventListener("close", () => resolve(
      dialog.returnValue === "confirm" || (dialog.returnValue === "other" && "other")),
    { once: true });
    dialog.returnValue = "";
    dialog.showModal();
    byId("kilin-ask-cancel").focus();
  });
}

/**
 * Keep the text an answer had generated when the user pressed Stop.
 *
 * A stopped answer is never saved; it stays on screen, in gray and marked as
 * interrupted, until the user opens another chat.
 *
 * @param current The pending turn that was stopped.
 */
function keepStoppedTurn(current) {
  stoppedTurn = null;
  if (!current) return;
  if (current.replaced) {
    // The earlier answer counts again; what was written stays below it.
    restoreReplacedTurn(current);
    current.replaced.after(current.item);
    current.item.querySelectorAll(".user-message, .earlier-answer").forEach(
      (part) => part.remove());
  }
  if (!current.streaming || !current.body?.textContent.trim()) {
    current.item.remove();
    return;
  }
  const elapsed = current.elapsedMs ?? performance.now() - current.started;
  current.item.classList.remove("pending");
  current.item.classList.add("stopped");
  current.answer.classList.remove("answer-phase", "streaming");
  // The text looks like an answer and can end anywhere: say what it is there.
  const note = document.createElement("p");
  note.className = "stopped-note";
  note.textContent = "Interrupted, not saved";
  current.answer.after(note);
  // Keep the steps it went through, ending with the Stop, like "Took …".
  const record = {
    elapsed_ms: elapsed,
    steps: timelineSteps(current.timeline || [], current.started + elapsed),
  };
  const line = renderTimeline(record, { parameters: { usage: current.usage } });
  const stop = document.createElement("li");
  stop.className = "timeline-stopped";
  stop.textContent = "Stopped at your request";
  // The last step, before the token count.
  const list = line.querySelector(".answer-timeline");
  list.insertBefore(stop, list.querySelector(".timeline-usage"));
  const tokens = usageSum(current.usage);
  line.querySelector("summary").textContent = [
    `Stopped after ${formatDuration(elapsed)}`,
    tokens ? `${formatTokens(tokens)} tokens` : "",
  ].filter(Boolean).join(" · ");
  current.durationLine.replaceWith(line);
  current.durationLine = line;
  stoppedTurn = { item: current.item, conversationId: activeConversationId };
}

/**
 * Once the answer has ended, or a restarted engine is ready, turn the answer
 * showing "Stopping…" into a stopped one, kept on screen when it had text.
 */
function finishStopping() {
  if (!pendingTurn?.stopping) return;
  stopPhaseAnimation();
  keepStoppedTurn(pendingTurn);
  pendingTurn = null;
}

/**
 * Show the stopped answer again after the restarted engine redraws its chat.
 */
function restoreStoppedTurn() {
  const kept = stoppedTurn;
  stoppedTurn = null;
  if (kept && kept.conversationId === activeConversationId) conversation.append(kept.item);
}

/**
 * Rename a conversation in place in the sidebar. The backend's list of
 * conversations then redraws it.
 *
 * @param button The row's conversation button, replaced while editing.
 * @param item The conversation record from the backend.
 */
function renameInSidebar(button, item) {
  editSidebarName(button, item.name, (name) => {
    bridge.renameConversation(item.conversation_id, name);
  });
}

/**
 * Shorten a first question into a temporary sidebar label.
 *
 * @param question The question as typed.
 * @returns Up to six words, without trailing punctuation.
 */
function provisionalTitle(question) {
  const words = question.trim().replace(/[?.!]+$/, "").split(/\s+/);
  return words.slice(0, 6).join(" ").slice(0, 80) + (words.length > 6 ? "…" : "");
}

/**
 * List the active empty chat as soon as its first question is sent.
 *
 * @param question The question as typed.
 */
function showAskingConversation(question) {
  const active = lastConversationData?.conversations?.find(
    (item) => item.conversation_id === activeConversationId);
  if (!active?.empty) return;
  askingConversation = { id: activeConversationId, question };
  renderConversations(lastConversationData);
}

/**
 * Stop listing an unsaved chat, for example after a failed first answer.
 */
function clearAskingConversation() {
  if (!askingConversation) return;
  askingConversation = null;
  if (lastConversationData) renderConversations(lastConversationData);
}

/**
 * Pick the three questions an empty chat offers.
 *
 * With packaged defaults, source-grounded questions come first: three
 * intents at random, each with one question at random. Project-customized
 * suggestions suppress generated ones in ``renderConversationEmpty``.
 * When there are fewer than three intents, for example without
 * sources, the type's fixed suggestions fill the rest: its first two
 * ("What can you do for me?" and "How do I add my files?"), then one of
 * the others at random, so each new chat can show another example.
 * The examples shown last time are skipped while there are others.
 *
 * @param questions Ready-to-send {intent, question} items.
 * @param fixed The project type's fixed suggestions.
 * @param shownBefore Texts shown in the last empty chat.
 * @returns Up to three distinct texts.
 */
function chooseSuggestions(questions, fixed, shownBefore = []) {
  const shuffled = (items) => [...items].sort(() => Math.random() - 0.5);
  const intents = new Set();
  const picked = [];
  for (const item of shuffled(questions)) {
    if (intents.has(item.intent)) continue;
    intents.add(item.intent);
    picked.push(item.question);
  }
  const [first, second, ...rest] = fixed;
  const unseen = rest.filter((text) => !shownBefore.includes(text));
  const examples = [...shuffled(unseen), ...shuffled(rest)];
  const pool = [...picked, first, second, ...examples];
  return [...new Set(pool.filter(Boolean))].slice(0, 3);
}

/**
 * Check whether a project's saved landing text overrides the type default.
 *
 * Source-generated text is supplemental; an explicit project setting
 * takes precedence, even if an older generated pool is still in memory.
 *
 * @param field Either "suggestions" or "welcome_prompts".
 * @returns Whether the saved values differ from the packaged type.
 */
function hasCustomLandingText(field) {
  const saved = projectPresentation?.[field];
  const packaged = projectTypes[activeProjectTypeId]?.[field];
  return Array.isArray(saved) && Array.isArray(packaged)
    && (saved.length !== packaged.length
      || saved.some((item, index) => item !== packaged[index]));
}

/**
 * Render the project-type welcome screen for an empty conversation.
 */
function renderConversationEmpty() {
  conversation.replaceChildren();
  const type = projectPresentation && openProjectPath
    ? projectPresentation : projectTypes[activeProjectTypeId] || {};
  const fixedPrompts = type.welcome_prompts?.length ? type.welcome_prompts : genericEmptyChat.welcome_prompts;
  const content = {
    // Headings about the project's own sources replace the fixed ones.
    prompts: openProjectPath && sourceWelcome.length
      && !hasCustomLandingText("welcome_prompts")
      ? sourceWelcome : fixedPrompts,
    suggestions: type.suggestions?.length ? type.suggestions : genericEmptyChat.suggestions,
  };
  let promptIndex = Math.floor(Math.random() * content.prompts.length);
  if (content.prompts.length > 1 && promptIndex === lastEmptyPrompt[activeProjectTypeId]) {
    promptIndex = (promptIndex + 1) % content.prompts.length;
  }
  lastEmptyPrompt[activeProjectTypeId] = promptIndex;
  const landing = document.createElement("section");
  landing.className = "conversation-empty";
  const prompt = document.createElement("h2");
  prompt.textContent = content.prompts[promptIndex];
  const suggestions = document.createElement("div");
  suggestions.className = "prompt-suggestions";
  const source = openProjectPath && !hasCustomLandingText("suggestions")
    ? sourceQuestions : [];
  const choices = chooseSuggestions(source, content.suggestions,
    lastEmptySuggestions[activeProjectTypeId] || []);
  lastEmptySuggestions[activeProjectTypeId] = choices;
  for (const text of choices) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = text;
    button.addEventListener("click", () => {
      const question = byId("question");
      setQuestionDraft(text);
      question.focus();
      // Select the "…" so typing the missing part replaces it.
      const gap = text.indexOf("…");
      if (gap >= 0) question.setSelectionRange(gap, gap + 1);
    });
    suggestions.append(button);
  }
  landing.append(prompt, suggestions);
  conversation.append(landing);
  conversationScroll.scrollTop = 0;
  updateFloatingHeader();
}

/**
 * Render removable chips for source files attached to the next prompt.
 */
function renderAttachments() {
  const host = byId("attachment-list");
  host.replaceChildren();
  for (const path of messageAttachments) {
    const chip = document.createElement("span");
    chip.className = "attachment-chip";
    chip.textContent = path.split(/[\\/]/).pop() || path;
    chip.title = path;
    const remove = document.createElement("button");
    remove.type = "button";
    remove.textContent = "×";
    remove.setAttribute("aria-label", `Remove ${chip.textContent}`);
    remove.addEventListener("click", () => {
      messageAttachments = messageAttachments.filter((item) => item !== path);
      renderAttachments();
    });
    chip.append(remove);
    host.append(chip);
  }
  host.classList.toggle("hidden", !messageAttachments.length);
}

/**
 * Choose the effort level or the search-depth step for the next answers.
 *
 * @param kind "model" or "depth".
 * @param index Zero-based level or step.
 */
function setEffortLevel(kind, index) {
  const level = Math.max(0, Math.min(4, Number(index)));
  if (kind === "model") selectedModelLevel = level;
  else selectedDepthStep = level;
  renderEffortPicker();
}

/**
 * Show the chosen levels on both sliders and on the composer button.
 */
function renderEffortPicker() {
  const levels = currentLevels();
  const depth = currentDepth();
  if (levels.length !== 5 || depth.length !== 5) return;
  // The effort is named by the model level; search depth is a count.
  byId("effort-level-name").textContent = levels[selectedModelLevel].name;
  const model = activeBackend === "mlx" ? levels[selectedModelLevel].model
    : byId("chat-model").value;
  showThinkingSwitch(model);
  byId("effort-temperature").value = byId("temperature").value;
  if (byId("effort-max-new-tokens")) {
    byId("effort-max-new-tokens").value = byId("max-new-tokens").value;
    byId("effort-max-new-tokens").disabled = busy || !ready;
  }
  const mode = byId("thinking").checked ? "thinking" : "nonthinking";
  const record = savedLLMOverrides[model]?.[activeBackend]?.[mode] || {};
  const override = record.native_temperature;
  const overridden = Object.prototype.hasOwnProperty.call(record, "native_temperature");
  const validOverride = typeof override === "number" && Number.isFinite(override) && override >= 0;
  byId("effort-temperature").dataset.nativeOverride = String(overridden);
  byId("temperature").dataset.nativeOverride = String(overridden);
  byId("effort-temperature").disabled = busy || !ready || overridden;
  byId("temperature").disabled = busy || overridden;
  const label = overridden ? validOverride ? `Native temperature override: ${override}`
    : "Invalid native temperature override. Correct or reset it in Models settings." : "";
  byId("effort-native-temperature-note").textContent = label;
  byId("native-temperature-note").textContent = label;
  for (const [kind, index] of [["model", selectedModelLevel], ["depth", selectedDepthStep]]) {
    byId(`effort-${kind}-detail`).textContent = kind === "model"
      ? levels[index].model.split("/").pop()
      : `${depth[index]} passages`;
    const range = byId(`effort-${kind}-range`);
    range.value = String(index);
    range.style.setProperty("--effort-percent", `${(index / (levels.length - 1)) * 100}%`);
    range.parentElement.querySelectorAll(".effort-points i").forEach((point, pointIndex) => {
      point.classList.toggle("selected", pointIndex === index);
    });
  }
  const seed = byId("effort-seed").value.trim();
  byId("effort-button").textContent =
    `${levels[selectedModelLevel].name} · ${depth[selectedDepthStep]}${seed ? " · seed" : ""}`;
  byId("effort-button").title =
    `${levels[selectedModelLevel].name}: ${levels[selectedModelLevel].model.split("/").pop()} · search depth ${depth[selectedDepthStep]} passages${seed ? ` · seed ${seed} for the next question` : ""}`;
  // Another setting can make another answer possible.
  requestRegeneration();
}

/**
 * Show the Thinking switch under "Lagom ›" as Settings → Answers has it.
 *
 * Both are one setting: the switch only sets the Answers checkbox, which
 * saves it to the open project. Without a detected template prompt
 * difference, show the probe status instead of a selected On/Off value.
 * The project-wide request remains unchanged when switching models.
 *
 * @param model Model of the chosen effort level.
 */
function showThinkingSwitch(model) {
  const detected = modelHasThinkingSwitch(model);
  const on = byId("thinking").checked;
  const status = byId("effort-thinking-status");
  const note = byId("effort-thinking-note");
  byId("effort-thinking-switch").classList.toggle("hidden", !detected);
  status.classList.toggle("hidden", detected);
  note.classList.toggle("hidden", detected);
  if (detected) {
    status.textContent = "";
    note.textContent = "";
  } else {
    const unchanged = thinkingSwitches[model] === false;
    status.textContent = unchanged ? "No switch detected" : "Unknown";
    const reason = unchanged
      ? "The template did not respond to the switch."
      : "The cached template could not be checked.";
    note.textContent = `${reason} Saved request: ${on ? "On" : "Off"}. Actual model output may differ.`;
  }
  for (const input of document.querySelectorAll('input[name="effort-thinking"]')) {
    input.checked = detected && (input.value === "on") === on;
    input.disabled = busy || !detected;
  }
}

/**
 * Clear the interval used by the pending-operation label.
 */
function stopPhaseAnimation() {
  clearInterval(phaseTimer);
  phaseTimer = null;
}

// Each stage stays readable briefly. Routing and retrieval report several
// steps at once; they queue (oldest dropped past the limit) and finish well
// within the time the model spends reading before it writes.
const ANSWER_STAGE_DURATION_MS = 450;
// A click on another chat waits this long, so a double-click renames it.
const RENAME_CLICK_DELAY_MS = 250;
const ANSWER_STAGE_QUEUE_LIMIT = 8;

/**
 * Clear any queued answer-stage labels and the running stage timer.
 */
function resetAnswerStages() {
  clearTimeout(answerStageTimer);
  answerStageTimer = null;
  answerStageKey = null;
  answerStageQueue = [];
}

/**
 * Show the next queued stage and schedule the following stage.
 */
function advanceAnswerStage() {
  if (answerStageTimer) return;
  const stage = answerStageQueue.shift();
  if (!stage) {
    answerStageKey = null;
    return;
  }
  answerStageKey = stage.key;
  showTurnPhase("Generating", stage.detail);
  answerStageTimer = setTimeout(() => {
    answerStageTimer = null;
    answerStageKey = null;
    advanceAnswerStage();
  }, ANSWER_STAGE_DURATION_MS);
}

/**
 * Queue a distinct stage label while a question is being answered.
 *
 * @param key Stable identifier used to deduplicate stage labels.
 * @param detail Human-readable status shown by the activity display.
 */
function queueAnswerStage(key, detail) {
  if (!pendingTurn) return;
  if (answerStageKey === key) return;
  if (answerStageQueue.some((stage) => stage.key === key)) return;
  answerStageQueue.push({ key, detail });
  answerStageQueue = answerStageQueue.slice(-ANSWER_STAGE_QUEUE_LIMIT);
  advanceAnswerStage();
}

/**
 * Display an activity start emitted by the core timeline recorder.
 *
 * @param activity Indexed activity with the core's phase and description.
 */
function markTimelineStep(activity) {
  const timeline = pendingTurn?.timeline;
  if (!timeline || activity.index !== timeline.length) return;
  timeline.push({
    phase: activity.phase,
    label: activity.label,
    at: performance.now(),
  });
}

/**
 * Estimate in-flight step durations for the live activity display.
 *
 * @param timeline Steps with ``label`` and start time ``at``, in order.
 * @param end Time the last step ended, or now for a step still running.
 * @returns Each reported activity's label and estimated duration in
 *   milliseconds. No core activity is filtered by the GUI.
 */
function timelineSteps(timeline, end) {
  return timeline.map((step, index) => ({
    label: step.label,
    ms: Math.round(Math.max(0, (timeline[index + 1]?.at ?? end) - step.at)),
  }));
}

/**
 * Add one row per step, with its duration, to a timeline list.
 *
 * Used both while an answer is made and for the saved "Took …" list, so
 * they look the same.
 *
 * @param list The ``answer-timeline`` list to fill.
 * @param steps Step labels and durations in milliseconds.
 * @param running Whether the last step is still going on.
 */
function appendTimelineRows(list, steps, running = false) {
  steps.forEach((step, index) => {
    const row = document.createElement("li");
    if (running && index === steps.length - 1) row.className = "timeline-running";
    const label = document.createElement("span");
    label.textContent = step.label;
    const time = document.createElement("span");
    time.className = "timeline-time";
    time.textContent = step.ms < 100 ? "<0.1s" : `${(step.ms / 1000).toFixed(1)}s`;
    row.append(label, time);
    list.append(row);
  });
}

/**
 * Build the collapsed "Took Ns · Xk tokens" line; expanding it lists each
 * step and how long it took.
 *
 * @param record Core-owned answer timeline stored with the turn, or null
 *   for an older answer without timing data.
 * @param turn Saved turn with its token usage.
 * @returns The line, or null when there is neither a timing nor tokens.
 */
function renderTimeline(record, turn) {
  const usage = turn.parameters?.usage;
  const tokens = usageSum(usage);
  const applied = turn.parameters?.generation_applied;
  const hasApplied = applied && typeof applied === "object" && !Array.isArray(applied);
  if (!record && !tokens && !hasApplied && !turn.seed) return null;
  const details = document.createElement("details");
  details.className = "answer-duration";
  const summary = document.createElement("summary");
  summary.textContent = [
    record ? `Took ${formatDuration(record.elapsed_ms)}` : "",
    tokens ? `${formatTokens(tokens)} tokens` : "",
  ].filter(Boolean).join(" · ") || "Recorded generation settings";
  if (tokens) {
    summary.title = `${usage.input_tokens.toLocaleString()} tokens read, ${usage.output_tokens.toLocaleString()} written`;
  }
  const list = document.createElement("ol");
  list.className = "answer-timeline";
  appendTimelineRows(list, record?.steps || []);
  if (tokens) {
    const row = document.createElement("li");
    row.className = "timeline-usage";
    const label = document.createElement("span");
    const parameters = turn.parameters || {};
    const model = typeof parameters.chat_model === "string"
      ? parameters.chat_model : "";
    const modelSummary = typeof parameters.model_summary === "string"
      ? parameters.model_summary : "";
    const settings = [];
    const thinking = typeof parameters.thinking_effective === "boolean"
      ? parameters.thinking_effective : parameters.thinking;
    if (typeof thinking === "boolean") {
      settings.push(`thinking requested: ${thinking ? "on" : "off"}`);
    }
    if (typeof parameters.thinking_observed === "boolean") {
      settings.push(`thinking text: ${parameters.thinking_observed ? "present" : "absent"}`);
    }
    // Previous conversations have no core-formatted model summary.
    if (!modelSummary && typeof parameters.temperature === "number"
        && Number.isFinite(parameters.temperature)) {
      settings.push(`T=${parameters.temperature}`);
    }
    if (Number.isInteger(parameters.max_new_tokens)
        && parameters.max_new_tokens > 0) {
      settings.push(`${parameters.max_new_tokens.toLocaleString()} max tokens`);
    }
    label.textContent = [
      `Tokens: ${usage.input_tokens.toLocaleString()} read`,
      `${usage.output_tokens.toLocaleString()} written`,
    ].join(", ");
    row.append(label);
    list.append(row);
    if (modelSummary || model) {
      const modelRow = document.createElement("li");
      modelRow.className = "timeline-model";
      const modelLabel = document.createElement("span");
      modelLabel.textContent = modelSummary || `Model: ${model}${settings.length
        ? ` (${settings.join(", ")})` : ""}`;
      modelRow.append(modelLabel);
      list.append(modelRow);
    }
  }
  // Only a seed that had an effect is sent to the page.
  if (turn.seed) {
    const row = document.createElement("li");
    row.className = "timeline-seed";
    const label = document.createElement("span");
    label.textContent = `Seed: ${turn.seed}`;
    label.title = "The same question with this seed gives the same answer, as long as the chat before it, the files, the settings and the conversation memory are the same.";
    row.append(label);
    list.append(row);
  }
  if (hasApplied) {
    const row = document.createElement("li");
    row.className = "timeline-model";
    const generation = document.createElement("details");
    const heading = document.createElement("summary");
    heading.textContent = "Recorded generation settings";
    generation.append(heading);
    const project = turn.parameters.generation_project || {};
    const origins = turn.parameters.generation_provenance || {};
    for (const [key, value] of Object.entries({ ...applied })) {
      const setting = document.createElement("div");
      const display = typeof value === "number" && Number.isInteger(value) && !Number.isSafeInteger(value)
        ? "Exact integer in trace file" : value == null ? "Unset" : String(value);
      setting.textContent = `${key.replaceAll("_", " ")}: ${display}${origins[key] ? ` (${origins[key]})` : ""}`;
      generation.append(setting);
    }
    if (typeof project.standard_temperature === "number") {
      const standard = document.createElement("div");
      standard.textContent = `Standard temperature: ${project.standard_temperature}${project.standard_temperature_source ? ` (${project.standard_temperature_source})` : ""}`;
      generation.append(standard);
    }
    const repetition = turn.parameters.generation_repetition;
    if (repetition && typeof repetition === "object") {
      const detector = document.createElement("div");
      detector.textContent = repetition.unavailable
        ? `Repetition detection unavailable: ${repetition.unavailable}`
        : `Repetition: ${repetition.detected ? "detected" : "not detected"}; phase ${repetition.phase}; ${repetition.windows_checked} windows checked; peak density ${Number(repetition.peak_density).toFixed(2)}`;
      generation.append(detector);
    }
    const note = document.createElement("div");
    note.className = "hint";
    note.textContent = "Saved answer call. Full requested, resolved and applied records for all calls are in the conversation trace.";
    generation.append(note);
    row.append(generation);
    list.append(row);
  }
  details.append(summary, list);
  return details;
}

/**
 * Complete an answer immediately and discard pending stage animations.
 *
 * @param turn Completed answer and saved conversation metadata.
 */
function completeAfterAnswerStages(turn) {
  unansweredQuestion = "";
  unansweredSeed = "";
  // Freeze the display timer; final timing comes from the saved turn.
  if (pendingTurn && pendingTurn.elapsedMs === null) {
    pendingTurn.elapsedMs = performance.now() - pendingTurn.started;
  }
  // Show the answer as soon as it arrives; queued stage labels are dropped.
  resetAnswerStages();
  completePendingTurn(turn);
}

/**
 * Show the current backend phase under the pending answer's label.
 *
 * @param label Current backend phase label.
 * @param detail Optional supporting status text.
 */
function showTurnPhase(label, detail = "") {
  // Steps reported just before Stop took effect do not undo "Stopping".
  if (!pendingTurn || pendingTurn.stopping) return;
  pendingTurn.phase = label;
  pendingTurn.detail.textContent = detail;
  pendingTurn.detail.classList.toggle("hidden", !detail);
  paintPendingTurn();
}

/**
 * Format a token count compactly: 850, 3.5k, 42k, 1.2M.
 *
 * @param count Number of tokens.
 * @returns Short human-readable count.
 */
function formatTokens(count) {
  const n = Math.max(0, Number(count) || 0);
  const short = (value, unit) => `${value >= 10 ? Math.round(value) : value.toFixed(1).replace(/\.0$/, "")}${unit}`;
  if (n < 1000) return String(Math.round(n));
  if (n < 1e6) return short(n / 1e3, "k");
  if (n < 1e9) return short(n / 1e6, "M");
  return short(n / 1e9, "B");
}

/**
 * Total tokens of a usage record (read plus written).
 * @param usage Input and output token-count record.
 * @returns Number of tokens. Missing counts are zero.
 */
function usageSum(usage) {
  return (Number(usage?.input_tokens) || 0) + (Number(usage?.output_tokens) || 0);
}

/**
 * Show the composer's token pill and its menu, including a running answer.
 */
function renderUsage() {
  const live = pendingTurn?.usage || null;
  const plus = (base) => ({
    input_tokens: (Number(base?.input_tokens) || 0) + (Number(live?.input_tokens) || 0),
    output_tokens: (Number(base?.output_tokens) || 0) + (Number(live?.output_tokens) || 0),
    answers: Number(base?.answers) || 0,
  });
  const show = (key, usage) => {
    const total = usageSum(usage);
    byId(`usage-${key}-total`).textContent = `${formatTokens(total)} tokens`;
    byId(`usage-${key}-answers`).textContent = usage.answers === 1 ? "1 answer" : `${usage.answers} answers`;
    // The bar is full: read (green-grey) then written (orange).
    const read = total ? (100 * usage.input_tokens) / total : 0;
    byId(`usage-${key}-read`).style.width = `${read.toFixed(1)}%`;
    byId(`usage-${key}-written`).style.width = total ? `${(100 - read).toFixed(1)}%` : "0";
    byId(`usage-${key}-read-text`).textContent = `${usage.input_tokens.toLocaleString()} read`;
    byId(`usage-${key}-written-text`).textContent = `${usage.output_tokens.toLocaleString()} written`;
    return total;
  };
  const total = show("project", plus(usageTotals?.project));
  show("chat", plus(usageTotals?.chat));
  byId("usage-button").title = `${formatTokens(total)} tokens used in this project`;
}

/**
 * Format a duration compactly: 8s, 42s, 1m 05s.
 *
 * @param ms Duration in milliseconds.
 * @returns Short human-readable duration.
 */
function formatDuration(ms) {
  const seconds = Math.max(0, Math.round(ms / 1000));
  if (seconds < 60) return `${seconds}s`;
  return `${Math.floor(seconds / 60)}m ${String(seconds % 60).padStart(2, "0")}s`;
}

/**
 * Repaint the pending label (cycling dots) and its elapsed-time counter.
 */
function paintPendingTurn() {
  if (!pendingTurn) return;
  const dots = Math.floor(performance.now() / 400) % 4;
  pendingTurn.label.textContent = `${pendingTurn.phase}${".".repeat(dots)}`;
  if (pendingTurn.stopping) {
    // Shown above a streamed answer too, where the phase label is gone.
    pendingTurn.timer.textContent = `Stopping${".".repeat(dots)}`;
    return;
  }
  const tokens = usageSum(pendingTurn.usage);
  pendingTurn.timer.textContent = formatDuration(
    pendingTurn.elapsedMs ?? performance.now() - pendingTurn.started)
    + (tokens ? ` · ${formatTokens(tokens)} tokens` : "");
  // Live estimates only; the completed turn supplies core timings.
  const list = pendingTurn.steps;
  if (list && pendingTurn.durationLine.open) {
    list.replaceChildren();
    appendTimelineRows(list, timelineSteps(pendingTurn.timeline, performance.now()), true);
  }
}

/**
 * Append a pending question and begin its retrieval-phase indicator.
 *
 * @param question Validated question text submitted by the user.
 * @param replaced Article of the answer that is regenerated. It leaves the
 *   page until the new answer is saved, and comes back if there is none.
 */
function addPendingTurn(question, replaced = null) {
  resetAnswerStages();
  activity.classList.add("answer-progress");
  if (conversation.querySelector(".conversation-empty")) conversation.replaceChildren();
  const item = document.createElement("article");
  item.className = "turn pending";
  item.dataset.turnIndex = String(savedTurnCount());
  const earlier = replaced ? turnWithEarlier(replaced) : [];
  const questionNode = document.createElement("div");
  questionNode.className = "user-message";
  fillQuestion(questionNode, question);
  const answer = document.createElement("div");
  answer.className = "answer-message answer-phase";
  const phaseHeader = document.createElement("div");
  phaseHeader.className = "answer-phase-header";
  const phaseLabel = document.createElement("span");
  phaseLabel.className = "answer-phase-label";
  phaseHeader.append(phaseLabel);
  const phaseDetail = document.createElement("div");
  phaseDetail.className = "answer-phase-detail";
  answer.append(phaseHeader, phaseDetail);
  // The steps are listed as they happen, folded like the "Took …" summary
  // it becomes when the answer arrives; expanding it follows the route live.
  const durationLine = document.createElement("details");
  durationLine.className = "answer-duration";
  const timer = document.createElement("summary");
  const steps = document.createElement("ol");
  steps.className = "answer-timeline";
  durationLine.append(timer, steps);
  const folded = earlier.map((entry) => earlierAnswer(entry.turn, entry.index));
  item.append(questionNode, ...folded, durationLine, answer);
  if (replaced) replaced.replaceWith(item);
  else conversation.append(item);
  pendingTurn = {
    item, answer, label: phaseLabel, timer, steps, durationLine, detail: phaseDetail,
    phase: "Generating", started: performance.now(), elapsedMs: null,
    timeline: [], replaced, earlier,
  };
  // One ticker drives both the cycling dots and the elapsed time.
  stopPhaseAnimation();
  paintPendingTurn();
  phaseTimer = setInterval(paintPendingTurn, 200);
  queueAnswerStage("starting", "Starting");
  conversationScroll.scrollTop = conversationScroll.scrollHeight;
}

/**
 * Present one actionable prompt before displaying a waiting status.
 *
 * @param card Fully built tool plan or option question.
 */
function showToolPrompt(card) {
  if (!pendingTurn) return;
  pendingTurn.prompt?.remove();
  pendingTurn.prompt = card;
  pendingTurn.answer.append(card);
  resetAnswerStages();
  showTurnPhase("Waiting", "Waiting for your choice");
  byId("activity-text").textContent = "Waiting for your choice";
  byId("activity-detail").textContent = "";
  conversationScroll.scrollTop = conversationScroll.scrollHeight;
  card.querySelector("button")?.focus({ preventScroll: true });
}

/**
 * Submit a prompt once and immediately leave its waiting display.
 *
 * @param card The currently active prompt, not an earlier detached card.
 * @param value Engine plan-choice value or option index.
 * @param message Progress label after the explicit user decision.
 */
function submitToolPrompt(card, value, message) {
  if (!bridge || !pendingTurn || pendingTurn.prompt !== card) return;
  card.querySelectorAll("button").forEach((button) => { button.disabled = true; });
  pendingTurn.prompt = null;
  card.remove();
  error.classList.add("hidden");
  resetAnswerStages();
  queueAnswerStage(`choice:${value}`, message);
  byId("activity-text").textContent = message;
  byId("activity-detail").textContent = "";
  bridge.choosePlan(value);
}

/**
 * Show a tool plan with Continue, Quick, and Cancel under the pending
 * answer. The backend waits for the choice; one click answers it.
 *
 * @param plan Plan fields from kilin.tools.planning.ToolPlan.
 */
function showToolPlan(plan) {
  if (!pendingTurn) return;
  const card = document.createElement("div");
  card.className = "tool-plan";
  const summary = document.createElement("p");
  summary.className = "tool-plan-summary";
  summary.textContent = plan.summary;
  const facts = document.createElement("p");
  facts.className = "tool-plan-facts";
  facts.textContent = [plan.scope, ...(plan.details || [])].join(" · ");
  const duration = (seconds) => (seconds < 1 ? "instant" : `about ${formatDuration(seconds * 1000)}`);
  const network = plan.operation === "network";
  const calls = network ? `${plan.batches_to_run} reference lookups`
    : plan.batches_to_run === 1 ? "1 model call" : `${plan.batches_to_run} model calls`;
  const actions = document.createElement("div");
  actions.className = "tool-plan-actions";
  const choices = [
    [PLAN_CHOICE_CONTINUE, "primary", network ? "Authorize lookup" : "Read everything",
      network ? calls : `${calls} · ${duration(plan.estimated_seconds)}`],
    [PLAN_CHOICE_QUICK, "secondary", plan.quick_label || "Quick sample",
      network ? `Authorize ${plan.quick_items} reference lookups`
        : `${plan.quick_note || `A sample of ${plan.quick_items}`} · ${duration(plan.quick_seconds)}`],
  ];
  const choose = (choice) => submitToolPrompt(
    card, choice, choice === PLAN_CHOICE_CANCEL ? "Cancelling" : "Starting",
  );
  for (const [choice, style, label, note] of choices) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = `tool-plan-option ${style}`;
    const title = document.createElement("span");
    title.className = "tool-plan-option-title";
    title.textContent = label;
    const detail = document.createElement("span");
    detail.className = "tool-plan-option-note";
    detail.textContent = note;
    button.append(title, detail);
    button.addEventListener("click", () => choose(choice));
    actions.append(button);
  }
  const cancel = document.createElement("button");
  cancel.type = "button";
  cancel.className = "tool-plan-cancel";
  cancel.textContent = network ? "Stay offline" : "Cancel";
  cancel.addEventListener("click", () => choose(PLAN_CHOICE_CANCEL));
  actions.append(cancel);
  card.append(summary, facts, actions);
  card.setAttribute("role", "group");
  card.setAttribute("aria-label", plan.summary);
  showToolPrompt(card);
}

/**
 * Show a choice with options; tool dialogs may also offer Cancel.
 *
 * @param choice Question and option labels from the tool.
 */
function showToolChoice(choice) {
  if (!pendingTurn) return;
  const card = document.createElement("div");
  card.className = "tool-plan tool-choice";
  const question = document.createElement("p");
  question.className = "tool-plan-summary";
  question.textContent = choice.question;
  const actions = document.createElement("div");
  actions.className = "tool-choice-options";
  // Without a Cancel button, an option is a way to go on, not a document.
  const answer = (value, label) => submitToolPrompt(
    card, value, value === "cancel" ? "Cancelling"
      : choice.allow_cancel === false ? label : `Using ${label}`,
  );
  (choice.options || []).forEach((label, index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "secondary";
    button.textContent = label;
    button.addEventListener("click", () => answer(`option:${index}`, label.replace(/ \(.*\)$/, "")));
    actions.append(button);
  });
  if (choice.allow_cancel !== false) {
    const cancel = document.createElement("button");
    cancel.type = "button";
    cancel.className = "secondary tool-choice-cancel";
    cancel.textContent = "Cancel";
    cancel.addEventListener("click", () => answer("cancel", ""));
    actions.append(cancel);
  }
  card.append(question, actions);
  card.setAttribute("role", "group");
  card.setAttribute("aria-label", choice.question);
  showToolPrompt(card);
}

/**
 * Select an answer without disrupting text selection or panel visibility.
 *
 * Ordinary clicks select an answer only when the panels are already open.
 * A deliberate keyboard activation can still open them for accessibility.
 *
 * @param answer Focusable answer element.
 * @param item Parent conversation article.
 * @param turn Completed turn whose references will be displayed.
 */
function bindAnswerSelection(answer, item, turn) {
  answer.tabIndex = 0;
  answer.setAttribute("aria-label", "Select this answer to view its references");
  answer.addEventListener("click", (event) => {
    if (!shell.classList.contains("sidebar-open")
        || window.getSelection()?.isCollapsed === false
        || event.target?.closest("button, a, summary")) return;
    selectTurn(item, turn);
  });
  answer.addEventListener("keydown", (event) => {
    if (event.target !== answer) return;
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      chooseSidePanels(true);
      selectTurn(item, turn);
    }
  });
}

/**
 * Reveal an already-completed answer through a local typing animation.
 *
 * @param turn Completed backend response; the animation is not token
 *   streaming.
 */
function completePendingTurn(turn) {
  stopPhaseAnimation();
  resetAnswerStages();
  const current = pendingTurn;
  const added = current?.replaced ? 0 : 1;
  if (reading?.live) {
    // Finished while another chat is read: mark the answering chat unread.
    reading.count += added;
    unreadConversations.add(activeConversationId);
  } else {
    updateChatSummary(currentTurnCount + added);
  }
  if (!current) {
    addTurn(turn);
    setBusy(false);
    return;
  }
  pendingTurn = null;
  current.item.classList.remove("pending");
  shownTurns.set(current.item, {
    turn, index: Number(current.item.dataset.turnIndex), earlier: current.earlier,
  });
  current.item.dataset.conversationId = activeConversationId;
  current.item.dataset.intentId = turn.parameters?.intent || "";
  // A completed answer uses only the timeline committed by the core.
  // Local phase timings remain a visual estimate for a running/stopped turn.
  const timeline = renderTimeline(turn.timeline || null, turn);
  if (current.durationLine) {
    if (timeline) current.durationLine.replaceWith(timeline);
    else current.durationLine.remove();
  } else if (timeline) {
    current.item.insertBefore(timeline, current.answer);
  }
  current.durationLine = timeline;
  // The text was shown live as it was generated; now add citation links.
  current.answer.classList.remove("answer-phase", "streaming");
  current.answer.replaceChildren();
  bindAnswerSelection(current.answer, current.item, turn);
  renderAnswer(current.answer, turn, current.item, current.thinkingMs);
  addMessageActions(current.item, turn);
  pointToSourceControls(turn);
  refreshFeedbackControls();
  if (reading?.live) {
    renderConversations(lastConversationData);
  } else {
    selectTurn(current.item, turn);
    conversationScroll.scrollTop = conversationScroll.scrollHeight;
  }
  setBusy(false);
}

/**
 * Put the cursor back in the message box when KíLín is free again, unless
 * the user is typing somewhere else (a rename, a field) or Settings is open.
 */
function focusComposer() {
  const question = byId("question");
  const active = document.activeElement;
  const elsewhere = active && active !== question && active !== document.body
    && (active.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(active.tagName));
  const settingsOpen = !byId("models-panel").classList.contains("hidden");
  if (!ready || question.disabled || elsewhere || settingsOpen) return;
  question.focus();
}

/**
 * Split model output into its thinking and its answer.
 *
 * Thinking appears inside <think>…</think>; a chat template may open the
 * block in the prompt, leaving only the closing tag in the output.
 *
 * @param raw Model output so far.
 * @returns Thinking text, answer text, and whether thinking is still open.
 */
function splitThinking(raw) {
  let thinking = "";
  let text = String(raw || "").replace(/<think>([\s\S]*?)<\/think>/g, (_, inner) => {
    thinking += inner;
    return "";
  });
  const close = text.indexOf("</think>");
  if (close !== -1) {
    thinking = text.slice(0, close) + thinking;
    text = text.slice(close + "</think>".length);
  }
  const open = text.indexOf("<think>");
  if (open !== -1) {
    thinking += text.slice(open + "<think>".length);
    text = text.slice(0, open);
  }
  return { thinking: thinking.trim(), answer: text.replace(/^\s+/, ""), thinkingOpen: open !== -1 };
}

/**
 * Build the collapsible box that shows the model's thinking.
 *
 * @param text Thinking text.
 * @param label Summary line, such as "Thought for 12s".
 * @param open Whether the box starts expanded.
 * @returns The ``details`` element.
 */
function thoughtsBlock(text, label, open = false) {
  const details = document.createElement("details");
  details.className = "answer-thoughts";
  details.open = open;
  const summary = document.createElement("summary");
  summary.textContent = label;
  // Expanding the thoughts should not also select the answer.
  summary.addEventListener("click", (event) => event.stopPropagation());
  const body = document.createElement("div");
  body.className = "answer-thoughts-text";
  body.textContent = text;
  details.append(summary, body);
  return details;
}

/**
 * Show generated text live in the pending answer.
 *
 * @param text Newly generated text.
 */
function appendAnswerText(text) {
  const current = pendingTurn;
  if (!current || !text) return;
  current.raw = (current.raw || "") + text;
  const parts = splitThinking(current.raw);
  const thinkingStarted = parts.thinking || parts.thinkingOpen;
  if (!current.streaming && !thinkingStarted && !parts.answer) return;
  if (!current.streaming) {
    current.streaming = true;
    resetAnswerStages();
    current.answer.classList.remove("answer-phase");
    current.answer.classList.add("streaming");
    current.answer.replaceChildren();
    current.body = document.createElement("div");
    current.body.className = "answer-body";
    current.answer.append(current.body);
    paintPendingTurn();
  }
  if (thinkingStarted) {
    if (!current.thoughts) {
      current.thinkingStarted = performance.now();
      current.thoughts = thoughtsBlock("", "Thinking…", true);
      current.answer.prepend(current.thoughts);
    }
    const body = current.thoughts.querySelector(".answer-thoughts-text");
    body.textContent = parts.thinking;
    body.scrollTop = body.scrollHeight;
    if (parts.thinkingOpen) current.thinkingSeen = true;
    if (!parts.thinkingOpen && !current.thinkingDone) {
      current.thinkingDone = true;
      // Thinking that arrives finished in one piece, as from a tool's
      // model calls, took an unknown time: it is not "Thought for 0s".
      if (current.thinkingSeen) current.thinkingMs = performance.now() - current.thinkingStarted;
      current.thoughts.open = false;
      current.thoughts.querySelector("summary").textContent = current.thinkingMs == null
        ? "Show thinking" : `Thought for ${formatDuration(current.thinkingMs)}`;
    }
  }
  current.body.replaceChildren();
  renderMarkdown(current.body, parts.answer);
  const nearBottom = conversationScroll.scrollHeight - conversationScroll.scrollTop
    - conversationScroll.clientHeight < 120;
  // The chat being read keeps its own scroll position.
  if (nearBottom && !reading?.live) conversationScroll.scrollTop = conversationScroll.scrollHeight;
}

/**
 * Dispatch a JSON event from the Qt bridge into interface state changes.
 *
 * @param raw JSON string using the engine event protocol; parsing errors
 *   propagate.
 */
function onEvent(raw) {
  const data = JSON.parse(raw);
  if (data.event === "plugins") {
    globalThis.kilinPluginPanel?.handleEvent(data);
    if (data.inventory) globalThis.kilinVersionPanel?.invalidate();
    return;
  }
  if (data.event === "versions") {
    globalThis.kilinVersionPanel?.handleEvent(data);
    return;
  }
  if (data.event === "source_organization") {
    globalThis.kilinSourceOrganizationPanel?.handleEvent(data);
    return;
  }
  if (data.event === "source_organization_lifecycle") {
    globalThis.kilinSourceOrganizationPanel?.lifecycle(data);
    return;
  }
  if (["stopped", "backend_failed", "backend_restarted"].includes(data.event)
      || (data.event === "projects_folder" && switchingProjectsFolder)) {
    globalThis.kilinPluginPanel?.interrupted();
    globalThis.kilinVersionPanel?.interrupted();
    globalThis.kilinSourceOrganizationPanel?.interrupted();
  }
  if (data.event === "trace_ready") {
    activeTracePath = data.trace_path || "";
    markActiveConversationFile();
  } else if (data.event === "backend_preference_saved") {
    confirmedBackendPreference = data.backend;
    // Qt requests a fresh readiness check only after its write succeeds.
    // Do not use the former backend's status while that check is pending.
    kilinReady = false;
    readinessEnvironmentReady = false;
    readinessMissingCount = 0;
    byId("readiness-status").textContent = "Checking";
    byId("readiness-summary").textContent = "Checking the selected backend…";
    showSetupLock();
  } else if (data.event === "backend_preference_failed") {
    // A second selection may already be pending: only revert the failed one.
    if (!ready && byId("backend").value === data.backend) {
      byId("backend").value = confirmedBackendPreference;
      showModelFields();
    }
    error.textContent = data.message;
    error.classList.remove("hidden");
    byId("model-download-status").textContent = data.message;
  } else if (data.event === "terms_acceptance_saved") {
    if (!acceptingTerms || data.version !== pendingTermsVersion) return;
    acceptingTerms = false;
    pendingTermsVersion = "";
    if (data.version !== termsVersion) {
      // The page now shows different terms than the version Qt saved.
      termsAccepted = false;
      acknowledgedTermsVersion = "";
      termsVersion = "";
      byId("terms-agree").checked = false;
      setWelcomeError("The terms have changed. Review and accept them again.");
      bridge?.requestReadiness();
    } else {
      acknowledgedTermsVersion = data.version;
      termsAccepted = true;
      setWelcomeError("");
      byId("welcome").close?.();
    }
    showSetupConfirmations();
  } else if (data.event === "terms_acceptance_failed") {
    if (!acceptingTerms || data.version !== pendingTermsVersion) return;
    acceptingTerms = false;
    pendingTermsVersion = "";
    setWelcomeError(data.message || "Could not save the agreement. Try again.");
    if (data.reason === "outdated_version") {
      // Do not reuse a checkbox checked for terms that are no longer current.
      termsAccepted = false;
      acknowledgedTermsVersion = "";
      termsVersion = "";
      byId("terms-agree").checked = false;
      bridge?.requestReadiness();
    }
    showSetupConfirmations();
  } else if (data.event === "readiness") {
    requiredModels = data.required_models || [];
    readinessEnvironmentReady = Boolean(data.environment_ready);
    installCommand = data.install_command || installCommand;
    installCommands = data.install_commands || {
      [data.backend]: installCommand,
    };
    cachedModels = new Set(data.cached_models || []);
    const card = byId("first-run-setup");
    const steps = byId("readiness-steps");
    steps.replaceChildren();
    const runtime = document.createElement("li");
    runtime.textContent = data.environment_ready
      ? `${String(data.backend).toUpperCase()} runtime is ready`
      : data.unavailable_reason
        || `${String(data.backend).toUpperCase()} runtime is missing; install it with ${installCommands[data.backend] || "the KíLín installer"}, then restart KíLín`;
    runtime.classList.toggle("complete", data.environment_ready);
    steps.append(runtime);
    const replacements = data.replacements || {};
    for (const modelId of requiredModels) {
      const item = document.createElement("li");
      const present = cachedModels.has(modelId);
      item.textContent = present
        ? `Ready: ${modelId}`
        : replacements[modelId]
          ? `Missing: ${modelId} (installed alternative: ${replacements[modelId]})`
          : `Missing: ${modelId}`;
      item.classList.toggle("complete", present);
      // Found again while downloading, to show that model's progress.
      item.dataset.model = modelId;
      steps.append(item);
    }
    // A readiness reply can predate a Qt terms-write acknowledgement.
    folderConfirmed = Boolean(data.folder_confirmed);
    const nextTermsVersion = data.terms_version || "";
    if (termsVersion && termsVersion !== nextTermsVersion) {
      byId("terms-agree").checked = false;
    }
    termsVersion = nextTermsVersion;
    const savedReadiness = acknowledgedTermsVersion === termsVersion
      && Boolean(acknowledgedTermsVersion);
    const termsJustAccepted = savedReadiness && Boolean(data.terms_accepted);
    if (termsJustAccepted || (acknowledgedTermsVersion && !savedReadiness)) {
      acknowledgedTermsVersion = "";
    }
    if (!acceptingTerms) {
      termsAccepted = Boolean(data.terms_accepted) || savedReadiness;
    }
    const folderStep = document.createElement("li");
    folderStep.textContent = folderConfirmed
      ? `Projects folder: ${data.projects_folder}`
      : "Confirm the projects folder below";
    folderStep.classList.toggle("complete", folderConfirmed);
    const termsStep = document.createElement("li");
    termsStep.textContent = termsAccepted
      ? "Terms of use accepted"
      : "Accept the terms of use";
    termsStep.classList.toggle("complete", termsAccepted);
    steps.append(folderStep, termsStep);
    renderTerms(data.terms || "");
    byId("copyright").textContent = data.copyright || "";
    // The terms dialog closes only on a confirmed write, not on readiness.
    if (!termsAccepted && termsVersion) showWelcome();
    else if (termsAccepted && !acceptingTerms) byId("welcome").close?.();
    const setupReady = Boolean(data.ready) && folderConfirmed && termsAccepted;
    if (folderConfirmed && termsAccepted) clearSetupReminder();
    // Always available; it opens by itself when something is missing.
    card.classList.remove("hidden");
    if (!setupReady) card.open = true;
    const missing = data.missing_models.length + (data.environment_ready ? 0 : 1)
      + (folderConfirmed ? 0 : 1) + (termsAccepted ? 0 : 1);
    byId("readiness-status").textContent = setupReady ? "Ready" : `${missing} missing`;
    byId("readiness-status").classList.toggle("ready", setupReady);
    byId("readiness-summary").textContent = setupReady
      ? "KíLín is ready."
      : data.ready
        ? !folderConfirmed && !termsAccepted
          ? "Confirm the projects folder and accept the terms of use to finish setup."
          : !folderConfirmed
            ? "Confirm the projects folder to finish setup."
            : "Accept the terms of use to finish setup."
      : !data.environment_ready
        ? data.unavailable_reason || `${String(data.backend).toUpperCase()} runtime is not installed.`
      : data.missing_models.length === 1
        ? "1 required model needs to be downloaded."
        : `${data.missing_models.length} required models need to be downloaded.`;
    // The user's last setup step completed it: back to the normal view.
    const setupJustFinished = setupReady && !kilinReady;
    kilinReady = setupReady;
    readinessMissingCount = data.missing_models.length;
    byId("install-required").classList.toggle("hidden", !data.missing_models.length);
    // Compatible models already on this computer can be used instead.
    byId("use-installed").classList.toggle("hidden", !data.can_use_installed);
    showSetupLock();
    refreshModelStatus();
    if (!setupReady) {
      // Explain missing new-project requirements without locking Settings.
      byId("models-panel").classList.remove("hidden");
      byId("first-run-setup").focus?.();
      if (termsJustAccepted && !folderConfirmed) pointToProjectsFolder();
    } else if (setupJustFinished) {
      card.open = false;
      closeModels();
    }
  } else if (data.event === "installed_models_used") {
    savedLevels = data.effort_levels || savedLevels;
    savedRouters = data.router_models || savedRouters;
    savedDepth = data.search_depth || savedDepth;
    if (profile && data.embedding_models) {
      for (const [backend, model] of Object.entries(data.embedding_models)) profile[`embedding_${backend}`] = model;
    }
    showModelFields();
    setBusy(false);
    const used = Object.entries(data.replacements || {}).map(([from, to]) => `${to} for ${from}`);
    byId("readiness-time").textContent = used.length ? `Using ${used.join("; ")}.` : "";
  } else if (data.event === "installation_started") {
    setupCompletionVisible = false;
    setBusy(true, `Preparing ${data.total} required models…`);
    byId("first-run-setup").classList.remove("hidden");
    byId("first-run-setup").open = true;
    byId("readiness-status").textContent = "Downloading";
    byId("readiness-status").classList.remove("ready");
    installingModels = true;
    showSetupLock();
    byId("readiness-time").textContent = "Starting download. Remaining time depends on model size and network speed.";
    updateDownloadMeter(null);
    // One model downloads at a time; the others wait their turn.
    for (const modelId of data.models || []) showModelStep(modelId, `Waiting: ${modelId}`);
  } else if (data.event === "installation_progress") {
    const progress = downloadProgress(data);
    const percent = progress.percent == null ? "" : ` · ${progress.percent.toFixed(1)}%`;
    byId("readiness-summary").textContent = `Downloading ${data.index} of ${data.total}${percent}`;
    byId("readiness-time").textContent = `${progress.text} · ${data.model_id}`;
    byId("activity-percent").textContent = progress.percent == null
      ? `Model ${data.index} of ${data.total}`
      : `${progress.percent.toFixed(1)}% · model ${data.index} of ${data.total}`;
    byId("activity-text").textContent = `Downloading ${data.model_id}`;
    byId("activity-detail").textContent = progress.text;
    updateDownloadMeter(progress.percent);
    showModelStep(data.model_id, `Downloading: ${data.model_id}${percent}`);
  } else if (data.event === "installation_model_complete") {
    cachedModels.add(data.model_id);
    showModelStep(data.model_id, `Ready: ${data.model_id}`, true);
    byId("readiness-time").textContent = `${data.model_id} completed in ${seconds(data.model_seconds)} · ${seconds(data.elapsed_seconds)} total`;
  } else if (data.event === "installation_complete") {
    installingModels = false;
    setupCompletionVisible = true;
    byId("readiness-status").textContent = "Ready";
    byId("readiness-status").classList.add("ready");
    byId("readiness-summary").textContent = "Required models are installed.";
    byId("readiness-time").textContent = `Setup completed in ${seconds(data.elapsed_seconds)}.`;
    updateDownloadMeter(100);
    setBusy(false);
  } else if (data.event === "settings") {
    showSettings(data);
  } else if (data.event === "projects") {
    renderSavedProjects(data.projects || []);
    renderSidebarProjects(savedProjects, openProjectPath);
  } else if (data.event === "conversation_delete_started") {
    const button = [...document.querySelectorAll(".conversation-item")]
      .find((item) => item.dataset.conversationId === data.conversation_id);
    button?.closest(".conversation-row")?.remove();
    byId("activity-text").textContent = "Conversation removed. Preserving its trace and opening the next chat…";
    byId("activity-detail").textContent = "The archived trace remains in logs/traces/.deleted/.";
  } else if (data.event === "preview") {
    receiveSourcePreview(data);
  } else if (data.event === "status") {
    setBusy(true, data.message);
  } else if (data.event === "answer_delta") {
    appendAnswerText(data.text || "");
  } else if (data.event === "answer_activity") {
    // The core emits exactly the activities persisted with the turn.
    // Phase messages update status, but must not invent timeline rows.
    markTimelineStep(data);
    queueAnswerStage(`activity:${data.index}`, data.label);
  } else if (data.event === "answer_phase") {
    activity.classList.add("answer-progress");
    if (data.phase === ANSWER_PHASE_ROUTING) {
      byId("activity-text").textContent = "Identifying what the question asks for";
      byId("activity-detail").textContent = "";
    } else if (data.phase === ANSWER_PHASE_ROUTED) {
      byId("activity-text").textContent = "Selecting conversation context";
      byId("activity-detail").textContent = "";
    } else if (data.phase === ENGINE_PHASE_LOADING_MODEL) {
      const name = String(data.model_id || "the model").split("/").pop();
      byId("activity-text").textContent = `Loading ${name}`;
      byId("activity-detail").textContent = "";
    } else if (data.phase === ANSWER_PHASE_RETRIEVING) {
      byId("activity-text").textContent = data.message || "Searching project evidence";
      byId("activity-detail").textContent = "";
    } else if (data.phase === ANSWER_PHASE_MEMORY_RETRIEVING
        || data.phase === ANSWER_PHASE_MEMORY_READY) {
      byId("activity-text").textContent = data.message || "Retrieving conversation memories";
      byId("activity-detail").textContent = "";
    } else if (data.phase === ANSWER_PHASE_PROCESSING && data.choice) {
      showToolChoice(data.choice);
    } else if (data.phase === ANSWER_PHASE_PROCESSING && data.plan) {
      showToolPlan(data.plan);
    } else if (data.phase === ANSWER_PHASE_PROCESSING) {
      byId("activity-text").textContent = data.message || "Working";
      byId("activity-detail").textContent = "";
    } else if (data.phase === ANSWER_PHASE_EVIDENCE_READY) {
      byId("activity-text").textContent = data.message || "Preparing answer";
      byId("activity-detail").textContent = "";
    } else if (data.phase === ANSWER_PHASE_GENERATING) {
      byId("activity-text").textContent = data.message || "Generating answer";
      byId("activity-detail").textContent = "";
    } else if (data.phase === ANSWER_PHASE_SAVING) {
      byId("activity-text").textContent = data.message || "Saving conversation";
      byId("activity-detail").textContent = "";
    } else if (data.phase === ANSWER_PHASE_COMPLETED) {
      stopPhaseAnimation();
      byId("activity-text").textContent = data.message || "Answer ready";
      byId("activity-detail").textContent = "";
    }
  } else if (data.event === "model_download_started") {
    byId("model-download-status").textContent = `Downloading ${data.model_id}…`;
  } else if (data.event === "model_download_progress") {
    const progress = downloadProgress(data);
    byId("model-download-status").textContent = `${data.model_id} · ${progress.text}`;
    byId("activity-percent").textContent = progress.percent == null
      ? "Connecting…"
      : `${progress.percent.toFixed(1)}% downloaded`;
    byId("activity-text").textContent = `Downloading ${data.model_id}`;
    byId("activity-detail").textContent = progress.text;
  } else if (data.event === "models_applied") {
    applyingModels = false;
    cachedModels = new Set(data.cached_models);
    modelRoles = data.model_roles;
    thinkingSwitches = data.thinking_switches;
    savedLevels = data.effort_levels;
    savedRouters = data.router_models;
    savedDepth = data.search_depth;
    profile = data.profile;
    byId("query-format").value = profile.query_format;
    showModelFields();
    modelsBaseline = currentModelSettings();
    byId("model-download-status").textContent = "Saved in profile.ini. The next answer uses it.";
    setBusy(false);
    renderModelsPanel();
    if (closeAfterModelsApply) hideModels();
    closeAfterModelsApply = false;
  } else if (data.event === "model_generation_settings") {
    globalThis.kilinModelGenerationPanel?.accept(data);
  } else if (data.event === "answer_settings_saved") {
    answerSettingsSaved(data);
    globalThis.kilinModelGenerationPanel?.refreshIfOpen();
  } else if (data.event === "answer_settings_failed") {
    answerSettingsFailed(data);
    globalThis.kilinModelGenerationPanel?.refreshIfOpen();
  } else if (data.event === "source_cards_applied"
      || data.event === "source_cards_regenerated") {
    applyingSourceCards = false;
    if (data.source_cards) showSourceCardSettings(data.source_cards);
    showSourceCardSummary(data.source_card_summary);
    byId("source-card-progress").textContent = "Card indexing complete.";
    byId("model-download-status").textContent =
      data.event === "source_cards_applied"
        ? "Saved source-card settings in profile.ini."
        : "Source cards regenerated; other indexes unchanged.";
    setBusy(false);
  } else if (data.event === "indexing_applied") {
    applyingIndexing = false;
    profile = data.profile;
    showIndexingFields();
    byId("model-download-status").textContent = "Saved in profile.ini and the index is rebuilt. The next answer uses it.";
    setBusy(false);
  } else if (data.event === "model_downloaded") {
    cachedModels.add(data.model_id);
    thinkingSwitches = data.thinking_switches || thinkingSwitches;
    downloadingModel = null;
    byId("cancel-model-download").classList.add("hidden");
    byId("model-download-status").textContent = `${data.model_id} downloaded in ${seconds(data.elapsed_seconds || 0)}.`;
    if (!applyingModels) setBusy(false);
    refreshModelStatus();
    if (!byId("models-panel").classList.contains("hidden")) renderModelsPanel();
  } else if (data.event === "usage_progress") {
    if (pendingTurn) {
      pendingTurn.usage = { input_tokens: data.input_tokens, output_tokens: data.output_tokens };
      paintPendingTurn();
      renderUsage();
    }
  } else if (data.event === "progress") {
    showProgress(data);
  } else if (data.event === "opened") {
    finishStopping();
    reading = null;
    // An error from an earlier attempt no longer applies to this project.
    clearError();
    usageTotals = data.usage || usageTotals;
    renderUsage();
    ready = true;
    if (data.pdf_ocr) pdfOcrStatus = data.pdf_ocr;
    if (data.profile) {
      profile = data.profile;
      byId("query-format").value = profile.query_format;
      savedLevels = data.effort_levels || savedLevels;
      savedRouters = data.router_models || savedRouters;
      savedDepth = data.search_depth || savedDepth;
      // Settings shows this project's own values, never start-screen edits.
      byId("backend").value = profile.backend;
      showIndexingFields();
      showModelFields();
      if (data.source_cards) showSourceCardSettings(data.source_cards);
    }
    showSourceCardSummary(data.source_card_summary);
    byId("source-card-progress").textContent = "";
    activeProjectTypeId = data.type_id;
    // Reopening the same project need not discard a queued save that has
    // not yet been acknowledged. A different project starts fresh.
    const keepPendingAnswers = openProjectPath === data.project
      && Boolean(answerSettingsSave.pending);
    // Set before the lists are drawn: chats keep their order per project.
    if (openProjectPath !== data.project) {
      projectBehaviorData = null;
      behaviorSave.pending = null;
      feedbackData = { project: "", revision: "", entries: {} };
      feedbackSave.pending = null;
      memoryMessagePage = null;
      memoryMessagesRequestedOffset = 0;
      memoryExcludeSave.pending = null;
      memoryIndexState = null;
      memorySyncPending = false;
      memoryNavigation = null;
      displayedMemoryProject = "";
      displayedMemoryRevision = "";
    }
    const pending = pendingSourceQuestions?.project === data.project
      ? pendingSourceQuestions : null;
    sourceQuestions = pending?.questions || [];
    sourceWelcome = pending?.welcome || [];
    pendingSourceQuestions = null;
    openProjectPath = data.project;
    globalThis.kilinSourceOrganizationPanel?.opened(data.project, data.source_organization);
    projectPresentation = data.behavior_presentation || null;
    requestProjectBehavior();
    messageAttachments = [];
    renderAttachments();
    clearSelectedSources();
    setup.classList.add("hidden");
    chat.classList.remove("hidden");
    shell.classList.add("chat-open");
    byId("conversations-panel").classList.remove("hidden");
    showConversations(true);
    conversation.replaceChildren();
    clearReferences();
    globalThis.kilinOutlinePanel?.opened(data.turns.length);
    globalThis.kilinOverviewPage?.hide();
    renderConversations(data);
    const used = addTurns(data.turns);
    restoreStoppedTurn();
    // A stopped first answer stays on screen instead of the welcome.
    if (!conversation.children.length) renderConversationEmpty();
    byId("workspace-location").textContent = data.project;
    renderSidebarProjects(savedProjects, openProjectPath);
    // A renamed project keeps Settings open: show its new name.
    showProjectSettings();
    if (bridge) bridge.listSavedProjects("");
    skippedSourceFormats = new Set(data.skipped_source_formats || []);
    sourceReadFailures = data.source_read_failures || [];
    renderWorkspace(data.workspace_files);
    // Open by default, unless the user closed the panel.
    showWorkspace(sidePanelChoice ?? true);
    savedLLMOverrides = data.llm_settings || {};
    if (!keepPendingAnswers) resetAnswerSettings(data);
    // The open project now owns its Answers settings.
    answerSettingsEdited = false;
    updateChatSummary(used);
    updateFloatingHeader();
    setBusy(false);
    requestMemoryState();
    // The attached files are now in sources and indexed.
    if (attachedAsk) {
      const ask = attachedAsk;
      attachedAsk = null;
      sendQuestion(ask);
    }
    globalThis.kilinSourceOrganizationPanel?.promptNewPending();
  } else if (data.event === "question_suggestions") {
    const questions = (data.questions || []).filter((item) => item?.question);
    const welcome = (data.welcome || []).filter((text) => typeof text === "string" && text);
    if (data.project === openProjectPath) {
      sourceQuestions = questions;
      sourceWelcome = welcome;
      if (conversation.querySelector(".conversation-empty")) renderConversationEmpty();
    }
    pendingSourceQuestions = { project: data.project, questions, welcome };
  } else if (data.event === "conversation_opened") {
    finishStopping();
    reading = null;
    unreadConversations.delete(data.active_conversation_id);
    // An error from an earlier attempt no longer applies to this conversation.
    clearError();
    usageTotals = data.usage || usageTotals;
    renderUsage();
    stopPhaseAnimation();
    resetAnswerStages();
    clearInterval(answerTimer);
    answerTimer = null;
    pendingTurn = null;
    messageAttachments = [];
    renderAttachments();
    conversation.replaceChildren();
    clearReferences();
    globalThis.kilinOutlinePanel?.opened(data.turns.length);
    globalThis.kilinOverviewPage?.hide();
    renderConversations(data);
    if (data.workspace_files) renderWorkspace(data.workspace_files);
    const used = addTurns(data.turns);
    restoreStoppedTurn();
    // A stopped first answer stays on screen instead of the welcome.
    if (!conversation.children.length) renderConversationEmpty();
    if (!answerSettingsSave.pending) resetAnswerSettings(data);
    // The open project now owns its Answers settings.
    answerSettingsEdited = false;
    updateChatSummary(used);
    updateFloatingHeader();
    setBusy(false);
    highlightMemoryOrigin();
    requestMemoryState();
    if (branchDraft) {
      // A branch from a question: edit it and send it again.
      setQuestionDraft(branchDraft);
      byId("question").focus();
    }
    branchDraft = null;
  } else if (data.event === "conversations") {
    renderConversations(data);
    if (data.workspace_files) renderWorkspace(data.workspace_files);
    // The title of a new chat can arrive after the next question was sent.
    if (!pendingTurn) setBusy(false);
    bridge?.requestMemoryStatus(openProjectPath);
  } else if (data.event === "reference_preview") {
    renderSourcePreview(data);
  } else if (data.event === "reference_error") {
    if (matchesReference(data)) {
      activeReference.note.textContent = data.message;
    }
  } else if (data.event === "source_changes") {
    showSourceSync(data);
  } else if (data.event === "projects_folder") {
    showProjectsFolder(data);
  } else if (data.event === "projects_folder_cancelled") {
    finishProjectsFolderSwitch();
  } else if (data.event === "projects_folder_failed") {
    finishProjectsFolderSwitch(data.message);
  } else if (data.event === "sources_checked") {
    if (attachedAsk) return addAttachedSources(data);
    setBusy(false);
    showSourceAdd(data);
  } else if (data.event === "folder_changed") {
    renderWorkspace(data.workspace_files);
    setBusy(false);
  } else if (data.event === "sources_synchronized") {
    if (data.project !== openProjectPath) return;
    skippedSourceFormats = new Set(data.skipped_source_formats || []);
    sourceReadFailures = data.source_read_failures || [];
    renderWorkspace(data.workspace_files);
  } else if (data.event === "answered") {
    if (data.skipped_source_formats) {
      skippedSourceFormats = new Set(data.skipped_source_formats);
    }
    if (data.source_read_failures) sourceReadFailures = data.source_read_failures;
    if (data.usage) usageTotals = data.usage;
    if (!reading && data.revision) globalThis.kilinRemembered?.show(data);
    completeAfterAnswerStages(data.turn);
    renderUsage();
    if (data.workspace_files) renderWorkspace(data.workspace_files);
    // The core copied the marks of a question that was answered again.
    if (data.turn.parameters?.replaces_turn_uuid) requestMemoryState();
    else bridge?.requestMemoryStatus(openProjectPath);
  } else if (data.event === "outline") {
    globalThis.kilinOutlinePanel?.receive(data);
  } else if (data.event === "project_overview") {
    globalThis.kilinOverviewPage?.receive(data);
  } else if (data.event === "remembered") {
    globalThis.kilinOverviewPage?.changed(data);
    globalThis.kilinRemembered?.changed(data);
  } else if (data.event === "regeneration") {
    receiveRegeneration(data);
  } else if (data.event === "project_behavior") {
    renderProjectBehavior(data);
  } else if (data.event === "conversation_feedback") {
    receiveFeedback(data);
  } else if (data.event === "message_feedback") {
    receiveFeedbackSave(data);
  } else if (data.event === "memory_messages") {
    receiveMemoryMessages(data);
  } else if (data.event === "memory_summaries") {
    receiveMemorySummaries(data);
  } else if (data.event === "memory_exclusion") {
    receiveMemoryExclusion(data);
  } else if (data.event === "memory_status") {
    receiveMemoryStatus(data);
  } else if (data.event === "memory_sync_started") {
    if (data.project === openProjectPath) {
      byId("memory-index-status").textContent = "Updating conversation memory…";
    }
  } else if (data.event === "memory_synced") {
    if (data.project === openProjectPath) {
      memorySyncPending = false;
      setBusy(false);
      byId("memory-index-status").textContent = data.changed
        ? `Updated conversation memory; ${data.embedded_count} new embeddings.`
        : "Conversation memory is already current.";
    }
  } else if (data.event === "memory_sync_failed") {
    if (data.project === openProjectPath) {
      memorySyncPending = false;
      setBusy(false);
      byId("memory-index-status").textContent = data.message;
      byId("memory-index-status").classList.add("tool-error");
    }
  } else if (data.event === "settings_info") {
    settingsCatalog = data.catalog;
    applySettingsHelp(document);
  } else if (data.event === "settings_info_failed") {
    console.warn("Could not load settings explanations:", data.message);
  } else if (data.event === "tool_settings") {
    renderToolSettings(data);
  } else if (data.event === "conversation_viewed") {
    if (reading?.id === data.conversation_id) showReadConversation(data.turns, data.outline);
  } else if (data.event === "answer_cancelled") {
    // Stopped cleanly: nothing was saved, and the project stays open.
    resumeAfterStop = false;
    if (data.usage) usageTotals = data.usage;
    renderUsage();
    finishStopping();
    // The stopped answer is already on screen; there is no restart to
    // show it again after.
    stoppedTurn = null;
    restoreUnansweredQuestion();
    setBusy(false);
  } else if (data.event === "stopped") {
    globalThis.kilinModelGenerationPanel?.interrupted();
    if (answerSettingsSave.pending) answerSettingsSave.uncertain = true;
    answerSettingsSave.pending = null;
    answerSettingsSave.queued = null;
    restoreUnansweredQuestion();
    setupCompletionVisible = false;
    byId("readiness-meter").classList.add("hidden");
    byId("readiness-meter").classList.remove("indeterminate");
    if (downloadingModel) {
      byId("model-download-status").textContent = "Download stopped. Reopen Models to check what is cached.";
      downloadingModel = null;
      byId("cancel-model-download").classList.add("hidden");
    }
    if (installingModels) {
      // Check again what is installed; setup stays open until it is done.
      installingModels = false;
      showSetupLock();
      bridge?.requestReadiness();
    }
    if (resumeAfterStop) {
      resumeAfterStop = false;
      resetAnswerStages();
      ready = false;
      // The answer keeps showing "Stopping…" while the project reopens; the
      // reopening steps stay hidden, as during the answer.
      setBusy(true, "Reopening the chat after Stop…");
      bridge.resumeProjectConversation(openProjectPath, activeConversationId);
      return;
    }
    leaveProjectView();
    // Stop preserves any committed or nonempty project directory.
    const preservedProjects = data.preserved_projects || [];
    if (preservedProjects.length) {
      const locations = preservedProjects.join(", ");
      error.textContent = `Project files were kept at: ${locations}. `
        + "Reopen a completed project or inspect an unfinished folder "
        + "before removing it.";
      error.classList.remove("hidden");
    }
    setBusy(false);
    bridge.requestSettings(byId("type-id").value, "");
    if (data.removed_projects?.length || preservedProjects.length) {
      bridge.listSavedProjects("");
    }
  } else if (data.event === "backend_failed") {
    globalThis.kilinModelGenerationPanel?.interrupted();
    answerSettingsSave.pending = null;
    answerSettingsSave.queued = null;
    answerSettingsSave.uncertain = true;
    leaveProjectView();
    showError(data.message, data.trace_path || activeTracePath);
  } else if (data.event === "backend_restarted") {
    globalThis.kilinModelGenerationPanel?.interrupted();
    answerSettingsSave.pending = null;
    answerSettingsSave.queued = null;
    answerSettingsSave.uncertain = true;
    restoreUnansweredQuestion();
    const reopenProject = ready && openProjectPath && activeConversationId;
    error.classList.add("hidden");
    setupCompletionVisible = true;
    byId("readiness-time").textContent = data.message;
    byId("model-download-status").textContent = data.message;
    downloadingModel = null;
    byId("cancel-model-download").classList.add("hidden");
    ready = false;
    setBusy(false);
    bridge.requestSettings(byId("type-id").value, "");
    bridge.requestReadiness();
    if (reopenProject) {
      setBusy(true, "Reopening the project after backend recovery…");
      bridge.resumeProjectConversation(openProjectPath, activeConversationId);
    }
    globalThis.kilinVersionPanel?.invalidate();
  } else if (data.event === "workspace_conflict") {
    // Creation never reuses a project; opening one is a separate decision.
    setBusy(false);
    error.textContent = data.message;
    error.classList.remove("hidden");
    const asking = data.existing_project
      ? askKilin("Open the existing project?",
        `A project already exists at ${data.workspace}. KíLín opens it without the new sources and settings; Cancel to choose another place.`,
        "Open project")
      : Promise.resolve(false);
    asking.then((resume) => {
      if (resume) {
        setBusy(true, "Opening the existing project...");
        bridge.resumeProject(data.workspace);
      } else {
        openModels();
        byId("workspace-path").focus();
      }
    });
  } else if (data.event === "error") {
    if (data.source_import_warning) {
      // The opened event already published the usable index.
      error.textContent = data.message;
      error.classList.remove("hidden");
      return;
    }
    if (data.source_preview_failed) {
      discardFailedPreview(data.failed_sources || [], true);
      renderPreview();
    }
    // A transport failure may not have a correlated plugin reply. Do not
    // retry a mutation; allow an explicit inventory refresh instead.
    if (globalThis.kilinPluginPanel?.request) globalThis.kilinPluginPanel.interrupted(false);
    if (globalThis.kilinVersionPanel?.request) globalThis.kilinVersionPanel.interrupted();
    globalThis.kilinSourceOrganizationPanel?.transportFailed(data.message);
    // A failed switch may already have released the previous session.
    // Do not show its stale conversation or claim it is still active.
    if (data.resume_released) returnToLaunch();
    if (typeof applyingSourceCards !== "undefined" && applyingSourceCards) {
      applyingSourceCards = false;
      if (sourceCardSettings) showSourceCardSettings(sourceCardSettings);
    }
    if (applyingIndexing) {
      // Not saved: show the settings still in effect.
      applyingIndexing = false;
      showIndexingFields();
    }
    if (data.pending_choice === true) {
      // The engine rejected an unrelated command, not this answer.
      // It is still waiting; preserve the controls and busy state.
      error.textContent = data.message;
      error.classList.remove("hidden");
      pendingTurn?.prompt?.querySelector("button")?.focus({ preventScroll: true });
      return;
    }
    if (attachedAsk) {
      // Adding the attached files failed: give the question back.
      setQuestionDraft(attachedAsk.question);
      setQuestionSeed(attachedAsk.seed);
      messageAttachments = attachedAsk.attachments;
      attachedAsk = null;
      renderAttachments();
    }
    branchDraft = null;
    showError(data.message, data.trace_path || activeTracePath);
  }
}

// UI handlers validate user input before issuing bridge commands.
byId("reload-project-behavior").addEventListener(
  "click", () => requestProjectBehavior(true),
);
byId("save-index-capabilities").addEventListener(
  "click", () => saveIndexCapabilities(),
);
byId("reset-index-capabilities").addEventListener(
  "click", () => saveIndexCapabilities(true),
);
byId("save-memory-policy").addEventListener(
  "click", () => saveMemoryPolicy(),
);
byId("reset-memory-policy").addEventListener(
  "click", () => saveMemoryPolicy(true),
);
byId("sync-memory-index").addEventListener("click", syncMemoryIndex);
byId("memory-previous").addEventListener("click", () => {
  requestMemoryMessages(Math.max(0, memoryMessagesRequestedOffset - 100));
});
byId("memory-next").addEventListener("click", () => {
  requestMemoryMessages(memoryMessagesRequestedOffset + 100);
});
byId("browse-workspace").addEventListener("click", () => changeProjectsFolder(false));
byId("default-workspace").addEventListener("click", () => changeProjectsFolder(true));
byId("confirm-workspace").addEventListener("click", () => {
  if (!bridge || busy) return;
  if (ready) return changeProjectsFolder(false);
  clearSetupReminder();
  // The engine restarts with the confirmed folder, then setup is rechecked.
  switchingProjectsFolder = true;
  setBusy(true, "Confirming the projects folder…");
  bridge.confirmProjectsFolder();
});
byId("terms-agree").addEventListener("change", () => {
  if (byId("terms-agree").checked) byId("welcome-hint").classList.add("hidden");
  showSetupConfirmations();
});
byId("accept-terms").addEventListener("click", () => {
  if (termsAccepted) return byId("welcome").close();
  if (acceptingTerms || !bridge || !termsVersion || !byId("terms-agree").checked) return;
  // Only the Qt write acknowledgement permits closing the dialog.
  acceptingTerms = true;
  pendingTermsVersion = termsVersion;
  setWelcomeError("");
  showSetupConfirmations();
  bridge.acceptTerms(pendingTermsVersion);
});
// Escape cannot skip the terms before they are accepted. The browser may
// close a dialog opened without a click despite a cancelled "cancel", so
// Escape is stopped first and a dialog closed anyway is reopened.
byId("welcome").addEventListener("keydown", (event) => {
  if (event.key !== "Escape" || termsAccepted) return;
  event.preventDefault();
  remindWelcome();
});
byId("welcome").addEventListener("cancel", (event) => {
  if (termsAccepted) return;
  event.preventDefault();
  remindWelcome();
});
byId("welcome").addEventListener("close", () => {
  if (termsAccepted || !termsVersion) return;
  byId("welcome").showModal();
  remindWelcome();
});
byId("view-terms").addEventListener("click", showWelcome);
for (const link of document.querySelectorAll("#welcome .external-link")) {
  // Opened by the system browser, never inside KíLín.
  link.addEventListener("click", () => bridge?.openExternalLink(link.dataset.url));
}
byId("project-title").addEventListener("change", renameProjectFromSettings);
byId("project-title").addEventListener("keydown", (event) => {
  if (event.key === "Enter") { event.preventDefault(); event.target.blur(); }
  if (event.key === "Escape") {
    // Escape puts the name back; it does not close Settings here.
    event.preventDefault();
    event.stopPropagation();
    event.target.value = projectName(openProjectPath);
    event.target.blur();
  }
});
byId("delete-project").addEventListener("click", deleteOpenProject);
// Enter or leaving the field saves an open project's indexing settings;
// the number arrows only edit, so each click does not start a rebuild.
for (const id of ["extensions", "max-file-bytes", "target-tokens", "max-tokens", "overlap-tokens"]) {
  saveOnEnter(byId(id), saveIndexingEdits);
}
byId("pdf-ocr-open-details").addEventListener("click", () => {
  showSettingsTab("indexing");
  openModels();
  byId("pdf-ocr-details").open = true;
});
byId("extensions").addEventListener("input", showPdfOcrFields);
rememberValue(byId("pdf-ocr-mode"));
byId("pdf-ocr-mode").addEventListener("change", async (event) => {
  await saveIndexingEdits(event);
  showPdfOcrFields();
});
const dropZone = byId("drop-zone");
dropZone.addEventListener("click", () => bridge?.chooseSources());
dropZone.addEventListener("dragover", (event) => { event.preventDefault(); dropZone.classList.add("drag-over"); });
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropZone.classList.remove("drag-over");
  const paths = Array.from(event.dataTransfer.files, (file) => file.path).filter(Boolean);
  addSources(paths);
});
byId("stop").addEventListener("click", () => {
  if (!busy || !bridge) return;
  if (globalThis.kilinPluginPanel?.blocking() && ready && activeConversationId) {
    // Preserve the open conversation if a plugin validation is interrupted.
    resumeAfterStop = true;
  }
  byId("stop").disabled = true;
  byId("activity-text").textContent = "Stopping…";
  bridge.stopOperation();
});
byId("send").addEventListener("click", (event) => {
  if (!busy || !ready || !bridge || !activity.classList.contains("answer-progress")) return;
  event.preventDefault();
  resumeAfterStop = true;
  byId("send").disabled = true;
  // The button spins until KíLín is ready again, so Stop never looks frozen.
  byId("send").classList.add("waiting");
  byId("activity-text").textContent = "Stopping generation…";
  if (pendingTurn) {
    pendingTurn.elapsedMs ??= performance.now() - pendingTurn.started;
    // "Stopping…" shows once, in the summary line; the phase lines go.
    resetAnswerStages();
    pendingTurn.label.closest(".answer-phase-header")?.remove();
    pendingTurn.detail.remove();
    pendingTurn.stopping = true;
    paintPendingTurn();
  }
  // The engine ends the answer and stays loaded (answer_cancelled); only an
  // engine that does not respond is restarted (stopped).
  bridge.cancelAnswer();
});
byId("open-models").addEventListener("click", openModels);
byId("models-hint-button").addEventListener("click", openModels);
byId("close-models").addEventListener("click", closeModels);
for (const tab of document.querySelectorAll(".settings-tab")) {
  tab.addEventListener("click", () => { clearSettingsStatus(); showSettingsTab(tab.dataset.tab); });
  tab.addEventListener("keydown", (event) => {
    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
    event.preventDefault();
    const tabs = [...document.querySelectorAll(".settings-tab")];
    const index = tabs.indexOf(tab);
    const next = event.key === "Home" ? 0 : event.key === "End" ? tabs.length - 1
      : (index + (event.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length;
    showSettingsTab(tabs[next].dataset.tab);
    tabs[next].focus();
  });
}
showSettingsTab(settingsTab);
byId("models-panel").addEventListener("click", (event) => {
  if (event.target === byId("models-panel")) closeModels();
});
byId("install-required").addEventListener("click", () => {
  if (!bridge) return;
  // While the required models download, this button stops them.
  if (installingModels) {
    byId("install-required").disabled = true;
    byId("install-required").textContent = "Stopping…";
    bridge.stopOperation();
    return;
  }
  if (busy) return;
  setBusy(true, "Checking required models…");
  bridge.installRequiredModels();
});
byId("use-installed").addEventListener("click", () => {
  if (busy || !bridge) return;
  setBusy(true, "Switching to installed models…");
  bridge.useInstalledModels();
});
byId("cancel-model-download").addEventListener("click", () => {
  if (downloadingModel) bridge?.stopOperation();
});
byId("project-form").addEventListener("submit", (event) => {
  event.preventDefault();
  if (busy || !bridge || needsNewProjectSetup()) return;
  if (!byId("type-id").value) return showError("No project types are available.");
  if (!profile) return showError("Settings are still loading. Try again in a moment.");
  if (!installedBackends[activeBackend]) {
    openModels();
    byId("model-download-status").textContent = `Install the ${activeBackend.toUpperCase()} packages before preparing this project.`;
    return;
  }
  for (const [field, role] of [["chat-model", "chat"], ["embedding-model", "embedding"]]) {
    const chosen = modelChoices.find((choice) => choice.model_id === byId(field).value.trim());
    if (chosen && !compatibleChoices(role).includes(chosen)) {
      openModels();
      return showError(`The selected ${role} model does not match the backend or embedding query format.`);
    }
  }
  const localModel = (id) => cachedModels.has(id)
    || id.startsWith("/") || id.startsWith(".") || /^[A-Za-z]:[\\/]/.test(id);
  if (![byId("chat-model").value.trim(), byId("embedding-model").value.trim()].every(localModel)) {
    openModels();
    byId("model-download-status").textContent = "Download the selected models in Settings before preparing the project.";
    return;
  }
  if (profile.ocr_mode) {
    const problem = indexingProblem();
    if (problem) {
      openModels();
      return showError(problem);
    }
  }
  const cardProblem = sourceCardProblem();
  if (cardProblem) {
    openModels();
    return showError(cardProblem);
  }
  const selected = Object.fromEntries(
    selectedSources.map((path) => [path, [...(checkedFiles.get(path) || [])]]),
  );
  const included = selectedSources.filter((path) => selected[path].length);
  if (selectedSources.length && !included.length) return showError("Select at least one file.");
  error.classList.add("hidden");
  // A name set in Settings names the project. Without one, the core
  // allocates a free source-derived or "new-project" directory atomically.
  const name = byId("project-title").value.trim();
  if (/[\\/]/.test(name) || name.startsWith(".")) {
    return showError("A project name cannot start with a dot or contain / or \\.");
  }
  if (savedProjects.some((project) => project.name === name)) {
    return showError(`A project named ${name} already exists. Choose another name in Settings.`);
  }
  const destination = name ? projectPath(name) : "";
  setBusy(true, "Opening project…");
  requestAnimationFrame(() => activity.scrollIntoView({ block: "nearest" }));
  bridge.openProject(
    JSON.stringify(included), byId("type-id").value, destination,
    JSON.stringify(selected), JSON.stringify(collectSettings()),
  );
});
/**
 * Check the settings of the question box before they are used for an answer.
 *
 * Settings that are not saved yet are saved first, and nothing is asked.
 *
 * @returns The project's confirmed answer settings (``settings``), the chosen
 *   level and search depth (``effort``) and the typed ``seed``; or null after
 *   explaining what is missing.
 */
function questionSettings() {
  if (answerSettingsSave.pending || answerSettingsSave.uncertain) {
    error.textContent = answerSettingsSave.uncertain
      ? "Reopen the project to verify its answer settings before asking."
      : "Answer settings are still saving. Try again after they are confirmed.";
    error.classList.remove("hidden");
    return null;
  }
  error.classList.add("hidden");
  const temperature = Number(byId("temperature").value);
  if (!byId("temperature").value.trim() || !Number.isFinite(temperature)
      || temperature < 0 || temperature > 2) {
    showError("Choose a temperature between zero and two.");
    return null;
  }
  const answerTokens = byId("max-new-tokens").value.trim();
  const maxNewTokens = answerTokens ? Number(answerTokens) : null;
  if (answerTokens && (!Number.isInteger(maxNewTokens) || maxNewTokens < 1)) {
    showError("Choose a positive answer-token limit or leave it blank.");
    return null;
  }
  const seed = byId("effort-seed").value.trim();
  if (seedProblem(seed)) {
    showError(seedProblem(seed));
    return null;
  }
  const thinking = byId("thinking").checked;
  const answerSettings = {
    ...confirmedAnswerSettings(), temperature, max_new_tokens: maxNewTokens, thinking,
    [thinking ? "thinking_temperature" : "nonthinking_temperature"]: temperature,
  };
  // An input can still contain a draft when Submit fires before Change.
  // Never let ask() persist that draft as a side effect of answering.
  if (!sameAnswerSettings(answerSettings, confirmedAnswerSettings())) {
    queueAnswerSettings(answerSettings);
    error.textContent = "Saving answer settings. Try again after confirmation.";
    error.classList.remove("hidden");
    return null;
  }
  const settings = confirmedAnswerSettings();
  // The project's seed is no setting of the question.
  delete settings.seed;
  return {
    settings, seed,
    effort: JSON.stringify({ model: selectedModelLevel, search_depth: selectedDepthStep }),
  };
}

byId("question-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const question = byId("question").value.trim();
  if (!question || busy || !ready) return;
  const chosen = questionSettings();
  if (!chosen) return;
  setQuestionDraft("");
  setQuestionSeed("");
  // A question goes to the chat the engine has open.
  returnToAnswer();
  const ask = {
    question, attachments: messageAttachments, files: [], leftOut: [], ...chosen,
  };
  messageAttachments = [];
  renderAttachments();
  if (!ask.attachments.length) return sendQuestion(ask);
  // Copy attached files into sources first, so the answer can search them.
  attachedAsk = ask;
  setBusy(true, "Adding the attached files to sources…");
  bridge.checkProjectSources(JSON.stringify(ask.attachments));
});

/**
 * Show the projects folder in Settings; after a switch, list its projects.
 *
 * @param data The ``projects_folder`` event: ``folder`` in use, ``saved``
 *   choice ("" for the default), and whether that choice is ``missing``.
 */
function showProjectsFolder(data) {
  projectsFolderInfo = data;
  byId("workspace-path").value = data.folder;
  byId("workspace-path").title = data.folder;
  showProjectSettings();
  if (!switchingProjectsFolder) return;
  // The engine restarted with the new folder: list the projects there.
  switchingProjectsFolder = false;
  setBusy(false);
  bridge.requestSettings(byId("type-id").value, "");
  bridge.requestReadiness();
  refreshSavedProject();
}

/**
 * Show what Settings can change: the backend and projects folder, in KíLín
 * setup, only on the start screen (disabled with a project open); Delete
 * only with a project open.
 */
function showProjectSettings() {
  // The buttons always show; they are disabled while a project is open,
  // and Use default also while the default folder is in use.
  const why = ready ? "Change it from the start screen." : "";
  byId("browse-workspace").disabled = ready;
  // Also disabled while the standard folder is the one saved; without a
  // saved folder, Confirm projects folder confirms the one in use.
  byId("default-workspace").disabled = ready || !projectsFolderInfo?.saved
    || projectsFolderInfo.saved === projectsFolderInfo.standard;
  byId("browse-workspace").title = why;
  byId("default-workspace").title = why;
  // A note only when the chosen folder is missing.
  const missing = Boolean(projectsFolderInfo?.missing);
  byId("workspace-note").textContent = missing
    ? `${projectsFolderInfo.saved} is not available, so KíLín uses the default folder.`
    : "";
  byId("workspace-note").classList.toggle("hidden", !missing);
  showSetupConfirmations();
  // An open project keeps the backend it was made with.
  byId("backend").title = ready ? "Set when the project was created." : "";
  // On the start screen the name is for the next new project.
  byId("delete-project").classList.toggle("hidden", !ready);
  if (ready) byId("project-title").value = projectName(openProjectPath);
}

/**
 * Return a project's name: the last part of its folder path.
 *
 * @param path The project folder.
 * @returns Name, or empty for an empty path.
 */
function projectName(path) {
  return path.split(/[\\/]/).filter(Boolean).pop() || "";
}

/**
 * Rename the open project from Settings: Enter or leaving the field saves,
 * Escape puts the name back.
 */
function renameProjectFromSettings() {
  const input = byId("project-title");
  // On the start screen the name waits for the next new project.
  if (!ready) return;
  const current = projectName(openProjectPath);
  const name = input.value.trim();
  if (!name || name === current || busy) {
    input.value = current;
    return;
  }
  setBusy(true, "Renaming project…");
  bridge.renameProject(name);
}

/**
 * Confirm, then close the open project and move it to the deleted folder
 * in the projects folder.
 */
async function deleteOpenProject() {
  if (!bridge || !ready || busy) return;
  const folder = openProjectPath;
  const name = projectName(folder);
  if (!await askKilin(
    `Delete ${name}?`,
    "Are you sure you want to delete this project?",
    "Delete",
  )) return;
  hideModels();
  returnToLaunch();
  // Sent after closing: the engine refuses to delete an open project.
  bridge.deleteProject(folder);
}

/**
 * Return where a new project with this name goes.
 *
 * @param name Folder name of the new project.
 * @returns "<projects folder>/<name>".
 */
function projectPath(name) {
  const root = byId("workspace-path").value.replace(/[\\/]+$/, "");
  return `${root}/${name}`;
}

/**
 * Choose another projects folder, or go back to the default one.
 *
 * Qt saves the choice and restarts the engine, so this is offered only on
 * the start screen while KíLín is idle.
 *
 * @param useDefault Whether to go back to the default folder.
 */
function changeProjectsFolder(useDefault) {
  if (!bridge || busy) return;
  if (ready) {
    error.textContent = "Go back to the start screen to change the projects folder.";
    error.classList.remove("hidden");
    return;
  }
  // Set before Browse: Qt answers only once a folder is chosen.
  switchingProjectsFolder = true;
  if (!useDefault) return bridge.chooseProjectsFolder();
  setBusy(true, "Switching to the default projects folder…");
  bridge.useDefaultProjectsFolder();
}

/**
 * Restore the start screen after a cancelled or failed folder selection.
 *
 * @param message Error text, or an empty string for a cancelled chooser.
 */
function finishProjectsFolderSwitch(message = "") {
  if (switchingProjectsFolder) {
    switchingProjectsFolder = false;
    setBusy(false);
  }
  if (message) showError(message);
}

/**
 * Ask a question; attached files, already in sources, are listed under it.
 *
 * @param ask Question, its attached ``sources/`` paths (``files``), names
 *   that could not be added (``leftOut``), the answer settings, and the
 *   ``seed`` typed for this question, if any.
 */
function sendQuestion(ask) {
  if (answerSettingsSave.pending || answerSettingsSave.uncertain) {
    setQuestionDraft(ask.question);
    setQuestionSeed(ask.seed);
    messageAttachments = ask.attachments;
    renderAttachments();
    error.textContent = "Confirm answer settings before sending the question.";
    error.classList.remove("hidden");
    return;
  }
  unansweredQuestion = ask.question;
  unansweredSeed = ask.seed || "";
  answeringConversationId = activeConversationId;
  const listed = ask.files.map((path) => `- ${path}`).join("\n");
  const text = listed ? `${ask.question}\n\nAttached files:\n${listed}` : ask.question;
  const organization = globalThis.kilinSourceOrganizationPanel;
  const pendingAttachments = organization?.pendingAttachments(ask.files) || [];
  const pendingRoles = [...new Set([...pendingAttachments,
    ...(organization?.newPendingPaths?.() || [])])];
  if (pendingRoles.length) {
    // The copies are already saved. Preserve their exact paths in the
    // draft rather than silently asking before their roles are reviewed.
    unansweredQuestion = "";
    unansweredSeed = "";
    answeringConversationId = "";
    setQuestionDraft(text);
    setQuestionSeed(ask.seed);
    error.textContent = (pendingAttachments.length ? "Some attached files need source roles." : "Newly imported files need source roles.")
      + " Review their organization, then send the draft when ready."
      + (ask.leftOut.length ? ` Not added: ${ask.leftOut.join(", ")}.` : "");
    error.classList.remove("hidden");
    organization.open("pending", "", pendingRoles);
    return;
  }
  addPendingTurn(text);
  showAskingConversation(ask.question);
  setBusy(true, "Finding evidence and answering…");
  bridge.askQuestion(text, ask.effort, JSON.stringify({
    ...ask.settings, _title_question: ask.question, ...(ask.seed ? { _seed: ask.seed } : {}),
  }));
  if (ask.leftOut.length) {
    error.textContent = `KíLín could not add ${ask.leftOut.join(", ")}, so the answer does not use ${ask.leftOut.length === 1 ? "it" : "them"}.`;
    error.classList.remove("hidden");
  }
}

/**
 * Add a question's attached files to sources without the add dialog.
 *
 * Files already in sources are only referred to; the question is asked
 * when the refreshed project arrives (``opened``), or now when nothing new
 * has to be copied.
 *
 * @param check The ``sources_checked`` event for the attached paths.
 */
function addAttachedSources(check) {
  const ask = attachedAsk;
  ask.files = check.add.map((item) => `sources/${item.name}${item.kind === "folder" ? "/" : ""}`);
  ask.leftOut = [...check.files.map((file) => file.path), ...check.skipped_folders];
  if (!check.add.some((item) => item.state !== "existing")) {
    attachedAsk = null;
    return sendQuestion(ask);
  }
  setBusy(true, "Adding the attached files and updating the index…");
  bridge.addProjectSources(JSON.stringify(check.sources), "{}");
}
const questionInput = byId("question");
questionInput.addEventListener("input", resizeQuestionInput);
// Side-panel dragging also changes the input width, without a window resize.
// Ignore height-only observations to avoid a resize feedback loop.
let questionWidth = questionInput.offsetWidth;
new ResizeObserver(() => {
  const width = questionInput.offsetWidth;
  if (width === questionWidth) return;
  questionWidth = width;
  resizeQuestionInput();
}).observe(questionInput);
resizeQuestionInput();
questionInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    byId("question-form").requestSubmit();
  }
});
conversationScroll.addEventListener("scroll", updateFloatingHeader, { passive: true });
byId("overview").addEventListener("scroll", updateFloatingHeader, { passive: true });
byId("conversation-name").addEventListener("input", () => updateChatSummary());
byId("new-chat").addEventListener("click", () => openEmptyChat(""));
byId("open-overview").addEventListener("click", () => globalThis.kilinOverviewPage?.toggle());
/**
 * Send a valid edited conversation title to the backend.
 */
function commitConversationName() {
  const name = byId("conversation-name").textContent.trim();
  if (!busy && activeConversationId && name) bridge.renameConversation(activeConversationId, name);
}
for (const [id, commit] of [["conversation-name", commitConversationName]]) {
  byId(id).addEventListener("blur", commit);
  byId(id).addEventListener("keydown", (event) => {
    if (event.key === "Enter") { event.preventDefault(); event.target.blur(); }
  });
}
/**
 * Close the open project and show the start screen, where a project can be
 * resumed or created.
 */
function returnToLaunch() {
  answerSettingsSave.pending = null;
  answerSettingsSave.queued = null;
  answerSettingsSave.uncertain = false;
  bridge.closeProject();
  openProjectPath = "";
  globalThis.kilinSourceOrganizationPanel?.interrupted();
  globalThis.kilinModelGenerationPanel?.interrupted();
  projectPresentation = null;
  sourceQuestions = [];
  sourceWelcome = [];
  pendingSourceQuestions = null;
  projectBehaviorData = null;
  behaviorSave.pending = null;
  feedbackData = { project: "", revision: "", entries: {} };
  feedbackSave.pending = null;
  memoryIndexState = null;
  memorySyncPending = false;
  memoryMessagePage = null;
  memoryMessagesRequestedOffset = 0;
  memoryExcludeSave.pending = null;
  memoryNavigation = null;
  displayedMemoryProject = "";
  displayedMemoryRevision = "";
  leaveProjectView();
  clearSelectedSources();
  byId("project-title").value = "";
  showProjectSettings();
  bridge.requestSettings(byId("type-id").value, "");
  setBusy(false);
  refreshSavedProject();
}

// The logo and the Projects ＋ lead back to the start screen, where new
// projects are made; both are disabled while busy.
for (const id of ["home-logo", "new-project"]) {
  byId(id).addEventListener("click", () => {
    if (busy) return;
    byId("leave-project").showModal();
  });
}
// Each left-panel section folds, and sorts from its ⋯ menu; both choices
// are remembered on this computer.
for (const section of document.querySelectorAll(".sidebar-section")) {
  const name = section.dataset.section;
  const toggle = section.querySelector(".sidebar-section-toggle");
  const fold = (collapsed) => {
    section.classList.toggle("collapsed", collapsed);
    toggle.setAttribute("aria-expanded", String(!collapsed));
  };
  fold(sidebarPref(`${name}-collapsed`, false));
  toggle.addEventListener("click", () => {
    const collapsed = !section.classList.contains("collapsed");
    fold(collapsed);
    setSidebarPref(`${name}-collapsed`, collapsed);
  });
}
byId("sort-projects").addEventListener("click", (event) => {
  event.stopPropagation();
  showSidebarSortMenu(event.currentTarget, "projects",
    () => renderSidebarProjects(savedProjects, openProjectPath));
});
byId("sort-conversations").addEventListener("click", (event) => {
  event.stopPropagation();
  showSidebarSortMenu(event.currentTarget, "conversations",
    () => lastConversationData && renderConversations(lastConversationData));
});
byId("leave-project-cancel").addEventListener("click", () => byId("leave-project").close());
byId("kilin-ask-cancel").addEventListener("click", () => byId("kilin-ask").close("cancel"));
byId("kilin-ask-other").addEventListener("click", () => byId("kilin-ask").close("other"));
byId("kilin-ask-confirm").addEventListener("click", () => byId("kilin-ask").close("confirm"));
byId("leave-project-confirm").addEventListener("click", () => {
  byId("leave-project").close();
  if (busy) return;
  returnToLaunch();
});
byId("toggle-workspace").addEventListener("click", () => {
  chooseSidePanels(!shell.classList.contains("sidebar-open"));
});
byId("toggle-conversations").addEventListener("click", () => {
  showConversations(shell.classList.contains("conversations-hidden"));
});
byId("usage-button").addEventListener("click", (event) => {
  event.stopPropagation();
  const menu = byId("usage-menu");
  renderUsage();
  byId("effort-menu").classList.add("hidden");
  byId("effort-button").setAttribute("aria-expanded", "false");
  menu.classList.toggle("hidden");
  byId("usage-button").setAttribute("aria-expanded", String(!menu.classList.contains("hidden")));
});
byId("usage-menu").addEventListener("click", (event) => event.stopPropagation());
byId("effort-button").addEventListener("click", (event) => {
  event.stopPropagation();
  const menu = byId("effort-menu");
  // One composer menu at a time.
  byId("usage-menu").classList.add("hidden");
  byId("usage-button").setAttribute("aria-expanded", "false");
  // The project may have changed Thinking since the menu was last open.
  renderEffortPicker();
  menu.classList.toggle("hidden");
  byId("effort-button").setAttribute("aria-expanded", String(!menu.classList.contains("hidden")));
});
byId("effort-name").addEventListener("click", () => {
  const open = byId("effort-thinking").classList.toggle("hidden") === false;
  byId("effort-name").setAttribute("aria-expanded", String(open));
});
for (const input of document.querySelectorAll('input[name="effort-thinking"]')) {
  input.addEventListener("change", () => {
    // The Answers checkbox is the setting; its change listener keeps a
    // start-screen choice for the next new project.
    byId("thinking").checked = input.value === "on";
    byId("thinking").dispatchEvent(new Event("change"));
  });
}
byId("effort-temperature").addEventListener("change", () => {
  // The Answers field performs the existing validation and project save.
  byId("temperature").value = byId("effort-temperature").value;
  byId("temperature").dispatchEvent(new Event("change"));
  byId("effort-temperature").value = byId("temperature").value;
});
byId("effort-max-new-tokens").addEventListener("change", () => {
  byId("max-new-tokens").value = byId("effort-max-new-tokens").value;
  byId("max-new-tokens").dispatchEvent(new Event("change"));
  byId("effort-max-new-tokens").value = byId("max-new-tokens").value;
});
// Show on the closed menu that the next question has a seed of its own.
byId("effort-seed").addEventListener("input", renderEffortPicker);
byId("new-project-seed").addEventListener("click", () => {
  byId("project-seed").value = "";
  saveAnswerNumbers();
});
byId("effort-model-settings").addEventListener("click", () => {
  byId("effort-menu").classList.add("hidden");
  byId("effort-button").setAttribute("aria-expanded", "false");
  showSettingsTab("models");
  openModels();
  byId("model-generation-editor").open = true;
  byId("model-generation-model").focus();
});
byId("thinking").addEventListener("change", () => {
  // Both Thinking controls share the Answers setting and its save queue.
  // On the start screen the selected value belongs to the next project.
  if (ready && busy) {
    byId("thinking").checked = answerSettingsSave.queued?.thinking
      ?? answerSettingsSave.pending?.settings.thinking
      ?? savedAnswerThinking;
  } else {
    const latest = answerSettingsSave.queued || answerSettingsSave.pending?.settings
      || confirmedAnswerSettings();
    byId("temperature").value = byId("thinking").checked
      ? latest.thinking_temperature : latest.nonthinking_temperature;
    saveAnswerNumbers();
  }
  renderEffortPicker();
});
byId("effort-model-range").addEventListener("input", (event) => {
  setEffortLevel("model", event.target.value);
});
byId("effort-depth-range").addEventListener("input", (event) => {
  setEffortLevel("depth", event.target.value);
});
byId("attach-button").addEventListener("click", (event) => {
  event.stopPropagation();
  const menu = byId("attach-menu");
  menu.classList.toggle("hidden");
  byId("attach-button").setAttribute("aria-expanded", String(!menu.classList.contains("hidden")));
});
byId("attach-files").addEventListener("click", () => {
  byId("attach-menu").classList.add("hidden");
  bridge?.chooseAttachmentFiles();
});
byId("attach-folder").addEventListener("click", () => {
  byId("attach-menu").classList.add("hidden");
  bridge?.chooseAttachmentFolder();
});
byId("appearance").addEventListener("change", (event) => applyAppearance(event.target.value));
for (const id of ["thinking", "temperature", "max-new-tokens", "project-seed"]) {
  byId(id).addEventListener("change", () => { if (!ready) answerSettingsEdited = true; });
}
for (const id of ["temperature", "max-new-tokens", "project-seed"]) {
  rememberValue(byId(id));
  byId(id).addEventListener("change", saveAnswerNumbers);
}
byId("type-id").addEventListener("change", () => {
  bridge?.requestSettings(byId("type-id").value, "");
  refreshSavedProject();
});
byId("backend").addEventListener("change", () => {
  if (!ready) bridge?.setBackendPreference(byId("backend").value);
  saveModelFields();
  showModelFields();
});
document.addEventListener("click", (event) => {
  if (!event.target.closest(".effort-picker")) byId("effort-menu").classList.add("hidden");
  if (!event.target.closest(".usage-picker")) byId("usage-menu").classList.add("hidden");
  if (!event.target.closest(".attach-picker")) byId("attach-menu").classList.add("hidden");
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !byId("models-panel").classList.contains("hidden")) closeModels();
});
for (const id of ["extensions", "max-file-bytes"]) byId(id).addEventListener("change", previewSources);

byId("save-source-card-models").addEventListener(
  "click", saveSourceCardSettings,
);
byId("save-source-card-policy").addEventListener(
  "click", saveSourceCardSettings,
);
byId("regenerate-source-cards").addEventListener(
  "click", regenerateSourceCards,
);

// Attach the bridge only after Qt exposes the channel; then request state.
new QWebChannel(qt.webChannelTransport, (channel) => {
  bridge = channel.objects.kilin;
  bridge.setAppearance(document.documentElement.dataset.appearance || "system");
  bridge.event.connect(onEvent);
  if (globalThis.ModelGenerationPanel) {
    globalThis.kilinModelGenerationPanel = new globalThis.ModelGenerationPanel(
      bridge, modelGenerationContext,
      () => busy || Boolean(answerSettingsSave.pending),
      () => settingsTab === "models" && !byId("models-panel").classList.contains("hidden"),
      askKilin,
      (snapshot) => { savedLLMOverrides = snapshot; renderEffortPicker(); },
    );
  }
  if (globalThis.PluginPanel) {
    globalThis.kilinPluginPanel = new globalThis.PluginPanel(
      bridge, () => busy, setBusy, askKilin,
    );
  }
  if (globalThis.VersionPanel) {
    globalThis.kilinVersionPanel = new globalThis.VersionPanel(
      bridge, () => busy, () => openProjectPath,
    );
    bridge.applicationVersion?.((version) => {
      globalThis.kilinVersionPanel.applicationVersion(version);
    });
  }
  if (globalThis.RememberedEntries) {
    globalThis.kilinRemembered = new globalThis.RememberedEntries(bridge, {
      chat: () => ({ project: openProjectPath, conversation_id: activeConversationId }),
      idle: () => ready && !busy && !reading,
      turns: () => [...conversation.querySelectorAll(".turn")].filter(
        (element) => shownTurns.has(element)).map((element) => {
        const { turn, earlier } = shownTurns.get(element);
        return { element, turn, earlier: earlier.map((item) => item.turn) };
      }),
      ask: askTheDocuments,
      changed: (data) => {
        clearError();
        if (data.error) {
          error.textContent = data.error;
          error.classList.remove("hidden");
        }
        globalThis.kilinOutlinePanel?.changed(data);
        globalThis.kilinOverviewPage?.request(0);
        requestRegeneration();
      },
    });
  }
  if (globalThis.OutlinePanel) {
    globalThis.kilinOutlinePanel = new globalThis.OutlinePanel(bridge, {
      remembered: globalThis.kilinRemembered,
      chat: () => ({ project: openProjectPath, conversation_id: activeConversationId }),
      idle: () => ready && !busy && !reading && Boolean(activeConversationId),
      name: () => byId("topbar-chat-name").textContent,
      question: (text) => splitAttached(text).question,
      open: (entry) => openMemoryOrigin({
        conversation_id: reading?.id || activeConversationId, turn_number: entry.number,
      }, true),
      copy: copyToClipboard,
    });
  }
  if (globalThis.OverviewPage) {
    globalThis.kilinOverviewPage = new globalThis.OverviewPage(bridge, {
      remembered: globalThis.kilinRemembered,
      project: () => openProjectPath,
      order: () => [...document.querySelectorAll(".conversation-item")].map(
        (item) => item.dataset.conversationId),
      current: () => reading?.id || activeConversationId,
      idle: () => ready && !busy,
      visible: (open) => {
        shell.classList.toggle("overview-open", open);
        byId("open-overview").setAttribute("aria-pressed", String(open));
        updateFloatingHeader();
      },
      question: (text) => splitAttached(text).question,
      day: messageDay,
      open: (id, number) => openMemoryOrigin({ conversation_id: id, turn_number: number }, true),
      copy: copyToClipboard,
    });
  }
  if (globalThis.ChatAnswers) {
    globalThis.kilinChatAnswers = new globalThis.ChatAnswers({
      open: openChatReference,
      day: messageDay,
      ask: askTheDocuments,
      idle: () => ready && !busy && !reading,
      turns: () => [...conversation.querySelectorAll(".turn")].filter(
        (element) => shownTurns.has(element)).map(
        (element) => ({ element, turn: shownTurns.get(element).turn })),
    });
  }
  if (globalThis.SourceOrganizationPanel) {
    globalThis.kilinSourceOrganizationPanel = new globalThis.SourceOrganizationPanel(
      bridge, () => busy, setBusy, () => ready ? openProjectPath : "", askKilin,
      syncSourceDropTarget,
    );
  }
  bridge.pathsSelected.connect(addSources);
  bridge.folderFilesSelected.connect(folderFilesChosen);
  bridge.sourceDragChanged.connect(showNativeSourceDrag);
  syncSourceDropTarget();
  bridge.attachmentsSelected.connect((paths) => {
    for (const path of paths) {
      if (path && !messageAttachments.includes(path)) messageAttachments.push(path);
    }
    renderAttachments();
  });
  bridge.requestSettingsInfo();
  bridge.requestSettings(byId("type-id").value, "");
  bridge.requestReadiness();
  bridge.requestProjectsFolder();
  showWorkspace(false);
  renderEffortPicker();
  setBusy(false);
  refreshSavedProject();
});

// Refresh the setup shortcut when external changes may invalidate a project.
window.addEventListener("focus", refreshSavedProject);
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) refreshSavedProject();
});
// Also catch files removed while the project chooser stays in the foreground.
window.setInterval(refreshSavedProject, 3000);
applyAppearance(localStorage.getItem("kilin-appearance") || "system");

// Draggable borders beside the conversation list and the side panels.
const PANEL_LIMITS = { left: [180, 420], right: [260, 640] };
const MIDDLE_MIN_WIDTH = 420;
// Dragging a panel below this share of its minimum width hides it.
const COLLAPSE_SHARE = 0.55;
const panelResizers = {};

/**
 * Apply a remembered or dragged panel width, within its limits.
 *
 * @param side "left" (conversations) or "right" (workspace and references).
 * @param width Requested width in pixels; null restores the default.
 */
function setPanelWidth(side, width) {
  const property = side === "left" ? "--left-width" : "--right-width";
  if (width === null) {
    shell.style.removeProperty(property);
    return;
  }
  const [min, max] = PANEL_LIMITS[side];
  shell.style.setProperty(property, `${Math.round(Math.min(max, Math.max(min, width)))}px`);
}

/**
 * Place each handle on its visible border, or hide it.
 */
function positionPanelResizers() {
  const grid = getComputedStyle(shell).display === "grid" && shell.classList.contains("chat-open");
  const left = byId("conversations-panel");
  const right = document.querySelector(".side-panels");
  for (const [side, panel] of [["left", left], ["right", right]]) {
    const handle = panelResizers[side];
    const box = panel.getBoundingClientRect();
    const visible = grid && box.width > 0 && getComputedStyle(panel).display !== "none";
    handle.classList.toggle("hidden", !visible);
    if (visible) handle.style.left = `${(side === "left" ? box.right : box.left) - 3}px`;
  }
}

for (const side of ["left", "right"]) {
  const handle = document.createElement("div");
  handle.className = "panel-resizer hidden";
  handle.setAttribute("role", "separator");
  handle.setAttribute("aria-orientation", "vertical");
  handle.title = "Drag to resize; double-click to reset";
  let lastPress = 0;
  let collapse = false;
  let startWidth = "";
  const panelClass = `collapsing-${side}`;
  const reset = () => {
    setPanelWidth(side, null);
    try { localStorage.removeItem(`kilin-${side}-width`); } catch {}
    positionPanelResizers();
    syncSourceDropTarget();
  };
  handle.addEventListener("pointerdown", (event) => {
    event.preventDefault();
    // Detect double-clicks here: pointer capture can suppress dblclick.
    if (event.timeStamp - lastPress < 400) {
      lastPress = 0;
      reset();
      return;
    }
    lastPress = event.timeStamp;
    collapse = false;
    startWidth = shell.style.getPropertyValue(`--${side}-width`);
    handle.setPointerCapture(event.pointerId);
    handle.classList.add("dragging");
    document.body.classList.add("resizing-panels");
  });
  handle.addEventListener("pointermove", (event) => {
    if (!handle.hasPointerCapture(event.pointerId)) return;
    lastPress = 0;  // A drag is not the first half of a double-click.
    const other = side === "left"
      ? document.querySelector(".side-panels").getBoundingClientRect().width
      : byId("conversations-panel").getBoundingClientRect().width;
    const requested = side === "left" ? event.clientX : window.innerWidth - event.clientX;
    // Far below the minimum: preview hiding the panel instead of resizing.
    collapse = requested < PANEL_LIMITS[side][0] * COLLAPSE_SHARE;
    shell.classList.toggle(panelClass, collapse);
    if (collapse) return;
    // Keep the conversation column usable.
    setPanelWidth(side, Math.min(requested, window.innerWidth - other - MIDDLE_MIN_WIDTH));
    positionPanelResizers();
  });
  const finish = (event) => {
    if (!handle.hasPointerCapture(event.pointerId)) return;
    handle.releasePointerCapture(event.pointerId);
    handle.classList.remove("dragging");
    document.body.classList.remove("resizing-panels");
    shell.classList.remove(panelClass);
    if (collapse) {
      // Hide the panel as its toggle does; it reopens at its last width.
      collapse = false;
      if (startWidth) shell.style.setProperty(`--${side}-width`, startWidth);
      else shell.style.removeProperty(`--${side}-width`);
      if (side === "left") showConversations(false);
      else chooseSidePanels(false);
      positionPanelResizers();
      syncSourceDropTarget();
      return;
    }
    try {
      localStorage.setItem(`kilin-${side}-width`, shell.style.getPropertyValue(`--${side}-width`));
    } catch {}
    syncSourceDropTarget();
  };
  handle.addEventListener("pointerup", finish);
  handle.addEventListener("pointercancel", finish);
  document.body.append(handle);
  panelResizers[side] = handle;
  try {
    const saved = parseFloat(localStorage.getItem(`kilin-${side}-width`));
    if (Number.isFinite(saved)) setPanelWidth(side, saved);
  } catch {}
}
// Panels appear, hide, and change size on many events; follow them all.
const panelObserver = new ResizeObserver(positionPanelResizers);
panelObserver.observe(shell);
panelObserver.observe(byId("conversations-panel"));
panelObserver.observe(document.querySelector(".side-panels"));
window.addEventListener("resize", positionPanelResizers);

// Draggable horizontal borders within the two side columns.
const WORKSPACE_SHARE_LIMITS = [15, 85];
const sideDivider = byId("side-divider");

/**
 * Apply a remembered or dragged Workspace height, within its limits.
 *
 * @param share Requested percentage of the side column for Workspace;
 *   null restores the default even split.
 */
function setWorkspaceShare(share) {
  const panels = document.querySelector(".side-panels");
  if (share === null) {
    panels.style.removeProperty("--workspace-share");
    return;
  }
  const [min, max] = WORKSPACE_SHARE_LIMITS;
  panels.style.setProperty("--workspace-share", `${Math.round(Math.min(max, Math.max(min, share)))}%`);
}

const OUTLINE_SHARE_LIMITS = [20, 80];

/**
 * Apply a remembered or dragged Outline height, within its limits.
 *
 * @param share Requested percentage of the part below Workspace, which the
 *   outline shares with References; null restores the default split.
 */
function setOutlineShare(share) {
  const panels = byId("side-lower");
  if (share === null) {
    panels.style.removeProperty("--outline-share");
    return;
  }
  const [min, max] = OUTLINE_SHARE_LIMITS;
  panels.style.setProperty("--outline-share", `${Math.round(Math.min(max, Math.max(min, share)))}%`);
}

const PROJECTS_SHARE_LIMITS = [15, 85];

/**
 * Apply a remembered or dragged Projects height below the logo.
 *
 * @param share Requested percentage of the list area for Projects;
 *   null restores the default five-project cap.
 */
function setProjectsShare(share) {
  const panels = byId("sidebar-lists");
  if (share === null) {
    panels.style.removeProperty("--projects-share");
    panels.classList.remove("resized");
    return;
  }
  const [min, max] = PROJECTS_SHARE_LIMITS;
  panels.style.setProperty("--projects-share", `${Math.round(Math.min(max, Math.max(min, share)))}%`);
  panels.classList.add("resized");
}

/**
 * Bind a horizontal divider to its containing column and local preference.
 *
 * @param divider Draggable separator.
 * @param panels Container whose usable height is split.
 * @param property CSS property holding the current percentage.
 * @param storageKey Local-storage key for the split.
 * @param setShare Applies a percentage, or null to restore the default.
 * @param onFinish Optional layout notification after dragging or resetting.
 */
function bindRowDivider(divider, panels, property, storageKey, setShare, onFinish = () => {}) {
  let lastPress = null;
  let activePointer = null;
  let moved = false;
  divider.addEventListener("pointerdown", (event) => {
    if (activePointer !== null || event.button !== 0 || !event.isPrimary) return;
    event.preventDefault();
    // Detect double-clicks here: pointer capture can suppress dblclick.
    if (lastPress !== null && event.timeStamp - lastPress < 400) {
      lastPress = null;
      setShare(null);
      try { localStorage.removeItem(storageKey); } catch {}
      onFinish();
      return;
    }
    lastPress = event.timeStamp;
    activePointer = event.pointerId;
    moved = false;
    divider.setPointerCapture(activePointer);
    divider.classList.add("dragging");
    document.body.classList.add("resizing-panels", "resizing-rows");
  });
  divider.addEventListener("pointermove", (event) => {
    if (event.pointerId !== activePointer || !divider.hasPointerCapture(activePointer)) return;
    lastPress = null;
    const box = panels.getBoundingClientRect();
    if (box.height <= 0) return;
    setShare(((event.clientY - box.top) / box.height) * 100);
    moved = true;
  });
  const finish = (event) => {
    if (event.pointerId !== activePointer) return;
    activePointer = null;
    if (divider.hasPointerCapture(event.pointerId)) {
      divider.releasePointerCapture(event.pointerId);
    }
    divider.classList.remove("dragging");
    document.body.classList.remove("resizing-panels", "resizing-rows");
    if (event.type !== "pointerup") lastPress = null;
    if (moved) {
      try { localStorage.setItem(storageKey, panels.style.getPropertyValue(property)); } catch {}
    }
    onFinish();
  };
  divider.addEventListener("pointerup", finish);
  divider.addEventListener("pointercancel", finish);
  divider.addEventListener("lostpointercapture", finish);
  try {
    const saved = parseFloat(localStorage.getItem(storageKey));
    if (Number.isFinite(saved)) setShare(saved);
  } catch {}
}

bindRowDivider(sideDivider, document.querySelector(".side-panels"),
  "--workspace-share", "kilin-workspace-share", setWorkspaceShare,
  syncSourceDropTarget);
bindRowDivider(byId("outline-divider"), byId("side-lower"),
  "--outline-share", "kilin-outline-share", setOutlineShare);
bindRowDivider(byId("sidebar-divider"), byId("sidebar-lists"),
  "--projects-share", "kilin-projects-share", setProjectsShare);
