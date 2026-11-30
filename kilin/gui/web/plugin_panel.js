/**
 * Application-level plugin management. This controller owns only transient
 * selection and request state; the engine and core own files and activation.
 * Candidate paths and diagnostics are always rendered as text.
 */
"use strict";

class PluginPanel {
  /**
   * Bind the independent Settings section to the existing engine transport.
   * @param bridge Qt web channel object.
   * @param isBusy Whether the engine is doing another operation.
   * @param setBusy Existing application activity controller.
   * @param confirm Existing cancel-first confirmation dialog.
   */
  constructor(bridge, isBusy, setBusy, confirm) {
    this.bridge = bridge;
    this.isBusy = isBusy;
    this.setBusy = setBusy;
    this.confirm = confirm;
    this.sequence = 0;
    this.request = null;
    this.candidate = null;
    this.inventory = null;
    this.choosing = false;
    this.confirming = false;
    this.needsRefresh = true;
    this.interruptionNotice = false;
    this.panel = document.getElementById("plugin-panel");
    const bind = (id, handler) => this.element(id).addEventListener("click", handler);
    bind("plugin-refresh", () => this.refresh());
    bind("plugin-choose-tool", () => this.choose("tool"));
    bind("plugin-choose-type", () => this.choose("project_type"));
    bind("plugin-structure", () => this.candidateAction("structure"));
    bind("plugin-validate", () => this.candidateAction("validate"));
    bind("plugin-stage", () => this.candidateAction(this.candidate?.operation));
    bind("plugin-clear", () => this.clearCandidate());
    this.panel.addEventListener("toggle", () => this.refreshIfOpen());
    this.updateControls();
  }

  /** Find a fixed plugin section element. */
  element(id) { return document.getElementById(id); }

  /** Whether another command or native/confirmation dialog owns the panel. */
  locked() { return this.isBusy() || Boolean(this.request) || this.choosing || this.confirming; }

  /** Keep plugin actions disabled during other engine operations. */
  updateControls() {
    const locked = this.locked();
    this.panel.querySelectorAll("[data-plugin-action]").forEach((button) => {
      button.disabled = locked;
    });
    this.panel.setAttribute("aria-busy", String(Boolean(this.request)));
  }

  /** Request fresh state when Settings and the section are visible. */
  refreshIfOpen() {
    this.updateControls();
    if (this.panel.open && !this.element("models-panel").classList.contains("hidden") && this.needsRefresh && !this.locked()) this.refresh();
  }

  /** Mark the inventory stale when Settings is reopened. */
  opened() {
    this.needsRefresh = true;
    this.refreshIfOpen();
  }

  /** Refresh queued operations and current runtime diagnostics. */
  refresh() {
    if (this.locked()) return;
    this.needsRefresh = false;
    this.send({ operation: "list" });
  }

  /**
   * Issue a correlated request. Only candidate checks and mutations reserve
   * the global busy state; the short inventory request never closes a chat.
   * @param payload Management request, without request_id.
   */
  send(payload) {
    if (this.locked()) return;
    const request_id = String(++this.sequence);
    const blocking = payload.operation !== "list";
    if (blocking) this.interruptionNotice = false;
    this.request = { request_id, operation: payload.operation, blocking };
    this.element("plugin-status").textContent = blocking
      ? "Working on plugin request…" : "Reading plugin inventory…";
    if (blocking) this.setBusy(true, "Checking or managing plugin…");
    this.updateControls();
    this.bridge.managePlugins(JSON.stringify({ ...payload, request_id }));
  }

  /**
   * Choose a source with no automatic validation or installation. An update
   * remains tied to the selected installed entry, not a new filename.
   * @param kind Plugin category.
   * @param name Optional installed ID when explicitly updating.
   */
  choose(kind, name = "") {
    if (this.locked()) return;
    this.choosing = true;
    this.updateControls();
    this.bridge.choosePluginPath(kind, (path) => {
      this.choosing = false;
      if (path) {
        this.candidate = { kind, name, path, operation: name ? "update" : "install" };
        this.element("plugin-candidate-title").textContent = name
          ? `Update ${name}` : `Install ${kind === "tool" ? "tool" : "project type"}`;
        this.element("plugin-candidate-path").textContent = path;
        this.element("plugin-stage").textContent = name ? "Update" : "Install";
        this.element("plugin-validation").textContent = "";
        this.element("plugin-candidate").classList.remove("hidden");
      }
      this.updateControls();
    });
  }

  /** Clear an unsubmitted candidate without affecting pending operations. */
  clearCandidate() {
    if (this.locked()) return;
    this.candidate = null;
    this.element("plugin-candidate").classList.add("hidden");
    this.element("plugin-validation").textContent = "";
  }

  /**
   * Ask explicitly before executing candidate Python with user permissions.
   * The exact chosen path is part of the confirmation, and trust is not
   * remembered across operations or transferred to another candidate.
   * @param operation Candidate check or stage operation.
   */
  async candidateAction(operation) {
    if (this.locked() || !this.candidate || !operation) return;
    const candidate = this.candidate;
    let trusted = false;
    if (candidate.kind === "tool" && operation !== "structure") {
      this.confirming = true;
      this.updateControls();
      try {
        trusted = await this.confirm("Trust this Python plugin?",
          `Selected source: ${candidate.path}. Validation executes Python code with your account's permissions. It is not a security sandbox. Only continue if you trust this code. Installed tools can execute again whenever KíLín starts.`,
          operation === "validate" ? "Trust and validate" : "Trust and queue");
      } finally {
        this.confirming = false;
        this.updateControls();
      }
      if (trusted !== true || this.candidate !== candidate || this.locked()) return;
    }
    this.element("plugin-validation").textContent = "";
    this.send({ ...candidate, operation, trusted: trusted === true });
  }

  /**
   * Confirm removal or cancellation of a queued operation. Neither action
   * deletes a project or changes an active catalog.
   * @param operation remove or cancel.
   * @param kind Plugin category.
   * @param name Stable plugin ID.
   */
  async entryAction(operation, kind, name) {
    if (this.locked()) return;
    this.confirming = true;
    this.updateControls();
    let confirmed;
    try {
      confirmed = await this.confirm(operation === "remove" ? `Remove ${name}?` : `Cancel pending change for ${name}?`,
        operation === "remove"
          ? "Removal takes effect only at an eligible startup. Workspaces are preserved, but projects requiring this plugin may become unavailable."
          : "The queued operation will be discarded. Installed plugins remain unchanged.",
        operation === "remove" ? "Queue removal" : "Cancel change");
    } finally {
      this.confirming = false;
      this.updateControls();
    }
    if (confirmed === true && !this.locked()) this.send({ operation, kind, name });
  }

  /**
   * Construct a paragraph using plain text, including hostile diagnostics.
   * @param text Content.
   * @param className CSS class.
   */
  note(text, className = "hint") {
    const node = document.createElement("p");
    node.className = className;
    node.textContent = text;
    return node;
  }

  /**
   * Create an action whose availability follows the current request state.
   * @param label Button text.
   * @param handler Click callback.
   */
  button(label, handler) {
    const node = document.createElement("button");
    node.type = "button";
    node.className = "secondary";
    node.dataset.pluginAction = "";
    node.textContent = label;
    node.addEventListener("click", handler);
    return node;
  }

  /**
   * Render one runtime or disk-only entry. Distribution records have no
   * mutation controls, including when a user copy conflicts with them.
   * @param row Serialized catalog record.
   * @param kind Plugin category.
   * @param installed Whether this is an installed user entry.
   * @param pending Whether an operation is pending for that ID.
   */
  entry(row, kind, installed, pending) {
    const entry = document.createElement("div");
    entry.className = "plugin-entry";
    const name = row.name ?? row.type_id;
    const header = document.createElement("div");
    header.className = "plugin-entry-header";
    const id = document.createElement("code");
    id.textContent = name;
    const status = document.createElement("span");
    status.className = "hint";
    status.textContent = row.available ? "Available" : "Unavailable";
    header.append(id, status);
    entry.append(header);
    const details = kind === "tool"
      ? [`Version ${row.version ?? "unknown"}`, `API ${row.api_version ?? "unknown"}`]
      : [`Version ${row.version ?? "unknown"}`, `Schema ${row.schema_version ?? "unknown"}`];
    if (row.sha256) details.push(`SHA-256 ${row.sha256.slice(0, 12)}…`);
    const identity = this.note(details.join(" · "));
    if (row.sha256) identity.title = row.sha256;
    entry.append(identity);
    if (row.path) entry.append(this.note(row.path, "hint plugin-path"));
    if (row.required_tools?.length) entry.append(this.note(`Requires: ${row.required_tools.join(", ")}`));
    if (row.error) entry.append(this.note(row.error, "hint plugin-diagnostic"));
    for (const warning of row.warnings || []) entry.append(this.note(`Warning: ${warning}`, "hint plugin-diagnostic"));
    if (installed && !pending) {
      const actions = document.createElement("div");
      actions.className = "plugin-actions";
      actions.append(this.button("Update…", () => this.choose(kind, name)),
        this.button("Remove…", () => this.entryAction("remove", kind, name)));
      entry.append(actions);
    } else if (pending) entry.append(this.note("Change pending; see queued operations above."));
    return entry;
  }

  /**
   * Render current availability separately from durable pending operations.
   * @param inventory Engine-provided arrays and per-inventory diagnostics.
   */
  render(inventory) {
    this.inventory = inventory;
    const host = this.element("plugin-inventory");
    const expanded = new Map(Array.from(host.querySelectorAll("details[data-plugin-group]"),
      (group) => [group.dataset.pluginGroup, group.open]));
    host.replaceChildren();
    this.element("plugin-directory").textContent = inventory.directory ? `User directory: ${inventory.directory}` : "User directory unavailable";
    const pending = inventory.pending || [];
    const installed = inventory.installed || [];
    const errors = inventory.errors || {};
    const key = (kind, name) => `${kind}:${name}`;
    const pendingKeys = new Set(pending.map((row) => key(row.kind, row.name)));
    const installedKeys = new Set(installed.map((row) => key(row.kind, row.name)));
    this.element("plugin-summary").textContent = pending.length
      ? `${pending.length} pending` : Object.keys(errors).length ? "Diagnostics" : `${installed.length} user plugins`;
    for (const [section, message] of Object.entries(errors)) host.append(this.note(`${section}: ${message}`, "hint plugin-diagnostic"));
    if (pending.length) {
      const queue = document.createElement("section");
      queue.className = "plugin-pending";
      const heading = document.createElement("strong");
      heading.textContent = "Pending changes";
      queue.append(heading, this.note("Quit every KíLín application and Python or notebook runtime using this plugin directory, then start KíLín again. Closing a project or restarting only the engine is not enough."));
      for (const row of pending) {
        const line = document.createElement("div");
        line.className = "plugin-entry";
        line.append(this.note(`${row.action}: ${row.name} (${row.kind === "tool" ? "tool" : "project type"})`));
        if (row.action !== "remove") {
          line.append(this.note(`Version ${row.version ?? "unknown"}`));
          if (row.kind === "tool") line.append(this.note(`API ${row.api_version ?? "unknown"}`));
          else line.append(this.note(`Schema ${row.schema_version ?? "unknown"}`));
        }
        if (row.sha256) {
          const digest = this.note(`SHA-256 ${row.sha256.slice(0, 12)}…`);
          digest.title = row.sha256;
          line.append(digest);
        }
        if (row.error) line.append(this.note(row.error, "hint plugin-diagnostic"));
        line.append(this.button("Cancel pending change…", () => this.entryAction("cancel", row.kind, row.name)));
        queue.append(line);
      }
      host.append(queue);
    }
    for (const [kind, label, catalog] of [["tool", "tools", inventory.tools || []], ["project_type", "project types", inventory.project_types || []]]) {
      const rows = [...catalog];
      for (const disk of installed.filter((row) => row.kind === kind)) {
        if (!rows.some((row) => row.origin === "user" && (row.name ?? row.type_id) === disk.name)) {
          rows.push({ ...disk, origin: "user", available: false, error: "Not registered in the current runtime." });
        }
      }
      for (const origin of ["user", "distribution"]) {
        const matching = rows.filter((row) => row.origin === origin);
        const group = document.createElement("details");
        group.className = "plugin-group";
        group.dataset.pluginGroup = key(kind, origin);
        group.open = expanded.get(group.dataset.pluginGroup) ?? (origin === "user" || matching.some((row) => !row.available));
        const summary = document.createElement("summary");
        summary.textContent = `${origin === "user" ? "User" : "Bundled"} ${label} (${matching.length})`;
        group.append(summary);
        if (!matching.length) group.append(this.note("None"));
        for (const row of matching) {
          const id = key(kind, row.name ?? row.type_id);
          group.append(this.entry(row, kind, origin === "user" && installedKeys.has(id), origin === "user" && pendingKeys.has(id)));
        }
        host.append(group);
      }
    }
    this.updateControls();
  }

  /**
   * Consume the correlated plugin response, ignoring late responses after
   * interruption. A validation result never claims activation or install.
   * @param data Engine event.
   * @returns Whether this is a plugin-specific event.
   */
  handleEvent(data) {
    if (data.event !== "plugins") return false;
    if (!this.request || data.request_id !== this.request.request_id || data.operation !== this.request.operation) return true;
    const request = this.request;
    this.request = null;
    if (data.inventory) this.render(data.inventory);
    let message = data.error || "";
    if (data.validation) {
      const result = data.validation;
      const structural = result.runtime_checked === false || result.bound === false;
      const identity = result.name !== undefined
        ? [result.name, `Version ${result.version ?? "unknown"}`, `API ${result.api_version ?? "unknown"}`]
        : [result.type_id, `Version ${result.version ?? "unknown"}`, `Schema ${result.schema_version ?? "unknown"}`];
      if (result.sha256) identity.push(`SHA-256 ${result.sha256}`);
      const description = result.error || (structural
        ? (result.runtime_checked === false ? "Structure valid. Candidate Python was not executed." : "Structure valid. Required tools were not checked.")
        : "Validation passed. No installation has been made.");
      const lines = [description, identity.join(" · ")];
      if (result.required_tools?.length) lines.push(`Requires: ${result.required_tools.join(", ")}`);
      this.element("plugin-validation").textContent = [...lines, ...(result.warnings || [])].join("\n");
    } else if (data.change) {
      message = `${data.change.name}: ${data.change.action} queued. Changes activate only after all runtimes close and a new one starts.`;
      this.candidate = null;
      this.element("plugin-candidate").classList.add("hidden");
    } else if (data.canceled) message = "Pending change canceled.";
    else if (!message && request.operation === "list" && this.interruptionNotice) {
      message = "Inventory refreshed after an interrupted request. Check pending changes before retrying.";
    }
    this.element("plugin-status").textContent = message;
    if (request.blocking) this.setBusy(false);
    this.updateControls();
    return true;
  }

  /** Whether Stop is interrupting a plugin check or mutation. */
  blocking() { return Boolean(this.request?.blocking); }

  /**
   * Forget an uncertain request without retrying a possible mutation.
   * @param refresh Whether the recovered engine can refresh automatically.
   */
  interrupted(refresh = true) {
    if (this.request) {
      this.interruptionNotice = true;
      this.element("plugin-status").textContent = "Plugin request interrupted. Refresh to check the actual pending changes before retrying.";
    }
    this.request = null;
    this.needsRefresh = refresh;
    this.updateControls();
  }
}

globalThis.PluginPanel = PluginPanel;
