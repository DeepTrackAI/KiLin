/**
 * Project-local model generation editor. The Python core owns defaults,
 * activation, validation and persistence; this panel stages explicit edits.
 */
"use strict";

class ModelGenerationPanel {
  /** Connect to the same Settings lifecycle and dialog used by other panels. */
  constructor(bridge, context, isBusy, isVisible, confirm, onSnapshot) {
    this.bridge = bridge;
    this.context = context;
    this.isBusy = isBusy;
    this.isVisible = isVisible;
    this.confirm = confirm;
    this.onSnapshot = onSnapshot;
    this.sequence = 0;
    this.project = null;
    this.selection = null;
    this.preview = null;
    this.request = null;
    this.needsRefresh = true;
    this.changes = new Map();
    this.removals = new Set();
    // Keep creation records as JSON text: parsing into JS numbers would
    // round large integer seeds before the project is even created.
    this.creationDraft = "{}";
    for (const id of ["backend", "model", "mode"]) {
      this.element(id).addEventListener("change", () => this.select(id));
    }
    this.element("reload").addEventListener("click", () => this.reload());
    this.element("save").addEventListener("click", () => this.send("save"));
    this.element("cancel").addEventListener("click", () => this.discard());
    this.element("reset").addEventListener("click", () => this.resetAll());
    this.updateControls();
  }

  /** Access only fixed DOM identifiers, never paths or model identifiers. */
  element(id) { return document.getElementById(`model-generation-${id}`); }

  /** Return whether explicit staged operations would change a record. */
  dirty() { return this.changes.size > 0 || this.removals.size > 0; }

  /** A pending persistent save cannot be abandoned by closing Settings. */
  saving() { return this.request?.operation === "save"; }

  /** Ask before discarding edits, retaining drafts when merely changing tabs. */
  async confirmDiscard() {
    if (this.saving()) {
      this.status("Saving model settings…");
      return false;
    }
    if (!this.dirty()) return true;
    return await this.confirm("Discard model edits?",
      "Unsaved changes to this model and thinking mode will be lost.", "Discard") === true;
  }

  /** Drop editor authority; never reuse an old preview or acknowledgement. */
  clearEditor() {
    this.selection = null;
    this.preview = null;
    this.request = null;
    this.needsRefresh = true;
    this.changes.clear();
    this.removals.clear();
    this.element("metadata").replaceChildren();
    this.element("parameters").replaceChildren();
    this.updateControls();
  }

  /** Reset a draft when the project identity changes. */
  syncProject() {
    const path = this.context().project;
    if (path !== this.project) {
      this.project = path;
      this.creationDraft = "{}";
      this.clearEditor();
      this.status("");
    }
  }

  /** Reopen on the currently selected model, not an earlier editor choice. */
  opened() {
    this.syncProject();
    this.clearEditor();
    this.refreshIfOpen();
  }

  /** A normal Settings close discards only staged, not saved, values. */
  closed() { this.clearEditor(); }

  /** Interruptions invalidate pending requests without silently retrying. */
  interrupted() {
    this.clearEditor();
    this.needsRefresh = false;
    this.status("Model settings interrupted. Reload to inspect again.");
  }

  /** Set plain-text feedback using the common Settings status style. */
  status(message) { this.element("status").textContent = message; }

  /** Keep selection separate from activation of the answering model. */
  defaultSelection(context, backend = context.backend) {
    const ids = context.models[backend] || [];
    const model = backend === context.backend && ids.includes(context.model_id)
      ? context.model_id : ids[0] || "";
    return { backend, model_id: model, thinking: context.thinking };
  }

  /** Refresh choices without losing an explicitly selected or saved model. */
  showSelection() {
    if (!this.selection) return;
    const selection = this.selection;
    this.element("backend").value = selection.backend;
    const models = new Set(this.context().models[selection.backend] || []);
    if (selection.model_id) models.add(selection.model_id);
    const select = this.element("model");
    select.replaceChildren();
    for (const id of models) {
      const option = document.createElement("option");
      option.value = id;
      option.textContent = id;
      select.append(option);
    }
    select.value = selection.model_id;
    this.element("mode").value = selection.thinking ? "thinking" : "nonthinking";
  }

  /** Confirm record switches before discarding a draft. */
  async select(field) {
    if (!this.selection || this.isBusy() || this.saving()) {
      this.showSelection();
      return;
    }
    const previous = this.selection;
    const context = this.context();
    let next = { ...previous };
    if (field === "backend") {
      next = this.defaultSelection(context, this.element("backend").value);
      next.thinking = previous.thinking;
    } else if (field === "model") next.model_id = this.element("model").value;
    else next.thinking = this.element("mode").value === "thinking";
    this.showSelection();
    if (!await this.confirmDiscard() || this.selection !== previous
        || this.context().project !== context.project || this.isBusy()) return;
    this.clearEditor();
    this.selection = next;
    this.refreshIfOpen();
  }

  /** Request a read only when a visible editor needs new information. */
  refreshIfOpen() {
    this.syncProject();
    if (!this.isVisible()) return;
    const context = this.context();
    if (!context.available) {
      this.updateControls();
      this.status("Model settings are unavailable until project settings are ready.");
      return;
    }
    if (!this.selection) this.selection = this.defaultSelection(context);
    this.showSelection();
    if (!this.selection.model_id) {
      this.status("Choose an answer model in the effort levels below.");
      this.updateControls();
      return;
    }
    if (this.preview && !this.dirty() && !this.request
        && this.preview.standard_temperature !== context.temperatures[Number(this.selection.thinking)]) {
      this.needsRefresh = true;
    }
    if (this.needsRefresh && !this.request && !this.isBusy()) this.send("inspect");
    else this.updateControls();
  }

  /** Refresh explicitly, warning if that would replace staged changes. */
  async reload() {
    if (this.isBusy() || this.request || !this.selection) return;
    const selection = this.selection;
    if (!await this.confirmDiscard() || selection !== this.selection) return;
    this.changes.clear();
    this.removals.clear();
    this.send("inspect");
  }

  /** Send an exact identity and a sparse delta, not a copy of the defaults. */
  send(operation) {
    const context = this.context();
    if (!context.available || this.isBusy() || this.request || !this.selection?.model_id) return;
    if (operation === "save" && (!this.preview || !this.dirty())) return;
    const request = {
      ...this.selection, project: context.project,
      request_id: ++this.sequence, operation,
    };
    if (!request.project) {
      request.draft = this.creationDraft;
      request.standard_temperature = context.temperatures[Number(request.thinking)];
      request.block_unrequested_cjk = context.block_unrequested_cjk ?? true;
    }
    if (operation === "save") {
      request.revision = this.preview.record_revision;
      request.changes = Object.fromEntries(this.changes);
      request.remove = [...this.removals];
    }
    this.request = request;
    this.needsRefresh = false;
    this.status(operation === "save" ? "Saving model settings…" : "Reading model metadata…");
    this.updateControls();
    this.bridge.modelGenerationSettings(JSON.stringify(request));
  }

  /** Accept only an acknowledgement matching the exact editor request. */
  accept(data) {
    const request = this.request;
    if (!request || this.context().project !== request.project
        || ["request_id", "project", "model_id", "backend", "thinking", "operation"]
          .some((key) => data[key] !== request[key])) return;
    this.request = null;
    if (typeof data.draft === "string" && !request.project) this.creationDraft = data.draft;
    if (request.project && data.llm_settings) this.onSnapshot(data.llm_settings);
    if (data.error) {
      // A post-save inspection failure must not invite a second blind save.
      if (data.saved) {
        this.preview = null;
        this.changes.clear();
        this.removals.clear();
        this.render();
      } else if (request.operation === "inspect") {
        this.preview = null;
        this.render();
      }
      this.status(`${data.saved ? "Saved, but reload is required: " : ""}${data.error}`);
      this.updateControls();
      return;
    }
    this.preview = data.preview;
    this.changes.clear();
    this.removals.clear();
    this.render();
    this.status(data.saved ? request.project
      ? "Saved in llm_settings.json. The next answer uses it."
      : "Kept for the new project. No model was loaded."
      : "Metadata inspection only. No weights loaded or downloaded.");
    this.updateControls();
  }

  /** Display saved values without turning them into explicit edits. */
  discard() {
    if (this.request) return;
    this.changes.clear();
    this.removals.clear();
    this.render();
    this.status("Unsaved model edits discarded.");
  }

  /** Stage removal of every saved entry for this model/backend/mode only. */
  resetAll() {
    if (!this.preview || this.request || this.isBusy()) return;
    this.changes.clear();
    this.removals = new Set(this.preview.parameters.filter((row) => row.overridden).map((row) => row.name));
    this.render();
  }

  /** Read the staged value independently from the inherited value. */
  overridden(row) {
    return this.changes.has(row.name) || (row.overridden && !this.removals.has(row.name));
  }

  /** Stage one exact typed value, retaining presence even if equal to default. */
  change(row, value) {
    this.removals.delete(row.name);
    if (row.overridden && !row.error && Object.is(value, row.value)) this.changes.delete(row.name);
    else this.changes.set(row.name, value);
    this.updateControls();
  }

  /** Reset an individual parameter, or explicitly enable an inherited value. */
  toggleOverride(row) {
    if (this.request || this.isBusy()) return;
    if (this.overridden(row)) {
      this.changes.delete(row.name);
      if (row.overridden) this.removals.add(row.name);
    } else if (row.supported) this.change(row, row.inherited);
    this.render();
  }

  /** Format metadata and recommendations as text, never HTML. */
  value(value) {
    if (value === null) return "Unset";
    if (value === undefined) return "Unknown";
    return typeof value === "boolean" ? value ? "On" : "Off" : String(value);
  }

  /** Use only schema-declared types and bounds for input presentation. */
  parameter(row) {
    const host = document.createElement("div");
    host.className = "model-generation-parameter";
    const label = document.createElement("label");
    label.textContent = row.name.replaceAll("_", " ");
    const overridden = this.overridden(row);
    const button = document.createElement("button");
    button.className = "secondary";
    button.type = "button";
    button.dataset.modelOverrideAction = "true";
    button.textContent = overridden ? "Reset" : "Override";
    button.setAttribute("aria-label", `${button.textContent} ${label.textContent}`);
    button.addEventListener("click", () => this.toggleOverride(row));
    if (!row.supported) {
      const note = document.createElement("p");
      note.className = "hint";
      note.textContent = overridden ? `Unsupported saved override: ${row.value}. Remove it to reset.` : "Removal staged.";
      host.append(label, note);
      if (overridden) host.append(button);
      return host;
    }
    const value = this.changes.has(row.name) ? this.changes.get(row.name)
      : overridden ? row.value : row.inherited;
    const input = document.createElement("input");
    input.setAttribute("aria-label", label.textContent);
    input.dataset.modelOverrideField = String(overridden);
    if (row.kind === "boolean") {
      input.type = "checkbox";
      input.checked = value === true;
      label.className = "check-row";
      label.prepend(input);
    } else {
      // Integers remain decimal text until Python validates them. HTML
      // number inputs would round values beyond Number.MAX_SAFE_INTEGER.
      input.type = row.kind === "integer" ? "text" : "number";
      if (row.kind === "integer") input.inputMode = "numeric";
      else {
        input.step = "any";
        if (row.minimum != null) input.min = String(row.minimum);
        if (row.maximum != null) input.max = String(row.maximum);
      }
      input.value = value == null ? "" : String(value);
      if (row.nullable) input.placeholder = "Unset";
      label.append(input);
    }
    input.addEventListener("input", () => {
      const raw = input.value.trim();
      const edited = row.kind === "boolean" ? input.checked
        : input.validity?.badInput ? "Invalid number"
          : !raw && row.nullable ? null : row.kind === "integer" ? raw
          : raw && Number.isFinite(Number(raw)) ? Number(raw) : raw;
      this.change(row, edited);
    });
    const description = document.createElement("p");
    description.className = "hint";
    const bounds = [row.minimum == null ? "" : `${row.minimum_exclusive ? ">" : "≥"} ${row.minimum}`,
      row.maximum == null ? "" : `≤ ${row.maximum}`].filter(Boolean).join(", ");
    description.textContent = `${row.description || ""}${bounds ? ` (${bounds})` : ""}`;
    const detail = document.createElement("p");
    detail.className = "hint";
    const source = (row.source || "unknown").replaceAll("_", " ");
    const recommended = row.recommendation_source === "advisory" && row.recommended == null
      ? "Not specified" : this.value(row.recommended);
    detail.textContent = `Inherited: ${this.value(row.inherited)} · Recommended: ${recommended}`
      + ` (${(row.recommendation_source || "unknown").replaceAll("_", " ")})`
      + ` · Saved override: ${row.overridden ? this.value(row.value) : "None"}`
      + ` · Resolved preview: ${this.value(row.effective)} (${source}; ${row.activity})`;
    host.append(label, description, detail);
    if (row.error) {
      const diagnostic = document.createElement("p");
      diagnostic.className = "hint";
      diagnostic.setAttribute("role", "alert");
      diagnostic.textContent = row.error;
      host.append(diagnostic);
    }
    host.append(button);
    return host;
  }

  /** Render the model identity and ordered parameter groups from the core. */
  render() {
    const metadata = this.element("metadata");
    const parameters = this.element("parameters");
    metadata.replaceChildren();
    parameters.replaceChildren();
    if (!this.preview) { this.updateControls(); return; }
    const p = this.preview;
    const text = document.createElement("p");
    text.className = "hint";
    text.textContent = [p.implementation, p.model_type || "Unknown architecture",
      `Thinking: ${p.thinking_capability.replaceAll("_", " ")}`,
      `Revision: ${p.revision || "unknown"}`,
      p.loaded ? "Already loaded" : p.metadata_known ? "Cached metadata" : "Provisional: metadata unavailable",
      `Project temperature: ${p.standard_temperature}`].join(" · ");
    metadata.append(text);
    const reason = document.createElement("p");
    reason.className = "hint";
    reason.textContent = p.selection_reason + (p.mode_active ? "" : " This mode is inactive for the known model capability.")
      + (p.loaded ? "" : " Runtime compatibility has not been verified by loading.");
    metadata.append(reason);
    for (const message of p.diagnostics || []) {
      const note = document.createElement("p");
      note.className = "hint";
      note.textContent = message;
      metadata.append(note);
    }
    const groups = new Map();
    for (const row of p.parameters) {
      const name = row.supported ? row.group : "Unsupported saved overrides";
      if (!groups.has(name)) {
        const group = document.createElement("section");
        group.className = "model-generation-group";
        const title = document.createElement("h4");
        title.textContent = name;
        group.append(title);
        groups.set(name, group);
        parameters.append(group);
      }
      groups.get(name).append(this.parameter(row));
    }
    this.updateControls();
  }

  /** Reflect pending/busy state without rebuilding input fields on typing. */
  updateControls() {
    const unavailable = !this.context().available || this.isBusy() || Boolean(this.request);
    for (const id of ["backend", "model", "mode", "reload"]) this.element(id).disabled = unavailable;
    this.element("save").disabled = unavailable || !this.preview || !this.dirty();
    this.element("cancel").disabled = unavailable || !this.dirty();
    this.element("reset").disabled = unavailable || !this.preview
      || !(this.dirty() || this.preview.parameters.some((row) => row.overridden));
    this.element("draft-note").textContent = this.dirty()
      ? "Unsaved edits. Effective previews describe the saved record until Save."
      : "Effective previews are conditional on the selected mode and prompt; actual settings are recorded during inference.";
    for (const input of this.element("parameters").querySelectorAll("[data-model-override-field]")) {
      input.disabled = unavailable || input.dataset.modelOverrideField !== "true";
    }
    for (const button of this.element("parameters").querySelectorAll("[data-model-override-action]")) button.disabled = unavailable;
    this.element("parameters").setAttribute("aria-busy", String(Boolean(this.request)));
  }
}

globalThis.ModelGenerationPanel = ModelGenerationPanel;
