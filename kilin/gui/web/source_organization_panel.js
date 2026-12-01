/**
 * Edit accepted source organization through the engine's transaction protocol.
 * The page stages explicit commands only; it does not validate graph semantics,
 * write a manifest, or derive the roles of files from names or folders.
 */
"use strict";

class SourceOrganizationPanel {
  /** Connect the shared editor to the active project and global busy state. */
  constructor(bridge, isBusy, setBusy, currentProject, confirm, dropTargetsChanged = () => {}) {
    this.bridge = bridge;
    this.isBusy = isBusy;
    this.setBusy = setBusy;
    this.currentProject = currentProject;
    this.confirm = confirm;
    this.dropTargetsChanged = dropTargetsChanged;
    this.sequence = 0;
    this.epoch = 0;
    this.project = "";
    this.inspection = null;
    this.request = null;
    this.preview = null;
    this.edits = [];
    this.notice = "";
    this.lifecycleNotice = "";
    this.lastLifecycle = null;
    this.errorType = "";
    this.dialog = this.element("dialog");
    this.bind("open", "click", () => this.open());
    this.bind("settings-open", "click", () => this.open("settings"));
    this.bind("close", "click", () => this.close());
    this.dialog.addEventListener("cancel", (event) => {
      event.preventDefault();
      this.close();
    });
    this.bind("inspect", "click", () => this.reload());
    this.bind("initialize", "click", () => this.initialize());
    this.bind("filter", "input", () => this.renderFiles());
    this.bind("pending-only", "change", () => this.renderFiles());
    this.bind("files", "change", () => this.renderSelection(true));
    this.bind("role", "change", () => this.updateControls());
    this.bind("relation", "change", () => this.updateControls());
    this.bind("target", "change", () => this.updateControls());
    this.bind("stage-role", "click", () => this.stageRoles(this.element("role").value));
    this.bind("reset-role", "click", () => this.stageRoles(null));
    this.bind("restore-file", "click", () => this.stageResolutions(true));
    this.bind("reset-file", "click", () => this.stageResolutions(false));
    this.bind("stage-link", "click", () => {
      const [source] = this.selection();
      this.stage([{kind: "relation", source,
        target: this.element("target").value,
        relation: this.element("relation").value, action: "link"}]);
    });
    for (const id of this.settingsFields()) {
      this.bind(id, "input", () => this.invalidatePreview());
      this.bind(id, "change", () => this.invalidatePreview());
    }
    this.bind("discard", "click", () => this.discard());
    this.bind("preview", "click", () => this.requestPreview());
    this.bind("apply", "click", () => this.apply());
    this.updateControls();
  }

  /** Resolve one fixed element; no source path is used as a DOM selector. */
  element(id) { return document.getElementById(`source-org-${id}`); }

  /** Attach a control listener. */
  bind(id, event, callback) { this.element(id).addEventListener(event, callback); }

  /** List fields that participate in a prospective settings change. */
  settingsFields() {
    return ["roles", "default-role", "relation-types", "rules", "role-mapping",
      "relation-mapping", "adopt-type", "adopt-detectors", "rebind"];
  }

  /** Read only the saved, canonical state supplied by the engine. */
  manifest() { return this.inspection?.source_organization || null; }

  /** Return selected source-relative identities exactly as sent by the core. */
  selection() { return Array.from(this.element("files").selectedOptions, (o) => o.value); }

  /** Indicate whether this panel can issue another project operation. */
  available() {
    return Boolean(this.project && this.project === this.currentProject()
      && !this.isBusy() && !this.request);
  }

  /** A malformed or missing manifest is never treated as an empty manifest. */
  usable() { return Boolean(this.manifest()); }

  /** Only accept workspace-tree paths whose root identity is exact. */
  workspaceSource(path) {
    const root = this.inspection?.source_root;
    if (!this.inspection?.binding_matches || root?.base !== "project"
        || root.path !== "sources" || !path.startsWith("sources/")) return null;
    const relative = path.slice("sources/".length);
    return this.selectedPaths.has(relative) ? relative : null;
  }

  /** Find pending attached paths (folders include descendants). */
  pendingAttachments(paths) {
    const root = this.inspection?.source_root;
    if (!this.inspection?.binding_matches || root?.base !== "project"
        || root.path !== "sources") return [];
    return (this.inspection.pending_roles || []).filter((name) => paths.some((path) => {
      if (!path.startsWith("sources/")) return false;
      const relative = path.slice("sources/".length);
      return name === relative || (relative.endsWith("/") && name.startsWith(relative));
    }));
  }

  /** Replace local state on open/reopen; do not retain an old preview. */
  opened(project, payload) {
    const lifecycle = this.lastLifecycle?.project === project ? this.lastLifecycle.notice : "";
    this.interrupted();
    this.project = project;
    this.lifecycleNotice = lifecycle;
    this.accept(payload || {}, lifecycle);
  }

  /** Drop all local authority when the project or engine is released. */
  interrupted() {
    this.epoch++;
    this.request = null;
    this.preview = null;
    this.inspection = null;
    this.project = "";
    this.edits = [];
    this.notice = "";
    this.lifecycleNotice = "";
    this.lastLifecycle = null;
    this.errorType = "";
    this.selectedPaths = new Set();
    this.dialog.close();
    this.dropTargetsChanged();
    this.resetSettings();
    this.render();
  }

  /** Refresh a lifecycle observation without claiming indexing has finished. */
  lifecycle(data) {
    const warnings = [];
    if (data.error) warnings.push(`Source reconciliation: ${data.error}`);
    if (data.trace_error) warnings.push(`Recording: ${data.trace_error}`);
    if (data.new_pending_roles?.length) {
      warnings.push(`${data.new_pending_roles.length} newly added files need roles.`);
    }
    this.lastLifecycle = {project: data.project, notice: warnings.join(" ")};
    if (data.project !== this.project || data.project !== this.currentProject()) return;
    this.lifecycleNotice = this.lastLifecycle.notice;
    this.epoch++;
    // A lifecycle observation is not a command completion. If an earlier
    // queued observation arrived late, keep waiting for the correlated reply.
    if (this.request) this.request.invalidated = true;
    this.accept(data, this.lifecycleNotice);
  }

  /** Adopt an inspection, dropping all drafts tied to the previous identity. */
  accept(data, notice = "") {
    this.inspection = data.inspection || null;
    this.selectedPaths = new Set(this.inspection?.selected || []);
    const manifest = this.manifest();
    this.resolutionPaths = new Set((manifest?.unresolved || []).map((item) => item.path));
    if (manifest) for (const edge of manifest.relations) {
      for (const path of [edge.source, edge.target]) {
        if (!Object.hasOwn(manifest.files, path)) this.resolutionPaths.add(path);
      }
    }
    this.errorType = data.error_type || "";
    this.notice = [notice, data.error && !notice.includes(data.error) && data.error,
      data.refresh_error && `Metadata refresh: ${data.refresh_error}`,
      data.trace_error && `Recording: ${data.trace_error}`].filter(Boolean).join(" ");
    this.preview = null;
    this.edits = [];
    this.resetSettings();
    this.render();
  }

  /** Display the editor without performing a mutation. */
  open(section = "files", path = "") {
    if (!this.available()) return;
    this.element("settings-section").open = section === "settings";
    this.element("files-section").open = section !== "settings";
    this.element("links-section").open = section !== "settings";
    this.element("filter").value = "";
    this.element("pending-only").checked = section === "pending";
    if (!this.dialog.open) {
      this.dialog.showModal();
      this.dropTargetsChanged();
    }
    this.render();
    if (path) {
      this.element("files").value = path;
      this.renderSelection(true);
    }
    if (!this.usable() && !this.errorType) this.send("inspect");
  }

  /** Close and abandon only unsaved edits; a running request cannot be closed. */
  async close() {
    if (this.request) return;
    const epoch = this.epoch;
    if (this.hasDraft() && !await this.confirm("Discard staged source changes?",
      "The accepted source organization will not change.", "Discard")) return;
    if (epoch !== this.epoch || this.request) return;
    this.discard();
    this.dialog.close();
    this.dropTargetsChanged();
    this.render();
  }

  /** Refresh inspection explicitly; a changed inventory invalidates a draft. */
  async reload() {
    if (!this.available()) return;
    const epoch = this.epoch;
    if (this.hasDraft() && !await this.confirm("Refresh source organization?",
      "This discards the current staged changes and preview.", "Refresh")) return;
    if (epoch !== this.epoch || !this.available()) return;
    this.discard();
    this.send("inspect");
  }

  /** Missing metadata may be initialized only with explicit confirmation. */
  async initialize() {
    if (!this.available() || this.errorType !== "FileNotFoundError") return;
    const epoch = this.epoch;
    if (!await this.confirm("Initialize source organization?",
      "Create missing metadata using this project's current type defaults. Existing source files are not changed.", "Initialize")) return;
    if (epoch === this.epoch && this.available() && this.errorType === "FileNotFoundError") this.send("initialize");
  }

  /** Correlate the entire sequential command before handing it to Qt. */
  send(operation, fields = {}) {
    if (!this.available()) return false;
    const request = {operation, project: this.project, request_id: ++this.sequence, ...fields};
    this.request = request;
    this.notice = `${operation[0].toUpperCase()}${operation.slice(1)} in progress…`;
    this.setBusy(true, "Updating source organization…");
    this.updateControls();
    try {
      this.bridge.sourceOrganization(JSON.stringify(request));
    } catch (error) {
      // Publication may have occurred; never retry an uncertain mutation.
      this.request = null;
      this.accept({}, `Command outcome uncertain. Refresh inspection. ${error}`);
      this.setBusy(false);
      return false;
    }
    return true;
  }

  /** Ignore stale, foreign, duplicate or differently typed acknowledgements. */
  handleEvent(data) {
    const request = this.request;
    if (!request || data.project !== request.project || data.project !== this.currentProject()
        || data.request_id !== request.request_id || data.operation !== request.operation) return;
    this.request = null;
    if (request.invalidated && request.operation === "preview") {
      this.accept({}, "Source inventory changed. Refresh inspection and preview again.");
    } else if (data.error) {
      this.preview = null;
      if (data.conflict || request.operation !== "preview") {
        this.accept(data, data.conflict ? "State changed. Refresh inspection and preview again." : "");
      } else {
        // Invalid draft: retain it for correction but never reuse its token.
        this.notice = data.error;
        this.renderPreview();
      }
    } else if (request.operation === "preview") {
      this.preview = data;
      this.notice = data.changed ? "Review the proposed changes before applying." : "No changes to apply.";
      this.renderPreview();
      this.element("preview-result").scrollIntoView?.({block: "nearest"});
    } else {
      const notice = request.operation === "inspect" ? "Inspection refreshed."
        : data.changed ? `Saved source organization revision ${data.revision ?? data.inspection?.revision}.`
          : "Source organization unchanged.";
      this.lifecycleNotice = "";
      this.lastLifecycle = null;
      this.accept(data, notice);
    }
    this.setBusy(false);
    this.updateControls();
  }

  /** A transport error is not proof that a mutation failed or rolled back. */
  transportFailed(message) {
    if (!this.request) return;
    this.request = null;
    this.accept({}, `Command outcome uncertain. Refresh inspection. ${message || ""}`);
  }

  /** Restore declaration input fields from the accepted manifest only. */
  resetSettings() {
    const org = this.manifest()?.organization;
    this.element("roles").value = (org?.roles || []).join("\n");
    this.element("default-role").value = org?.default_role || "";
    this.element("relation-types").value = JSON.stringify(org?.relation_types || {}, null, 2);
    this.element("rules").value = JSON.stringify(org?.automatic_rules || [], null, 2);
    for (const id of ["role-mapping", "relation-mapping"]) this.element(id).value = "{}";
    for (const id of ["adopt-type", "adopt-detectors", "rebind"]) this.element(id).checked = false;
    this.savedSettings = this.settingsFingerprint();
  }

  /** Detect all draft edits, including currently invalid JSON text. */
  settingsFingerprint() {
    return JSON.stringify(this.settingsFields().map((id) => {
      const field = this.element(id);
      return field.type === "checkbox" ? field.checked : field.value;
    }));
  }

  /** Check whether closing would abandon staged edits or settings. */
  hasDraft() {
    return this.edits.length > 0 || (this.usable() && this.settingsFingerprint() !== this.savedSettings);
  }

  /** Build a preview with explicit options, never a replacement manifest. */
  previewFields() {
    const org = this.manifest().organization;
    const fields = {revision: this.inspection.revision, sha256: this.inspection.sha256,
      edits: this.edits.map((edit) => ({...edit}))};
    if (this.element("adopt-type").checked) fields.adopt_type_defaults = true;
    else {
      const declaration = {roles: this.element("roles").value.split("\n").map((role) => role.trim()).filter(Boolean),
        default_role: this.element("default-role").value.trim(),
        relation_types: JSON.parse(this.element("relation-types").value),
        automatic_rules: JSON.parse(this.element("rules").value)};
      const accepted = {roles: org.roles, default_role: org.default_role,
        relation_types: org.relation_types, automatic_rules: org.automatic_rules};
      if (JSON.stringify(declaration) !== JSON.stringify(accepted)) fields.organization = declaration;
    }
    for (const [id, key] of [["role-mapping", "role_mapping"], ["relation-mapping", "relation_mapping"]]) {
      const mapping = JSON.parse(this.element(id).value);
      if (!mapping || typeof mapping !== "object" || Array.isArray(mapping)) throw new Error("Mappings must be JSON objects.");
      if (Object.keys(mapping).length) fields[key] = mapping;
    }
    if (this.element("rebind").checked) fields.rebind = true;
    if (this.element("adopt-detectors").checked) fields.adopt_detector_versions = true;
    return fields;
  }

  /** Ask the core to validate the exact draft and base identity. */
  requestPreview() {
    if (!this.available() || !this.usable() || !Number.isSafeInteger(this.inspection.revision)) return;
    this.preview = null;
    this.renderPreview();
    try {
      this.send("preview", this.previewFields());
    } catch (error) {
      this.notice = `Invalid declaration or mapping: ${error.message}`;
      this.updateControls();
    }
  }

  /** Apply only the engine-issued opaque identifier for the current draft. */
  apply() {
    if (!this.available() || !this.preview?.changed || !this.preview.preview_id) return;
    const preview_id = this.preview.preview_id;
    this.preview = null;
    this.renderPreview();
    this.send("apply", {preview_id});
  }

  /** Invalidate preview on every edit, not only on successful parsing. */
  invalidatePreview() {
    this.preview = null;
    this.notice = "Draft changed; preview again before applying.";
    this.renderPreview();
    this.updateControls();
  }

  /** Reset all staged changes without invoking the engine. */
  discard() {
    this.edits = [];
    this.preview = null;
    this.resetSettings();
    this.notice = "Draft discarded. Accepted source organization unchanged.";
    this.render();
  }

  /** Append ordered commands, leaving the accepted display unchanged. */
  stage(edits) {
    if (!this.available() || !this.usable() || !edits.length) return;
    this.edits.push(...edits);
    this.invalidatePreview();
    this.renderDraft();
    this.renderSelection();
  }

  /** Explicit assignment and reset are distinct commands even for same role. */
  stageRoles(role) {
    if (!this.selection().every((path) => this.canEditRole(path))) return;
    this.stage(this.selection().map((path) => ({kind: "role", path, role})));
  }

  /** Resolve only currently selected unresolved identities. */
  stageResolutions(restore) {
    if (!this.selection().every((path) => this.canResolve(path))) return;
    this.stage(this.selection().map((path) => ({kind: "resolve", path, restore})));
  }

  /** A resolution must precede any subsequent edit of an unresolved identity. */
  canResolve(path) {
    if (!this.inspection?.binding_matches || !this.selectedPaths.has(path)) return false;
    return this.resolutionPaths.has(path) && !this.edits.some((edit) => edit.kind === "resolve" && edit.path === path);
  }

  /** Offer roles only for selected, bound paths; core checks all semantics. */
  canEditRole(path) {
    return Boolean(this.inspection?.binding_matches && this.selectedPaths.has(path)
      && !this.canResolve(path));
  }

  /** Create text-only options to preserve unusual and nested path spellings. */
  options(id, pairs, keep = true) {
    const select = this.element(id);
    const old = new Set(keep ? Array.from(select.selectedOptions, (item) => item.value) : []);
    const fragment = document.createDocumentFragment();
    for (const [value, label] of pairs) {
      const option = document.createElement("option");
      option.value = value;
      option.textContent = label;
      option.selected = old.has(value);
      fragment.append(option);
    }
    select.replaceChildren(fragment);
    if (!select.multiple && !old.has(select.value) && pairs.length) select.selectedIndex = 0;
  }

  /** Display selected and retained records; never substitute physical paths. */
  renderFiles() {
    const manifest = this.manifest();
    if (!manifest) return;
    const selected = new Set(this.inspection.selected);
    const pending = new Set(this.inspection.pending_roles);
    const retained = new Set(this.inspection.retained_versions);
    const active = new Set(this.inspection.active_files.map((item) => item.path));
    const paths = new Set([...selected, ...Object.keys(manifest.files)]);
    for (const link of [...manifest.relations, ...manifest.suppressed_automatic]) {
      paths.add(link.source); paths.add(link.target);
    }
    const filter = this.element("filter").value.toLowerCase();
    const onlyPending = this.element("pending-only").checked;
    this.options("files", [...paths].sort().filter((path) => path.toLowerCase().includes(filter)
      && (!onlyPending || pending.has(path))).map((path) => {
      const assignment = Object.hasOwn(manifest.files, path) ? manifest.files[path] : null;
      const status = retained.has(path) ? "retained version"
        : pending.has(path) ? "pending" : !selected.has(path) ? "inactive"
          : !active.has(path) ? "unresolved" : assignment?.origin || "selected";
      return [path, `${path} — ${assignment?.role || "no assignment"} (${status})`];
    }));
    this.renderSelection();
  }

  /** Render the current file's incident links and explicit suppression state. */
  renderSelection(selectRole = false) {
    const manifest = this.manifest();
    if (!manifest) return;
    const paths = this.selection();
    const [path] = paths;
    const single = paths.length === 1;
    const info = this.element("file-info");
    const assignment = single && Object.hasOwn(manifest.files, path) ? manifest.files[path] : null;
    const reason = single && manifest.unresolved.find((item) => item.path === path)?.reason;
    if (selectRole) {
      const staged = single && [...this.edits].reverse().find((edit) => edit.kind === "role" && edit.path === path);
      const role = staged ? staged.role ?? manifest.organization.default_role : assignment?.role;
      this.element("role").value = manifest.organization.roles.includes(role) ? role : "";
    }
    info.textContent = single ? `${path}: ${assignment ? `${assignment.role} (${assignment.origin})` : "no saved assignment"}${reason ? `; unresolved: ${reason}` : ""}`
      : paths.length ? `${paths.length} files selected.` : "Select one or more sources.";
    this.options("target", [["", "Choose target…"], ...this.inspection.selected.filter((p) => p !== path).map((p) => [p, p])]);
    const host = this.element("links");
    host.replaceChildren();
    if (single) {
      const active = new Set(this.inspection.active_relations.map((link) => this.edgeKey(link.key)));
      for (const link of manifest.relations.filter((edge) => edge.source === path || edge.target === path)) {
        const state = active.has(this.edgeKey(link)) ? "active" : "inactive";
        const row = this.linkRow(link, `${state}; ${link.origin}${link.rule ? ` (${link.rule})` : ""}`);
        this.linkAction(row, link, "unlink", "Stage disconnect");
        if (link.origin === "rule" && state === "active") this.linkAction(row, link, "link", "Stage manual pin");
        host.append(row);
      }
      for (const link of manifest.suppressed_automatic.filter((edge) => edge.source === path || edge.target === path)) {
        const row = this.linkRow(link, "automatic recreation suppressed");
        this.linkAction(row, link, "restore_suppression", "Stage restore automatic eligibility");
        host.append(row);
      }
    }
    if (!host.children.length) host.textContent = single ? "No stored incident relationships." : "Select one file to inspect its relationships.";
    this.updateControls();
  }

  /** A stable edge identity for presentation; the core normalizes links. */
  edgeKey(edge) { return JSON.stringify([edge.source, edge.target, edge.type]); }

  /** Render an edge using the accepted behavior, not a filename heuristic. */
  linkRow(edge, state, organization = this.manifest().organization) {
    const row = document.createElement("div");
    row.className = "source-org-edge";
    const text = document.createElement("span");
    const behavior = Object.hasOwn(organization.relation_types, edge.type)
      ? organization.relation_types[edge.type].behavior : null;
    text.textContent = `${edge.source} ${behavior === "association" ? "↔" : "→"} ${edge.target} — ${edge.type} (${state})`;
    row.append(text);
    return row;
  }

  /** Stage an explicit graph operation using the server's stored identity. */
  linkAction(row, edge, action, label) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "secondary source-org-edit-action";
    button.dataset.requiresBinding = "true";
    button.textContent = label;
    button.addEventListener("click", () => this.stage([{kind: "relation", source: edge.source,
      target: edge.target, relation: edge.type, action}]));
    row.append(button);
  }

  /** Summarize the ordered, removable edit queue. */
  renderDraft() {
    const host = this.element("draft");
    const fragment = document.createDocumentFragment();
    this.edits.forEach((edit, i) => {
      const row = document.createElement("li");
      const label = document.createElement("span");
      label.textContent = edit.kind === "role" ? `${edit.path}: ${edit.role ?? "accepted default"}`
        : edit.kind === "resolve" ? `${edit.path}: ${edit.restore ? "restore" : "reset"} retained assignment`
          : `${edit.action}: ${edit.source} — ${edit.relation} — ${edit.target}`;
      const remove = document.createElement("button");
      remove.type = "button"; remove.className = "secondary source-org-edit-action";
      remove.textContent = "Remove";
      remove.addEventListener("click", () => {
        if (!this.available()) return;
        this.edits.splice(i, 1); this.invalidatePreview(); this.renderDraft(); this.renderSelection();
      });
      row.append(label, remove);
      fragment.append(row);
    });
    host.replaceChildren(fragment);
    this.element("draft-count").textContent = `(${this.edits.length})`;
    this.updateControls();
  }

  /** Describe every changed canonical record, including provenance and rules. */
  diff(before, after) {
    const lines = [];
    const compare = (title, oldEntries, newEntries) => {
      const old = new Map(oldEntries), next = new Map(newEntries);
      for (const key of new Set([...old.keys(), ...next.keys()])) {
        const a = old.get(key), b = next.get(key);
        if (JSON.stringify(a) === JSON.stringify(b)) continue;
        lines.push(`${title}: ${key}`, `  Before: ${a === undefined ? "absent" : JSON.stringify(a)}`,
          `  After:  ${b === undefined ? "absent" : JSON.stringify(b)}`);
      }
    };
    compare("Source", Object.entries(before.files), Object.entries(after.files));
    for (const [field, label] of [["relations", "Relationship"], ["suppressed_automatic", "Suppression"]]) {
      compare(label, before[field].map((edge) => [this.edgeKey(edge), edge]),
        after[field].map((edge) => [this.edgeKey(edge), edge]));
    }
    compare("Unresolved", before.unresolved.map((item) => [item.path, item.reason]),
      after.unresolved.map((item) => [item.path, item.reason]));
    compare("Settings", Object.entries(before.organization), Object.entries(after.organization));
    compare("Binding", Object.entries(before.source_root), Object.entries(after.source_root));
    return lines;
  }

  /** Present validated changes, automatic proposals and diagnostic messages. */
  renderPreview() {
    const host = this.element("preview-result");
    const preview = this.preview;
    host.classList.toggle("hidden", !preview);
    const proposals = this.element("proposals");
    proposals.replaceChildren();
    if (!preview) {
      this.element("diff").textContent = "";
      this.element("preview-summary").textContent = "";
      return;
    }
    const before = preview.inspection.source_organization;
    const after = preview.proposed_source_organization;
    this.element("preview-summary").textContent = `Revision ${before.revision} → ${after.revision}. ${preview.changed ? "No changes saved yet." : "No persistent changes."}`;
    const lines = this.diff(before, after);
    const discovery = preview.discovery || {};
    for (const [kind, name] of [["added", "Automatic addition"], ["removed", "Automatic removal"], ["proposed", "Automatic proposal"]]) {
      for (const link of discovery[kind] || []) lines.push(`${name}: ${this.edgeKey(link.key)} (${link.rule})`);
    }
    for (const item of discovery.diagnostics || []) lines.push(`${item.rule}: ${item.target} — ${item.reason}: ${item.detail}`);
    if (preview.trace_error) lines.push(`Recording: ${preview.trace_error}`);
    this.element("diff").textContent = lines.join("\n") || "No changes or discovery diagnostics.";
    for (const link of discovery.proposed || []) {
      const row = this.linkRow(link.key, `proposal: ${link.rule}`, after.organization);
      this.linkAction(row, link.key, "link", "Stage manual link from proposal");
      proposals.append(row);
    }
  }

  /** Refresh accepted settings, role choices, staged queue and preview. */
  render() {
    const manifest = this.manifest();
    this.element("body").classList.toggle("hidden", !manifest);
    if (manifest && this.dialog.open) {
      const org = manifest.organization;
      const root = this.inspection.source_root;
      this.element("identity").textContent = `Revision ${this.inspection.revision}; source root ${root.base}: ${root.path}. ${this.inspection.binding_matches ? "Binding matches." : "Binding differs; preview explicit rebind in settings."}`;
      this.element("provenance").textContent = `Accepted default: ${org.default_role}. Type provenance: ${org.derived_from.project_type} ${org.derived_from.project_type_version}. Detector versions: ${JSON.stringify(org.detector_versions)}.`;
      this.options("role", [["", "Choose role…"], ...org.roles.map((role) => [role, role])]);
      this.options("relation", Object.entries(org.relation_types).map(([id, spec]) => [id, `${id} (${spec.behavior})`]));
      this.renderFiles();
      this.renderDraft();
    } else {
      for (const id of ["files", "role", "target", "relation", "draft", "links"]) this.element(id).replaceChildren();
      for (const id of ["file-info", "identity", "provenance"]) this.element(id).textContent = "";
    }
    this.renderPreview();
    this.updateControls();
    this.decorateWorkspace();
  }

  /** Add presentation-only role labels without changing physical tree paths. */
  decorateWorkspace() {
    const manifest = this.manifest();
    const pending = new Set(this.inspection?.pending_roles || []);
    const retained = new Set(this.inspection?.retained_versions || []);
    const active = new Map((this.inspection?.active_files || []).map((item) => [item.path, item]));
    for (const row of document.querySelectorAll("#workspace-tree .tree-file")) {
      row.querySelector(".source-org-role-badge")?.remove();
      const relative = this.workspaceSource(row.dataset.path || "");
      if (!relative || !manifest) continue;
      const assignment = active.get(relative);
      const label = pending.has(relative) ? "Pending role" : retained.has(relative)
        ? "Retained version" : assignment?.role;
      if (!label) continue;
      const badge = document.createElement("span");
      badge.className = "source-org-role-badge" + (pending.has(relative) ? " pending" : "");
      badge.textContent = label;
      badge.title = label;
      row.append(badge);
    }
  }

  /** Reflect busy state and pending roles without changing source tree layout. */
  updateControls() {
    const available = this.available();
    const openProject = Boolean(this.project && this.project === this.currentProject());
    const usable = this.usable();
    const editable = available && usable;
    const binding = this.inspection?.binding_matches;
    const pending = this.inspection?.pending_roles?.length || 0;
    const summary = !openProject ? "Open a project to edit source organization."
      : !usable ? "Source organization unavailable; inspect before editing."
        : !binding ? "Source root changed; explicit rebind is required."
          : `${this.inspection.selected.length} selected files · ${pending} pending roles`;
    this.element("workspace").classList.toggle("hidden", !openProject);
    this.element("workspace-status").textContent = [summary, this.lifecycleNotice,
      !usable && this.notice].filter(Boolean).join(" ");
    this.element("settings-status").textContent = [summary, this.lifecycleNotice].filter(Boolean).join(" ");
    this.element("open").disabled = !available;
    this.element("settings-open").disabled = !available;
    if (!this.dialog.open) return;
    const status = usable && !Number.isSafeInteger(this.inspection.revision)
      ? "Revision exceeds the browser's exact integer range; use the Python API to edit."
      : this.notice || summary;
    this.element("status").textContent = status;
    this.element("footer-status").textContent = `${this.edits.length} staged edits · ${status}`;
    this.element("dialog").setAttribute("aria-busy", String(Boolean(this.request)));
    this.element("close").disabled = Boolean(this.request);
    this.element("inspect").disabled = !available;
    this.element("initialize").classList.toggle("hidden", this.errorType !== "FileNotFoundError");
    this.element("initialize").disabled = !available || this.errorType !== "FileNotFoundError";
    for (const id of ["filter", "pending-only", "files", "role", "relation", "target", "discard"]) this.element(id).disabled = !editable;
    for (const id of this.settingsFields()) {
      this.element(id).disabled = !editable || (this.element("adopt-type").checked
        && ["roles", "default-role", "relation-types", "rules"].includes(id));
    }
    const paths = usable ? this.selection() : [];
    const roles = editable && paths.length > 0 && paths.every((path) => this.canEditRole(path));
    this.element("stage-role").disabled = !roles || !this.element("role").value;
    this.element("reset-role").disabled = !roles;
    const resolve = editable && paths.length > 0 && paths.every((path) => this.canResolve(path));
    this.element("restore-file").disabled = !resolve;
    this.element("reset-file").disabled = !resolve;
    this.element("stage-link").disabled = !editable || !binding || paths.length !== 1
      || !this.canEditRole(paths[0]) || !this.element("relation").value
      || !this.canEditRole(this.element("target").value);
    this.element("preview").disabled = !editable || (!binding && !this.element("rebind").checked)
      || !Number.isSafeInteger(this.inspection?.revision);
    this.element("apply").disabled = !editable || !this.preview?.changed || !this.preview.preview_id;
    for (const button of this.dialog.querySelectorAll(".source-org-edit-action")) {
      button.disabled = !editable || (!binding && button.dataset.requiresBinding === "true");
    }
  }
}

globalThis.SourceOrganizationPanel = SourceOrganizationPanel;
