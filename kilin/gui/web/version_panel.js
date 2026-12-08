/**
 * Read-only version reporting. The engine owns the inventory and project
 * creation provenance; this controller only correlates and presents them.
 */
"use strict";

class VersionPanel {
  /**
   * Connect the application-wide Versions section to the existing bridge.
   * @param bridge Qt web channel object.
   * @param isBusy Whether an engine operation is in progress.
   * @param project Current open project path, or an empty string.
   */
  constructor(bridge, isBusy, project) {
    this.bridge = bridge;
    this.isBusy = isBusy;
    this.project = project;
    this.panel = this.element("version-panel");
    this.sequence = 0;
    this.request = null;
    this.snapshot = null;
    this.projectPath = project();
    this.needsRefresh = true;
    this.element("version-refresh").addEventListener("click", () => this.refresh());
    this.element("version-copy").addEventListener("click", () => this.copy());
    this.panel.addEventListener("toggle", () => this.refreshIfOpen());
    this.updateControls();
  }

  /** Find a fixed element in the Settings panel. */
  element(id) { return document.getElementById(id); }

  /** Display the version obtained from the executing application. */
  applicationVersion(version) {
    for (const element of document.querySelectorAll("[data-kilin-version]")) {
      element.textContent = typeof version === "string" ? version : "";
    }
  }

  /** Keep requests and clipboard reports separate from stale state. */
  updateControls() {
    this.element("version-refresh").disabled = this.isBusy() || Boolean(this.request);
    this.element("version-copy").disabled = !this.snapshot || Boolean(this.request);
    this.panel.setAttribute("aria-busy", String(Boolean(this.request)));
  }

  /** Discard the previous report when the project or plugin state changes. */
  invalidate() {
    this.request = null;
    this.snapshot = null;
    this.needsRefresh = true;
    this.element("version-inventory").replaceChildren();
    this.element("version-status").textContent = "Refresh to inspect the current versions.";
    this.refreshIfOpen();
  }

  /** Re-read the report when Settings becomes visible again. */
  opened() { this.invalidate(); }

  /** Request fresh state only when the panel is visible and the engine idle. */
  refreshIfOpen() {
    const path = this.project();
    if (path !== this.projectPath) {
      this.projectPath = path;
      this.request = null;
      this.snapshot = null;
      this.needsRefresh = true;
      this.element("version-inventory").replaceChildren();
    }
    this.updateControls();
    if (this.panel.open && !this.element("models-panel").classList.contains("hidden")
        && this.needsRefresh && !this.isBusy() && !this.request) this.refresh();
  }

  /** Read the inventory without reserving the global answer controls. */
  refresh() {
    if (this.isBusy() || this.request) return;
    this.needsRefresh = false;
    this.snapshot = null;
    this.request = { id: String(++this.sequence), project: this.project() };
    this.element("version-inventory").replaceChildren();
    this.element("version-status").textContent = "Reading versions…";
    this.updateControls();
    this.bridge.requestVersions(this.request.id);
  }

  /** Drop an interrupted request without automatically retrying it. */
  interrupted() {
    this.request = null;
    this.snapshot = null;
    this.needsRefresh = false;
    this.element("version-inventory").replaceChildren();
    this.element("version-status").textContent = "Version report interrupted. Refresh to inspect again.";
    this.updateControls();
  }

  /**
   * Make a plain-text label/value row. Plugin-controlled values never become
   * markup, including diagnostics and local paths.
   * @param label Human-readable field name.
   * @param value JSON-compatible value or unknown.
   * @returns The new row.
   */
  row(label, value) {
    const row = document.createElement("div");
    row.className = "version-row";
    const name = document.createElement("span");
    name.textContent = label;
    const content = document.createElement("code");
    content.textContent = value == null ? "Unknown"
      : Array.isArray(value) ? value.join(", ") || "None" : String(value);
    row.append(name, content);
    return row;
  }

  /**
   * Build a collapsible group of plain-text fields or plugin records.
   * @param title Displayed section heading.
   * @param open Whether the section is initially expanded.
   * @returns A details element ready for content.
   */
  group(title, open = false) {
    const group = document.createElement("details");
    group.className = "version-group";
    group.open = open;
    const heading = document.createElement("summary");
    heading.textContent = title;
    group.append(heading);
    return group;
  }

  /**
   * Display one registered, installed or pending plugin record.
   * @param record JSON-compatible record from the core inventory.
   * @returns A version entry with its full identity and diagnostics.
   */
  entry(record) {
    const item = document.createElement("div");
    item.className = "version-entry";
    const heading = document.createElement("strong");
    heading.textContent = record.name ?? record.type_id ?? "Unknown plugin";
    item.append(heading);
    for (const [key, value] of Object.entries(record)) {
      if (key === "name" || key === "type_id") continue;
      const label = key === "api_version" ? "API generation"
        : key === "schema_version" ? "Schema generation"
        : key === "available" ? "Availability"
        : key === "sha256" ? "SHA-256" : key.replaceAll("_", " ");
      item.append(this.row(label, key === "available"
        ? value ? "Active" : "Unavailable" : value));
    }
    return item;
  }

  /**
   * Present the complete core report, without inferring any plugin version.
   * @param snapshot Correlated report with current project provenance.
   */
  render(snapshot) {
    const info = snapshot.inventory;
    const host = this.element("version-inventory");
    host.replaceChildren();
    this.applicationVersion(info.application.version);
    host.append(this.row("KíLín application", info.application.version));
    const contracts = this.group("Compatibility contracts", true);
    for (const [key, value] of Object.entries(info.contracts)) {
      contracts.append(this.row(key.replaceAll("_", " "), value));
    }
    host.append(contracts);
    for (const [key, label] of [["tools", "Tools"], ["project_types", "Project types"],
      ["installed", "Installed user entries"], ["pending", "Pending plugin changes"]]) {
      const records = info[key];
      const group = this.group(`${label} (${records.length})`, key === "pending" && records.length > 0);
      if (records.length === 0) group.append(this.row("Entries", "None"));
      for (const record of records) group.append(this.entry(record));
      host.append(group);
    }
    const formats = this.group("Persistent formats");
    for (const [key, value] of Object.entries(info.persistent_formats)) {
      formats.append(this.row(key.replaceAll("_", " "), value));
    }
    host.append(formats);
    const provenance = this.group("Project creation provenance", Boolean(snapshot.project));
    if (!snapshot.project) provenance.append(this.row("Project", "No open project"));
    else for (const [key, value] of Object.entries(snapshot.creation_provenance)) {
      provenance.append(this.row(key.replaceAll("_", " "), value));
    }
    host.append(provenance);
    const diagnostics = this.group("Inventory diagnostics", Object.keys(info.errors).length > 0);
    diagnostics.append(this.row("Plugin directory", info.directory || null));
    for (const [key, value] of Object.entries(info.errors)) diagnostics.append(this.row(key, value));
    host.append(diagnostics);
  }

  /**
   * Accept only the current request and project, ignoring late replies.
   * @param data Engine version-report event.
   */
  handleEvent(data) {
    if (!this.request || data.request_id !== this.request.id) return;
    const request = this.request;
    this.request = null;
    const origin = data.creation_provenance;
    const originTextFields = [
      "created_with_kilin", "created_with_project_type",
      "created_with_project_type_version", "created_with_project_type_sha256",
    ];
    // The engine validates version semantics; the page requires its complete
    // current protocol record rather than presenting an unknown older origin.
    const validOrigin = !data.project ? origin === null : (
      origin && typeof origin === "object" && !Array.isArray(origin) &&
      Object.keys(origin).length === 5 &&
      originTextFields.every((key) => Object.hasOwn(origin, key) &&
        typeof origin[key] === "string" && origin[key].trim()) &&
      Object.hasOwn(origin, "created_with_project_type_schema_version") &&
      Number.isInteger(origin.created_with_project_type_schema_version) &&
      origin.created_with_project_type_schema_version > 0
    );
    if (request.project !== this.project() || data.project !== request.project) {
      this.element("version-status").textContent = "Project changed. Refresh the version report.";
    } else if (data.error || !data.inventory || !validOrigin) {
      this.element("version-status").textContent = data.error || "Version report unavailable.";
    } else {
      this.snapshot = { inventory: data.inventory, project: data.project,
        creation_provenance: data.creation_provenance };
      this.render(this.snapshot);
      this.element("version-status").textContent = Object.keys(data.inventory.errors).length
        ? "Report contains inventory diagnostics." : "Version report ready.";
    }
    this.updateControls();
  }

  /** Copy the complete snapshot, including collapsed sections, as JSON. */
  copy() {
    if (!this.snapshot || this.request) return;
    this.bridge.copyText(JSON.stringify(this.snapshot, null, 2));
    this.element("version-status").textContent = "Version report copied.";
  }
}

globalThis.VersionPanel = VersionPanel;
