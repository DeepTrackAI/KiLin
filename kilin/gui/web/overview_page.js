/**
 * The overview of a project: what KíLín always remembers in it, and every chat
 * with its topics, in place of the chat.
 *
 * The core makes the overview from the saved chats. This controller asks for
 * it, draws it, and sends which chats the user keeps out. It never groups,
 * filters or recognizes anything itself.
 */
"use strict";

class OverviewPage {
  /**
   * Connect the overview to the page.
   *
   * @param bridge Qt web channel object.
   * @param page What the overview needs from the page: ``project()`` gives the
   *   open project; ``order()`` the chats as they are listed; ``current()``
   *   the chat on screen; ``idle()`` whether the engine takes a change;
   *   ``visible(open)`` shows the overview or the chat; ``question(text)`` a
   *   question without its attached files; ``day(time)`` a saved time as a
   *   day; ``open(chat, number)`` goes to an answer of a chat; ``copy(text)``
   *   fills the clipboard; ``remembered`` draws and changes the entries
   *   (``RememberedEntries``).
   */
  constructor(bridge, page) {
    this.bridge = bridge;
    this.page = page;
    this.isOpen = false;
    this.requestId = 0;
    this.changeId = 0;
    this.timer = null;
    // Whether a change of a switch is being saved.
    this.pending = false;
    this.overview = null;
    // The chat one came from, and the chats that the user opened or closed.
    this.origin = "";
    this.toggled = new Map();
    this.lists = new Map();
    this.switches = [];
    this.element("overview-copy").addEventListener("click", () => this.copy());
  }

  /** Find a fixed element of the overview. */
  element(id) { return document.getElementById(id); }

  /** Show the overview, or go back to the chat. */
  toggle() {
    if (this.isOpen) this.hide();
    else this.show();
  }

  /** Show the overview in place of the chat. */
  show() {
    this.isOpen = true;
    this.pending = false;
    this.origin = this.page.current();
    this.toggled.clear();
    this.lists.clear();
    // The last one stays until the reply, unless another project is open.
    if (this.overview?.project !== this.page.project()) this.overview = null;
    this.fail("");
    this.draw();
    this.element("overview").scrollTop = 0;
    this.page.visible(true);
    this.request(0);
  }

  /** A chat is shown again. */
  hide() {
    clearTimeout(this.timer);
    if (!this.isOpen) return;
    this.isOpen = false;
    this.page.visible(false);
  }

  /**
   * Ask for the overview while it is open; several changes ask once.
   *
   * @param delay Milliseconds to wait for further changes.
   */
  request(delay = 100) {
    clearTimeout(this.timer);
    if (!this.isOpen) return;
    this.refresh();
    this.timer = setTimeout(() => this.bridge.requestOverview(JSON.stringify({
      project: this.page.project(), order: this.page.order(),
      request_id: ++this.requestId,
    })), delay);
  }

  /**
   * Accept the reply to the latest request.
   *
   * @param data The ``project_overview`` event.
   */
  receive(data) {
    if (!this.isOpen || data.request_id !== this.requestId
        || data.project !== this.page.project()) return;
    if (data.error) {
      this.fail(`Could not read the chats: ${data.error}`);
      return;
    }
    this.overview = data;
    this.draw();
  }

  /**
   * Accept the reply to a change of the switch.
   *
   * @param data The ``remembered`` event.
   */
  changed(data) {
    if (!["keep_out", "include"].includes(data.operation)
        || !this.isOpen || data.request_id !== this.changeId
        || data.project !== this.page.project()) return;
    this.pending = false;
    // Sets the switches back if nothing was saved.
    this.draw();
    if (data.error) this.fail(`Could not save the change: ${data.error}`);
    this.request(0);
  }

  /** Show what went wrong, or nothing. */
  fail(message) {
    const note = this.element("overview-error");
    note.textContent = message;
    note.classList.toggle("hidden", !message);
  }

  /** Draw the overview that the core sent last. */
  draw() {
    const overview = this.overview;
    const host = this.element("overview-chats"), missing = this.element("overview-missing");
    this.switches = [];
    this.element("overview-copy").disabled = !overview;
    for (const id of ["overview-name", "topbar-overview-name"]) {
      this.element(id).textContent = overview?.name ?? "";
    }
    this.element("overview-count").textContent = !overview ? "Reading the chats…"
      : `${outlineCount(overview.chats.length, "chat")}`
        + ` · ${outlineCount(overview.questions, "question")}`;
    const entries = overview?.remembered ?? [];
    if (overview) this.page.remembered.revision = overview.revision;
    this.element("overview-remembered").classList.toggle("hidden", !entries.length);
    this.element("overview-remembered-list").replaceChildren(
      ...this.entries(entries, (entry) => entry.name));
    host.replaceChildren(...(overview?.chats ?? []).map((chat) => this.chat(chat)));
    missing.replaceChildren();
    if (overview?.not_found.length) {
      const heading = document.createElement("p");
      heading.textContent = "Not found in the documents";
      missing.append(heading, ...overview.not_found.map((entry) =>
        this.list(entry.conversation_id).line(entry, entry.name).button));
    }
    const kept = overview?.kept_out ?? [];
    this.element("overview-kept-out").classList.toggle("hidden", !kept.length);
    this.element("overview-kept-out-count").textContent = `(${kept.length})`;
    this.element("overview-kept-out-list").replaceChildren(...kept.map((chat) => {
      const row = document.createElement("div"), name = document.createElement("span");
      row.className = "overview-kept-out";
      name.textContent = chat.name;
      row.append(name, this.inOverview(chat, false));
      return row;
    }));
    this.refresh();
  }

  /**
   * Give the topics of a chat, with what the user opened and closed there.
   *
   * @param id Identity of the chat.
   * @returns Its list, which stays the same when the overview is drawn again.
   */
  list(id) {
    if (!this.lists.has(id)) {
      this.lists.set(id, new OutlineList(document.createElement("div"), {
        question: this.page.question,
        open: (entry) => this.page.open(id, entry.number),
      }, true));
    }
    return this.lists.get(id);
  }

  /**
   * Draw one chat: a line with its name, and its topics below it.
   *
   * @param chat Chat of the overview.
   * @returns The new element.
   */
  chat(chat) {
    const box = document.createElement("section"), head = document.createElement("button");
    box.className = "overview-chat";
    box.dataset.conversationId = chat.conversation_id;
    head.type = "button";
    head.className = "overview-chat-head";
    head.addEventListener("click", () => {
      this.toggled.set(chat.conversation_id, !this.shows(chat.conversation_id));
      this.refresh();
    });
    for (const [name, text] of [["overview-chat-name", chat.name], ["overview-chat-detail",
      [this.page.day(chat.last_question), outlineCount(chat.questions, "question")]
        .filter(Boolean).join(" · ")]]) {
      const part = document.createElement("span");
      part.className = name;
      part.textContent = text;
      head.append(part);
    }
    const body = document.createElement("div"), line = document.createElement("div");
    body.className = "overview-chat-body";
    line.className = "overview-chat-line";
    line.append(this.continues(chat.continues), this.inOverview(chat, true));
    const list = this.list(chat.conversation_id);
    list.draw(chat.topics);
    body.append(line);
    if (chat.remembered.length) {
      const box = document.createElement("div"), heading = document.createElement("p");
      box.className = "overview-chat-remembered";
      heading.className = "remembered-title";
      heading.textContent = "Always remembered in this chat";
      box.append(heading, ...this.entries(chat.remembered, () => ""));
      body.append(box);
    }
    body.append(list.element);
    box.append(head, body);
    return box;
  }

  /** Draw what KíLín remembers, with a link to where it was said. */
  entries(entries, place) {
    return this.page.remembered.list(entries, place,
      (entry) => this.page.open(entry.conversation_id, entry.question));
  }

  /**
   * Tell where a branch goes on.
   *
   * @param origin Chat, name and position of the last shared question, or
   *   null for a chat that is no branch.
   * @returns The new element, empty without an origin.
   */
  continues(origin) {
    const note = document.createElement("p");
    note.className = "hint";
    if (origin) {
      const link = document.createElement("button");
      link.type = "button";
      link.className = "overview-origin";
      link.textContent = origin.name;
      link.addEventListener("click", () =>
        this.page.open(origin.conversation_id, origin.number));
      note.append("Continues ", link, ` after question ${origin.number}`);
    }
    return note;
  }

  /**
   * Make the switch that keeps a chat in the overview or out of it.
   *
   * @param chat Chat of the overview.
   * @param included Whether it is in the overview.
   * @returns The new element.
   */
  inOverview(chat, included) {
    const label = document.createElement("label"), input = document.createElement("input");
    label.className = "check-row overview-switch";
    input.type = "checkbox";
    input.checked = included;
    input.setAttribute("aria-label", `“${chat.name}” in the overview`);
    input.addEventListener("change", () => {
      this.pending = true;
      this.fail("");
      this.refresh();
      this.bridge.changeRemembered(JSON.stringify({
        project: this.page.project(), operation: input.checked ? "include" : "keep_out",
        conversation_id: chat.conversation_id, revision: this.overview.revision,
        request_id: ++this.changeId,
      }));
    });
    label.append("In the overview", input);
    this.switches.push({ label, input });
    return label;
  }

  /** Tell whether a chat shows its topics. */
  shows(id) { return this.toggled.get(id) ?? id === this.origin; }

  /** Open, close and enable without drawing anew, so that the focus stays. */
  refresh() {
    for (const box of this.element("overview-chats").children) {
      const open = this.shows(box.dataset.conversationId);
      box.classList.toggle("open", open);
      box.querySelector(".overview-chat-head").setAttribute("aria-expanded", String(open));
    }
    const usable = this.page.idle() && !this.pending;
    for (const { label, input } of this.switches) {
      input.disabled = !usable;
      label.title = usable || this.pending ? "" : "Can be changed when the answer is finished";
    }
  }

  /** Copy the overview as text. */
  copy() {
    if (!this.overview) return;
    this.page.copy(`${this.overview.markdown}\n`);
    const button = this.element("overview-copy");
    button.textContent = "Copied";
    setTimeout(() => { button.textContent = "Copy overview"; }, 1500);
  }
}

globalThis.OverviewPage = OverviewPage;
