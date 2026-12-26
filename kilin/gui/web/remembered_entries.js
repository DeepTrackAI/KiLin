/**
 * What KíLín always remembers, in the user's words.
 *
 * The core keeps the entries and decides where they hold. This controller
 * lists them, shows them below the message in which they were said, and sends
 * what the user clicks. It changes no words and recognizes nothing.
 */
"use strict";

class RememberedEntries {
  /**
   * Prepare the entries of all chats.
   *
   * @param bridge Qt web channel object.
   * @param page What the entries need from the page: ``chat()`` gives
   *   ``project`` and ``conversation_id`` of the open chat; ``idle()`` whether
   *   the engine takes a change; ``turns()`` lists the turns on screen, each
   *   with its ``element``, the saved ``turn`` and the ``earlier`` ones that
   *   it replaced; ``ask(item)`` asks the question of a turn again, from the
   *   documents; ``changed(data)`` tells the page that a change was saved,
   *   or why not.
   */
  constructor(bridge, page) {
    this.bridge = bridge;
    this.page = page;
    this.requestId = 0;
    // The change that is being saved, with what to do after it.
    this.pending = null;
    // Revision that the core sent last. A change has to name it.
    this.revision = "";
    // Of the chat on screen: its entries, and the positions of the
    // confirmations that no longer hold.
    this.entries = [];
    this.forgotten = new Set();
    // What an element shows now, to draw it again only after a change.
    this.drawn = new WeakMap();
  }

  /**
   * Show the entries of the chat on screen below its messages.
   *
   * @param outline Outline of the chat, or null while it is not known.
   */
  show(outline) {
    this.entries = outline?.remembered ?? [];
    this.forgotten = new Set(outline?.forgotten ?? []);
    if (outline) this.revision = outline.revision;
    this.refresh();
  }

  /**
   * Draw a list of entries.
   *
   * @param entries Entries, as the core orders them.
   * @param place Gives the text that tells where an entry holds or was said.
   * @param open Goes to the message in which an entry was said.
   * @returns The new elements.
   */
  list(entries, place, open) {
    return entries.map((entry) => {
      const line = document.createElement("div");
      const words = document.createElement(entry.question ? "button" : "p");
      line.className = "remembered-entry";
      words.className = "remembered-words";
      words.textContent = entry.text;
      if (entry.question) {
        words.type = "button";
        words.title = "Go to this message";
        words.addEventListener("click", () => open(entry));
      }
      const row = this.controls([entry], place(entry), entry.number);
      line.append(words, row);
      return line;
    });
  }

  /**
   * Make the buttons for entries of one message.
   *
   * @param entries Its entries, or some of them.
   * @param text What stands in front of the buttons, or empty.
   * @param number Position of the only entry that they change, or null for
   *   all entries of the message.
   * @returns The new element.
   */
  controls(entries, text, number = null) {
    const row = document.createElement("div");
    row.className = "remembered-controls";
    if (text) {
      const label = document.createElement("span");
      label.textContent = text;
      row.append(label);
    }
    const [first] = entries;
    const change = (operation) => this.change(operation, { ...first, number });
    if (entries.some((entry) => !entry.project)) {
      row.append(this.button("For the whole project", () => change("for_project")));
    }
    if (first) row.append(this.button("Remove", () => change("forget")));
    return row;
  }

  /** Make a button that changes an entry. */
  button(text, action) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "remembered-change";
    button.textContent = text;
    button.disabled = !this.usable();
    button.addEventListener("click", (event) => {
      event.stopPropagation();
      action();
    });
    return button;
  }

  /**
   * Make the icon "Remember this" for the row below a message.
   *
   * @param turn Saved turn.
   * @param role Whose message it is: user or assistant.
   * @returns The new button, or null below an answer that only tells what is
   *   in the chat.
   */
  icon(turn, role) {
    const own = turn.parameters?.about_chat || turn.parameters?.intent === "remembering";
    if (role === "assistant" && own) return null;
    const button = document.createElement("button");
    button.type = "button";
    button.className = "message-action message-remember";
    button.dataset.role = role;
    button.innerHTML = '<svg aria-hidden="true" viewBox="0 0 24 24"><path d="M5 4h14v17l-7-5-7 5z"/></svg>';
    button.addEventListener("click", (event) => {
      event.stopPropagation();
      const item = button.closest(".turn");
      const [first] = this.of(this.page.turns().find(({ element }) => element === item), role);
      if (first) this.change("forget", { ...first, number: null });
      else this.change("remember", { turn_uuid: turn.conversation_turn_uuid, role, number: null });
    });
    return button;
  }

  /**
   * Tell below an answer what the user asked KíLín to remember about it.
   *
   * @param answer Element of the whole answer.
   * @param turn Saved turn.
   */
  below(answer, turn) {
    const words = turn.parameters?.remembered?.shown ?? [];
    if (!words.length) return;
    const note = document.createElement("div"), title = document.createElement("p");
    note.className = "remembered-shown";
    title.textContent = "You asked KíLín to remember:";
    note.append(title, ...words.map((text) => {
      const quote = document.createElement("blockquote");
      quote.textContent = text;
      return quote;
    }));
    answer.append(note);
  }

  /** Find the entries of one message of a turn, also from replaced turns. */
  of({ turn, earlier }, role) {
    const turns = new Set([turn, ...earlier].map((item) => item.conversation_turn_uuid));
    return this.entries.filter((entry) => entry.role === role && turns.has(entry.turn_uuid));
  }

  /** Tell whether the engine takes a change. */
  usable() { return this.page.idle() && !this.pending && Boolean(this.revision); }

  /** Bring everything on screen up to date. */
  refresh() {
    for (const shown of this.page.turns()) {
      for (const role of ["user", "assistant"]) this.message(shown, role);
    }
    for (const button of document.querySelectorAll(
      ".remembered-change, .message-remember, .remembered-instead")) {
      button.disabled = !this.usable();
    }
  }

  /**
   * Show at one message whether KíLín remembers something of it.
   *
   * @param shown Turn on screen.
   * @param role Whose message it is: user or assistant.
   */
  message(shown, role) {
    const { element, turn } = shown, entries = this.of(shown, role);
    const icon = [...element.children].filter((row) => row.matches(".message-actions"))
      .map((row) => row.querySelector(`.message-remember[data-role=${role}]`)).find(Boolean);
    const row = icon?.closest(".message-actions");
    if (icon) {
      icon.classList.toggle("feedback-active", entries.length > 0);
      // A row with a mark stays visible.
      row.classList.toggle("feedback-selected", Boolean(row.querySelector(".feedback-active")));
      icon.setAttribute("aria-pressed", String(entries.length > 0));
      icon.title = entries.length ? "Remembered. Click to remove it." : "Remember this";
      icon.setAttribute("aria-label", icon.title);
    }
    if (turn.parameters?.intent === "remembering") {
      if (role === "user") this.confirmation(shown, entries);
      return;
    }
    let note = [...element.children].find((item) => item.matches(`.remembered-note[data-role=${role}]`));
    if (!entries.length || !icon) {
      note?.remove();
      return;
    }
    if (!note) {
      note = document.createElement("div");
      note.className = "remembered-note";
      note.dataset.role = role;
      row.after(note);
    }
    this.fill(note, entries.map((entry) => [entry]), ([entry]) => this.controls([entry],
      `Remembered for ${entry.project ? "the whole project" : "this chat"}: “${entry.text}”`,
      entry.number));
  }

  /**
   * Draw the rows of an element again if something about them has changed, so
   * that the focus stays otherwise.
   */
  fill(element, items, draw) {
    const state = JSON.stringify(items);
    if (this.drawn.get(element) === state) return;
    this.drawn.set(element, state);
    element.replaceChildren(...items.map(draw));
  }

  /**
   * Put the buttons below an answer that only confirms something.
   *
   * @param shown Turn on screen.
   * @param entries What KíLín remembers of its message.
   */
  confirmation({ element, turn }, entries) {
    const answer = [...element.children].find((item) => item.matches(".answer-message"));
    if (!answer) return;
    let box = answer.querySelector(".remembered-confirmed");
    if (!box) {
      box = document.createElement("div");
      box.className = "remembered-confirmed";
      const instead = document.createElement("button");
      instead.type = "button";
      // Taken back like the offer below an answer from the chat.
      instead.className = "chat-answer-documents remembered-instead";
      instead.textContent = "Answer this instead";
      instead.title = "Do not remember it, and answer the message from the documents";
      instead.addEventListener("click", (event) => {
        event.stopPropagation();
        this.instead(element);
      });
      box.append(document.createElement("div"), instead);
      answer.append(box);
    }
    const made = turn.parameters.remembered?.made ?? [];
    const gone = made.length > 0 && this.forgotten.has(Number(element.dataset.turnIndex) + 1);
    const now = entries.length > 0 && entries.every((entry) => entry.project)
      && made.some((entry) => !entry.project);
    this.fill(box.children[0], entries.length || gone ? [[gone, ...entries]] : [],
      () => this.controls(entries, gone ? "No longer remembered."
        : now ? "Now for the whole project." : ""));
  }

  /** Remove what a message asked to remember, then ask the documents. */
  instead(element) {
    if (!this.usable()) return;
    const [first] = this.of(this.page.turns().find((shown) => shown.element === element), "user");
    const ask = () => this.page.ask(element);
    if (first) this.change("forget", { ...first, number: null }, ask);
    else ask();
  }

  /**
   * Send a change.
   *
   * @param operation remember, forget or for_project.
   * @param entry Entry, or the message, that it concerns.
   * @param then What to do after it was saved.
   */
  change(operation, entry, then = null) {
    if (!this.usable()) return;
    const chat = this.page.chat();
    this.pending = { id: ++this.requestId, then };
    this.refresh();
    this.bridge.changeRemembered(JSON.stringify({
      project: chat.project, conversation_id: entry.conversation_id || chat.conversation_id,
      operation, turn_uuid: entry.turn_uuid, role: entry.role, number: entry.number,
      revision: this.revision, request_id: this.requestId,
    }));
  }

  /**
   * Accept the reply to a change.
   *
   * @param data The ``remembered`` event.
   */
  changed(data) {
    if (!this.pending || data.request_id !== this.pending.id
        || !["remember", "forget", "for_project"].includes(data.operation)) return;
    const { then } = this.pending;
    this.pending = null;
    if (data.error) this.refresh();
    else this.show(data);
    // Also after an error: something else may have changed the entries.
    this.page.changed(data);
    if (!data.error) then?.();
  }
}

globalThis.RememberedEntries = RememberedEntries;
