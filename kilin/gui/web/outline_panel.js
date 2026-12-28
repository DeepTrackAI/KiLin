/**
 * The outline of a chat: what KíLín always remembers in it, its topics, and
 * what came out of each question.
 *
 * The core makes the outline from the saved turns. These controllers ask for
 * it, draw it, and mark the selected answer. They never group, filter or
 * recognize anything themselves.
 */
"use strict";

// A chat with fewer questions is as short as its outline.
const OUTLINE_MIN_QUESTIONS = 3;
// Characters of a question that are shown: a message can hold a whole text.
const OUTLINE_QUESTION_LENGTH = 300;
// Milliseconds that the pointer rests on a line before its box opens.
const OUTLINE_HOVER_DELAY = 400;

/**
 * Count things in words, such as "1 topic" or "3 topics". Also for the overview.
 *
 * @param number How many there are.
 * @param one The word for one of them.
 * @returns Number and word.
 */
function outlineCount(number, one) {
  return `${number} ${one}${number === 1 ? "" : "s"}`;
}

/** The whole text of the line under the pointer, in a narrow box next to it. */
class OutlineHover {
  /** Start without a box; the first line that is hovered makes it. */
  constructor() {
    this.box = null;
    this.timer = null;
  }

  /**
   * Show a text while the pointer rests on a line.
   *
   * @param line Element of the line.
   * @param entry Question of the outline; its ``number`` is 0 if it is not
   *   in the chat.
   * @param question Its text.
   * @param outcome What came out of it, or empty.
   */
  attach(line, entry, question, outcome) {
    line.addEventListener("pointerenter", () => {
      clearTimeout(this.timer);
      this.timer = setTimeout(() => this.show(line, entry, question, outcome),
        OUTLINE_HOVER_DELAY);
    });
    line.addEventListener("pointerleave", () => this.hide());
  }

  /** Make the box. A list that scrolls below the pointer closes it. */
  make() {
    this.box = document.createElement("div");
    this.box.className = "outline-hover hidden";
    // The line itself is read aloud.
    this.box.setAttribute("aria-hidden", "true");
    document.body.append(this.box);
    document.addEventListener("scroll", () => this.hide(), true);
  }

  /** Fill the box and place it. */
  show(line, entry, question, outcome) {
    if (!this.box) this.make();
    const parts = [["number", entry.number ? `Question ${entry.number}` : ""],
      ["question", question], ["outcome", outcome]].filter(([, text]) => text);
    this.box.replaceChildren(...parts.map(([name, text]) => {
      const part = document.createElement("p");
      part.className = `outline-hover-${name}`;
      part.textContent = text;
      return part;
    }));
    this.box.classList.remove("hidden");
    const place = line.getBoundingClientRect(), size = this.box.getBoundingClientRect();
    const margin = 12, gap = 8;
    // Beside the column on the right; below a line that is as wide as the page.
    const beside = place.left > window.innerWidth / 2;
    const below = place.bottom + gap;
    const left = beside ? place.left - size.width - gap : place.left;
    const top = beside ? place.top
      : below + size.height <= window.innerHeight - margin ? below
        : place.top - size.height - gap;
    const inside = (value, length, limit) => Math.round(
      Math.max(margin, Math.min(value, limit - length - margin)));
    this.box.style.left = `${inside(left, size.width, window.innerWidth)}px`;
    this.box.style.top = `${inside(top, size.height, window.innerHeight)}px`;
  }

  /** Close the box, also one that would open in a moment. */
  hide() {
    clearTimeout(this.timer);
    this.box?.classList.add("hidden");
  }
}

// One box for the outline and the overview.
const outlineHover = new OutlineHover();

/**
 * The topics of one chat. The first question of a topic is its title; the
 * others stand below it while the topic is open.
 */
class OutlineList {
  /**
   * Draw into an element of the page.
   *
   * @param element Element that belongs to this list alone.
   * @param page What the lines need from the page: ``question(text)`` gives a
   *   question without its attached files; ``open(entry)`` goes to an answer.
   * @param allOpen Whether every topic is open until the user closes it,
   *   instead of only the one with the selected answer.
   */
  constructor(element, page, allOpen = false) {
    this.element = element;
    this.page = page;
    this.allOpen = allOpen;
    // Position of the selected answer, from 1, and the topics that the user
    // opened or closed.
    this.selected = 0;
    this.toggled = new Map();
    this.topics = [];
  }

  /**
   * Draw topics in place of the earlier ones.
   *
   * @param topics Lists of questions, as the core orders them.
   */
  draw(topics) {
    // The line under the pointer may be gone.
    outlineHover.hide();
    this.topics = [];
    this.element.replaceChildren();
    for (const entries of topics) this.element.append(this.topic(entries));
    this.refresh();
  }

  /**
   * Draw one topic.
   *
   * @param entries Its questions, in order.
   * @returns The new element.
   */
  topic(entries) {
    const box = document.createElement("div");
    box.className = "outline-topic";
    const row = document.createElement("div");
    row.className = "outline-first";
    const toggle = document.createElement("button");
    toggle.type = "button";
    toggle.className = "outline-toggle";
    const lines = entries.map((entry) => this.line(entry, entry.outcome));
    const topic = { id: entries[0].turn_uuid, box, toggle, lines };
    toggle.addEventListener("click", () => {
      this.toggled.set(topic.id, !this.isOpen(topic));
      this.refresh();
    });
    row.append(toggle, lines[0].button);
    box.append(row, ...lines.slice(1).map((line) => line.button));
    this.topics.push(topic);
    return box;
  }

  /**
   * Draw one question. A click goes to its answer.
   *
   * @param entry Question of the outline.
   * @param outcome What stands below it, or empty for the question alone.
   * @returns The entry with its new elements.
   */
  line(entry, outcome) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "outline-line";
    const add = (name, text) => {
      const part = document.createElement("span");
      part.className = name;
      part.textContent = text;
      button.append(part);
      return part;
    };
    add("outline-number", String(entry.number));
    let question = this.page.question(entry.question).replace(/\s+/g, " ").trim();
    if (question.length > OUTLINE_QUESTION_LENGTH) {
      question = `${question.slice(0, OUTLINE_QUESTION_LENGTH).trimEnd()}…`;
    }
    add("outline-question", question);
    const result = add("outline-outcome", outcome);
    // The lines are cut after a few rows.
    outlineHover.attach(button, entry, question, outcome);
    button.addEventListener("click", () => {
      outlineHover.hide();
      this.page.open(entry);
    });
    return { entry, button, result };
  }

  /** Find the drawn topic with an answer. */
  topicOf(number) {
    return this.topics.find((topic) => topic.lines.some((line) => line.entry.number === number));
  }

  /** Tell whether a topic shows all its questions. */
  isOpen(topic) {
    return this.toggled.get(topic.id)
      ?? (this.allOpen || topic.lines.some((line) => line.entry.number === this.selected));
  }

  /**
   * Mark the answer that is selected in the chat and open its topic.
   *
   * @param number Position of the answer, from 1; 0 for none.
   */
  select(number) {
    const topic = this.topicOf(number);
    // Opened again when the reading comes back to it.
    if (topic && topic !== this.topicOf(this.selected)) this.toggled.delete(topic.id);
    this.selected = number;
    this.refresh();
  }

  /** Open and mark without drawing anew, so that the focus stays. */
  refresh() {
    for (const topic of this.topics) {
      const open = this.isOpen(topic), count = topic.lines.length;
      const action = open ? "Close this topic" : "Open this topic";
      topic.box.classList.toggle("open", open);
      topic.toggle.setAttribute("aria-expanded", String(open));
      topic.toggle.setAttribute("aria-label", action);
      topic.toggle.title = action;
      topic.lines.forEach((line, position) => {
        line.button.classList.toggle("hidden", position > 0 && !open);
        const here = line.entry.number === this.selected;
        line.button.classList.toggle("here", here);
        if (here) line.button.setAttribute("aria-current", "true");
        else line.button.removeAttribute("aria-current");
      });
      topic.lines[0].result.textContent = open ? topic.lines[0].entry.outcome
        : count > 1 ? outlineCount(count, "question") : "";
    }
  }
}

/** The section of the right column with the outline of the chat on screen. */
class OutlinePanel {
  /**
   * Connect the section to the page.
   *
   * @param bridge Qt web channel object.
   * @param page What the panel needs from the page, besides what its lines
   *   need: ``chat()`` gives ``project`` and ``conversation_id`` of the open
   *   chat; ``idle()`` whether the engine can be asked; ``name()`` the name
   *   of the chat on screen; ``copy(text)`` fills the clipboard;
   *   ``remembered`` draws and changes the entries (``RememberedEntries``).
   */
  constructor(bridge, page) {
    this.bridge = bridge;
    this.page = page;
    this.requestId = 0;
    this.timer = null;
    // Of the open chat, and of the one read while an answer is generated.
    this.outline = null;
    this.read = null;
    this.reading = false;
    this.list = new OutlineList(this.element("outline-list"), page);
    this.element("outline-copy").addEventListener("click", () => this.copy());
  }

  /** Find a fixed element of the section. */
  element(id) { return document.getElementById(id); }

  /** Ask for the outline of the open chat; several changes ask once. */
  request() {
    clearTimeout(this.timer);
    if (!this.page.idle()) return;
    this.timer = setTimeout(() => {
      if (!this.page.idle()) return;
      this.bridge.requestOutline(JSON.stringify({
        ...this.page.chat(), request_id: ++this.requestId,
      }));
    }, 100);
  }

  /**
   * Accept the reply to the latest request for the open chat.
   *
   * @param data The ``outline`` event.
   */
  receive(data) {
    const chat = this.page.chat();
    if (data.request_id !== this.requestId || data.project !== chat.project
        || data.conversation_id !== chat.conversation_id) return;
    this.outline = data.error ? null : data;
    if (!this.reading) this.draw();
  }

  /**
   * Another chat is open. The section keeps its place until the reply.
   *
   * @param turns Number of its saved turns.
   */
  opened(turns) {
    this.outline = null;
    this.reading = false;
    this.clear();
    this.page.remembered.show(null);
    if (turns < OUTLINE_MIN_QUESTIONS) this.element("outline-panel").classList.add("hidden");
  }

  /**
   * Show the outline of a chat that is only read.
   *
   * @param outline Its outline, or null if it could not be made.
   */
  show(outline) {
    this.read = outline;
    this.reading = true;
    this.list.toggled.clear();
    this.draw();
  }

  /**
   * The user changed what KíLín remembers, or could not.
   *
   * @param data The ``remembered`` event, with the entries of the open chat.
   */
  changed(data) {
    if (this.outline && !data.error) {
      const { remembered, forgotten, revision } = data;
      Object.assign(this.outline, { remembered, forgotten, revision });
      if (!this.reading) this.draw();
    }
    this.request();
  }

  /** Back in the open chat, where an answer may have been completed. */
  returned() {
    this.reading = false;
    this.list.toggled.clear();
    this.draw();
    this.request();
  }

  /** Take the lines away, for example of a chat that is closed. */
  clear() {
    this.list.toggled.clear();
    this.drawTopics(null);
    this.element("outline-remembered-list").replaceChildren();
  }

  /** Draw the outline of the chat on screen. */
  draw() {
    const outline = this.reading ? this.read : this.outline;
    const entries = outline?.remembered ?? [];
    const topics = Boolean(outline) && outline.questions >= OUTLINE_MIN_QUESTIONS;
    this.page.remembered.show(outline);
    this.element("outline-panel").classList.toggle("hidden", !topics && !entries.length);
    // As high as its lines if it has nothing but these.
    this.element("outline-panel").classList.toggle("outline-short", !topics);
    this.element("outline-remembered").classList.toggle("hidden", !entries.length);
    this.element("outline-remembered-count").textContent = `(${entries.length})`;
    this.element("outline-remembered-list").replaceChildren(...this.page.remembered.list(
      entries, (entry) => (entry.project ? "Whole project" : "This chat"),
      (entry) => this.page.open({ number: entry.question })));
    if (!topics) this.list.toggled.clear();
    this.drawTopics(topics ? outline : null);
  }

  /**
   * Draw the topics, and the questions that the documents do not answer.
   *
   * @param outline Outline of the chat on screen, or null for none.
   */
  drawTopics(outline) {
    this.element("outline-count").textContent = !outline ? ""
      : `${outlineCount(outline.topics.length, "topic")}`
        + ` · ${outlineCount(outline.questions, "question")}`;
    this.list.draw(outline?.topics ?? []);
    const missing = this.element("outline-missing");
    missing.replaceChildren();
    if (outline?.not_found.length) {
      const heading = document.createElement("p");
      heading.textContent = "Not found in the documents";
      missing.append(heading, ...outline.not_found.map(
        (entry) => this.list.line(entry, "").button));
    }
    if (outline) this.reveal();
  }

  /**
   * Mark the answer that is selected in the chat.
   *
   * @param number Position of the answer, from 1; 0 for none.
   */
  select(number) {
    const box = this.list.topicOf(number)?.box;
    const top = box?.getBoundingClientRect().top;
    this.list.select(number);
    if (!box) return;
    // A topic that closes above this one does not move it.
    this.element("outline-panel").scrollTop += box.getBoundingClientRect().top - top;
    this.reveal();
  }

  /** Scroll the section, not the chat, to the marked line. */
  reveal() {
    const panel = this.element("outline-panel");
    const line = panel.querySelector(".outline-line.here");
    if (!line) return;
    const place = line.getBoundingClientRect(), view = panel.getBoundingClientRect();
    // The heading of the section stays at its top, above the lines.
    const top = Math.max(view.top, this.element("outline-title").getBoundingClientRect().bottom);
    if (place.top < top) panel.scrollTop -= top - place.top + 8;
    else if (place.bottom > view.bottom) panel.scrollTop += place.bottom - view.bottom + 8;
  }

  /** Copy the outline as text, under the name of the chat. */
  copy() {
    const outline = this.reading ? this.read : this.outline;
    if (!outline) return;
    this.page.copy(`# ${this.page.name()}\n\n${outline.markdown}\n`);
    const button = this.element("outline-copy");
    button.textContent = "Copied";
    setTimeout(() => { button.textContent = "Copy outline"; }, 1500);
  }
}

globalThis.OutlinePanel = OutlinePanel;
