// The whole page of the app in Node.js: _page_support.py explains it.
"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

// ---------------------------------------------------------------- elements

const VOID = new Set(["area", "br", "circle", "col", "hr", "img", "input",
  "line", "link", "meta", "path", "polyline", "rect"]);
const TEXTS = ["class", "for", "href", "id", "max", "min", "name",
  "placeholder", "src", "step", "title", "type"];
const SWITCHES = ["disabled", "hidden", "multiple", "open", "readonly",
  "required"];
const kebab = (name) => name.replace(/[A-Z]/g, (x) => `-${x.toLowerCase()}`);
const camel = (name) => name.replace(/-(\w)/g, (_, x) => x.toUpperCase());

class Node {
  constructor(tag, data = "") {
    Object.assign(this, { tag, data, attributes: {}, childNodes: [],
      parentNode: null, listeners: {}, scrollTop: 0, scrollHeight: 0 });
    const values = {};
    this.style = {
      setProperty(name, value) { values[name] = value; },
      getPropertyValue: (name) => values[name] ?? "",
      removeProperty(name) { delete values[name]; },
    };
    this.dataset = new Proxy(this.attributes, {
      get: (all, name) => all[`data-${kebab(String(name))}`],
      set: (all, name, value) => {
        all[`data-${kebab(name)}`] = String(value);
        return true;
      },
      deleteProperty: (all, name) => delete all[`data-${kebab(name)}`],
      has: (all, name) => `data-${kebab(String(name))}` in all,
    });
    const names = () => (this.className || "").split(/\s+/).filter(Boolean);
    const set = (list) => { this.className = [...new Set(list)].join(" "); };
    this.classList = {
      add: (...added) => set([...names(), ...added]),
      remove: (...gone) => set(names().filter((x) => !gone.includes(x))),
      contains: (name) => names().includes(name),
      toggle: (name, on = !names().includes(name)) => {
        this.classList[on ? "add" : "remove"](name);
        return Boolean(on);
      },
    };
  }
  get nodeType() { return this.tag === "#text" ? 3 : 1; }
  get nodeName() {
    return this.tag === "#text" ? this.tag : this.tag.toUpperCase();
  }
  get tagName() { return this.nodeName; }
  get children() { return this.childNodes.filter((x) => x.nodeType === 1); }
  get childElementCount() { return this.children.length; }
  get firstChild() { return this.childNodes[0] ?? null; }
  get parentElement() { return this.parentNode; }
  get isConnected() { return document.documentElement.contains(this); }
  get textContent() {
    return this.nodeType === 3 ? this.data
      : this.childNodes.map((x) => x.textContent).join("");
  }
  set textContent(text) {
    if (this.nodeType === 3) this.data = String(text ?? "");
    else this.replaceChildren(...(text === "" || text == null ? [] : [text]));
  }
  set innerHTML(text) { this.replaceChildren(...parse(text)); }
  // The tree.
  place(items, at) {
    const nodes = items.flatMap((x) => (x?.tag === "#fragment"
      ? [...x.childNodes]
      : x instanceof Node ? x : new Node("#text", String(x))));
    const next = this.childNodes[at];
    nodes.forEach((x) => x.remove());
    const index = next && !nodes.includes(next)
      ? this.childNodes.indexOf(next) : Math.min(at, this.childNodes.length);
    this.childNodes.splice(index, 0, ...nodes);
    nodes.forEach((x) => { x.parentNode = this; });
  }
  append(...items) { this.place(items, this.childNodes.length); }
  prepend(...items) { this.place(items, 0); }
  before(...items) {
    this.parentNode.place(items, this.parentNode.childNodes.indexOf(this));
  }
  after(...items) {
    this.parentNode.place(items, this.parentNode.childNodes.indexOf(this) + 1);
  }
  insertBefore(item, next) {
    this.place([item], next ? this.childNodes.indexOf(next)
      : this.childNodes.length);
  }
  remove() {
    if (this.contains(document.activeElement)) document.activeElement.blur();
    const { parentNode } = this;
    if (parentNode) {
      parentNode.childNodes = parentNode.childNodes.filter((x) => x !== this);
    }
    this.parentNode = null;
  }
  replaceWith(...items) { this.before(...items); this.remove(); }
  replaceChild(item, old) { old.replaceWith(item); }
  replaceChildren(...items) {
    [...this.childNodes].forEach((x) => x.remove());
    this.append(...items);
  }
  contains(node) {
    for (let x = node; x; x = x.parentNode) if (x === this) return true;
    return false;
  }
  all(found = []) {
    for (const x of this.childNodes) {
      if (x.nodeType !== 1) continue;
      found.push(x);
      x.all(found);
    }
    return found;
  }
  // Attributes.
  getAttribute(name) { return this.attributes[name] ?? null; }
  hasAttribute(name) { return name in this.attributes; }
  setAttribute(name, value) { this.attributes[name] = String(value); }
  removeAttribute(name) { delete this.attributes[name]; }
  // Values of fields.
  get options() { return this.all().filter((x) => x.tag === "option"); }
  get selectedOptions() { return this.options.filter((x) => x.selected); }
  get selected() {
    if (this.chosen !== undefined) return this.chosen;
    const list = this.closest("select");
    if (list?.multiple) return this.hasAttribute("selected");
    const all = list?.options ?? [];
    const set = all.find((x) => x.chosen ?? x.hasAttribute("selected"));
    return (set ?? all[0]) === this;
  }
  set selected(on) {
    const list = this.closest("select");
    if (on && !list?.multiple) {
      list?.options.forEach((x) => { x.chosen = false; });
    }
    this.chosen = Boolean(on);
  }
  get selectedIndex() { return this.options.findIndex((x) => x.selected); }
  set selectedIndex(index) {
    this.options.forEach((x, at) => { x.chosen = at === index; });
  }
  get value() {
    if (this.tag === "select") return this.selectedOptions[0]?.value ?? "";
    return this.typed ?? this.attributes.value
      ?? (["option", "textarea"].includes(this.tag) ? this.textContent
        : this.tag === "input" ? "" : undefined);
  }
  set value(value) {
    const text = String(value ?? "");
    if (this.tag === "select") {
      this.options.forEach((x) => { x.chosen = x.value === text; });
    } else if (this.isMark || this.tag === "option") {
      this.attributes.value = text;
    } else this.typed = text;
  }
  get isMark() {
    return this.tag === "input" && ["checkbox", "radio"].includes(this.type);
  }
  get checked() { return this.marked ?? this.hasAttribute("checked"); }
  set checked(on) {
    if (on && this.type === "radio" && this.name) {
      document.querySelectorAll(`input[name="${this.name}"]`)
        .forEach((x) => { x.marked = false; });
    }
    this.marked = Boolean(on);
  }
  checkValidity() { return true; }
  // Events and what a click does by itself.
  addEventListener(name, handler, options) {
    (this.listeners[name] ??= []).push({ handler, once: options?.once });
  }
  removeEventListener(name, handler) {
    this.listeners[name] = (this.listeners[name] ?? [])
      .filter((x) => x.handler !== handler);
  }
  dispatchEvent(event) {
    event.target ??= this;
    for (let at = this; at; at = event.bubbles ? at.parentNode : null) {
      event.currentTarget = at;
      for (const one of [...(at.listeners[event.type] ?? [])]) {
        if (one.once) at.removeEventListener(event.type, one.handler);
        one.handler.call(at, event);
      }
      if (event.stopped) break;
    }
    return !event.defaultPrevented;
  }
  click() {
    if (this.disabled) return;
    if (this.isMark) this.checked = this.type === "radio" || !this.checked;
    if (!this.dispatchEvent(new Event("click"))) return;
    if (this.isMark) this.dispatchEvent(new Event("change"));
    if (this.tag === "button" && ["", "submit"].includes(this.type)) {
      this.closest("form")?.requestSubmit();
    }
    if (this.tag === "summary") {
      this.parentNode.open = !this.parentNode.open;
      this.parentNode.dispatchEvent(new Event("toggle", { bubbles: false }));
    }
  }
  focus() {
    if (document.activeElement === this) return;
    document.activeElement?.blur();
    document.activeElement = this;
    this.dispatchEvent(new Event("focus", { bubbles: false }));
  }
  blur() {
    if (document.activeElement !== this) return;
    document.activeElement = null;
    this.dispatchEvent(new Event("blur", { bubbles: false }));
  }
  requestSubmit() { this.dispatchEvent(new Event("submit")); }
  showModal() { this.open = true; }
  close(value) {
    if (!this.open) return;
    this.open = false;
    if (value !== undefined) this.returnValue = value;
    this.dispatchEvent(new Event("close", { bubbles: false }));
  }
  select() {}
  setSelectionRange() {}
  scrollIntoView() {}
  scrollTo() {}
  getBoundingClientRect() {
    return { top: 0, bottom: 0, left: 0, right: 0, width: 0, height: 0 };
  }
  getClientRects() { return this.closest(".hidden") ? [] : [{}]; }
  // Selectors.
  matches(selector) { return groups(selector).some((x) => fits(this, x)); }
  closest(selector) {
    return this.matches(selector) ? this
      : this.parentNode?.closest(selector) ?? null;
  }
  querySelectorAll(selector) {
    const wanted = groups(selector);
    return this.all().filter((x) => wanted.some((one) => fits(x, one, this)));
  }
  querySelector(selector) {
    return this.querySelectorAll(selector)[0] ?? null;
  }
}
Node.TEXT_NODE = 3;
for (const name of TEXTS) {
  Object.defineProperty(Node.prototype,
    { class: "className", for: "htmlFor" }[name] ?? name, {
      get() { return this.attributes[name] ?? ""; },
      set(value) { this.attributes[name] = String(value); },
    });
}
for (const name of SWITCHES) {
  Object.defineProperty(Node.prototype, camel(name), {
    get() { return name in this.attributes; },
    set(on) {
      if (on) this.attributes[name] = "";
      else delete this.attributes[name];
    },
  });
}

class Event {
  constructor(type, data = {}) {
    Object.assign(this,
      { type, bubbles: true, defaultPrevented: false }, data);
  }
  preventDefault() { this.defaultPrevented = true; }
  stopPropagation() { this.stopped = true; }
}

// Split at a mark that is not inside brackets.
const split = (text, mark) => {
  const parts = [""];
  let depth = 0;
  for (const x of text) {
    if ("([".includes(x)) depth += 1;
    if (")]".includes(x)) depth -= 1;
    if (!depth && mark.test(x)) parts.push("");
    else parts[parts.length - 1] += x;
  }
  return parts.filter((x) => x.trim());
};
const PIECE = new RegExp([
  /^([a-z][\w-]*|\*)/, /#([\w-]+)/, /\.([\w-]+)/,
  /\[([\w-]+)(?:(\^?=)"?([^"\]]*)"?)?\]/, /:([\w-]+)(?:\(([^()]*)\))?/,
].map((x) => x.source).join("|"), "g");
const once = (read, known = new Map()) => (selector) => {
  if (!known.has(selector)) known.set(selector, read(selector));
  return known.get(selector);
};
const groups = once((all) => split(all, /,/).map((x) => x.trim()));
// What a selector without commas asks of the element, and of what holds it.
const parts = once((selector) => {
  const all = split(selector.replace(/\s*>\s*/g, " > "), /\s/);
  const pieces = [...all.pop().matchAll(PIECE)];
  const direct = all.at(-1) === ">";
  if (direct) all.pop();
  return { pieces, direct, outer: all.join(" ") };
});

// Whether an element is what one selector without commas describes.
function fits(node, selector, scope) {
  const { pieces, direct, outer } = parts(selector);
  for (const [, tag, id, name, key, how, value, state, inner] of pieces) {
    const found = node.attributes[key];
    const right = tag ? tag === "*" || tag === node.tag
      : id ? node.id === id : name ? node.classList.contains(name)
        : key ? found !== undefined && (!how || (how === "="
          ? found === value : found.startsWith(value)))
          : state === "checked" ? node.checked
            : state === "scope" ? node === scope
              : state === "not" ? !node.matches(inner) : false;
    if (!right) return false;
  }
  if (!outer) return true;
  for (let x = node.parentNode; x; x = direct ? null : x.parentNode) {
    if (fits(x, outer, scope)) return true;
  }
  return false;
}

// The nodes that a piece of HTML describes.
function parse(html) {
  const root = new Node("#fragment"), open = [root];
  const plain = (text) => text.replace(/&(\w+|#\d+);/g, (all, name) => ({
    amp: "&", lt: "<", gt: ">", quot: '"', nbsp: "\u00a0",
  })[name] ?? (name[0] === "#" ? String.fromCodePoint(name.slice(1)) : all));
  const TAG = new RegExp([/<!--[\s\S]*?-->/, /<!doctype[^>]*>/,
    /<(\/?)([\w-]+)((?:\s+[\w:-]+(?:="[^"]*")?)*)\s*(\/?)>/,
  ].map((x) => x.source).join("|"), "gi");
  let at = 0;
  for (const found of html.matchAll(TAG)) {
    const [all, end, tag, attributes, single] = found;
    const text = html.slice(at, found.index);
    at = found.index + all.length;
    if (text) open.at(-1).append(plain(text));
    if (!tag) continue;
    if (end) {
      while (open.length > 1 && open.pop().tag !== tag.toLowerCase());
      continue;
    }
    const node = new Node(tag.toLowerCase());
    for (const [, name, value] of attributes.matchAll(
      /([\w:-]+)(?:="([^"]*)")?/g)) node.attributes[name] = plain(value ?? "");
    open.at(-1).append(node);
    if (!single && !VOID.has(node.tag)) open.push(node);
  }
  return [...root.childNodes];
}

// ------------------------------------------------------------- the browser

const document = { activeElement: null, hidden: false, listeners: {},
  createElement: (tag) => new Node(tag),
  createTextNode: (text) => new Node("#text", text),
  createDocumentFragment: () => new Node("#fragment"),
  contains: (node) => document.documentElement.contains(node),
};
const waiting = [];
let timer = 0, clock = 0;
const later = (run) => { waiting.push([++timer, run]); return timer; };
const never = (number) => {
  const index = waiting.findIndex(([x]) => x === number);
  if (index >= 0) waiting.splice(index, 1);
};
const saved = new Map(), signals = {}, calls = [];
class Observer { observe() {} disconnect() {} }
const web = process.argv[2];
document.documentElement = parse(fs.readFileSync(
  path.join(web, "index.html"), "utf8")).find((x) => x.tag === "html");
const page = document.documentElement;
document.body = page.children.find((x) => x.tag === "body");
const ids = new Map();
document.getElementById = (id) => {
  const known = ids.get(id);
  if (known?.id === id && known.isConnected) return known;
  ids.set(id, page.all().find((x) => x.id === id));
  return ids.get(id) ?? null;
};
for (const name of ["querySelector", "querySelectorAll"]) {
  document[name] = (selector) => page[name](selector);
}
// What reaches the root of the page, the document and the window hear too.
for (const target of [document, globalThis]) {
  target.addEventListener = (name, run) => page.addEventListener(name, run);
}
document.dispatchEvent = (event) => page.dispatchEvent(event);
Object.assign(globalThis, { document, Node, Event, window: globalThis,
  innerWidth: 1400, innerHeight: 900, setTimeout: later, clearTimeout: never,
  requestAnimationFrame: later, cancelAnimationFrame: never,
  setInterval: () => 0, clearInterval() {}, ResizeObserver: Observer,
  MutationObserver: Observer, getComputedStyle: () => ({ display: "block" }),
  getSelection: () => null,
  localStorage: {
    getItem: (key) => saved.get(key) ?? null,
    setItem: (key, value) => saved.set(key, String(value)),
    removeItem: (key) => saved.delete(key),
  },
  qt: { webChannelTransport: {} },
  QWebChannel: class {
    constructor(_, ready) { ready({ objects: { kilin: bridge } }); }
  },
});
for (const [name, value] of Object.entries({
  performance: { now: () => clock }, navigator: {},
})) Object.defineProperty(globalThis, name, { value, configurable: true });
Math.random = () => 0.5;

// Every method of the bridge notes its name and arguments in ``calls``.
const bridge = new Proxy({}, {
  get: (_, name) => ["event", "pathsSelected", "folderFilesSelected",
    "sourceDragChanged", "attachmentsSelected"].includes(name)
    ? { connect: (run) => { signals[name] = run; } }
    : (...values) => { calls.push([name, ...values]); },
});

// --------------------------------------------------------- steps of a test

const at = (what) => {
  const found = typeof what !== "string" ? what
    : document.getElementById(what) ?? page.querySelector(what);
  assert.ok(found, `Nothing in the page is ${what}`);
  return found;
};
/** Let everything run that waits for a timer or the next frame. */
const settle = () => {
  for (let n = 0; n < 50 && waiting.length; n += 1) waiting.shift()[1](clock);
};
/** Send an event of the engine. */
const send = (event, data = {}) => {
  signals.event(JSON.stringify({ ...data, event }));
  settle();
};
const click = (what) => { at(what).click(); settle(); };
/** Change a field as a user does. */
const enter = (what, value) => {
  const field = at(what);
  if (typeof value === "boolean") field.checked = value;
  else field.value = value;
  for (const name of ["input", "change"]) {
    field.dispatchEvent(new Event(name));
  }
  settle();
};
/** Let everything run that waits for a promise, too. */
const wait = async () => {
  await new Promise((done) => { setImmediate(done); });
  settle();
};
/** Answer a question that the page asks: "confirm", "other" or "cancel". */
const answer = async (button) => {
  assert.ok(at("kilin-ask").open, "The page asks nothing");
  click(`kilin-ask-${button}`);
  await wait();
};
const press = (what, key, more = {}) => {
  const event = new Event("keydown", { key, ...more });
  at(what).dispatchEvent(event);
  settle();
  return event;
};
/** Whether the page shows it: neither it nor what holds it is hidden. */
const shown = (what) => {
  for (let x = at(what); x; x = x.parentNode) {
    if (x.matches(".hidden, .tab-hidden") || x.hidden
        || (x.tag === "dialog" && !x.open)) return false;
  }
  return true;
};
const text = (what) => at(what).textContent.replace(/\s+/g, " ").trim();
/** Arguments of the calls of one method since the last time. */
const asked = (name) => {
  const found = calls.filter(([x]) => x === name).map((x) => x.slice(1));
  calls.splice(0, calls.length, ...calls.filter(([x]) => x !== name));
  return found;
};

for (const script of page.querySelectorAll("script")) {
  if (/^(qrc:|katex)/.test(script.src)) continue;
  const file = path.join(web, script.src);
  vm.runInThisContext(fs.readFileSync(file, "utf8"), { filename: file });
}
Object.assign(globalThis, { answer, asked, assert, at, bridge, calls, click,
  enter, page, press, send, settle, shown, signals, text,
  wait, pass: (ms) => { clock += ms; } });
settle();
vm.runInThisContext(`(async () => {${fs.readFileSync(0, "utf8")}\n})()`,
  { filename: "steps.js" });
