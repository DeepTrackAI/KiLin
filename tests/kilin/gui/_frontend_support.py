"""Shared Node.js adapter for frontend unit tests.

This private test utility extracts top-level ``app.js`` functions and runs
small JavaScript harnesses without Qt or a browser. ``PAGE_DOM`` gives them
elements to work on. It intentionally retains the source delimiter used by the
existing tests; it is not a JavaScript parser or a substitute for the native
WebEngine smoke tests.

"""

from __future__ import annotations

import shutil
import subprocess
from typing import Mapping, Sequence

# Elements with the few features and selectors that the tested functions use.
PAGE_DOM = r"""
const assert = require("node:assert/strict");
class Node {
  constructor(tag) {
    Object.assign(this, {
      tag, children: [], parent: null, dataset: {}, textContent: "",
      className: "", title: "", attributes: {}, handlers: {}, style: {},
      open: false,
    });
    const names = () => this.className.split(" ").filter(Boolean);
    const set = (list) => { this.className = list.join(" "); };
    this.classList = {
      add: (...added) => set([...new Set([...names(), ...added])]),
      remove: (...gone) => set(names().filter((x) => !gone.includes(x))),
      contains: (name) => names().includes(name),
      toggle: (name, on) => this.classList[on ? "add" : "remove"](name),
    };
  }
  get nodeName() {
    return this.tag === "#text" ? this.tag : this.tag.toUpperCase();
  }
  get childNodes() { return this.children; }
  setAttribute(name, value) { this.attributes[name] = value; }
  getAttribute(name) { return this.attributes[name] ?? null; }
  removeAttribute(name) { delete this.attributes[name]; }
  getBoundingClientRect() { return this.box ?? { top: 0, bottom: 0 }; }
  addEventListener(name, handler) { this.handlers[name] = handler; }
  click() { this.handlers.click({ stopPropagation() {} }); }
  append(...items) {
    for (const added of items) {
      const item = typeof added === "string" ? new Node("#text") : added;
      if (item !== added) item.textContent = added;
      item.remove(); item.parent = this; this.children.push(item);
    }
  }
  prepend(...items) { this.append(...items, ...this.children); }
  remove() {
    const { parent } = this;
    if (parent) parent.children = parent.children.filter((x) => x !== this);
    this.parent = null;
  }
  place(items, offset) {
    const { parent } = this;
    items.forEach((x) => x.remove());
    const index = parent.children.indexOf(this) + offset;
    parent.children.splice(index, 0, ...items);
    items.forEach((x) => { x.parent = parent; });
  }
  after(...items) { this.place(items, 1); }
  replaceWith(...items) { this.place(items, 0); this.remove(); }
  replaceChildren(...items) {
    [...this.children].forEach((x) => x.remove());
    this.append(...items);
  }
  contains(node) {
    return node === this || this.children.some((x) => x.contains(node));
  }
  closest(selector) {
    return this.matches(selector) ? this
      : this.parent?.closest(selector) ?? null;
  }
  scrollIntoView() {}
  all() { return this.children.flatMap((x) => [x, ...x.all()]); }
  matches(selector) {
    const has = (name) => this.classList.contains(name);
    return selector.split(", ").some((one) => {
      const outer = one.split(" "), last = outer.pop();
      if (outer.length) {
        const inside = this.parent?.closest(outer.join(" "));
        return Boolean(inside) && this.matches(last);
      }
      const excluded = [...one.matchAll(/:not\(\.([\w-]+)\)/g)];
      const simple = one.replace(/:not\(.*?\)/g, "");
      const DATA = /\[data-([\w-]+)(?:(\^?=)"?([\w.-]+)"?)?\]/g;
      const data = [...simple.matchAll(DATA)];
      const key = (name) => name.replace(/-(\w)/g, (_, x) => x.toUpperCase());
      const tag = simple.match(/^[a-z]\w*/);
      const names = simple.replace(DATA, "").matchAll(/\.([\w-]+)/g);
      return !excluded.some(([, name]) => has(name))
        && (!tag || tag[0] === this.tag)
        && [...names].every(([, x]) => has(x))
        && data.every(([, name, how, value]) => {
          const found = this.dataset[key(name)];
          return how === "^=" ? Boolean(found?.startsWith(value))
            : how ? found === value : found !== undefined;
        });
    });
  }
  querySelectorAll(selector) {
    return selector.startsWith(":scope > ")
      ? this.children.filter((x) => x.matches(selector.slice(9)))
      : this.all().filter((x) => x.matches(selector));
  }
  querySelector(selector) {
    return this.querySelectorAll(selector)[0] ?? null;
  }
}
const document = { createElement: (tag) => new Node(tag) };
const fields = {};
const byId = (id) => (fields[id] ||= new Node("div"));
const conversation = new Node("div"), activity = new Node("div");
const conversationScroll = {}, error = byId("error");
"""


def extract_function(source: str, name: str) -> str:
    """Extract a top-level JavaScript function using the existing delimiter.

    Parameters
    ----------
    source: str
        Complete JavaScript source containing the declaration.
    name: str
        Function identifier following the ``function`` keyword.

    Returns
    -------
    str
        Source from the declaration through its closing brace and newline.

    Raises
    ------
    ValueError
        If the declaration or its expected terminator is missing.

    Notes
    -----
    The source must use a standalone closing ``}`` on its own line. This
    deliberately matches the existing test adapters; structural frontend
    refactoring will require a separate decision about JS module testing.

    """

    start = source.index(f"function {name}(")
    return source[start : source.index("\n}\n", start) + 3]


def run_node(
    script: str,
    *,
    args: Sequence[str] = (),
    timeout: float = 15,
    env: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run an isolated Node harness and return its output and exit status.

    Parameters
    ----------
    script: str
        JavaScript evaluated from standard input in ``node -e``.
    args: Sequence[str]
        Optional arguments appended after the script, accessible in
        Node through ``process.argv[1:]``. Defaults to no arguments.
    timeout: float
        Maximum duration in seconds, default 15.
    env: Mapping[str, str] | None
        Optional subprocess environment, otherwise inherited.

    Returns
    -------
    subprocess.CompletedProcess[str]
        Completed process with captured text output and return code.

    Raises
    ------
    subprocess.TimeoutExpired
        If Node exceeds ``timeout``.
    OSError
        If the Node executable cannot be started.

    Notes
    -----
    The JavaScript is passed on stdin rather than the command line to
    support long frontend harnesses on Windows. ``node -e`` retains the
    existing ``process.argv`` indexing for optional script arguments.
    The helper does not skip tests when Node is absent. Tests retain their
    existing ``unittest.skipUnless`` gates and result assertions. Using
    ``check=False`` ensures the individual test sees the failing stderr.

    """

    executable = shutil.which("node")
    if executable is None:
        raise FileNotFoundError("Node.js is not available")
    return subprocess.run(
        [
            executable, "-e",
            "eval(require('node:fs').readFileSync(0, 'utf8'))",
            *args,
        ],
        input=script,
        capture_output=True,
        text=True,
        # Node reads and writes UTF-8; Windows would otherwise use cp1252.
        encoding="utf-8",
        timeout=timeout,
        check=False,
        env=env,
    )
