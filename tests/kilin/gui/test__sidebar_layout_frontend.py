"""Exercise the sidebar split and alphabetical ordering.

Run the production JavaScript functions in Node with minimal DOM and
storage adapters, and check the divider's placement in the page.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
import shutil
import unittest

from tests.kilin.gui._frontend_support import (
    extract_function,
    run_node,
)

_ROOT = Path(__file__).resolve().parents[3]
_WEB = _ROOT / "kilin/gui/web"


class TestSidebarLayoutFrontend(unittest.TestCase):
    """Keep resizing and sorting local to the desktop presentation."""

    def test_divider_sits_between_sidebar_sections(self):
        """The logo stays outside the resizable list area."""

        page = (_WEB / "index.html").read_text(encoding="utf-8")
        markers = (
            'id="home-logo"', 'id="sidebar-lists"',
            'data-section="projects"', 'id="sidebar-divider"',
            'data-section="conversations"',
        )
        positions = [page.index(marker) for marker in markers]
        self.assertEqual(positions, sorted(positions))
        self.assertEqual(page.count('id="sidebar-divider"'), 1)

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_alphabetical_order_preserves_existing_modes(self):
        """Sort by title naturally without mutating registries or orders."""

        source = (_WEB / "app.js").read_text(encoding="utf-8")
        script = 'const assert = require("node:assert/strict");\n'
        for name in (
            "manualOrder", "alphabeticalOrder", "sidebarProjectOrder",
            "sidebarConversationOrder",
        ):
            script += extract_function(source, name)
        script += r"""
const projects = [
  {project: "/w/p10", name: "Project 10"},
  {project: "/w/a", name: "alpha"},
  {project: "/w/p2", name: "project 2"},
  {project: "/w/A2", name: "ALPHA"},
];
const paths = (items) => items.map((item) => item.project);
const recent = paths(projects);
const manual = ["/w/p2", "/w/A2", "/w/a", "/w/p10"];
const order = (mode, current = "/w/p10") => paths(sidebarProjectOrder(
  projects, current, "code", mode, manual));
assert.deepEqual(order("updated"), recent);
assert.deepEqual(order("manual"), manual);
assert.deepEqual(order("alphabetical"),
  ["/w/a", "/w/A2", "/w/p2", "/w/p10"]);
assert.deepEqual(order("alphabetical", "/other/Beta"),
  ["/w/a", "/w/A2", "/other/Beta", "/w/p2", "/w/p10"]);
assert.deepEqual(order("manual"), manual);
assert.deepEqual(paths(projects), recent);
// Locale-aware accents, with case-insensitive stable ties.
const names = [{name: "Zulu"}, {name: "\u00c5ngstr\u00f6m"}];
const collator = new Intl.Collator(undefined, {
  sensitivity: "accent", numeric: true,
});
assert.deepEqual(alphabeticalOrder(names), [...names].sort(
  (a, b) => collator.compare(a.name, b.name)));
// New/renamed titles are read from the registry on every render.
projects[0].name = "Aardvark";
assert.equal(order("alphabetical")[0], "/w/p10");
projects.push({project: "/w/new", name: "Zebra"});
assert.equal(order("alphabetical").at(-1), "/w/new");
assert.equal(order("manual")[0], "/w/new");
const chats = [
  {conversation_id: "old", name: "Chat 2", updated_at_utc: "2026-01-01"},
  {conversation_id: "new", name: "chat 10", updated_at_utc: "2026-01-03"},
  {conversation_id: "mid", name: "CHAT 2", updated_at_utc: "2026-01-02"},
];
const ids = (items) => items.map((item) => item.conversation_id);
const saved = ["old", "new", "mid"];
assert.deepEqual(ids(sidebarConversationOrder(chats)),
  ["new", "mid", "old"]);
assert.deepEqual(ids(sidebarConversationOrder(chats, "alphabetical", saved)),
  ["mid", "old", "new"]);
assert.deepEqual(ids(sidebarConversationOrder(chats, "manual", saved)), saved);
// A provisional displayed title overrides the saved placeholder for sorting.
const display = (item) => item.conversation_id === "new" ? "Alpha" : item.name;
assert.deepEqual(ids(sidebarConversationOrder(chats, "alphabetical", saved,
  display)), ["new", "mid", "old"]);
assert.deepEqual(ids(chats), ["old", "new", "mid"]);
assert.deepEqual(saved, ["old", "new", "mid"]);
console.log("sidebar orders passed");
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("sidebar orders passed", result.stdout)

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_sort_menus_remember_independent_modes(self):
        """Keep sort modes independent and all menu options reachable."""

        source = (_WEB / "app.js").read_text(encoding="utf-8")
        script = r"""
const assert = require("node:assert/strict");
const prefs = new Map();
const localStorage = {
  getItem: (key) => prefs.get(key) ?? null,
  setItem: (key, value) => prefs.set(key, value),
};
function element() {
  return {
    children: [], attrs: {}, handlers: {}, textContent: "", style: {},
    classList: {remove() {}},
    setAttribute(key, value) { this.attrs[key] = value; },
    append(child) { this.children.push(child); },
    addEventListener(type, cb) { this.handlers[type] = cb; },
  };
}
const document = {createElement: element};
const window = {innerWidth: 1000, innerHeight: 600};
const sourceMenu = element();
sourceMenu.replaceChildren = (...children) => {
  sourceMenu.children = children;
};
sourceMenu.getBoundingClientRect = () => ({width: 180, height: 130});
let hidden = 0;
function hideSourceMenu() { hidden++; }
let refreshes = 0;
const refresh = () => refreshes++;
const anchor = (top) => ({getBoundingClientRect: () => ({
  left: 80, top, bottom: top + 26,
})});
"""
        for name in ("sidebarPref", "setSidebarPref", "showSidebarSortMenu"):
            script += extract_function(source, name)
        script += r"""
setSidebarPref("projects-order", ["/w/z", "/w/a"]);
setSidebarPref("conversations-order:/w/z", ["c2", "c1"]);
const options = () => sourceMenu.children.slice(1);
const selected = () => options()
  .filter((o) => o.attrs["aria-checked"] === "true")
  .map((o) => o.textContent);
showSidebarSortMenu(anchor(100), "projects", refresh);
assert.deepEqual(options().map((o) => o.textContent),
  ["Last updated", "Alphabetical (A\u2013Z)", "Manual order"]);
assert.deepEqual(selected(), ["Last updated"]);
assert.equal(sourceMenu.style.top, "130px");
options()[1].handlers.click();
assert.equal(sidebarPref("projects-sort", "updated"), "alphabetical");
assert.equal(sidebarPref("conversations-sort", "updated"), "updated");
showSidebarSortMenu(anchor(540), "conversations", refresh);
assert.equal(sourceMenu.style.top, "406px");
options()[2].handlers.click();
showSidebarSortMenu(anchor(100), "projects", refresh);
assert.deepEqual(selected(), ["Alphabetical (A\u2013Z)"]);
options()[2].handlers.click();
assert.equal(sidebarPref("projects-sort", "updated"), "manual");
assert.equal(sidebarPref("conversations-sort", "updated"), "manual");
assert.deepEqual(sidebarPref("projects-order", []), ["/w/z", "/w/a"]);
assert.deepEqual(sidebarPref("conversations-order:/w/z", []), ["c2", "c1"]);
assert.equal(refreshes, 3);
assert.equal(hidden, 3);
console.log("sidebar menus passed");
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("sidebar menus passed", result.stdout)

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_row_dividers_persist_and_reset_independently(self):
        """Both dividers share pointer handling but not saved state."""

        source = (_WEB / "app.js").read_text(encoding="utf-8")
        script = r"""
const assert = require("node:assert/strict");
function classes() {
  const values = new Set();
  return {
    add: (...keys) => keys.forEach((key) => values.add(key)),
    remove: (...keys) => keys.forEach((key) => values.delete(key)),
    contains: (key) => values.has(key),
  };
}
function panel(top, height) {
  const properties = new Map();
  return {
    classList: classes(),
    getBoundingClientRect: () => ({top, height}),
    style: {
      setProperty: (key, val) => properties.set(key, val),
      removeProperty: (key) => properties.delete(key),
      getPropertyValue: (key) => properties.get(key) ?? "",
    },
  };
}
function divider() {
  const listeners = new Map();
  let captured = null;
  return {
    classList: classes(),
    addEventListener: (type, cb) => listeners.set(type, cb),
    setPointerCapture: (id) => { captured = id; },
    hasPointerCapture: (id) => captured === id,
    releasePointerCapture: () => { captured = null; },
    emit(type, timeStamp, clientY = 0, extra = {}) {
      listeners.get(type)({type, timeStamp, clientY, pointerId: 1,
        button: 0, isPrimary: true, preventDefault() {}, ...extra});
    },
    loseCapture() { captured = null; this.emit("lostpointercapture", 0); },
  };
}
const left = panel(100, 400);
const right = panel(0, 800);
const byId = () => left;
const document = {body: {classList: classes()}, querySelector: () => right};
const prefs = new Map([["kilin-projects-share", "63%"],
  ["kilin-workspace-share", "40%"]]);
const localStorage = {
  getItem: (key) => prefs.get(key) ?? null,
  setItem: (key, val) => prefs.set(key, val),
  removeItem: (key) => prefs.delete(key),
};
const leftShare = () => left.style.getPropertyValue("--projects-share");
const rightShare = () => right.style.getPropertyValue("--workspace-share");
"""
        for name in ("WORKSPACE_SHARE_LIMITS", "PROJECTS_SHARE_LIMITS"):
            start = source.index(f"const {name}")
            script += source[start : source.index(";", start) + 1] + "\n"
        for name in (
            "setWorkspaceShare", "setProjectsShare", "bindRowDivider",
        ):
            script += extract_function(source, name)
        script += r"""
const l = divider(), r = divider();
let notifications = 0;
bindRowDivider(l, left, "--projects-share", "kilin-projects-share",
  setProjectsShare);
bindRowDivider(r, right, "--workspace-share", "kilin-workspace-share",
  setWorkspaceShare, () => notifications++);
assert.equal(leftShare(), "63%");
assert.equal(rightShare(), "40%");
assert.ok(left.classList.contains("resized"));
setProjectsShare(40.4);
assert.equal(leftShare(), "40%");
setProjectsShare(2);
assert.equal(leftShare(), "15%");
setProjectsShare(99);
assert.equal(leftShare(), "85%");
// A first press shortly after page load is a drag, not a double-click.
l.emit("pointerdown", 10, 300);
assert.ok(l.classList.contains("dragging"));
l.emit("pointermove", 20, 300, {pointerId: 2});
assert.equal(leftShare(), "85%");
l.emit("pointermove", 30, 340);
assert.equal(leftShare(), "60%");
l.emit("pointerup", 40, 340);
assert.equal(prefs.get("kilin-projects-share"), "60%");
assert.equal(rightShare(), "40%");
assert.ok(!document.body.classList.contains("resizing-rows"));
// A double click resets only this split, including its CSS mode.
l.emit("pointerdown", 500);
l.emit("pointerup", 510);
l.emit("pointerdown", 600);
assert.equal(leftShare(), "");
assert.ok(!left.classList.contains("resized"));
assert.ok(!prefs.has("kilin-projects-share"));
assert.equal(prefs.get("kilin-workspace-share"), "40%");
// The right split still uses its own limits and notification.
r.emit("pointerdown", 700);
r.emit("pointermove", 720, 790);
r.emit("pointercancel", 740);
assert.equal(rightShare(), "85%");
assert.equal(prefs.get("kilin-workspace-share"), "85%");
assert.equal(notifications, 1);
assert.ok(!r.classList.contains("dragging"));
// Lost pointer capture also clears the drag state and persists the split.
l.emit("pointerdown", 1000);
l.emit("pointermove", 1020, 200);
l.loseCapture();
assert.equal(prefs.get("kilin-projects-share"), "25%");
assert.ok(!document.body.classList.contains("resizing-rows"));
assert.ok(!l.classList.contains("dragging"));
l.emit("pointerdown", 1100, 200, {button: 2});
assert.ok(!l.classList.contains("dragging"));
console.log("row dividers passed");
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("row dividers passed", result.stdout)
