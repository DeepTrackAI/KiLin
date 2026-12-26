"""Check the KíLín logo and the Projects and Conversations sections.

Read the production ``index.html``, ``app.js`` and ``styles.css``: the logo
sits at the top of the conversations panel, asks before closing the project,
is disabled while KíLín is busy, and replaces the old New project button;
each section folds and has ⋯ (sort) and ＋ (new) on hover. Run the ordering
functions and ``renderSidebarProjects`` in Node with a small DOM stand-in.
Rendering is covered only by the Qt/WebEngine smoke test and manual checks.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
import shutil
import unittest

from tests.kilin.gui._frontend_support import (
    PAGE_DOM,
    extract_function as _function,
    run_node,
)
from tests.kilin.gui._page_support import PageFixture

_ROOT = Path(__file__).resolve().parents[3]
_WEB = _ROOT / "kilin/gui/web"


class TestSidebarInThePage(PageFixture):

    def test_logo_and_new_project_ask_before_they_leave(self) -> None:
        self.page(r"""
send("opened", E.opened);
for (const id of ["home-logo", "new-project"]) {
  setBusy(true);
  assert.ok(at(id).disabled);
  setBusy(false);
  click(id);
  assert.ok(at("leave-project").open);
  click("leave-project-cancel");
  assert.ok(!at("leave-project").open);
}
assert.deepEqual(asked("closeProject"), []);
click("home-logo");
click("leave-project-confirm");
assert.equal(asked("closeProject").length, 1);
assert.ok(shown("setup") && !at("leave-project").open);
""")

    def test_chats_are_sorted_renamed_and_moved(self) -> None:
        self.page(r"""
const chat = (id, name, day) => ({ conversation_id: id, name, empty: false,
  updated_at_utc: `2026-01-0${day}T00:00:00Z` });
send("opened", { ...E.opened, active_conversation_id: "a", conversations: [
  chat("a", "Beta", 1), chat("b", "Gamma", 3), chat("c", "Alpha", 2)] });
const chats = () => at("conversation-list").children;
const names = () => chats().map((row) => text(row.children[0]));
const choose = (words) => {
  const items = sourceMenu.querySelectorAll("button");
  click(items.find((item) => text(item).startsWith(words)));
};
assert.deepEqual(names(), ["Gamma", "Alpha", "Beta"]);
click("sort-conversations");
choose("Alphabetical");
assert.deepEqual(names(), ["Alpha", "Beta", "Gamma"]);
assert.ok(chats().every(({ draggable }) => !draggable));
click("sort-conversations");
choose("Manual");
const before = names();
const moved = {};
const dataTransfer = { setData: (type, id) => { moved[type] = id; },
  getData: (type) => moved[type] };
chats()[2].dispatchEvent(new Event("dragstart", { dataTransfer }));
chats()[0].dispatchEvent(new Event("drop", { dataTransfer }));
assert.deepEqual(names(), [before[2], before[0], before[1]]);
const item = chats()[0].children[0];
item.dispatchEvent(new Event("contextmenu"));
choose("Rename");
const field = chats()[0].querySelector("input");
field.value = "Delta";
press(field, "Enter");
assert.deepEqual(asked("renameConversation"),
  [[item.dataset.conversationId, "Delta"]]);
""")

    def test_header_names_the_chat(self) -> None:
        self.page(r"""
send("opened", E.opened);
for (const id of ["conversation-name", "topbar-chat-name"]) {
  assert.equal(text(id), "Generated title");
}
assert.equal(text("topbar-turn-count"), "2 turns");
// A chat without a question has no title yet.
const [chat] = E.opened.conversations;
send("conversation_opened", { ...E.opened, turns: [],
  conversations: [{ ...chat, name: "Conversation 1", empty: true }] });
assert.equal(shown("conversation-name"), false);
assert.equal(text("topbar-chat-name"), "New chat");
""")

    def test_open_project_is_marked_until_it_is_left(self) -> None:
        self.page(r"""
const project = (name, path) => ({ name, project: path, type_id: "writing",
  available: true });
const projects = [project("Mine", E.opened.project),
  project("Other", "/projects/Other")];
const items = () => page.querySelectorAll(".project-item");
const active = () => items().map((x) => x.classList.contains("active"));
send("projects", { projects });
asked("listSavedProjects");
send("opened", E.opened);
// The list is asked for again: the project may be a new one.
assert.deepEqual(asked("listSavedProjects"), [[""]]);
send("projects", { projects });
assert.deepEqual(active(), [true, false]);
setBusy(true);
assert.ok(items().every(({ disabled }) => disabled));
setBusy(false);
click("new-project");
click("leave-project-confirm");
send("projects", { projects });
assert.deepEqual(active(), [false, false]);
""")


class TestSidebarLogoFrontend(unittest.TestCase):
    """Go back to the start screen, or switch project, from the panel."""

    def test_logo_tops_the_panel(self):

        page = (_WEB / "index.html").read_text(encoding="utf-8")
        start = page.index('<aside id="conversations-panel"')
        panel = page[start : page.index("</aside>", start)]
        first = panel.index("<button")
        self.assertEqual(panel.index('<button id="home-logo"'), first)

    def test_logo_is_the_qilin(self):
        """Project sidebar and launch both use the full unchanged qilin."""

        styles = (_WEB / "styles.css").read_text(encoding="utf-8")
        start = styles.index(".sidebar-logo-mark {")
        rule = styles[start : styles.index("}", start)]
        self.assertIn("var(--logo-image)", rule)
        start = styles.index(".setup-brand-figure {")
        rule = styles[start : styles.index("}", start)]
        self.assertIn("var(--logo-image)", rule)
        self.assertEqual(
            styles.count('--logo-image: url("../icons/kilin-qilin.png");'),
            1,
        )
        self.assertEqual(
            styles.count(
                '--logo-image: url("../icons/kilin-qilin-dark.png");'
            ),
            2,
        )
        icons = _ROOT / "kilin/gui/icons"
        for name in ("kilin-qilin.png", "kilin-qilin-dark.png"):
            self.assertTrue((icons / name).is_file())
        brand_directory = _ROOT / "assets/brand"
        for name in ("kilin-qilin-head.png", "kilin-qilin-head-dark.png"):
            self.assertTrue((brand_directory / name).is_file())
            self.assertFalse((icons / name).exists())
        # Brand permissions are separate from the software license.
        credit = (icons / "README.md").read_text(encoding="utf-8")
        self.assertIn("BRAND_LICENSE.md", credit)
        brand = (brand_directory / "README.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("kilin-qilin-head-dark", brand)
        self.assertNotIn("kilin-qilin-head-dark", credit)
        for document in (credit, brand):
            self.assertIn("## Name and artwork permissions", document)
            self.assertIn("BRAND_LICENSE.md", document)
            self.assertNotIn("## Attribution history", document)
        terms = (icons / "BRAND_LICENSE.md").read_text(encoding="utf-8")
        self.assertIn("not licensed under Apache License 2.0", terms)
        self.assertIn(
            "https://github.com/DeepTrackAI/KiLin/blob/main/LICENSE",
            terms,
        )
        self.assertNotIn("](../../../LICENSE)", terms)
        self.assertIn("unmodified KíLín release", terms)
        self.assertIn("modified fork", terms)
        project = (_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('"icons/README.md",', project)
        self.assertIn('"icons/BRAND_LICENSE.md",', project)
        self.assertIn('"icons/*.png",', project)

    def test_sections_have_fold_sort_and_new(self):
        """Logo, Projects, then Conversations, each with ⋯ and ＋."""

        page = (_WEB / "index.html").read_text(encoding="utf-8")
        order = [
            page.index(marker)
            for marker in (
                'id="home-logo"',
                'id="sidebar-lists"',
                'data-section="projects"',
                'id="sort-projects"',
                'id="new-project"',
                '<nav id="project-list"',
                'id="sidebar-divider"',
                'data-section="conversations"',
                'id="sort-conversations"',
                'id="new-chat"',
                '<nav id="conversation-list"',
            )
        ]
        self.assertEqual(order, sorted(order))
        self.assertEqual(page.count('class="sidebar-section-toggle"'), 2)
        styles = (_WEB / "styles.css").read_text(encoding="utf-8")
        start = styles.index(".sidebar-section-action {")
        rule = styles[start : styles.index("}", start)]
        self.assertIn("opacity: 0", rule)
        self.assertIn(
            ".sidebar-section-head:hover .sidebar-section-action", styles
        )
        self.assertIn(
            ".sidebar-section.collapsed nav { display: none; }", styles
        )

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_names_are_edited_in_place(self):
        """Enter or leaving the field saves another name, Escape does not."""

        source = (_WEB / "app.js").read_text(encoding="utf-8")
        code = "".join(_function(source, name) for name in (
            "editSidebarName", "renameProjectInSidebar", "renameInSidebar"))
        script = r"""
let busy = false, ready = true;
const sent = [], list = new Node("nav"), button = new Node("button");
const bridge = {
  renameProject: (name) => sent.push(["project", name]),
  renameConversation: (...values) => sent.push(values),
};
// Only what is in the page can be disabled.
const setBusy = (on) => { busy = on; assert.equal(list.children[0], button); };
const calls = [];
for (const name of ["focus", "select"]) {
  Node.prototype[name] = () => calls.push(name);
}
list.append(button);
""" + code + r"""
const edit = (rename, typed, end) => {
  sent.length = calls.length = 0;
  rename();
  const [input] = list.children;
  assert.equal(input.value, "First");
  assert.equal(input.getAttribute("aria-label"), "Rename First");
  assert.deepEqual(calls, ["focus", "select"]);
  input.value = typed;
  const event = { key: end, preventDefault() {} };
  if (end !== "blur") input.handlers.keydown(event);
  // A field that is taken out of the page also loses the focus.
  if (end !== "a") input.handlers.blur();
  assert.deepEqual(list.children, [end === "a" ? input : button]);
  if (end === "a") input.replaceWith(button);
  return sent;
};
const chat = () => renameInSidebar(
  button, { conversation_id: "one", name: "First" });
const project = () => renameProjectInSidebar(button, { name: "First" });
assert.deepEqual(edit(chat, " Second ", "Enter"), [["one", "Second"]]);
assert.deepEqual(edit(chat, "Second", "blur"), [["one", "Second"]]);
for (const [typed, end] of [["Second", "Escape"], ["Second", "a"],
  ["First", "Enter"], [" ", "Enter"]]) {
  assert.deepEqual(edit(chat, typed, end), []);
}
assert.deepEqual(edit(project, "Second", "Enter"), [["project", "Second"]]);
assert.equal(busy, true);
assert.deepEqual(edit(project, "Second", "Enter"), []);
assert.deepEqual(edit(chat, "Second", "Enter"), []);
busy = false; ready = false;
assert.deepEqual(edit(project, "Second", "Enter"), []);
"""
        result = run_node(PAGE_DOM + script)
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_title_in_the_header_is_saved_when_it_is_left(self):
        """Enter ends the edit; an empty title is not sent."""

        source = (_WEB / "app.js").read_text(encoding="utf-8")
        start = source.index("function commitConversationName()")
        end = source.index("function returnToLaunch()", start)
        code = source[start:source.rindex("/**", start, end)]
        script = r"""
let busy = false, activeConversationId = "one";
const sent = [], title = byId("conversation-name");
const bridge = { renameConversation: (...values) => sent.push(values) };
title.blur = () => title.handlers.blur();
""" + code + r"""
const press = (key) => title.handlers.keydown(
  { key, target: title, preventDefault() {} });
title.textContent = "  New title\n";
press("a");
assert.deepEqual(sent, []);
press("Enter");
assert.deepEqual(sent, [["one", "New title"]]);
title.textContent = " "; press("Enter");
title.textContent = "Later"; busy = true; press("Enter");
busy = false; activeConversationId = null; press("Enter");
assert.equal(sent.length, 1);
"""
        result = run_node(PAGE_DOM + script)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_header_centres_the_chat_between_the_toggles(self):
        styles = (_WEB / "styles.css").read_text(encoding="utf-8")
        self.assertIn(
            ".chat-open #open-models, .chat-open #connection "
            "{ display: none; }",
            styles,
        )
        # One panel toggle on each edge, the chat name in the middle.
        self.assertIn("#toggle-conversations { margin-right: auto; }", styles)
        self.assertIn("#toggle-workspace { margin-left: auto; }", styles)
        self.assertIn(
            ".chat-open .topbar-project { position: absolute;", styles
        )

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_orders(self):
        """Last updated first; manual order puts new items on top."""

        source = (_WEB / "app.js").read_text(encoding="utf-8")
        script = 'const assert = require("node:assert/strict");\n'
        for name in (
            "manualOrder",
            "moveInOrder",
            "sidebarProjectOrder",
            "sidebarConversationOrder",
        ):
            script += _function(source, name)
        script += r"""
assert.deepEqual(moveInOrder(["a", "b", "c"], "a", "c"), ["b", "c", "a"]);
assert.deepEqual(moveInOrder(["a", "b", "c"], "c", "a"), ["c", "a", "b"]);
const chats = [
  { conversation_id: "old", updated_at_utc: "2026-10-01T10:00:00Z" },
  { conversation_id: "new", updated_at_utc: "2026-10-29T10:00:00Z" },
  { conversation_id: "mid", updated_at_utc: "2026-10-20T10:00:00Z" },
];
const ids = (items) => items.map((item) => item.conversation_id);
assert.deepEqual(ids(sidebarConversationOrder(chats)), ["new", "mid", "old"]);
assert.deepEqual(
  ids(sidebarConversationOrder(chats, "manual", ["old", "new"])),
  ["mid", "old", "new"],
);
const projects = [{ project: "/w/a" }, { project: "/w/b" }];
const paths = (items) => items.map((item) => item.project);
// The open project keeps its place; one outside the folder comes first.
assert.deepEqual(paths(sidebarProjectOrder(projects, "/w/b")),
  ["/w/a", "/w/b"]);
assert.deepEqual(paths(sidebarProjectOrder(projects, "/x/c", "code")),
  ["/x/c", "/w/a", "/w/b"]);
assert.deepEqual(
  paths(sidebarProjectOrder(projects, "/w/a", "", "manual", ["/w/b"])),
  ["/w/a", "/w/b"],
);
assert.deepEqual(
  paths(sidebarProjectOrder(projects, "", "", "manual", ["/w/b", "/w/a"])),
  ["/w/b", "/w/a"],
);
console.log("orders passed");
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("orders passed", result.stdout)

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_projects_list_highlights_and_switches(self):
        """Open project marked, with type; every project listed."""

        source = (_WEB / "app.js").read_text(encoding="utf-8")
        script = r"""
const assert = require("node:assert/strict");
function element() {
  return {
    children: [], attributes: {}, listeners: {}, className: "",
    classList: { set: new Set(), toggle(name, on) {
      if (on) this.set.add(name); else this.set.delete(name);
    } },
    replaceChildren() { this.children = []; },
    append(...children) { this.children.push(...children); },
    setAttribute(name, value) { this.attributes[name] = value; },
    addEventListener(type, listener) { this.listeners[type] = listener; },
  };
}
const list = element();
const document = { createElement: () => element() };
const byId = () => list;
const localStorage = { getItem: () => null, setItem: () => {} };
let busy = false;
// KíLín setup is done in these tests.
const needsSetup = () => false;
const activeProjectTypeId = "code";
const projectTypes = { literature: { label: "Literature" } };
const calls = [];
const openModels = () => calls.push(["settings"]);
const showWorkspaceMenu = () => {};
const bridge = { resumeProject: (path) => calls.push(["resume", path]) };
function setBusy(value, message) {
  busy = value;
  calls.push(["busy", message]);
}
"""
        for name in (
            "sidebarPref",
            "manualOrder",
            "sidebarProjectOrder",
            "renderSidebarProjects",
        ):
            script += _function(source, name)
        script += r"""
// A project row holds its button (and, if open, a settings icon).
const buttonOf = (index) => list.children[index].children[0];
const names = () => list.children.map((item) =>
  item.className === "project-row"
    ? item.children[0].children[0].textContent
    : item.textContent);
const projects = ["a", "b", "c", "d", "e", "f", "g"].map((name) => (
  { project: `/w/${name}`, name, type_id: "literature" }
));
// Recent use order; all listed (the list scrolls after five).
renderSidebarProjects(projects, "/w/b");
assert.deepEqual(names(), ["a", "b", "c", "d", "e", "f", "g"]);
assert.equal(buttonOf(1).children[1].textContent, "Literature");
assert.ok(buttonOf(1).classList.set.has("active"));
assert.equal(buttonOf(1).attributes["aria-current"], "true");
// Clicking the open project does nothing; another one is resumed.
buttonOf(1).listeners.click();
assert.deepEqual(calls, []);
buttonOf(0).listeners.click();
assert.deepEqual(calls, [["busy", "Opening a…"], ["resume", "/w/a"]]);
// Only the open project has a settings icon; it opens Settings.
busy = false;
calls.length = 0;
assert.deepEqual(list.children.map((row) => row.children.length),
  [1, 2, 1, 1, 1, 1, 1]);
list.children[1].children[1].listeners.click();
assert.deepEqual(calls, [["settings"]]);
// A project outside the listed folder is still shown, first.
renderSidebarProjects(projects.slice(0, 2), "/elsewhere/paper");
assert.deepEqual(names(), ["paper", "a", "b"]);
assert.equal(buttonOf(0).children[1].textContent, "code");
console.log("projects list passed");
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("projects list passed", result.stdout)


if __name__ == "__main__":
    unittest.main()
