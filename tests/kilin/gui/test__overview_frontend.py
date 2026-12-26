"""Verify the overview of a project in the desktop page.

These Node.js tests execute the production class with a small DOM. The core
decides which chat lists a question; the page draws the chats, asks for the
overview again, and sends which chats the user keeps out. The layout is
covered only by manual checks.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
import shutil
import unittest

from tests.kilin.gui._frontend_support import (
    PAGE_DOM,
    extract_function,
    run_node,
)
from tests.kilin.gui._page_support import PageFixture

_WEB = Path(__file__).resolve().parents[3] / "kilin/gui/web"

_PAGE = PAGE_DOM + r"""
document.getElementById = byId;
let waiting = [];
globalThis.setTimeout = (task) => waiting.push(task);
globalThis.clearTimeout = (id) => { if (id) waiting[id - 1] = null; };
const later = () => {
  const tasks = waiting;
  waiting = []; overview.timer = null; tasks.forEach((task) => task?.());
};
"""

_OVERVIEW = r"""
let project = "/project", current = "b", idle = true;
const asked = [], changes = [], opened = [], copied = [], shown = [];
// The entries are drawn by a class of their own.
const remembered = { revision: "", list: (entries, place, open) =>
  entries.map((entry) => {
    const line = new Node("button"); line.className = "entry";
    line.textContent = [entry.text, place(entry)].filter(Boolean).join(" | ");
    line.addEventListener("click", () => open(entry));
    return line;
  }) };
const overview = new globalThis.OverviewPage({
  requestOverview: (raw) => asked.push(JSON.parse(raw)),
  changeRemembered: (raw) => changes.push(JSON.parse(raw)),
}, {
  project: () => project, order: () => ["a", "b"], current: () => current,
  idle: () => idle, visible: (open) => shown.push(open),
  question: (text) => text, day: (time) => `day ${time}`,
  open: (chat, number) => opened.push([chat, number]),
  copy: (text) => copied.push(text), remembered,
});
const entry = (number, question, status = "answered") => ({
  number, turn_uuid: `t${number}`, question, status,
  outcome: status === "answered" ? `Result ${number}.`
    : "Not found in the documents" });
const chat = (id, name, topics, continues = null) => ({
  conversation_id: id, name, last_question: id, continues, topics,
  questions: topics.flat().length, remembered: [] });
const missing = entry(3, "At which temperature?", "not_found");
const data = {
  name: "study", questions: 5, revision: "r1", markdown: "# study",
  chats: [
    chat("a", "Laser", [[entry(1, "Which laser?"), entry(2, "Why?")],
      [missing]]),
    chat("b", "Branch: Laser", [[entry(3, "Which camera?"),
      entry(4, "How fast?")]],
      { conversation_id: "a", name: "Laser", number: 2 }),
  ],
  not_found: [{ ...missing, conversation_id: "a", name: "Laser" }],
  kept_out: [{ conversation_id: "c", name: "Test" }], remembered: [],
};
const reply = (values = {}) => overview.receive({
  request_id: overview.requestId, project, ...data, ...values });
const start = () => { overview.show(); later(); reply(); };
const boxes = () => byId("overview-chats").children;
const part = (node, name) => node.querySelector(`.${name}`);
const lines = (node) => node.querySelectorAll(".outline-line").map((line) => [
  part(line, "outline-question").textContent,
  part(line, "outline-outcome").textContent]);
const open = () => boxes().map((x) => x.classList.contains("open"));
const text = (id) => byId(id).textContent;
const switches = () => overview.switches.map((x) => x.input);
const turn = (index) => {
  const input = switches()[index];
  input.checked = !input.checked; input.handlers.change();
};
"""


class TestOverviewFollowsThePage(PageFixture):

    def test_overview_closes_when_a_chat_is_shown(self) -> None:
        self.page(r"""
const [chat] = E.opened.conversations;
const conversations = [chat, { ...chat, conversation_id: "other",
  name: "Other" }];
const opened = { ...E.opened, conversations };
const item = (name) => page.querySelectorAll(".conversation-item").find(
  (one) => text(one) === name);
const isOpen = () => shell.classList.contains("overview-open");
const closes = (show) => {
  click("open-overview");
  assert.ok(isOpen());
  show();
  assert.equal(isOpen(), false, String(show));
};
send("opened", opened);
closes(() => send("opened", opened));
closes(() => send("conversation_opened", opened));
// The chat on screen, also at one of its messages.
closes(() => click(item(chat.name)));
closes(() => openMemoryOrigin({ conversation_id: chat.conversation_id,
  turn_number: 1 }, true));
// Another chat that is read during an answer, and the way back.
enter("question", "Why not?");
click("send");
closes(() => {
  click(item("Other"));
  send("conversation_viewed", { conversation_id: "other", turns: [] });
});
closes(() => click(item(chat.name)));
send("answered", E.answered);
send("opened", { ...opened, turns: [] });
closes(() => click("new-chat"));
""")

    def test_overview_follows_the_chats_while_it_is_open(self) -> None:
        self.page(r"""
send("opened", E.opened);
assert.deepEqual(asked("requestOverview"), []);
click("open-overview");
const [[request]] = asked("requestOverview");
const { project, order } = JSON.parse(request);
assert.equal(project, E.opened.project);
assert.deepEqual(order,
  E.opened.conversations.map((chat) => chat.conversation_id));
send("conversations", E.conversations);
assert.equal(asked("requestOverview").length, 1);
setBusy(true);
setBusy(false);
settle();
assert.equal(asked("requestOverview").length, 1);
""")


@unittest.skipUnless(shutil.which("node"), "Node.js is not available")
class TestOverviewPage(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        cls.source = "".join(
            (_WEB / name).read_text(encoding="utf-8").replace(
                '"use strict";', "")
            for name in ("outline_panel.js", "overview_page.js"))

    def _run(self, script: str) -> None:
        """Run a script with the production classes and a small page."""

        result = run_node(_PAGE + self.source + _OVERVIEW + script)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_every_chat_with_its_topics(self) -> None:
        self._run(r"""
overview.toggle();
assert.deepEqual([shown, text("overview-count")],
  [[true], "Reading the chats…"]);
later(); assert.deepEqual(asked, [
  { project: "/project", order: ["a", "b"], request_id: 1 }]);
reply();
assert.deepEqual([text("overview-name"), text("topbar-overview-name"),
  text("overview-count")], ["study", "study", "2 chats · 5 questions"]);
assert.deepEqual(boxes().map((x) => [part(x, "overview-chat-name"),
  part(x, "overview-chat-detail")].map((y) => y.textContent)),
  [["Laser", "day a · 3 questions"],
    ["Branch: Laser", "day b · 2 questions"]]);
// The chat one came from is open. Inside, every topic is.
assert.deepEqual(open(), [false, true]);
assert.deepEqual(lines(boxes()[0]), [["Which laser?", "Result 1."],
  ["Why?", "Result 2."],
  ["At which temperature?", "Not found in the documents"]]);
const line = part(boxes()[1], "hint");
assert.deepEqual(line.children.map((x) => x.textContent),
  ["Continues ", "Laser", " after question 2"]);
assert.deepEqual(part(boxes()[0], "hint").children, []);
assert.deepEqual(lines(byId("overview-missing")),
  [["At which temperature?", "Laser"]]);
assert.deepEqual([text("overview-kept-out-count"),
  part(byId("overview-kept-out-list"), "overview-kept-out")
    .children[0].textContent], ["(1)", "Test"]);
assert.deepEqual(switches().map((x) => x.checked), [true, true, false]);
overview.toggle(); assert.deepEqual(shown, [true, false]);
""")

    def test_question_opens_its_chat_there(self) -> None:
        self._run(r"""
start();
boxes()[0].querySelectorAll(".outline-line")[1].click();
part(boxes()[1], "overview-origin").click();
byId("overview-missing").querySelector(".outline-line").click();
assert.deepEqual(opened, [["a", 2], ["a", 2], ["a", 3]]);
""")

    def test_chats_and_topics_stay_as_the_user_left_them(self) -> None:
        self._run(r"""
start();
const head = (index) => part(boxes()[index], "overview-chat-head");
head(0).click(); head(1).click(); assert.deepEqual(open(), [true, false]);
assert.deepEqual(["true", "false"], [0, 1].map(
  (x) => head(x).getAttribute("aria-expanded")));
part(boxes()[0], "outline-toggle").click();
const first = () => part(boxes()[0], "outline-topic");
assert.equal(first().classList.contains("open"), false);
overview.request(); later(); reply();
assert.deepEqual(open(), [true, false]);
assert.equal(first().classList.contains("open"), false);
// Opened again, it starts with the chat that is on screen then.
overview.hide(); current = "a"; start();
assert.deepEqual(open(), [true, false]);
assert.equal(first().classList.contains("open"), true);
""")

    def test_overview_is_asked_for_only_while_it_is_open(self) -> None:
        self._run(r"""
overview.request(); later(); assert.deepEqual(asked, []);
start(); overview.request(); overview.request(); later();
assert.equal(asked.length, 2);
// A late reply, or one about another project, is ignored.
reply({ request_id: 1, name: "late" }); reply({ project: "/x", name: "x" });
assert.equal(text("overview-name"), "study");
overview.request(); overview.hide(); later(); assert.equal(asked.length, 2);
reply({ name: "closed" }); assert.equal(text("overview-name"), "study");
// The last overview is there at once, but not that of another project.
overview.show(); assert.equal(boxes().length, 2);
overview.hide(); project = "/other"; overview.show();
assert.deepEqual([boxes().length, text("overview-name")], [0, ""]);
later(); reply({ error: "Damaged." });
assert.equal(text("overview-error"), "Could not read the chats: Damaged.");
assert.equal(byId("overview-error").classList.contains("hidden"), false);
""")

    def test_chat_is_kept_out_and_taken_back_in(self) -> None:
        self._run(r"""
start(); turn(0); turn(2);
assert.deepEqual(changes, [["keep_out", "a", 1], ["include", "c", 2]].map(
  ([operation, conversation_id, request_id]) => ({ project: "/project",
    operation, conversation_id, revision: "r1", request_id })));
// Locked until the engine has answered the last one.
const locked = () => switches().map((x) => x.disabled);
assert.deepEqual(locked(), [true, true, true]);
const include = { project, operation: "include" };
overview.changed({ ...include, request_id: 1 });
assert.deepEqual(locked(), [true, true, true]);
// Not the reply to a change of an entry.
overview.changed({ project, operation: "forget", request_id: 2 });
assert.deepEqual(locked(), [true, true, true]);
overview.changed({ ...include, request_id: 2 }); later();
assert.equal(asked.length, 2);
assert.deepEqual(locked(), [false, false, false]);
// Nothing was saved: the switch goes back and the reason stays.
turn(0);
overview.changed({ ...include, request_id: 3, error: "Changed." });
later(); reply();
assert.equal(switches()[0].checked, true);
assert.equal(text("overview-error"), "Could not save the change: Changed.");
turn(0); assert.equal(text("overview-error"), "");
""")

    def test_what_is_remembered_in_the_project_and_in_each_chat(self) -> None:
        self._run(r"""
const list = (node) => node.querySelectorAll(".entry");
const none = () => byId("overview-remembered").classList.contains("hidden");
start(); assert.equal(none(), true);
assert.equal(part(boxes()[0], "overview-chat-remembered"), null);
const said = (text, question, chat = "a", name = "Laser") => ({
  text, question, conversation_id: chat, name });
reply({ revision: "r2", remembered: [said("Use metres.", 2),
  said("Old.", 0, "", "")], chats: [
  { ...data.chats[0], remembered: [said("Two lasers.", 1)] },
  data.chats[1]] });
assert.equal(none(), false);
const everywhere = list(byId("overview-remembered-list"));
assert.deepEqual(everywhere.map((x) => x.textContent),
  ["Use metres. | Laser", "Old."]);
const own = list(boxes()[0]);
assert.deepEqual(own.map((x) => x.textContent), ["Two lasers."]);
everywhere[0].click(); own[0].click();
assert.deepEqual(opened, [["a", 2], ["a", 1]]);
assert.equal(remembered.revision, "r2");
""")

    def test_switches_are_locked_during_an_answer(self) -> None:
        self._run(r"""
idle = false; start();
const state = () => [switches()[0].disabled, overview.switches[0].label.title];
assert.deepEqual(state(),
  [true, "Can be changed when the answer is finished"]);
idle = true; overview.request(); assert.deepEqual(state(), [false, ""]);
""")

    def test_overview_is_copied(self) -> None:
        self._run(r"""
overview.show(); assert.equal(byId("overview-copy").disabled, true);
byId("overview-copy").click(); assert.deepEqual(copied, []);
later(); reply(); byId("overview-copy").click();
assert.deepEqual(copied, ["# study\n"]);
assert.equal(text("overview-copy"), "Copied");
later(); assert.equal(text("overview-copy"), "Copy overview");
""")


class TestOverviewInThePage(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        cls.source = (_WEB / "app.js").read_text(encoding="utf-8")

    def test_page_has_the_overview_beside_the_chat(self) -> None:
        page = (_WEB / "index.html").read_text(encoding="utf-8")
        for earlier, later in (
            ('src="remembered_entries.js"', 'src="outline_panel.js"'),
            ('src="outline_panel.js"', 'src="overview_page.js"'),
            ('src="overview_page.js"', 'src="app.js"'),
            ('aria-controls="conversation-list"', 'id="open-overview"'),
            ('id="open-overview"', 'id="sort-conversations"'),
            ('id="question-form"', 'id="overview"'),
        ):
            with self.subTest(earlier=earlier, later=later):
                self.assertLess(page.index(earlier), page.index(later))

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_bar_names_the_project_after_scrolling(self) -> None:
        function = extract_function(self.source, "updateFloatingHeader")
        result = run_node(PAGE_DOM + r"""
const ready = true, shell = new Node("div"), bar = new Node("header");
document.querySelector = () => bar;
""" + function + r"""
const state = () => { updateFloatingHeader(); return [
  bar.classList.contains("floating"),
  ...["topbar-chat", "topbar-overview"].map(
    (id) => !byId(id).classList.contains("hidden"))]; };
conversationScroll.scrollTop = 97; byId("overview").scrollTop = 0;
assert.deepEqual(state(), [true, true, false]);
shell.classList.add("overview-open");
assert.deepEqual(state(), [false, false, false]);
byId("overview").scrollTop = 49;
assert.deepEqual(state(), [true, false, true]);
""")
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_day_of_a_saved_time(self) -> None:
        start = self.source.index("const MESSAGE_MONTHS")
        result = run_node(
            'const assert = require("node:assert/strict");\n'
            + self.source[start : self.source.index(";", start) + 1]
            + extract_function(self.source, "messageDay") + r"""
const now = new Date(2026, 11, 24, 16, 0);
const day = (...date) => messageDay(new Date(...date).toISOString(), now);
assert.equal(day(2026, 11, 24, 9, 5), "24 Dec");
assert.equal(day(2026, 9, 3, 9, 5), "3 Oct");
assert.equal(day(2025, 11, 31, 9, 5), "31 Dec 2025");
assert.deepEqual(["", null, "soon"].map((x) => messageDay(x, now)),
  ["", "", ""]);
""")
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
