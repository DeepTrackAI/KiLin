"""Verify the outline of a chat in the desktop page.

These Node.js tests execute the production panel class, and the functions of
``app.js`` that connect it to the chat, with a small DOM. The core decides
what belongs to an outline; the page only draws it, marks the selected answer
and goes to an answer. The heights of the panels are covered only by manual
checks.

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
  waiting = []; panel.timer = null; tasks.forEach((task) => task?.());
};
const panelElement = byId("outline-panel");
panelElement.scrollTop = 0;
panelElement.append(byId("outline-list"), byId("outline-missing"));
// The entries are drawn by a class of their own.
const shownEntries = [], remembered = {
  show: (data) => shownEntries.push(data?.revision ?? null),
  list: (entries, place, open) => entries.map((entry) => {
    const line = new Node("button");
    line.textContent = `${entry.text} (${place(entry)})`;
    line.addEventListener("click", () => open(entry));
    return line;
  }),
};
"""

_PANEL = r"""
let chat = { project: "/project", conversation_id: "chat" }, idle = true;
const asked = [], opened = [], copied = [];
const panel = new globalThis.OutlinePanel(
  { requestOutline: (raw) => asked.push(JSON.parse(raw)) }, {
    chat: () => chat, idle: () => idle, name: () => "My chat",
    question: (text) => text.split("\n\nAttached files:")[0],
    open: (entry) => opened.push(entry.number), copy: (x) => copied.push(x),
    remembered,
  });
const entry = (number, question, outcome, status = "answered") => ({
  number, turn_uuid: `t${number}`, question, outcome, status,
});
const missing = entry(3, "At which\ntemperature?",
  "Not found in the documents", "not_found");
const outline = {
  topics: [
    [entry(1, "What do they measure?", "Diffusion."), missing],
    [entry(2, "Which laser?\n\nAttached files:\n- sources/a.md", "532 nm."),
      entry(5, "And the <b>dye</b>?", "Rhodamine.")],
    [entry(6, "Which camera?", "")],
  ],
  not_found: [missing], questions: 5, markdown: "- **What?**",
  remembered: [], forgotten: [], revision: "r1",
};
const reply = (values = {}) => panel.receive({
  request_id: panel.requestId, ...chat, ...outline, ...values });
const part = (line, name) => line.querySelector(`.outline-${name}`);
const lines = (box) => box.querySelectorAll(".outline-line").filter(
  (line) => !line.classList.contains("hidden"));
const topics = () => byId("outline-list").querySelectorAll(".outline-topic");
// Question, what came out of it, and whether it is marked.
const seen = () => topics().map((box) => lines(box).map((line) => [
  part(line, "question").textContent, part(line, "outcome").textContent,
  ...(line.getAttribute("aria-current") ? ["here"] : []),
]));
const toggle = (index) => topics()[index].querySelector(".outline-toggle");
const hidden = () => panelElement.classList.contains("hidden");
globalThis.window = { innerWidth: 1280, innerHeight: 800 };
document.body = new Node("body");
let scrolled;
document.addEventListener = (name, handler) => { scrolled = handler; };
const hover = () => document.body.querySelector(".outline-hover");
const shownBox = () => !hover().classList.contains("hidden");
"""


def _panel_source() -> str:
    """Read the production class with its constant."""

    return (_WEB / "outline_panel.js").read_text(encoding="utf-8").replace(
        '"use strict";', "")


class TestOutlineFollowsThePage(PageFixture):

    def test_outline_follows_what_changes_it(self) -> None:
        self.page(r"""
const revised = (event, method) => {
  const [[request]] = asked(method);
  send(event, { ...E.conversation_feedback, ...JSON.parse(request) });
};
send("opened", E.opened);
send("conversation_feedback", E.conversation_feedback);
assert.equal(asked("requestOutline").length, 1);
click(".message-feedback");
revised("message_feedback", "saveMessageFeedback");
assert.equal(asked("requestOutline").length, 1);
send("project_behavior", E.project_behavior);
send("memory_messages", E.memory_messages);
click("#memory-messages-list button");
revised("memory_exclusion", "setMemoryExclusion");
assert.equal(asked("requestOutline").length, 1);
enter("question", "Why not?");
click("send");
send("answered", E.answered);
assert.equal(asked("requestOutline").length, 1);
""")

    def test_chat_that_is_read_shows_its_own_outline(self) -> None:
        self.page(r"""
const [chat] = E.opened.conversations;
const conversations = [chat, { ...chat, conversation_id: "other",
  name: "Other" }];
const outline = (question) => ({ ...E.outline, questions: 3,
  topics: [[{ ...E.outline.topics[0][0], question }]] });
const item = (name) => page.querySelectorAll(".conversation-item").find(
  (one) => text(one) === name);
send("opened", { ...E.opened, conversations });
const [[request]] = asked("requestOutline");
send("outline", { ...outline("Of the open chat?"), ...JSON.parse(request) });
assert.ok(shown("outline-panel"));
assert.match(text("outline-list"), /Of the open chat\?/);
enter("question", "Why not?");
click("send");
click(item("Other"));
send("conversation_viewed", { conversation_id: "other",
  turns: E.opened.turns, outline: outline("Of the other chat?") });
assert.match(text("outline-list"), /Of the other chat\?/);
click(item(chat.name));
assert.match(text("outline-list"), /Of the open chat\?/);
// A chat with fewer than three questions has none.
send("conversation_opened", E.opened);
assert.equal(shown("outline-panel"), false);
""")


@unittest.skipUnless(shutil.which("node"), "Node.js is not available")
class TestOutlinePanel(unittest.TestCase):

    def _run(self, script: str) -> None:
        """Run a script with the production panel and a small page."""

        result = run_node(_PAGE + _panel_source() + _PANEL + script)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_only_the_topic_that_is_read_shows_its_questions(self) -> None:
        self._run(r"""
panel.select(5); reply();
assert.equal(hidden(), false);
assert.equal(byId("outline-count").textContent, "3 topics · 5 questions");
assert.deepEqual(seen(), [
  [["What do they measure?", "2 questions"]],
  [["Which laser?", "532 nm."], ["And the <b>dye</b>?", "Rhodamine.", "here"]],
  [["Which camera?", ""]],
]);
assert.deepEqual([0, 1].map((x) => toggle(x).getAttribute("aria-expanded")),
  ["false", "true"]);
panel.select(1);
assert.deepEqual(seen(), [
  [["What do they measure?", "Diffusion.", "here"],
    ["At which temperature?", "Not found in the documents"]],
  [["Which laser?", "2 questions"]],
  [["Which camera?", ""]],
]);
const number = part(lines(topics()[0])[1], "number");
assert.equal(number.textContent, "3");
panel.select(0);
assert.deepEqual(seen().map((x) => x.length), [1, 1, 1]);
""")

    def test_missing_answers_are_listed_at_the_end(self) -> None:
        self._run(r"""
reply();
const [heading, line] = byId("outline-missing").children;
assert.equal(heading.textContent, "Not found in the documents");
assert.deepEqual([part(line, "question").textContent,
  part(line, "outcome").textContent], ["At which temperature?", ""]);
line.click(); assert.deepEqual(opened, [3]);
// Only the line in its topic is marked.
panel.select(3);
assert.equal(panelElement.querySelectorAll(".here").length, 1);
reply({ not_found: [] });
assert.deepEqual(byId("outline-missing").children, []);
""")

    def test_long_messages_are_cut(self) -> None:
        self._run(r"""
const text = "Correct this: " + "Lasers are bright. ".repeat(100);
reply({ topics: [[entry(1, text, "")]], not_found: [] });
const shown = seen()[0][0][0];
assert.ok(shown.startsWith("Correct this: Lasers") && shown.endsWith("…"));
assert.ok(shown.length <= 301);
outlineHover.show(lines(topics()[0])[0], entry(1, text, ""), shown, "");
assert.equal(hover().children[1].textContent, shown);
""")

    def test_box_shows_the_whole_line_under_the_pointer(self) -> None:
        self._run(r"""
reply();
const line = () => lines(topics()[0])[0];
line().box = { left: 1000, top: 700, bottom: 740, width: 280, height: 40 };
const size = { width: 280, height: 200 };
line().handlers.pointerenter();
assert.equal(hover(), null);
outlineHover.make(); hover().box = size;
waiting.at(-1)();
assert.deepEqual(hover().children.map((x) => x.textContent),
  ["Question 1", "What do they measure?", "Diffusion."]);
assert.equal(shownBox(), true);
// To the left of the column, and not below the end of the window.
assert.deepEqual({ ...hover().style }, { left: "712px", top: "588px" });
line().handlers.pointerleave(); assert.equal(shownBox(), false);
// Below a line of the overview, or above it where there is no room.
outlineHover.show(Object.assign(new Node("button"), {
  box: { left: 300, top: 100, bottom: 130 } }), entry(3, "", ""), "Why?", "");
assert.deepEqual({ ...hover().style }, { left: "300px", top: "138px" });
assert.deepEqual(hover().children.map((x) => x.textContent),
  ["Question 3", "Why?"]);
outlineHover.show(Object.assign(new Node("button"), {
  box: { left: 300, top: 700, bottom: 730 } }), entry(3, "", ""), "Why?", "");
assert.deepEqual({ ...hover().style }, { left: "300px", top: "492px" });
// A click, scrolling, and a new outline close it.
line().click(); assert.equal(shownBox(), false);
outlineHover.show(line(), entry(1, "", ""), "Which?", "");
scrolled(); assert.equal(shownBox(), false);
outlineHover.show(line(), entry(1, "", ""), "Which?", "");
reply(); assert.equal(shownBox(), false);
assert.equal(document.body.children.length, 1);
""")

    def test_sign_opens_a_topic_and_a_line_goes_to_its_answer(self) -> None:
        self._run(r"""
panel.select(5); reply();
const open = () => topics().map((x) => x.classList.contains("open"));
toggle(0).click(); toggle(1).click();
assert.deepEqual(open(), [true, false, false]);
assert.deepEqual(opened, []);
// What the user opened stays open when the outline is drawn again.
reply(); assert.deepEqual(open(), [true, false, false]);
lines(topics()[0])[1].click(); lines(topics()[1])[0].click();
assert.deepEqual(opened, [3, 2]);
// The topic that is read next opens, also if it was closed before.
panel.select(6); panel.select(2);
assert.deepEqual(open(), [true, true, false]);
// Another chat starts anew.
panel.opened(6); reply(); assert.deepEqual(open(), [false, true, false]);
""")

    def test_short_chats_have_no_outline(self) -> None:
        self._run(r"""
reply({ questions: 2 }); assert.equal(hidden(), true);
reply({ questions: 3 }); assert.equal(hidden(), false);
// The section waits for the outline of the next chat, unless it is short.
panel.opened(3); assert.equal(hidden(), false);
assert.deepEqual(byId("outline-list").children, []);
panel.opened(2); assert.equal(hidden(), true);
reply(); assert.equal(hidden(), false);
reply({ error: "The chat is not open." }); assert.equal(hidden(), true);
""")

    def test_what_is_remembered_stands_first(self) -> None:
        self._run(r"""
const list = () => byId("outline-remembered-list").children.map(
  (x) => x.textContent);
const none = () => byId("outline-remembered").classList.contains("hidden");
reply(); assert.deepEqual([none(), list()], [true, []]);
const entries = [
  { text: "Use metres.", project: false, question: 4 },
  { text: "Two lasers.", project: true, question: 0 }];
reply({ remembered: entries, revision: "r2" });
assert.deepEqual([none(), list()], [false,
  ["Use metres. (This chat)", "Two lasers. (Whole project)"]]);
assert.equal(byId("outline-remembered-count").textContent, "(2)");
assert.equal(topics().length, 3);
byId("outline-remembered-list").children[0].click();
assert.deepEqual(opened, [4]);
assert.deepEqual(shownEntries, ["r1", "r2"]);
// A short chat shows only these, and no more than their height.
const short = () => panelElement.classList.contains("outline-short");
assert.equal(short(), false);
reply({ remembered: entries, questions: 1 });
assert.deepEqual([hidden(), short(), topics().length, list().length],
  [false, true, 0, 2]);
assert.equal(byId("outline-count").textContent, "");
// A change is shown before the next outline arrives, but not in a chat that
// is only read.
panel.changed({ remembered: entries.slice(1), forgotten: [], revision: "r3" });
assert.deepEqual([list().length, shownEntries.at(-1)], [1, "r3"]);
later(); assert.equal(asked.length, 1);
panel.changed({ error: "Changed." }); assert.equal(list().length, 1);
later(); assert.equal(asked.length, 2);
panel.show({ ...outline, revision: "r4" });
panel.changed({ remembered: [], forgotten: [], revision: "r5" });
assert.equal(shownEntries.at(-1), "r4");
// Another chat is opened: nothing is known about it yet.
panel.opened(5); assert.deepEqual([shownEntries.at(-1), list()], [null, []]);
""")

    def test_core_is_asked_once_about_several_changes(self) -> None:
        self._run(r"""
panel.request(); panel.request(); later();
assert.deepEqual(asked, [{ ...chat, request_id: 1 }]);
// A late answer to an earlier request, or about another chat, is ignored.
panel.request(); later();
for (const other of [
  { request_id: 1 }, { project: "/other" }, { conversation_id: "x" },
]) {
  reply(other); assert.equal(topics().length, 0);
}
reply(); assert.equal(topics().length, 3);
// Not while the engine is busy, also if it became busy in between.
idle = false; panel.request(); later();
idle = true; panel.request(); idle = false; later();
assert.equal(asked.length, 2);
""")

    def test_other_chat_is_read_meanwhile(self) -> None:
        self._run(r"""
reply(); toggle(0).click();
panel.show({ ...outline, topics: outline.topics.slice(0, 1), questions: 3 });
assert.deepEqual(seen(), [[["What do they measure?", "2 questions"]]]);
// The outline of the open chat does not take its place.
reply(); assert.equal(topics().length, 1);
panel.show(null); assert.equal(hidden(), true);
// An answer may have been completed: ask once more.
panel.returned(); assert.equal(topics().length, 3);
assert.equal(hidden(), false);
later(); assert.equal(asked.length, 1);
""")

    def test_outline_is_copied_with_the_name_of_the_chat(self) -> None:
        self._run(r"""
byId("outline-copy").click(); assert.deepEqual(copied, []);
reply(); byId("outline-copy").click();
assert.deepEqual(copied, ["# My chat\n\n- **What?**\n"]);
assert.equal(byId("outline-copy").textContent, "Copied");
later(); assert.equal(byId("outline-copy").textContent, "Copy outline");
panel.show({ ...outline, markdown: "- read" }); byId("outline-copy").click();
assert.equal(copied[1], "# My chat\n\n- read\n");
""")

    def test_section_scrolls_to_the_marked_line(self) -> None:
        self._run(r"""
reply(); panelElement.box = { top: 100, bottom: 300 };
const place = (line, top) => { line.box = { top, bottom: top + 40 }; };
panel.list.selected = 6;
const [one, two] = lines(topics()[2]).concat(lines(topics()[0]));
place(one, 280); panel.list.refresh(); panel.reveal();
assert.equal(panelElement.scrollTop, 28);
place(two, 60); panel.list.select(1); panel.reveal();
assert.equal(panelElement.scrollTop, -20);
place(two, 200); panel.reveal(); assert.equal(panelElement.scrollTop, -20);
// The heading stays at the top of the section and covers a line below it.
byId("outline-title").box = { top: 100, bottom: 138 };
place(two, 120); panel.reveal(); assert.equal(panelElement.scrollTop, -46);
place(two, 140); panel.reveal(); assert.equal(panelElement.scrollTop, -46);
byId("outline-title").box = undefined; panelElement.scrollTop = -20;
place(two, 200);
// A topic that closes above the next one does not move that one.
topics()[1].getBoundingClientRect = () => ({
  top: topics()[0].classList.contains("open") ? 200 : 120 });
panel.select(2); assert.equal(panelElement.scrollTop, -100 - 108);
""")


class TestOutlineInThePage(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        cls.source = (_WEB / "app.js").read_text(encoding="utf-8")

    def test_page_loads_the_panel_before_it_uses_it(self) -> None:
        page = (_WEB / "index.html").read_text(encoding="utf-8")
        self.assertLess(page.index('src="outline_panel.js"'),
                        page.index('src="app.js"'))
        section = page.index('id="outline-panel" class="outline-panel hidden"')
        for earlier in ('class="workspace-panel"', 'id="side-divider"'):
            self.assertLess(page.index(earlier), section)
        for later in ('id="outline-divider"', 'class="references-panel"'):
            self.assertLess(section, page.index(later))

    def test_heading_stays_while_the_section_scrolls(self) -> None:
        page = (_WEB / "index.html").read_text(encoding="utf-8")
        self.assertIn('<summary id="outline-title">Outline</summary>', page)
        styles = (_WEB / "styles.css").read_text(encoding="utf-8")
        self.assertRegex(
            styles, r"\.outline-panel summary \{ position: sticky;[^}]*"
            r"background: var\(--surface-soft\); \}")

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_line_selects_its_answer_and_shows_its_question(self) -> None:
        functions = "".join(
            extract_function(self.source, name)
            for name in ("openMemoryOrigin", "highlightMemoryOrigin"))
        result = run_node(PAGE_DOM + r"""
let memoryNavigation = null, reading = null, busy = false;
let activeConversationId = "chat", answeringConversationId = "";
const lastConversationData = { conversations: ["chat", "other"].map(
  (conversation_id) => ({ conversation_id })) };
const shownTurns = new WeakMap(), done = [], bridge = {
  selectConversation: (id) => done.push(["open", id]) };
const setBusy = (value) => { busy = value; };
const readConversation = (item) => done.push(["read", item.conversation_id]);
const selectTurn = (item, turn) => done.push(["select", turn]);
for (const number of [1, 2]) {
  const item = new Node("article"); item.className = "turn";
  item.dataset.turnIndex = String(number - 1);
  item.scrollIntoView = ({ block }) => done.push([block, number]);
  shownTurns.set(item, { turn: `turn ${number}` }); conversation.append(item);
}
const took = () => done.splice(0);
""" + functions + r"""
const marked = () => conversation.children.map(
  (x) => x.classList.contains("memory-origin-highlight"));
openMemoryOrigin({ conversation_id: "chat", turn_number: 2 }, true);
assert.deepEqual(took(), [["select", "turn 2"], ["start", 2]]);
assert.deepEqual(marked(), [false, false]);
// A remembered message is highlighted, as before.
openMemoryOrigin({ conversation_id: "chat", turn_number: 1 });
assert.deepEqual(took(), [["center", 1]]);
assert.deepEqual(marked(), [true, false]);
// Another chat opens first.
openMemoryOrigin({ conversation_id: "other", turn_number: 1 }, true);
assert.deepEqual(took(), [["open", "other"]]);
activeConversationId = "other"; highlightMemoryOrigin();
assert.deepEqual(took(), [["select", "turn 1"], ["start", 1]]);
""")
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
