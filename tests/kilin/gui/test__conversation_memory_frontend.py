"""Exercise conversation-memory controls with production frontend functions.

Node.js runs the actual feedback, policy, provenance and navigation handlers
without Qt. Native WebEngine interaction remains covered by optional smoke
checks rather than simulated here.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
import shutil
import unittest

from tests.kilin.gui._frontend_support import extract_function, run_node
from tests.kilin.gui._page_support import PageFixture

_WEB = Path(__file__).resolve().parents[3] / "kilin/gui/web/app.js"
_HTML = Path(__file__).resolve().parents[3] / "kilin/gui/web/index.html"


class TestMemoryInThePage(PageFixture):

    def test_policy_is_shown_changed_and_saved(self) -> None:
        self.page(r"""
send("opened", E.opened);
asked("requestProjectBehavior");
click("open-models");
click('.settings-tab[data-tab="memory"]');
assert.equal(asked("requestProjectBehavior").length, 1);
send("project_behavior", E.project_behavior);
const { values } = E.project_behavior.behavior.memory;
const fields = () => [at("memory-enabled").checked,
  at("memory-questions").value, at("memory-answers").value,
  at("memory-exclude-disliked").checked,
  Number(at("memory-max-hits").value), Number(at("memory-max-tokens").value)];
const saved = [values.enabled, values.questions, values.answers,
  values.exclude_disliked_answers, values.max_hits, values.max_tokens];
assert.deepEqual(fields(), saved);
enter("memory-max-hits", "3");
click("save-memory-policy");
const [request] = asked("saveProjectBehavior");
assert.deepEqual(request.slice(0, 3), [E.opened.project, "memory", ""]);
assert.deepEqual(JSON.parse(request[3]), { ...values, max_hits: 3 });
assert.equal(request[4], E.project_behavior.behavior.revision);
assert.equal(text("memory-policy-status"), "Saving…");
""")

    def test_index_is_brought_up_to_date(self) -> None:
        self.page(r"""
const { project } = E.opened;
send("opened", E.opened);
send("project_behavior", E.project_behavior);
send("memory_status", E.memory_status);
assert.match(text("memory-index-status"), /^No memory index yet/);
for (const [event, data, status] of [
  ["memory_synced", { changed: true, embedded_count: 3 }, /3 new embeddings/],
  ["memory_synced", { changed: false }, /already current/],
  ["memory_sync_failed", { message: "No memory." }, /^No memory\.$/],
]) {
  click("sync-memory-index");
  assert.deepEqual(asked("syncConversationMemory"), [[project]]);
  send("memory_sync_started", { project });
  assert.deepEqual([busy, text("memory-index-status")],
    [true, "Updating conversation memory…"]);
  // The result of another project is not shown here.
  send(event, { ...data, project: "/another" });
  assert.equal(busy, true);
  send(event, { ...data, project });
  assert.equal(busy, false);
  assert.match(text("memory-index-status"), status);
}
""")

    def test_rating_and_used_memories_stand_in_the_row_of_a_message(self):
        """What an answer used is folded, below the answer and not in it."""

        self.page(r"""
const [turn] = E.opened.turns;
const uuid = turn.conversation_turn_uuid;
const reference = { turn_uuid: "a", role: "user", origins: [{
  conversation_id: E.opened.active_conversation_id, turn_number: 1 }] };
send("opened", { ...E.opened, turns: [{ ...turn, parameters: {
  ...turn.parameters, memory_references: [reference] } }] });
send("conversation_feedback", { ...E.conversation_feedback, entries: {
  [uuid]: { assistant: { reaction: "liked" } } } });
const [element] = at("conversation").children;
const row = element.children.at(-1);
assert.ok(row.classList.contains("message-actions"));
const pressed = row.querySelectorAll(".message-feedback").map((button) => [
  button.getAttribute("aria-pressed"),
  button.classList.contains("feedback-active")]);
assert.deepEqual(pressed, [["true", true], ["false", false]]);
const used = row.querySelector(".memory-provenance-wrapper");
assert.equal(used.hidden, true);
assert.equal(element.querySelector(".answer-message").contains(used), false);
click(row.querySelector(".memory-toggle"));
assert.equal(used.hidden, false);
assert.match(text(used), /Turn 1 — Question/);
""")


class TestConversationMemoryFrontend(unittest.TestCase):
    """Verify safe message reactions and source-independent navigation."""

    @classmethod
    def setUpClass(cls) -> None:
        """Load only production UI assets."""

        cls.source = _WEB.read_text(encoding="utf-8")
        cls.html = _HTML.read_text(encoding="utf-8")

    def test_selected_feedback_icons_are_filled(self) -> None:
        """Use filled icons only for feedback confirmed as selected."""

        styles = (_WEB.parent / "styles.css").read_text(encoding="utf-8")
        self.assertIn(
            ".message-feedback.feedback-active svg { fill: currentColor; }",
            styles,
        )
        self.assertIn(
            ".message-action svg { width: 15px; height: 15px; "
            "fill: none;",
            styles,
        )

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_feedback_save_and_correlated_acknowledgement(self) -> None:
        """Ignore wrong replies and restore controls on rejected writes."""

        script = r"""
const assert = require("node:assert/strict");
let ready = true, busy = false, openProjectPath = "/workspace";
const turnUuid = "0123456789abcdef0123456789abcdef";
const classes = new Set();
const button = {
  dataset: {turnUuid, feedbackRole: "assistant", feedbackAction: "liked"},
  classList: {
    toggle: (name, value) => value ? classes.add(name) : classes.delete(name),
    contains: (name) => classes.has(name),
  },
  setAttribute(name, value) { this[name] = value; },
  closest: (name) => name === ".turn"
    ? {dataset: {conversationId: "c-1"}} : row,
};
const status = {textContent: ""};
const row = {
  classList: {toggle: () => {}},
  querySelectorAll: () => [button],
  querySelector: (name) => name === ".message-feedback-status"
    ? status : button,
};
const conversation = {
  querySelectorAll: (name) => name === ".message-feedback"
    ? [button] : name === ".message-actions" ? [row] : [],
};
const calls = [];
const bridge = {
  saveMessageFeedback: (value) => calls.push(JSON.parse(value)),
  requestConversationFeedback: (project) => calls.push({reload: project}),
};
const error = {textContent: "", classList: {remove: () => {}}};
let projectBehaviorData = {intents: []};
let feedbackData = {project: "/workspace",
  revision: "a".repeat(64), entries: {}};
let feedbackSave = {nextId: 0, pending: null};
"""
        for name in (
            "messageFeedback", "memoryIntentNever", "refreshFeedbackControls",
            "setMessageFeedback", "receiveFeedback", "receiveFeedbackSave",
        ):
            script += extract_function(self.source, name)
        script += r"""
refreshFeedbackControls();
assert.equal(button.disabled, false);
setMessageFeedback(button);
assert.equal(calls.length, 1);
assert.deepEqual(calls[0], {
  project: "/workspace", conversation_id: "c-1", turn_uuid: turnUuid,
  role: "assistant", saved: false, reaction: "liked",
  revision: "a".repeat(64), request_id: 1,
});
assert.equal(button.disabled, true);
receiveFeedbackSave({project: "/other", request_id: 1,
  turn_uuid: turnUuid, role: "assistant", error: "wrong project"});
assert.notEqual(feedbackSave.pending, null);
receiveFeedback({project: "/workspace", revision: "outdated", entries: {}});
assert.equal(feedbackData.revision, "a".repeat(64));
receiveFeedbackSave({project: "/workspace", request_id: 1,
  turn_uuid: turnUuid, role: "assistant", revision: "b".repeat(64),
  entries: {[turnUuid]: {assistant: {saved: false, reaction: "liked"}}}});
assert.equal(feedbackSave.pending, null);
assert.equal(button.disabled, false);
assert.equal(button["aria-pressed"], "true");
assert.equal(status.textContent, "Saved.");
setMessageFeedback(button);
assert.equal(calls[1].reaction, "neutral");
receiveFeedbackSave({project: "/workspace", request_id: 2,
  turn_uuid: turnUuid, role: "assistant", error: "stale revision"});
assert.deepEqual(calls[2], {reload: "/workspace"});
assert.equal(status.textContent, "stale revision");
busy = true;
refreshFeedbackControls();
assert.equal(button.disabled, true);
busy = false;
button.dataset.feedbackRole = "user";
button.dataset.feedbackAction = "disliked";
refreshFeedbackControls();
assert.match(button.title, /question.*memory indexing/);
button.dataset.feedbackRole = "assistant";
refreshFeedbackControls();
assert.match(button.title, /answer.*when enabled, context/);
console.log("conversation feedback contract passed");
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("contract passed", result.stdout)

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_project_memory_settings_use_dedicated_scope(self) -> None:
        """Save memory separately from the document-indexing capabilities."""

        script = r"""
const assert = require("node:assert/strict");
let ready = true, busy = false, openProjectPath = "/workspace";
const controls = {};
const byId = (name) => (controls[name] ||= {
  checked: false, _value: "", textContent: "", disabled: false,
  set value(raw) {this._value = String(raw);},
  get value() {return this._value;},
  checkValidity: () => true,
  classList: {add: () => {}, remove: () => {}},
});
const calls = [];
const bridge = {saveProjectBehavior: (...values) => calls.push(values)};
let behaviorSave = {nextId: 0, pending: null};
let displayedMemoryProject = "", displayedMemoryRevision = "";
let memorySyncPending = false;
const values = {enabled: true, questions: "all", answers: "selected",
  max_hits: 4, max_tokens: 1024, exclude_disliked_answers: true};
let projectBehaviorData = {
  project: "/workspace", revision: "revision-1",
  memory: {values, defaults: {...values, enabled: false}},
};
"""
        for name in (
            "saveMemoryBehavior", "memoryPolicyValues", "showNeedsProject",
            "showMemoryPolicy", "saveMemoryPolicy",
        ):
            script += extract_function(self.source, name)
        script += r"""
showMemoryPolicy();
assert.equal(byId("memory-enabled").checked, true);
assert.equal(byId("memory-max-tokens").value, "1024");
byId("memory-max-hits").value = "6";
saveMemoryPolicy();
assert.equal(calls.length, 1);
assert.equal(calls[0][0], "/workspace");
assert.equal(calls[0][1], "memory");
assert.equal(calls[0][2], "");
assert.equal(JSON.parse(calls[0][3]).max_hits, 6);
assert.equal(calls[0][4], "revision-1");
assert.equal(behaviorSave.pending.scope, "memory");
showMemoryPolicy();
assert.equal(byId("memory-max-hits").value, "6");
busy = true;
saveMemoryPolicy();
assert.equal(calls.length, 1);
console.log("memory settings scope passed");
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("scope passed", result.stdout)

    def test_memory_disclosure_stays_in_action_row(self) -> None:
        """Keep memory references collapsed below the answer, not in it."""

        self.assertNotIn("appendMemoryProvenance(answer, turn)", self.source)
        self.assertIn(
            'appendMemoryProvenance(row, turn);',
            extract_function(self.source, "addMessageActions"),
        )
        styles = (_WEB.parent / "styles.css").read_text(encoding="utf-8")
        self.assertIn('.memory-provenance-wrapper[hidden] { display: none; }',
                      styles)
        self.assertIn('.message-actions.memory-available { opacity: 1;',
                      styles)
        self.assertIn('.memory-turn { display: flex; flex-direction: column;',
                      styles)
        self.assertIn('.memory-message { box-sizing: border-box;',
                      styles)
        self.assertIn('flex-wrap: wrap; width: fit-content;', styles)
        self.assertIn('.memory-message-preview { flex-basis: 100%;', styles)
        self.assertIn('.memory-message-name { min-width: 0;', styles)
        self.assertIn('text-overflow: ellipsis; white-space: nowrap;',
                      styles)
        self.assertIn('.memory-message-role { flex: none;', styles)
        self.assertIn('.memory-question { align-self: flex-end;', styles)
        self.assertIn('.memory-answer, .memory-other { align-self:', styles)
        self.assertIn('flex-start;', styles)
        self.assertIn('white-space: pre-wrap;', styles)
        self.assertIn('data.event === "memory_summaries"', self.source)
        self.assertNotIn('.memory-turn-messages', styles)
        self.assertNotIn('.memory-turn-link', styles)

    def test_memory_bubbles_retain_alignment_with_long_text(self) -> None:
        """Constrain bubbles so full summaries do not mask their sides."""

        styles = (_WEB.parent / "styles.css").read_text(encoding="utf-8")
        self.assertIn('width: fit-content; max-width: 85%;', styles)
        self.assertIn(
            '.memory-question { align-self: flex-end; margin-left: auto;',
            styles,
        )
        self.assertIn(
            '.memory-answer, .memory-other { align-self: flex-start; '
            'margin-right: auto;',
            styles,
        )
        self.assertIn('overflow-wrap: anywhere; white-space: pre-wrap;',
                      styles)
        self.assertIn('font: inherit; text-align: left;', styles)

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_no_memory_does_not_add_an_action(self) -> None:
        """Answers without memory keep the existing action row unchanged."""

        script = r"""
const assert = require("node:assert/strict");
const document = {createElement: () => {
  throw Error("unexpected DOM access");
}};
const row = {children: [], append(item) {this.children.push(item);}};
const lastConversationData = null;
"""
        script += extract_function(self.source, "appendMemoryProvenance")
        script += r"""
appendMemoryProvenance(row, {});
appendMemoryProvenance(row, {parameters: {memory_references: []}});
assert.equal(row.children.length, 0);
console.log("no memory action passed");
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("no memory action passed", result.stdout)

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_grouped_memory_origin_preserves_message_roles(self) -> None:
        """Show one clickable line per message, with shared turn origins."""

        script = r"""
const assert = require("node:assert/strict");
const elements = [];
const document = {createElement: (kind) => {
  const element = {kind, children: [], disabled: false, textContent: "",
    listeners: {}, attributes: {}, hidden: false, dataset: {},
    append(...items) {this.children.push(...items);},
    prepend(...items) {this.children.unshift(...items);},
    setAttribute(name, value) {this.attributes[name] = value;},
    addEventListener(name, callback) {this.listeners[name] = callback;},
    focus() {this.focused = true;}};
  elements.push(element);
  return element;
}};
let lastConversationData = {conversations: [
  {conversation_id: "branch", name: "Brainstorming branch"},
  {conversation_id: "different", name: "Other discussion"},
]};
const row = document.createElement("div");
const rowClasses = new Set();
row.classList = {
  add(name) {rowClasses.add(name);},
  toggle(name, active) {
    active ? rowClasses.add(name) : rowClasses.delete(name);
  },
};
let navigation = null;
const openMemoryOrigin = (origin) => {navigation = origin;};
let openProjectPath = "/workspace", memorySummarySequence = 0;
const memorySummaryPending = new Map();
const calls = [];
const bridge = {requestMemorySummaries: (project, json) => {
  calls.push({project, ...JSON.parse(json)});
}};
const firstUuid = "00000000000040008000000000000001";
const secondUuid = "00000000000040008000000000000002";
const thirdUuid = "00000000000040008000000000000003";
"""
        for name in ("requestMemorySummaries", "receiveMemorySummaries",
                     "appendMemoryProvenance"):
            script += extract_function(self.source, name)
        script += r"""
appendMemoryProvenance(row, {
  conversation_turn_uuid: "a".repeat(32),
  parameters: {memory_references: [
  {label: "M1", turn_uuid: firstUuid, role: "user",
    preview: "Old saved question excerpt must not be used", origins: [
    {conversation_id: "archived", turn_number: 2},
    {conversation_id: "branch", turn_number: 2},
  ]},
  {label: "M2", turn_uuid: firstUuid, role: "assistant",
    preview: "Old saved answer excerpt must not be used", origins: [
    {conversation_id: "branch", turn_number: 2},
  ]},
  {label: "M3", turn_uuid: secondUuid, role: "user", origins: [
    {conversation_id: "different", turn_number: 1},
  ]},
  {label: "M4", turn_uuid: thirdUuid, role: "assistant", origins: [
    {conversation_id: "missing", turn_number: 5},
  ]},
]}});
assert.equal(row.children.length, 2);
assert.equal(rowClasses.has("memory-available"), true);
const toggle = row.children[0], wrapper = row.children[1];
const panel = wrapper.children[0];
assert.equal(toggle.className, "message-action memory-toggle");
assert.equal(toggle.children[0].textContent, "4");
assert.equal(toggle.attributes["aria-controls"], panel.id);
assert.equal(toggle.attributes["aria-expanded"], "false");
assert.equal(wrapper.hidden, true);
assert.equal(panel.attributes.role, "region");
let stopped = 0;
toggle.listeners.click({stopPropagation() {stopped++;}});
assert.equal(stopped, 1);
assert.equal(wrapper.hidden, false);
assert.equal(toggle.attributes["aria-expanded"], "true");
assert.equal(rowClasses.has("memory-expanded"), true);
assert.equal(calls.length, 1);
assert.equal(calls[0].project, "/workspace");
assert.equal(calls[0].references.length, 3);
assert.deepEqual(calls[0].references[0].origins,
  [{conversation_id: "branch", turn_number: 2}]);
const groups = panel.children;
const label = (button) => button.children.slice(0, 2)
  .map((child) => child.textContent).join("");
assert.equal(groups.length, 3);
const firstMessages = groups[0].children;
assert.equal(firstMessages.length, 2);
assert.equal(firstMessages[0].kind, "button");
assert.equal(label(firstMessages[0]),
  "Brainstorming branch · Turn 2 — Question");
assert.equal(firstMessages[0].children[0].className, "memory-message-name");
assert.equal(firstMessages[0].children[1].className, "memory-message-role");
assert.equal(firstMessages[0].children[2].className, "memory-message-preview");
assert.equal(firstMessages[0].children[2].textContent, "");
assert.equal(firstMessages[0].children[2].hidden, true);
assert.equal(firstMessages[0].className,
  "memory-message memory-question");
assert.equal(label(firstMessages[1]),
  "Brainstorming branch · Turn 2 — Answer");
assert.equal(firstMessages[1].className,
  "memory-message memory-answer");
// Retrieval is dynamic and untruncated; no saved excerpt is displayed.
const full = "<script>Untrusted remembered text</script> " + "X".repeat(800);
receiveMemorySummaries({project: "/foreign",
  request_id: calls[0].request_id,
  summaries: [{turn_uuid: firstUuid, role: "assistant", text: full}]});
assert.equal(firstMessages[1].children[2].hidden, true);
// An unrelated project's reply must be ignored, even when IDs collide.
// The next expansion requests the authoritative current trace again.
assert.equal(groups[1].children.length, 1);
assert.equal(groups[1].children[0].children.length, 3);
assert.equal(label(groups[1].children[0]),
  "Other discussion · Turn 1 — Question");
assert.equal(groups[2].children.length, 1);
assert.equal(groups[2].children[0].disabled, true);
assert.equal(label(groups[2].children[0]),
  "Conversation unavailable — Answer");
assert.match(groups[2].children[0].title, /not source evidence/);
firstMessages[0].listeners.click({stopPropagation() {}});
assert.deepEqual(navigation, {conversation_id: "branch", turn_number: 2});
navigation = null;
firstMessages[1].listeners.click({stopPropagation() {}});
assert.deepEqual(navigation, {conversation_id: "branch", turn_number: 2});
navigation = null;
groups[1].children[0].listeners.click({stopPropagation() {}});
assert.deepEqual(navigation, {conversation_id: "different", turn_number: 1});
assert.equal(elements.filter((element) =>
  element.className === "memory-turn-link").length, 0);
assert.equal(elements.filter((element) => element.kind === "sup").length, 0);
row.listeners.keydown({key: "Escape", stopPropagation() {stopped++;}});
assert.equal(stopped, 2);
assert.equal(wrapper.hidden, true);
assert.equal(toggle.attributes["aria-expanded"], "false");
assert.equal(toggle.focused, true);
toggle.listeners.click({stopPropagation() {stopped++;}});
assert.equal(wrapper.hidden, false);
assert.equal(calls.length, 2);
// The older answer summary must not overtake the newest request.
receiveMemorySummaries({project: "/workspace",
  request_id: calls[0].request_id,
  summaries: [{turn_uuid: firstUuid, role: "assistant", text: "stale"}]});
assert.equal(firstMessages[1].children[2].hidden, true);
receiveMemorySummaries({project: "/workspace",
  request_id: calls[1].request_id,
  summaries: [
    {turn_uuid: firstUuid, role: "user",
      text: "What did we decide about the design?"},
    {turn_uuid: firstUuid, role: "assistant", text: full},
    {turn_uuid: secondUuid, role: "user", text: "Second question"},
  ]});
assert.equal(firstMessages[0].children[2].textContent,
  "What did we decide about the design?");
assert.equal(firstMessages[1].children[2].textContent, full);
assert.equal(firstMessages[1].children[2].innerHTML, undefined);
assert.equal(firstMessages[1].children[2].hidden, false);
assert.equal(groups[1].children[0].children[2].textContent,
  "Second question");
toggle.listeners.click({stopPropagation() {stopped++;}});
assert.equal(wrapper.hidden, true);
toggle.listeners.click({stopPropagation() {stopped++;}});
assert.equal(calls.length, 3);
receiveMemorySummaries({project: "/workspace",
  request_id: calls[2].request_id,
  summaries: [{turn_uuid: firstUuid, role: "assistant",
    text: "Updated summary from the trace."}]});
assert.equal(firstMessages[1].children[2].textContent,
  "Updated summary from the trace.");
assert.equal(firstMessages[0].children[2].hidden, true);
console.log("grouped memory provenance passed");
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("grouped memory provenance passed", result.stdout)

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_memory_question_preview_has_160_character_limit(self) -> None:
        """Shorten displayed questions, not trace text or answer summaries."""

        script = r"""
const assert = require("node:assert/strict");
let openProjectPath = "/workspace";
const memorySummaryPending = new Map();
"""
        script += extract_function(self.source, "receiveMemorySummaries")
        script += r"""
let sequence = 0;
function show(text, role) {
  const requestId = ++sequence;
  const preview = {dataset: {requestId: String(requestId)},
    hidden: true, textContent: ""};
  memorySummaryPending.set(requestId, {project: "/workspace", entries: [
    {turnUuid: "turn-1", role, preview},
  ]});
  receiveMemorySummaries({project: "/workspace", request_id: requestId,
    summaries: [{turn_uuid: "turn-1", role, text}]});
  return preview;
}
assert.equal(show("Q".repeat(159), "user").textContent, "Q".repeat(159));
assert.equal(show("Q".repeat(160), "user").textContent, "Q".repeat(160));
assert.equal(show("Q".repeat(161), "user").textContent,
  "Q".repeat(159) + "…");
const question = show("🧪".repeat(161), "user");
assert.equal(question.textContent, "🧪".repeat(159) + "…");
assert.equal(Array.from(question.textContent).length, 160);
assert.equal(question.hidden, false);
assert.equal(show("", "user").hidden, true);
const answer = "A".repeat(900);
assert.equal(show(answer, "assistant").textContent, answer);
assert.equal(show(answer, "assistant").hidden, false);
assert.equal(memorySummaryPending.size, 0);
console.log("memory question limit passed");
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("memory question limit passed", result.stdout)

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_memory_navigation_never_becomes_a_source_citation(self) -> None:
        """Use recorded origins for conversation links, not evidence IDs."""

        script = r"""
const assert = require("node:assert/strict");
const elements = [];
const document = {createElement: (kind) => {
  const element = {kind, children: [], disabled: false, textContent: "",
    listeners: {}, attributes: {}, hidden: false, dataset: {},
    append(...items) {this.children.push(...items);},
    prepend(...items) {this.children.unshift(...items);},
    setAttribute(name, value) {this.attributes[name] = value;},
    addEventListener(name, callback) {this.listeners[name] = callback;},
    focus() {this.focused = true;}};
  elements.push(element);
  return element;
}};
let lastConversationData = {conversations: [
  {conversation_id: "c-1", name: "Original brainstorming"},
]};
let busy = false, bridge = {}, reading = null, activeConversationId = "c-2";
let memoryNavigation = null;
const row = document.createElement("div");
const rowClasses = new Set();
row.classList = {
  add(name) {rowClasses.add(name);},
  toggle(name, active) {
    active ? rowClasses.add(name) : rowClasses.delete(name);
  },
};
const openMemoryOrigin = (origin) => {memoryNavigation = origin;};
"""
        script += extract_function(self.source, "appendMemoryProvenance")
        script += r"""
appendMemoryProvenance(row, {
  conversation_turn_uuid: "b".repeat(32),
  parameters: {memory_references: [{label: "M1", role: "assistant",
    origins: [{conversation_id: "c-1", turn_number: 2}]}]},
});
assert.equal(row.children.length, 2);
const toggle = row.children[0], wrapper = row.children[1];
const panel = wrapper.children[0];
assert.equal(wrapper.hidden, true);
assert.equal(panel.className, "memory-provenance");
assert.match(toggle.title, /not source evidence/);
assert.match(panel.attributes["aria-label"], /not source evidence/);
assert.equal(panel.children.length, 1);
const group = panel.children[0];
assert.equal(group.children.length, 1);
const button = group.children[0];
assert.equal(button.disabled, false);
assert.equal(button.children.map((item) => item.textContent).join(""),
  "Original brainstorming · Turn 2 — Answer");
assert.equal(button.className, "memory-message memory-answer");
assert.match(button.title, /not source evidence/);
button.listeners.click({stopPropagation: () => {}});
assert.deepEqual(memoryNavigation, {conversation_id: "c-1", turn_number: 2});
lastConversationData.conversations = [];
appendMemoryProvenance(row, {
  conversation_turn_uuid: "c".repeat(32),
  parameters: {memory_references: [{label: "M1",
    origins: [{conversation_id: "c-1", turn_number: 2}]}]},
});
const missing = row.children[3].children[0].children[0].children[0];
assert.equal(missing.disabled, true);
assert.equal(missing.children.map((item) => item.textContent).join(""),
  "Conversation unavailable — Message");
assert.equal(elements.filter((element) => element.kind === "sup").length, 0);
console.log("memory provenance separate passed");
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("separate passed", result.stdout)
