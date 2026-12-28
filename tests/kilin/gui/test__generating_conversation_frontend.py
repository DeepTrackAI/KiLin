"""Show in the list of chats which one is getting an answer.

The mark belongs to the chat with the question, also while the user reads
another one, and goes when the answer has ended.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
import unittest

from tests.kilin.gui._page_support import PageFixture

_STYLES = Path(__file__).resolve().parents[3] / "kilin/gui/web/styles.css"
_LIST = r"""
const [chat] = E.opened.conversations;
const items = () => page.querySelectorAll(".conversation-item");
const active = () => items().filter(
  (item) => item.classList.contains("active")).map(text);
const generating = () => items().filter(
  (item) => item.classList.contains("generating")).map(
  (item) => [item.dataset.conversationId, item.getAttribute("aria-label")]);
"""


class TestGeneratingConversationFrontend(PageFixture):

    def test_only_the_answering_chat_is_marked_until_the_end(self) -> None:
        self.page(_LIST + r"""
const conversations = [chat,
  { ...chat, conversation_id: "other", name: "Other" }];
const answering = [[chat.conversation_id, `${chat.name} (generating answer)`]];
for (const [event, data] of [["answered", E.answered],
  ["error", { message: "No memory." }], ["answer_cancelled"]]) {
  send("opened", { ...E.opened, conversations });
  // Other work is no answer.
  setBusy(true, "Updating the index…");
  assert.deepEqual(generating(), []);
  setBusy(false);
  enter("question", "Why not?");
  click("send");
  assert.deepEqual(generating(), answering);
  // Another chat is read meanwhile, and the list is drawn again.
  click(items().find((item) => text(item) === "Other"));
  send("conversation_viewed", { conversation_id: "other", turns: [] });
  assert.deepEqual(active(), ["Other"]);
  assert.deepEqual(generating(), answering);
  send(event, data);
  assert.deepEqual(generating(), [], event);
  for (const item of items()) {
    assert.equal(item.getAttribute("aria-label"), text(item));
  }
}
""")

    def test_first_question_brings_an_empty_chat_into_the_list(self) -> None:
        self.page(_LIST + r"""
send("opened", { ...E.opened, turns: [], conversations: [
  { ...chat, name: "Conversation 1", empty: true }] });
assert.deepEqual(items(), []);
enter("question", "Summarize this paper?");
click("send");
assert.deepEqual(items().map((item) => [item.textContent, item.className]),
  [["Summarize this paper",
    "conversation-item active provisional generating"]]);
send("error", { message: "No memory." });
assert.deepEqual(items(), []);
""")

    def test_movement_respects_the_system_setting(self) -> None:
        styles = _STYLES.read_text(encoding="utf-8")
        self.assertIn(".conversation-item.generating", styles)
        self.assertIn("animation: send-waiting", styles)
        self.assertIn("prefers-reduced-motion: reduce", styles)


if __name__ == "__main__":
    unittest.main()
