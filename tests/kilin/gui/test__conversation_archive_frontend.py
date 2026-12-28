"""Exercise the deletion of a chat in the page."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import unittest

from tests.kilin.gui._page_support import PageFixture


class TestDeletedChatInThePage(PageFixture):

    def test_page_says_where_the_record_of_the_chat_is(self) -> None:
        self.page(r"""
send("opened", E.opened);
click(".conversation-delete");
await answer("cancel");
assert.deepEqual(asked("deleteConversation"), []);
click(".conversation-delete");
await answer("confirm");
const conversation_id = E.opened.active_conversation_id;
assert.deepEqual(asked("deleteConversation"), [[conversation_id]]);
send("conversation_delete_started", { conversation_id });
assert.equal(page.querySelectorAll(".conversation-item").length, 0);
assert.match(text("activity-text"), /^Conversation removed/);
assert.equal(text("activity-detail"),
  "The archived trace remains in logs/traces/.deleted/.");
""")


if __name__ == "__main__":
    unittest.main()
