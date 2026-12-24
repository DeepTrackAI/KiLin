"""Verify how the desktop engine asks the documents instead of the chat.

The page sends the wish among the settings of a question, like a typed seed.
The engine hands it to the core and records it with the request, so that a
replay asks for the same.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from tests.kilin.gui._engine_support import EngineRecordingFixture, _nodes

_QUESTION = "Which laser did we choose?"


class TestEngineQuestionsAboutTheChat(EngineRecordingFixture):

    def _requests(self, kind):
        """Return the recorded requests of one kind, in their order."""
        path = self.engine.conversation_store.state_path(
            self.engine.active_conversation)
        self.engine.close()
        return [node["details"] for node in sorted(
            _nodes(path), key=lambda node: node["event"]["sequence"],
        ) if node["event"]["event_type"] == f"{kind}.started"]

    def test_quotes_go_to_the_page_with_their_references(self) -> None:
        first = self._ask("We use the 532 nm laser.")
        self._ask(_QUESTION)
        turn = self.events[-1]["turn"]
        self.assertEqual(self.events[-1]["event"], "answered")
        self.assertEqual(turn["parameters"]["about_chat"], {
            "kind": "topic", "where": "chat", "topic": "laser"})
        self.assertEqual(turn["parameters"]["chat_references"], [{
            "conversation_id":
            self.engine.active_conversation.conversation_id,
            "turn_uuid": first.conversation_turn_uuid, "number": 1,
            "timestamp": first.timestamp}])
        self.assertNotIn("from_documents",
                         self._requests("gui.question.request")[-1])

    def test_wish_of_the_page_reaches_the_core(self) -> None:
        self._ask("We use the 532 nm laser.")
        self.engine.session.chat_session.sampled_calls = 1
        for options in (
            {"generation_settings": {
                "temperature": 0.5, "_title_question": _QUESTION,
                "_from_documents": True}},
            {"from_documents": True},
        ):
            with self.subTest(options=options):
                turn = self._ask(_QUESTION, **options)
                self.assertIs(turn.parameters["from_documents"], True)
                self.assertNotIn("about_chat", turn.parameters)
        self.assertIs(self._regenerate().parameters["from_documents"], True)
        requests = self._requests("gui.question.request")
        self.assertEqual([item.get("from_documents") for item in requests],
                         [None, True, True])
        # It is no setting of the model.
        self.assertEqual(requests[1]["generation_settings"],
                         {"temperature": 0.5})
