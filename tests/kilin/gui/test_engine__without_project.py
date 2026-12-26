"""Refuse each command that needs an open project, and say so.

The page offers these commands only while a project is open, but a command
can arrive after the project has closed.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from kilin.gui.engine import ChatEngine

_CHAT = {"project": "/p", "conversation_id": "c", "request_id": 1}
_ERRORS = {
    "ask": (("Why?",), "Open a project before asking a question."),
    "regenerate": (("0",), "Open a project before asking a question."),
    "create_conversation": ((), "Open a project first."),
    "select_conversation": (("c",), "Open a project first."),
    "rename_conversation": (("c", "New"), "Open a project first."),
    "delete_conversation": (("c",), "Open a project first."),
    "check_sources": (
        (["a.md"],), "Could not check the sources: Open a project first."),
    "add_project_sources": (
        (["a.md"],), "Could not finish adding sources: Open a project first."),
    "remove_project_sources": (
        (["sources/a.md"],),
        "Could not remove sources: Open a project first."),
    "sync_sources": (
        ({"sources/a.md": "keep"},),
        "Could not update sources: Open a project first."),
    "edit_folder": (
        ("outputs", "add"),
        "Could not change outputs/: Open a project first."),
    "rename_project": (
        ("New",), "Could not rename the project: Open a project first."),
    "apply_model_settings": (
        ({},), "Could not apply model settings: Open a project first."),
    "apply_indexing_settings": (
        ({},), "Could not apply indexing settings: "
        "Open a project before changing indexing."),
    "save_source_card_settings": (
        ({},), "Could not update source cards: "
        "Open a project before changing cards."),
    "regenerate_source_cards": (
        (), "Could not regenerate source cards: "
        "Open a project before regenerating."),
    "behavior_settings": (
        (), "Could not read the project behavior: Open a project first."),
    "tool_settings": (
        (), "Could not read the tool settings: Open a project first."),
    "save_tool_settings": (
        ("python", {}),
        "Could not save the tool settings: Open a project first."),
}
# These answers repeat what the page asked, so that it can match them.
_ANSWERS = {
    "regeneration": (
        ({**_CHAT, "turn_uuid": "t"},), "regeneration", _CHAT,
        "The chat is not open."),
    "outline": ((_CHAT,), "outline", _CHAT, "The chat is not open."),
    "save_answer_settings": (
        ({}, 1, "/p"), "answer_settings_failed",
        {"project": "/p", "request_id": 1, "verified": False},
        "Could not save the answer settings: Open a project first."),
    "save_behavior_settings": (
        ("/p", "memory", "", {}, "r", 1), "project_behavior",
        {"project": "/p", "scope": "memory", "request_id": 1},
        "Open a project first."),
    "conversation_feedback": (
        ("/p",), "conversation_feedback", {"project": "/p"},
        "Open the requested project first."),
    "memory_messages": (
        ("/p", 0), "memory_messages", {"project": "/p", "offset": 0},
        "Open the requested project first."),
    "memory_status": (
        ("/p",), "memory_status", {"project": "/p"},
        "Open the requested project first."),
    "sync_memory_index": (
        ("/p",), "memory_sync_failed", {"project": "/p"},
        "Open the requested project first."),
}


class TestWithoutProject(unittest.TestCase):

    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.events: list[dict] = []
        self.engine = ChatEngine(self.root, self.events.append)
        self.addCleanup(self.engine.close)

    def test_error_says_what_was_not_done(self) -> None:
        for name, (arguments, message) in _ERRORS.items():
            with self.subTest(command=name):
                self.events.clear()
                getattr(self.engine, name)(*arguments)
                self.assertEqual(self.events, [{
                    "event": "error", "message": message,
                    "trace_path": None}])
        self.assertEqual(list(self.root.iterdir()), [])

    def test_answer_repeats_the_request(self) -> None:
        for name, (arguments, event, same, message) in _ANSWERS.items():
            with self.subTest(command=name):
                self.events.clear()
                getattr(self.engine, name)(*arguments)
                self.assertEqual(len(self.events), 1, self.events)
                answer = self.events[0]
                self.assertEqual(answer["event"], event)
                self.assertEqual({key: answer[key] for key in same}, same)
                self.assertEqual(
                    answer.get("error", answer.get("message")), message)
        self.assertEqual(list(self.root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
