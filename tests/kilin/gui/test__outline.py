"""Verify the data that the page gets about outlines and overviews.

These are covered by the tests of the core. Real saved turns and project
folders tell here that the events have everything the page draws, that a chat
can be shown without its outline, and that the window reads the chats of a
project without the engine.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import importlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from kilin.conversation_format import new_conversation_session
from kilin.conversation_memory.remembered import RememberedStore
from kilin.gui import _outline
from kilin.gui._outline import overview_data, saved_outline
from kilin.project import initialize_project
from kilin.project_overview import outline_project
from tests.kilin._conversation_support import (
    conversation_metadata, resumable_state, saved_turn,
)


def _turn(number: int, question: str, answer: str, **parameters):
    """Build one saved turn whose identity shows its number."""

    return saved_turn(
        question, answer, turn_uuid=f"{number:012x}40008000000000000000",
        parameters={"intent": "question_answering",
                    "intent_history_policy": "relevant",
                    "intent_retrieval_mode": "search", **parameters})


class _ProjectFixture(unittest.TestCase):
    """A project folder and three saved turns."""

    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = initialize_project(
            Path(temporary.name).resolve() / "project", "literature").root
        self.turns = [
            _turn(1, "Which laser?", "The 532 nm laser is used [1]."),
            _turn(2, "How many samples?", "There are twelve samples."),
            _turn(3, "At which temperature?",
                  "The documents do not state the temperature.",
                  related_turn_ids=[1]),
        ]

    def _save(self, name, turns, day=1):
        """Write the file of one chat; its identity is its name."""
        moment = f"2026-12-{day:02d}T10:00:00Z"
        state = {**conversation_metadata(
            f"conversation_{name}", name, created_at_utc=moment,
            updated_at_utc=moment), **resumable_state(turns)}
        folder = self.root / "logs" / "traces"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"conversation_{name}.json").write_text(json.dumps({
            "sessions": {"05_conversations": new_conversation_session(state)}
        }), encoding="utf-8")


class TestSavedOutline(_ProjectFixture):

    def test_data_of_the_event(self) -> None:
        data = json.loads(json.dumps(saved_outline(self.root, self.turns)))
        self.assertEqual(set(data), {
            "topics", "not_found", "questions", "markdown", "remembered",
            "forgotten", "revision"})
        self.assertEqual(data["questions"], 3)
        self.assertEqual(
            [[(entry["number"], entry["question"], entry["status"])
              for entry in topic] for topic in data["topics"]],
            [[(1, "Which laser?", "answered"),
              (3, "At which temperature?", "not_found")],
             [(2, "How many samples?", "answered")]])
        first, missing = data["topics"][0]
        self.assertEqual(
            first["turn_uuid"], self.turns[0]["conversation_turn_uuid"])
        self.assertIn("532 nm", first["outcome"])
        self.assertEqual(missing["outcome"], "Not found in the documents")
        self.assertEqual(data["not_found"], [missing])
        self.assertTrue(data["markdown"].startswith("- **Which laser?**"))
        self.assertEqual((data["remembered"], data["forgotten"]), ([], []))

    def test_what_is_remembered_in_the_chat(self) -> None:
        self._save("Laser", self.turns)
        store, uuid = RememberedStore(self.root), self.turns[1][
            "conversation_turn_uuid"]
        store.remember("conversation_Laser", uuid, "user",
                       [("Use metres.", False), ("Two lasers.", True)])
        data = saved_outline(self.root, self.turns)
        self.assertEqual(data["remembered"], [{
            "turn_uuid": uuid, "role": "user", "number": number, "text": text,
            "project": project, "question": 2, "conversation_id": "",
            "name": "",
        } for number, text, project in (
            (1, "Use metres.", False), (2, "Two lasers.", True))])
        self.assertEqual(data["revision"], store.load().revision)
        self.assertTrue(data["markdown"].startswith(
            "**Always remembered**\n\n- Use metres.\n"
            "- Two lasers. *(whole project)*\n\n**Topics**\n\n"
            "- **Which laser?**"))
        # In another chat only what holds in the whole project.
        other = saved_outline(self.root, self.turns[:1])
        self.assertEqual([(entry["text"], entry["question"])
                          for entry in other["remembered"]],
                         [("Two lasers.", 0)])

    def test_chat_can_be_shown_without_its_outline(self) -> None:
        self.assertIsNone(saved_outline(self.root, None))
        self.assertIsNone(saved_outline(self.root / "other", self.turns))
        (self.root / "memory" / "feedback.json").write_text(
            "{", encoding="utf-8")
        self.assertIsNone(saved_outline(self.root, self.turns))
        with patch.object(_outline, "outline_conversation",
                          side_effect=KeyError("question")):
            self.assertIsNone(saved_outline(self.root, [{}]))


def _window_module():
    """Import the window, or skip the tests where Qt is not installed."""

    try:
        return importlib.import_module("kilin.gui.window")
    except ModuleNotFoundError as error:
        if error.name and error.name.startswith("PySide6"):
            raise unittest.SkipTest("PySide6 is not installed") from error
        raise


class TestViewedConversation(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        cls.window = _window_module()

    def _view(self, root, turns, outline):
        bridge = self.window.ChatBridge()
        bridge.project_root = root
        events = []
        bridge.event.connect(lambda raw: events.append(json.loads(raw)))
        with patch.object(self.window, "saved_conversation_turns",
                          return_value=turns), \
                patch.object(self.window, "saved_outline",
                             return_value=outline) as made:
            bridge.viewConversation("other")
        self.assertEqual([event["event"] for event in events],
                         ["conversation_viewed"])
        return events[0], made

    def test_outline_comes_with_the_turns(self) -> None:
        root, turns = Path("/project"), [_turn(1, "Question", "Answer")]
        event, made = self._view(root, turns, {"questions": 1})
        self.assertEqual((event["turns"], event["outline"]),
                         (turns, {"questions": 1}))
        made.assert_called_once_with(root, turns)

    def test_without_a_project(self) -> None:
        event, made = self._view(None, None, {"questions": 1})
        self.assertEqual((event["turns"], event["outline"]), (None, None))
        made.assert_not_called()

    def test_request_goes_to_the_engine(self) -> None:
        bridge, commands = self.window.ChatBridge(), []
        bridge.commandRequested.connect(commands.append)
        request = {"project": "/project", "conversation_id": "chat",
                   "request_id": 4}
        bridge.requestOutline(json.dumps(request))
        self.assertEqual(commands, [{"action": "outline",
                                     "request": request}])


class TestOverview(_ProjectFixture):

    def setUp(self) -> None:
        super().setUp()
        self._save("Laser", self.turns)
        self._save("Branch", [*self.turns, _turn(4, "Which camera?", "One.")],
                   day=2)
        self._save("Test", [_turn(5, "Is this a test?", "Yes.")], day=3)
        RememberedStore(self.root).keep_out("conversation_Test")

    def test_data_of_the_event(self) -> None:
        overview = outline_project(self.root)
        data = json.loads(json.dumps(overview_data(overview)))
        self.assertEqual(set(data), {
            "name", "chats", "not_found", "kept_out", "questions",
            "revision", "markdown", "remembered"})
        self.assertEqual((data["name"], data["questions"]), ("project", 4))
        branch, laser = data["chats"]
        self.assertEqual(set(branch), {
            "conversation_id", "name", "last_question", "continues",
            "topics", "questions", "remembered"})
        self.assertEqual(branch["continues"], {
            "conversation_id": "conversation_Laser", "name": "Laser",
            "number": 3})
        self.assertEqual([[entry["number"] for entry in topic]
                          for topic in branch["topics"]], [[4]])
        self.assertIsNone(laser["continues"])
        # The questions have the same data as in the outline of the chat.
        outline = saved_outline(self.root, self.turns)
        self.assertEqual(laser["topics"], outline["topics"])
        self.assertEqual(data["not_found"], [{
            **outline["not_found"][0], "conversation_id":
            "conversation_Laser", "name": "Laser"}])
        self.assertEqual(data["kept_out"], [{
            "conversation_id": "conversation_Test", "name": "Test"}])
        self.assertEqual(data["revision"],
                         RememberedStore(self.root).load().revision)
        self.assertEqual(data["markdown"], overview.markdown())

    def test_window_reads_it_on_a_worker(self) -> None:
        window = _window_module()
        bridge, events = window.ChatBridge(), []
        bridge.event.connect(lambda raw: events.append(json.loads(raw)))
        bridge.project_root = self.root
        bridge._overview_pool = Mock()
        request = {"project": str(self.root), "request_id": 1,
                   "order": ["conversation_Laser", "conversation_Branch"]}
        bridge.requestOverview(json.dumps(request))
        first = bridge._overview_pool.start.call_args.args[0]
        bridge.requestOverview(json.dumps({**request, "request_id": 2}))
        second = bridge._overview_pool.start.call_args.args[0]
        self.assertEqual(bridge._overview_pool.clear.call_count, 2)
        self.assertEqual(events, [])
        for job in (first, second):
            job._complete = bridge._deliver_overview
            job.run()
        # Only the latest request is answered.
        self.assertEqual([(event["event"], event["request_id"],
                           event["project"]) for event in events],
                         [("project_overview", 2, str(self.root))])
        self.assertEqual([chat["name"] for chat in events[0]["chats"]],
                         ["Laser", "Branch"])

    def test_overview_that_cannot_be_made(self) -> None:
        window = _window_module()
        bridge, events = window.ChatBridge(), []
        bridge.event.connect(lambda raw: events.append(json.loads(raw)))
        request = {"project": str(self.root), "request_id": 1}
        bridge.requestOverview(json.dumps(request))
        self.assertEqual(events.pop(), {
            "event": "project_overview", **request,
            "error": "The project is not open."})
        RememberedStore(self.root).path.write_text("{", encoding="utf-8")
        bridge.project_root = self.root
        bridge._overview_pool = Mock()
        bridge.requestOverview(json.dumps(request))
        job = bridge._overview_pool.start.call_args.args[0]
        job._complete = bridge._deliver_overview
        job.run()
        self.assertIn("are invalid", events[0]["error"])
        self.assertNotIn("chats", events[0])

    def test_change_goes_to_the_engine(self) -> None:
        bridge, commands = _window_module().ChatBridge(), []
        bridge.commandRequested.connect(commands.append)
        request = {"project": "/project", "operation": "keep_out"}
        bridge.changeRemembered(json.dumps(request))
        self.assertEqual(commands, [{"action": "change_remembered",
                                     "request": request}])


if __name__ == "__main__":
    unittest.main()
