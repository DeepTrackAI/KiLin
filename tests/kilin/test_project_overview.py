"""Give an overview of the saved chats of a project without a model.

Real conversation files tell which chat lists a question that several of them
share, in which order the chats come, and what the user's marks change. How
the questions of one chat are grouped is covered by the outline's own tests.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kilin.conversation_format import new_conversation_session
from kilin.conversation_memory.feedback import FeedbackStore
from kilin.conversation_memory.remembered import RememberedStore
from kilin.project import initialize_project
from kilin.project_overview import (
    Continuation, ProjectOverview, outline_project,
)
from kilin.regeneration import REPLACES_FIELD
from tests.kilin._conversation_support import (
    conversation_metadata, resumable_state, saved_turn,
)


def _uuid(number):
    """Return a valid turn identity that shows its number."""
    return f"{number:012x}40008000000000000000"


def _turn(number, question, answer="An answer.", **parameters):
    """Build one saved turn. Its number in the project is its identity."""
    return saved_turn(
        question, answer, turn_uuid=_uuid(number),
        timestamp=f"2026-12-{number:02d}T12:00:00+00:00", parameters={
            "intent": "question_answering", "intent_history_policy":
            "relevant", "intent_retrieval_mode": "search", **parameters})


class TestProjectOverview(unittest.TestCase):

    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = initialize_project(
            Path(temporary.name).resolve() / "study", "literature").root
        self.traces = self.root / "logs" / "traces"
        self.traces.mkdir(parents=True, exist_ok=True)
        self.turns = [
            _turn(1, "Which lasers are there?", "488 nm and 532 nm."),
            _turn(2, "Which one fits the dye?", "The 532 nm laser.",
                  related_turn_ids=[1]),
            _turn(3, "At which temperature?",
                  "The documents do not state the temperature."),
        ]

    def _save(self, name, turns, *, created=1, updated=1, **metadata):
        """Write the file of one chat; its identity is its name."""
        state = {
            **conversation_metadata(
                f"conversation_{name}", name,
                created_at_utc=f"2026-12-01T{created:02d}:00:00Z",
                updated_at_utc=f"2026-12-02T{updated:02d}:00:00Z",
                **metadata),
            **resumable_state(turns)}
        (self.traces / f"conversation_{name}.json").write_text(json.dumps({
            "sessions": {"05_conversations": new_conversation_session(state)}
        }), encoding="utf-8")

    def _seen(self, **options):
        """Return each chat with the numbers of its topics."""
        overview = outline_project(self.root, **options)
        return {chat.name: [[entry.number for entry in topic.entries]
                            for topic in chat.outline.topics]
                for chat in overview.chats}

    def test_chats_with_their_topics(self) -> None:
        self._save("Laser", self.turns)
        self._save("Titles", [_turn(4, "Suggest a title.", "A title.")],
                   updated=2)
        self._save("Empty", [], updated=3)
        overview = outline_project(self.root)
        self.assertEqual(overview.name, "study")
        self.assertEqual([chat.name for chat in overview.chats],
                         ["Titles", "Laser"])
        self.assertEqual(self._seen(), {"Titles": [[1]],
                                        "Laser": [[1, 2], [3]]})
        self.assertEqual(overview.questions, 4)
        laser = overview.chats[1]
        self.assertEqual((laser.conversation_id, laser.last_question,
                          laser.continues),
                         ("conversation_Laser", "2026-12-03T12:00:00+00:00",
                          None))
        self.assertEqual(
            [(chat.name, entry.number)
             for chat, entry in overview.not_found()], [("Laser", 3)])
        self.assertEqual(overview.kept_out, ())

    def test_wanted_order(self) -> None:
        for number, name in enumerate("ABCD", 1):
            self._save(name, [_turn(number, name + "?")], updated=number)
        order = ["conversation_C", "conversation_gone", "conversation_A"]
        self.assertEqual(list(self._seen(order=order)), ["C", "A", "D", "B"])
        RememberedStore(self.root).keep_out("conversation_A")
        RememberedStore(self.root).keep_out("conversation_D")
        overview = outline_project(self.root, order=order)
        self.assertEqual([chat.name for chat in overview.kept_out],
                         ["A", "D"])

    def test_branch_lists_its_own_questions(self) -> None:
        self._save("Laser", self.turns)
        self._save("Branch", self.turns[:2] + [
            _turn(5, "And for the other dye?", related_turn_ids=[2]),
            _turn(6, "How many samples?")], created=2)
        self._save("Again", self.turns[:2] + [
            _turn(5, "And for the other dye?", related_turn_ids=[2]),
            _turn(7, "Which camera is used?")], created=3)
        self.assertEqual(self._seen(), {
            "Laser": [[1, 2], [3]], "Branch": [[3], [4]], "Again": [[4]]})
        places = {chat.name: chat.continues
                  for chat in outline_project(self.root).chats}
        self.assertEqual(places, {
            "Laser": None,
            "Branch": Continuation("conversation_Laser", "Laser", 2),
            "Again": Continuation("conversation_Branch", "Branch", 3)})
        # The first remaining question gives the topic its title.
        self.assertEqual(outline_project(self.root).questions, 6)

    def test_branch_without_the_original(self) -> None:
        """Its shared questions would otherwise be lost."""

        self._save("Branch", [
            *self.turns[:2], _turn(5, "Which camera is used?")], created=2)
        self.assertEqual(self._seen(), {"Branch": [[1, 2], [3]]})
        self._save("Laser", self.turns)
        self.assertEqual(self._seen()["Branch"], [[3]])
        RememberedStore(self.root).keep_out("conversation_Laser")
        self.assertEqual(self._seen(), {"Branch": [[1, 2], [3]]})
        overview = outline_project(self.root)
        self.assertIsNone(overview.chats[0].continues)
        self.assertEqual(
            [(chat.name, chat.outline.topics) for chat in overview.kept_out],
            [("Laser", ())])
        self.assertEqual(overview.revision,
                         RememberedStore(self.root).load().revision)

    def test_branch_from_an_earlier_answer(self) -> None:
        """The answer that was replaced in the original is used here."""

        again = _turn(8, "At which temperature?", "At 21 degrees.",
                      **{REPLACES_FIELD: _uuid(3)})
        self._save("Laser", [*self.turns, again])
        self._save("Branch", [*self.turns, _turn(9, "Which camera is used?")],
                   created=2)
        self.assertEqual(self._seen(), {
            "Laser": [[1, 2], [4]], "Branch": [[3], [4]]})
        branch = next(chat for chat in outline_project(self.root).chats
                      if chat.name == "Branch")
        self.assertEqual(branch.continues.number, 2)

    def test_marks_count_in_every_chat(self) -> None:
        self._save("Laser", self.turns)
        self._save("Branch", [
            *self.turns, _turn(5, "Which camera is used?")], created=2)
        FeedbackStore(self.root).update(
            "conversation_Laser", _uuid(3), "assistant",
            saved=False, reaction="disliked")
        self.assertEqual(self._seen(),
                         {"Laser": [[1, 2]], "Branch": [[4]]})
        branch = next(chat for chat in outline_project(self.root).chats
                      if chat.name == "Branch")
        self.assertEqual(branch.continues.number, 2)

    def test_damaged_files(self) -> None:
        self._save("Laser", self.turns)
        (self.traces / "conversation_bad.json").write_text("{", "utf-8")
        self.assertEqual(list(self._seen()), ["Laser"])
        remembered = self.root / "memory" / "remembered.json"
        remembered.parent.mkdir(exist_ok=True)
        remembered.write_text("{", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "are invalid"):
            outline_project(self.root)

    def test_nothing_is_written(self) -> None:
        self._save("Laser", self.turns)
        before = {path: path.stat().st_mtime_ns
                  for path in self.root.rglob("*")}
        outline_project(self.root)
        self.assertEqual({path: path.stat().st_mtime_ns
                          for path in self.root.rglob("*")}, before)

    def test_text_to_copy(self) -> None:
        self._save("Laser", self.turns, updated=2)
        self._save("Branch", [
            *self.turns, _turn(5, "Which camera?", "An sCMOS.")], created=2)
        with patch("kilin.project_overview._local_day",
                   side_effect=lambda saved: saved[:10]):
            text = outline_project(self.root).markdown()
        self.assertEqual(text, "\n".join((
            "# study", "", "2 chats, 4 questions", "",
            "## Laser (2026-12-03)", "",
            "- **Which lasers are there?** \u2192 488 nm and 532 nm.",
            "  - Which one fits the dye? \u2192 The 532 nm laser.",
            "- **At which temperature?** \u2192 Not found in the documents",
            "", "## Branch (2026-12-05)", "",
            "Continues *Laser* after question 3.", "",
            "- **Which camera?** \u2192 An sCMOS.", "",
            "## Not found in the documents", "",
            "- At which temperature? (*Laser*)")))
        self.assertEqual(ProjectOverview("study").markdown(),
                         "# study\n\n0 chats, 0 questions")

    def test_day_of_a_time_that_cannot_be_read(self) -> None:
        turn = {**self.turns[0], "timestamp": "yesterday"}
        self._save("Laser", [turn])
        self.assertIn("## Laser\n", outline_project(self.root).markdown())

    def _remember(self):
        """Save two chats that share turns, with entries of three kinds."""
        self._save("Laser", self.turns)
        self._save("Branch", [*self.turns, _turn(4, "Which camera?")],
                   created=2, updated=2)
        store = RememberedStore(self.root)
        store.remember("conversation_Laser", _uuid(1), "user", [
            ("Use metres.", True), ("Two lasers.", False)])
        store.remember("conversation_Branch", _uuid(4), "user", [
            ("One camera.", False)])
        return store

    @staticmethod
    def _listed(items):
        return [(item.entry.text, item.name, item.number) for item in items]

    def test_each_entry_is_listed_once(self) -> None:
        store = self._remember()
        overview = outline_project(self.root)
        self.assertEqual(self._listed(overview.remembered),
                         [("Use metres.", "Laser", 1)])
        # The turn that both chats share belongs to the oldest one.
        self.assertEqual(
            {chat.name: self._listed(chat.outline.remembered)
             for chat in overview.chats},
            {"Laser": [("Two lasers.", "Laser", 1)],
             "Branch": [("One camera.", "Branch", 4)]})
        self.assertEqual(overview.revision, store.load().revision)
        text = overview.markdown()
        self.assertIn("## Always remembered\n\n- Use metres.\n\n## Branch",
                      text)
        self.assertIn("**Always remembered**\n\n- One camera.\n\n"
                      "**Topics**\n\n- **Which camera?**", text)

    def test_what_is_remembered_in_chats_that_are_kept_out(self) -> None:
        """What holds in the whole project stays, also without its chat."""

        store = self._remember()
        store.keep_out("conversation_Laser")
        overview = outline_project(self.root)
        self.assertEqual(self._listed(overview.remembered),
                         [("Use metres.", "Branch", 1)])
        self.assertEqual(
            self._listed(overview.chats[0].outline.remembered),
            [("Two lasers.", "Branch", 1), ("One camera.", "Branch", 4)])
        store.keep_out("conversation_Branch")
        self.assertEqual(
            self._listed(outline_project(self.root).remembered),
            [("Use metres.", "", 0)])


if __name__ == "__main__":
    unittest.main()
