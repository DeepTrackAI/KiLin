"""Run the tutorials that chat with a project, with replies written here.

Projects, indexes, retrieval, saved chats and traces are those of KíLín.
Tutorial 160 has a test of its own in ``test__trace_tutorial.py``.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from hashlib import sha256
import json
from tempfile import TemporaryDirectory
import unittest

import kilin
from kilin.conversation_memory.remembered import RememberedStore
from kilin.conversations import ConversationStore

from tests._tutorial_support import (
    TUTORIALS, run_tutorial, tutorial_root, writing_llm,
)


RETRIEVAL = "kilin/retrievals/strategies"
PILOT = "tutorials/data/200_research_pilot"


def _write(messages: list[dict[str, str]], seed: int | None) -> str:
    """Choose an intent, or answer with a value that depends on the seed.

    Parameters
    ----------
    messages: list[dict[str, str]]
        Messages of the prompt.
    seed: int | None
        Seed of a reply that is drawn at random.

    Returns
    -------
    str
        Reply of the router or of the chat model.

    """

    question = messages[-1]["content"]
    if "You route questions" in messages[0]["content"]:
        goes_on = "New question: Can you explain that" in question
        return json.dumps({
            "intent": "code_explanation" if "semantic" in question
            else "question_answering",
            "standalone": not goes_on,
            **({"related_turns": [1]} if goes_on else {}),
        })
    if seed is None:
        return "It compares numbers."
    digest = sha256(f"{seed} {json.dumps(messages)}".encode()).hexdigest()
    return f"It compares two rows of numbers [1]. Version {digest[:12]}."


class TestChatTutorials(unittest.TestCase):
    def test_versions_of_an_answer_and_the_outline(self) -> None:
        root = tutorial_root(
            self.enterContext(TemporaryDirectory()), RETRIEVAL,
        )

        run = run_tutorial(150, root, create_llm=writing_llm(_write))

        names = run.names
        self.assertLess(len(run.output), 20_000)
        for model in (
            kilin.DEFAULT_CHAT_MODEL_TORCH, kilin.DEFAULT_ROUTER_MODEL_TORCH,
            kilin.DEFAULT_EMBEDDING_MODEL_TORCH,
        ):
            self.assertIn(f": {model} (", run.output)
        self.assertNotEqual(names["other_answer"], names["next_answer"])
        self.assertEqual(names["same_answer"], names["next_answer"])
        turns = names["session"].turns
        replaced = [
            turn.parameters.get("replaces_turn_uuid") for turn in turns
        ]
        self.assertEqual(
            [bool(turn) for turn in replaced], [False, False, True, True],
        )
        outline = names["session"].outline()
        self.assertEqual(
            [[entry.number for entry in topic.entries]
             for topic in outline.topics],
            [[1, 4]],
        )
        self.assertIn(outline.markdown(), run.output)
        self.assertIn(
            "retrieval_query: Can you explain that in more detail? "
            + names["QUESTION"], run.output,
        )

    def test_a_saved_chat_goes_on(self) -> None:
        root = tutorial_root(
            self.enterContext(TemporaryDirectory()), RETRIEVAL,
        )
        first = run_tutorial(150, root, create_llm=writing_llm(_write)).names
        project, chat = first["project"], first["conversation_path"]
        # The project knows the chat, as it knows those of the app.
        store = ConversationStore(project.root)
        self.assertEqual(
            store.ensure().conversation_id, first["session"].conversation_id,
        )
        self.assertEqual(len(store.conversations()), 1)
        self.assertEqual(kilin.outline_project(project.root).questions, 2)
        wish = "From now on, answer in one sentence."

        run = run_tutorial(
            150, root,
            changes={
                "RESUME_WORKSPACE": repr(str(project.root)),
                "RESUME_CONVERSATION": repr(str(chat)),
                "ENABLE_TRACE": "False",
                "START_NEW_CONVERSATION": "True",
                "NEXT_QUESTION": repr(
                    f"{wish} Can you explain that in more detail?"
                ),
            },
            create_llm=writing_llm(_write),
        )

        self.assertEqual(
            [entry.text for entry in
             RememberedStore(project.root).load().entries], [wish],
        )
        self.assertIn(
            "Opened the selected conversation.\nRestored turns: 4\n",
            run.output,
        )
        self.assertIn("Index status: reused", run.output)
        self.assertEqual(run.names["project"].root, project.root)
        self.assertIn("Turn 8: seed ", run.output)
        # The chat is saved without a trace too, and then moved aside.
        self.assertIn("Active turns: 0", run.output)
        self.assertEqual(
            run.names["archived_path"].parent, chat.parent,
        )
        saved = json.loads(
            run.names["archived_path"].read_text(encoding="utf-8")
        )
        self.assertIn(run.names["other_answer"], json.dumps(saved))

    def test_the_capstone_without_a_model(self) -> None:
        root = tutorial_root(self.enterContext(TemporaryDirectory()), PILOT)

        run = run_tutorial(200, root)

        self.assertIn("Capstone model-free checks: PASS", run.output)
        self.assertFalse(run.names["retrieval_file"].exists())

    def test_the_capstone_with_a_model(self) -> None:
        root = tutorial_root(self.enterContext(TemporaryDirectory()), PILOT)

        run = run_tutorial(
            200, root, changes={"RUN_REAL_MODEL": "True"},
            create_llm=writing_llm(_write),
        )

        names = run.names
        self.assertIn("[1]", names["answer"])
        self.assertLessEqual(
            {"automated_tracking.md", "manual_tracking.md"},
            {item.path.as_posix() for item in names["real_evidence"]},
        )
        self.assertTrue(names["retrieval_file"].is_file())
        self.assertTrue(names["trace_file"].is_file())
        self.assertIn("Capstone model-free checks: PASS", run.output)

    def test_the_notes_of_the_capstone_say_that_they_are_invented(
        self,
    ) -> None:
        notes = sorted((TUTORIALS / "data/200_research_pilot").iterdir())
        self.assertEqual(len(notes), 4)
        for note in notes:
            with self.subTest(note=note.name):
                self.assertIn(
                    "Fictional teaching dataset",
                    note.read_text(encoding="utf-8"),
                )


if __name__ == "__main__":
    unittest.main()
