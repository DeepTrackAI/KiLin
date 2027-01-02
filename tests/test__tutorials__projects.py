"""Run the tutorials on project types and memory, and check what they show.

Every code cell runs in a small checkout, without models. The tests also check
facts that the text of a tutorial states.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest

import kilin
from kilin.about_chat import about_chat
from kilin.answering import _recognized_by_intent
from kilin.conversation_format import validate_conversation_payload

from tests._tutorial_support import (
    ROOT, notebook_cells, run_tutorial, tutorial_root, writing_llm,
)


class TestProjectTypeTutorial(unittest.TestCase):
    def setUp(self) -> None:
        """Make a small checkout without any file."""

        self.root = tutorial_root(self.enterContext(TemporaryDirectory()))

    def test_routing_with_the_stand_in_router(self) -> None:
        run = run_tutorial(170, self.root)

        self.assertIn(
            "Intent:     document_reading\nStandalone: True\n", run.output,
        )
        self.assertIn("Intent:   small_talk\nShortcut: (hi|", run.output)
        # The greeting did not reach the router, which prints its messages.
        self.assertEqual(run.output.count("--- system ---\n"), 1)
        self.assertEqual(run.output.count("\nNew question: "), 1)

    def test_the_source_organization_is_accepted(self) -> None:
        run = run_tutorial(170, self.root)

        names = run.names
        # Roles and links come last, behind the routing and the new type.
        types, organization = run.output.split("Default role: unassigned\n")
        self.assertIn("Install the JSON through Settings", types)
        self.assertEqual(
            re.findall(r"(?m)^(\S+) --(\w+)--> (\S+)$", organization),
            [
                ("refs.bib", "bibliography_for", "study_a.tex"),
                ("refs.bib", "bibliography_for", "study_b.tex"),
                ("supplement.md", "supplement_to", "study_a.tex"),
                ("supplement.md", "supplement_to", "study_b.tex"),
            ],
        )
        project = names["review"]
        inspection = kilin.inspect_source_manifest(project)
        manifest = inspection.snapshot.manifest
        self.assertFalse(inspection.pending_roles)
        self.assertEqual(manifest.revision, 2)
        self.assertEqual(len(inspection.active_relations), 3)
        self.assertEqual(len(manifest.suppressed_automatic), 1)
        for name, content in names["texts"].items():
            for folder in (project.source, names["originals"]):
                with self.subTest(source=name, folder=folder.name):
                    self.assertEqual(
                        (folder / name).read_bytes(), content.encode("utf-8"),
                    )

    def test_the_example_type_searches_attached_files(self) -> None:
        meeting_notes = run_tutorial(170, self.root).names[
            "custom_project_type"
        ]

        for name in ("question_answering", "decision_log"):
            self.assertEqual(
                meeting_notes.intents[name].related_evidence,
                ("attached_to",),
            )
        # Without the cue, the chat with KíLín would answer this question.
        question = "What did we decide about hiring a designer?"
        self.assertIsNotNone(about_chat(question))
        self.assertTrue(_recognized_by_intent(meeting_notes, question))

    def test_routing_with_a_router_model(self) -> None:
        intents = {
            "When is": "question_answering",
            "What did we decide": "question_answering",
            "Go through": "meeting_reading",
        }

        def write(messages: list[dict[str, str]], seed: int | None) -> str:
            """Choose an intent; the second one is wrong."""

            question = messages[-1]["content"].split("New question: ")[1]
            for beginning, intent in intents.items():
                if question.startswith(beginning):
                    return json.dumps({"intent": intent, "standalone": True})
            return json.dumps({
                "intent": "conversation_followup", "standalone": False,
                "related_turns": [1],
            })

        run = run_tutorial(
            170, self.root, changes={"RUN_REAL_ROUTER": "True"},
            create_llm=writing_llm(write),
        )

        # The cue corrects the wrong choice for the question on a decision.
        self.assertEqual(len(re.findall(r"(?m)^OK  ", run.output)), 4)
        self.assertNotIn("CHECK", run.output)
        self.assertIn("Related turns: (1,)", run.output)

    def test_the_tables_name_fields_of_the_schema(self) -> None:
        schema = (ROOT / "docs/PROJECT_TYPE_SCHEMA.md").read_text(
            encoding="utf-8",
        )
        fields = [
            field
            for text in notebook_cells(170, "markdown").values()
            for field in re.findall(r"(?m)^\| `([\w.]+)` \|", text)
        ]
        self.assertGreater(len(fields), 30)
        for field in fields:
            name = field.removeprefix("retrieval.")
            with self.subTest(field=field):
                self.assertTrue(
                    f"`{name}`" in schema or f"`{name}." in schema,
                )


class TestConversationMemoryTutorial(unittest.TestCase):
    def setUp(self) -> None:
        """Make a small checkout without any file."""

        self.root = tutorial_root(self.enterContext(TemporaryDirectory()))

    def test_remembering_outline_and_questions(self) -> None:
        run = run_tutorial(180, self.root)

        wish = "From now on, give all forces in piconewtons."
        laser = "In this project, the trap uses the 1064 nm laser."
        self.assertIn(
            f"Forces in the gel:\n  {wish}\n  {laser}\n"
            f"Control experiments:\n  {laser}\n",
            run.output,
        )
        # Then the wish holds in the whole project, until it is removed.
        self.assertIn(
            f"\nControl experiments:\n  {laser}\n  {wish}\n", run.output,
        )
        self.assertEqual(run.names["listed"].given, (laser, wish))
        self.assertIn(f"After forget():\n  {laser}\n", run.output)
        for line in (
            "not remembered  The gel is prepared on Mondays.",
            "I'll remember this for this chat: “Remember that the gel is "
            "prepared on Mondays.”",
            "2 chats, 4 questions",
            "**What was said about “laser”**",
            "*These are quotes from this chat. The documents were not "
            "searched.*",
            "“neutrinos” did not come up in the chats of this project.",
            "Not about the chat: answered like any other question.",
        ):
            with self.subTest(line=line):
                self.assertIn(line, run.output)

    def test_likes_and_exclusions_change_the_search_not_the_chat(self) -> None:
        run = run_tutorial(180, self.root)

        shown = [
            run.output.split(f"After {choice}:\n")[1].split("After ")[0]
            for choice in ("Like", "Dislike", "Exclude")
        ]
        answer = "Measure how much the laser heats the gel."
        self.assertIn("Memory M2 | assistant", shown[0])
        self.assertIn(answer, shown[0])
        self.assertNotIn("assistant", shown[1])
        self.assertNotIn(answer, shown[1])
        self.assertIn("Nothing found.", shown[2])
        self.assertEqual(len(run.names["record"].origins), 2)

        # The chat is still the one that was saved first.
        path = run.names["store"].state_path(run.names["force_chat"])
        state = validate_conversation_payload(
            json.loads(path.read_text(encoding="utf-8"))
        )
        self.assertEqual(
            [
                (turn["conversation_turn_uuid"], turn["question"],
                 turn["answer"])
                for turn in state["turns"]
            ],
            [
                (turn.conversation_turn_uuid, turn.question, turn.answer)
                for turn in run.names["force_turns"]
            ],
        )

    def test_each_run_has_a_project_of_its_own(self) -> None:
        for number in ("", "_2", "_3"):
            run = run_tutorial(180, self.root)
            self.assertEqual(
                run.names["project"].root.name,
                f"tutorial_180_conversation_memory{number}",
            )

    def test_the_checkout_can_be_reached_through_a_link(self) -> None:
        """Run it in a path like ``/var`` on macOS, which is a link."""

        alias = self.root.parent / "alias"
        try:
            alias.symlink_to(self.root, target_is_directory=True)
        except (OSError, NotImplementedError) as error:
            self.skipTest(f"Directory symlinks unavailable: {error}")

        run = run_tutorial(180, alias)

        self.assertEqual(
            Path(run.names["project"].root).resolve().parent,
            self.root / "sandbox",
        )


if __name__ == "__main__":
    unittest.main()
