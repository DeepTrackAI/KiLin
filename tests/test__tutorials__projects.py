"""Run the tutorials on project types and memory, and check what they show.

Every code cell runs in a small checkout, without models. The tests also check
facts that the text of a tutorial states.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import json
import re
from tempfile import TemporaryDirectory
import unittest

import kilin
from kilin.about_chat import about_chat
from kilin.answering import _recognized_by_intent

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
        names = run_tutorial(170, self.root).names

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


if __name__ == "__main__":
    unittest.main()
