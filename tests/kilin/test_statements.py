"""Test the note for what the user only tells."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from dataclasses import replace
import unittest

import kilin
from kilin._instructions import CONDITIONAL_PROMPTS, InstructionContext
from kilin.project_type import RETRIEVAL_MODE_NONE, RETRIEVAL_MODE_SEARCH
from kilin.statements import STATEMENT, intent_of, note_prompt

TOLD = "The ferry leaves at 7:10 now, not at 7:40."


class TestStatementIntent(unittest.TestCase):

    def test_every_project_type_has_it(self) -> None:
        for type_id, mode in (
            ("code", RETRIEVAL_MODE_SEARCH),
            ("creative_brainstorming", RETRIEVAL_MODE_NONE),
            ("grounded_brainstorming", RETRIEVAL_MODE_SEARCH),
            ("literature", RETRIEVAL_MODE_SEARCH),
            ("reviewing", RETRIEVAL_MODE_SEARCH),
            ("writing", RETRIEVAL_MODE_SEARCH),
        ):
            with self.subTest(type_id=type_id):
                project = kilin.project_type(type_id)
                self.assertNotIn("statement", project.intents)
                self.assertEqual(
                    intent_of(project, "statement"),
                    replace(STATEMENT, retrieval_mode=mode))
                self.assertFalse(STATEMENT.memory_read)
                default = project.default_intent
                self.assertIs(
                    intent_of(project, default), project.intents[default])
                for unknown in ("no_such_intent", "", None, 1):
                    self.assertIsNone(intent_of(project, unknown))

    def test_search_if_the_default_intent_uses_documents(self) -> None:
        """Search also if it reads a whole one, or leaves it to a tool."""

        project = kilin.project_type("literature")
        for name, change in (
            ("question_answering", {"retrieval_mode": "document"}),
            ("fact_finding", {}),
        ):
            with self.subTest(name=name):
                default = replace(project.intents[name], **change)
                changed = replace(
                    project, default_intent=name,
                    intents={**project.intents, name: default})
                self.assertIs(intent_of(changed, "statement"), STATEMENT)

    def test_own_intent_of_a_project_type_counts(self) -> None:
        project = kilin.project_type("literature")
        own = replace(project.intents["question_answering"],
                      intent_id="statement")
        project = replace(
            project, intents={**project.intents, "statement": own})
        self.assertIs(intent_of(project, "statement"), own)

    def test_instructions_ask_for_no_evidence(self) -> None:
        """Nothing makes the model write that a document does not say it."""

        project = kilin.project_type("literature")
        context = InstructionContext(
            project.system_prompt, STATEMENT.system_prompt,
            tuple(dict((*project.conditional_prompts,
                        *STATEMENT.conditional_prompts)).items()),
            tuple(dict((*project.conditional_answer_guidance,
                        *STATEMENT.conditional_answer_guidance)).items()))
        for sources, rules in ((0, 0), (1, 1), (2, 1)):
            with self.subTest(sources=sources):
                facts = {"source_count": sources, "incomplete_coverage": True}
                text = context.compose(**facts)
                self.assertTrue(text.startswith(project.system_prompt))
                self.assertIn("is no question: it tells you something", text)
                for usual in CONDITIONAL_PROMPTS.values():
                    self.assertNotIn(usual, text)
                self.assertEqual(
                    text.count("put the number of its passage"), rules)
                self.assertEqual(context.active_guidance(**facts), ())


class TestNotePrompt(unittest.TestCase):

    def test_sections_in_their_order(self) -> None:
        prompt = note_prompt(TOLD, ["[1] First", "[2] Second"], ["Earlier"])
        places = [prompt.index(text) for text in (
            TOLD, "[1] First", "[2] Second", "Earlier", "Take note of",
            "Begin with what holds now", "Name a passage above only if",
            "Ask something only if",
            "If the message asks for something after all")]
        self.assertEqual(places, sorted(places))
        self.assertTrue(prompt.startswith(f"Message of the user:\n{TOLD}\n"))
        self.assertTrue(prompt.endswith(f"\n{TOLD}"))
        self.assertEqual(prompt.count(TOLD), 2)

    def test_reply_names_the_question(self) -> None:
        prompt = note_prompt("Yes.", (), ["Earlier"],
                             asked="Should the timetable change?")
        self.assertTrue(prompt.startswith(
            "Earlier\n\nYou asked the user:\nShould the timetable change?\n\n"
            "Reply of the user:\nYes.\n\nConfirm in one short sentence"))
        # Another question would never end.
        self.assertIn("Ask nothing more.", prompt)
        self.assertNotIn("Ask something only if", prompt)

    def test_no_rule_about_passages_without_any(self) -> None:
        prompt = note_prompt(TOLD)
        self.assertNotIn("passage above", prompt)
        self.assertNotIn("Passages from", prompt)
        self.assertIn("Ask something only if", prompt)


if __name__ == "__main__":
    unittest.main()
