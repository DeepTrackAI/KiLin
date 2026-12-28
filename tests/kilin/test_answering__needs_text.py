"""Verify that requests without a text to work on use the default intent.

A project type names the texts that an intent works on (``needs_text``). The
core decides whether such a text is there: in the message, or in the active
conversation. It has to do so for any project type, without another model
call, and leave every other message to the router.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import replace
import json
import re
import unittest
from unittest.mock import patch

from kilin import answering
from kilin.project_type import project_type
from tests.kilin._answering_support import _turn


def _route(config, question, intent, turns=(), **options):
    """Route a question whose router always chooses the same intent."""
    reply = json.dumps({"intent": intent, "standalone": True})
    with patch.object(answering, "side_reply", return_value=reply) as router:
        decision = answering.route_question(
            object(), config, list(turns), question, **options)
    return decision, router


class TestWritingRequests(unittest.TestCase):
    """The packaged writing type searches the documents without a text."""

    def setUp(self) -> None:
        self.config = project_type("writing")
        self.titles = _turn(
            "Suggest three titles for the paper.",
            "1. Slow beads\n2. Crowded solutions\n3. Beyond viscosity", (),
            intent="grounded_writing")
        self.introduction = _turn(
            "Draft the introduction.", "Crowding slows down small beads.",
            (), intent="grounded_writing")
        self.fact = _turn(
            "What was the signal-to-noise ratio?", "It was 3.4 [1].",
            intent="verification")
        self.pasted = _turn(
            "Check these claims: The paragraph says that beads are slow.",
            "They are supported [1].", intent="verification")

    def _check(self, expected, cases):
        for turns, question in cases:
            with self.subTest(question=question, turns=len(turns)):
                decision, router = _route(
                    self.config, question, "writing", turns)
                self.assertEqual(decision.intent, expected)
                self.assertEqual(router.call_count, 1)

    def test_no_text_anywhere(self) -> None:
        self._check("grounded_writing", (
            ([], "Suggest three titles for the paper."),
            ([], "Draft two sentences for the methods section about the "
                 "illumination."),
            # The cues of the writing intent choose it for these two.
            ([], "Draft the introduction."), ([], "Improve the abstract."),
            ([], "Please write the data availability statement."),
            ([], "Could you prepare a one-page summary for my supervisor?"),
            ([], "I'd like an abstract for the meeting, max. 200 words."),
            ([], "Hi, I need a paragraph about the camera."),
            ([], "What would be a good title?"),
            ([], "Draft a paragraph that explains why we chose them."),
            ([], "Come up with a name for the method."),
            ([], "Improve our abstract, it is too vague."),
            # The conversation has another text, or none.
            ([self.fact], "Shorten the abstract."),
            ([self.titles], "Draft the introduction."),
            ([self.introduction], "Suggest five keywords."),
        ))

    def test_text_in_the_message(self) -> None:
        self._check("writing", (
            ([], "Shorten this sentence: We used a laser because it was "
                 "there."),
            ([], "Suggest a title for this abstract.\nWe follow beads."),
            ([], "Write two sentences. We used a laser with 5 mW."),
            ([], 'Rewrite the sentence "The dye bleaches fast".'),
            ([], "Is there a better title than 'Slow beads'?"),
            ([], "Write a sentence that says that the dye is stable."),
            ([], "Write an abstract with the following points - beads, dye"),
            # Meant to be there, so the answer can ask for it.
            ([], "Rewrite this abstract for clarity."),
        ))

    def test_text_in_the_conversation(self) -> None:
        self._check("writing", (
            ([self.titles], "Make the second one shorter."),
            ([self.titles], "Suggest three more titles."),
            ([self.titles], "Suggest two alternatives to the first title."),
            ([self.introduction], "Shorten the introduction."),
            ([self.introduction, self.fact],
             "Add a sentence about the camera to the introduction."),
            ([self.introduction], "Rewrite the last sentence."),
            ([self.introduction], "Write it for children."),
            ([self.pasted], "Shorten the paragraph."),
            ([self.fact], "Write that as one sentence."),
        ))

    def test_statements_wishes_and_questions_stay(self) -> None:
        self._check("writing", (
            ([], "We use the 532 nm laser."),
            ([], "In all texts, put a space between a number and its unit."),
            ([], "Twelve samples were measured for the results section."),
            ([], "The title is too long."),
            ([], "Always write the methods in the past tense."),
            ([], "I have finished the introduction."),
            ([], "How long should an abstract be?"),
            ([], "Good morning, I am working on the introduction today."),
            ([], "We need to write the abstract until Friday."),
            # Other languages have no such words.
            ([], "Vi använder lasern med 532 nm."),
        ))

    def test_disliked_and_replaced_answers_hold_no_text(self) -> None:
        for excluded, expected in (
            (frozenset(), "writing"), (frozenset({1}), "grounded_writing"),
        ):
            with self.subTest(excluded=excluded):
                decision, _ = _route(
                    self.config, "Shorten the introduction.", "writing",
                    [self.introduction], excluded_turn_ids=excluded)
                self.assertEqual(decision.intent, expected)

    def test_other_choices_of_the_router_stay(self) -> None:
        for intent in ("research", "verification", "grounded_writing"):
            decision, _ = _route(
                self.config, "Describe the camera in the methods.", intent)
            self.assertEqual((decision.intent, decision.fallback),
                             (intent, None))

    def test_reason_is_recorded_and_the_prompt_is_unchanged(self) -> None:
        question = "Suggest three titles for the paper."
        decision, router = _route(self.config, question, "writing")
        self.assertEqual(decision.fallback, (
            "intent writing replaced by grounded_writing: the request has no "
            "text to work on"))
        self.assertTrue(decision.standalone)
        intents = {key: replace(intent, needs_text=()) for key, intent in
                   self.config.intents.items()}
        plain, other = _route(replace(self.config, intents=intents),
                              question, "writing")
        self.assertEqual((plain.intent, plain.fallback), ("writing", None))
        self.assertEqual(router.call_args.args[1:], other.call_args.args[1:])


class TestAnyProjectType(unittest.TestCase):
    """The rule knows neither the intents nor the texts of a project type."""

    def _with_text(self, config, intent, *patterns, **changes):
        """Give one intent of a project type texts to work on."""
        intents = dict(config.intents)
        intents[intent] = replace(intents[intent], needs_text=tuple(
            re.compile(pattern, re.I) for pattern in patterns))
        return replace(config, intents=intents, **changes)

    def test_invented_project_type(self) -> None:
        code = project_type("code")
        intents = {
            name: replace(code.intents[base], intent_id=name)
            for name, base in (("change_recipe", "code_generation"),
                               ("find_recipe", "code_explanation"))}
        config = self._with_text(
            replace(code, intents=intents, default_intent="find_recipe"),
            "change_recipe", r"\brecipes?\b", r"\bcook\b")
        soup = _turn("Give me the recipe for the soup.", "Boil carrots.",
                     intent="find_recipe")
        for turns, question, expected in (
            ([], "Make the soup recipe vegetarian.", "find_recipe"),
            ([], "Change the recipe: boil carrots and add butter.",
             "change_recipe"),
            ([soup], "Make the soup recipe vegetarian.", "change_recipe"),
            ([soup], "Make the bread recipe vegetarian.", "change_recipe"),
            ([soup], "Shorten the bread instructions.", "change_recipe"),
            ([], "The recipe was good.", "change_recipe"),
        ):
            with self.subTest(question=question, turns=len(turns)):
                decision, _ = _route(config, question, "change_recipe", turns)
                self.assertEqual(decision.intent, expected)

    def test_another_packaged_project_type(self) -> None:
        config = self._with_text(
            project_type("grounded_brainstorming"), "develop_idea",
            r"\b(?:ideas?|hypothes[ei]s|experiments?)\b")
        idea = _turn("Propose a hypothesis about crowding.",
                     "Beads stick to the polymer.",
                     intent="grounded_ideation")
        for turns, question, expected in (
            ([], "Develop the hypothesis about crowding further.",
             "grounded_ideation"),
            ([idea], "Develop the hypothesis about crowding further.",
             "develop_idea"),
            ([], "Develop this idea: beads stick to the polymer.",
             "develop_idea"),
        ):
            with self.subTest(question=question, turns=len(turns)):
                decision, _ = _route(config, question, "develop_idea", turns)
                self.assertEqual(decision.intent, expected)

    def test_choice_stands_if_the_default_cannot_answer(self) -> None:
        writing = project_type("writing")
        question = "Suggest three titles for the paper."
        for default in ("writing", "templated_report", "assistant_help"):
            config = replace(writing, default_intent=default)
            if default == "assistant_help":
                # A default that needs an earlier turn.
                intents = dict(writing.intents)
                intents[default] = replace(
                    intents["research"], intent_id=default,
                    retrieval_mode="reuse")
                config = replace(config, intents=intents)
            with self.subTest(default=default):
                decision, _ = _route(config, question, "writing")
                self.assertEqual((decision.intent, decision.fallback),
                                 ("writing", None))


if __name__ == "__main__":
    unittest.main()
