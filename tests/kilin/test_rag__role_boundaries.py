"""Check the distinct ordinary Reviewing and Literature answer contracts.

Capture actual model inputs rather than just inspecting the packaged JSON.
These tests verify prompt propagation, not a local model's compliance.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import itertools
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from kilin._instructions import CONDITIONAL_PROMPTS
from kilin.answering import RouteDecision
from kilin.project_type import project_type
from kilin.rag import RAGSession
from tests.kilin._rag_support import _answer_patches, _evidence, _session


class TestIntentRoleBoundaries(unittest.TestCase):

    def _isolated_session(self) -> RAGSession:
        """Create a session with a private root for memory persistence."""
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        return _session(Path(directory.name).resolve())

    def test_reviewing_keeps_researcher_only_judgment(self):
        config = project_type("reviewing")
        for intent_id, question in (
            ("question_answering", "Assign an independent grade."),
            ("compare_sources", "Rank these sources by scientific merit."),
            ("review_writing", "Write my review from the manuscript."),
        ):
            with self.subTest(intent=intent_id):
                intent = config.intents[intent_id]
                session = self._isolated_session()
                session.project.profile.type_id = config.id
                with (
                    patch.object(session, "_behavior_config",
                                 return_value=config),
                    _answer_patches(
                        session, intent, RouteDecision(intent_id, True),
                    ),
                ):
                    session.ask(question, use_router=False)
                messages = (
                    session.chat_session.restore_history.call_args.args[0]
                )
                system = messages[0]["content"]
                self.assertIn(config.system_prompt, system)
                self.assertIn(intent.system_prompt, system)
                self.assertIn("NOT a referee", system)
                self.assertIn("NEVER assign review scores", system)
                self.assertIn(
                    intent.answer_guidance,
                    session.chat_session.reply.call_args.args[0],
                )
                self.assertEqual(session.chat_session.reply.call_count, 1)
        self.assertNotIn("report_generation", config.intents)

    def test_literature_report_is_a_distinct_evidence_based_intent(self):
        config = project_type("literature")
        intent = config.intents["report_generation"]
        session = self._isolated_session()
        session.project.profile.type_id = config.id
        with (
            patch.object(session, "_behavior_config", return_value=config),
            _answer_patches(
                session, intent, RouteDecision(intent.intent_id, True),
            ),
        ):
            session.ask("Write a structured report about these sources.",
                        use_router=False)
        messages = session.chat_session.restore_history.call_args.args[0]
        self.assertIn(config.system_prompt, messages[0]["content"])
        self.assertIn(intent.system_prompt, messages[0]["content"])
        self.assertNotIn("NOT a referee", messages[0]["content"])
        self.assertIn(intent.answer_guidance,
                      session.chat_session.reply.call_args.args[0])
        self.assertEqual(session.chat_session.reply.call_count, 1)

    def _model_input(
        self, type_id, intent_id, evidence,
        question="Address the research question",
    ):
        """Capture a direct answer's composed system and user messages."""

        config = project_type(type_id)
        intent = config.intents[intent_id]
        session = self._isolated_session()
        session.project.profile.type_id = config.id
        with (
            patch.object(session, "_behavior_config", return_value=config),
            _answer_patches(
                session, intent, RouteDecision(intent_id, True),
            ) as mocks,
        ):
            mocks.retrieve.return_value = evidence
            session.ask(question, use_router=False)
        session.chat_session.reply.assert_called_once()
        messages = session.chat_session.restore_history.call_args.args[0]
        return (messages[0]["content"],
                session.chat_session.reply.call_args.args[0])

    def test_brainstorming_without_documentary_evidence(self):
        for type_id, intent_id, permission in (
            ("grounded_brainstorming", "grounded_ideation",
             "general scientific knowledge and reasoning may also inform "
             "provisional ideas"),
            ("creative_brainstorming", "grounded_ideation",
             "freely speculate from the conversation and general knowledge"),
        ):
            with self.subTest(type=type_id):
                system, prompt = self._model_input(type_id, intent_id, ())
                self.assertIn(permission, system)
                self.assertIn(CONDITIONAL_PROMPTS["evidence_unavailable"],
                              system)
                self.assertNotIn(CONDITIONAL_PROMPTS["evidence_available"],
                                 system)
                self.assertNotIn("Cite only the evidence numbers", prompt)
                self.assertNotIn("source-supported observations", prompt)
                if type_id == "creative_brainstorming":
                    self.assertIn("requested task and format", prompt)
                else:
                    self.assertIn("scientific premises", prompt)

    def test_creative_ideas_follow_the_number_and_form_of_the_request(self):
        """Let only the request say how many ideas come, and in which form.

        Every kind of request for ideas had a wish of its own, such as 3 to
        5 ideas, a wild card or a surprising bridge, also for "one idea".
        """

        config = project_type("creative_brainstorming")
        question = "One idea for a door that closes quietly, in two sentences."
        for intent_id, evidence in itertools.product(
            ("open_ideation", "grounded_ideation", "cross_domain",
             "challenge_assumptions", "develop_idea"),
            ((), (_evidence(),)),
        ):
            with self.subTest(intent=intent_id, evidence=len(evidence)):
                system, prompt = self._model_input(
                    config.id, intent_id, evidence, question,
                )
                self.assertIn(config.answer_guidance, prompt)
                # Without a number, the ideas are still several and bold.
                self.assertIn("several genuinely different ideas", system)
                self.assertIn("unless the request names a number", system)
                for text in (system, prompt):
                    self.assertNotRegex(
                        text, r"(?i)wild.card|\b3-5\b|\bset of\b|at least one")

    def test_creative_explanations_ask_for_no_gaps(self):
        """Leave open questions to the request and to the files.

        "How does a heat pump work?" is answered as the state of research.
        With a wish for "unresolved gaps", models invented some.
        """

        config = project_type("creative_brainstorming")
        for evidence in ((), (_evidence(),)):
            with self.subTest(evidence=len(evidence)):
                system, prompt = self._model_input(
                    config.id, "research_context", evidence,
                    "How does a heat pump warm a house?",
                )
                self.assertIn(config.answer_guidance, prompt)
                self.assertIn("do not introduce new hypotheses", system)
                for text in (system, prompt):
                    self.assertNotRegex(text, r"(?i)unresolved|\bgaps?\b")

    def test_research_intents_retain_documentary_boundary(self):
        for type_id, intent_id in (
            ("literature", "question_answering"),
            ("creative_brainstorming", "research_context"),
            ("grounded_brainstorming", "research_context"),
            ("writing", "research"),
        ):
            with self.subTest(type=type_id):
                system, _ = self._model_input(type_id, intent_id, ())
                self.assertIn("Limit factual claims", system)
                self.assertIn("project evidence", system)
                self.assertIn(CONDITIONAL_PROMPTS["evidence_unavailable"],
                              system)

    def test_code_generation_distinguishes_proposals_from_existing_code(self):
        system, prompt = self._model_input("code", "code_generation", ())
        self.assertIn("general programming knowledge", system)
        self.assertIn("not existing repository behavior", system)
        self.assertIn("Do not invent existing APIs", system)
        self.assertIn(CONDITIONAL_PROMPTS["evidence_unavailable"], system)
        self.assertIn("the code can be as long as it needs to be", prompt)

    def test_grounded_writing_scopes_citations_to_evidence_notes(self):
        for evidence in ((), (_evidence(),),
                         (_evidence(), _evidence(2, path="src/b.py"))):
            with self.subTest(count=len(evidence)):
                system, prompt = self._model_input(
                    "writing", "grounded_writing", evidence,
                )
                # The sections are part of the task, not only of the format.
                self.assertIn("Provide two separate sections", system)
                for text in (system, prompt):
                    self.assertIn('"Manuscript draft"', text)
                    self.assertIn('"Evidence notes"', text)
                self.assertIn(
                    "Never put numbered retrieval citations inside the "
                    "manuscript draft", system,
                )
                # Citations are asked for, and shown, only with evidence.
                self.assertEqual(
                    "with the evidence number immediately after the claim"
                    in system, bool(evidence),
                )
                self.assertEqual(
                    "markers such as [1] in the Evidence notes only"
                    in prompt, bool(evidence),
                )
                self.assertEqual("Cite only the evidence numbers" in prompt,
                                 bool(evidence))
                self.assertNotIn(CONDITIONAL_PROMPTS["evidence_available"],
                                 system)
                self.assertEqual(
                    CONDITIONAL_PROMPTS["evidence_unavailable"] in system,
                    not evidence,
                )
                # The numbers in the notes identify the sources.
                self.assertNotIn(CONDITIONAL_PROMPTS["multiple_sources"],
                                 system)
                self.assertNotIn("each physical source", prompt)

    def test_grounded_writing_system_test_questions(self):
        """Ask for both sections and numbered notes in every request.

        With the earlier text, these questions of the system tests lost a
        section or every citation, or repeated sentences until the output
        limit (070 Q5, 090 Q1, 170 Q1, Q2 and Q6).
        """

        evidence = (_evidence(path="article.tex"),
                    _evidence(2, path="SI.tex"))
        for question in (
            "Write a limitations paragraph for study_a.txt. Distinguish the "
            "tested fixed beads from living organisms and avoid claims of "
            "generalization.",
            "Suggest two calibration checks for a sensor. Separate facts in "
            "calibration.txt from proposed checks.",
            "Suggest a clearer abstract for article.tex, keeping its "
            "scientific meaning and LaTeX commands. Do not introduce "
            "capabilities or results absent from the manuscript.",
            "Rewrite the paragraph about retrieval-augmented generation in "
            "article.tex for clarity. Preserve every citation key and LaTeX "
            "command in the quoted passage.",
            "Suggest a concise LaTeX paragraph linking the main article to "
            "the supplementary evaluation details in SI.tex, using "
            "article.tex and SI.tex. Use only existing labels and state if "
            "an appropriate label is absent.",
        ):
            with self.subTest(question=question):
                system, prompt = self._model_input(
                    "writing", "grounded_writing", evidence, question,
                )
                self.assertIn("Provide two separate sections", system)
                self.assertIn(
                    "retain existing LaTeX commands, mathematics, and "
                    "bibliography keys", system,
                )
                self.assertIn(
                    "map each source-dependent claim in the manuscript draft "
                    "to the numbered evidence that supports it", system,
                )
                for text in (system, prompt):
                    self.assertNotIn("restate", text)
                    self.assertNotIn("which source reports each", text)
                # The notation comes after the evidence instructions, near
                # the request, which has the last word on length and format.
                notation = prompt.index("markers such as [1]")
                self.assertGreater(
                    notation, prompt.index("Cite only the evidence numbers"),
                )
                self.assertGreater(
                    prompt.index("Answer this question as asked"), notation,
                )
                self.assertTrue(prompt.endswith(question))


if __name__ == "__main__":
    unittest.main()
