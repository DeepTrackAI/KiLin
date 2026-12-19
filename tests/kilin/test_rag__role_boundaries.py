"""Check the distinct ordinary Reviewing and Literature answer contracts.

Capture actual model inputs rather than just inspecting the packaged JSON.
These tests verify prompt propagation, not a local model's compliance.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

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

    def _model_input(self, type_id, intent_id, evidence):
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
            session.ask("Address the research question", use_router=False)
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
                    self.assertIn("wild-card idea", prompt)
                else:
                    self.assertIn("scientific premises", prompt)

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
                self.assertIn("Keep numbered retrieval citations out", system)
                self.assertIn('"Manuscript draft"', prompt)
                self.assertIn('"Evidence notes"', prompt)
                self.assertEqual(
                    "In the Evidence notes, restate" in system,
                    bool(evidence),
                )
                self.assertEqual(
                    "In the Evidence notes, attribute" in system,
                    len(evidence) > 1,
                )
                self.assertNotIn(CONDITIONAL_PROMPTS["evidence_available"],
                                 system)
                self.assertNotIn(CONDITIONAL_PROMPTS["multiple_sources"],
                                 system)
                self.assertEqual(
                    CONDITIONAL_PROMPTS["evidence_unavailable"] in system,
                    not evidence,
                )
                self.assertEqual("Cite only the evidence numbers" in prompt,
                                 bool(evidence))


if __name__ == "__main__":
    unittest.main()
