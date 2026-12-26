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

from kilin.answering import RouteDecision
from kilin.project_type import project_type
from kilin.rag import RAGSession
from tests.kilin._rag_support import _answer_patches, _session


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


if __name__ == "__main__":
    unittest.main()
