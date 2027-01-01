"""Use the passages of earlier answers again, or search anew.

The files are real, and a changed one is indexed again before the next
question, as in the app. Only the models are replaced by fixed replies.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
import unittest
from unittest.mock import patch

import kilin
from kilin import rag
from kilin._evidence_provenance import _chunk_evidence
from kilin.answering import RouteDecision
from kilin.project_type import project_type
from kilin.tools import ToolResult
from tests.kilin._source_sync_support import _prepared


class FollowUpCase(unittest.TestCase):
    """Ask about two small files, which a test can change."""

    def setUp(self) -> None:
        self.opened = ExitStack()
        self.addCleanup(self.opened.close)
        self._open("literature")

    def _open(self, type_id: str) -> None:
        """Begin a chat in a new project of this type."""

        self.session, self.embedding, self.a, self.b = (
            self.opened.enter_context(_prepared(type_id=type_id)))
        self.embedding.calls.clear()

    def _ask(self, message: str, intent: str | None = None, *related: int,
             reply: str = "A reply [1].", **options) -> rag.ConversationTurn:
        """Answer with an intent, or the default one; return the turn."""

        session = self.session
        decision = RouteDecision(
            intent or project_type(
                session.project.profile.type_id).default_intent,
            standalone=not related, related_turn_ids=related,
            refers_back=bool(related))
        session.chat_session.reply.reset_mock()
        session.chat_session.reply.return_value = reply
        with patch.object(session, "_route", return_value=decision), \
                patch.object(session, "_ask_router", return_value="SAME"), \
                patch.object(rag, "passages_answer", return_value=None):
            session.ask(message, **options)
        return session.turns[-1]

    def _look_up(self, name: str, *about: str) -> rag.ConversationTurn:
        """Let a tool answer from a file, if need be about others."""

        result = ToolResult("The tool has found it [1].", tuple(
            _chunk_evidence(item, 1) for item in self.session.chunks
            if item.path.name == name), {
                "source_resolution": rag.DocumentResolution(
                    "restricted", tuple(map(Path, about)), "named",
                ).record()} if about else {})
        with patch.object(self.session, "_run_tool", return_value=result):
            return self._ask("What is the result?", "fact_finding")

    def _asked(self) -> str:
        """Return the message that the model has got."""

        return self.session.chat_session.reply.call_args.args[0]

    def _files(self, turn: rag.ConversationTurn) -> list[str]:
        """Return the files whose passages an answer has got."""

        return sorted({item.path.name for item in turn.evidence})


class TestFollowUpsWithPassages(FollowUpCase):

    MORE = ("Explain it further.", "conversation_followup", 1)

    def test_same_passages_are_used_again(self) -> None:
        """Do not search if nothing has changed."""

        for type_id in ("literature", "code"):
            with self.subTest(type_id=type_id):
                self._open(type_id)
                first = self._ask("What is the result?")
                self.assertEqual(self._files(first), ["alpha.md", "beta.md"])
                calls = len(self.embedding.calls)
                turn = self._ask(*self.MORE)
                self.assertEqual(turn.parameters["retrieval_mode"], "reuse")
                self.assertEqual(
                    [item.text for item in turn.evidence],
                    [item.text for item in first.evidence])
                self.assertEqual(len(self.embedding.calls), calls)

    def test_answer_of_a_tool_is_followed_by_a_search(self) -> None:
        """Do not say that a file has changed: none has."""

        for type_id in ("literature", "code"):
            with self.subTest(type_id=type_id):
                self._open(type_id)
                self._look_up("alpha.md")
                turn = self._ask(*self.MORE)
                self.assertEqual(turn.answer, "A reply [1].")
                self.assertEqual(turn.parameters["retrieval_mode"], "search")
                self.assertEqual(turn.parameters["retrieval_query"],
                                 "Explain it further. What is the result?")
                self.assertNotIn("evidence_reused", turn.parameters)
                self.assertIn("The original diffusion result.", self._asked())
                # The next one uses these passages again.
                again = self._ask("Why?", "conversation_followup", 2)
                self.assertEqual(again.parameters["retrieval_mode"], "reuse")
                self.assertEqual(len(again.evidence), len(turn.evidence))

    def test_trace_tells_what_is_searched_for(self) -> None:
        """Name a longer query only if there is a search."""

        self._ask("What is the result?")
        self._look_up("alpha.md")
        for number, plan in ((1, ("reuse", False)), (2, ("search", True))):
            with self.subTest(number=number), patch.object(
                    self.session.trace, "emit") as emit:
                self._ask("Explain it further.", "conversation_followup",
                          number)
                data, = (call.kwargs["data"] for call in emit.call_args_list
                         if call.args[0] == "retrieval.plan")
                self.assertEqual((data["mode"], data["query_extended"]), plan)

    def test_document_of_a_tool_is_searched_again(self) -> None:
        """Ask the model, instead of calling its document unreadable."""

        self._look_up("alpha.md", "alpha.md")
        turn = self._ask(*self.MORE)
        self.assertEqual(turn.answer, "A reply [1].")
        self.assertEqual(self._files(turn), ["alpha.md"])

    def test_changed_file_is_read_again(self) -> None:
        """Do not leave it out in silence, nor show what it said before."""

        self._ask("What is the result?")
        self.a.write_text("# Alpha\nThe corrected diffusion result.\n")
        turn = self._ask(*self.MORE)
        self.assertEqual(turn.parameters["retrieval_mode"], "search")
        self.assertEqual(self._files(turn), ["alpha.md", "beta.md"])
        self.assertIn("The corrected diffusion result.", self._asked())
        self.assertNotIn("The original diffusion result.", self._asked())

    def test_removed_file_is_not_used_again(self) -> None:
        self._ask("What is the result?")
        self.a.unlink()
        turn = self._ask(*self.MORE)
        self.assertEqual(turn.parameters["retrieval_mode"], "search")
        self.assertEqual(self._files(turn), ["beta.md"])

    def test_change_that_does_not_matter(self) -> None:
        """Keep the passages if the files that they are from are the same."""

        self._ask("What does alpha.md say?")
        self.a.write_text(self.a.read_text())
        self.b.write_text("# Beta\nAnother observation.\n")
        turn = self._ask(*self.MORE)
        self.assertEqual(turn.parameters["retrieval_mode"], "reuse")
        self.assertEqual(self._files(turn), ["alpha.md"])

    def test_caller_can_ask_for_passages_that_are_gone(self) -> None:
        """Search for ``reuse_evidence`` too, as if there never were any."""

        self._ask("What is the result?")
        turn = self._ask("And now?", reuse_evidence=True)
        self.assertEqual(turn.parameters["retrieval_mode"], "reuse")
        self.a.write_text("# Alpha\nThe corrected diffusion result.\n")
        turn = self._ask("And now?", None, 1, reuse_evidence=True)
        self.assertEqual(turn.parameters["retrieval_mode"], "search")

    def test_passages_of_a_linked_file(self) -> None:
        """Use and search a supplement as for the question before."""

        for type_id, relation in (
            ("literature", "supplement_to"), ("code", "attached_to"),
        ):
            with self.subTest(type_id=type_id):
                self._open(type_id)
                project = self.session.project
                kilin.apply_source_manifest(
                    project, kilin.preview_source_manifest(project, [
                        kilin.RelationEdit("beta.md", "alpha.md", relation)]))
                files = ["alpha.md", "beta.md"]
                first = self._ask("What does alpha.md say?")
                self.assertEqual(self._files(first), files)
                turn = self._ask(*self.MORE)
                self.assertEqual(turn.parameters["retrieval_mode"], "reuse")
                self.assertEqual(self._files(turn), files)
                self._look_up("beta.md", "alpha.md")
                turn = self._ask("And why?", "conversation_followup", 3)
                self.assertEqual(turn.parameters["retrieval_mode"], "search")
                self.assertEqual(self._files(turn), files)

    def test_passages_of_other_files_than_the_question_is_about(self) -> None:
        """Search if none of them can be used, although none has changed."""

        self.a.with_name("books.bib").write_text(
            "@book{lind2024, title={Diffusion}, year={2024}}\n")
        first = self._ask("What does books.bib say about Lind?")
        self.assertEqual(self._files(first), ["books.bib"])
        turn = self._ask("Why?", "conversation_followup", 1)
        self.assertEqual(turn.answer, "A reply [1].")
        self.assertEqual(turn.parameters["retrieval_mode"], "search")
        self.assertEqual(turn.parameters["retrieval_query"],
                         "Why? What does books.bib say about Lind?")
        self.assertEqual(self._files(turn), ["alpha.md", "beta.md"])
        self.assertNotIn("evidence_reused", turn.parameters)


if __name__ == "__main__":
    unittest.main()
