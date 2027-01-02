"""Use the passages of earlier answers again, or search anew.

The files are real, and a changed one is indexed again before the next
question, as in the app. Only the models are replaced by fixed replies.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

import kilin
from kilin import rag
from kilin._evidence_provenance import _chunk_evidence
from kilin._instructions import CONDITIONAL_PROMPTS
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

    def _told(self) -> str:
        """Return the instructions that the model has got."""

        history = self.session.chat_session.restore_history.call_args.args[0]
        return history[0]["content"]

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


class TestChangedFiles(FollowUpCase):
    """Tell the user if a file no longer says what an answer has cited."""

    FIRST = "What is the result?"
    LINE = "\n\n`alpha.md` has changed since the earlier answer."
    MORE = ("Explain it further.", "conversation_followup", 1)
    SHORTER = ("Half as long, please.", "rephrase_previous", 1)

    def _first(self, name: str = "alpha.md") -> rag.ConversationTurn:
        """Answer from both files, and cite this one."""

        turn = self._ask(self.FIRST, reply="A reply.")
        self.assertEqual(self._files(turn), ["alpha.md", "beta.md"])
        number = next(item.citation for item in turn.evidence
                      if item.path.name == name)
        self.session.turns[-1] = replace(turn, answer=f"Right [{number}].")
        return self.session.turns[-1]

    def _change(self, old: str = "original", new: str = "corrected") -> None:
        text = self.a.read_text()
        self.assertIn(old, text)
        self.a.write_text(text.replace(old, new))

    def test_cited_sentence_is_corrected(self) -> None:
        """Say so once, below an answer with and without a search."""

        for request, mode in ((self.MORE, "search"), (self.SHORTER, "none")):
            with self.subTest(request=request[0]):
                self._open("literature")
                self._first()
                self._change()
                streamed = []
                turn = self._ask(*request, token_callback=streamed.append)
                self.assertEqual(turn.parameters["retrieval_mode"], mode)
                self.assertEqual(turn.answer, "A reply [1]." + self.LINE)
                self.assertEqual("".join(streamed), self.LINE)
                again = self._ask("Why?", "conversation_followup", 2)
                self.assertEqual(again.answer, "A reply [1].")

    def test_two_files_are_corrected(self) -> None:
        turn = self._ask(self.FIRST, reply="A reply.")
        self.session.turns[-1] = replace(turn, answer="Right " + "".join(
            f"[{item.citation}]" for item in turn.evidence) + ".")
        self._change()
        self.b.write_text("# Beta\nAnother observation.\n")
        turn = self._ask(*self.MORE)
        self.assertEqual(
            sorted(turn.answer.removeprefix("A reply [1].\n\n").split("`")),
            sorted(["", "alpha.md", " and ", "beta.md",
                    " have changed since the earlier answer."]))

    def test_nothing_that_the_answer_cites_has_changed(self) -> None:
        """Give no such line if it could mislead."""

        def rename() -> None:
            self.a.rename(self.a.with_name("gamma.md"))

        for what, change in {
            "nothing": lambda: None,
            "only saved again": lambda: self._change("original", "original"),
            "changed and set back": lambda: (
                self._change(), self.session.ensure_sources_current(),
                self._change("corrected", "original")),
            "a part behind it": lambda: self._change(
                "result.\n", "result.\n\n# Thanks\nTo the town.\n"),
            "a part before it": lambda: self._change(
                "# Alpha\n", "# Why\nNobody knew.\n\n# Alpha\n"),
            "other line breaks": lambda: self._change(
                "original diffusion", "original\n   diffusion"),
            "renamed": rename,
            "removed": self.a.unlink,
        }.items():
            with self.subTest(what=what):
                self._open("literature")
                self._first()
                change()
                turn = self._ask(*self.MORE)
                self.assertEqual(turn.answer, "A reply [1].")

    def test_other_file_has_changed(self) -> None:
        """Leave out a file that was read, but is not cited."""

        self._first("beta.md")
        self._change()
        turn = self._ask(*self.MORE)
        self.assertEqual(turn.parameters["retrieval_mode"], "search")
        self.assertEqual(turn.answer, "A reply [1].")

    def test_file_is_only_read_in_another_way(self) -> None:
        """Do not blame the file for a new version of its reader."""

        self._first()
        self.session.chunks = [replace(item, text=item.text.upper())
                               for item in self.session.chunks]
        turn = self._ask(*self.MORE)
        self.assertEqual(turn.parameters["retrieval_mode"], "search")
        self.assertEqual(turn.answer, "A reply [1].")

    def test_tool_saves_no_versions(self) -> None:
        """Say nothing after its answer, as KíLín cannot know."""

        self._look_up("alpha.md")
        self._change()
        self.assertEqual(self._ask(*self.MORE).answer, "A reply [1].")

    def test_new_question_is_no_follow_up(self) -> None:
        self._first()
        self._change()
        turn = self._ask("How did the original measurement go?", None, 1)
        self.assertEqual(turn.answer, "A reply [1].")

    def test_question_that_gets_no_answer(self) -> None:
        self._first()
        self._change()
        self.b.unlink()
        turn = self._ask("And what does beta.md say?",
                         "conversation_followup", 1)
        self.assertEqual(turn.answer, "Source beta.md is no longer selected. "
                                      "Re-select or name an available source.")

    def test_long_paragraph_is_divided_anew(self) -> None:
        """Look for the sentences, wherever the passages begin now."""

        words = "one line of this paragraph is about the number"
        text = " ".join(f"{number} is why {words} {number}."
                        for number in range(200))
        self.a.write_text(text)
        first = self._ask("What does alpha.md say?", reply="A reply.")
        cited = first.evidence[-1]
        self.assertGreater(len(first.evidence), 2)
        self.session.turns[-1] = replace(
            first, answer=f"Right [{cited.citation}].")
        for new, line in (("It begins so. " + text, ""),
                          (text.replace("is about", "was about"), self.LINE)):
            self.a.write_text(new)
            turn = self._ask(*self.MORE)
            self.assertNotIn(cited.text, {
                item.text for item in self.session.chunks})
            self.assertEqual(turn.answer, "A reply [1]." + line)


class TestReworksOfAnAnswer(FollowUpCase):
    """Change an answer without any passages, if it has none to keep."""

    SHORTER = ("Half as long, please.", "rephrase_previous", 1)

    def _is_reworked_alone(self, turn: rag.ConversationTurn, *numbers: int,
                           of: str) -> None:
        """Check that the model got these answers, and no passages."""

        self.assertEqual(turn.answer, "A reply.")
        self.assertEqual(turn.parameters["retrieval_mode"], "none")
        self.assertEqual(turn.evidence, ())
        self.assertEqual(self.embedding.calls, [])
        history = self.session.chat_session.restore_history.call_args.args[0]
        self.assertEqual(history[2]["content"], of)
        self.assertEqual(turn.parameters["history_turn_ids"], list(numbers))
        resolution = turn.parameters["source_resolution"]
        self.assertEqual(
            (resolution["status"], resolution["antecedents"]),
            ("output_only", list(numbers)))

    def test_answer_of_a_tool(self) -> None:
        """Do not search: what is needed is in the answer."""

        for type_id in ("literature", "code"):
            with self.subTest(type_id=type_id):
                self._open(type_id)
                self._look_up("alpha.md", "alpha.md")
                turn = self._ask(*self.SHORTER, reply="A reply.")
                self._is_reworked_alone(turn, 1, of="The tool has found it.")

    def test_answer_is_all_that_is_needed(self) -> None:
        """Do not tell the model that evidence is missing."""

        for type_id in ("literature", "code"):
            intent = project_type(type_id).intents["rephrase_previous"]
            for message in (self.SHORTER[0], "Make it shorter."):
                with self.subTest(type_id=type_id, message=message):
                    self._open(type_id)
                    self._look_up("alpha.md", "alpha.md")
                    turn = self._ask(
                        message, *self.SHORTER[1:], reply="A reply.")
                    self._is_reworked_alone(
                        turn, 1, of="The tool has found it.")
                    self.assertEqual(
                        self._asked(),
                        f"{message}\n\n{intent.answer_guidance}")
                    self.assertIn(intent.system_prompt, self._told())
                    self.assertNotIn(
                        CONDITIONAL_PROMPTS["evidence_unavailable"],
                        self._told())

    def test_answer_from_a_changed_file(self) -> None:
        self._ask("What is the result?", reply="A first reply.")
        self.a.write_text("# Alpha\nThe corrected diffusion result.\n")
        self.session.ensure_sources_current()
        self.embedding.calls.clear()
        turn = self._ask(*self.SHORTER, reply="A reply.")
        self._is_reworked_alone(turn, 1, of="A first reply.")

    def test_same_passages_are_kept(self) -> None:
        """Let the new answer cite what the old one cites."""

        for type_id in ("literature", "code"):
            with self.subTest(type_id=type_id):
                self._open(type_id)
                first = self._ask("What is the result?")
                turn = self._ask(*self.SHORTER)
                self.assertEqual(turn.parameters["retrieval_mode"], "reuse")
                self.assertEqual(self._files(turn), self._files(first))
                self.assertEqual(turn.answer, "A reply [1].")
                self.assertIn(CONDITIONAL_PROMPTS["evidence_available"],
                              self._told())
                self.assertIn("Place each citation immediately after its "
                              "supporting claim", self._asked())

    def test_file_that_the_message_asks_for_is_read(self) -> None:
        """Search, or the model could only invent what the file says."""

        for name in ("beta.md", "alpha.md"):
            with self.subTest(name=name):
                self._open("literature")
                self._look_up("alpha.md", "alpha.md")
                turn = self._ask(f"Shorter, and add what {name} says.",
                                 "rephrase_previous", 1)
                self.assertEqual(turn.parameters["retrieval_mode"], "search")
                self.assertEqual(self._files(turn), [name])

    def test_answer_that_was_cut_off(self) -> None:
        """Search if there is no answer to work on."""

        chat = self.session.chat_session
        chat.last_finish_reason = "length"
        first = self._ask("What is the result?")
        self.assertEqual(first.parameters["completion"]["status"],
                         "incomplete")
        chat.last_finish_reason = "stop"
        turn = self._ask(*self.SHORTER)
        self.assertEqual(turn.parameters["retrieval_mode"], "search")

    def test_passages_of_a_list_of_references(self) -> None:
        """Do not search either if the answer before had unusual files."""

        self.a.with_name("books.bib").write_text(
            "@book{lind2024, title={Diffusion}, year={2024}}\n")
        self._ask("What does books.bib say about Lind?")
        self.embedding.calls.clear()
        turn = self._ask(*self.SHORTER, reply="A reply.")
        self.assertEqual(turn.answer, "A reply.")
        self.assertEqual(turn.parameters["retrieval_mode"], "none")
        self.assertEqual(turn.evidence, ())
        self.assertEqual(self.embedding.calls, [])

    def test_next_question_still_knows_the_document(self) -> None:
        self._look_up("alpha.md", "alpha.md")
        self._ask(*self.SHORTER)
        turn = self._ask("What else does it say?", "conversation_followup", 2)
        self.assertEqual(turn.parameters["retrieval_mode"], "search")
        self.assertEqual(self._files(turn), ["alpha.md"])


if __name__ == "__main__":
    unittest.main()
