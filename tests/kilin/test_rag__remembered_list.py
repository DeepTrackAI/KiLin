"""Give an answer what the user asked to remember, once and at one place.

Real tools and prompts, with a stand-in for the model that keeps every call.
The list has to stand once in each prompt that writes for the user, and in no
other: not in reading notes, checks, the routing or the saved sentence.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import kilin
from kilin import rag
from kilin.answering import RouteDecision
from kilin.conversation_memory.remembered import RememberedStore
from kilin.repository import build_repository_manifest
from kilin.retrievals import build_lexical_index
from kilin.retrievals.code_graph import CodeGraph
from tests.kilin._rag_support import _evidence, _session
from tests.kilin.retrievals._support import chunk

HEAD = "The user asked you to remember this, in these words:"
SITES = "We decided to survey twelve sites."
GERMAN = "Always answer in German."
# How the calls begin that only find something: reading notes, and the choice
# of documents for a section of a project report.
FINDS = (
    "You read one part of a document", "You take notes on one document",
)
CHOOSES = "Choose "
PLAN = (
    "# Survey plan\n\nTen sites are planned, five at hedges and five in open "
    "fields. Every site is recorded on eight nights. The first night is 1 "
    "June. One recorder stands at each site on a pole of 2 m."
)
NOTES = (
    "# Earlier surveys\n\nSix sites were recorded in May 2021. There were 14 "
    "passes per night at hedges and 9 in the fields."
)


class TestRememberedList(unittest.TestCase):

    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.project = kilin.initialize_project(
            Path(directory.name) / "workspace", "literature")
        self.texts = {Path("survey_plan.md"): PLAN,
                      Path("earlier_surveys.md"): NOTES}
        for path, text in self.texts.items():
            (self.project.source / path).write_text(text, encoding="utf-8")
        kilin.apply_source_manifest(
            self.project, kilin.preview_source_manifest(self.project, [
                kilin.RoleEdit(path.as_posix(), "paper")
                for path in self.texts]))
        self.session = session = _session(self.project.root)
        session.project = self.project
        session.chunks = [
            chunk(str(number), text, path=path.as_posix(),
                  kind="markdown_text")
            for number, (path, text) in enumerate(self.texts.items())]
        session.indexes = SimpleNamespace(
            fingerprint="test-index",
            embedding_model_identity=None,
            semantic=rag.SemanticIndex(
                tuple(session.chunks), ((1.0, 0.0), (0.5, 0.5))),
            lexical=build_lexical_index(session.chunks),
            code_graph=CodeGraph((), ()))
        session.embedding_session.embed_query.return_value = [1.0, 0.0]
        session.source_card_vectors = None
        session._prepared_index_metadata = {"test": "configuration"}
        session._prepared_source_root = self.project.source.resolve()
        session._current_index_source_state = build_repository_manifest({
            "repository": str(self.project.source), "complete": True,
            "selected_files": [path.as_posix() for path in self.texts]})
        self.calls: list[tuple[str, str]] = []
        self.side: list[str] = []
        session.chat_session.generate.side_effect = self._generate
        session.chat_session.reply.side_effect = self._reply

    def _generate(self, messages, **options):
        """Answer a call of a tool, and keep its prompts."""
        system = messages[0]["content"] if len(messages) > 1 else ""
        self.calls.append((system, messages[-1]["content"]))
        text = ("- Ten sites are planned [1]" if system.startswith(FINDS)
                else "Ten sites are planned [1].")
        if options.get("token_callback") is not None:
            options["token_callback"](text)
        return SimpleNamespace(text=text, finish_reason=None,
                               repetition=(), prompt_opens_thinking=False)

    def _reply(self, prompt, **_):
        """Answer a direct question, and keep its prompts."""
        history = self.session.chat_session.restore_history.call_args.args[0]
        self.calls.append((history[0]["content"], prompt))
        return "Ten sites are planned [1]."

    def _router(self, *arguments, **_):
        """Answer the router and the checks, and keep their prompts."""
        self.side.extend(str(item) for item in arguments)
        return '{"terms": ["sites"]}'

    def _ask(self, intent, question="How many sites are there?", *words,
             related=()):
        """Ask with these entries in the list; return the turn."""
        self.calls.clear()
        self.side.clear()
        if not related:
            self.session.turns.clear()
        entries = [SimpleNamespace(text=text, project=True, turn_uuid="")
                   for text in words]
        session = self.session
        with (
            patch.object(session, "_route", return_value=RouteDecision(
                intent, not related, tuple(related),
                refers_back=bool(related))),
            patch.object(session, "_ask_router", side_effect=self._router),
            patch.object(session, "_ask_check", side_effect=self._router),
            patch.object(RememberedStore, "load", return_value=(
                SimpleNamespace(entries=tuple(entries),
                                for_chat=lambda _: tuple(entries)))),
            patch.object(rag, "summarize_answer",
                         side_effect=lambda *a: self.side.extend(
                             str(item) for item in a) or "A sentence."),
            patch.object(session, "_save_conversation",
                         side_effect=lambda pending_turn, **_:
                         session.turns.append(pending_turn)),
        ):
            session.ask(question, confirm_callback=lambda plan: "continue",
                        choice_callback=lambda *_: 0)
        return session.turns[-1]

    def _places(self):
        """Count the lists in the instructions and next to the question."""
        self.assertFalse(any(HEAD in text for text in self.side))
        places = []
        for system, prompt in self.calls:
            found = system.count(HEAD), prompt.count(HEAD)
            if system.startswith(FINDS) or prompt.startswith(CHOOSES):
                self.assertEqual(found, (0, 0), system[:80])
            else:
                places.append(found)
        self.assertTrue(places)
        return set(places)

    def test_all_entries_next_to_the_question(self) -> None:
        # In a direct answer they also stand in the instructions.
        for intent, question, places in (
            ("question_answering", "How many sites are there?", (1, 1)),
            ("report_generation", "Draft a paragraph about the sites.",
             (1, 1)),
            ("fact_finding", "How many sites are there?", (0, 1)),
            ("document_reading", "Read survey_plan.md completely.", (0, 1)),
            ("paper_overview", "Give an overview of survey_plan.md.",
             (0, 1)),
        ):
            with self.subTest(intent=intent):
                turn = self._ask(intent, question, SITES, GERMAN)
                self.assertEqual(self._places(), {places})
                prompt = next(text for _, text in self.calls if HEAD in text)
                self.assertIn(f"{HEAD}\n- {SITES}\n- {GERMAN}\n\nUse it like "
                              "this:\n- What it says about your answers",
                              prompt)
                self.assertIn('Write "you decided" or', prompt)
                self.assertEqual(
                    turn.parameters["remembered"]["given"], [SITES, GERMAN])

    def test_only_wishes_where_a_document_speaks(self) -> None:
        earlier = replace(self._ask("question_answering"), evidence=(
            _evidence(1, path="survey_plan.md", text=PLAN),))
        for intent, question, related, place in (
            ("source_context", "Explain the source of that.", (1,), (0, 1)),
            ("technical_summary", "Write a technical summary of "
             "survey_plan.md.", (), (1, 0)),
            ("templated_project_report", "Summarize this collection using "
             "the project_overview template.", (), (1, 0)),
            ("writing_check", "Rewrite line 3 of survey_plan.md.", (),
             (1, 0)),
            ("small_talk", "Thanks!", (), (1, 0)),
        ):
            with self.subTest(intent=intent):
                self.session.turns[:] = [earlier]
                turn = self._ask(intent, question, SITES, GERMAN,
                                 related=related)
                self.assertEqual(self._places(), {place})
                text = "".join(map("".join, self.calls))
                self.assertIn(f"{HEAD}\n- {GERMAN}\n\nUse it", text)
                self.assertNotIn(SITES, text)
                self.assertNotIn("you decided", text)
                self.assertEqual(
                    turn.parameters["remembered"]["given"], [GERMAN])
                # Without a wish there is nothing to give.
                self.session.turns[:] = [earlier]
                turn = self._ask(intent, question, SITES, related=related)
                self.assertEqual(self._places(), {(0, 0)})
                self.assertNotIn(
                    "given", turn.parameters.get("remembered", {}))

    def test_tools_that_write_no_text_get_nothing(self) -> None:
        for intent, question in (
            ("mention_listing", "List the sites in survey_plan.md."),
            ("topic_listing", "Find passages about nights."),
            ("project_inventory", "Which files are there?"),
        ):
            with self.subTest(intent=intent):
                turn = self._ask(intent, question, SITES, GERMAN)
                self.assertFalse(any(
                    HEAD in text for call in self.calls for text in call))
                self.assertNotIn(
                    "given", turn.parameters.get("remembered", {}))

    def test_empty_list_changes_no_prompt(self) -> None:
        questions = (
            ("question_answering", "How many sites are there?"),
            ("fact_finding", "How many sites are there?"),
            ("technical_summary", "Write a summary of survey_plan.md."),
            ("small_talk", "Thanks!"),
        )
        for intent, question in questions:
            with self.subTest(intent=intent):
                turn = self._ask(intent, question)
                self.assertNotIn("remembered", turn.parameters)
                without = list(self.calls)
                self._ask(intent, question, GERMAN)
                self.assertNotEqual(self.calls, without)
                # With one, nothing changes but the list.
                for (system, prompt), before in zip(self.calls, without):
                    begin = prompt.find(HEAD)
                    if begin >= 0:
                        end = prompt.find("\n\n", prompt.find(
                            "Use it like this:", begin))
                        prompt = prompt[:begin].rstrip() + (
                            prompt[end:] if end >= 0 else "")
                    self.assertEqual(prompt, before[1])
                    if HEAD not in system:
                        self.assertEqual(system, before[0])

    def test_twice_said_stands_where_it_was_said_last(self) -> None:
        turn = self._ask("question_answering", "How many sites are there?",
                         GERMAN, SITES, "always answer in German.")
        self.assertEqual(turn.parameters["remembered"]["given"],
                         [SITES, "always answer in German."])


if __name__ == "__main__":
    unittest.main()
