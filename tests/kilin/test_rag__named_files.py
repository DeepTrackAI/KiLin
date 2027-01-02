"""Read the files that a message names, also where nothing is searched.

A real workspace and its metadata are used, with an index in memory. The
models are replaced by fixed replies, and what they are asked is kept.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import kilin
from kilin import rag
from kilin.answering import RouteDecision
from kilin.repository import build_repository_manifest
from kilin.retrievals import build_lexical_index
from kilin.retrievals.code_graph import CodeGraph
from tests.kilin._rag_support import _session
from tests.kilin.retrievals._support import chunk

PLAY = "The butler has 14 lines. The ghost has none."
PROPS = "One lamp, two swords and 30 paper birds."
LETTER = "The critic did not like the birds."
TEXTS = {"play.md": PLAY, "props.md": PROPS, "letter.md": LETTER}


class NamedFilesCase(unittest.TestCase):
    """Ask in a project of small files, without models."""

    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.projects = 0

    def _open(
        self, type_id: str, roles: Mapping[str, str] | None = None,
        texts: Mapping[str, str] = TEXTS, *, unread: tuple[str, ...] = (),
    ) -> rag.RAGSession:
        """Open a project of some files.

        Parameters
        ----------
        type_id: str
            Its project type.
        roles: Mapping[str, str] | None, optional
            Role by file. The others have the default role.
        texts: Mapping[str, str], optional
            Text by file. A list makes a file of several passages.
        unread: tuple[str, ...], optional
            Files without any text in the index, such as a scan.

        """

        self.projects += 1
        project = kilin.initialize_project(
            self.root / str(self.projects), type_id)
        for name, text in texts.items():
            (project.source / name).write_text(text, encoding="utf-8")
        kilin.apply_source_manifest(
            project, kilin.preview_source_manifest(project, [
                kilin.RoleEdit(name, role)
                for name, role in (roles or {}).items()]))
        session = _session(project.root)
        session.project = project
        session.chunks = [
            chunk(f"{name}-{number}", part, path=name, start=number,
                  end=number, kind="markdown_text")
            for name, text in texts.items() if name not in unread
            for number, part in enumerate(text.split("\n"), 1)]
        session.indexes = SimpleNamespace(
            fingerprint="test-index", embedding_model_identity=None,
            semantic=rag.SemanticIndex(
                tuple(session.chunks), ((1.0, 0.0),) * len(session.chunks)),
            lexical=build_lexical_index(session.chunks),
            code_graph=CodeGraph((), ()))
        session.embedding_session.embed_query.return_value = [1.0, 0.0]
        session.source_card_vectors = None
        session._prepared_index_metadata = {"test": "configuration"}
        session._prepared_source_root = project.source.resolve()
        session._current_index_source_state = build_repository_manifest({
            "repository": str(project.source), "complete": True,
            "selected_files": list(texts)})
        session.chat_session.last_finish_reason = "stop"
        session._save_conversation = lambda pending_turn, **_: (
            session.turns.append(pending_turn))
        return session

    def _ask(
        self, session: rag.RAGSession, message: str, intent: str,
        reply: str = "A reply.", *, related: tuple[int, ...] = (), **options,
    ) -> rag.ConversationTurn:
        """Answer a message with an intent; return its saved turn."""

        decision = RouteDecision(
            intent, standalone=not related, related_turn_ids=related)
        session.chat_session.reply.reset_mock()
        session.chat_session.reply.return_value = reply
        with patch.object(session, "_route", return_value=decision), \
                patch.object(rag, "summarize_answer", return_value=None):
            session.ask(message, **options)
        return session.turns[-1]

    def _asked(self, session: rag.RAGSession) -> tuple[str, str]:
        """Return the instructions and the message that the model has got."""

        history = session.chat_session.restore_history.call_args.args[0]
        return (history[0]["content"],
                session.chat_session.reply.call_args.args[0])

    def _files(self, turn: rag.ConversationTurn) -> list[str]:
        """Return the files whose passages an answer has got."""

        return list(dict.fromkeys(
            item.path.as_posix() for item in turn.evidence))


class TestFilesWithoutSearch(NamedFilesCase):

    ASKS = "Which lines of play.md could be funnier?"

    def test_every_project_type_reads_a_file(self) -> None:
        """Do so for every intent that searches nothing, but small talk."""

        read, left = [], []
        for type_id in kilin.project_type_ids():
            config = kilin.project_type(type_id)
            for name, intent in config.intents.items():
                if intent.tool is not None or intent.retrieval_mode != "none":
                    continue
                with self.subTest(type_id=type_id, intent=name):
                    session = self._open(type_id, {
                        "play.md": intent.target_roles[0],
                    } if intent.target_roles else None)
                    turn = self._ask(session, self.ASKS, name)
                    if intent.history_policy == "none":
                        left.append(name)
                        self.assertEqual(turn.evidence, ())
                        self.assertEqual(self._asked(session)[1].count(PLAY),
                                         0)
                        continue
                    read.append(name)
                    self.assertEqual(self._files(turn), ["play.md"])
                    self.assertEqual(turn.parameters["retrieval_mode"],
                                     "document")
                    self.assertIn(PLAY, self._asked(session)[1])
        self.assertEqual(set(left), {"small_talk"})
        self.assertEqual(set(read), {
            "writing", "review_writing", "cross_domain", "develop_idea",
            "challenge_assumptions", "open_ideation"})

    def test_instructions_of_the_intent_give_way(self) -> None:
        """Say that the text is there, although the intent says otherwise."""

        session = self._open("writing")
        turn = self._ask(session, self.ASKS, "writing")
        system, _ = self._asked(session)
        own = kilin.project_type("writing").intents["writing"].system_prompt
        self.assertIn(f"{own}\n\n{rag._NAMED_FILES_INSTRUCTION}", system)
        self.assertEqual(turn.parameters["source_resolution"]["paths"],
                         ["play.md"])
        self.assertEqual(turn.parameters["source_resolution"]["reason"],
                         "named in the question")
        self.assertEqual(turn.parameters["document"]["path"], "play.md")
        # The next answer works without documents again.
        turn = self._ask(session, "Make a title of it.", "writing")
        self.assertEqual(turn.evidence, ())
        self.assertNotIn(rag._NAMED_FILES_INSTRUCTION,
                         self._asked(session)[0])

    def test_whole_file_or_the_best_passages(self) -> None:
        """Read one file as a whole, and several by their best passages."""

        long = "\n".join(f"Line {number}." for number in range(1, 41))
        session = self._open("writing", texts={
            "play.md": long, "props.md": PROPS, "letter.md": LETTER})
        turn = self._ask(session, self.ASKS, "writing", retrieval_count=3)
        self.assertEqual(len(turn.evidence), 40)
        turn = self._ask(
            session, "Combine play.md with props.md.", "writing",
            retrieval_count=3)
        self.assertEqual(turn.parameters["retrieval_mode"], "search")
        self.assertEqual(turn.parameters["source_resolution"]["paths"],
                         ["play.md", "props.md"])
        self.assertEqual(len(turn.evidence), 3)
        self.assertNotIn("letter.md", self._files(turn))

    def test_attached_file_needs_no_name_in_the_message(self) -> None:
        session = self._open("writing")
        choose = Mock()
        turn = self._ask(
            session, "Shorten the text.\n\nAttached files:\n"
            "- sources/play.md", "writing", choice_callback=choose)
        self.assertEqual(self._files(turn), ["play.md"])
        choose.assert_not_called()

    def test_file_without_text_is_no_reason_to_invent_it(self) -> None:
        session = self._open("writing", unread=("play.md",))
        turn = self._ask(session, self.ASKS, "writing")
        self.assertIn("No usable text was found", turn.answer)
        session.chat_session.reply.assert_not_called()

    def test_file_that_belongs_to_another_one(self) -> None:
        """Read a list of references as well, if it is named."""

        texts = {**TEXTS, "books.bib": "@book{birds, year={1962}}"}
        session = self._open("writing", texts=texts)
        turn = self._ask(session, "Write a joke about books.bib.", "writing")
        self.assertEqual(self._files(turn), ["books.bib"])

    def test_message_that_needs_no_file(self) -> None:
        """Answer it as before, with the same prompt."""

        session = self._open("writing")
        config = kilin.project_type("writing")
        for message in (
            "Invent a storm.",
            "Invent a storm, but ignore play.md.",
            'Correct this: "I sent you play.md on Monday."',
            "Make it shorter.",
        ):
            with self.subTest(message=message):
                session.turns.clear()
                turn = self._ask(session, "Write a rhyme.", "writing")
                turn = self._ask(session, message, "writing")
                system, prompt = self._asked(session)
                self.assertEqual(turn.evidence, ())
                self.assertEqual(turn.parameters["retrieval_mode"], "none")
                self.assertTrue(system.startswith(
                    f"{config.system_prompt}\n\n"
                    f"{config.intents['writing'].system_prompt}\n\nUse"))
                self.assertEqual(
                    prompt, f"{message}\n\n{config.answer_guidance}")

    def test_reference_in_a_text_is_no_file(self) -> None:
        """Do not read a paper because a text to edit refers to it."""

        session = self._open(
            "writing", texts={**TEXTS, "smith2023.md": "Birds sleep."})
        for message, files in (
            ("Shorten: Smith (2023) found that birds sleep.", []),
            ("Shorten smith2023.md.", ["smith2023.md"]),
        ):
            with self.subTest(message=message):
                turn = self._ask(session, message, "writing")
                self.assertEqual(self._files(turn), files)

    def test_question_about_the_chat_reads_no_file(self) -> None:
        session = self._open("creative_brainstorming")
        self._ask(session, "Name a cat.", "open_ideation")
        with patch.object(session, "_recall_memories", return_value=()):
            turn = self._ask(session, "Did we discuss play.md?",
                             "open_ideation")
        self.assertTrue(turn.parameters["historical_lookup"])
        self.assertEqual(turn.evidence, ())

    def test_type_of_a_user_follows_the_same_rule(self) -> None:
        """Need nothing in a project type for it."""

        session = self._open("literature")
        intent = kilin.project_type("literature").intents[
            "conversation_followup"]
        config = replace(kilin.project_type("literature"), intents={
            "dream": replace(intent, intent_id="dream", system_prompt="",
                             retrieval_mode="none")})
        with patch.object(session, "_behavior_config", return_value=config):
            turn = self._ask(session, self.ASKS, "dream")
        self.assertEqual(self._files(turn), ["play.md"])
        self.assertIn(
            f"{config.system_prompt}\n\n{rag._NAMED_FILES_INSTRUCTION}",
            self._asked(session)[0])


class TestFilesInDoubt(NamedFilesCase):
    """Let the user decide if the words do not tell."""

    LOST = "I lost play.md. How do I tell the stage manager?"

    def test_file_is_read_unless_the_user_declines(self) -> None:
        for reply, files in ((0, ["play.md"]), (1, []), (None, ["play.md"])):
            with self.subTest(reply=reply):
                session = self._open("writing")
                choose = Mock(return_value=reply)
                turn = self._ask(session, self.LOST, "writing",
                                 choice_callback=choose)
                choose.assert_called_once_with(
                    "Should I read play.md for this?",
                    ("Read it", "Just answer"))
                self.assertEqual(self._files(turn), files)
                self.assertTrue(turn.parameters["asked_user"])
                self.assertEqual(rag._NAMED_FILES_INSTRUCTION in
                                 self._asked(session)[0], bool(files))

    def test_file_is_read_if_nobody_can_be_asked(self) -> None:
        """Do the same where a search would look at the other files."""

        session = self._open("writing")
        for message in (self.LOST, "What would a poet say about play.md?"):
            with self.subTest(message=message):
                turn = self._ask(session, message, "writing")
                self.assertEqual(self._files(turn), ["play.md"])
                self.assertFalse(turn.parameters["asked_user"])

    def test_clear_message_asks_nothing(self) -> None:
        session = self._open("writing")
        choose = Mock()
        for message in ("Shorten play.md.", "Invent a storm.",
                        "Invent a storm, but ignore play.md."):
            turn = self._ask(session, message, "writing",
                             choice_callback=choose)
            self.assertFalse(turn.parameters["asked_user"])
        choose.assert_not_called()

    def test_role_decides_before_the_user(self) -> None:
        """Do not offer to read what the intent never reads."""

        session = self._open("reviewing", {
            "letter.md": "reviewer_comments", "play.md": "under_review"})
        choose = Mock(return_value=0)
        self._ask(session, self.LOST, "review_writing",
                  choice_callback=choose)
        choose.assert_not_called()
        turn = self._ask(
            session, "I printed letter.md and play.md. Say thank you.",
            "review_writing", choice_callback=choose)
        choose.assert_called_once_with(
            "Should I read letter.md for this?", ("Read it", "Just answer"))
        self.assertEqual(self._files(turn), ["letter.md"])


class TestEvidenceNumbers(NamedFilesCase):
    """Number the passages only for an answer that shall cite them."""

    ASKS = "Shorten play.md."

    def test_intent_decides_whether_its_answer_has_numbers(self) -> None:
        clean = set()
        for type_id in kilin.project_type_ids():
            for name, intent in kilin.project_type(type_id).intents.items():
                if intent.tool is not None or intent.retrieval_mode != (
                        "none") or intent.history_policy == "none":
                    continue
                with self.subTest(type_id=type_id, intent=name):
                    session = self._open(type_id, {
                        "play.md": intent.target_roles[0],
                    } if intent.target_roles else None)
                    self._ask(session, "Say hello.", name)
                    turn = self._ask(session, self.ASKS, name, PLAY)
                    system, prompt = self._asked(session)
                    cites = turn.parameters.get("cites_evidence", True)
                    self.assertEqual("[1] play.md" in prompt, cites)
                    self.assertEqual("Cite only" in prompt, cites)
                    self.assertEqual("Cite only" in system, cites)
                    self.assertEqual("[1]" in turn.answer, cites)
                    if not cites:
                        clean.add(name)
                        self.assertIn(
                            f"Evidence:\n\nplay.md:1-1\n{PLAY}\n\n"
                            f"{rag._EVIDENCE_WITHOUT_NUMBERS}", prompt)
        self.assertEqual(clean, {"writing", "review_writing"})

    def test_numbers_of_the_text_itself_stay(self) -> None:
        """Keep the references that a text of the user has."""

        session = self._open("writing", texts={
            "play.md": "Birds sleep [3]. Swords do not [1, 7]."})
        answer = "Birds sleep [3], swords do not [1, 7]."
        turn = self._ask(session, self.ASKS, "writing", answer)
        self.assertEqual(turn.answer, answer)
        self.assertIs(turn.parameters["cites_evidence"], False)
        self.assertNotIn("added_citations", turn.parameters)

    def test_copied_place_of_a_passage_is_taken_out(self) -> None:
        """Do so only for an answer without citations, not for its thinking."""

        thinking = "<think>\nplay.md:1-1\nis short\n</think>\n\n"
        reply = f"{thinking}play.md:1-1\n{PLAY}"
        turn = self._ask(self._open("writing"), self.ASKS, "writing", reply)
        self.assertEqual(turn.answer, thinking + PLAY)
        self.assertEqual(turn.parameters["removed_headers"], 1)
        turn = self._ask(self._open("writing"), self.ASKS, "writing", PLAY)
        self.assertEqual(turn.answer, PLAY)
        self.assertNotIn("removed_headers", turn.parameters)
        turn = self._ask(self._open("creative_brainstorming"), self.ASKS,
                         "develop_idea", f"play.md:1-1\n{PLAY} [1]")
        self.assertEqual(turn.answer, f"play.md:1-1\n{PLAY} [1]")

    def test_answer_without_a_file_has_no_mark(self) -> None:
        session = self._open("writing")
        turn = self._ask(session, "Invent a storm.", "writing")
        self.assertNotIn("cites_evidence", turn.parameters)

    def test_remembered_messages_and_several_files(self) -> None:
        """Have no rule for citations beside other context either."""

        evidence = tuple(
            rag.Evidence(number, Path(name), 1, 1, None, text)
            for number, (name, text) in enumerate(TEXTS.items(), 1))
        with patch.object(rag, "render_memory_hits", return_value="MEMORY"):
            for memory in ((), (Mock(),)):
                numbered, plain = (rag._answer_prompt(
                    "Write a summary of all the documents.", evidence,
                    memory_hits=memory, cites=cites,
                ) for cites in (True, False))
                self.assertIn("Cite the numbered evidence", numbered)
                self.assertIn("[1] play.md", numbered)
                self.assertIn("EVIDENCE:" if memory else "Evidence:", plain)
                self.assertNotRegex(plain, r"\[\d\]|numbered evidence")
                self.assertEqual("MEMORY" in plain, bool(memory))


class TestRolesOfNamedFiles(NamedFilesCase):

    def test_only_files_with_a_readable_role(self) -> None:
        """Read no manuscript for a text, and tell the user about it."""

        roles = {"letter.md": "reviewer_comments", "play.md": "under_review"}
        for message, files, note in (
            ("Shorten letter.md.", ["letter.md"], ""),
            ("Write a review of play.md.", [], "`play.md` was"),
            ("I lost play.md. Say it kindly.", [], "`play.md` was"),
            ("Shorten props.md.", [], "`props.md` was"),
            ("Compare letter.md with play.md.", ["letter.md"],
             "`play.md` was"),
            ("Compare play.md with props.md.", [],
             "`play.md` and `props.md` were"),
            ("Say thank you, but ignore play.md.", [], ""),
            ('Correct this: "I sent you play.md on Monday."', [], ""),
        ):
            with self.subTest(message=message):
                session = self._open("reviewing", roles)
                streamed = []
                turn = self._ask(session, message, "review_writing",
                                 token_callback=streamed.append)
                self.assertEqual(turn.answer, "A reply." + (
                    f"\n\n{note} not read: this kind of request only reads "
                    "files with the role `reviewer_comments`." if note
                    else ""))
                self.assertTrue(turn.answer.endswith("".join(streamed)))
                self.assertEqual(bool(streamed), bool(note))
                self.assertEqual(self._files(turn), files)
                self.assertEqual(
                    turn.parameters["retrieval_mode"],
                    "document" if files else "none")
                self.assertNotIn(PLAY, self._asked(session)[1])
                self.assertEqual(rag._NAMED_FILES_INSTRUCTION in
                                 self._asked(session)[0], bool(files))

    def test_role_that_the_project_does_not_know(self) -> None:
        """Read nothing in a project that has not adopted the role yet."""

        session = self._open("reviewing")
        kilin.apply_source_manifest(
            session.project, kilin.preview_source_manifest(
                session.project, organization=replace(
                    kilin.project_type("reviewing").source_organization,
                    roles=("unassigned", "primary"))))
        turn = self._ask(session, "Shorten letter.md.", "review_writing")
        self.assertEqual(turn.evidence, ())
        self.assertIn("the role `reviewer_comments`", turn.answer)

    def test_roles_hold_beside_earlier_passages_too(self) -> None:
        """Tell why a follow-up is answered without another file."""

        session = self._open("literature", {"play.md": "paper"})
        config = kilin.project_type("literature")
        intent = config.intents["conversation_followup"]
        self._ask(session, "What does play.md say about the butler?",
                  config.default_intent, "He has 14 lines [1].")
        with patch.object(session, "_behavior_config", return_value=replace(
                config, intents={**config.intents, intent.intent_id: replace(
                    intent, target_roles=("paper",))})):
            turn = self._ask(session, "And what does props.md say?",
                             intent.intent_id, related=(1,))
        self.assertEqual(turn.parameters["retrieval_mode"], "reuse")
        self.assertEqual(self._files(turn), ["play.md"])
        self.assertIn("`props.md` was not read", turn.answer)


class TestFilesBesideEarlierPassages(NamedFilesCase):

    def _after(self, message: str, intent: str = "conversation_followup",
               type_id: str = "literature", texts: Mapping[str, str] = TEXTS,
               **options) -> tuple[rag.RAGSession, rag.ConversationTurn]:
        """Ask after an answer about play.md; return session and turn."""

        session = self._open(type_id, texts=texts)
        self._ask(session, "What does play.md say about the butler?",
                  kilin.project_type(type_id).default_intent,
                  "He has 14 lines [1].")
        self.assertEqual(self._files(session.turns[0]), ["play.md"])
        return session, self._ask(
            session, message, intent, related=(1,), **options)

    def test_other_file_is_searched(self) -> None:
        """Do not call it a scan without text, as if it had been read."""

        for type_id in ("literature", "code"):
            for intent, message in (
                ("conversation_followup", "And what does props.md say?"),
                ("rephrase_previous", "Shorter, in the style of props.md."),
            ):
                with self.subTest(type_id=type_id, intent=intent):
                    session, turn = self._after(message, intent, type_id)
                    self.assertEqual(turn.answer, "A reply.")
                    self.assertIn(PROPS, self._asked(session)[1])
                    self.assertIn("props.md", self._files(turn))
                    self.assertEqual(turn.parameters["retrieval_mode"],
                                     "search")
                    self.assertNotIn(rag._NAMED_FILES_INSTRUCTION,
                                     self._asked(session)[0])

    def test_author_means_a_file_too(self) -> None:
        _, turn = self._after(
            "And what does Smith say?",
            texts={**TEXTS, "smith2023.md": "Birds sleep."})
        self.assertEqual(turn.parameters["retrieval_mode"], "search")
        self.assertIn("smith2023.md", self._files(turn))

    def test_comparison_has_both(self) -> None:
        _, turn = self._after("How does it differ from props.md?")
        self.assertEqual(turn.parameters["retrieval_mode"], "search")
        self.assertEqual(set(self._files(turn)), {"play.md", "props.md"})

    def test_file_of_the_last_answer_is_not_searched_again(self) -> None:
        _, turn = self._after("What else is in play.md?")
        self.assertEqual(turn.parameters["retrieval_mode"], "reuse")
        self.assertEqual(self._files(turn), ["play.md"])

    def test_user_decides_about_another_file(self) -> None:
        """Keep the earlier passages without it, and ask for no other file."""

        for message, reply, mode, files in (
            ("I printed props.md. How many swords are there?", 0, "search",
             ["props.md"]),
            ("I printed props.md. And the ghost?", 1, "reuse", ["play.md"]),
            ("I printed play.md and props.md. And the ghost?", 1, "reuse",
             ["play.md"]),
            ("I printed play.md. And the ghost?", None, "reuse",
             ["play.md"]),
        ):
            with self.subTest(message=message):
                choose = Mock(return_value=reply)
                _, turn = self._after(message, choice_callback=choose)
                self.assertEqual([call.args[0] for call in (
                    choose.call_args_list)], [
                        "Should I read props.md for this?",
                    ] if reply is not None else [])
                self.assertEqual(turn.parameters["retrieval_mode"], mode)
                self.assertEqual(self._files(turn), files)

    def _described(self, message: str, intent: str = "conversation_followup",
                   type_id: str = "literature", **options) -> tuple[
                       str, list[str]]:
        """Ask the same if a model has said what the other files are."""

        records = [SimpleNamespace(result=SimpleNamespace(
            status="not_applicable", path=Path(name), card=None,
            reason=f"The text is {what}, not a scientific paper."))
            for name, what in (("letter.md", "a letter to an actor"),
                               ("props.md", "a list of things"),
                               ("bill_a.md", "a bill"),
                               ("bill_b.md", "a bill"))]
        with patch.object(rag.RAGSession, "_card_metadata", autospec=True,
                          side_effect=lambda session, view: {
                              item.result.path: {
                                  "no_paper": item.result.reason}
                              for item in records
                              if item.result.path in view.targets}), \
                patch.object(rag.RAGSession, "_ask_router",
                             return_value="ALL"):
            _, turn = self._after(
                message, intent, type_id, texts={
                    **TEXTS, "bill_a.md": "Wood: 40.",
                    "bill_b.md": "Paint: 12."}, **options)
        return turn.parameters["retrieval_mode"], sorted(self._files(turn))

    def test_file_named_by_its_kind(self) -> None:
        """Do not take the earlier passages for those of the letter."""

        for message, mode, files in (
            ("Does the letter agree with play.md?", "search",
             ["letter.md", "play.md"]),
            ("Do the bills agree with play.md?", "search",
             ["bill_a.md", "bill_b.md", "play.md"]),
            ("What do the two bills say?", "search",
             ["bill_a.md", "bill_b.md"]),
            # Without another name, the follow-up is about the last answer.
            ("Is that what the letter says?", "reuse", ["play.md"]),
            ("Does play.md mention the letter?", "reuse", ["play.md"]),
        ):
            with self.subTest(message=message):
                self.assertEqual(self._described(message), (mode, files))

    def test_one_of_several_files_is_meant(self) -> None:
        mode, files = self._described("Does the bill agree with play.md?")
        self.assertEqual(mode, "search")
        self.assertIn("play.md", files)
        self.assertTrue({"bill_a.md", "bill_b.md"} & set(files))

    def test_kinds_do_not_count_in_code(self) -> None:
        followup = rag.RAGSession._named_files

        def about_code(session, question, intent, *args, **options):
            return followup(session, question, replace(
                intent, prefer_source_code=True), *args, **options)

        with patch.object(rag.RAGSession, "_named_files", new=about_code):
            self.assertEqual(
                self._described("Does the letter agree with play.md?"),
                ("reuse", ["play.md"]))

    def test_user_still_decides_about_a_mentioned_file(self) -> None:
        for reply, expected in (
                (0, ("search", ["letter.md", "props.md"])),
                # Without this file, the message names no other one.
                (1, ("reuse", ["play.md"]))):
            with self.subTest(reply=reply):
                choose = Mock(return_value=reply)
                self.assertEqual(self._described(
                    "I printed props.md. Does the letter fit?",
                    choice_callback=choose), expected)
                choose.assert_called_once()

    def test_caller_can_ask_for_the_same_passages(self) -> None:
        """Search only if none of them is from the file that is named."""

        for message, mode, files in (
            ("And the ghost?", "reuse", ["play.md"]),
            ("How does it differ from props.md?", "reuse", ["play.md"]),
            ("And what does props.md say?", "search", ["props.md"]),
        ):
            with self.subTest(message=message):
                _, turn = self._after(message, reuse_evidence=True)
                self.assertEqual(turn.answer, "A reply.")
                self.assertEqual(turn.parameters["retrieval_mode"], mode)
                self.assertEqual(self._files(turn), files)


if __name__ == "__main__":
    unittest.main()
