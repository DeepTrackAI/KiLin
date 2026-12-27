"""Unit tests for suggested questions about a project's own sources.

The model is a stub, so the tests check what the module does with its
reply: which words are kept in the saved pool, when the model is asked,
how fill-in questions are completed anew on every call, and that a project
without sources gets none.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import unittest.mock
from unittest.mock import Mock

from kilin.question_suggestions import (
    SUGGESTION_WORDS_FILE,
    Suggestion,
    SuggestionWords,
    ask_for_words,
    checked_words,
    fill_templates,
    question_suggestions,
    suggestion_files,
    suggestion_words,
    welcome_prompts,
)
from kilin.retrievals.source_cards import SourceCardIndex
from tests.kilin.tools._shared._support import chunk

TEMPLATES = (
    ("paper_overview", "Give me a short summary of {file}."),
    ("compare_sources", "Compare the methods of {file} and {file2}."),
    ("question_answering", "What do the papers say about {topic}?"),
    ("mention_listing", "Which papers mention {term}?"),
    ("project_inventory", "How many papers are in this project?"),
)
CHUNKS = (
    chunk("a1", "Variational autoencoders model MRI scans.", path="a.pdf"),
    chunk("a2", "We trained the autoencoders on MRI data.", path="a.pdf"),
    chunk("b1", "Sleep quality in older adults.", path="papers/b.pdf"),
)
REPLY = (
    "Here you are:\n"
    '{"themes": ["variational autoencoders", "quantum gravity"], '
    '"topics": ["variational autoencoders", "quantum gravity"], '
    '"terms": ["MRI", "fMRI"]}'
)


class TestFillingQuestions(unittest.TestCase):
    """Complete fill-in questions with files, topics, and terms."""

    def test_files_are_named_in_rank_order(self) -> None:
        """Order by folder depth and passages; name duplicates by path."""

        chunks = (*CHUNKS, chunk("c1", "Other copy.", path="other/b.pdf"))
        self.assertEqual(
            suggestion_files(chunks), ("a.pdf", "other/b.pdf", "papers/b.pdf")
        )

    def test_code_projects_name_only_code_files(self) -> None:
        """Name only files with code symbols when there are any."""

        readme = chunk("r1", "Read me.", path="README.md")
        code = replace(
            chunk("p1", "def f(): pass", path="pkg/f.py"), symbol="f"
        )
        self.assertEqual(suggestion_files((readme, readme, code)), ("f.py",))

    def test_document_projects_prefer_papers_over_code(self) -> None:
        """Literature questions name papers, even with code symbols."""

        readme = chunk("r1", "Overview", path="README.md")
        paper = chunk("d1", "Protein folding", path="papers/study.pdf")
        code = replace(
            chunk("c1", "def analyze(): pass", path="analyze.py"),
            symbol="analyze",
        )
        chunks = (readme, paper, code)
        self.assertEqual(suggestion_files(chunks), ("analyze.py",))
        self.assertEqual(
            suggestion_files(chunks, prefer_code=False), ("study.pdf",)
        )
        questions = question_suggestions(
            (("reference_check", "Check references of {file}."),),
            chunks,
            SuggestionWords((), ()),
            prefer_code=False,
        )
        self.assertEqual(
            questions[0].question, "Check references of study.pdf."
        )

    def test_templates_take_values_in_turn(self) -> None:
        """Name different files, and skip questions without a value."""

        words = SuggestionWords(("sleep quality",), ())
        questions = fill_templates(TEMPLATES, ("a.pdf", "b.pdf"), words)
        self.assertEqual(
            questions,
            [
                Suggestion(
                    "paper_overview", "Give me a short summary of a.pdf."
                ),
                Suggestion(
                    "compare_sources",
                    "Compare the methods of b.pdf and a.pdf.",
                ),
                Suggestion(
                    "question_answering",
                    "What do the papers say about sleep quality?",
                ),
                Suggestion(
                    "project_inventory", "How many papers are in this project?"
                ),
            ],
        )

    def test_variants_name_other_files_and_topics(self) -> None:
        """Write up to three different questions per template."""

        words = SuggestionWords(("sleep", "memory"), ())
        questions = fill_templates(
            TEMPLATES, ("a.pdf", "b.pdf", "c.pdf", "d.pdf"), words, 3
        )
        overviews = [
            item.question
            for item in questions
            if item.intent == "paper_overview"
        ]
        self.assertEqual(len(overviews), 3)
        self.assertEqual(len(set(overviews)), 3)
        topics = [
            item.question
            for item in questions
            if item.intent == "question_answering"
        ]
        self.assertEqual(len(topics), 2)
        inventory = [
            item for item in questions if item.intent == "project_inventory"
        ]
        self.assertEqual(len(inventory), 1)
        for item in questions:
            if item.intent == "compare_sources":
                first, second = item.question[23:-1].split(" and ")
                self.assertNotEqual(first, second)

    def test_comparison_needs_two_files(self) -> None:
        """Leave out a two-file question when there is one file."""

        questions = fill_templates(
            TEMPLATES[:2], ("a.pdf",), SuggestionWords((), ())
        )
        self.assertEqual(
            [item.intent for item in questions], ["paper_overview"]
        )


class TestModelWords(unittest.TestCase):
    """Read the model's reply and keep only words printed in the sources."""

    def test_reply_json_is_read_from_surrounding_text(self) -> None:
        """Find the JSON object even with words around it."""

        ask = Mock(return_value=REPLY)
        words = ask_for_words(CHUNKS, (), ask)
        self.assertEqual(
            words.topics, ("variational autoencoders", "quantum gravity")
        )
        self.assertEqual(words.terms, ("MRI", "fMRI"))
        self.assertEqual(
            words.themes, ("variational autoencoders", "quantum gravity")
        )
        system, prompt, tokens = ask.call_args.args
        self.assertIn("JSON", system)
        self.assertIn("- a.pdf: Variational autoencoders", prompt)
        self.assertGreater(tokens, 0)

    def test_card_describes_its_file(self) -> None:
        """Describe a file by its card's title and aim when it has one."""

        card = SimpleNamespace(
            path=Path("a.pdf"),
            metadata=(("title", "Deep generative MRI"),),
            statements=(SimpleNamespace(field="aim", text="Model scans."),),
        )
        ask = Mock(return_value="{}")
        ask_for_words(CHUNKS, (card,), ask)
        self.assertIn(
            "- a.pdf: Deep generative MRI Model scans.", ask.call_args.args[1]
        )

    def test_unusable_replies_give_no_words(self) -> None:
        """Treat prose, broken JSON, and wrong types as no words."""

        for reply in ("No JSON here.", "{broken", "{broken}", "[]",
                      '{"topics": "one"}'):
            with self.subTest(reply=reply):
                words = ask_for_words(CHUNKS, (), Mock(return_value=reply))
                self.assertEqual(words, SuggestionWords((), ()))

    def test_only_printed_words_are_kept(self) -> None:
        """Drop topics and terms that the sources do not contain."""

        words = checked_words(
            SuggestionWords(
                ("variational autoencoders", "quantum gravity"),
                ("MRI", "fMRI", "auto"),
            ),
            CHUNKS,
        )
        self.assertEqual(words.topics, ("variational autoencoders",))
        self.assertEqual(words.terms, ("MRI",))

    def test_topic_must_appear_as_a_phrase_in_one_passage(self) -> None:
        """Words in separate files cannot form a grounded topic."""

        chunks = (
            chunk("p", "We study protein folding.", path="folding.pdf"),
            chunk("d", "Nonlinear dynamics occurs.", path="motion.pdf"),
        )
        words = checked_words(
            SuggestionWords(
                ("protein dynamics", "protein folding", "not printed"),
                (),
                ("protein dynamics", "protein folding"),
            ),
            chunks,
        )
        self.assertEqual(words.topics, ("protein folding",))
        self.assertEqual(words.themes, ("protein folding",))

    def test_mixed_sources_check_words_in_relevant_files(self) -> None:
        """A topic printed only in code cannot ground a paper question."""

        paper = chunk("p", "Protein folding pathways.", path="study.pdf")
        script = replace(
            chunk("c", "Nonlinear dynamics analysis.", path="model.py"),
            symbol="analyze",
        )
        words = SuggestionWords(
            ("protein folding", "nonlinear dynamics"), (),
        )
        self.assertEqual(
            checked_words(
                words, (paper, script), prefer_code=False
            ).topics,
            ("protein folding",),
        )
        self.assertEqual(
            checked_words(words, (paper, script)).topics,
            ("nonlinear dynamics",),
        )
        ask = Mock(return_value="{}")
        ask_for_words(
            (paper, script), (), ask, prefer_code=False
        )
        prompt = ask.call_args.args[1]
        self.assertIn("study.pdf", prompt)
        self.assertNotIn("model.py", prompt)

    def test_one_theme_instead_of_a_list_is_read(self) -> None:
        """Read a single "theme" when a model writes no list."""

        ask = Mock(return_value='{"theme": "MRI", "topics": [], "terms": []}')
        self.assertEqual(ask_for_words(CHUNKS, (), ask).themes, ("MRI",))

    def test_themes_are_checked_and_spelled_as_printed(self) -> None:
        """Keep short printed single themes in the sources' spelling."""

        chunks = (chunk("x", "We study Alzheimer's disease and resilience."),)
        themes = (
            "alzheimer's disease and resilience",
            "disease, resilience",
            "quantum gravity",
            "study of alzheimer's disease resilience",
            "alzheimer's disease",
            "resilience",
            "disease",
            "study",
        )
        words = checked_words(SuggestionWords((), (), themes), chunks)
        self.assertEqual(
            words.themes, ("Alzheimer's disease", "resilience", "disease")
        )

    def test_topics_are_spelled_as_printed(self) -> None:
        """Keep a name's capital and lower-case an ordinary word."""

        chunks = (chunk("x", "We study Alzheimer's disease. Disease varies."),)
        words = checked_words(
            SuggestionWords(("alzheimer's Disease",), ("a.pdf",)), chunks
        )
        self.assertEqual(words.topics, ("Alzheimer's disease",))
        chunks = (chunk("y", "We count T cells. A T cell enters; a t-test."),)
        words = checked_words(SuggestionWords(("t cell entry",), ()), chunks)
        self.assertEqual(words.topics, ())
        words = checked_words(SuggestionWords(("t cell",), ()), chunks)
        self.assertEqual(words.topics, ("T cell",))

    def test_code_is_described_by_the_names_it_defines(self) -> None:
        """The model can pick functions as terms, each name once."""

        chunks = tuple(
            replace(chunk(f"c{number}", "Load the data.", path="load.py"),
                    symbol=symbol)
            for number, symbol in enumerate(
                ("Loader", "Loader.read", "Loader", None)
            )
        )
        ask = Mock(return_value="{}")
        ask_for_words(chunks, (), ask)
        self.assertIn(
            "- load.py: defines Loader, Loader.read. Load the data.",
            ask.call_args.args[1],
        )

    def test_a_bibliography_alone_has_no_topics(self) -> None:
        """A list of references says little about the papers of a project."""

        chunks = (chunk("b", "@article{one, title={One}}", path="refs.bib"),)
        ask = Mock()
        self.assertEqual(ask_for_words(chunks, (), ask, prefer_code=False),
                         SuggestionWords((), ()))
        ask.assert_not_called()


class TestWordPool(unittest.TestCase):
    """Pick the pool once, save it, and reuse it until the sources change."""

    def setUp(self) -> None:
        """Create an empty index folder."""

        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.indexes = Path(temporary.name)

    def _pool(self, ask: object, model: str = "small") -> SuggestionWords:
        """Return the pool for the test sources."""

        return suggestion_words(self.indexes, CHUNKS, (), ask, model)

    def test_model_words_are_checked_and_saved(self) -> None:
        """Ask once; later calls read the saved pool."""

        ask = Mock(return_value=REPLY)
        pool = self._pool(ask)
        self.assertEqual(pool.topics, ("variational autoencoders",))
        self.assertEqual(pool.terms, ("MRI",))
        self.assertEqual(self._pool(ask), pool)
        ask.assert_called_once()
        self.assertEqual(pool.themes, ("variational autoencoders",))
        saved = json.loads((self.indexes / SUGGESTION_WORDS_FILE).read_text())
        self.assertEqual(saved["topics"], ["variational autoencoders"])
        self.assertEqual(saved["themes"], ["variational autoencoders"])

    def test_model_free_read_does_not_create_an_empty_pool(self) -> None:
        """Reading without a model must not prevent later generation."""

        ask = Mock(return_value=REPLY)
        self.assertEqual(self._pool(None), SuggestionWords((), ()))
        self.assertTrue(self._pool(ask).topics)
        ask.assert_called_once()
        self.assertTrue(self._pool(None).topics)

    def test_another_model_picks_again(self) -> None:
        """Ask again when the model changes."""

        ask = Mock(return_value=REPLY)
        self._pool(ask, "small")
        self._pool(ask, "other")
        self.assertEqual(ask.call_count, 2)

    def test_without_a_model_the_pool_is_empty_and_not_saved(self) -> None:
        """Save nothing without a model, or after it fails."""

        for ask in (None, Mock(side_effect=RuntimeError("not loaded"))):
            with self.subTest(ask=ask):
                self.assertEqual(self._pool(ask), SuggestionWords((), ()))
                self.assertFalse(
                    (self.indexes / SUGGESTION_WORDS_FILE).exists()
                )

    def test_damaged_saved_file_is_picked_again(self) -> None:
        """Ignore a saved file that cannot be read."""

        (self.indexes / SUGGESTION_WORDS_FILE).write_text("not json")
        ask = Mock(return_value=REPLY)
        self.assertTrue(self._pool(ask).topics)
        ask.assert_called_once()

    def test_no_sources_need_no_model(self) -> None:
        """Return an empty pool without asking for a project without files."""

        ask = Mock(return_value=REPLY)
        self.assertEqual(
            suggestion_words(self.indexes, (), (), ask, "m"),
            SuggestionWords((), ()),
        )
        ask.assert_not_called()

    def test_model_reads_the_first_files_and_a_fixed_mix(self) -> None:
        """Show the first files and a mix that depends on the files alone."""

        def read(chunks):
            ask = Mock(return_value="{}")
            ask_for_words(chunks, (), ask)
            return re.findall(r"(?m)^- ([^:]+): ", ask.call_args.args[1])

        chunks = [chunk("own", "My draft.", path="draft.pdf")] + [
            chunk(f"r{n}", f"Paper {n}.", path=f"refs/r{n:02d}.pdf")
            for n in range(40)
        ]
        names = read(chunks)
        self.assertEqual(len(names), 12)
        self.assertEqual(names[0], "draft.pdf")
        # The same files again, in whatever order they were indexed.
        self.assertEqual(read(chunks), names)
        self.assertEqual(read(chunks[::-1]), names)
        # A mix from the whole list rather than its beginning, and one file
        # more changes at most one of them.
        self.assertGreater(max(int(name[1:3]) for name in names[1:]), 20)
        more = read(chunks + [chunk("n", "New.", path="refs/r99.pdf")])
        self.assertGreaterEqual(len(set(more) & set(names)), 11)

    def test_model_reads_every_file_of_a_small_project(self) -> None:
        """Keep the ranked order when no file has to be left out."""

        chunks = [chunk(f"c{n}", f"Paper {n}.", path=f"p{n}.pdf")
                  for n in range(12)]
        ask = Mock(return_value="{}")
        ask_for_words(chunks, (), ask, prefer_code=False)
        self.assertEqual(
            re.findall(r"(?m)^- (p\d+)\.pdf: ", ask.call_args.args[1]),
            sorted(f"p{n}" for n in range(12)),
        )

    def test_a_pool_that_cannot_be_saved_is_used(self) -> None:
        """A full disk costs a second model call, not the questions."""

        with unittest.mock.patch(
            "kilin.question_suggestions.atomic_write_text",
            side_effect=OSError("disk is full"),
        ):
            words = self._pool(Mock(return_value=REPLY))
        self.assertEqual(words.topics, ("variational autoencoders",))
        self.assertFalse((self.indexes / SUGGESTION_WORDS_FILE).exists())


class TestFreshQuestions(unittest.TestCase):
    """Write new questions from the pool on every call, without a model."""

    WORDS = SuggestionWords(("sleep", "memory", "attention"), ("MRI",))

    def test_questions_change_between_calls(self) -> None:
        """Name other files and topics from one call to the next."""

        chunks = [
            chunk(f"c{n}", "sleep memory attention MRI", path=f"p{n}.pdf")
            for n in range(10)
        ]
        rng = random.Random(0)
        seen = {
            item.question
            for _ in range(20)
            for item in question_suggestions(
                TEMPLATES, chunks, self.WORDS, rng
            )
            if item.intent == "paper_overview"
        }
        self.assertGreater(len(seen), 5)

    def test_without_words_only_file_questions_are_written(self) -> None:
        """Leave out questions that need a topic or term."""

        questions = question_suggestions(
            TEMPLATES, CHUNKS, SuggestionWords((), ())
        )
        intents = {item.intent for item in questions}
        self.assertEqual(
            intents,
            {"paper_overview", "compare_sources", "project_inventory"},
        )

    def test_no_sources_or_templates_give_no_questions(self) -> None:
        """Leave the fixed suggestions to the caller when nothing fits."""

        self.assertEqual(question_suggestions(TEMPLATES, (), self.WORDS), [])
        self.assertEqual(question_suggestions((), CHUNKS, self.WORDS), [])


class TestWelcomePrompts(unittest.TestCase):
    """Write welcome headings from the same pool, without a model."""

    WELCOME = (
        "What would you like to know about {topic}?",
        "Which finding in {file} should we look at first?",
        "Where should we start: {file} or {file2}?",
    )

    def test_headings_name_the_sources(self) -> None:
        """Fill one heading per template with the project's values."""

        words = SuggestionWords(("sleep quality",), ())
        headings = welcome_prompts(self.WELCOME, CHUNKS, words)
        self.assertEqual(len(headings), 3)
        self.assertIn(
            "What would you like to know about sleep quality?", headings
        )
        self.assertTrue(all("{" not in text for text in headings))

    def test_headings_change_between_calls(self) -> None:
        """Name other topics from one call to the next."""

        words = SuggestionWords(("sleep", "memory", "attention"), ())
        rng = random.Random(0)
        seen = {
            welcome_prompts(self.WELCOME[:1], CHUNKS, words, rng)[0]
            for _ in range(20)
        }
        self.assertEqual(len(seen), 3)

    def test_theme_heading_covers_the_whole_collection(self) -> None:
        """Name the collection's theme, not one file or topic."""

        words = SuggestionWords(("sleep",), (), ("memory in aging",))
        self.assertEqual(
            welcome_prompts(
                ("What would you like to understand about {theme}?",),
                CHUNKS,
                words,
            ),
            ["What would you like to understand about memory in aging?"],
        )
        self.assertEqual(
            welcome_prompts(
                ("About {theme}?",), CHUNKS, SuggestionWords((), ())
            ),
            [],
        )

    def test_headings_take_turns_naming_each_theme(self) -> None:
        """Show another theme in other chats, from the same saved pool."""

        words = SuggestionWords((), (), ("memory", "sleep", "aging"))
        seen = {
            welcome_prompts(
                ("About {theme}?",), CHUNKS, words, random.Random(seed)
            )[0]
            for seed in range(20)
        }
        self.assertEqual(
            seen, {"About memory?", "About sleep?", "About aging?"}
        )

    def test_unfillable_headings_are_left_out(self) -> None:
        """Without words or sources, leave the fixed headings to the caller."""

        headings = welcome_prompts(
            self.WELCOME, CHUNKS, SuggestionWords((), ())
        )
        self.assertNotIn(
            "What would you like to know about {topic}?", headings
        )
        self.assertEqual(len(headings), 2)
        self.assertEqual(
            welcome_prompts(self.WELCOME, (), SuggestionWords(("x",), ())),
            [],
        )
        self.assertEqual(
            welcome_prompts((), CHUNKS, SuggestionWords((), ())), []
        )


class TestSessionPool(unittest.TestCase):
    """Keep the pool in memory until the session's passages change."""

    def test_pool_is_loaded_once_per_set_of_passages(self) -> None:
        """Pick the pool once, then only after the sources change."""

        from kilin import rag

        session = SimpleNamespace(
            _closed=False,
            _suggestion_pool=None,
            chunks=list(CHUNKS),
            source_cards=SourceCardIndex(()),
            project=SimpleNamespace(
                indexes=Path("/unused"),
                profile=SimpleNamespace(type_id="literature"),
            ),
            _ask_router=Mock(),
            router_model="small",
            _behavior_config=lambda: SimpleNamespace(
                suggestion_templates=TEMPLATES,
                suggestions=("Fixed?",),
            ),
        )
        session._suggestion_words = (
            lambda **kwargs: rag.RAGSession._suggestion_words(
                session, **kwargs
            )
        )
        words = SuggestionWords(("sleep quality",), ("MRI",))
        with (
            unittest.mock.patch.object(
                rag, "suggestion_words", return_value=words
            ) as pick,
            unittest.mock.patch.object(
                rag, "project_type",
                return_value=SimpleNamespace(suggestions=("Fixed?",)),
            ),
        ):
            first = rag.RAGSession.question_suggestions(session)
            rag.RAGSession.question_suggestions(session)
            self.assertEqual(pick.call_count, 1)
            session.chunks = list(CHUNKS)
            rag.RAGSession.question_suggestions(session)
            self.assertEqual(pick.call_count, 2)
            session.router_model = "another-model"
            rag.RAGSession.question_suggestions(session)
            self.assertEqual(pick.call_count, 3)
        self.assertIn(
            "What do the papers say about sleep quality?",
            [item.question for item in first],
        )

    def test_welcome_uses_the_pool_unless_the_user_set_headings(self) -> None:
        """Share the pool, and keep headings the user wrote in Settings."""

        from kilin import rag

        packaged = SimpleNamespace(
            welcome_prompts=("Fixed heading?",),
            suggestions=("Fixed?",),
        )
        config = SimpleNamespace(
            welcome_prompts=("Fixed heading?",),
            welcome_templates=("What about {topic}?",),
            suggestion_templates=TEMPLATES,
            suggestions=("Fixed?",),
        )
        session = SimpleNamespace(
            _closed=False,
            _suggestion_pool=None,
            chunks=list(CHUNKS),
            source_cards=SourceCardIndex(()),
            project=SimpleNamespace(
                indexes=Path("/unused"),
                profile=SimpleNamespace(type_id="literature"),
            ),
            _ask_router=Mock(),
            router_model="small",
            _behavior_config=lambda: config,
        )
        session._suggestion_words = (
            lambda **kwargs: rag.RAGSession._suggestion_words(
                session, **kwargs
            )
        )
        words = SuggestionWords(("sleep quality",), ())
        with (
            unittest.mock.patch.object(
                rag, "suggestion_words", return_value=words
            ) as pick,
            unittest.mock.patch.object(
                rag, "project_type", return_value=packaged
            ),
        ):
            self.assertEqual(
                rag.RAGSession.welcome_prompts(session),
                ["What about sleep quality?"],
            )
            rag.RAGSession.question_suggestions(session)
            self.assertEqual(pick.call_count, 1)
            config.welcome_prompts = ("My own heading?",)
            self.assertEqual(rag.RAGSession.welcome_prompts(session), [])

    def test_custom_questions_and_empty_templates_never_generate(self) -> None:
        """Keep user settings and avoid an unused model request."""

        from kilin import rag

        config = SimpleNamespace(
            suggestion_templates=TEMPLATES,
            suggestions=("My question?",),
            welcome_prompts=(),
            welcome_templates=(),
        )
        session = SimpleNamespace(
            _closed=False,
            chunks=list(CHUNKS),
            project=SimpleNamespace(
                profile=SimpleNamespace(type_id="literature")
            ),
            _behavior_config=lambda: config,
            _suggestion_words=Mock(),
        )
        with unittest.mock.patch.object(
            rag,
            "project_type",
            return_value=SimpleNamespace(suggestions=("Fixed?",)),
        ):
            self.assertEqual(rag.RAGSession.question_suggestions(session), [])
            config.suggestions = ("Fixed?",)
            config.suggestion_templates = ()
            self.assertEqual(rag.RAGSession.question_suggestions(session), [])
        session._suggestion_words.assert_not_called()

    def test_non_generating_read_is_not_cached(self) -> None:
        """An empty GUI read may be followed by explicit generation."""

        from kilin import rag

        session = SimpleNamespace(
            chunks=list(CHUNKS),
            source_cards=SourceCardIndex(()),
            project=SimpleNamespace(
                indexes=Path("/unused"),
                profile=SimpleNamespace(type_id="literature"),
            ),
            _suggestion_pool=None,
            _ask_router=Mock(),
            router_model="small",
        )
        words = SuggestionWords(("sleep quality",), ())
        with unittest.mock.patch.object(
            rag, "suggestion_words", side_effect=[
                SuggestionWords((), ()), words,
            ]
        ) as pick:
            self.assertEqual(
                rag.RAGSession._suggestion_words(session, generate=False),
                SuggestionWords((), ()),
            )
            self.assertEqual(
                rag.RAGSession._suggestion_words(session), words
            )
            self.assertIsNone(pick.call_args_list[0].args[3])
            self.assertIsNotNone(pick.call_args_list[1].args[3])


if __name__ == "__main__":
    unittest.main()
