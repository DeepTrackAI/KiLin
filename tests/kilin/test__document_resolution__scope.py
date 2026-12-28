"""Test which documents a request means, also after earlier turns.

Check names, descriptions, pronouns and words for one or several documents,
and requests about code, where names of authors do not count.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
import unittest
from unittest.mock import Mock

from kilin._document_resolution import resolve_documents
from kilin.tools import EarlierTurn, ToolRequest


def document_scope(request, router, sources, cards=None, **options):
    """Return the documents of a decision, none for all, and the reason."""

    decision = resolve_documents(
        request, router, sources, cards=cards, **options,
    )
    if decision.status == "project":
        return [], None
    if decision.status == "restricted":
        return list(decision.paths), decision.reason
    raise AssertionError(f"Unexpected negative decision: {decision}")


SOURCES = [Path("tiunn26braph2.pdf"), Path("patil25deep.pdf")]
EARLIER = (EarlierTurn(1, "Summarize the BRAPH 2 article.",
                       paths=(Path("tiunn26braph2.pdf"),) * 4),)


class TestDocumentScopeWording(unittest.TestCase):
    """Words, names and descriptions in the question."""

    def _scope(self, question, reply="ALL"):
        router = Mock(return_value=reply)
        scope, _ = document_scope(
            ToolRequest(question, question, earlier=EARLIER), router,
            SOURCES,
        )
        return scope, router

    def test_words_for_one_document_mean_the_earlier_file(self):
        for question in ("What are its main limitations?",
                         "What kind of measurements does that study "
                         "analyze?"):
            with self.subTest(question=question):
                scope, router = self._scope(question)
                self.assertEqual(scope, [Path("tiunn26braph2.pdf")])
                router.assert_not_called()

    def test_words_for_several_documents_mean_the_project(self):
        for question in ("Which of these articles mention BRAPH?",
                         "Compare its methods with the other papers.",
                         "Summarize all of them."):
            with self.subTest(question=question):
                scope, router = self._scope(question, reply="SAME")
                self.assertEqual(scope, [])
                router.assert_not_called()

    def test_other_requests_ask_the_router(self):
        scope, router = self._scope("Summarize the main findings.",
                                    reply="SAME")
        self.assertEqual(scope, [Path("tiunn26braph2.pdf")])
        router.assert_called_once()

    def test_described_documents_resolve_through_cards(self):
        sources = [*SOURCES, Path("mijalkov17braph.pdf")]
        cards = {
            Path("mijalkov17braph.pdf"): {"title": "BRAPH: graph software",
                                          "year": "2017"},
            Path("tiunn26braph2.pdf"): {"title": "BRAPH 2: a framework",
                                        "year": "2026"},
            Path("patil25deep.pdf"): {"title": "Deep learning of spectra",
                                      "year": "2025"},
        }
        router = Mock(return_value="ALL")
        cases = (
            # "it" keeps the earlier file next to the described one.
            ("How does it compare with the 2017 paper?",
             [Path("tiunn26braph2.pdf"), Path("mijalkov17braph.pdf")]),
            ("How does BRAPH 2 differ from the earlier BRAPH framework?",
             [Path("tiunn26braph2.pdf"),
              Path("mijalkov17braph.pdf")]),
        )
        for question, expected in cases:
            with self.subTest(question=question):
                scope, why = document_scope(
                    ToolRequest(question, question, earlier=EARLIER),
                    router, sources, cards,
                )
                self.assertEqual(scope, expected)
                self.assertEqual(why, "described in the question")
        router.assert_not_called()
        # Without cards, descriptions are not resolved.
        decision = resolve_documents(
            ToolRequest("Summarize the 2017 paper.",
                        "Summarize the 2017 paper.", earlier=EARLIER),
            router, sources,
        )
        self.assertEqual(decision.status, "unresolved")

    def test_unresolved_comparison_does_not_narrow_to_one_paper(self):
        sources = [Path("mijalkov17braph.pdf"),
                   Path("tiunn26braph2.pdf")]
        cards = {
            sources[0]: {"title": "BRAPH: graph software", "year": "2017"},
            sources[1]: {"title": "BRAPH 2: a framework", "year": "2026"},
        }
        router = Mock(return_value="SAME")
        for question in (
            "Compare these articles with the 2017 paper.",
            "How does the 2017 paper differ from an unrelated study?",
            "Compare mijalkov17braph.pdf with an unknown article.",
        ):
            with self.subTest(question=question):
                decision = resolve_documents(
                    ToolRequest(question, question), router, sources,
                    cards=cards,
                )
                self.assertEqual(decision.status, "unresolved")
        router.assert_not_called()
        # "All" modifies functions here, not the document scope.
        focused = "List all functions in mijalkov17braph.pdf."
        self.assertEqual(
            document_scope(ToolRequest(focused, focused), router,
                           sources, cards),
            ([sources[0]], "named in the question"),
        )
        single = "Summarize the 2017 paper."
        self.assertEqual(
            document_scope(ToolRequest(single, single), router,
                           sources, cards),
            ([sources[0]], "described in the question"),
        )

    def test_named_and_described_comparison_targets_are_combined(self):
        sources = [Path("patil25deep.pdf"), Path("tiunn26braph2.pdf")]
        cards = {
            sources[1]: {"title": "BRAPH 2: a framework", "year": "2026"},
        }
        question = "Compare patil25deep.pdf with the BRAPH2 paper."
        router = Mock()
        scope, why = document_scope(
            ToolRequest(question, question), router, sources, cards,
        )
        self.assertEqual(scope, sources)
        self.assertEqual(why, "named in the question")
        router.assert_not_called()

    def test_explicit_file_wins_over_earlier_its_reference(self):
        router = Mock(return_value="ALL")
        question = "Explain its methods in patil25deep.pdf."
        scope, why = document_scope(
            ToolRequest(question, question, earlier=EARLIER),
            router, SOURCES,
        )
        self.assertEqual(
            (scope, why), ([Path("patil25deep.pdf")], "named in the question")
        )
        router.assert_not_called()

    def test_named_documents_and_no_earlier_file(self):
        router = Mock()
        scope, why = document_scope(
            ToolRequest("Its methods in patil25deep.pdf?", "x"), router,
            SOURCES,
        )
        self.assertEqual((scope, why),
                         ([Path("patil25deep.pdf")], "named in the question"))
        decision = resolve_documents(ToolRequest("Its methods?", "x"), router,
                                 SOURCES)
        self.assertEqual(decision.status, "unresolved")
        router.assert_not_called()


    def test_generic_file_words_do_not_limit_the_search(self):
        # Issue 156: "configuration file" is not docs/configuration.md.
        sources = [Path("docs/architecture.md"),
                   Path("docs/configuration.md"),
                   Path("docs/module_map.md")]
        router = Mock(return_value="ALL")
        question = ("Revise this section about the configuration file "
                    "(\\texttt{profile.ini}) and the architecture.")
        scope, why = document_scope(ToolRequest(question, question),
                                    router, sources)
        self.assertEqual((scope, why), ([], None))
        for question, expected in (
            ("Summarize docs/configuration.md.", [sources[1]]),
            ("Explain configuration.md.", [sources[1]]),
            ("Compare architecture.md and module_map.md.",
             [sources[0], sources[2]]),
        ):
            with self.subTest(question=question):
                scope, why = document_scope(
                    ToolRequest(question, question), router, sources,
                )
                self.assertEqual((scope, why),
                                 (expected, "named in the question"))
        router.assert_not_called()

    def test_code_words_do_not_limit_the_search(self):
        sources = [Path("kilin/chat.py"), Path("kilin/config.py")]
        router = Mock(return_value="ALL")
        for question, expected in (
            ("Which config file does the app read?", []),
            ("How does the chat window scroll?", []),
            ("What does the chat module do?", [sources[0]]),
        ):
            with self.subTest(question=question):
                scope, _ = document_scope(
                    ToolRequest(question, question), router, sources,
                )
                self.assertEqual(scope, expected)
        router.assert_not_called()


class TestDocumentScopeAuthors(unittest.TestCase):

    def setUp(self):
        self.code = Path("kilin/huggingface.py")
        self.doc = Path("docs/model2026_management.md")
        self.paper = Path("papers/smith2020.pdf")
        self.sources = [self.code, self.doc, self.paper]
        self.router = Mock(return_value="ALL")
        self.earlier = (EarlierTurn(
            1, "Explain how Model loads the files.", paths=(self.code,),
        ),)

    def test_current_scope_respects_author_policy(self):
        request = ToolRequest("Explain what Model says of the files.", "x")
        self.assertEqual(
            document_scope(request, self.router, self.sources),
            ([self.doc], "named in the question"),
        )
        self.assertEqual(
            document_scope(request, self.router, self.sources, authors=False),
            ([], None),
        )
        self.router.assert_not_called()

    def test_earlier_evidence_is_used_without_author_inference(self):
        request = ToolRequest("How does it handle errors?", "x",
                              earlier=self.earlier)
        self.assertEqual(
            document_scope(request, self.router, self.sources),
            ([self.doc], "named in turn 1"),
        )
        self.assertEqual(
            document_scope(request, self.router, self.sources, authors=False),
            ([self.code], "the file discussed in turn 1"),
        )
        self.router.assert_not_called()

    def test_comparison_respects_author_policy_in_earlier_turn(self):
        request = ToolRequest("Compare it with smith2020.pdf.", "x",
                              earlier=self.earlier)
        self.assertEqual(
            document_scope(request, self.router, self.sources, authors=False),
            ([self.code, self.paper], "named in the question"),
        )
        self.router.assert_not_called()

    def test_explicit_filename_and_described_paper_remain_available(self):
        cards = {self.paper: {"title": "Protein dynamics", "year": "2020"}}
        for question, expected, why in (
            ("Explain huggingface.py.", [self.code], "named in the question"),
            ("Summarize the 2020 paper.", [self.paper],
             "described in the question"),
        ):
            with self.subTest(question=question):
                self.assertEqual(
                    document_scope(ToolRequest(question, "x"), self.router,
                                   self.sources, cards, authors=False),
                    (expected, why),
                )
        self.router.assert_not_called()

    def test_explicit_earlier_file_wins_even_with_author_inference_disabled(
        self,
    ):
        earlier = (EarlierTurn(1, "Read model2026_management.md.",
                               paths=(self.code,)),)
        request = ToolRequest("Explain its contents.", "x", earlier=earlier)
        self.assertEqual(
            document_scope(request, self.router, self.sources, authors=False),
            ([self.doc], "named in turn 1"),
        )
        self.router.assert_not_called()

    def test_literature_default_is_preserved(self):
        request = ToolRequest("Summarize Smith's paper.", "x")
        self.assertEqual(
            document_scope(request, self.router, self.sources),
            ([self.paper], "named in the question"),
        )
        self.router.assert_not_called()


if __name__ == "__main__":
    unittest.main()
