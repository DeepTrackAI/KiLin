"""Verify author policy propagation through shared document selection.

Explicit files, card descriptions and earlier evidence remain available
when author-prefix inference is disabled.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
import unittest
from unittest.mock import Mock

from kilin.tools._contract import EarlierTurn, ToolRequest
from kilin.tools._shared.choose_document import (
    document_scope as resolve_scope, earlier_file,
)

def document_scope(*args, **kwargs):
    """Express positive typed scopes in the legacy assertion notation."""
    decision = resolve_scope(*args, **kwargs)
    if decision.status == "project":
        return [], None
    if decision.status == "restricted":
        return list(decision.paths), decision.reason
    raise AssertionError(f"Unexpected negative decision: {decision}")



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
            earlier_file(request, self.sources, set(self.sources)),
            (self.doc, "named in turn 1"),
        )
        self.assertEqual(
            earlier_file(request, self.sources, set(self.sources),
                         authors=False),
            (self.code, "the file discussed in turn 1"),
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
