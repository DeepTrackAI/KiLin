"""Regression tests for documentary operands, not retrieval ranking."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import json
from pathlib import Path
import unittest
from unittest.mock import Mock

from kilin._document_resolution import (
    DocumentResolution, DocumentResolutionError, recorded_operands,
    resolve_documents,
)
from kilin.tools import EarlierTurn, ToolRequest


class TestDocumentResolution(unittest.TestCase):
    """Distinguish a project-wide request from an unresolved operand."""

    def setUp(self):
        self.a, self.b, self.c = map(Path, ("A.pdf", "B.pdf", "C.pdf"))
        self.known = (self.a, self.b, self.c)
        self.earlier = (EarlierTurn(1, "Read A.pdf", (self.a,)),)
        self.router = Mock(return_value="ALL")

    def decide(self, question, *, earlier=None, **options):
        """Resolve original wording, not the misleading search text."""
        return resolve_documents(
            ToolRequest(question, "Read every source including A.pdf.",
                        earlier=self.earlier if earlier is None else earlier),
            self.router, self.known, **options,
        )

    def test_standalone_topical_pronoun_is_not_an_earlier_operand(self):
        for question in (
            "What is computational memory capacity, and what is it used "
            "to study?",
            "What is optical trapping and how does it work?",
            "Is it possible to measure diffusion?",
        ):
            with self.subTest(question=question):
                decision = self.decide(question, earlier=())
                self.assertEqual(decision.status, "project")
                self.assertEqual(decision.paths, ())
        for question in ("Explain it.", "What are its limitations?",
                         "Summarize that paper."):
            with self.subTest(question=question):
                self.assertEqual(self.decide(
                    question, earlier=(),
                ).status, "unresolved")
        self.router.assert_not_called()

    def test_comparison_operands_and_formatting(self):
        """Result pronouns do not add candidates; operand pronouns do."""
        cases = (
            ("Compare B.pdf and C.pdf. Present it as a table.",
             "restricted", (self.b, self.c)),
            ("Compare B.pdf with it.", "restricted", (self.a, self.b)),
            ("Compare B.pdf with all other candidates.",
             "preferred", (self.b,)),
            ("Compare strengths and weaknesses within B.pdf.",
             "restricted", (self.b,)),
            ("Compare B.pdf with the same criteria as before.",
             "restricted", (self.b,)),
        )
        for question, status, paths in cases:
            with self.subTest(question=question):
                decision = self.decide(question)
                self.assertEqual((decision.status, decision.paths),
                                 (status, paths))
                self.assertEqual(decision.scope().paths, paths)
        self.router.assert_not_called()

    def test_unresolved_operands_never_authorize_project_scope(self):
        for question in (
            "Compare B.pdf with unknown.pdf.",
            "How does it compare with the 2017 paper?",
            "Read missing.pdf.",
            "Compare B.pdf and C.pdf against an unknown article.",
        ):
            with self.subTest(question=question):
                decision = self.decide(question)
                self.assertEqual(decision.status, "unresolved")
                with self.assertRaises(DocumentResolutionError):
                    decision.scope()
        self.router.assert_not_called()

    def test_ambiguity_precedes_availability_filtering(self):
        prior = (EarlierTurn(
            1, "Compare A.pdf and B.pdf", (self.b,) * 8,
        ),)
        for selected in (self.known, (self.b, self.c)):
            decision = self.decide(
                "Explain that paper.", earlier=prior, selected=selected,
            )
            self.assertEqual(decision.status, "ambiguous")
            self.assertEqual(decision.paths, (self.a, self.b))
        self.router.assert_not_called()

    def test_follow_up_to_recorded_comparison_preserves_both_operands(self):
        record = DocumentResolution("restricted", (self.a, self.b)).record()
        earlier = (EarlierTurn(
            1, "Compare A.pdf and B.pdf.", (self.a, self.c),
            source_resolution=record,
        ),)
        for question in (
            "Summarize that comparison as two differences and one shared "
            "principle. Attribute each claim to its physical paper.",
            "Summarize the previous comparison.",
            "Compare both papers.",
            "Explain those documents.",
        ):
            with self.subTest(question=question):
                decision = self.decide(question, earlier=earlier)
                self.assertEqual(decision.status, "restricted")
                self.assertEqual(decision.scope().paths, (self.a, self.b))
                self.assertEqual(decision.antecedents, (1,))
        self.router.assert_not_called()

    def test_recorded_set_is_not_a_single_operand(self):
        record = DocumentResolution("restricted", (self.a, self.b)).record()
        earlier = (EarlierTurn(
            1, "Compare A.pdf and B.pdf.", source_resolution=record,
        ),)
        for question in (
            "Explain that paper.", "Compare C.pdf with that paper.",
        ):
            with self.subTest(question=question):
                decision = self.decide(question, earlier=earlier)
                self.assertEqual(decision.status, "ambiguous")
                self.assertEqual(decision.paths, (self.a, self.b))
        self.router.assert_not_called()

    def test_set_follow_up_requires_resolved_history(self):
        for earlier in (
            (),
            (EarlierTurn(1, "Find evidence.", (self.a, self.b)),),
            (EarlierTurn(1, "Compare A.pdf and B.pdf.", source_resolution={
                "status": "ambiguous", "paths": ["A.pdf", "B.pdf"],
            }),),
            (EarlierTurn(1, "Compare A.pdf and B.pdf.", source_resolution={
                "status": "restricted", "paths": ["A.pdf", "../B.pdf"],
            }),),
        ):
            with self.subTest(earlier=earlier):
                decision = self.decide(
                    "Summarize that comparison.", earlier=earlier,
                )
                self.assertIn(decision.status, ("ambiguous", "unresolved"))
                with self.assertRaises(DocumentResolutionError):
                    decision.scope()
        self.router.assert_not_called()

    def test_set_follow_up_revalidates_all_operands(self):
        record = DocumentResolution("restricted", (self.a, self.b)).record()
        earlier = (EarlierTurn(
            1, "Compare A.pdf and B.pdf.", source_resolution=record,
        ),)
        for options in ({"selected": (self.a, self.c)},
                        {"eligible": (self.a, self.c)}):
            decision = self.decide(
                "Summarize that comparison.", earlier=earlier, **options,
            )
            self.assertEqual(decision.status, "unavailable")
            self.assertEqual(decision.paths, (self.a, self.b))
            self.assertEqual(decision.antecedents, (1,))
            with self.assertRaises(DocumentResolutionError):
                decision.scope()
        self.router.assert_not_called()

    def test_explicit_scope_precedes_historical_set(self):
        record = DocumentResolution("restricted", (self.a, self.b)).record()
        earlier = (EarlierTurn(
            1, "Compare A.pdf and B.pdf.", source_resolution=record,
        ),)
        for question, status, paths in (
            ("Compare all papers.", "project", ()),
            ("Summarize that comparison across all papers.", "project", ()),
            ("Read C.pdf about that comparison.", "restricted", (self.c,)),
            ("Compare both papers with a different paper.", "unresolved",
             (self.a, self.b)),
        ):
            with self.subTest(question=question):
                decision = self.decide(question, earlier=earlier)
                self.assertEqual((decision.status, decision.paths),
                                 (status, paths))
        self.router.assert_not_called()

    def test_plural_reference_does_not_invent_missing_operands(self):
        record = DocumentResolution("restricted", self.known).record()
        earlier = (EarlierTurn(1, "Read sources.",
                               source_resolution=record),)
        decision = self.decide("Compare both papers.", earlier=earlier)
        self.assertEqual(decision.status, "unresolved")
        single = DocumentResolution("restricted", (self.a,)).record()
        for earlier in (
            (),
            self.earlier,
            (EarlierTurn(1, "Read A.pdf", source_resolution=single),),
        ):
            with self.subTest(earlier=earlier):
                decision = self.decide("Compare both papers.",
                                       earlier=earlier)
                self.assertEqual(decision.status, "project")
        self.router.assert_not_called()

    def test_legacy_partial_comparison_is_not_a_single_antecedent(self):
        prior = (EarlierTurn(
            1, "Compare A.pdf with the 2017 paper", (self.a,),
        ),)
        decision = self.decide("Explain that paper.", earlier=prior)
        self.assertEqual(decision.status, "unresolved")
        self.router.assert_not_called()

    def test_linked_antecedent_precedes_incidental_latest_turn(self):
        prior = (
            EarlierTurn(2, "Read C.pdf", (self.c,), linked=False),
            EarlierTurn(1, "Read A.pdf", (self.a,), linked=True),
        )
        decision = self.decide("Explain that paper.", earlier=prior)
        self.assertEqual(decision.paths, (self.a,))
        self.assertEqual(decision.antecedents, (1,))

    def test_persisted_operands_revalidated_not_inferred_from_evidence(self):
        saved = DocumentResolution("restricted", (self.a,), "explicit")
        record = json.loads(json.dumps(saved.record(
            revision=3, index_generation="a" * 64,
        )))
        self.assertEqual(recorded_operands(record), (self.a,))
        earlier = (EarlierTurn(
            1, "Summarize it", (self.b,), source_resolution=record,
        ),)
        decision = self.decide("Explain that paper.", earlier=earlier)
        self.assertEqual(decision.paths, (self.a,))
        for options in ({"selected": (self.b, self.c)},
                        {"eligible": (self.b, self.c)}):
            decision = self.decide("Explain that paper.", earlier=earlier,
                                   **options)
            self.assertEqual(decision.status, "unavailable")
            with self.assertRaises(DocumentResolutionError):
                decision.scope()

    def test_invalid_or_negative_saved_record_is_not_an_operand(self):
        for record in (
            {"status": "restricted", "paths": ["../A.pdf"]},
            {"status": "restricted", "paths": ["A.pdf", "A.pdf"]},
            {"status": "restricted", "paths": "A.pdf"},
            {"status": "unresolved", "paths": ["A.pdf"]},
            {"status": "preferred", "paths": ["A.pdf"]},
        ):
            with self.subTest(record=record):
                self.assertEqual(recorded_operands(record), ())
                earlier = (EarlierTurn(
                    1, "Read A.pdf", (self.a,), source_resolution=record,
                ),)
                decision = self.decide("Explain that paper.", earlier=earlier)
                self.assertEqual(decision.status, "unresolved")

    def test_separate_same_basename_mentions_are_not_two_operands(self):
        left, right = Path("left/notes.pdf"), Path("right/notes.pdf")
        self.known = (left, right, self.a)
        decision = self.decide("Compare notes.pdf with A.pdf.")
        self.assertEqual(decision.status, "ambiguous")
        decision = self.decide(
            "Compare left/notes.pdf and right/notes.pdf."
        )
        self.assertEqual((decision.status, decision.paths),
                         ("restricted", (left, right)))

    def test_ambiguous_description_and_independent_operand(self):
        cards = {
            self.a: {"title": "Experiment A", "year": "2017"},
            self.b: {"title": "Experiment B", "year": "2017"},
            self.c: {"title": "Experiment C", "year": "2021"},
        }
        decision = self.decide("Compare C.pdf with the 2017 paper.",
                               cards=cards)
        self.assertEqual(decision.status, "ambiguous")
        decision = self.decide("Compare B.pdf with the 2021 paper.",
                               cards=cards)
        self.assertEqual((decision.status, decision.paths),
                         ("restricted", (self.b, self.c)))

    def test_output_revision_and_explicit_all(self):
        self.assertEqual(self.decide("Make it shorter.").status,
                         "output_only")
        self.assertEqual(self.decide("Compare all papers.").scope().mode,
                         "project")
        self.router.assert_not_called()

    def test_malformed_router_reply_cannot_authorize_fallback(self):
        self.router.return_value = "SAME or ALL"
        decision = self.decide("Summarize the main findings.")
        self.assertEqual(decision.status, "unresolved")
        self.router.assert_called_once()

    def test_unicode_and_case_match_actual_identity(self):
        self.known = (Path("Ångström.PDF"), self.b)
        decision = self.decide("Read A\u030angstro\u0308m.pdf.")
        self.assertEqual(decision.paths, (self.known[0],))


if __name__ == "__main__":
    unittest.main()
