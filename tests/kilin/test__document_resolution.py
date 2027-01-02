"""Test which documents a question means, before anything is searched."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import unittest
from unittest.mock import Mock

from kilin._document_resolution import (
    DocumentResolution, DocumentResolutionError, NamedFiles, files_to_read,
    named_files, recorded_operands, resolve_documents, role_notice,
    scope_notice,
)
from kilin.languages.en.document_names import STUDY_OF, STUDY_ON
from kilin.tools import EarlierTurn, ToolRequest
from tests.kilin.tools._shared._support import chunk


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

    def test_it_that_means_no_document_needs_no_earlier_one(self):
        """As the first question of a chat, with several files."""
        for question in (
            # "It" stands for nothing.
            "How long does it take to proof the dough?",
            "How often is it necessary to tune a harp?",
            "Why is it risky to weld near the tank?",
            "When is it too late to plant garlic?",
            "Which month makes it hard to sail north?",
            "Who says it is forbidden to camp here?",
            "What harm would it do to skip a dose?",
            "How come it's darker in the second photo?",
            "It rained all week. Which road was closed?",
            "What does it cost to rent a canoe?",
            "What's it like to fly a glider?",
            "Whose turn is it in round three?",
            "Where does it say that dogs are allowed?",
            # For a thing or for nothing, and not clearly for a document.
            "What does it cost?", "When does it rain?", "How does it work?",
            # "Its" belongs to a noun of the question.
            "How does a bat find its way?",
            "How does copper lose its shine?",
            "Which harbour moved its light?",
            "What gives rye bread its colour?",
            "What does LARCH use its cache for?",
            # Here, "that" begins a clause.
            "Is it true that one of the pumps failed?",
            "How do we know that work stopped in May?",
        ):
            with self.subTest(question=question):
                self.assertEqual(
                    self.decide(question, earlier=()).status, "project")
        self.router.assert_not_called()

    def test_reference_without_a_document_asks(self):
        """As the first question of a chat, with several files."""
        for question in (
            "Who wrote it?", "How old is it?", "How reliable is it?",
            "Who wrote it, and when?", "What is it about?",
            "When was it published?", "When was it written, please?",
            "Explain it in simple words.", "Can you please summarize it?",
            "Its main result?", "What are its limitations?",
            "What did its authors find?", "Who funded its authors?",
            "How good are its data?", "Which of its figures is the newest?",
            "What are some of its weak points?", "How do we cite its data?",
            "Explain that paper.", "What does that work show?",
            "How old is that one?", "Summarize the previous one.",
            "What does it conclude?", "What did it find?",
            "What does it recommend, please?", "Who is it by?",
            "Who was it written by?", "Which journal is it in?",
            "Which year is it from?", "What's it about?",
            "Who\u2019s it by", "What's its main result?",
        ):
            with self.subTest(question=question):
                self.assertEqual(
                    self.decide(question, earlier=()).status, "unresolved")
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
            # The file that is written is not one to read.
            ("Compare B.pdf and C.pdf and write the result to A.pdf.",
             "restricted", (self.b, self.c)),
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

    def test_comparison_with_one_known_document_is_no_single_antecedent(self):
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
            {"status": "ambiguous", "paths": ["A.pdf"]},
            {"status": "unavailable", "paths": ["A.pdf"]},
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


def _paths(*names):
    """Return relative source paths."""
    return tuple(Path(name) for name in names)


def _saved(status, *names):
    """Return a saved turn-level resolution record."""
    return DocumentResolution(status, _paths(*names)).record()


class _SystemTestCase(unittest.TestCase):
    """Exact KiLinSystemTests wording with its recorded histories.

    Questions, source lists and earlier turns are those of the 0.1.0b4
    replay of the 0.1.0b3 references. Earlier turns are listed newest
    first, as ``RAGSession._earlier_turns`` passes them.

    """

    def decide(self, question, known, earlier=(), reply="ALL", **options):
        """Resolve one question; return the decision and the router mock."""
        router = Mock(return_value=reply)
        decision = resolve_documents(
            ToolRequest(question, question, earlier=tuple(earlier)),
            router, known, **options,
        )
        return decision, router


# KiLinSystemTests 130 (source roles) and 190 (creative brainstorming).
_F130 = _paths("background.md", "paper_a.md", "paper_b.md", "paper_c.md",
               "shared_supplement.md", "supplement_a.md")
_T130 = EarlierTurn(
    1, "Explain the acquisition method in paper_a.md and its linked "
    "supplement.", _paths("paper_a.md", "supplement_a.md"),
    source_resolution=_saved("restricted", "paper_a.md"),
)
_F190 = _paths("constraints.md", "methods.md", "observations.md")
_T190 = EarlierTurn(
    1, "Design a feasible first experiment using the constraints in "
    "constraints.md and state a falsifying result.",
    _paths("constraints.md"),
    source_resolution=_saved("restricted", "constraints.md"),
)
_Q130_2 = ("What maintenance interval is reported for ALDER in the linked "
           "supplement?")


class TestMessages(_SystemTestCase):

    def test_refused_request_tells_what_to_do(self):
        known = _paths("a.pdf", "b/c.pdf", "d/c.pdf")
        for question, options, message in (
            ("Compare a.pdf with another paper.", {},
             "The comparison refers to a document that could not be "
             "identified. Please name the document(s) to use."),
            ("Read x.pdf.", {},
             "A named or described source could not be identified: x.pdf. "
             "Please name the document(s) to use."),
            ("Read c.pdf.", {},
             "A source mention identifies multiple files. Please specify the "
             "exact relative filename. Possible files: b/c.pdf, d/c.pdf."),
            ("Read a.pdf.", {"selected": known[1:]},
             "Source a.pdf is no longer selected. Re-select or name an "
             "available source."),
            ("Read a.pdf.", {"eligible": known[1:]},
             "Source a.pdf is not eligible for this operation. Re-select or "
             "name an available source."),
            ("Summarize that paper.", {"earlier": (
                EarlierTurn(1, "Read x.pdf."),)},
             "Turn 1 names a document that could not be identified. Please "
             "name the document(s) to use."),
            ("What do both papers say?", {"earlier": (EarlierTurn(
                1, "Compare them.", known, source_resolution=_saved(
                    "restricted", "a.pdf", "b/c.pdf", "d/c.pdf")),)},
             "The earlier turn is about another number of documents. Please "
             "name the document(s) to use."),
            ("Rewrite the previous answer.",
             {"earlier": (EarlierTurn(1, "Read a.pdf.", known[:1]),)},
             "This request concerns the previous answer, not sources."),
        ):
            with self.subTest(question=question):
                decision, _ = self.decide(question, known, **options)
                self.assertEqual(decision.message(), message)
                with self.assertRaises(DocumentResolutionError) as caught:
                    decision.scope()
                self.assertEqual(str(caught.exception), message)


class TestUnanchoredFollowUps(_SystemTestCase):
    """Router replies and explicit whole-project wording."""

    def test_different_document_is_found_by_search(self):
        """130 Q2 and 190 Q8: the router judged another document meant."""
        q7 = EarlierTurn(
            2, "Does the project evidence establish that quantum "
            "entanglement caused the improvement? Explain the limits.",
            source_resolution=_saved("project"),
        )
        for question, known, earlier in (
            (_Q130_2, _F130, (_T130,)),
            ("Suggest a different speculative research direction and label "
             "the assumptions that would need testing.", _F190,
             (q7, _T190)),
        ):
            with self.subTest(question=question):
                decision, router = self.decide(
                    question, known, earlier, reply="DIFFERENT",
                )
                self.assertEqual((decision.status, decision.paths),
                                 ("project", ()))
                self.assertEqual(decision.reason,
                                 "another document, found by search")
                self.assertEqual(decision.scope().mode, "project")
                router.assert_called_once()

    def test_same_keeps_the_document_and_unclear_replies_ask(self):
        for reply, status, paths in (
            ("SAME", "restricted", _paths("paper_a.md")),
            ("ALL", "project", ()),
            (" different\n", "project", ()),
            ("DIFFERENT DOCUMENT", "unresolved", ()),
            ("", "unresolved", ()),
        ):
            with self.subTest(reply=reply):
                decision, router = self.decide(
                    _Q130_2, _F130, (_T130,), reply=reply,
                )
                self.assertEqual((decision.status, decision.paths),
                                 (status, paths))
                router.assert_called_once()
        router = Mock(side_effect=RuntimeError("router unavailable"))
        decision = resolve_documents(
            ToolRequest(_Q130_2, _Q130_2, earlier=(_T130,)), router, _F130,
        )
        self.assertEqual((decision.status, decision.reason),
                         ("unresolved", "The document is unspecified."))

    def test_explicit_project_wording_needs_no_router(self):
        """190 Q7 and 180 Q1: the project evidence, not constraints.md."""
        for question in (
            "Does the project evidence establish that quantum entanglement "
            "caused the improvement? Explain the limits.",
            "What does the project evidence establish about ORCHID-17, and "
            "what remains unmeasured?",
            "Summarize this collection.",
        ):
            with self.subTest(question=question):
                decision, router = self.decide(
                    question, _F190, (_T190,), reply="SAME",
                )
                self.assertEqual((decision.status, decision.paths),
                                 ("project", ()))
                router.assert_not_called()

    def test_locative_project_wording_keeps_the_earlier_document(self):
        decision, router = self.decide(
            "What does it say about the falsifying result in this project?",
            _F190, (_T190,),
        )
        self.assertEqual((decision.status, decision.paths),
                         ("restricted", _paths("constraints.md")))
        router.assert_not_called()


# KiLinSystemTests 100 (generation settings) and 020 (literature).
_F100 = _paths("calibration.txt", "draft.txt")
_T100_PROJECT = (
    EarlierTurn(2, "What illumination wavelength is reported?",
                _paths("calibration.txt"),
                source_resolution=_saved("project")),
    EarlierTurn(1, "What does the calibration note describe?",
                _paths("calibration.txt"),
                source_resolution=_saved("project")),
)
_F020 = _paths("patil25deep.pdf", "tiunn26braph2.pdf")


class TestPronounReferents(_SystemTestCase):
    """A pronoun asks for an earlier document only without a referent."""

    def test_referent_in_question_needs_no_earlier_document(self):
        """100 Q3, after turns about the whole project."""
        for earlier in (_T100_PROJECT[:1], _T100_PROJECT):
            for question in (
                "Explain the calibration procedure and its limits.",
                "Explain the calibration procedure and why it is needed.",
            ):
                with self.subTest(question=question, turns=len(earlier)):
                    decision, router = self.decide(question, _F100, earlier)
                    self.assertEqual((decision.status, decision.paths),
                                     ("project", ()))
                    router.assert_not_called()

    def test_pronoun_keeps_an_earlier_document(self):
        decision, router = self.decide(
            "Explain the calibration procedure and its limits.", _F100,
            (EarlierTurn(
                2, "Read calibration.txt and find its exact exposure time.",
                _paths("calibration.txt"),
                source_resolution=_saved("restricted", "calibration.txt"),
            ),),
        )
        self.assertEqual(
            (decision.status, decision.paths, decision.antecedents),
            ("restricted", _paths("calibration.txt"), (2,)),
        )
        router.assert_not_called()
        # 020: the overview's paper, as before.
        decision, router = self.decide(
            "Explain its main contribution in two sentences.", _F020,
            (EarlierTurn(
                1, "Give me a short overview of tiunn26braph2.pdf.",
                _paths("tiunn26braph2.pdf"),
                source_resolution=_saved("restricted", "tiunn26braph2.pdf"),
            ),),
        )
        self.assertEqual((decision.status, decision.paths),
                         ("restricted", _paths("tiunn26braph2.pdf")))
        router.assert_not_called()

    def test_pronoun_after_several_documents_searches_the_project(self):
        decision, router = self.decide(
            "Explain the shared principle and its limits.", _F020,
            (EarlierTurn(
                1, "Compare the methods described in patil25deep.pdf and "
                "tiunn26braph2.pdf.", _F020,
            ),),
        )
        self.assertEqual((decision.status, decision.paths), ("project", ()))
        router.assert_not_called()


_OAK, _PINE, _YEW = _WOODS = _paths("oak.md", "pine.md", "yew.md")


def _searched(number, *names, status="project", first=(), linked=True,
              answer="", citations=()):
    """Return a turn that searched the project and named no document."""
    return EarlierTurn(number, "How hard is the wood?", _paths(*names),
                       linked=linked, answer=answer, citations=citations,
                       source_resolution=_saved(status, *first))


class TestAnswersWithoutNames(unittest.TestCase):
    """What "it" is after questions that named no document."""

    QUESTIONS = (
        "What are its limits?", "Who wrote it?", "Explain it.",
        "Summarize that paper.", "What does the study say about resin?",
        "Is that one newer?", "Does that study cite pine.md?",
    )

    def decide(self, question, *earlier, known=_WOODS, **options):
        """Resolve a question of a session, which may search further."""
        router = Mock()
        decision = resolve_documents(
            ToolRequest(question, question, earlier=earlier), router, known,
            **{"widen": True, **options},
        )
        router.assert_not_called()
        return decision

    def test_document_of_the_last_answer_comes_first(self):
        for question in self.QUESTIONS:
            with self.subTest(question=question):
                decision = self.decide(
                    question, _searched(2, "oak.md", "oak.md"),
                    _searched(1, "pine.md"),
                )
                self.assertEqual(
                    (decision.status, decision.paths, decision.reason,
                     decision.antecedents),
                    ("preferred", (_OAK,), "the file discussed in turn 2",
                     (2,)),
                )

    def test_answer_from_several_documents_searches_the_project(self):
        for question in self.QUESTIONS[:-1]:
            with self.subTest(question=question):
                decision = self.decide(
                    question, _searched(2, "oak.md", "pine.md"),
                    _searched(1, "yew.md"))
                self.assertEqual((decision.status, decision.paths),
                                 ("project", ()))

    def test_document_counts_only_if_the_answer_cites_it(self):
        """A search often gives an answer passages of other documents too."""
        names = ("oak.md", "pine.md", "yew.md", "pine.md")
        for answer, citations, paths in (
            ("Quite hard [2, 4].", (1, 2, 3, 4), (_PINE,)),
            ("Quite hard [8].", (3, 5, 8, 9), (_YEW,)),
            ("Hard [1], but softer than yew [3].", (1, 2, 3, 4),
             (_OAK, _YEW)),
            # Without a citation, all of its passages count.
            ("Nobody has measured it.", (1, 2, 3, 4), ()),
            ("Quite hard [7].", (1, 2, 3, 4), ()),
        ):
            with self.subTest(answer=answer):
                decision = self.decide("Who wrote it?", _searched(
                    1, *names, answer=answer, citations=citations))
                self.assertEqual(
                    (decision.status, decision.paths),
                    ("preferred" if paths else "project", paths))

    def test_document_that_was_searched_first_stays_the_first(self):
        """The third question in a row, whose answer had others too."""
        decision = self.decide("Who wrote it?", _searched(
            2, "oak.md", "pine.md", "yew.md", status="preferred",
            first=("oak.md",)))
        self.assertEqual((decision.status, decision.paths),
                         ("preferred", (_OAK,)))
        # After "Do oak.md and pine.md agree with our results?".
        decision = self.decide("Who wrote it?", _searched(
            2, "oak.md", status="preferred", first=("oak.md", "pine.md")))
        self.assertEqual((decision.status, decision.paths),
                         ("preferred", (_OAK, _PINE)))

    def test_document_stays_the_same_if_others_had_the_answer(self):
        """The third question in a row; the second one was "Who paid?"."""
        for question, status, enough, expected in (
            ("Who paid for it?", "preferred", False, (_OAK, 1)),
            ("Who paid for it?", "preferred", True, (_OAK, 2)),
            ("Who paid for the study?", "project", False, (_OAK, 1)),
            ("Who paid for the study?", "project", True, (_OAK, 2)),
            # Only the router took this for a question about the document.
            ("How much does a plank cost?", "project", False, (_PINE, 2)),
        ):
            with self.subTest(question=question, enough=enough):
                first = ("oak.md",) if status == "preferred" else ()
                decision = self.decide("What are its limits?", EarlierTurn(
                    2, question, (_OAK, _PINE), citations=(1, 2),
                    answer="Ida Holm [1]." if enough else "Ida Holm [2].",
                    source_resolution={**_saved(status, *first), "alone": {
                        "paths": ["oak.md"], "enough": enough,
                        "reason": "the file discussed in turn 1"}}))
                self.assertEqual(
                    (decision.paths, decision.reason), (
                        expected[:1],
                        f"the file discussed in turn {expected[1]}"))

    def cites(self, *names, number=1, **options):
        """Return a turn whose answer cites these of the three files."""
        known = [path.as_posix() for path in _WOODS]
        return _searched(number, *known, citations=(1, 2, 3), answer="Hard" + (
            "".join(f" [{known.index(name) + 1}]" for name in names)) + ".",
            **options)

    def test_several_cited_documents_come_first(self):
        """What "they" are can also be other things, so search further."""
        for question in (
            "Do they agree?", "Which of them is newer?", "Who wrote them?",
            "What are their limits?", "Which one has more samples?",
            "How reliable are they?", "And what do they say about resin?",
            "Do these contradict each other?", "Do both use the same method?",
            "What do these studies say about resin?",
            "Do the two papers agree?", "What are its limits?",
            "Summarize them in two sentences each.",
        ):
            with self.subTest(question=question):
                decision = self.decide(
                    question, self.cites("oak.md", "yew.md"))
                self.assertEqual(
                    (decision.status, decision.paths, decision.reason,
                     decision.antecedents),
                    ("preferred", (_OAK, _YEW),
                     "the files discussed in turn 1", (1,)))

    def test_words_that_mean_no_cited_documents(self):
        for question in (
            "Do trees lose their leaves?", "How many trees were measured?",
            "Which authors share their data?", "Do all papers agree?",
            "What do the other papers say?", "Do the three papers agree?",
            "List the trees and their height.",
            "Which one-year-old trees are the tallest?",
            "Are they the best project sources?",
        ):
            with self.subTest(question=question):
                decision = self.decide(
                    question, self.cites("oak.md", "yew.md"))
                self.assertEqual((decision.status, decision.paths),
                                 ("project", ()))
        # The last answer is from one document, or from none that it cites.
        for names in ((), ("oak.md",)):
            for question in ("Do they agree?", "Do both papers agree?"):
                with self.subTest(names=names, question=question):
                    self.assertEqual(self.decide(
                        question, self.cites(*names)).status, "project")
        self.assertEqual(self.decide("Do they agree?").status, "project")

    def test_named_documents_can_be_meant_too(self):
        """After "Compare oak.md with pine.md"."""
        compared = EarlierTurn(
            1, "Compare oak.md with pine.md.", (_OAK, _PINE),
            source_resolution=_saved("restricted", "oak.md", "pine.md"))
        decision = self.decide("Do they agree?", compared)
        self.assertEqual((decision.status, decision.paths, decision.reason),
                         ("preferred", (_OAK, _PINE), "named in turn 1"))
        # "It" can be only one of them, so KíLín asks.
        self.assertEqual(
            self.decide("Who wrote it?", compared).status, "ambiguous")

    def test_removed_or_attached_files_do_not_come_first(self):
        earlier = self.cites("oak.md", "yew.md")
        for options in (
            {"selected": (_OAK, _PINE)},
            # The yew is a supplement here.
            {"documents": (_OAK, _PINE)},
        ):
            for question in ("Do they agree?", "Do both papers agree?"):
                with self.subTest(options=options, question=question):
                    decision = self.decide(question, earlier, **options)
                    self.assertEqual((decision.status, decision.paths),
                                     ("project", ()))

    def test_tool_that_reads_named_documents_takes_none(self):
        for question in ("Do they agree?", "Do both papers agree?"):
            with self.subTest(question=question):
                self.assertEqual(self.decide(
                    question, self.cites("oak.md", "yew.md"), widen=False,
                ).status, "project")

    def test_related_turn_counts_before_a_newer_one(self):
        decision = self.decide(
            "Who wrote it?", _searched(3, "pine.md", linked=False),
            _searched(1, "oak.md"))
        self.assertEqual((decision.paths, decision.antecedents),
                         ((_OAK,), (1,)))

    def test_turn_without_documents_is_passed_over(self):
        """An answer about KíLín itself, or an idea without a source."""
        for record in (None, {}, _saved("project"), _saved("output_only"), 3):
            other = EarlierTurn(2, "How do I add a file?",
                                source_resolution=record)
            with self.subTest(record=record):
                decision = self.decide(
                    "Who wrote it?", other, _searched(1, "oak.md"))
                self.assertEqual((decision.status, decision.paths),
                                 ("preferred", (_OAK,)))
                decision = self.decide(
                    "Who wrote it?", other, EarlierTurn(
                        1, "Read oak.md.", linked=False,
                        source_resolution=_saved("restricted", "oak.md")))
                self.assertEqual((decision.status, decision.paths),
                                 ("preferred", (_OAK,)))
                self.assertEqual(
                    self.decide("Who wrote it?", other).status, "project")

    def test_refused_request_leaves_nothing_to_refer_to(self):
        for status in ("ambiguous", "unavailable", "unresolved"):
            with self.subTest(status=status):
                decision = self.decide(
                    "Who wrote it?", _searched(2, status=status),
                    _searched(1, "oak.md"))
                self.assertEqual(
                    decision.message(),
                    "No unambiguous earlier document was found. Please name "
                    "the document(s) to use.")

    def test_removed_document_does_not_stop_the_question(self):
        decision = self.decide("Who wrote it?", _searched(1, "oak.md"),
                               selected=(_PINE, _YEW))
        self.assertEqual((decision.status, decision.paths), ("project", ()))

    def test_comparison_with_the_document_of_the_last_answer(self):
        for question in ("How does it compare with pine.md?",
                         "Compare pine.md with that paper."):
            with self.subTest(question=question):
                decision = self.decide(question, _searched(1, "oak.md"))
                self.assertEqual((decision.status, decision.paths),
                                 ("preferred", (_OAK, _PINE)))
                decision = self.decide(
                    question, _searched(1, "oak.md", "yew.md"))
                self.assertEqual((decision.status, decision.paths),
                                 ("preferred", (_PINE,)))
                # A tool would read these documents only.
                decision = self.decide(
                    question, _searched(1, "oak.md"), widen=False)
                self.assertEqual(decision.status, "unresolved")

    def test_document_of_the_last_answer_can_be_enough(self):
        """Nobody has named it, and the question asks for no other one."""
        for question in self.QUESTIONS:
            with self.subTest(question=question):
                decision = self.decide(
                    question, _searched(2, "oak.md", "oak.md"),
                    _searched(1, "pine.md"))
                self.assertEqual(
                    (decision.alone.status, decision.alone.paths,
                     decision.alone.reason, decision.alone.antecedents),
                    ("restricted", (_OAK,), "the file discussed in turn 2",
                     (2,)))
                # Before anything is asked, all files are searched.
                self.assertIs(decision.used(), decision)
        for question in ("How does it compare with pine.md?",
                         "Compare pine.md with that paper."):
            with self.subTest(question=question):
                decision = self.decide(question, _searched(1, "oak.md"))
                self.assertEqual(
                    (decision.alone.status, decision.alone.paths),
                    ("restricted", (_OAK, _PINE)))

    def test_document_of_the_last_answer_cannot_be_enough(self):
        named = EarlierTurn(1, "Read oak.md.", (_OAK,),
                            source_resolution=_saved("restricted", "oak.md"))
        for question, earlier, options in (
            # The question needs others too.
            ("Which papers support it?", _searched(1, "oak.md"), {}),
            ("Compare it with our results.", _searched(1, "oak.md"), {}),
            ("Who cites it?", _searched(1, "oak.md"), {}),
            ("Where is it used?", _searched(1, "oak.md"), {}),
            ("Is it better than our method?", _searched(1, "oak.md"), {}),
            ("Who wrote it, according to all files?",
             _searched(1, "oak.md"), {}),
            # The answer was from several documents, or from none.
            ("What are its limits?", self.cites("oak.md", "yew.md"), {}),
            ("Do they agree?", self.cites("oak.md", "yew.md"), {}),
            ("What are its limits?", self.cites(), {}),
            # It was named, so nothing else is searched anyway.
            ("What are its limits?", named, {}),
            # Nothing points back to it.
            ("How hard is yew?", _searched(1, "oak.md"), {}),
            # It has been removed, or is the only one.
            ("What are its limits?", _searched(1, "oak.md"),
             {"selected": (_PINE, _YEW)}),
            ("What are its limits?", _searched(1, "oak.md"),
             {"documents": (_OAK,)}),
            # A tool that reads named documents takes none of an answer.
            ("What are its limits?", _searched(1, "oak.md"),
             {"widen": False}),
        ):
            with self.subTest(question=question, options=options):
                router = Mock(return_value="ALL")
                decision = resolve_documents(
                    ToolRequest(question, question, earlier=(earlier,)),
                    router, _WOODS, **{"widen": True, **options})
                self.assertIsNone(decision.alone)

    def related(self, question, *turns, **options):
        """Resolve a question that only the router relates to these turns."""
        request = ToolRequest(question, question, related=turns)
        router = Mock()
        decision = resolve_documents(
            request, router, _WOODS, **{"widen": True, **options})
        router.assert_not_called()
        # Whatever is found, all files are searched if it is not enough.
        before = resolve_documents(
            replace(request, related=()), router, _WOODS,
            **{"widen": True, **options})
        self.assertEqual(replace(decision, alone=None), before)
        return decision

    def test_router_sees_that_a_question_goes_on(self):
        """Nothing in its words points back to the last answer."""
        named = EarlierTurn(1, "Read oak.md.", (_OAK, _PINE),
                            source_resolution=_saved("restricted", "oak.md"))
        for question in ("Who paid for the study?", "And the weak points?",
                         "In which month did it all begin?",
                         "Wer hat die Arbeit bezahlt?", "how old were they"):
            for turn, reason in (
                (_searched(1, "oak.md"), "the file discussed in turn 1"),
                (self.cites("oak.md"), "the file discussed in turn 1"),
                (_searched(1, "pine.md", status="preferred",
                           first=("oak.md",)), "the file discussed in turn 1"),
                (named, "named in turn 1"),
            ):
                with self.subTest(question=question, turn=turn):
                    decision = self.related(question, turn)
                    self.assertEqual(decision.status, "project")
                    self.assertEqual(
                        (decision.alone.status, decision.alone.paths,
                         decision.alone.reason),
                        ("restricted", (_OAK,), reason))
        # The newest of several turns that has a document.
        decision = self.related(
            "Who paid for the study?", EarlierTurn(3, "How do I add a file?"),
            _searched(2, "pine.md"), _searched(1, "oak.md"))
        self.assertEqual(decision.alone.paths, (_PINE,))

    def test_question_of_its_own_after_an_answer(self):
        compared = EarlierTurn(
            1, "Compare oak.md with pine.md.", (_OAK, _PINE),
            source_resolution=_saved("restricted", "oak.md", "pine.md"))
        for question, turn, options in (
            # It needs others too, or is about all of them.
            ("Which papers support the study?", _searched(1, "oak.md"), {}),
            ("Who cites the study?", _searched(1, "oak.md"), {}),
            ("Who disagrees?", _searched(1, "oak.md"), {}),
            ("Do our results agree?", _searched(1, "oak.md"), {}),
            ("Which files are about resin?", _searched(1, "oak.md"), {}),
            ("Which of my notes name a tree?", _searched(1, "oak.md"), {}),
            ("Is there a study of resin?", _searched(1, "oak.md"), {}),
            ("How hard is the wood in all files?",
             _searched(1, "oak.md"), {}),
            # It names a document itself.
            ("How hard is the wood in pine.md?", _searched(1, "oak.md"), {}),
            ("Who cites pine.md?", _searched(1, "oak.md"), {}),
            # The answer was from several, or from none.
            ("Who paid for the study?", self.cites("oak.md", "yew.md"), {}),
            ("Who paid for the study?", compared, {}),
            ("Who paid for the study?", EarlierTurn(1, "What is this?"), {}),
            ("Who paid for the study?", _searched(1, "oak.md"),
             {"selected": (_PINE, _YEW)}),
            ("Who paid for the study?", _searched(1, "oak.md"),
             {"documents": (_OAK,)}),
            ("Who paid for the study?", _searched(1, "oak.md"),
             {"widen": False}),
        ):
            with self.subTest(question=question, options=options):
                self.assertIsNone(
                    self.related(question, turn, **options).alone)

    def test_router_has_decided_about_a_named_document(self):
        """It is asked about the document itself then, as before."""
        named = EarlierTurn(1, "Read oak.md.", (_OAK,),
                            source_resolution=_saved("restricted", "oak.md"))
        question = "In which month did the work begin?"
        for reply in ("ALL", "DIFFERENT"):
            with self.subTest(reply=reply):
                decision = resolve_documents(
                    ToolRequest(question, question, earlier=(named,),
                                related=(named,)),
                    Mock(return_value=reply), _WOODS, widen=True)
                self.assertEqual(decision.status, "project")
                self.assertIsNone(decision.alone)

    def test_tool_that_reads_one_document_lets_the_user_choose(self):
        for question in self.QUESTIONS:
            with self.subTest(question=question):
                decision = self.decide(
                    question, _searched(1, "oak.md"), widen=False)
                self.assertEqual((decision.status, decision.paths),
                                 ("project", ()))

    def test_earlier_comparison_is_not_made_up(self):
        for question in ("Summarize that comparison.",
                         "What does our first comparison show?"):
            with self.subTest(question=question):
                decision = self.decide(
                    question, _searched(1, "oak.md", "pine.md"))
                self.assertEqual(decision.status, "unresolved")


class TestStudyThatAQuestionNames(unittest.TestCase):
    """"The study by Brink", if there is no file with this name."""

    SEARCHED = _searched(1, "oak.md")
    NAMED = EarlierTurn(1, "Read oak.md.", (_OAK,),
                        source_resolution=_saved("restricted", "oak.md"))
    CARDS = {_OAK: {"title": "How hard is oak?", "year": "2022",
                    "authors": "Ada Brink, Seán O\u2019Dea and Kees Vroom"},
             _PINE: {"title": "How soft is pine?", "year": "2019",
                     "authors": "Mira Moreau and Jan Tamm"}}

    def decide(self, question, turn, linked=True, **options):
        """Resolve a question that the router relates to this turn.

        Parameters
        ----------
        question: str
            The question.
        turn: EarlierTurn
            The turn before.
        linked: bool, optional
            Whether its words point back to this turn, or have one of its
            terms. Defaults to ``True``.
        **options
            Options of ``resolve_documents``.

        Returns
        -------
        DocumentResolution
            The decision, without a question to the router.

        """
        router = Mock()
        decision = resolve_documents(
            ToolRequest(question, question, earlier=(turn,) if linked else (),
                        related=(turn,)),
            router, _WOODS, **{"widen": True, **options})
        router.assert_not_called()
        return decision

    def test_it_is_not_the_document_of_the_last_answer(self):
        """Nor if the question before has named this document."""
        notes = {_OAK: {"no_paper": "Notes on the hardness of oak."}}
        for question in (
            "What does the study by Moreau say about resin?",
            "Did the wood break in the study by O'Hara and Ægisson?",
            "How was the wood dried in the paper by van der Meer?",
            "What does the last long article by Mira Moreau recommend?",
            "Who paid for the study by the Forest Board?",
            "Who paid for the work of Mira Moreau?",
            "And the report by M. Moreau?",
            "What does that study by Moreau say?",
            "Summarize the article by Élodie Moreau.",
            # The same name, copied from a file name on a Mac.
            "Summarize the article by E\u0301lodie Moreau.",
            "What does Moreau's study say about resin?",
            "What is new in Moreau's work?",
            "Is Moreau\u2019s paper newer?",
            "How many trees did Moreau et al. count?",
            "What do Moreau and Tamm (2019) say about resin?",
            "What does the Moreau survey recommend?",
            "What does the Moreau et al. survey recommend?",
            "What did the survey of 2019 find?",
            "What did the 2019 report find?",
            "Do the study by Moreau and the study by Tamm agree?",
        ):
            for turn in (self.SEARCHED, self.NAMED):
                for linked in (True, False):
                    for options in ({}, {"cards": self.CARDS},
                                    {"cards": notes}, {"widen": False}):
                        with self.subTest(question=question, linked=linked,
                                          turn=turn, options=options):
                            decision = self.decide(
                                question, turn, linked, **options)
                            self.assertEqual(
                                (decision.status, decision.paths,
                                 decision.alone), ("project", (), None))

    def test_it_can_be_the_document_of_the_last_answer(self):
        """Its card names the same author or year."""
        for question in (
            "Who paid for the study by Brink?",
            "What are the limits of the article by Kees Vroom?",
            "What are the limits of the study by O'Dea?",
            "What are the limits of the study by O\u2019Dea?",
            "How long did the study by K. Vroom take?",
            "How long did the study by Vroom's group take?",
        ):
            with self.subTest(question=question):
                decision = self.decide(
                    question, self.SEARCHED, cards=self.CARDS)
                self.assertEqual((decision.status, decision.alone.paths),
                                 ("preferred", (_OAK,)))
                decision = self.decide(
                    question, self.NAMED, cards=self.CARDS)
                self.assertEqual((decision.status, decision.paths),
                                 ("restricted", (_OAK,)))
        for question in ("Who paid for Brink's study?",
                         "How long did the last study by K. Vroom take?",
                         "How many trees did Brink et al. count?",
                         "What did the survey of 2022 find?",
                         "What did the 2022 report find?",
                         "What does the Vroom survey recommend?"):
            with self.subTest(question=question):
                self.assertEqual(self.decide(
                    question, self.SEARCHED, False, cards=self.CARDS,
                ).alone.paths, (_OAK,))

    def test_other_words_name_no_study(self):
        """They can be about the document of the last answer."""
        for question in (
            "Who paid for the study?", "And the weak points of the article?",
            "What did the authors of the study count?",
            "Who paid for the Moreau workshop?",
            # By whom, but not whose.
            "Was the study paid by the Forest Board?",
            "Was the work done by Moreau alone?",
            "Was the work by day or by night?",
            # What it is about, when and where.
            "What are the limits of the study of resin?",
            "What does the Discussion chapter say?",
            "Did the study of Arabidopsis say this?",
            "What was seen in the study from May to October?",
            "What was seen in the study of 20000 trees?",
            "How long did the study in Sweden last?",
            "What happened in May 2020?", "How hard was it in 2019?",
            # A name alone can be one of its authors.
            "What does Moreau recommend?", "Is the DNA known?",
            "What were Moreau's results?", "Let's review its methods.",
        ):
            with self.subTest(question=question):
                self.assertIsNone(STUDY_OF.search(question))
                self.assertEqual(
                    self.decide(question, self.SEARCHED, False).alone.paths,
                    (_OAK,))

    def test_it_can_stand_beside_the_last_document(self):
        """Then "it" is still the document that was discussed."""
        question = "What does it say about the study by Moreau?"
        decision = self.decide(question, self.SEARCHED)
        self.assertEqual((decision.status, decision.alone.paths),
                         ("project", (_OAK,)))
        decision = self.decide(question, self.NAMED)
        self.assertEqual((decision.status, decision.paths),
                         ("restricted", (_OAK,)))
        # What the other one says can stand in every file.
        for question, turn in (
            ("Does the study by Moreau agree with the paper?", self.SEARCHED),
            ("Does the study by Moreau agree with the paper?", self.NAMED),
            ("Compare it with the study by Moreau.", self.SEARCHED),
            ("Compare it with the study by Moreau.", self.NAMED),
            # Here, "it" can also be the wood.
            ("How was it dried in the study by Moreau?", self.NAMED),
        ):
            with self.subTest(question=question, turn=turn):
                decision = self.decide(question, turn)
                self.assertEqual(
                    (decision.status, decision.paths, decision.alone),
                    ("preferred", (_OAK,), None))

    def test_question_can_say_which_file_it_is(self):
        for question in ("What does the study by Moreau, pine.md, say?",
                         "What does pine.md, the study by Moreau, say?"):
            for turn in (self.SEARCHED, self.NAMED):
                with self.subTest(question=question, turn=turn):
                    decision = self.decide(question, turn)
                    self.assertEqual((decision.status, decision.paths),
                                     ("restricted", (_PINE,)))

    def test_name_in_a_question_about_code_is_no_author(self):
        question = "What does the work of Parser cost?"
        for authors, paths in ((True, None), (False, (_OAK,))):
            with self.subTest(authors=authors):
                alone = self.decide(question, self.SEARCHED, False,
                                    authors=authors).alone
                self.assertEqual(alone and alone.paths, paths)

    def test_first_question_of_a_chat(self):
        router = Mock()
        for question in ("What does that study by Moreau say?",
                         "What does the study by Moreau say?"):
            with self.subTest(question=question):
                self.assertEqual(resolve_documents(
                    ToolRequest(question, question), router, _WOODS,
                    widen=True).status, "project")
        router.assert_not_called()

    def test_next_question_is_about_this_study(self):
        """Its answer has cited a file that nobody has named."""
        turn = EarlierTurn(
            2, "What does the study by Moreau say?", (_OAK, _PINE),
            answer="Pine is soft [2].", citations=(1, 2),
            source_resolution=self.decide(
                "What does the study by Moreau say?", self.SEARCHED).record())
        for question in ("What are its limits?", "Who paid for the study?"):
            with self.subTest(question=question):
                self.assertEqual(
                    self.decide(question, turn).alone.paths, (_PINE,))


class TestStudyNamedByItsSubject(unittest.TestCase):
    """"The study on pine", after an answer from oak.md."""

    TEXTS = {
        _OAK: ("How hard is oak?\nBy Ada Brink, 2022.",
               "Twelve boards were pressed until they broke. " * 10,
               "One board of pine broke first. Limits: one forest only."),
        _PINE: ("The resin of soft pines\nBy Mira Moreau, 2019.",
                "The pines were cut in May.", "Limits: only young pines."),
        _YEW: ("Bows of the north\nBy Jan Tamm, 2021.",
               "A bow bends far before it breaks. " * 15,
               "Limits: nine bows of yew."),
    }

    def decide(self, question, *, named=False, linked=True, texts=None,
               **options):
        """Resolve a question after an answer from oak.md.

        Parameters
        ----------
        question: str
            The question.
        named: bool, optional
            Whether the question before has named the file. Defaults to
            ``False``.
        linked: bool, optional
            Whether the words of this one point back to it, and not only the
            router. Defaults to ``True``.
        texts: Mapping[pathlib.Path, Sequence[str]] | None, optional
            The passages of each document. Defaults to ``None``, for
            ``TEXTS``.
        **options
            Options of ``resolve_documents``.

        Returns
        -------
        tuple[str, tuple[pathlib.Path, ...], tuple[pathlib.Path, ...]]
            Status, documents, and the document that is tried alone.

        """
        texts = self.TEXTS if texts is None else texts
        turn = _searched(1, "oak.md")
        if named:
            turn = replace(turn, question="Read oak.md.",
                           source_resolution=_saved("restricted", "oak.md"))
        decision = resolve_documents(
            ToolRequest(question, question, earlier=(turn,) if linked else (),
                        related=(turn,)),
            Mock(return_value="SAME"), _WOODS, **{
                "widen": True, "documents": _WOODS, "chunks": [
                    chunk(f"{path}{number}", text, path=path.as_posix())
                    for path, passages in texts.items()
                    for number, text in enumerate(passages)], **options})
        return (decision.status, decision.paths,
                decision.alone.paths if decision.alone else ())

    def assert_last(self, question, **options):
        """It is the document of the last answer, as without a subject.

        Parameters
        ----------
        question: str
            The question.
        **options
            Options of ``decide``.

        """
        for named in (False, True):
            for linked in (True, False):
                with self.subTest(question=question, named=named,
                                  linked=linked, **options):
                    status, paths, alone = self.decide(
                        question, named=named, linked=linked, **options)
                    self.assertEqual(
                        paths if status == "restricted" else alone, (_OAK,))

    def assert_another(self, question, **options):
        """All files are searched, and oak.md is not tried alone.

        Parameters
        ----------
        question: str
            The question.
        **options
            Options of ``decide``.

        """
        for named in (False, True):
            for linked in (True, False):
                with self.subTest(question=question, named=named,
                                  linked=linked, **options):
                    self.assertEqual(self.decide(
                        question, named=named, linked=linked, **options),
                        ("project", (), ()))

    def test_another_document_is_about_it(self):
        """Although a sentence of oak.md is about pine as well."""
        for question in (
            "What are the limits of the study on pine?",
            "Who paid for your long work on the resin of a pine?",
            "How many trees were in the resin study?",
            "Does that soft resin paper name a sponsor?",
            # Only the file is called so.
            "What are the limits of the study on yew?",
        ):
            self.assert_another(question)

    def test_what_a_document_can_be(self):
        on_bows = ("article", "book", "document", "file", "letter",
                   "manuscript", "one", "paper", "preprint", "publication",
                   "report", "research", "review", "study", "studies",
                   "survey", "thesis", "work")
        of_bows = ("article", "book", "letter", "manuscript", "paper",
                   "preprint", "publication", "report", "review", "study",
                   "survey", "thesis")
        for question in (
            *(f"What are the limits of the {noun} on bows?"
              for noun in on_bows),
            *(f"What are the limits of the study {word} bows?"
              for word in ("about", "concerning", "regarding")),
            *(f"What are the limits of the {noun} of bows?"
              for noun in of_bows),
            *(f"What are the limits of the bow {noun}?" for noun in of_bows),
        ):
            with self.subTest(question=question):
                self.assertEqual(self.decide(question), ("project", (), ()))

    def test_last_document_can_be_the_one(self):
        for question in (
            "What are the limits of the study on oak?",
            "Who paid for the work on hard oaks?",
            "How long did the oak study last?",
            "What does the study on oak say about soft pines?",
            # No title has it, but the document: near its beginning, or later.
            "What are the limits of the study on boards?",
            "What are the limits of the study on forests?",
        ):
            self.assert_last(question)
        # Only its name has it.
        self.assert_last("What are the limits of the study on oak?",
                         texts={**self.TEXTS, _OAK: ("Hard wood",)})

    def test_subject_that_nobody_has(self):
        """Then it is not the last document, if it is a subject for sure."""
        self.assert_another("What are the limits of the study on glue?")
        for question in ("What are the limits of the review of glue?",
                         "How long did the glue study last?"):
            self.assert_last(question)

    def test_words_without_a_subject(self):
        texts = {**self.TEXTS, _PINE: (
            "The first whole pine: a new report on how we do it with a saw",)}
        for question in (
            "What does the whole paper say?", "Is the new article longer?",
            "How long did the first study take?",
            "What are the limits of the study on the whole?",
            "What are the limits of the study on how we do that?",
            "Who paid for the work on this pine?",
            "How long was the work of the bows?",
            "What does the text on the pine say?",
            "Did they write a report on pine?",
            "Does the paper report on pine?", "Would the saw work?",
            "Did the pine reporter pay?", "Does the pine make this paper wet?",
        ):
            self.assert_last(question, texts=texts)
        self.assertIsNone(STUDY_ON.search("Did the pine reporter pay?"))

    def test_how_much_of_a_document_is_about_it(self):
        """Much more than of the last one, and not only a word in its title."""
        for oak, pine, yew, another in (
            # So many of its passages have the word.
            ((1, 3), (2, 3), (0, 1), True),
            ((1, 3), (1, 2), (0, 1), False),
            ((1, 3), (3, 9), (0, 1), False),
            ((0, 3), (1, 10), (0, 1), True),
            ((0, 3), (1, 11), (0, 1), False),
            # Its title does not have it.
            ((1, 3), (0, 1), (3, 3), False),
        ):
            texts = {
                path: (*["A board."] * found, *["No."] * (every - found))
                for path, (found, every) in (
                    (_OAK, oak), (_PINE, pine), (_YEW, yew))}
            texts[_YEW] = ("x" * 400 + texts[_YEW][0], *texts[_YEW][1:])
            check = self.assert_another if another else self.assert_last
            check("How long did the board study last?", texts=texts)
            if pine == (1, 10):
                # Only one of the two words.
                self.assert_last("How long did the steel board study last?",
                                 texts=texts)

    def test_title_stands_at_the_beginning(self):
        for before, another in ((380, True), (400, False)):
            texts = {**self.TEXTS, _YEW: ("x" * before + " arrows",)}
            check = self.assert_another if another else self.assert_last
            check("How long did the arrow study last?", texts=texts)

    def test_it_can_stand_beside_the_last_document(self):
        self.assert_last("What does it say about the study on pine?")
        for question in ("Compare it with the study on pine.",
                         "Does the study on pine agree with the paper?"):
            with self.subTest(question=question):
                self.assertEqual(
                    self.decide(question), ("preferred", (_OAK,), ()))

    def test_when_nothing_is_compared(self):
        question = "What are the limits of the study on pine?"
        # Nothing is indexed, or the question is about code.
        self.assert_last(question, texts={})
        self.assert_last(question, authors=False)
        # What belongs to another document has no study of its own.
        question = "How long did the bow study last?"
        self.assert_another(question)
        self.assert_last(question, documents=(_OAK, _PINE))


class TestDocumentThatIsEnough(unittest.TestCase):
    """What a search does after its document was tried alone."""

    def setUp(self):
        alone = DocumentResolution(
            "restricted", (_OAK,), "the file discussed in turn 3", (3,))
        self.decision = replace(alone, status="preferred", alone=alone)

    def record(self, enough, *paths):
        """Return the saved decision about these documents."""
        decision = self.decision
        if paths:
            alone = replace(decision.alone, paths=paths)
            decision = replace(decision, paths=paths, alone=alone)
        return replace(decision, enough=enough).record()

    def test_only_this_document_is_used_if_it_is_enough(self):
        for enough, mode in ((True, "restricted"), (False, "preferred"),
                             (None, "preferred")):
            with self.subTest(enough=enough):
                scope = replace(self.decision, enough=enough).used().scope()
                self.assertEqual((scope.mode, scope.paths), (mode, (_OAK,)))

    def test_record_keeps_what_the_question_means(self):
        """A later "it" can need the other files again."""
        for enough in (True, False):
            with self.subTest(enough=enough):
                record = json.loads(json.dumps(self.record(enough)))
                self.assertEqual(
                    (record["status"], record["paths"], record["alone"]),
                    ("preferred", ["oak.md"], {
                        "paths": ["oak.md"], "enough": enough,
                        "reason": "the file discussed in turn 3"}))
                self.assertEqual(recorded_operands(record), ())
        self.assertNotIn("alone", self.record(None))

    def note(self, record, cited=(), question="What are its limits?",
             answer="They were small."):
        """Return the line below an answer."""
        return scope_notice(record, question, answer, cited)

    def test_note_if_it_was_not_enough(self):
        self.assertEqual(
            self.note(self.record(False), {"pine.md"}),
            "`oak.md`, the file discussed in turn 3, does not seem to say "
            "this, so all files were searched.")
        self.assertEqual(
            self.note(self.record(False, _OAK, _PINE)),
            "`oak.md` and `pine.md` do not seem to say this, so all files "
            "were searched.")

    def test_note_if_only_it_was_searched_and_says_nothing(self):
        """The answer can stand in another file."""
        answer = "The document does not state who makes it."
        self.assertEqual(
            self.note(self.record(True), answer=answer),
            "Only `oak.md` was searched, the file discussed in turn 3. To "
            "search the others too, ask again with \"in all files\".")
        self.assertEqual(
            self.note(self.record(True, _OAK, _PINE), answer=answer),
            "Only `oak.md` and `pine.md` were searched. To search the others "
            "too, ask again with \"in all files\".")
        for answer, noted in (
            # Small models repeat the question first.
            ("Who makes it? The file does not say who makes the mat.", True),
            ("Who makes it?\n\nIt was not found in the passages read.", True),
            ("The maker is not mentioned in the passages [2].", True),
            # What is missing further down is a detail, or a limit itself.
            ("Only oaks were measured [1]. All grew in one wood [2]. The "
             "study does not report their age.", False),
            ("The maker is Mira Holt [1].", False), ("", False),
        ):
            with self.subTest(answer=answer):
                self.assertEqual(
                    bool(self.note(self.record(True), answer=answer)), noted)

    def test_all_files_can_be_asked_for(self):
        """As the line says, in the words of the user's question."""
        for question in ("Who makes it", "Who paid for the study",
                         "What are its limits", "And the weak points"):
            for words in (", in all files?", " in all files?",
                          "? Look in all files."):
                with self.subTest(question=question + words):
                    turn = EarlierTurn(
                        1, "How hard is the wood?", (_OAK,),
                        source_resolution=_saved("project"))
                    router = Mock()
                    decision = resolve_documents(
                        ToolRequest(question + words, question + words,
                                    earlier=(turn,), related=(turn,)),
                        router, _WOODS, widen=True)
                    router.assert_not_called()
                    self.assertEqual(decision.status, "project")
                    self.assertIsNone(decision.alone)

    def test_note_only_if_the_words_point_back(self):
        """A question that stands alone is not about the last document."""
        record = {**self.record(False), "status": "project", "paths": []}
        for question, noted in (
            ("Who paid for the study?", True),
            ("When did the authors begin?", True),
            ("Who did the work?", True), ("And the weak points?", True),
            ("how about the costs", True), ("What did they measure?", True),
            ("How many of the riders took part in it?", True),
            ("Who should read this?", True), ("Why is that?", True),
            ("Did anybody pay for this research?", True),
            ("Are any of its numbers estimated?", True),
            ("In which month did the survey begin?", False),
            # In front of other words, these can stand for nothing, or for
            # something else.
            ("How long does it take to climb the tower?", False),
            ("Is it true that the tower moves?", False),
            ("How many towers are in this project?", False),
            ("Wer hat die Arbeit bezahlt?", False),
            ("Which machines work at night?", False),
        ):
            with self.subTest(question=question):
                self.assertEqual(
                    bool(self.note(record, question=question)), noted)

    def test_no_note_without_a_need(self):
        for record, cited in (
            (self.record(True), ()), (self.record(None), ()),
            # The answer has found it there all the same.
            (self.record(False), {"oak.md", "pine.md"}),
            (self.record(False, _OAK, _PINE), {"pine.md"}),
            (_saved("project"), ()), ({}, ()), (None, ()),
        ):
            with self.subTest(record=record, cited=cited):
                self.assertEqual(self.note(record, cited), "")


class TestNamedFiles(unittest.TestCase):
    """What a request does with the files that it names."""

    PLAY, PROPS, CRITIC = map(
        Path, ("play.md", "props.txt", "smith2023.docx"))

    def named(self, question: str, **options) -> NamedFiles:
        return named_files(
            question, (self.PLAY, self.PROPS, self.CRITIC), **options)

    def test_file_that_a_request_asks_for(self):
        for question in (
            "Rewrite the second act of play.md.",
            "Translate play.md into Danish.",
            "What is the funniest line in play.md?",
            "Pretend you are the ghost from play.md.",
            "play.md, but as a poem.",
            "We have play.md now. Make it shorter.",
        ):
            with self.subTest(question=question):
                self.assertEqual(self.named(question),
                                 NamedFiles(asked=(self.PLAY,)))

    def test_file_that_is_only_named(self):
        """Leave open whether it is needed, whatever the reason is."""
        for question in (
            "Tell the actors that play.md is printed.",
            "I lost play.md. How do I tell the stage manager?",
            "Turn play.md into a letter.",
            "Mach aus play.md ein H\u00f6rspiel.",
        ):
            with self.subTest(question=question):
                self.assertEqual(self.named(question),
                                 NamedFiles(doubtful=(self.PLAY,)))

    def test_file_that_a_request_does_not_want(self):
        for question in (
            "Invent a storm, but ignore play.md.",
            "Without looking at play.md, what makes a good ending?",
            "Do not open play.md yet. How does one begin a play?",
            "This has nothing to do with play.md: name a cat.",
            "Write a play.md.",
            "Invent a storm.",
        ):
            for others in (True, False):
                with self.subTest(question=question, others=others):
                    self.assertEqual(self.named(question, others=others),
                                     NamedFiles())

    def test_file_that_others_use(self):
        """Look for them only where another file can be meant."""
        for question in ("What would a poet say about play.md?",
                         "Which songs mention play.md?"):
            with self.subTest(question=question):
                self.assertEqual(self.named(question), NamedFiles())
                self.assertEqual(self.named(question, others=False),
                                 NamedFiles(doubtful=(self.PLAY,)))

    def test_name_inside_a_text_of_the_user(self):
        """Take it for a part of a quotation, but not a mere name in one."""
        for question, expected in (
            ('Correct this: "I sent you play.md on Monday."', NamedFiles()),
            ('Say it like in play.md: "We lost props.txt, my dear."',
             NamedFiles(doubtful=(self.PLAY,))),
            ('Shorten "play.md".', NamedFiles(asked=(self.PLAY,))),
            # Behind a colon stands a text, or what to do.
            ("Improve this sentence: The songs are in play.md.",
             NamedFiles(doubtful=(self.PLAY,))),
            ("Do the following: translate play.md, and name the ghost.",
             NamedFiles(doubtful=(self.PLAY,))),
            # The text can do without the file, or have to fit to it.
            ("Shorten this sentence about play.md: The end is far too long.",
             NamedFiles(doubtful=(self.PLAY,))),
            # The second line goes on with the request, or is the text.
            ("I need this today.\nShorten play.md.",
             NamedFiles(doubtful=(self.PLAY,))),
            ("Shorten play.md, I need this today.\nKeep the numbers.",
             NamedFiles(asked=(self.PLAY,))),
        ):
            with self.subTest(question=question):
                self.assertEqual(self.named(question), expected)

    def test_several_files(self):
        """Take those of one sentence together, and each file once."""
        for question, expected in (
            ("Combine play.md with the list in props.txt.",
             NamedFiles(asked=(self.PLAY, self.PROPS))),
            ("I have changed play.md. Summarize props.txt.",
             NamedFiles(asked=(self.PROPS,), doubtful=(self.PLAY,))),
            ("play.md is long. Summarize play.md.",
             NamedFiles(asked=(self.PLAY,))),
            ("Summarize props.txt without play.md.",
             NamedFiles(asked=(self.PROPS,))),
        ):
            with self.subTest(question=question):
                self.assertEqual(self.named(question), expected)

    def test_attached_file(self):
        """Read what comes with the message, whatever the message says."""
        for question, expected in (
            ("Shorten the text.", NamedFiles(asked=(self.PLAY,))),
            ("Improve this sentence: The songs are in props.txt.",
             NamedFiles(asked=(self.PLAY,), doubtful=(self.PROPS,))),
            ("I lost props.txt and play.md. Write a letter.",
             NamedFiles(asked=(self.PLAY,), doubtful=(self.PROPS,))),
            ("Combine it with props.txt.",
             NamedFiles(asked=(self.PROPS, self.PLAY))),
        ):
            with self.subTest(question=question):
                self.assertEqual(self.named(
                    f"{question}\n\nAttached files:\n- sources/play.md"
                ), expected)

    def test_other_ways_to_name_a_file(self):
        """Know its author, and with its card a description of it."""
        question = "Write a reply to Smith's review."
        self.assertEqual(self.named(question).asked, (self.CRITIC,))
        self.assertEqual(self.named(question, authors=False), NamedFiles())
        question = "Write a reply to the 2023 paper."
        self.assertEqual(self.named(question), NamedFiles())
        self.assertEqual(self.named(
            question, cards={self.CRITIC: {"year": "2023"}},
        ).asked, (self.CRITIC,))

    def test_unknown_file_is_none_of_them(self):
        self.assertEqual(self.named("Summarize songs.tex."), NamedFiles())

    def test_user_is_asked_in_doubt(self):
        """Take a file for needed unless the user says something else."""
        three = NamedFiles((), (self.PLAY, self.PROPS, self.CRITIC))
        mixed = NamedFiles((self.CRITIC,), (self.PLAY,))
        for named, reply, files, names, them in (
            (mixed, 0, (self.CRITIC, self.PLAY), "play.md", "Read it"),
            (mixed, 1, (self.CRITIC,), "play.md", "Read it"),
            (mixed, None, (self.CRITIC, self.PLAY), "play.md", "Read it"),
            (three, 0, three.doubtful,
             "play.md, props.txt and smith2023.docx", "Read them"),
            (three, 1, (),
             "play.md, props.txt and smith2023.docx", "Read them"),
        ):
            with self.subTest(named=named, reply=reply):
                choose = Mock(return_value=reply)
                self.assertEqual(files_to_read(named, choose), files)
                choose.assert_called_once_with(
                    f"Should I read {names} for this?", (them, "Just answer"))
                self.assertEqual(files_to_read(named, None),
                                 (*named.asked, *named.doubtful))
    def test_note_about_files_with_another_role(self):
        for paths, roles, note in (
            ((), ("text",), ""),
            ((self.PLAY,), ("text",),
             "`play.md` was not read: this kind of request only reads files "
             "with the role `text`."),
            ((self.PLAY, self.PROPS), ("text", "own_text", "draft"),
             "`play.md` and `props.txt` were not read: this kind of request "
             "only reads files with the role `text`, `own_text` or `draft`."),
        ):
            with self.subTest(paths=paths):
                self.assertEqual(role_notice(paths, roles), note)

    def test_nobody_is_asked_without_a_doubt(self):
        choose = Mock()
        clear = NamedFiles(asked=(self.PLAY,))
        self.assertEqual(files_to_read(clear, choose), (self.PLAY,))
        self.assertEqual(files_to_read(NamedFiles(), choose), ())
        choose.assert_not_called()


class TestEmptyProject(_SystemTestCase):

    def test_no_name_is_asked_for(self):
        """Nobody can name a document that is not there."""
        for question in ("Who wrote it?", "What are its limitations?"):
            for known, expected in (
                ((), "This project has no documents yet."),
                (_paths("oak.md", "elm.md"),
                 "No unambiguous earlier document was found. Please name the "
                 "document(s) to use."),
            ):
                with self.subTest(question=question, known=known):
                    decision, _ = self.decide(question, known)
                    self.assertEqual(decision.status, "unresolved")
                    self.assertEqual(decision.message(), expected)
        decision, _ = self.decide("Why does it rain?", ())
        self.assertEqual(decision.status, "project")


class TestOnlyDocument(unittest.TestCase):
    """A project with one document, and files that belong to it."""

    FILES = _paths("oak.md", "refs.bib", "supplement.md")

    def decide(self, question, *earlier, documents=(_OAK,), **options):
        """Resolve a question in such a project."""
        router = Mock()
        decision = resolve_documents(
            ToolRequest(question, question, earlier=earlier), router,
            self.FILES, documents=documents, **options,
        )
        router.assert_not_called()
        return decision

    def test_it_is_the_only_document(self):
        help_page = EarlierTurn(1, "How do I add a file?")
        for question in TestAnswersWithoutNames.QUESTIONS[:-1]:
            for earlier in (help_page,), (
                    _searched(1, "refs.bib", "supplement.md"),):
                for widen in (False, True):
                    with self.subTest(question=question, widen=widen):
                        decision = self.decide(
                            question, *earlier, widen=widen)
                        self.assertEqual(
                            (decision.status, decision.paths, decision.reason),
                            ("restricted", (_OAK,),
                             "the only document of the project"))

    def test_first_question_can_be_about_it(self):
        for question in ("What are its limits?", "Who wrote it?",
                         "Summarize that paper."):
            with self.subTest(question=question):
                decision = self.decide(question)
                self.assertEqual((decision.status, decision.paths),
                                 ("restricted", (_OAK,)))
                for documents in ((), (_OAK, self.FILES[2])):
                    self.assertEqual(
                        self.decide(question, documents=documents).status,
                        "unresolved")

    def test_question_that_needs_others_searches_them_too(self):
        decision = self.decide(
            "How does it compare with the literature?", widen=True)
        self.assertEqual((decision.status, decision.paths),
                         ("preferred", (_OAK,)))

    def test_other_document_was_meant_before(self):
        """A file that was named, and one that is not there."""
        decision = self.decide("Explain it.", EarlierTurn(
            1, "Read refs.bib.", self.FILES[1:2],
            source_resolution=_saved("restricted", "refs.bib")))
        self.assertEqual(decision.paths, self.FILES[1:2])
        decision = self.decide("Explain it.", EarlierTurn(
            1, "Read elm.md.", source_resolution=_saved("unresolved")))
        self.assertEqual(decision.status, "unresolved")

    def test_router_is_not_asked_about_the_only_document(self):
        """After a question about it, one that names nothing."""
        question = "Which wood was the hardest?"
        about = EarlierTurn(1, "Who wrote it?", (_OAK,),
                            source_resolution=_saved("restricted", "oak.md"))
        self.assertEqual(self.decide(question, about).status, "project")
        # With a second document, or after one about another file, it is.
        for documents, name, reply, status, paths in (
            ((_OAK, _PINE), "oak.md", "SAME", "restricted", (_OAK,)),
            ((_OAK,), "refs.bib", "SAME", "restricted", self.FILES[1:2]),
            ((_OAK,), "refs.bib", "ALL", "project", ()),
        ):
            with self.subTest(documents=documents, name=name, reply=reply):
                router = Mock(return_value=reply)
                decision = resolve_documents(
                    ToolRequest(question, question, earlier=(EarlierTurn(
                        1, "Read it.", _paths(name),
                        source_resolution=_saved("restricted", name)),)),
                    router, self.FILES, documents=documents)
                self.assertEqual((decision.status, decision.paths),
                                 (status, paths))
                router.assert_called_once()

    def test_files_of_a_document_do_not_count_beside_it(self):
        two = {"documents": (_OAK, _PINE), "widen": True}
        for used, paths in (
            (("oak.md", "supplement.md", "refs.bib"), (_OAK,)),
            (("supplement.md",), ()),
        ):
            with self.subTest(used=used):
                decision = self.decide(
                    "Who wrote it?", _searched(2, *used),
                    _searched(1, "pine.md"), **two)
                self.assertEqual(decision.paths, paths)
                self.assertTrue(decision.resolved)


# KiLinSystemTests 070 (writing), 140 (bibliographies) and 200 (integrated
# workflow), with 200's recorded source-card titles.
_F070 = _paths("draft.txt", "study_a.txt")
_T070 = (
    EarlierTurn(2, "Prepare a technical summary of draft.txt using the "
                "technical_summary template.", _paths("draft.txt"),
                source_resolution=_saved("restricted", "draft.txt")),
    EarlierTurn(1, "List available templates."),
)
_F140 = _paths("SI.tex", "article.tex", "biblio.bib", "control.tex",
               "control_refs.bib", "matched_study.md", "unrelated_refs.bib")
_F200 = _paths("SI.tex", "article.tex", "biblio.bib",
               "softwarex-osp-template.tex", "study_a.txt", "study_b.txt",
               "study_c.txt")
_CARDS200 = {
    Path("article.tex"): {"title": "\\kilin{}: Your Own Private AI "
                                   "Assistant", "year": ""},
    Path("SI.tex"): {"title": "Your Own Private AI Assistant", "year": ""},
    Path("softwarex-osp-template.tex"): {
        "title": "Title (SoftwareName: Then a short title)", "year": "",
    },
    Path("study_a.txt"): {"title": "Correcting synthetic image drift with "
                                   "fixed fluorescent beads", "year": "2026"},
    Path("study_b.txt"): {"title": "Synthetic fluorescence fading at two "
                                   "exposure times", "year": "2026"},
    Path("study_c.txt"): {"title": "Synthetic temperature sensitivity of "
                                   "image drift", "year": "2026"},
}
_Q200_10 = ("Use the project_overview template to summarize this "
            "collection. Distinguish the three fictional studies, the KíLín "
            "article and supplement, bibliography and journal guide.")


class TestUnmatchedMentions(_SystemTestCase):
    """Which unidentified mentions stop a request."""

    def test_pronoun_this_is_not_a_described_operand(self):
        """070 Q8 and Q9 name study_a.txt."""
        q8 = ("Write a report of study_a.txt using the technical_summary "
              "template. Clearly identify this as a synthetic study.")
        q9 = ("Write a report of study_a.txt using the research_briefing "
              "template. Clearly identify this as a synthetic study.")
        t8 = EarlierTurn(3, q8, _paths("study_a.txt"),
                         source_resolution=_saved("restricted", "study_a.txt"))
        for question, earlier in ((q8, _T070), (q9, (t8, *_T070))):
            for cards in ({}, {Path("study_a.txt"): _CARDS200[
                    Path("study_a.txt")]}):
                with self.subTest(question=question, cards=bool(cards)):
                    decision, _ = self.decide(
                        question, _F070, earlier, cards=cards,
                    )
                    self.assertEqual(
                        (decision.status, decision.paths, decision.reason),
                        ("restricted", _paths("study_a.txt"),
                         "named in the question"),
                    )

    def test_descriptions_are_parts_of_a_whole_project_request(self):
        """200 Q10, whether or not "the KíLín article" fits a card."""
        fitting = {**_CARDS200, Path("article.tex"): {
            "title": "KíLín: Your Own Private AI Assistant", "year": "",
        }}
        for cards in (_CARDS200, fitting):
            with self.subTest(fits=cards is fitting):
                decision, router = self.decide(_Q200_10, _F200, cards=cards)
                self.assertEqual((decision.status, decision.paths),
                                 ("project", ()))
                self.assertEqual(decision.mentions, ("the kílín article",))
                router.assert_not_called()

    def test_unmatched_description_still_stops_a_narrower_request(self):
        for question in (
            "Summarize the BRAPH paper in this collection.",
            "Summarize study_a.txt and the BRAPH paper.",
            "Compare the BRAPH paper and this collection.",
        ):
            with self.subTest(question=question):
                decision, _ = self.decide(question, _F200, cards=_CARDS200)
                self.assertEqual(decision.status, "unresolved")
                self.assertIn("could not be identified: the braph paper",
                              decision.reason)

    def test_only_a_name_or_a_year_stops_a_request(self):
        """What a question calls a paper is often a part of one."""
        cards = {path: {**card, "year": "2026"}
                 for path, card in _CARDS200.items()}
        for question, name in (
            ("Summarize the Miller paper.", "the miller paper"),
            ("Compare study_a.txt with the lee25 paper.", "the lee25 paper"),
            ("What does the Miller et al. study find?",
             "the miller et al. study"),
            ("Summarize the 2011 paper.", "the 2011 paper"),
            ("Summarize the paper from 2011.", "the paper from 2011"),
            ("How does the first BRAPH framework work?",
             "the first braph framework"),
        ):
            with self.subTest(question=question):
                decision, _ = self.decide(question, _F200, cards=cards)
                self.assertEqual(decision.status, "unresolved")
                self.assertIn(f"could not be identified: {name}.",
                              decision.reason)
        for question in (
            "What is the title of the paper?",
            "Who are the authors of this article?",
            "Write the abstract of our manuscript.",
            "Summarize the Results of paper 2.",
            "Shorten the current manuscript.",
            "Summarize the full paper.",
            "What does the ablation study show?",
            "What does the bleaching paper say?",
            "How does the BRAPH software work?",
        ):
            with self.subTest(question=question):
                decision, _ = self.decide(question, _F200, cards=cards)
                self.assertEqual((decision.status, decision.paths),
                                 ("project", ()))
        # A file that is named as well is the document.
        decision, _ = self.decide(
            "Improve the methods section of our manuscript using "
            "study_a.txt.", _F200, cards=cards)
        self.assertEqual((decision.status, decision.paths),
                         ("restricted", _paths("study_a.txt")))

    def test_name_in_a_description_can_be_that_of_a_file(self):
        known = _paths("smith2020.pdf", "lee21.pdf", "hinton.pdf",
                       "notes.txt")
        for question, names in (
            ("What does the Smith paper say?", ["smith2020.pdf"]),
            ("What does the Hinton article say?", ["hinton.pdf"]),
            ("Compare the Smith paper with the Lee paper.",
             ["smith2020.pdf", "lee21.pdf"]),
            ("Compare the methods of the Smith & Lee paper.",
             ["smith2020.pdf", "lee21.pdf"]),
        ):
            with self.subTest(question=question):
                decision, _ = self.decide(question, known)
                self.assertEqual((decision.status, set(decision.paths)),
                                 ("restricted", set(_paths(*names))))
        decision, _ = self.decide(
            "Compare the Smith paper with the Miller paper.", known)
        self.assertEqual((decision.status, decision.paths),
                         ("unresolved", _paths("smith2020.pdf")))

    def test_software_with_several_papers_is_a_topic(self):
        cards = {Path(name): {"title": title, "year": year}
                 for name, title, year in (
                     ("study_a.txt", "BRAPH: graph software", "2017"),
                     ("study_b.txt", "BRAPH 2: a framework", "2026"))}
        for question, status in (
            ("What can the BRAPH software do?", "project"),
            ("What can the earlier BRAPH software do?", "restricted"),
            ("Summarize the BRAPH paper.", "ambiguous"),
        ):
            with self.subTest(question=question):
                decision, _ = self.decide(question, _F200, cards=cards)
                self.assertEqual(decision.status, status)

    def test_file_the_question_calls_missing_is_a_topic(self):
        """140 Q8, after the reference check of article.tex."""
        question = (
            "Explain the difference between a missing BibTeX file "
            "(si_additions.bib) and a cited paper whose full text is "
            "unavailable locally. Can either absence establish that a "
            "scientific claim is false? Explain without running another "
            "reference check."
        )
        earlier = (EarlierTurn(
            2, "Check references in article.tex using the local "
            "bibliography and available source files. Identify missing "
            "references without claiming that unavailable papers are false.",
            _paths("article.tex"),
            source_resolution=_saved("restricted", "article.tex"),
        ),)
        for reply, status, paths in (
            ("SAME", "restricted", _paths("article.tex")),
            ("ALL", "project", ()),
        ):
            with self.subTest(reply=reply):
                decision, router = self.decide(
                    question, _F140, earlier, reply=reply,
                )
                self.assertEqual((decision.status, decision.paths),
                                 (status, paths))
                router.assert_called_once()
        decision, _ = self.decide(question, _F140)
        self.assertEqual(decision.status, "project")
        decision, _ = self.decide(
            "What would change if a hypothetical extra.bib were added?",
            _F140,
        )
        self.assertEqual(decision.status, "project")

    def test_unknown_file_still_stops_the_request(self):
        for question, name in (
            ("Read missing.pdf.", "missing.pdf"),
            ("Summarize the missing file notes.pdf.", "notes.pdf"),
            ("Compare article.tex with si_additions.bib.",
             "si_additions.bib"),
            ("What does CONTRIBUTING.md say about tests?", "contributing.md"),
            ("What is written in changes.txt?", "changes.txt"),
            ("Give me the abstract of lee.pdf.", "lee.pdf"),
            ("According to spec.pdf, what should it load?", "spec.pdf"),
            ("Based on lee.pdf, write an introduction.", "lee.pdf"),
            ("Is there an error in chapter2.tex?", "chapter2.tex"),
            ("Write a summary of lee.pdf.", "lee.pdf"),
            ("Write a reply to reviewer2.docx.", "reviewer2.docx"),
            ("Read `lee.pdf`!", "lee.pdf"),
            ('Read this: "Annual report.pdf"', "report.pdf"),
            ("We have report.pdf. Summarize it.", "report.pdf"),
            ("lee.pdf: what is the main result?", "lee.pdf"),
            ("Has article.tex the same results as lee.pdf?", "lee.pdf"),
        ):
            with self.subTest(question=question):
                decision, _ = self.decide(question, _F140)
                self.assertEqual(
                    (decision.status, decision.reason),
                    ("unresolved", "A named or described source could not "
                     f"be identified: {name}."),
                )


class TestUseOfDocuments(_SystemTestCase):
    """A request can name a document without asking for what is in it."""

    known = _paths("smith2020.pdf", "lee21.pdf", "draft.docx", "main.py",
                   "loader.py", "config.toml", "README.md")
    cards = {path: {"title": title, "authors": authors}
             for path, title, authors in zip(known, (
                 "Dyes in water", "Noise of cameras"), ("J. Smith", "M. Lee"))}

    def check(self, questions, status, *names, tool=None, earlier=()):
        """Check a session, and a tool that reads documents."""
        for question in questions:
            for widen, expected in ((True, status), (False, tool or status)):
                with self.subTest(question=question, widen=widen):
                    decision, _ = self.decide(
                        question, self.known, earlier, cards=self.cards,
                        widen=widen)
                    self.assertEqual(decision.status, expected)
                    self.assertEqual(
                        {path.name for path in decision.paths},
                        set() if expected == "project" else set(names))

    def test_unknown_file_that_the_request_does_not_ask_to_read(self):
        self.check((
            "Which function writes report.pdf?",
            "Where is results.txt saved?",
            "What does the program do with input.txt?",
            "Explain the line open('output.txt', 'w').",
            "Why do I get FileNotFoundError: data.txt?",
            "Change the output file from output.txt to results.txt.",
            "How can I convert notes.md to notes.pdf in Python?",
            "Is log.txt written while the program runs?",
            "The folder must have a Licence.txt file.",
            "Write a function that reads data.txt and returns a list.",
            "Write a CONTRIBUTING.md.",
            "Write a summary of all papers to summary.md.",
            "Save a table of all methods as table.md.",
            # "It" is the folder or the program.
            "The program writes log.txt to a folder. Why is it slow?",
            # A statement, and a text to work on.
            "The data are in archive.txt. It is large.",
            "Improve this sentence: The values are in results.txt.",
            "Proofread this.\n\nIn methods.pdf, the laser is described.",
            'Shorten: "The protocol is described in protocol.pdf."',
        ), "project")
        self.check((
            "How does main.py create summary.md?",
            "main.py crashes if input.txt has no header. Why?",
        ), "restricted", "main.py")

    def test_documents_that_are_left_out(self):
        self.check((
            "Summarize all papers except lee21.pdf.",
            "Summarize all papers except the Lee paper.",
            "Summarize all papers except the Miller paper.",
            "Compare all papers, but not lee21.pdf and draft.docx.",
            "What do the papers other than lee21.pdf say about noise?",
            "Ignore draft.docx. What do the papers say about noise?",
            "Write an abstract. Do not cite lee21.pdf.",
        ), "project")
        self.check((
            "Use smith2020.pdf instead of lee21.pdf.",
            "Summarize smith2020.pdf, not lee21.pdf.",
        ), "restricted", "smith2020.pdf")

    def test_those_who_cite_or_use_a_document_are_searched(self):
        questions = (
            "Which papers cite the {} paper?", "Who cites the {} paper?",
            "Does my draft cite the {} paper?",
            "Is the {} paper mentioned anywhere?",
            "How often has the {} paper been cited?",
            "Where should I cite the {} paper?",
            "Find papers discussing the {} paper.",
        )
        self.check([question.format("Lee") for question in questions],
                   "preferred", "lee21.pdf", tool="project")
        self.check(("Who cites the Lee paper? How does it differ from "
                    "ours?",), "preferred", "lee21.pdf", tool="project")
        # A cited paper need not be there.
        self.check([question.format("Miller") for question in questions],
                   "project")
        # It is cited, but no longer selected.
        decision, _ = self.decide(
            "Which papers cite the Lee paper?", self.known, cards=self.cards,
            selected=self.known[:1], widen=True)
        self.assertEqual((decision.status, decision.paths), ("project", ()))
        self.check(("Where is loader.py used?", "Which modules import "
                    "loader.py?", "What happens if I change loader.py?"),
                   "preferred", "loader.py", tool="project")
        self.check(("Write a README.md for this project.",),
                   "preferred", "README.md", tool="project")
        # The other one tells whether it cites them.
        self.check(("Does draft.docx cite the Lee paper?",),
                   "restricted", "draft.docx", "lee21.pdf")
        self.check(("Does draft.docx cite the Miller paper?",),
                   "restricted", "draft.docx")
        self.check((
            "Discuss the Lee paper.", "Can you discuss the Lee paper?",
            "What does the Lee paper cite?",
            "What is cited in the Lee paper?",
            "We cite the Lee paper for this. Is it right?",
        ), "restricted", "lee21.pdf")

    def test_request_that_needs_other_documents_too(self):
        self.check((
            "Do our results agree with the Lee paper?",
            "What does lee21.pdf say, and what do the other papers say?",
            "Which papers use the same camera as lee21.pdf?",
            "Which papers support the claims of the Lee paper?",
            "Find papers similar to lee21.pdf.",
            "Is the result of lee21.pdf confirmed by others?",
            "Use lee21.pdf to improve my introduction.",
            "Do these papers agree with lee21.pdf?",
            "Summarize the project, above all lee21.pdf.",
            "Does lee21.pdf agree with previous work?",
            "Does lee21.pdf use the same camera as our experiment?",
            "Does lee21.pdf leave out any of our results?",
            "Do lee21.pdf and the later notes give the same exposure?",
            "Does any source before lee21.pdf state a temperature?",
            "Is there anything about noise outside lee21.pdf?",
            "Check the numbers in lee21.pdf against the protocol.",
            "Which papers of the project does lee21.pdf not cite?",
            "Frame 3 is left out in lee21.pdf. How many remain? Cite both "
            "files.",
        ), "preferred", "lee21.pdf", tool="restricted")
        self.check((
            "Find a source for the first sentence of draft.docx.",
            "Which papers should I cite in draft.docx?",
        ), "preferred", "draft.docx", tool="restricted")
        self.check(("Is README.md up to date with the code?",),
                   "preferred", "README.md", tool="restricted")
        # The named one has the answer.
        self.check((
            "Which studies does lee21.pdf review?",
            "Give me an overview of lee21.pdf for my thesis.",
            "List all papers in lee21.pdf.",
            "What do the papers cited in lee21.pdf measure?",
            "Summarize the Lee paper for my talk.",
        ), "restricted", "lee21.pdf")
        self.check(("What are our results in draft.docx?",),
                   "restricted", "draft.docx")

    def test_model_for_the_form(self):
        """What the text is about has to be found in the others."""
        self.check((
            "Write an abstract in the style of lee21.pdf.",
            "Draft a conclusion on our two dyes in the same format as the "
            "Lee paper.",
            "Make a table of the lasers with the same columns as the one in "
            "lee21.pdf.",
            "Follow the layout of lee21.pdf and write a report on the "
            "camera.",
            "Write a methods section that is structured like lee21.pdf.",
            "Use lee21.pdf as a template for a report on the camera.",
            "Write a caption for the first image like those in lee21.pdf.",
            "Write a conclusion that sounds like the Lee paper.",
            "Write a poster text, modelled on lee21.pdf.",
            "Write a caption in lee21.pdf's style.",
            "Draft a title that is as short as that of lee21.pdf.",
            "List the dyes in a table, with their names as in lee21.pdf, and "
            "write a caption.",
            "Write an introduction that matches lee21.pdf.",
            "Write an invitation along the lines of the Lee paper.",
            "Write a title inspired by lee21.pdf.",
            "Write an abstract similar in length to lee21.pdf.",
            "Write an abstract with as many words, and give it the same "
            "number of sentences as lee21.pdf.",
            "I need a cover letter. The Lee paper is a good example.",
        ), "preferred", "lee21.pdf", tool="restricted")
        # A new file does not tell what it is about, also if it is there.
        self.check(("Write a README.md in the style of draft.docx.",),
                   "preferred", "README.md", "draft.docx", tool="restricted")
        # The form of the document itself, or that of something else.
        self.check((
            "Is there a mistake in the layout of lee21.pdf?",
            "Does the abstract have the same style as the text of lee21.pdf?",
            "Describe the style of lee21.pdf.",
            "What is the format of the table in lee21.pdf?",
            "Follow the steps in lee21.pdf and list the times.",
            "Summarize lee21.pdf in the style of a newspaper.",
            "Shorten lee21.pdf in the same tone.",
        ), "restricted", "lee21.pdf")
        # With the document that it is about, both are enough.
        self.check((
            "Rewrite draft.docx in the style of the Lee paper.",
            "Shorten draft.docx and use lee21.pdf as a model.",
        ), "restricted", "draft.docx", "lee21.pdf")
        turns = [EarlierTurn(1, "Compare them.", _paths(*names),
                             source_resolution=_saved("restricted", *names))
                 for names in (("smith2020.pdf",),
                               ("smith2020.pdf", "draft.docx"))]
        self.check(("Write an abstract on our dyes in the style of that "
                    "paper.",), "preferred", "smith2020.pdf",
                   tool="restricted", earlier=turns[:1])
        self.check(("Write a table of that comparison.",), "restricted",
                   "smith2020.pdf", "draft.docx", earlier=turns[1:])

    def test_each_step_of_a_request(self):
        """Behind "Read A", "the functions" are those of A."""
        self.check((
            "Read main.py and list the functions.",
            "Open main.py. Which functions are never called?",
            "main.py: which files does it write?",
            "For main.py, list the classes and functions.",
            "Read main.py and explain the code.",
            "Which function reads the data? Use main.py.",
            "List the functions that main.py defines.",
        ), "restricted", "main.py")
        self.check((
            "Read draft.docx and check the sources.",
            "Look at draft.docx and shorten our introduction.",
            "In draft.docx, what are our main results?",
            "What does draft.docx say about our results?",
            "Which earlier studies does draft.docx cite?",
            "What is the first result of draft.docx, and which other results "
            "are there?",
            "What temperature does draft.docx report in both parts?",
            "Summarize draft.docx and list our main results.",
            "Read draft.docx. What is the aim? What are our main results?",
        ), "restricted", "draft.docx")
        # Others can be needed in a later step, or in an earlier one.
        self.check((
            "Read lee21.pdf and find other papers on noise.",
            "Read lee21.pdf and tell me which papers support it.",
            "Summarize lee21.pdf. Do our results agree?",
            "Summarize lee21.pdf. What do the papers say about noise?",
            "What does lee21.pdf report, and what did we find?",
            "What does lee21.pdf report, and why? What did we find?",
            "What temperature does lee21.pdf report, and how many runs did "
            "the original experiment need?",
            "For each paper, tell me whether it agrees with lee21.pdf.",
        ), "preferred", "lee21.pdf", tool="restricted")
        self.check((
            "Summarize lee21.pdf and draft.docx. Cite both files.",
            "Read draft.docx. Does the paper by Lee support it?",
        ), "restricted", "lee21.pdf", "draft.docx")

    def test_reference_to_an_earlier_document_beside_a_named_one(self):
        turns = [(EarlierTurn(
            1, "Compare them.", _paths(*names),
            source_resolution=_saved("restricted", *names)),)
            for names in (("smith2020.pdf",), ("smith2020.pdf", "draft.docx"))]
        self.check(("Does it cite lee21.pdf?", "Which papers does it cite?"),
                   "restricted", "smith2020.pdf", earlier=turns[0])
        self.check(("Do our results agree with it?", "Which papers cite it?",
                    "Is this paper cited anywhere?"), "preferred",
                   "smith2020.pdf", tool="restricted", earlier=turns[0])
        # "It" is the Lee paper.
        self.check(("Is lee21.pdf cited anywhere? What does it show?",),
                   "preferred", "lee21.pdf", tool="project",
                   earlier=turns[0])
        self.check(("Do both papers cite lee21.pdf?", "Do both papers agree?"),
                   "restricted", "smith2020.pdf", "draft.docx",
                   earlier=turns[1])
        self.check(("Do our results agree with both papers?",), "preferred",
                   "smith2020.pdf", "draft.docx", tool="restricted",
                   earlier=turns[1])


# KiLinSystemTests 200, chat 1: a comparison, then a report on one study.
_T200_1 = EarlierTurn(
    1, "Compare the methods and reported results in study_a.txt and "
    "study_b.txt. Identify both as synthetic and keep their measurements "
    "separate.", _paths("study_a.txt", "study_b.txt"),
    source_resolution=_saved("restricted", "study_a.txt", "study_b.txt"),
)
_T200_2 = EarlierTurn(
    2, "Write a research_briefing report of study_a.txt using that "
    "template. Preserve its synthetic-data label.", _paths("study_a.txt"),
    source_resolution=_saved("restricted", "study_a.txt"),
)
_Q200_9 = ("Revisit our first comparison using study_c.txt too. Identify the "
           "added evidence and retain each study's limits.")


class TestAuthors(_SystemTestCase):
    """A word names a document by its author only if it is used as a name."""

    def test_author_of_the_metadata_can_be_written_in_small_letters(self):
        """Only if the question has no capital letter at all."""
        known = _paths("smith2020.pdf", "memory_2019.pdf", "park_notes.md",
                       "young18.pdf")
        cards = {path: {"authors": authors} for path, authors in zip(
            known, ("J. Smith1, A. Kumar2", "S. Rossi", "S. Park", "T. Young"),
            strict=True)}
        for question, name in (
            ("what does smith say about dyes?", "smith2020.pdf"),
            ("Smith uses a dye. Which one?", "smith2020.pdf"),
            ("Are the young mice faster?", None),
            ("How does memory decay?", None),
            # Without a number, the file name can be about anything.
            ("Which mice were kept in the park?", None),
        ):
            with self.subTest(question=question):
                decision, router = self.decide(question, known, cards=cards)
                self.assertEqual(decision.paths, _paths(name) if name else ())
                self.assertEqual(
                    decision.status, "restricted" if name else "project")
                self.assertEqual(
                    self.decide(question, known)[0].status, "project")
                router.assert_not_called()


class TestComparisonFollowUps(_SystemTestCase):
    """Follow-ups to an earlier comparison and to a set of studies."""

    def test_earlier_comparison_extended_by_a_named_file(self):
        """200 Q9: the router related both earlier turns of the chat."""
        unlinked = EarlierTurn(
            2, _T200_2.question, _T200_2.paths, linked=False,
            source_resolution=_T200_2.source_resolution,
        )
        for earlier in ((_T200_2, _T200_1), (unlinked, _T200_1)):
            with self.subTest(linked=earlier[0].linked):
                decision, router = self.decide(_Q200_9, _F200, earlier)
                self.assertEqual(
                    (decision.status, decision.paths, decision.antecedents),
                    ("restricted",
                     _paths("study_a.txt", "study_b.txt", "study_c.txt"),
                     (1,)),
                )
                self.assertEqual(
                    decision.reason,
                    "named in turn 1 and named in the question",
                )
                router.assert_not_called()

    def test_one_earlier_document_is_not_a_comparison_set(self):
        decision, _ = self.decide(_Q200_9, _F200, (_T200_2,))
        self.assertEqual(
            (decision.status, decision.reason),
            ("unresolved", "The comparison refers to a document that could "
             "not be identified."),
        )

    def test_comparison_reference_prefers_comparison_turns(self):
        later = EarlierTurn(
            3, "Compare study_a.txt and study_c.txt.",
            _paths("study_a.txt", "study_c.txt"),
            source_resolution=_saved("restricted", "study_a.txt",
                                     "study_c.txt"),
        )
        for question, earlier, paths, turn in (
            ("Summarize that comparison.", (_T200_2, _T200_1),
             ("study_a.txt", "study_b.txt"), 1),
            ("Summarize that comparison.", (later, _T200_2, _T200_1),
             ("study_a.txt", "study_c.txt"), 3),
            ("Summarize our first comparison.", (later, _T200_2, _T200_1),
             ("study_a.txt", "study_b.txt"), 1),
        ):
            with self.subTest(question=question, turns=len(earlier)):
                decision, _ = self.decide(question, _F200, earlier)
                self.assertEqual(
                    (decision.status, decision.paths, decision.antecedents),
                    ("restricted", _paths(*paths), (turn,)),
                )
        # 020 Q7, unchanged.
        decision, _ = self.decide(
            "Summarize that comparison as two differences and one shared "
            "principle. Attribute each claim to its physical paper.", _F020,
            (EarlierTurn(
                1, "Compare the methods described in patil25deep.pdf and "
                "tiunn26braph2.pdf.", _F020,
                source_resolution=_saved("restricted", *(
                    path.name for path in _F020)),
            ),),
        )
        self.assertEqual((decision.status, decision.paths),
                         ("restricted", _F020))

    def test_what_documents_are_compared_with(self):
        """Only a document that is not named stops a comparison."""
        known = _paths("smith2020.pdf", "lee21.pdf", "draft.md")
        one, two = _paths("smith2020.pdf"), _paths("smith2020.pdf",
                                                   "lee21.pdf")
        for status, paths, questions in (
            # Anything else can be anywhere in the project.
            ("preferred", one, (
                "Compare our results with smith2020.pdf.",
                "Compare our results to the Smith paper.",
                "Compare the draft against the file smith2020.pdf and tell "
                "me what is missing.",
                "Our approach versus smith2020.pdf?",
                "How do our results differ from smith2020.pdf?",
                "What is the difference between our results and the Smith "
                "paper?",
                "Compare smith2020.pdf with our results.",
                "Compare smith2020.pdf and our results.",
                "Compare the Smith paper to previous work.",
                "How does smith2020.pdf differ from the usual approach?",
                "Compare the method of smith2020.pdf with the usual one.",
                "Read smith2020.pdf and compare it with our results.",
                "Explain the Smith paper. How does it differ from the usual "
                "approach?",
                "Read smith2020.pdf and compare the method with ours.",
                "Read smith2020.pdf and compare our results with it.",
                "Compare smith2020.pdf with fluorescence.",
                "Compare smith2020.pdf with the first draft.",
            )),
            ("preferred", two, (
                "Compare smith2020.pdf and lee21.pdf with our results.",
                "Compare smith2020.pdf with lee21.pdf and the literature.",
                "Compare our results with smith2020.pdf and lee21.pdf.",
                "Compare smith2020.pdf and lee21.pdf with the usual "
                "approach.",
            )),
            # A part of the document, or an instruction.
            ("restricted", one, (
                "Compare the strengths and weaknesses of the Smith paper.",
                "Compare the values in smith2020.pdf.",
                "Compare the values in smith2020.pdf from 2019 to 2021.",
                "Compare the abstract of smith2020.pdf with its conclusion.",
                "Compare the abstract of smith2020.pdf with the conclusion.",
                "How does Figure 1 of smith2020.pdf differ from Figure 2?",
                "How do the values in Table 1 of the Smith paper differ from "
                "those in Table 2?",
                "Compare the first experiment in smith2020.pdf with the "
                "second one.",
                "Read smith2020.pdf and compare the two dyes.",
                "Compare the dyes in smith2020.pdf and explain it to a "
                "student.",
                "Compare the two dyes in smith2020.pdf and list the limits.",
                "Compare all studies in smith2020.pdf.",
                "What is the difference between the dyes according to "
                "smith2020.pdf?",
                "Agree with smith2020.pdf.",
            )),
            ("restricted", two, (
                "Compare smith2020.pdf and lee21.pdf and list the methods.",
                "Read smith2020.pdf and compare it with lee21.pdf.",
                "Summarize the Smith paper. How does it differ from the Lee "
                "paper?",
                "Read smith2020.pdf. How does the paper by Lee differ from "
                "it?",
                "Explain the method of the Smith paper and compare it with "
                "the method of the Lee paper.",
                "Compare smith2020.pdf with lee21.pdf and explain how it "
                "differs.",
                "Compare smith2020.pdf and lee21.pdf and save it as x.md.",
                "Compare smith2020.pdf with lee21.pdf with regard to cost.",
                "Compare smith2020.pdf and lee21.pdf with a clear focus on "
                "noise.",
                "Compare smith2020.pdf and lee21.pdf to find the newer one.",
                "What are the differences between smith2020.pdf and "
                "lee21.pdf and their causes?",
            )),
            ("restricted", (known[0], known[2]), (
                "Compare draft.md with the Smith paper.",
            )),
            # A document, but not which one.
            ("unresolved", one, (
                "Compare smith2020.pdf with another paper.",
                "Compare smith2020.pdf and an unknown article.",
                "Read smith2020.pdf and compare it with another paper.",
                "Compare these studies with smith2020.pdf.",
            )),
            ("unresolved", two, (
                "Compare smith2020.pdf and lee21.pdf with some other paper.",
            )),
        ):
            for question in questions:
                with self.subTest(question=question):
                    decision, router = self.decide(
                        question, known, widen=True)
                    self.assertEqual(decision.status, status)
                    self.assertEqual(set(decision.paths), set(paths))
                    router.assert_not_called()
                    # A tool that reads documents takes the named ones alone.
                    decision, _ = self.decide(question, known)
                    self.assertEqual(
                        decision.status,
                        "restricted" if status == "preferred" else status)
                    self.assertEqual(set(decision.paths), set(paths))

    def test_what_earlier_documents_are_compared_with(self):
        known = _paths("a.pdf", "b.pdf", "c.pdf", "d.pdf")
        for before, question, status, number in (
            (1, "Compare it with b.pdf and list the methods.",
             "restricted", 2),
            (1, "What is the difference between it and b.pdf?",
             "restricted", 2),
            (1, "How does it compare with the literature?", "preferred", 1),
            (1, "Compare it with b.pdf and our results.", "preferred", 2),
            (1, "Compare it with another paper.", "unresolved", 1),
            (2, "Compare both papers with regard to cost.", "restricted", 2),
            (2, "Compare both papers with our results.", "preferred", 2),
            (2, "Compare both papers with another paper.", "unresolved", 2),
            (2, "Compare both papers with c.pdf.", "restricted", 3),
            (3, "Compare these papers with d.pdf.", "restricted", 4),
            # Two are meant, but three were compared.
            (3, "Compare both papers with d.pdf.", "unresolved", None),
            # The named ones are meant, not the earlier ones.
            (2, "Compare these papers: c.pdf and d.pdf.", "restricted", 2),
            (2, "Compare the methods in c.pdf too.", "restricted", 1),
            (1, "Read c.pdf and compare it with d.pdf.", "restricted", 2),
            (1, "Read c.pdf and compare it with our results.",
             "preferred", None),
            # Without anything else, the earlier one is meant as well.
            (1, "Read c.pdf and tell me how it differs.", "restricted", 2),
            (1, "Read c.pdf and compare it with that paper.",
             "restricted", 2),
            (1, "Compare c.pdf with it.", "restricted", 2),
        ):
            with self.subTest(question=question, before=before):
                names = [path.name for path in known[:before]]
                turn = EarlierTurn(1, "Compare them.", known[:before],
                                   source_resolution=_saved(
                                       "restricted", *names))
                decision, router = self.decide(
                    question, known, (turn,), widen=True)
                self.assertEqual(decision.status, status)
                if number is not None:
                    self.assertEqual(len(decision.paths), number)
                if status == "preferred" and number == before:
                    self.assertEqual(decision.reason, "named in turn 1")
                router.assert_not_called()

    def test_words_for_the_documents_of_an_earlier_turn(self):
        known = _paths("a.pdf", "b.pdf", "c.pdf", "d.pdf")
        for question, status, fitting in (
            ("What do both papers say?", "restricted", (2,)),
            ("What do these papers have in common?", "restricted", (2, 3)),
            ("What do the two papers have in common?", "restricted", (2,)),
            ("Compare these 3 studies.", "restricted", (3,)),
            ("Which of the two is newer?", "restricted", (2,)),
            ("Which of the three uses a dye?", "restricted", (3,)),
            ("Do both agree?", "restricted", (2, 3)),
            ("Compare the two papers with d.pdf.", "restricted", (2,)),
            ("Do our results agree with the two papers?", "preferred", (2,)),
            # Not documents, or not the earlier ones.
            ("How do the two methods differ?", "", ()),
            ("Is it both fast and cheap?", "", ()),
            ("Compare two papers.", "", ()),
        ):
            for number in (2, 3):
                names = [path.name for path in known[:number]]
                turn = EarlierTurn(1, "Compare them.", known[:number],
                                   source_resolution=_saved(
                                       "restricted", *names))
                with self.subTest(question=question, number=number):
                    decision, _ = self.decide(
                        question, known, (turn,), widen=True)
                    found = decision.paths[:number] == known[:number]
                    if number in fitting:
                        self.assertEqual((decision.status, found),
                                         (status, True))
                    else:
                        self.assertFalse(decision.resolved and found)

    def test_comparison_without_a_document_searches_the_project(self):
        for question in (
            "How does Raman scattering compare with fluorescence?",
            "Compare load_data with read_data.",
            "Compare our results with the literature.",
            "Compare the results with the others.",
            "Connect the findings on noise to a different field, with "
            "evidence.",
        ):
            with self.subTest(question=question):
                decision, router = self.decide(question, _F200, widen=True)
                self.assertEqual(
                    (decision.status, decision.paths), ("project", ()))
                router.assert_not_called()
        # After a question about a document, the router tells whether it is
        # still meant, as for any other question.
        for reply, status in (("ALL", "project"), ("SAME", "restricted")):
            decision, router = self.decide(
                "Compare the red light with the green one.", _F200,
                (_T200_2,), reply=reply)
            self.assertEqual(decision.status, status)
            router.assert_called_once()

    def test_named_file_against_all_studies_is_preferred(self):
        """200 Q3, the first turn of a new chat."""
        decision, router = self.decide(
            "How does study_c.txt change the comparison? Do its results "
            "justify a general conclusion across all three fictional "
            "studies?", _F200, cards=_CARDS200,
        )
        self.assertEqual(
            (decision.status, decision.paths, decision.reason),
            ("preferred", _paths("study_c.txt"), "named in the question"),
        )
        self.assertEqual(decision.scope().mode, "preferred")
        router.assert_not_called()
        decision, _ = self.decide(
            "Compare study_c.txt with these studies.", _F200,
        )
        self.assertEqual(decision.status, "unresolved")


if __name__ == "__main__":
    unittest.main()
