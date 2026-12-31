"""Verify independent evidence limits and honest source coverage.

The budgeter is pure and requires neither an embedding nor a chat model.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unittest

from kilin.rag import Evidence
from kilin.source_views import SourceGroup
from kilin.retrievals.evidence_budget import (
    EvidenceLimits,
    allocate_evidence,
    allocate_group_evidence,
    coverage_report,
    evidence_block,
    evidence_tokens,
    without_headers,
)


def _item(source: str, number: int, text: str = "data") -> Evidence:
    """Make an original-chunk evidence record with stable coordinates.

    Parameters
    ----------
    source: str
        Relative source path.
    number: int
        One-based citation and source-line number.
    text: str, optional
        Passage contents. Defaults to ``"data"``.

    Returns
    -------
    Evidence
        A source-backed passage usable in a complete answer.

    """

    return Evidence(number, Path(source), number, number, None, text)


class TestCopiedHeaders(unittest.TestCase):
    """Take out where a passage stands, and nothing that a user wrote."""

    ITEMS = (_item("play.md", 1, "The ghost sleeps."),
             _item("props.txt", 2, "One lamp."))

    def test_line_in_front_of_a_text_is_taken_out(self):
        for text, expected, removed in (
            ("play.md:1-1\nA ghost sleeps.", "A ghost sleeps.", 1),
            ("play.md:1-1  \n\nA ghost sleeps.", "A ghost sleeps.", 1),
            ("Here it is:\n\nplay.md:1-1\n\nA ghost.\n\nprops.txt:2-2\n"
             "A lamp.",
             "Here it is:\n\nA ghost.\n\nA lamp.", 2),
            ("Here it is:\nplay.md:1-1\nA ghost.", "Here it is:\nA ghost.",
             1),
            # The empty lines of the text itself stay.
            ("Here it is:\nplay.md:1-1\n\nA ghost.\n\n\nThe end.\n",
             "Here it is:\n\nA ghost.\n\n\nThe end.\n", 1),
            ("play.md:1-1\nA ghost.\n\n\nThe end.\n",
             "A ghost.\n\n\nThe end.\n", 1),
        ):
            with self.subTest(text=text):
                self.assertEqual(
                    without_headers(text, self.ITEMS, "Shorten play.md."),
                    (expected, removed))

    def test_everything_else_stays(self):
        for text in (
            "A ghost sleeps.\n\n\nAnd wakes.\n",
            "play.md:1-3\nA ghost sleeps.",
            "The ghost is in play.md:1-1\nand sleeps.",
            "- play.md:1-1\nA ghost sleeps.",
            # Places that answer a question, with no text behind them.
            "play.md:1-1",
            "The ghost and the lamp are here:\nplay.md:1-1\n\nprops.txt:2-2\n",
        ):
            with self.subTest(text=text):
                self.assertEqual(without_headers(text, self.ITEMS, ""),
                                 (text, 0))

    def test_line_of_the_user_stays(self):
        """Know it from the message and from the files."""
        text = "play.md:1-1\nA ghost sleeps."
        self.assertEqual(
            without_headers(text, self.ITEMS, f"Improve this:\n{text}"),
            (text, 0))
        items = (*self.ITEMS, _item("list.md", 3, "All:\nplay.md:1-1\nend"))
        self.assertEqual(without_headers(text, items, ""), (text, 0))


class TestEvidenceLimits(unittest.TestCase):

    def test_reject_invalid_numeric_types_and_coverage(self):
        for value in (0, -1, True, 2.5, "3"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    EvidenceLimits(value, 1, 5, 1000)
        with self.assertRaises(ValueError):
            EvidenceLimits(2, 1, 5, 1000, "unknown")

    def test_quota_reserves_first_passage_for_each_source(self):
        items = (
            _item("a.pdf", 1), _item("a.pdf", 2),
            _item("a.pdf", 3), _item("b.pdf", 4),
            _item("b.pdf", 5), _item("c.pdf", 6),
        )
        result = allocate_evidence(
            items, EvidenceLimits(3, 2, 5, 5000),
            priority_sources=(Path("a.pdf"), Path("b.pdf"),
                              Path("c.pdf")),
        )
        self.assertEqual([x.path.name for x in result.items],
                         ["a.pdf", "b.pdf", "c.pdf", "a.pdf", "b.pdf"])
        self.assertEqual(result.omitted, 1)
        self.assertIn("passages", result.limits_hit)

    def test_sources_without_a_ranking_count_in_the_order_of_passages(self):
        items = (_item("b.pdf", 1), _item("b.pdf", 2), _item("a.pdf", 3))
        result = allocate_evidence(items, EvidenceLimits(2, 1, 2, 5000))
        self.assertEqual(result.items, (items[0], items[2]))
        self.assertEqual(result.limits_hit, ("passages",))
        result = allocate_evidence(items, EvidenceLimits(2, 1, 2, 5000),
                                   priority_sources=[Path("a.pdf")])
        self.assertEqual(result.items, (items[2], items[0]))
        result = allocate_evidence(items, EvidenceLimits(2, 1, 3, 5000))
        self.assertEqual(result.items, (items[0], items[2], items[1]))
        self.assertEqual((result.omitted, result.limits_hit), (0, ()))
        self.assertEqual(result.estimated_tokens, evidence_tokens(items))

    def test_oversized_evidence_is_skipped_without_truncation(self):
        items = (_item("a.pdf", 1, "a" * 10000),
                 _item("a.pdf", 2, "small"),
                 _item("b.pdf", 3, "small"))
        result = allocate_evidence(
            items, EvidenceLimits(2, 1, 4, 80),
            priority_sources=(Path("a.pdf"), Path("b.pdf")),
        )
        self.assertEqual([x.text for x in result.items],
                         ["small", "small"])
        self.assertIn("tokens", result.limits_hit)
        self.assertLessEqual(result.estimated_tokens, 80)

    def test_headers_and_citation_numbers_are_included(self):
        items = (_item("research-long-name.pdf", 1, "x" * 24),)
        rendered = evidence_block(items[0], 1)
        self.assertIn(
            "[1] research-long-name.pdf | Page unknown | Lines 1-1\n",
            rendered,
        )
        self.assertIn("x" * 24, rendered)
        expected = evidence_tokens(items)
        with self.assertRaises(ValueError):
            EvidenceLimits(1, 1, 1, 0)
        selected = allocate_evidence(
            items, EvidenceLimits(1, 1, 1, expected)
        )
        self.assertEqual(selected.items, items)
        selected = allocate_evidence(
            items, EvidenceLimits(1, 1, 1, expected - 1)
        )
        self.assertFalse(selected.items)

    def test_related_sources_compete_for_source_slots(self):
        items = (_item("a.pdf", 1), _item("b.pdf", 2),
                 _item("c.pdf", 3))
        selected = allocate_evidence(
            items, EvidenceLimits(2, 1, 3, 300),
            priority_sources=(Path("a.pdf"), Path("b.pdf")),
        )
        self.assertEqual([x.path.name for x in selected.items],
                         ["a.pdf", "b.pdf"])
        self.assertIn("sources", selected.limits_hit)

    def test_coverage_distinguishes_absent_unindexed_source(self):
        requested = (Path("a.pdf"), Path("b.pdf"), Path("c.pdf"))
        result = coverage_report(
            requested, (_item("a.pdf", 1),),
            mode="exhaustive", unavailable=(Path("c.pdf"),),
            limits_hit=("passages",),
        )
        self.assertEqual(result["requested_sources"], 3)
        self.assertEqual(result["represented_sources"], 1)
        self.assertEqual(result["missing_sources"], ["b.pdf", "c.pdf"])
        self.assertEqual(result["unindexed_sources"], ["c.pdf"])
        self.assertFalse(result["complete"])
        self.assertIn("unindexed", result["limits_hit"])

    def test_coverage_never_claims_full_content_review(self):
        result = coverage_report(
            (Path("a.pdf"),), (_item("a.pdf", 1),),
            mode="exhaustive",
        )
        self.assertTrue(result["complete"])
        self.assertIn("not full content review", result["meaning"])


class TestGroupEvidenceLimits(unittest.TestCase):

    def setUp(self):
        self.a, self.b, self.si, self.bib = map(Path, (
            "a.pdf", "b.pdf", "si.pdf", "refs.bib",
        ))
        self.groups = (
            SourceGroup(self.a, (self.a, self.si), (self.bib,)),
            SourceGroup(self.b, (self.b, self.si), (self.bib,)),
        )

    def test_anchor_reservation_and_shared_physical_budget(self):
        si = _item(str(self.si), 1, "shared measurement")
        a, b = _item(str(self.a), 1), _item(str(self.b), 1)
        items = (si, replace(si, citation=9), _item("si.pdf", 2),
                 _item("refs.bib", 1), a, b)
        limits = EvidenceLimits(2, 2, 3, 200)
        result = allocate_group_evidence(items, limits, self.groups)
        self.assertEqual(result.items, (a, b, si))
        self.assertEqual(len({item.path for item in result.items}), 3)
        self.assertIn("passages", result.limits_hit)
        self.assertLessEqual(evidence_tokens(result.items), limits.max_tokens)

    def test_oversized_anchor_and_attachment_do_not_hide_fitting_anchor(self):
        big_a = _item(str(self.a), 1, "x" * 5000)
        big_si = _item(str(self.si), 1, "s" * 5000)
        small_a = _item(str(self.a), 2)
        b = _item(str(self.b), 1)
        limits = EvidenceLimits(2, 1, 2, 80)
        result = allocate_group_evidence(
            (big_si, big_a, b, small_a), limits, self.groups,
        )
        self.assertEqual(result.items, (small_a, b))
        self.assertIn("tokens", result.limits_hit)
        self.assertLessEqual(result.estimated_tokens, limits.max_tokens)

    def test_unindexed_anchors_share_one_passage_and_keep_cells_distinct(self):
        first = replace(_item(str(self.si), 1), cell=1)
        second = replace(first, cell=2)
        items = (first, replace(first, citation=2), second,
                 _item(str(self.bib), 1))
        result = allocate_group_evidence(
            items, EvidenceLimits(2, 1, 2, 80), self.groups,
        )
        self.assertEqual(result.items, (first, second))
        result = allocate_group_evidence(
            items, EvidenceLimits(2, 1, 1, 80), self.groups,
        )
        self.assertEqual(result.items, (first,))

    def test_per_group_target_does_not_multiply_for_attachments(self):
        extra = Path("extra.pdf")
        groups = (replace(self.groups[0], evidence=(self.a, self.si, extra)),
                  SourceGroup(self.b, (self.b,), ()))
        a, b = _item(str(self.a), 1), _item(str(self.b), 1)
        si, other = _item(str(self.si), 1), _item(str(extra), 1)
        b2 = _item(str(self.b), 2)
        result = allocate_group_evidence(
            (si, other, a, b, b2), EvidenceLimits(2, 2, 4, 500), groups,
        )
        self.assertEqual(result.items, (a, b, si, b2))

    def test_an_attachment_stands_for_a_document_without_passages(self):
        b, b2 = _item(str(self.b), 1), _item(str(self.b), 2)
        si, si2 = _item(str(self.si), 1), _item(str(self.si), 2)
        groups = (SourceGroup(self.b, (self.b,), ()),
                  SourceGroup(self.a, (self.a, self.si), ()))
        for count, expected in ((2, (b, si)), (3, (b, si, b2)),
                                (4, (b, si, b2, si2))):
            with self.subTest(passages=count):
                result = allocate_group_evidence(
                    (b, b2, si, si2), EvidenceLimits(2, 2, count, 500),
                    groups,
                )
                self.assertEqual(result.items, expected)

    def test_selected_groups_are_different_and_within_the_limit(self):
        with self.assertRaisesRegex(ValueError, "logical source limit"):
            allocate_group_evidence((), EvidenceLimits(1, 1, 1, 50),
                                    self.groups)
        with self.assertRaisesRegex(ValueError, "Duplicate group"):
            allocate_group_evidence((), EvidenceLimits(3, 1, 1, 50),
                                    (*self.groups, self.groups[0]))


if __name__ == "__main__":
    unittest.main()
