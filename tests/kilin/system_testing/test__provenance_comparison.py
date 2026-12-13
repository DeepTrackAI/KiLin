"""Test independent structural, content and source passage agreement."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import unittest

from kilin.system_testing._comparison_metrics import (
    evidence_metrics, overlap, passage_identity,
)


class TestProvenanceComparison(unittest.TestCase):
    """Compare deterministic identities without retrieval models."""

    @staticmethod
    def passage(**changes):
        """Create one passage with explicit structural coordinates."""
        return dict({"path": "paper.pdf", "text": "The same passage.",
                     "start_line": 1, "end_line": 3, "page": 2,
                     "kind": "text", "citation": 1}, **changes)

    def compare(self, first, second):
        """Return the three measured Jaccard levels for passage sets."""
        result = overlap([passage_identity(p) for p in first],
                         [passage_identity(p) for p in second])
        return tuple(result[f"{level}_jaccard"] for level in
                     ("structural", "content", "source"))

    def test_structural_metadata_changes_only_structural_agreement(self):
        """Separate metadata additions and page moves from text changes."""
        original = self.passage()
        for change in ({"section": "Methods"}, {"page": 4},
                       {"kind": "table"}, {"start_line": 2},
                       {"cell": 3}, {"symbol": "fit"}, {"page": None}):
            with self.subTest(change=change):
                replayed = dict(original, **change)
                self.assertEqual(self.compare([original], [replayed]),
                                 (0., 1., 1.))
        self.assertEqual(self.compare([original], [original]), (1., 1., 1.))

    def test_changed_content_and_changed_source(self):
        """Require exact text at content level and path at all levels."""
        original = self.passage()
        self.assertEqual(self.compare([original], [self.passage(text="New")]),
                         (0., 0., 1.))
        self.assertEqual(self.compare([original],
                                      [self.passage(path="other.pdf")]),
                         (0., 0., 0.))

    def test_distinct_physical_occurrences(self):
        """Keep distinct coordinates even when content sets collapse."""
        original = self.passage()
        second = self.passage(page=4)
        self.assertEqual(self.compare([original, second], [original]),
                         (0.5, 1., 1.))
        result = overlap([passage_identity(original)],
                         [passage_identity(second)])
        self.assertEqual(result["jaccard"], 1.)  # Historical definition.

    def test_empty_and_source_only_sets(self):
        """Separate unmeasurable passage metrics from zero overlap."""
        self.assertEqual(self.compare([], []), (None, None, None))
        self.assertEqual(self.compare([self.passage()], []), (0., 0., 0.))
        result = overlap([{"path": "paper.pdf"}], [{"path": "paper.pdf"}])
        self.assertIsNone(result["structural_jaccard"])
        self.assertIsNone(result["content_jaccard"])
        self.assertEqual(result["source_jaccard"], 1.)

    def test_resolved_citations_ignore_renumbering(self):
        """Resolve citations against each recording before comparison."""
        original = {"answer": "Result [1]", "evidence": [self.passage()]}
        replayed = {"answer": "Result [7]", "evidence": [
            self.passage(citation=7, section="Methods")]}
        result = evidence_metrics(original, replayed)["citations"]["overlap"]
        self.assertEqual(result["structural_jaccard"], 0.)
        self.assertEqual(result["content_jaccard"], 1.)
        self.assertEqual(result["source_jaccard"], 1.)
