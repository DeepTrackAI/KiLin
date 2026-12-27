"""Check that a restricted search sees the allowed documents only."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import unittest

from kilin.retrievals._scope import rank_members, scoped_graph, scoped_indexes
from kilin.retrievals.code_graph import CodeEntity, CodeGraph, CodeRelation
from kilin.retrievals.strategies.retrieval_lexical import build_lexical_index
from kilin.retrievals.strategies.retrieval_semantic import SemanticIndex
from tests.kilin.retrievals._support import chunk


class TestScopedIndexes(unittest.TestCase):

    def setUp(self) -> None:
        """Index three files, where each function calls the next one."""

        self.a, self.b, self.c = map(Path, ("a.py", "b.py", "c.py"))
        self.chunks = [
            chunk("1", "def load(): sample()", path="a.py"),
            chunk("2", "def sample(): fit()", path="b.py"),
            chunk("3", "def fit(): numpy", path="c.py"),
            chunk("4", "def plot(): sample()", path="a.py"),
        ]
        self.semantic = SemanticIndex(tuple(self.chunks), (
            (1.0, 0.0), (0.0, 1.0), (0.6, 0.8), (0.8, 0.6),
        ))
        self.lexical = build_lexical_index(self.chunks)
        self.graph = CodeGraph((
            CodeEntity("a.load", "python_function", self.a),
            CodeEntity("b.sample", "python_function", self.b),
            CodeEntity("c.fit", "python_function", self.c),
        ), (
            CodeRelation("a.load", "calls", "b.sample"),
            CodeRelation("b.sample", "calls", "c.fit"),
            CodeRelation("c.fit", "calls", "numpy.linalg.lstsq"),
        ))

    def _scoped(self, *paths: Path | None):
        return scoped_indexes(
            self.chunks, self.semantic, self.lexical, self.graph,
            None if paths == (None,) else frozenset(paths),
        )

    def test_without_a_restriction_nothing_is_copied(self) -> None:
        scoped = self._scoped(None)
        self.assertIs(scoped.chunks, self.chunks)
        self.assertIs(scoped.semantic, self.semantic)
        self.assertIs(scoped.lexical, self.lexical)
        self.assertIs(scoped.code_graph, self.graph)

    def test_each_index_keeps_the_same_passages_in_order(self) -> None:
        scoped = self._scoped(self.a, self.c)
        expected = [self.chunks[0], self.chunks[2], self.chunks[3]]
        self.assertEqual(list(scoped.chunks), expected)
        self.assertEqual(list(scoped.semantic.chunks), expected)
        self.assertEqual(scoped.semantic.embeddings, (
            (1.0, 0.0), (0.6, 0.8), (0.8, 0.6),
        ))
        self.assertEqual(list(scoped.lexical.chunks), expected)
        self.assertEqual(scoped.lexical.vectors, tuple(
            self.lexical.vectors[position] for position in (0, 2, 3)
        ))
        self.assertEqual(
            scoped.code_graph,
            scoped_graph(self.graph, frozenset((self.a, self.c))),
        )

    def test_weights_of_the_words_stay_those_of_all_documents(self) -> None:
        self.assertIs(self._scoped(self.b).lexical.inverse_document_frequency,
                      self.lexical.inverse_document_frequency)

    def test_an_empty_selection_allows_nothing(self) -> None:
        scoped = self._scoped()
        self.assertEqual((
            scoped.chunks, scoped.semantic.chunks, scoped.lexical.chunks,
            scoped.code_graph.entities, scoped.code_graph.relations,
        ), ([], (), (), (), ()))

    def test_relations_need_both_ends(self) -> None:
        scoped = scoped_graph(self.graph, frozenset((self.a, self.b)))
        self.assertEqual([entity.name for entity in scoped.entities],
                         ["a.load", "b.sample"])
        self.assertEqual(scoped.relations, self.graph.relations[:1])
        # A search cannot go through a file that is not allowed.
        self.assertEqual(scoped_graph(
            self.graph, frozenset((self.a, self.c)),
        ).relations, ())

    def test_calls_of_other_packages_stay_if_all_files_are_allowed(self):
        self.assertIs(scoped_graph(
            self.graph, frozenset((self.a, self.b, self.c, Path("d.py"))),
        ), self.graph)


class TestRankMembers(unittest.TestCase):

    def test_the_purpose_decides_which_files_are_searched(self) -> None:
        view = SimpleNamespace(
            evidence=(Path("paper.pdf"),), lookup=(Path("refs.bib"),),
            operation=SimpleNamespace(policy=SimpleNamespace(purpose="")),
        )
        for purpose, members in (("document", view.evidence),
                                 ("lookup", view.lookup)):
            with self.subTest(purpose=purpose):
                view.operation.policy.purpose = purpose
                self.assertEqual(rank_members(view), members)
        view.operation.policy.purpose = "raw"
        with self.assertRaisesRegex(ValueError, "Raw-file"):
            rank_members(view)


if __name__ == "__main__":
    unittest.main()
