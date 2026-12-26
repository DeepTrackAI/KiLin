"""Validate shared bounded-retrieval inputs independently of models.

Request validation must reject unsupported strategies, unsafe source paths,
and malformed card-kind filters before RAG begins a query.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unittest

from kilin.retrievals.evidence_budget import EvidenceLimits
from kilin.retrievals.requests import RetrievalRequest, RetrievalResult
from kilin.source_views import SourceScope


class TestRetrievalRequest(unittest.TestCase):

    def setUp(self) -> None:
        self.limits = EvidenceLimits(3, 1, 8, 5000)

    def test_valid_request_is_immutable(self) -> None:
        request = RetrievalRequest(
            "test", self.limits,
            scope=(Path("documents/paper.pdf"),),
            card_kinds=("scientific_paper",),
        )
        self.assertEqual(request.limits.max_sources, 3)
        self.assertEqual(request.strategy, "source_first")
        with self.assertRaises(AttributeError):
            request.query = "changed"

    def test_invalid_queries_and_strategies(self) -> None:
        for query in ("", " \n", None, 5):
            with self.subTest(query=query):
                with self.assertRaises(ValueError):
                    RetrievalRequest(query, self.limits)
        for strategy in ("papers", "unknown", None, 5):
            with self.subTest(strategy=strategy):
                with self.assertRaises(ValueError):
                    RetrievalRequest("text", self.limits, strategy=strategy)
        with self.assertRaises(TypeError):
            RetrievalRequest("text", None)

    def test_invalid_source_paths(self) -> None:
        for path in (
            Path("/tmp/data.pdf"), Path("../secret"),
            Path("data/../other"), Path("C:\\secret.pdf"),
            Path(r"\rooted\document.pdf"),
            Path("\\\\server\\share\\file.pdf"),
        ):
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    RetrievalRequest("text", self.limits, scope=(path,))
        with self.assertRaises(ValueError):
            RetrievalRequest("text", self.limits, scope=[Path("a.pdf")])

    def test_explicit_scope_modes_distinguish_empty_and_omitted(self):
        project = RetrievalRequest("text", self.limits)
        empty = RetrievalRequest("text", self.limits, scope=())
        self.assertEqual(project.source_scope, SourceScope())
        self.assertEqual(empty.source_scope, SourceScope("restricted"))
        self.assertNotEqual(project, empty)
        self.assertEqual(replace(project), project)
        self.assertEqual(replace(empty), empty)
        a = (Path("a.pdf"),)
        preferred = RetrievalRequest("text", self.limits, scope=a,
                                     compare=True)
        self.assertEqual(preferred.source_scope, SourceScope("preferred", a))
        restricted = replace(preferred, scope_mode="restricted")
        self.assertEqual(restricted.source_scope,
                         SourceScope("restricted", a))
        for mode, paths in (("project", a), ("preferred", ()),
                            ("invalid", ())):
            with self.subTest(mode=mode, paths=paths):
                with self.assertRaises(ValueError):
                    RetrievalRequest("text", self.limits, scope=paths,
                                     scope_mode=mode)

    def test_kind_filters_require_source_first(self) -> None:
        with self.assertRaises(ValueError):
            RetrievalRequest(
                "text", self.limits, strategy="hybrid",
                card_kinds=("scientific_paper",),
            )
        for kinds in (("",), (3,), ["scientific_paper"]):
            with self.subTest(kinds=kinds):
                with self.assertRaises(ValueError):
                    RetrievalRequest("text", self.limits, card_kinds=kinds)
        with self.assertRaises(ValueError):
            RetrievalRequest("text", self.limits, compare=1)

    def test_bibliographies_are_a_choice_of_source_first(self) -> None:
        request = RetrievalRequest("text", self.limits,
                                   include_bibliographies=True)
        self.assertIs(request.include_bibliographies, True)
        with self.assertRaisesRegex(ValueError, "must be boolean"):
            RetrievalRequest("text", self.limits, include_bibliographies=1)
        with self.assertRaisesRegex(ValueError, "requires source_first"):
            RetrievalRequest("text", self.limits, strategy="hybrid",
                             include_bibliographies=False)

    def test_result_keeps_original_chunk_objects(self) -> None:
        result = RetrievalResult((), (Path("a.pdf"),), {"complete": False})
        self.assertEqual(result.passages, ())
        self.assertEqual(result.sources, (Path("a.pdf"),))


if __name__ == "__main__":
    unittest.main()
