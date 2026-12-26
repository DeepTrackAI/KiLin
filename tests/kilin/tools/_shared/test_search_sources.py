"""Test which files belong to a search, before any passage is read.

A question on papers searches documents of their own; a question on files
searches every file. Files that are linked to a named document are read with
it only when the tool permits the kind of link.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
import unittest
from unittest.mock import Mock

from kilin.source_views import SourcePolicy
from kilin.tools import ToolRequest, require_source_services
from kilin.tools._shared.search_sources import (
    discover_documents,
    linked_parents,
    record_resolution,
    resolve_tool_documents,
    resolved_search_sources,
    search_policies,
    unindexed_sources,
)
from tests.kilin.tools._shared._support import (
    bind_sources,
    chunk,
    tool_context,
)

RELATED = ("supplement_to",)


class TestSearchSources(unittest.TestCase):

    def setUp(self) -> None:
        """Prepare two papers, a supplement, a reference file and a scan."""

        names = ("a.md", "b.md", "extra.md", "refs.bib")
        self.context = tool_context(
            chunks=[chunk(name, f"Text of {name}", path=name)
                    for name in names],
            card=lambda path: {"title": "A"} if path.name == "a.md" else None,
            ask_router=Mock(return_value="ALL"),
            record_source_resolution=Mock(),
        )
        bind_sources(
            self.context,
            selected=[Path(name) for name in (*names, "scan.pdf")],
            links=(("extra.md", "a.md", "supplement_to"),),
            roles={"extra.md": "supplementary", "refs.bib": "bibliography"},
        )

    def _read(self, question, **options):
        """Return the names of the files that a question searches.

        Parameters
        ----------
        question: str
            The question.
        **options
            Options of ``resolved_search_sources``.

        Returns
        -------
        list[str]
            Files with passages, in index order.

        """

        services, decision = resolved_search_sources(
            ToolRequest(question, question), self.context, **options
        )
        self.context.record_source_resolution.assert_called_with(decision)
        return [item.path.name for item in services.chunks]

    def test_papers_or_files(self) -> None:
        self.assertEqual(self._read("List papers about mice"),
                         ["a.md", "b.md"])
        self.assertEqual(self._read("List files about mice"),
                         ["a.md", "b.md", "extra.md", "refs.bib"])

    def test_linked_files_of_named_documents(self) -> None:
        for question, related, files in (
            ("What does a.md say?", (), ["a.md"]),
            ("What does a.md say?", RELATED, ["a.md", "extra.md"]),
            ("What does b.md say?", RELATED, ["b.md"]),
            ("What does extra.md say?", RELATED, ["extra.md"]),
            ("What does refs.bib say?", RELATED, ["refs.bib"]),
            ("List papers about mice", RELATED,
             ["a.md", "b.md", "extra.md"]),
        ):
            with self.subTest(question=question, related=related):
                self.assertEqual(self._read(question, related=related),
                                 files)

    def test_policy_of_the_tool(self) -> None:
        policy = SourcePolicy(purpose="lookup")
        self.assertEqual(self._read("List papers about mice", policy=policy),
                         ["a.md", "b.md", "extra.md", "refs.bib"])

    def test_policies(self) -> None:
        documents, lookup = search_policies(RELATED)
        self.assertEqual((documents.purpose, documents.related_evidence),
                         ("document", RELATED))
        self.assertEqual((lookup.purpose, lookup.related_lookup),
                         ("lookup", RELATED))

    def test_files_that_are_linked_or_not_indexed(self) -> None:
        services = require_source_services(
            self.context, search_policies(RELATED)[0]
        )
        self.assertEqual(linked_parents(services),
                         {Path("extra.md"): (Path("a.md"),)})
        self.assertEqual(unindexed_sources(services), (Path("scan.pdf"),))
        services = require_source_services(self.context)
        self.assertEqual(linked_parents(services), {})

    def test_host_without_discovery(self) -> None:
        view, known, _ = discover_documents(self.context, SourcePolicy())
        self.context.source_discovery = None
        other, names, cards = discover_documents(
            self.context, SourcePolicy()
        )
        self.assertEqual((other.targets, names), (view.targets, known))
        self.assertEqual(cards, {Path("a.md"): {"title": "A"}})
        self.context.card = None
        self.assertEqual(
            discover_documents(self.context, SourcePolicy())[2], {}
        )

    def test_decision_without_a_record(self) -> None:
        decision = resolve_tool_documents(
            ToolRequest("What does b.md say?", "What does b.md say?"),
            self.context, SourcePolicy(),
        )
        self.assertEqual((decision.status, decision.paths),
                         ("restricted", (Path("b.md"),)))
        self.context.record_source_resolution = None
        record_resolution(self.context, decision)


if __name__ == "__main__":
    unittest.main()
