"""Test which files tools read when files have roles and links.

Check papers, their supplements and bibliographies in searches, saved
passages of changed files, and the check before an export, with the real
source-view resolver and without a model.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from kilin.source_views import SourceViewConflict
from kilin.tools import EarlierTurn, ToolRequest
from kilin.tools._shared.long_lists import offer_export
from kilin.tools._shared.search_sources import (
    restrict_sources, search_sources, unindexed_sources,
)
from kilin.tools.scan_and_list import tool as scan_tool
from kilin.tools.show_source import tool as show_tool
from kilin.trace_logging import NullTraceLogger
from tests.kilin.tools._shared._support import bind_sources, chunk


class TestSourceScopes(unittest.TestCase):
    def setUp(self) -> None:
        self.parent = Path("study.md")
        self.child = Path("appendix.md")
        self.bib = Path("refs.bib")
        self.missing = Path("unread.pdf")
        self.context = SimpleNamespace(
            instruct=lambda system, **kwargs: system,
            chunks=[
                chunk("parent", "The method uses a unique marker.",
                      path=self.parent.as_posix()),
                chunk("child", "The appendix uses a unique marker.",
                      path=self.child.as_posix()),
                chunk("bib", "A bibliography includes a unique marker.",
                      path=self.bib.as_posix()),
            ],
            ask_router=Mock(return_value='{"terms": ["marker"]}'),
            ask_model=Mock(return_value="Explanation."),
            rank=Mock(return_value=[]), choose=None,
            progress=Mock(), done=Mock(), trace=NullTraceLogger(),
            trace_turn_id=None, retrieval_count=5,
        )
        bind_sources(
            self.context,
            selected=(self.parent, self.child, self.bib, self.missing),
            links=((self.child.as_posix(), self.parent.as_posix(),
                    "supplement_to"),),
            roles={self.child.as_posix(): "supplementary",
                   self.bib.as_posix(): "bibliography"},
        )

    def _request(self, question):
        """Build a standalone request with identical original wording."""
        return ToolRequest(question, question)

    def test_document_and_physical_scopes_are_distinct(self) -> None:
        documents = search_sources(
            self._request('List papers mentioning "marker"'), self.context,
        )
        self.assertEqual({c.path for c in documents.chunks}, {self.parent})
        self.assertEqual(unindexed_sources(documents), (self.missing,))
        physical = search_sources(
            self._request('List files mentioning "marker"'), self.context,
        )
        self.assertEqual({c.path for c in physical.chunks},
                         {self.parent, self.child, self.bib})
        narrow = restrict_sources(self.context, physical, (self.child,))
        self.assertEqual([c.path for c in narrow.chunks], [self.child])
        with self.assertRaises(ValueError):
            restrict_sources(self.context, documents, (self.child,))

    def test_paper_scan_counts_only_independent_targets(self) -> None:
        result = scan_tool.run(
            scan_tool.ScanSettings(),
            self._request('List papers mentioning "marker"'), self.context,
        )
        self.assertEqual(result.summary["total_mentions"], 1)
        self.assertEqual(result.summary["unsearchable_files"],
                         [self.missing.as_posix()])
        self.assertEqual([item["path"] for item in result.evidence],
                         [self.parent])
        self.context.ask_model.assert_not_called()

    def test_literal_scan_includes_dependents_and_bibliographies(self):
        result = scan_tool.run(
            scan_tool.ScanSettings(),
            self._request('List files mentioning "marker"'), self.context,
        )
        self.assertEqual(result.summary["total_mentions"], 3)
        self.assertEqual({item["path"] for item in result.evidence},
                         {self.parent, self.child, self.bib})

    def test_ineligible_named_paper_does_not_widen(self) -> None:
        result = scan_tool.run(
            scan_tool.ScanSettings(),
            self._request('List mentions of "marker" in paper appendix.md'),
            self.context,
        )
        self.assertIn("not eligible", result.answer)
        self.assertEqual(result.evidence, ())
        self.context.ask_router.assert_not_called()

    def test_unindexed_explicit_file_does_not_widen(self) -> None:
        result = scan_tool.run(
            scan_tool.ScanSettings(),
            self._request('List mentions of "marker" in unread.pdf'),
            self.context,
        )
        self.assertIn("cannot be established", result.answer)
        self.assertEqual(result.summary["unsearchable_files"],
                         [self.missing.as_posix()])
        self.assertEqual(result.evidence, ())

    def test_show_source_keeps_changed_and_removed_evidence_historical(self):
        saved = "The original method gave a different measurement."
        for path in (self.parent, Path("removed.md")):
            with self.subTest(path=path):
                request = ToolRequest("Show source", "Show source", earlier=(
                    EarlierTurn(1, "Earlier question", (path,), (saved,),
                                (1,)),
                ))
                result = show_tool.run(
                    show_tool.SourceSettings(), request, self.context,
                )
                self.assertEqual(result.summary["historical_passages"], [1])
                self.assertEqual(result.evidence[0]["text"], saved)
                self.assertIn("saved earlier evidence", result.answer)
                prompt = self.context.ask_model.call_args.args[1]
                self.assertNotIn("unique marker", prompt)
        self.context.rank.assert_not_called()

    def test_export_validates_after_confirmation(self) -> None:
        with TemporaryDirectory() as folder:
            context = SimpleNamespace(
                project_root=Path(folder), choose=Mock(return_value=0),
                trace=NullTraceLogger(), trace_turn_id=None, progress=Mock(),
            )
            validate = Mock(side_effect=SourceViewConflict("Changed"))
            with self.assertRaises(SourceViewConflict):
                offer_export(context, count=30, what="items",
                             name="list.md", markdown="Report",
                             validate=validate)
            context.choose.assert_called_once()
            validate.assert_called_once_with()
            self.assertFalse((Path(folder) / "outputs").exists())
