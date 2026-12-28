"""Exercise the complete extraction-aware tool evidence boundary.

Use real reading tools and their registry, with deterministic model replies.
The internal evidence and saved conversation must retain page provenance.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from dataclasses import asdict, replace
import json
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from kilin import rag
from kilin._evidence_provenance import _chunk_evidence
from kilin.gui._reference_preview import (
    _PreviewTurns, _ReferencePreviewCache, _preview_saved_evidence,
)
from kilin.project import initialize_project
from kilin.project_type import RETRIEVAL_MODE_NONE
from kilin.retrievals.code_graph import CodeGraph
from kilin.sources._extraction import PdfPageExtraction
from kilin.tools import ToolRequest, ToolResult, parse_tool, run_tool
from kilin.tools import _registry
from tests.kilin._rag_support import _answer_patches, _intent, _session
from tests.kilin.tools._shared._support import bind_sources, chunk


class TestOcrToolBoundary(unittest.TestCase):

    def setUp(self):
        self.native = PdfPageExtraction(1, "native")
        self.ocr = PdfPageExtraction(
            2, "ocr", engine_version="3.10.0", model_id="test",
            render_dpi=300.0, confidence=0.91,
        )
        self.chunks = [replace(
            chunk(str(page.page), f"Observation {page.page}.",
                  path="paper.pdf"),
            kind="pdf_page", section=f"Page {page.page}",
            pdf_extraction=page,
        ) for page in (self.native, self.ocr)]
        self.request = ToolRequest("Read paper.pdf", "Read paper.pdf")
        self.context = SimpleNamespace(
            chunks=self.chunks, graph=CodeGraph((), ()),
            retrieval_count=5, rank=Mock(return_value=[]),
            ask_router=Mock(return_value="NONE"),
            ask_model=Mock(return_value="Observation [1] and [2]."),
            instruct=lambda system, **kwargs: system,
            write=Mock(return_value="Observations [1] and [2]."),
            choose=None, confirm=None, model_id="fake",
            progress=Mock(), done=Mock(),
            trace=SimpleNamespace(emit=Mock(), include_content=False),
            trace_turn_id=None,
        )
        bind_sources(self.context)

    def test_real_tools_through_registry_and_answer_state_machine(self):
        for name in ("paper_overview", "batch_review"):
            with self.subTest(tool=name):
                use = parse_tool("test", {"name": name})
                session = _session()
                with _answer_patches(session, _intent(
                    RETRIEVAL_MODE_NONE, tool=use,
                )) as mocks:
                    result = run_tool(use, self.request, self.context)
                    self.assertEqual(len(result.evidence), 2)
                    self.assertEqual(
                        [e["pdf_extraction"] for e in result.evidence],
                        [asdict(self.native), asdict(self.ocr)],
                    )
                    json.dumps([dict(e, path=e["path"].as_posix())
                                for e in result.evidence])
                    mocks.run.return_value = result
                    session.ask(self.request.question, use_router=False)
                    self.assertEqual(len(session.turns), 1)
                    turn = session.turns[0]
                    self.assertEqual(
                        [e.pdf_extraction for e in turn.evidence],
                        [self.native, self.ocr],
                    )
                    restored = rag._turn_from_data(json.loads(json.dumps(
                        rag._turn_to_data(turn)
                    )))
                    self.assertEqual(restored.evidence, turn.evidence)
                    self.assertEqual(restored.answer, turn.answer)
                    _, displayed = _PreviewTurns._turn(
                        rag._turn_to_data(restored),
                    )
                    self.assertEqual(displayed, restored.evidence)
                    with TemporaryDirectory() as folder:
                        project = initialize_project(
                            Path(folder) / "project", "code",
                        )
                        reader = Mock(side_effect=AssertionError("OCR"))
                        preview = _preview_saved_evidence(
                            _ReferencePreviewCache(), project.root,
                            displayed[1], reader=reader,
                        )
                        self.assertEqual(preview["page"], 2)
                        self.assertIn("OCR", preview["location"])
                        reader.assert_not_called()

    def _run_result(self, result):
        use = parse_tool("test", {"name": "paper_overview"})
        tool = SimpleNamespace(name=use.name, run=Mock(return_value=result))
        with patch.object(_registry, "_tool_registry",
                          return_value={use.name: tool}):
            return run_tool(use, self.request, self.context)

    def test_typed_and_serialized_metadata_are_not_mutated(self):
        typed = _chunk_evidence(self.chunks[1], 1)
        wire = dict(typed, pdf_extraction=asdict(self.ocr))
        for item in (typed, wire):
            with self.subTest(item=item):
                result = ToolResult("Answer [1]", (item,), {})
                normalized = self._run_result(result)
                self.assertEqual(normalized.evidence, (wire,))
                self.assertIsNot(normalized.evidence[0], item)
        self.assertIs(typed["pdf_extraction"], self.ocr)

    def test_reject_invalid_source_records_and_unrelated_objects(self):
        valid = _chunk_evidence(self.chunks[1], 1)
        record = asdict(self.ocr)
        cases = (
            dict(valid, page=1), dict(valid, page=True),
            dict(valid, section="Page 1"), dict(valid, kind="text"),
            dict(valid, path=Path("paper.txt")), dict(valid, cell=1),
            dict(valid, path="paper.pdf"),
            dict(valid, pdf_extraction=dict(record, confidence=float("nan"))),
            dict(valid, pdf_extraction=dict(record, unexpected=True)),
            dict(valid, pdf_extraction=asdict(PdfPageExtraction(2, "empty"))),
            dict(valid, other=self.ocr),
        )
        for item in cases:
            with self.subTest(item=item), self.assertRaisesRegex(
                ValueError, "result must be JSON-compatible",
            ):
                self._run_result(ToolResult("Answer", (item,), {}))
        with self.assertRaisesRegex(ValueError, "JSON-compatible"):
            self._run_result(ToolResult("Answer", (valid,),
                                        {"other": self.ocr}))

    def test_evidence_without_page_record_is_unchanged(self):
        item = _chunk_evidence(chunk("a", "Ordinary text."), 1)
        self.assertEqual(self._run_result(
            ToolResult("Answer", (item,), {})
        ).evidence, (item,))


if __name__ == "__main__":
    unittest.main()
