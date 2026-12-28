"""Audit compound-document evidence coverage using fictional applications.

Use actual PDF and Word extraction, chunking, current source resolution,
ranking, bounded evidence selection and the answering coordinator. Model
calls and final conversation persistence are simulated. The names and
criteria are synthetic, not derived from private applications.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import kilin
from kilin import rag
from kilin.answering import RouteDecision
from kilin.project_type import project_type
from kilin.repository import build_repository_manifest
from kilin.retrievals import build_lexical_index
from kilin.retrievals.code_graph import CodeGraph
from kilin.retrievals.evidence_budget import evidence_tokens
from tests.kilin._rag_support import _session


_NAMES = tuple(
    f"{first} {last}"
    for first in ("Alex", "Blair", "Casey", "Drew", "Ellis", "Frankie")
    for last in ("Amber", "Birch", "Cedar", "Dune", "Elm")
)
_CRITERIA = "Compare documented publications and project experience."


def _write_applications(path: Path, names: tuple[str, ...]) -> None:
    """Create distinct PDF pages without private applicant data."""

    from pypdf import PdfWriter
    from pypdf.generic import (
        DecodedStreamObject, DictionaryObject, NameObject,
    )

    writer = PdfWriter()
    for index, name in enumerate(names, 1):
        page = writer.add_blank_page(width=612, height=792)
        font = DictionaryObject({
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        })
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({
                NameObject("/F1"): font,
            }),
        })
        stream = DecodedStreamObject()
        stream.set_data((
            "BT /F1 14 Tf 50 740 Td "
            f"(Candidate: {name}) Tj 0 -24 Td "
            f"(Application {index}: documented project experience.) Tj "
            f"0 -24 Td (Publications: {index + 2} fictional papers.) Tj "
            "ET"
        ).encode("ascii"))
        page[NameObject("/Contents")] = stream
    with path.open("wb") as file:
        writer.write(file)


class TestCompoundDocumentCoverage(unittest.TestCase):

    def test_report_coverage_is_source_not_candidate_coverage(self):
        self._check_report(_NAMES, 27, limited=True)

    def test_small_comparison_does_not_warn_about_unused_budget(self):
        self._check_report(_NAMES[:5], 5, limited=False)

    def _check_report(self, names, expected, *, limited):
        """Check the real bounded evidence prompt for the given roster."""
        from docx import Document

        with TemporaryDirectory() as directory:
            project = kilin.initialize_project(
                Path(directory) / "workspace", "literature",
            )
            applications = Path("applications.pdf.pdf")
            criteria = Path("review criteria.docx")
            distractor = Path("unrelated.md")
            _write_applications(project.source / applications, names)
            document = Document()
            document.add_paragraph(_CRITERIA)
            document.save(project.source / criteria)
            (project.source / distractor).write_text(
                "Unrelated candidate publications and project experience.",
                encoding="utf-8",
            )
            paths = (applications, criteria, distractor)
            report = kilin.scan_repository(
                project.source, extensions=[".pdf", ".docx", ".md"]
            )
            sources = kilin.read_repository_files(report)
            chunks = kilin.chunk_source_units(
                kilin.extract_source_units(sources),
                count_tokens=lambda text: len(text.split()),
                target_tokens=100, max_tokens=150, overlap_tokens=0,
            )
            all_text = "\n".join(
                c.text for c in chunks if c.path == applications
            )
            self.assertTrue(all(name in all_text for name in names))
            self.assertEqual(
                len([c for c in chunks if c.path == applications]),
                len(names),
            )
            kilin.apply_source_manifest(
                project, kilin.preview_source_manifest(project, tuple(
                    kilin.RoleEdit(path.as_posix(), "document")
                    for path in paths
                )),
            )
            session = _session(project.root)
            session.project = project
            session.chunks = list(chunks)
            session.indexes = SimpleNamespace(
                fingerprint="compound-index",
                embedding_model_identity=None,
                semantic=rag.SemanticIndex(
                    tuple(chunks),
                    tuple((1.0, 0.0) for _ in chunks),
                ),
                lexical=build_lexical_index(chunks),
                code_graph=CodeGraph((), ()),
            )
            session.embedding_session.embed_query.return_value = [1.0, 0.0]
            session.source_card_vectors = None
            session._prepared_index_metadata = {"fixture": "compound"}
            session._prepared_source_root = project.source.resolve()
            session._current_index_source_state = build_repository_manifest({
                "repository": str(project.source), "complete": True,
                "selected_files": [path.as_posix() for path in paths],
            })
            intent = project_type("literature").intents["report_generation"]
            question = (
                "Compare all candidates in applications.pdf.pdf, based on "
                "the criteria in review criteria.docx. Present as a table."
            )
            with (
                patch.object(session, "_route", return_value=RouteDecision(
                    "report_generation", True,
                )),
                patch.object(session, "_save_conversation", side_effect=lambda
                             pending_turn, **options: session.turns.append(
                                 pending_turn)),
                patch.object(rag, "_answer_prompt",
                             wraps=rag._answer_prompt) as prompt,
            ):
                session.ask(question, use_router=False)
            turn = session.turns[-1]
            self.assertEqual(turn.parameters["intent"], intent.intent_id)
            self.assertEqual(
                {item.path for item in turn.evidence},
                {applications, criteria},
            )
            self.assertTrue(turn.parameters["coverage"]["complete"])
            self.assertEqual(turn.parameters["coverage"]["meaning"],
                             "source representation, not full content review")
            self.assertEqual(turn.parameters["coverage"]["requested_sources"],
                             2)
            evidence_text = "\n".join(item.text for item in turn.evidence)
            self.assertIn(_CRITERIA, evidence_text)
            # A physical file may be represented while individual entries
            # within it are absent. Record this limitation with the actual
            # current budget rather than silently treating it as full review.
            represented = [name for name in names if name in evidence_text]
            missing = [name for name in names if name not in evidence_text]
            self.assertEqual(len(represented), expected)
            self.assertEqual(len(missing), len(names) - expected)
            self.assertEqual(
                "passages" in turn.parameters["coverage"]["limits_hit"],
                limited,
            )
            self.assertEqual("Content coverage limited" in turn.answer,
                             limited)
            rendered = rag._answer_prompt(*prompt.call_args.args,
                                          **prompt.call_args.kwargs)
            self.assertTrue(all(name in rendered for name in represented))
            self.assertTrue(all(name not in rendered for name in missing))
            self.assertIn(_CRITERIA, rendered)
            self.assertEqual("do not claim complete coverage" in rendered,
                             limited)
            self.assertLessEqual(evidence_tokens(turn.evidence),
                                 intent.evidence_tokens)
            self.assertLessEqual(len(turn.evidence), intent.max_passages)
            session.embedding_session.embed_query.assert_called_once()
            self.assertEqual(session.chat_session.reply.call_count, 1)


if __name__ == "__main__":
    unittest.main()
