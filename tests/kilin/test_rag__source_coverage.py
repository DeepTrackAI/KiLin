"""Verify source-coverage decisions at the ordinary RAG answer boundary.

Use the actual coordinator and prompt builder with the offline session
fixtures. Source resolution, evidence limits and saved coverage
remain production operations; models and retrieval results are mocked.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import kilin
from kilin import rag
from kilin.chunking import Chunk
from kilin.project_type import project_type
from kilin.repository import build_repository_manifest
from kilin.source_views import SourceScope
from kilin.tools import ToolRequest
from tests.kilin._rag_support import (
    _answer_patches, _evidence, _intent, _session,
)


class TestRAGSourceCoverage(unittest.TestCase):
    """Check real prompt construction, scope and coverage reporting."""

    def test_code_answers_do_not_request_document_headings(self):
        code = project_type("code")
        for intent_id in ("code_explanation", "debugging"):
            for question in (
                "Which functions read documents? Explain each of them.",
                "Explain the two sources of the error.",
                "Explain how each of them works.",
                "Explain how all of these classes work.",
            ):
                with self.subTest(intent=intent_id, question=question):
                    session = _session()
                    intent = code.intents[intent_id]
                    evidence = (
                        _evidence(1, path="a.py", text="def f(): pass"),
                        _evidence(2, path="b.py", text="def g(): f()"),
                    )
                    with _answer_patches(session, intent) as mocks:
                        mocks.retrieve.return_value = evidence
                        session.ask(question, use_router=False)
                    prompt = session.chat_session.reply.call_args.args[0]
                    self.assertNotIn("The question is about several", prompt)
                    self.assertIn("Put [1], [2], and so on", prompt)
                    self.assertIn("[1] a.py:1-3", prompt)
                    self.assertIn("[2] b.py:1-3", prompt)
                    self.assertEqual(session.turns[-1].evidence, evidence)
                    self.assertTrue(mocks.retrieve.call_args.kwargs[
                        "prefer_source_code"
                    ])
                    self.assertEqual(session.chat_session.reply.call_count, 1)

    def test_source_first_coverage_and_scope(self):
        cases = (
            ("Compare each relevant peer-reviewed work.", False,
             "exhaustive", (), 0, True),
            ("Summarize each of them, including their methods.", False,
             "exhaustive", (), 0, True),
            ("Describe the two papers, and explain each experiment.",
             False, "bounded", (), 2, True),
            ("Explain all methods in the documents.", False,
             "bounded", (Path("a.pdf"),), 0, False),
            ("Explain the two sources of the error.", False,
             "bounded", (Path("a.pdf"),), 0, False),
            ("Explain each of them.", True,
             "bounded", (Path("a.pdf"),), 0, False),
            ("Compare all papers.", True,
             "exhaustive", (), 0, True),
        )
        paths = (Path("a.pdf"), Path("b.pdf"), Path("c.pdf"))
        for question, code, mode, scope, count, headings in cases:
            with self.subTest(question=question, code=code):
                session = _session()
                session.chunks = [
                    Chunk(str(i), path, "Source evidence.", 1, 1,
                          "pdf_page", None, "Page 1")
                    for i, path in enumerate(paths)
                ]
                intent = replace(
                    _intent(), retrieval_strategy="source_first",
                    prefer_source_code=code, max_sources=2,
                    passages_per_source=1, max_passages=2,
                    evidence_tokens=2000,
                )
                # Simulate the resolver's inferred one-document scope.
                # Numeric subsets get a project scope in this fixture.
                inferred = scope
                selected = (paths[:2] if not scope else scope)
                with _answer_patches(session, intent) as mocks:
                    mocks.retrieve.return_value = tuple(
                        _evidence(i, path=str(path))
                        for i, path in enumerate(selected, start=1)
                    )
                    with patch.object(
                        rag, "resolve_documents",
                        return_value=rag.DocumentResolution(
                            "restricted" if inferred else "project",
                            inferred, "inferred",
                        ),
                    ):
                        answer = session.ask(question, use_router=False)
                options = mocks.retrieve.call_args.kwargs
                self.assertEqual(
                    options["view"].operation.scope,
                    SourceScope("restricted" if scope else "project", scope))
                self.assertEqual(options["source_limits"].coverage, mode)
                data = session.turns[-1].parameters["coverage"]
                self.assertEqual(data["mode"], mode)
                self.assertEqual(data.get("specified_source_count", 0), count)
                prompt = session.chat_session.reply.call_args.args[0]
                self.assertEqual("The question is about several" in prompt,
                                 headings)
                if headings:
                    self.assertIn("the heading is not a citation", prompt)
                    self.assertIn("under each heading", prompt)
                if mode == "exhaustive":
                    self.assertIn("2 of 3 requested sources", answer)
                    self.assertFalse(data["complete"])
                else:
                    self.assertNotIn("Coverage incomplete", answer)
                mocks.retrieve.assert_called_once()
                self.assertEqual(session.chat_session.reply.call_count, 1)

    def test_live_view_keeps_inferred_scope_for_code_pronouns(self):
        with TemporaryDirectory() as directory:
            project = kilin.initialize_project(
                Path(directory) / "workspace", "literature",
            )
            session = _session(project.root)
            session.project = project
            paths = (Path("a.md"), Path("b.md"))
            for i, path in enumerate(paths):
                (project.source / path).write_text(
                    "Original document text.", encoding="utf-8",
                )
                session.chunks.append(Chunk(
                    str(i), path, "Original document text.", 1, 1,
                    "markdown_text", None, None,
                ))
            kilin.apply_source_manifest(
                project, kilin.preview_source_manifest(project, tuple(
                    kilin.RoleEdit(path.as_posix(), "document")
                    for path in paths
                )),
            )
            session._prepared_source_root = project.source.resolve()
            session._current_index_source_state = build_repository_manifest({
                "repository": str(project.source), "complete": True,
                "selected_files": [path.as_posix() for path in paths],
            })
            # Both intents use the same source membership and router result;
            # only the implicit-document policy changes the final scope.
            intent = _intent()
            code = replace(intent, prefer_source_code=True)
            cases = (
                ("Explain each of them.", code, "restricted"),
                ("Explain each of them.", intent, "project"),
                ("Explain each paper.", code, "project"),
                ("Explain each paper in a.md.", code, "restricted"),
                ("Which functions read documents? Explain each of them.",
                 intent, "restricted"),
            )
            for question, resolved, mode in cases:
                with self.subTest(question=question, mode=mode):
                    with patch.object(
                        rag, "resolve_documents",
                        return_value=rag.DocumentResolution(
                            mode, paths[:1] if mode == "restricted" else (),
                            "inferred",
                        ),
                    ):
                        view = session._ordinary_source_view(
                            ToolRequest(question, question), resolved,
                        )
                    self.assertEqual(view.operation.scope.mode, mode)
                    expected = paths[:1] if mode == "restricted" else paths
                    self.assertEqual(set(view.evidence), set(expected))

    def test_prompt_without_multiple_sources_remains_unchanged(self):
        question = "Summarize each paper."
        evidence = (_evidence(1, path="a.pdf"),)
        self.assertEqual(rag._answer_prompt(question, ()), question)
        single = rag._answer_prompt(question, evidence)
        self.assertNotIn("The question is about several", single)
        self.assertIn("Cite only the evidence numbers [1]", single)
        repeated = (*evidence, _evidence(2, path="a.pdf", start=7))
        self.assertNotIn("The question is about several",
                         rag._answer_prompt(question, repeated))


if __name__ == "__main__":
    unittest.main()
