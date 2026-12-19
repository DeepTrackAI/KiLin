"""Preserve the resolved author policy throughout ordinary RAG retrieval.

Use a real accepted workspace and the existing model-free RAG fixtures.
Check the final source view and the arguments passed to retrieval, not
only the filename recognizer in isolation.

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
from kilin.answering import RouteDecision
from kilin.repository import build_repository_manifest
from kilin.source_views import SourceViewConflict
from kilin.tools import EarlierTurn, ToolRequest
from tests.kilin._rag_support import (
    _answer_patches, _evidence, _intent, _session, _turn, _type_config,
)
from tests.kilin.retrievals._support import chunk


class TestRAGAuthorScope(unittest.TestCase):

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.project = kilin.initialize_project(
            Path(directory.name) / "workspace", "code",
        )
        self.hub = Path("kilin/huggingface.py")
        self.outputs = Path("kilin/tools/_shared/outputs.py")
        self.model_doc = Path("docs/model2026_management.md")
        self.tool_doc = Path("docs/tool_2026_packages.md")
        self.texts = {
            self.hub: "def download_model():\n    return 'snapshot'\n",
            self.outputs: "def save_output_file():\n    return 'output'\n",
            self.model_doc: "Model management documentation.\n",
            self.tool_doc: "Tool package documentation.\n",
        }
        for path, text in self.texts.items():
            target = self.project.source / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
        # Accept the source roles before capturing the indexed inventory.
        edits = tuple(kilin.RoleEdit(
            path.as_posix(), "source" if path.suffix == ".py"
            else "documentation",
        ) for path in self.texts)
        kilin.apply_source_manifest(
            self.project, kilin.preview_source_manifest(self.project, edits),
        )
        self.session = _session(self.project.root)
        self.session.project = self.project
        self.session.chunks = [
            chunk(str(i), text, path=path.as_posix(),
                  kind="python_function" if path.suffix == ".py"
                  else "markdown_text")
            for i, (path, text) in enumerate(self.texts.items())
        ]
        self.session._prepared_index_metadata = {"test": "configuration"}
        self.session._prepared_source_root = self.project.source.resolve()
        self._refresh_state()
        self.intent = replace(_intent(), prefer_source_code=True)

    def _refresh_state(self):
        self.session._current_index_source_state = build_repository_manifest({
            "repository": str(self.project.source), "complete": True,
            "selected_files": [path.as_posix() for path in self.texts],
        })

    def test_issue_222_questions_keep_the_correct_code_eligible(self):
        for question, code in (
            ("Explain how save_output_file writes a tool's output into the "
             "project without overwriting an existing file.", self.outputs),
            ("Explain how download_model reports download progress to its "
             "caller, and where the downloaded model files are stored.",
             self.hub),
        ):
            with self.subTest(question=question):
                view = self.session._ordinary_source_view(
                    ToolRequest(question, question), self.intent,
                    route_scope=True,
                )
                self.assertEqual(view.operation.scope.mode, "project")
                self.assertEqual(view.operation.scope.paths, ())
                self.assertIn(code, view.evidence)
                self.assertEqual(set(view.evidence), set(self.texts))
        self.session.embedding_session.embed_query.assert_not_called()

    def test_live_view_retains_explicit_file_and_earlier_evidence(self):
        explicit = self.session._ordinary_source_view(
            ToolRequest("Explain huggingface.py.", "x"), self.intent,
        )
        self.assertEqual(explicit.operation.scope.mode, "restricted")
        self.assertEqual(explicit.operation.scope.paths, (self.hub,))
        earlier = (EarlierTurn(1, "Explain how the model is loaded.",
                               paths=(self.hub,)),)
        followup = self.session._ordinary_source_view(
            ToolRequest("How does it handle errors?", "x", earlier=earlier),
            self.intent,
        )
        self.assertEqual(followup.operation.scope.mode, "restricted")
        self.assertEqual(followup.operation.scope.paths, (self.hub,))
        self.assertEqual(followup.evidence, (self.hub,))
        self.session.embedding_session.embed_query.assert_not_called()

    def test_unavailable_explicit_file_does_not_widen_scope(self):
        # The accepted manifest still identifies this removed operand.
        (self.project.source / self.model_doc).unlink()
        del self.texts[self.model_doc]
        self.session.chunks = [item for item in self.session.chunks
                               if item.path != self.model_doc]
        self._refresh_state()
        with self.assertRaisesRegex(SourceViewConflict, "no longer selected"):
            self.session._ordinary_source_view(
                ToolRequest("Explain model2026_management.md.", "x"),
                self.intent,
            )
        # Incidental author-like wording is not an unavailable operand.
        view = self.session._ordinary_source_view(
            ToolRequest("Explain how the model is loaded.", "x"), self.intent,
        )
        self.assertEqual(view.operation.scope.mode, "project")
        self.assertIn(self.hub, view.evidence)
        self.session.embedding_session.embed_query.assert_not_called()

    def test_live_and_fallback_search_pass_the_same_policy(self):
        question = "Explain how the downloaded model files are stored."
        real_scope = rag.resolve_documents
        for live in (True, False):
            for prefer_code in (True, False):
                with self.subTest(live=live, prefer_code=prefer_code):
                    session = self.session if live else _session()
                    session.chunks = self.session.chunks
                    session.turns = []
                    intent = replace(self.intent,
                                     prefer_source_code=prefer_code)
                    path = self.hub if prefer_code else self.model_doc
                    with _answer_patches(session, intent) as mocks:
                        mocks.retrieve.return_value = (
                            _evidence(path=path.as_posix()),
                        )
                        with (
                            patch.object(rag, "resolve_documents",
                                         wraps=real_scope) as scope,
                            patch.object(session, "_behavior_config",
                                         return_value=_type_config(intent)),
                        ):
                            session.ask(question, use_router=False)
                    scope.assert_called_once()
                    self.assertIs(scope.call_args.kwargs["authors"],
                                  not prefer_code)
                    options = mocks.retrieve.call_args.kwargs
                    self.assertEqual(
                        options["scope_mode"],
                        "project" if prefer_code else "restricted",
                    )
                    self.assertEqual(tuple(options["scope"]),
                                     () if prefer_code else (self.model_doc,))
                    if live:
                        self.assertIn(path, options["view"].evidence)
                    else:
                        self.assertNotIn("view", options)
                    self.assertEqual(session.turns[-1].evidence[0].path, path)
                    mocks.retrieve.assert_called_once()

    def test_fallback_followup_uses_recorded_evidence(self):
        session = _session()
        session.chunks = self.session.chunks
        session.turns = [_turn(
            question="Explain how the model is loaded.",
            evidence=(_evidence(path=self.hub.as_posix()),),
        )]
        real_scope = rag.resolve_documents
        decision = RouteDecision(self.intent.intent_id, False,
                                 related_turn_ids=(1,))
        with _answer_patches(session, self.intent, decision) as mocks:
            mocks.retrieve.return_value = (
                _evidence(path=self.hub.as_posix()),
            )
            with patch.object(rag, "resolve_documents", wraps=real_scope):
                session.ask("How does it handle errors?", use_router=False)
        self.assertEqual(tuple(mocks.retrieve.call_args.kwargs["scope"]),
                         (self.hub,))
        self.assertEqual(mocks.retrieve.call_args.kwargs["scope_mode"],
                         "restricted")
        self.assertEqual(session.turns[-1].evidence[0].path, self.hub)


if __name__ == "__main__":
    unittest.main()
