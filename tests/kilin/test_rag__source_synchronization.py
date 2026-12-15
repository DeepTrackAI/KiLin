"""Verify manual source changes using the real RAG preparation boundary.

Model adapters alone are replaced; source selection, role reconciliation,
incremental indexing, evidence checks and checkpoints are production code.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from contextlib import contextmanager, ExitStack
import errno
import json
from pathlib import Path
import os
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from kilin import prepare_sources_workspace, rag
from kilin.source_manifest import inspect_source_manifest
from kilin.source_views import SourceViewConflict
from kilin.trace_logging import TraceConfig
from kilin.system_testing import Experiment
from tests.kilin._rag_support import _session
from tests.kilin.retrievals._support import FakeEmbeddings


@contextmanager
def _prepared(*, tracing=False):
    """Open a model-free session with two manually added source files."""
    with TemporaryDirectory() as temp, ExitStack() as stack:
        root = Path(temp)
        project = prepare_sources_workspace([], "code", root / "project")
        a = project.source / "alpha.md"
        b = project.source / "beta.md"
        a.write_text("# Alpha\nThe original diffusion result.\n")
        b.write_text("# Beta\nThe unchanged observation.\n")
        embedding = FakeEmbeddings()
        embedding.model_id = "test-model"
        embedding.model_source = "test-source"
        embedding.count_tokens = lambda text: len(text.split())
        embedding.close = Mock()
        chat = _session().chat_session
        for name, response in (
            ("choose_backend", "mlx"), ("create_llm", chat.llm),
            ("ChatSession", chat), ("EmbeddingSession", embedding),
            ("embedding_model_identity", "a" * 64),
        ):
            stack.enter_context(patch.object(rag, name,
                                             return_value=response))
        session = rag.RAGSession(
            project.root, trace=TraceConfig(enabled=tracing),
        )
        try:
            yield session, embedding, a, b
        finally:
            session.close()


class TestAutomaticSourceSynchronization(unittest.TestCase):
    """External changes cannot introduce stale passages into a new turn."""

    def test_open_add_remove_and_empty(self):
        with _prepared() as (session, embedding, a, b):
            self.assertEqual(
                inspect_source_manifest(session.project).selected,
                ("alpha.md", "beta.md"),
            )
            self.assertFalse(inspect_source_manifest(session.project).pending)
            generation = session._index_generation()
            calls = len(embedding.calls)
            with patch.object(rag, "build_repository_manifest",
                              wraps=rag.build_repository_manifest) as hash_:
                self.assertIsNone(session.ensure_sources_current())
                hash_.assert_not_called()
            self.assertEqual(len(embedding.calls), calls)
            a.unlink()
            c = b.with_name("gamma.md")
            c.write_text("# Gamma\nNew diffusion evidence.\n")
            with self.assertRaises(SourceViewConflict):
                session.source_view()
            session.ask("Explain diffusion", use_router=False)
            self.assertNotEqual(session._index_generation(), generation)
            self.assertEqual({chunk.path.name for chunk in session.chunks},
                             {"beta.md", "gamma.md"})
            self.assertIn("alpha.md", [
                item.path for item in
                inspect_source_manifest(session.project).inactive_files
            ])
            b.unlink()
            c.unlink()
            session.ask("Hello", use_router=False)
            self.assertEqual(session.index_status, "empty")
            self.assertEqual(session.turns[-1].evidence, ())
            self.assertEqual(session.chunks, [])

    def test_touch_and_same_size_replacement(self):
        with _prepared() as (session, embedding, a, b):
            original = a.stat()
            calls = len(embedding.calls)
            generation = session._index_generation()
            os.utime(a, ns=(original.st_atime_ns,
                            original.st_mtime_ns + 1000000000))
            session.ensure_sources_current()
            self.assertEqual(session._index_generation(), generation)
            self.assertEqual(len(embedding.calls), calls)
            changed = a.read_text().replace("original", "modified")
            stamp = a.stat()
            a.write_text(changed)
            os.utime(a, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
            session.ensure_sources_current()
            self.assertNotEqual(session._index_generation(), generation)
            self.assertGreater(len(embedding.calls), calls)
            self.assertTrue(any("modified" in chunk.text
                                for chunk in session.chunks))
            # Atomic replacement also changes the stat identity.
            replacement = a.with_suffix(".tmp")
            replacement.write_text(changed.replace("modified", "replaced"))
            os.replace(replacement, a)
            session.ensure_sources_current()
            self.assertTrue(any("replaced" in chunk.text
                                for chunk in session.chunks))

    def test_failed_refresh_blocks_old_generation_and_retries(self):
        with _prepared() as (session, embedding, a, b):
            old = session._index_generation()
            a.write_text("# Different\nReplacement evidence.\n")
            with patch.object(rag, "save_indexes",
                              side_effect=OSError("interrupted write")):
                with self.assertRaises(SourceViewConflict):
                    session.ensure_sources_current()
            self.assertEqual(session._index_generation(), old)
            self.assertFalse((session.project.indexes /
                              "settings.json").exists())
            with self.assertRaises(SourceViewConflict):
                session.source_view()
            session.ensure_sources_current()
            self.assertNotEqual(session._index_generation(), old)
            self.assertTrue(any("Replacement" in chunk.text
                                for chunk in session.chunks))

    def test_mutation_after_model_answer_is_not_committed(self):
        with _prepared() as (session, embedding, a, b):
            session.ask("Explain diffusion", use_router=False)
            old_state = session.conversation_path.read_bytes()
            count = len(session.turns)

            def mutate(*args, **kwargs):
                a.write_text("# Changed during answering\n")
                return "Stale draft"

            with patch.object(session.chat_session, "reply",
                              side_effect=mutate):
                with self.assertRaises(SourceViewConflict):
                    session.ask("Explain diffusion", use_router=False)
            self.assertEqual(len(session.turns), count)
            self.assertEqual(session.conversation_path.read_bytes(),
                             old_state)
            session.ask("Explain diffusion", use_router=False)
            self.assertEqual(len(session.turns), count + 1)

    def test_hash_rejected_even_with_matching_metadata(self):
        with _prepared() as (session, embedding, a, b):
            a.write_text("# Alpha\nUnindexed content.\n")
            with patch.object(rag, "capture_snapshot",
                              return_value=session._source_snapshot):
                with self.assertRaises(SourceViewConflict):
                    session._verify_source_paths((Path("alpha.md"),))
            self.assertTrue(session._source_refresh_failed)

    def test_file_local_access_failure_is_retried(self):
        with _prepared() as (session, embedding, a, b):
            a.write_text("# Unavailable file\nNew content.\n")
            real_open = Path.open

            def deny(path, *args, **kwargs):
                if path == a and args and args[0] == "rb":
                    raise PermissionError(errno.EACCES, "Test denial")
                return real_open(path, *args, **kwargs)

            with patch.object(Path, "open", deny):
                session.ensure_sources_current()
                self.assertEqual(
                    {chunk.path.name for chunk in session.chunks},
                    {"beta.md"},
                )
                self.assertEqual(session.source_read_failures[0]["path"],
                                 "alpha.md")
                self.assertIn("alpha.md", session._source_snapshot.names)
            session.ensure_sources_current()
            self.assertEqual(session.source_read_failures, ())
            self.assertTrue(any("New content" in chunk.text
                                for chunk in session.chunks))

    def test_changed_during_preparation_cannot_publish_new_index(self):
        with _prepared() as (session, embedding, a, b):
            old = session._index_generation()
            a.write_text("# Changed before indexing\n")
            original = session._prepare_source

            def change(*args, **kwargs):
                result = original(*args, **kwargs)
                a.write_text("# Changed during indexing\n")
                return result

            with patch.object(session, "_prepare_source",
                              side_effect=change):
                with self.assertRaises(SourceViewConflict):
                    session.ensure_sources_current()
            self.assertEqual(session._index_generation(), old)
            session.ensure_sources_current()
            self.assertTrue(any("during indexing" in chunk.text
                                for chunk in session.chunks))

    def test_reappearing_source_needs_explicit_role_resolution(self):
        with _prepared() as (session, embedding, a, b):
            old_content = a.read_text()
            a.unlink()
            session.ensure_sources_current()
            a.write_text(old_content)
            session.ensure_sources_current()
            inspection = inspect_source_manifest(session.project)
            self.assertIn("alpha.md", inspection.pending)
            self.assertIn("alpha.md", session._source_snapshot.names)

    def test_external_change_has_explicit_replay_diagnostic(self):
        with _prepared(tracing=True) as (session, embedding, a, b):
            a.write_text("# External replacement\n")
            session.ask("Explain diffusion", use_router=False)
            root = session.project.root
            session.close()
            trace = json.loads((root / "logs" / "traces" /
                                "project.json").read_text())
            self.assertIn("source.synchronization.external",
                          json.dumps(trace))
            # The direct core fixture lacks a GUI creation command. Even
            # then the external mutation must have its own diagnostic.
            report = Experiment(root).validate()
            self.assertIn("source.history.external",
                          {issue.code for issue in report.issues})

    def test_missing_root_does_not_become_empty_project(self):
        with _prepared() as (session, embedding, a, b):
            original = session._index_generation()
            a.parent.rename(a.parent.with_name("temporarily-moved"))
            with self.assertRaises(SourceViewConflict):
                session.ask("Hello", use_router=False)
            self.assertEqual(session._index_generation(), original)
            self.assertEqual(len(session.turns), 0)


if __name__ == "__main__":
    unittest.main()
