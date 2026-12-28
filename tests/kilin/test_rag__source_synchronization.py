"""Verify manual source changes using the real RAG preparation boundary.

Model adapters alone are replaced; source selection, role reconciliation,
incremental indexing, evidence checks and checkpoints are production code.
Every guarantee is repeated with untrustworthy file stamps, as on Windows,
where ``st_ctime`` is the creation time and accepted bytes must be hashed.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import replace
import errno
import json
from pathlib import Path
import os
import subprocess
import sys
import unittest
from unittest.mock import patch

from kilin import _source_sync, rag
from kilin.source_manifest import inspect_source_manifest
from kilin.source_views import SourceViewConflict
from kilin.system_testing import Experiment
from tests.kilin._source_sync_support import _prepared


class TestAutomaticSourceSynchronization(unittest.TestCase):
    """External changes cannot introduce stale passages into a new turn."""

    def test_sync_and_answer_without_any_gui_import(self):
        script = """
import importlib.abc
import sys

class RejectGui(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if (fullname == "kilin.gui" or fullname.startswith("kilin.gui.")
                or fullname.split(".")[0] == "PySide6"):
            raise AssertionError("Unexpected GUI import: " + fullname)
        return None

sys.meta_path.insert(0, RejectGui())
from tests.kilin._source_sync_support import _prepared
with _prepared() as (session, embedding, a, b):
    a.write_text("# Changed source\\nNew diffusion evidence.")
    seen = []
    session.ask("Explain diffusion", use_router=False,
                on_sources_synchronized=seen.append)
    assert len(seen) == 1
    assert len(session.turns) == 1
"""
        result = subprocess.run(
            [sys.executable, "-c", script], capture_output=True,
            text=True, timeout=30, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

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

    def test_sources_stay_the_same_during_an_answer(self):
        with _prepared() as (session, embedding, a, b):
            old = session._index_generation()
            a.write_text("# Changed\n")
            with patch.object(session, "_frozen_source_state", {}), \
                    self.assertRaisesRegex(SourceViewConflict,
                                           "during an active answer"):
                session.refresh_sources(session.project)
            self.assertEqual(session._index_generation(), old)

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


def _unreliable_stamps(case: unittest.TestCase) -> None:
    """Treat every snapshot as lacking trustworthy change stamps."""
    original = rag.capture_snapshot

    def capture(*args, **kwargs):
        snapshot = original(*args, **kwargs)
        # Windows ctime is not a content-change indicator. Retain all other
        # identity fields so normal writes and replacements remain visible.
        return replace(snapshot, files=tuple(
            (name, (*stamp[:4], 0)) for name, stamp in snapshot.files
        ))

    for patcher in (
        patch.object(_source_sync.SourceSnapshot, "reliable",
                     property(lambda snapshot: False)),
        patch.object(rag, "capture_snapshot", side_effect=capture),
    ):
        patcher.start()
        case.addCleanup(patcher.stop)



class TestUnreliableStampSynchronization(
    TestAutomaticSourceSynchronization,
):
    """Repeat every synchronization guarantee with content hashing."""

    def setUp(self):
        super().setUp()
        _unreliable_stamps(self)


class TestUnreliableStampHashing(unittest.TestCase):
    """Hash at answer boundaries, not at every intermediate checkpoint."""

    def setUp(self):
        _unreliable_stamps(self)

    def _hashed_during(self, action) -> list[str]:
        hashed = []
        original = _source_sync.build_repository_manifest

        def record(report, **kwargs):
            hashed.extend(report["selected_files"])
            return original(report, **kwargs)

        with patch.object(_source_sync, "build_repository_manifest",
                          record):
            action()
        return hashed

    def test_one_question_hashes_each_source_at_boundaries(self):
        with _prepared() as (session, embedding, a, b):
            for _ in range(2):
                hashed = self._hashed_during(
                    lambda: session.ask("Explain diffusion",
                                        use_router=False)
                )
                self.assertEqual(sorted(hashed),
                                 ["alpha.md"] * 2 + ["beta.md"] * 2)

    def _desktop_question(self, session):
        # Desktop and standalone callers use the same core boundary.
        session.ask("Explain diffusion", use_router=False,
                    on_sources_synchronized=lambda result: None)

    def test_desktop_question_hashes_each_source_at_boundaries(self):
        with _prepared() as (session, embedding, a, b):
            for _ in range(2):
                hashed = self._hashed_during(
                    lambda: self._desktop_question(session)
                )
                self.assertEqual(sorted(hashed),
                                 ["alpha.md"] * 2 + ["beta.md"] * 2)

    def test_desktop_questions_check_bytes_again(self):
        with _prepared() as (session, embedding, a, b):
            self._desktop_question(session)
            stamp = a.stat()
            a.write_text(a.read_text().replace("original", "modified"))
            os.utime(a, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
            self._desktop_question(session)
            self.assertTrue(any("modified" in chunk.text
                                for chunk in session.chunks))

    def test_standalone_check_does_not_hide_stamp_changes(self):
        with _prepared() as (session, embedding, a, b):
            session.ensure_sources_current()
            a.write_text("# Alpha\nA longer replacement written later.\n")
            session.ask("Explain diffusion", use_router=False)
            self.assertTrue(any("longer replacement" in chunk.text
                                for chunk in session.chunks))

    def test_standalone_check_cannot_authorize_later_answer(self):
        with _prepared() as (session, embedding, a, b):
            session.ensure_sources_current()
            stamp = a.stat()
            a.write_text(a.read_text().replace("original", "modified"))
            os.utime(a, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
            session.ask("Explain diffusion", use_router=False)
            self.assertTrue(any("modified" in chunk.text
                                for chunk in session.chunks))

    def test_same_stamp_write_during_answer_is_not_committed(self):
        with _prepared() as (session, embedding, a, b):
            session.ask("Explain diffusion", use_router=False)
            previous = session.conversation_path.read_bytes()
            count = len(session.turns)

            def mutate(*args, **kwargs):
                stamp = a.stat()
                a.write_text(a.read_text().replace("original", "modified"))
                os.utime(a, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
                return "Stale draft"

            with patch.object(session.chat_session, "reply",
                              side_effect=mutate):
                with self.assertRaises(SourceViewConflict):
                    session.ask("Explain diffusion", use_router=False)
            self.assertEqual(len(session.turns), count)
            self.assertEqual(session.conversation_path.read_bytes(), previous)

    def test_publication_rejects_same_stamp_edit(self):
        from kilin.tools._shared.outputs import save_output_file

        with _prepared() as (session, embedding, a, b):
            session.ensure_sources_current()
            verified = session._content_verified
            with session._freeze_sources([], verified):
                stamp = a.stat()
                a.write_text(a.read_text().replace("original", "modified"))
                os.utime(a, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
                with self.assertRaises(SourceViewConflict):
                    save_output_file(
                        session.project.root, "report.md", "Stale report",
                        validate=lambda: session._validate_frozen_sources(
                            rehash=True
                        ),
                    )
            self.assertFalse((session.project.root / "outputs" /
                              "report.md").exists())

    def test_each_question_checks_bytes_again(self):
        with _prepared() as (session, embedding, a, b):
            session.ask("Explain diffusion", use_router=False)
            # Same size and modification time: only hashing can tell.
            stamp = a.stat()
            a.write_text(a.read_text().replace("original", "modified"))
            os.utime(a, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
            session.ask("Explain diffusion", use_router=False)
            self.assertTrue(any("modified" in chunk.text
                                for chunk in session.chunks))

    def test_write_during_question_is_rejected(self):
        with _prepared() as (session, embedding, a, b):
            session.ask("Explain diffusion", use_router=False)
            count = len(session.turns)

            def mutate(*args, **kwargs):
                a.write_text("# Changed during answering, longer\n")
                return "Stale draft"

            with patch.object(session.chat_session, "reply",
                              side_effect=mutate):
                with self.assertRaises(SourceViewConflict):
                    session.ask("Explain diffusion", use_router=False)
            self.assertEqual(len(session.turns), count)

    def test_unaccepted_evidence_is_still_rejected(self):
        with _prepared() as (session, embedding, a, b):
            session.ensure_sources_current()
            session._validate_source_snapshot()
            with self.assertRaises(SourceViewConflict):
                session._verify_source_paths((Path("missing.md"),))

    def test_unaccepted_evidence_is_rejected_inside_answer(self):
        with _prepared() as (session, embedding, a, b):
            session.ensure_sources_current()
            verified = session._content_verified
            with session._freeze_sources([], verified):
                with self.assertRaises(SourceViewConflict):
                    session._verify_source_paths((Path("missing.md"),))

    def test_refresh_notifies_only_after_indexing(self):
        with _prepared() as (session, embedding, a, b):
            seen = []
            session.ask("Explain diffusion", use_router=False,
                        on_sources_synchronized=seen.append)
            self.assertEqual(seen, [])
            a.write_text("# Alpha\nModified diffusion result.\n")

            def notify(result):
                self.assertTrue(any("Modified" in chunk.text
                                    for chunk in session.chunks))
                seen.append(result)

            session.ask("Explain diffusion", use_router=False,
                        on_sources_synchronized=notify)
            self.assertEqual(len(seen), 1)


if __name__ == "__main__":
    unittest.main()
