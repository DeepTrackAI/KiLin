"""Enforce exclusive source ownership across workspace and session APIs.

Invalid ownership must be rejected before sources, semantic metadata, traces,
or conversation ownership change. Saved project and semantic records remain
available for read-only inspection independently of operational eligibility.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from functools import partial
import json
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch, sentinel

from kilin import project, rag, source_manifest, workspace
from kilin._source_ownership import source_ownership
from kilin.repository import build_repository_manifest, scan_repository
from kilin.trace_logging import TraceConfig
from tests.kilin._rag_support import _session


_INVALID_STATES = tuple(
    (owner, state)
    for owner in ("imports", "mirror")
    for state in ("json", "version", "structure", "link", "dangling", "folder")
) + (("both", "conflict"),)


class TestWorkspaceOwnership(unittest.TestCase):
    """Use ordinary local projects to check ownership at every boundary."""

    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.original = self.root / "original" / "a.py"
        self.original.parent.mkdir()
        self.original.write_text("original source\n", encoding="utf-8")
        self.extra = self.root / "additional" / "a.py"
        self.extra.parent.mkdir()
        self.extra.write_text("additional source\n", encoding="utf-8")
        self.project = workspace.prepare_sources_workspace(
            [self.original], "code", self.root / "workspace"
        )
        self.imports = self.project.root / "sources.json"
        self.mirror = self.project.root / "source_snapshot.json"
        self.valid_imports = json.loads(self.imports.read_text())
        self.valid_mirror = {
            **build_repository_manifest(scan_repository(
                self.original.parent, extensions=(".py",),
            )),
            "source_directory": str(self.original.parent),
        }
        self.saved_semantics = source_manifest.read_source_manifest(
            self.project
        )
        self.preview = source_manifest.preview_source_manifest(self.project)
        self.report = scan_repository(
            self.project.source, extensions=self.project.profile.extensions,
        )

    def _inventory(self) -> dict[str, tuple]:
        """Capture entry kinds, contents, modes and modification times."""

        entries = {}
        for path in self.root.rglob("*"):
            status = path.lstat()
            name = path.relative_to(self.root).as_posix()
            metadata = (stat.S_IMODE(status.st_mode), status.st_mtime_ns)
            if stat.S_ISLNK(status.st_mode):
                entries[name] = ("link", os.readlink(path), *metadata)
            elif stat.S_ISREG(status.st_mode):
                entries[name] = ("file", path.read_bytes(), *metadata)
            else:
                entries[name] = ("directory", *metadata)
        return entries

    def _clear_ownership(self) -> None:
        """Remove only metadata entries created by this disposable fixture."""

        for path in (self.imports, self.mirror):
            if path.is_symlink() or path.is_file():
                path.unlink()
            elif path.exists():
                path.rmdir()

    def _damage(self, owner: str, state: str) -> None:
        """Install one malformed, unsafe, or conflicting ownership state."""

        self._clear_ownership()
        if owner == "both":
            self.imports.write_text(json.dumps(self.valid_imports))
            self.mirror.write_text(json.dumps(self.valid_mirror))
            return
        path = self.imports if owner == "imports" else self.mirror
        valid = self.valid_imports if owner == "imports" else self.valid_mirror
        if state == "json":
            path.write_text("{broken", encoding="utf-8")
        elif state == "structure":
            path.write_text("[]", encoding="utf-8")
        elif state == "version":
            payload = dict(valid)
            key = "version" if owner == "imports" else "format_version"
            payload[key] += 1
            path.write_text(json.dumps(payload), encoding="utf-8")
        elif state == "folder":
            path.mkdir()
        else:
            target = self.root / "outside-ownership.json"
            if target.exists():
                target.unlink()
            if state == "link":
                target.write_text(json.dumps(valid), encoding="utf-8")
            try:
                path.symlink_to(target)
            except (OSError, NotImplementedError):
                self.skipTest("Creating symbolic links is unavailable")

    def _workspace_operations(self) -> dict[str, partial]:
        """Return source consumers with real trace creation requested."""

        return {
            "add": partial(
                workspace.add_project_sources,
                self.project.root, [self.extra],
                trace=TraceConfig(enabled=True),
            ),
            "preview": partial(
                workspace.preview_project_sources,
                self.project, [self.extra],
            ),
            "find": partial(workspace.find_source_changes, self.project),
            "sync": partial(workspace.sync_project_sources, self.project),
            "remove": partial(
                workspace.remove_workspace_sources,
                self.project, ["sources/a.py"],
            ),
            "versions": partial(workspace.list_source_versions, self.project),
            "selection": partial(
                workspace.include_explicit_imports,
                self.project, self.report,
            ),
        }

    def _assert_rejected(self, operations: dict[str, partial]) -> None:
        """Ensure rejection precedes every observable filesystem change."""

        before = self._inventory()
        for name, operation in operations.items():
            with self.subTest(operation=name):
                with self.assertRaises((ValueError, OSError)):
                    operation()
                self.assertEqual(self._inventory(), before)

    def test_invalid_import_ownership_blocks_all_source_operations(self):
        """Malformed imports cannot mutate data or create tracing files."""

        for owner, state in _INVALID_STATES:
            if owner != "imports":
                continue
            with self.subTest(state=state):
                self._damage(owner, state)
                self._assert_rejected(self._workspace_operations())

    def test_invalid_mirror_ownership_blocks_all_source_operations(self):
        """Malformed mirrors cannot become unowned cumulative projects."""

        for owner, state in _INVALID_STATES:
            if owner != "mirror":
                continue
            with self.subTest(state=state):
                self._damage(owner, state)
                self._assert_rejected(self._workspace_operations())

    def test_conflicting_valid_ownership_blocks_all_source_operations(self):
        """Two individually valid manifests never grant shared ownership."""

        self._damage("both", "conflict")
        self._assert_rejected(self._workspace_operations())

    def test_semantic_writes_reject_before_acquiring_the_writer_lock(self):
        """A valid saved preview cannot authorize invalid source ownership."""

        trace = Mock()
        operations = {
            "initialize": partial(
                source_manifest.initialize_source_manifest,
                self.project, trace=trace,
            ),
            "preview": partial(
                source_manifest.preview_source_manifest, self.project,
            ),
            "apply": partial(
                source_manifest.apply_source_manifest,
                self.project, self.preview, trace=trace,
            ),
        }
        for owner, state in _INVALID_STATES:
            with self.subTest(owner=owner, state=state):
                self._damage(owner, state)
                self._assert_rejected(operations)
        trace.emit.assert_not_called()

    def test_semantic_refresh_reports_invalid_ownership_without_writes(self):
        """Failed reconciliation reports an error without a lock or trace."""

        trace = Mock()
        for owner, state in _INVALID_STATES:
            with self.subTest(owner=owner, state=state):
                self._damage(owner, state)
                before = self._inventory()
                result = source_manifest.refresh_source_manifest(
                    self.project, trace=trace,
                )
                self.assertIsNotNone(result.error)
                self.assertFalse(result.changed)
                self.assertIsNone(result.inspection)
                self.assertEqual(self._inventory(), before)
        trace.emit.assert_not_called()

    def test_saved_records_remain_readable_with_invalid_ownership(self):
        """Operational errors do not hide saved configuration or semantics."""

        for owner, state in _INVALID_STATES:
            with self.subTest(owner=owner, state=state):
                self._damage(owner, state)
                before = self._inventory()
                opened = project.open_project(self.project.root)
                self.assertEqual(opened, self.project)
                self.assertEqual(
                    source_manifest.read_source_manifest(opened),
                    self.saved_semantics,
                )
                self.assertEqual(self._inventory(), before)

    def test_rag_rejects_before_conversation_models_trace_or_progress(self):
        """Invalid ownership cannot start an active answering session."""

        progress = Mock()
        with (
            patch.object(rag.RAGSession, "_resolve_conversation_path") as path,
            patch.object(rag, "_conversation_trace") as trace,
            patch.object(rag, "ConversationFileLock") as lock,
            patch.object(rag, "EmbeddingSession") as embedding,
            patch.object(rag, "ChatSession") as chat,
        ):
            for owner, state in _INVALID_STATES:
                with self.subTest(owner=owner, state=state):
                    self._damage(owner, state)
                    before = self._inventory()
                    with self.assertRaises((ValueError, OSError)):
                        rag.RAGSession(
                            self.project.root, trace=TraceConfig(enabled=True),
                            progress_callback=progress,
                        )
                    self.assertEqual(self._inventory(), before)
            for observer in (path, trace, lock, embedding, chat, progress):
                observer.assert_not_called()

    def test_rag_refresh_preserves_loaded_state_before_rejecting(self):
        """Neither physical nor semantic refresh adopts invalid ownership."""

        session = _session(self.project.root)
        session.project = self.project
        session._suggestion_pool = sentinel.suggestions
        session.source_cards = sentinel.cards
        session.source_card_vectors = sentinel.vectors
        candidate = project.open_project(self.project.root)
        protected = {
            key: getattr(session, key)
            for key in (
                "project", "chunks", "indexes", "turns", "chat_session",
                "embedding_session", "source_cards", "source_card_vectors",
                "_suggestion_pool",
            )
        }
        operations = {
            "sources": partial(session.refresh_sources, candidate),
            "semantics": partial(session.refresh_source_metadata),
            "refresh_cards": partial(session.refresh_source_cards),
            "regenerate_cards": partial(session.regenerate_source_cards),
        }
        with (
            patch.object(session, "_prepare_retrieval") as retrieval,
            patch.object(session, "_prepare_source_cards") as cards,
            patch.object(session, "_project_diagnostics") as diagnostics,
            patch.object(
                session, "_project_embedding_diagnostics",
            ) as embedding_diagnostics,
            patch.object(session, "question_suggestions") as suggestions,
            patch.object(session, "welcome_prompts") as prompts,
        ):
            for owner, state in _INVALID_STATES:
                with self.subTest(owner=owner, state=state):
                    self._damage(owner, state)
                    self._assert_rejected(operations)
                    for key, value in protected.items():
                        self.assertIs(getattr(session, key), value)
            for observer in (
                retrieval, cards, diagnostics, embedding_diagnostics,
                suggestions, prompts,
            ):
                observer.assert_not_called()

    def test_valid_mirror_rejects_conversion_and_allows_inspection(self):
        """Valid mirrors remain selectable without cumulative ownership."""

        self._clear_ownership()
        self.mirror.write_text(json.dumps(self.valid_mirror), encoding="utf-8")
        before = self._inventory()
        operations = self._workspace_operations()
        self._assert_rejected({key: operations[key]
                               for key in ("add", "preview", "sync")})
        self.assertEqual(workspace.find_source_changes(self.project), {
            "added": [], "changed": [], "deleted": [], "edited": [],
        })
        self.assertEqual(workspace.list_source_versions(self.project), [])
        self.assertIs(workspace.include_explicit_imports(
            self.project, self.report,
        ), self.report)
        self.assertEqual(self._inventory(), before)

    def test_mirror_removal_keeps_ownership_and_sync_heals_only_owned(self):
        """Local removal stays reversible without adopting untracked files."""

        mirror = project.prepare_project_workspace(
            self.original.parent, "code", self.root / "mirrors",
        )
        manifest = mirror.root / "source_snapshot.json"
        ownership = manifest.read_bytes()
        manual = mirror.source / "manual.py"
        manual.write_text("keep manual\n", encoding="utf-8")
        original = self.original.read_bytes()
        self.assertEqual(workspace.remove_workspace_sources(
            mirror, ["sources/a.py"],
        ), ["sources/a.py"])
        self.assertFalse((mirror.source / "a.py").exists())
        self.assertEqual(manifest.read_bytes(), ownership)
        self.assertFalse((mirror.root / "sources.json").exists())
        project.synchronize_project_workspace(
            self.original.parent, mirror.root,
        )
        self.assertEqual((mirror.source / "a.py").read_bytes(), original)
        self.assertEqual(manual.read_text(encoding="utf-8"), "keep manual\n")
        self.assertEqual(manifest.read_bytes(), ownership)
        self.assertEqual(self.original.read_bytes(), original)

    def test_manual_project_acquires_import_ownership_without_adopting_files(
        self,
    ):
        """Explicit imports disambiguate existing untracked source copies."""

        self._clear_ownership()
        manual = self.project.source / "a.py"
        before = manual.read_bytes()
        self.assertIsNone(source_ownership(self.project.root))
        updated = workspace.add_project_sources(
            self.project.root, [self.extra]
        )
        records = json.loads(self.imports.read_text())["sources"]
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["original"], str(self.extra))
        self.assertNotEqual(records[0]["name"], "a.py")
        self.assertEqual(manual.read_bytes(), before)
        self.assertEqual(
            (updated.source / records[0]["name"]).read_bytes(),
            self.extra.read_bytes(),
        )
        self.assertEqual(source_ownership(updated.root), "imports")
        self.assertFalse(self.mirror.exists())

    def test_ownerless_removal_does_not_create_import_provenance(self):
        """Manual deletion leaves the project without external ownership."""

        self._clear_ownership()
        original = self.original.read_bytes()
        keep = self.project.source / "keep.py"
        keep.write_text("keep\n", encoding="utf-8")
        workspace.remove_workspace_sources(self.project, ["sources/a.py"])
        self.assertFalse((self.project.source / "a.py").exists())
        self.assertEqual(keep.read_text(encoding="utf-8"), "keep\n")
        self.assertEqual(self.original.read_bytes(), original)
        self.assertIsNone(source_ownership(self.project.root))


if __name__ == "__main__":
    unittest.main()
