"""Verify semantic reconciliation through physical source operations."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from configparser import ConfigParser
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch, sentinel
import warnings

import kilin
from kilin import source_manifest, workspace
from kilin._source_access import selected_source_file
from kilin.source_manifest import SOURCE_MANIFEST_FILE
from tests.kilin._rag_support import _session
from tests.kilin.retrievals._support import chunk


class TestSourceLifecycle(unittest.TestCase):
    """Use real local projects, without any model inference."""

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.destination = self.root / "workspace"
        self.outcomes = []

    def file(self, name, content="source text\n"):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def create(self, *paths):
        return kilin.prepare_sources_workspace(
            list(paths), "reviewing", self.destination,
            on_organization=self.outcomes.append,
        )

    def inspect(self, project):
        return kilin.inspect_source_manifest(project)

    def edit(self, project, *edits, **options):
        return kilin.apply_source_manifest(
            project, kilin.preview_source_manifest(project, edits, **options)
        )

    def roles(self, project):
        return {item.path: item.role for item in
                self.inspect(project).current_files}

    def test_creation_discovers_and_reports_after_publication(self):
        paper = self.file("paper.tex", "\\bibliography{refs}\n")
        refs = self.file("refs.bib")
        unknown = self.file("image.unknown")

        def observe(result):
            opened = kilin.open_project(self.destination)
            self.assertEqual(result.inspection, self.inspect(opened))
            self.outcomes.append(result)

        project = kilin.prepare_sources_workspace(
            [paper, refs, unknown], "reviewing", self.destination,
            on_organization=observe,
        )
        self.assertEqual(len(self.outcomes), 1)
        result = self.outcomes[0]
        self.assertTrue(result.changed)
        self.assertIsNone(result.error)
        self.assertEqual(result.inspection.snapshot.manifest.revision, 0)
        self.assertEqual(result.inspection.pending_roles,
                         ("image.unknown", "paper.tex", "refs.bib"))
        self.assertEqual(len(result.discovery.added), 1)
        self.assertEqual(result.discovery.added[0].key.source, "refs.bib")
        self.assertEqual(self.inspect(project), result.inspection)

    def test_empty_creation_and_batch_import_use_saved_defaults(self):
        project = self.create()
        self.assertEqual(self.outcomes[0].added_files, ())
        before = self.inspect(project).snapshot.manifest.organization
        a = self.file("one/a.md")
        b = self.file("two/a.md")
        # Existing projects do not silently accept installed declarations.
        with patch("kilin.source_manifest._accepted", side_effect=
                   AssertionError("must not adopt installed defaults")):
            project = kilin.add_project_sources(
                project.root, [a, b], on_organization=self.outcomes.append,
            )
        result = self.outcomes[-1]
        self.assertEqual(len(self.outcomes), 2)
        self.assertEqual(len(result.added_files), 2)
        self.assertEqual(result.inspection.snapshot.manifest.revision, 1)
        self.assertEqual(result.inspection.snapshot.manifest.organization,
                         before)
        self.assertEqual(len(result.inspection.pending_roles), 2)
        self.assertEqual(len(set(self.roles(project))), 2)
        manifest = project.root / SOURCE_MANIFEST_FILE
        content = manifest.read_bytes(), manifest.stat().st_mtime_ns
        result = kilin.refresh_source_manifest(project)
        self.assertFalse(result.changed)
        self.assertEqual(result.added_files, ())
        self.assertEqual(content, (manifest.read_bytes(),
                                   manifest.stat().st_mtime_ns))

    def test_saved_proposal_rule_and_detector_mismatch(self):
        from dataclasses import replace

        project = self.create()
        accepted = self.inspect(project).snapshot.manifest.organization
        declaration = accepted.declaration
        rules = tuple(replace(rule, mode="propose") for rule in
                      declaration.automatic_rules)
        self.edit(project, organization=replace(
            declaration, automatic_rules=rules,
        ))
        paper = self.file("paper.tex", "\\bibliography{refs}\n")
        refs = self.file("refs.bib")
        project = kilin.add_project_sources(
            project.root, [paper, refs],
            on_organization=self.outcomes.append,
        )
        result = self.outcomes[-1]
        self.assertEqual(len(result.discovery.proposed), 1)
        self.assertEqual(result.inspection.active_relations, ())
        # A newly installed detector does not activate itself on refresh.
        with patch.dict("kilin._source_discovery._DETECTOR_VERSIONS",
                        {"latex_bibliography": "99"}):
            result = kilin.refresh_source_manifest(project)
        self.assertFalse(result.changed)
        self.assertEqual(result.discovery.proposed, ())
        self.assertTrue(result.discovery.diagnostics)
        self.assertEqual(self.inspect(project).active_relations, ())

    def test_manual_arrival_and_read_only_open(self):
        project = kilin.initialize_project(
            self.destination, "reviewing",
            on_organization=self.outcomes.append,
        )
        (project.source / "manual.md").write_text("manual\n")
        manifest = project.root / SOURCE_MANIFEST_FILE
        before = manifest.read_bytes()
        project = kilin.open_project(project.root)
        self.assertEqual(manifest.read_bytes(), before)
        self.assertEqual(self.inspect(project).pending, ("manual.md",))
        result = kilin.refresh_source_manifest(project)
        self.assertEqual(result.inspection.pending, ())
        self.assertEqual(result.inspection.pending_roles, ("manual.md",))
        self.assertEqual(self.roles(project), {"manual.md": "unassigned"})

    def test_replacement_removal_and_explicit_restoration(self):
        paper = self.file("paper.tex", "\\bibliography{refs}\n")
        refs = self.file("refs.bib")
        project = self.create(paper, refs)
        self.edit(project, kilin.RoleEdit("paper.tex", "under_review"),
                  kilin.RelationEdit("refs.bib", "paper.tex",
                                     "bibliography_for"))
        paper.write_text("changed manuscript\n")
        kilin.sync_project_sources(project,
                                   on_organization=self.outcomes.append)
        self.assertFalse(self.outcomes[-1].changed)
        self.assertEqual(self.roles(project)["paper.tex"], "under_review")
        self.assertEqual(self.inspect(project).active_relations[0].origin,
                         "user")
        kilin.remove_workspace_sources(
            project, ["sources/paper.tex"],
            on_organization=self.outcomes.append,
        )
        self.assertTrue(paper.exists())
        self.assertEqual(self.inspect(project).active_relations, ())
        self.assertEqual(self.inspect(project).inactive_files[0].path,
                         "paper.tex")
        kilin.add_project_sources(project.root, [paper],
                                  on_organization=self.outcomes.append)
        self.assertIn("paper.tex", self.inspect(project).pending_roles)
        self.assertNotIn("paper.tex", self.roles(project))
        self.edit(project, kilin.ResolveSourceEdit("paper.tex", True))
        self.assertEqual(self.roles(project)["paper.tex"], "under_review")
        self.assertEqual(self.inspect(project).active_relations[0].origin,
                         "user")

    def test_retained_version_does_not_become_current_or_auto_parent(self):
        paper = self.file("paper.tex", "\\bibliography{refs}\n")
        refs = self.file("refs.bib")
        project = self.create(paper, refs)
        self.edit(project, kilin.RoleEdit("paper.tex", "under_review"),
                  kilin.RelationEdit("refs.bib", "paper.tex",
                                     "bibliography_for", "unlink"))
        paper.write_text("\\bibliography{refs}\nupdated manuscript\n")
        kilin.sync_project_sources(
            project, decisions={"sources/paper.tex": "keep_both"},
            on_organization=self.outcomes.append,
        )
        view = self.inspect(project)
        version, = kilin.list_source_versions(project)
        archive = Path(version["version"]).relative_to("sources").as_posix()
        self.assertEqual(view.retained_versions, (archive,))
        self.assertIn(archive, view.selected)
        self.assertNotIn(archive, self.roles(project))
        self.assertNotIn(archive, view.pending_roles)
        self.assertEqual(self.roles(project)["paper.tex"], "under_review")
        self.assertEqual(view.active_relations, ())
        self.assertEqual(len(view.snapshot.manifest.suppressed_automatic), 1)

    def test_partial_folder_import_records_actual_success(self):
        project = self.create()
        self.file("folder/a.md")
        self.file("folder/b.md")
        original = workspace._copy_file

        def fail_second(source, destination, **options):
            if source.name == "b.md":
                raise OSError("second copy failed")
            return original(source, destination, **options)

        with patch.object(workspace, "_copy_file", side_effect=fail_second):
            with self.assertRaisesRegex(OSError, "second copy failed"):
                kilin.add_project_sources(
                    project.root, [self.root / "folder"],
                    on_organization=self.outcomes.append,
                )
        result = self.outcomes[-1]
        self.assertIsNone(result.error)
        self.assertEqual(self.roles(project), {"folder/a.md": "unassigned"})
        self.assertEqual(len(result.added_files), 1)
        records = json.loads((project.root / "sources.json").read_text())
        self.assertEqual(records["sources"][0]["files"], ["a.md"])
        self.assertFalse((project.source / "folder/b.md").exists())

    def test_partial_removal_reconciles_only_deleted_paths(self):
        a, b = self.file("a.md"), self.file("b.md")
        project = self.create(a, b)
        self.edit(project, kilin.RoleEdit("a.md", "under_review"),
                  kilin.RoleEdit("b.md", "reference"))
        unlink = Path.unlink

        def fail_second(path, *args, **kwargs):
            if path == project.source / "b.md":
                raise OSError("second deletion failed")
            return unlink(path, *args, **kwargs)

        with patch.object(Path, "unlink", fail_second):
            with self.assertRaisesRegex(OSError, "second deletion failed"):
                kilin.remove_workspace_sources(
                    project, ["sources/a.md", "sources/b.md"],
                    on_organization=self.outcomes.append,
                )
        self.assertEqual(self.roles(project), {"b.md": "reference"})
        self.assertEqual(self.outcomes[-1].inspection.inactive_files[0].role,
                         "under_review")
        self.assertTrue(a.exists() and b.exists())

    def test_partial_managed_sync_records_successful_import(self):
        self.file("folder/old.md")
        project = self.create(self.root / "folder")
        self.file("folder/a.md")
        self.file("folder/b.md")
        original = workspace._copy_file

        def fail_second(source, destination, **options):
            if source.name == "b.md":
                raise OSError("sync copy failed")
            return original(source, destination, **options)

        with patch.object(workspace, "_copy_file", side_effect=fail_second):
            with self.assertRaisesRegex(OSError, "sync copy failed"):
                kilin.sync_project_sources(
                    project, decisions={"sources/folder/a.md": "import",
                              "sources/folder/b.md": "import"},
                    on_organization=self.outcomes.append,
                )
        self.assertEqual(self.inspect(project).selected,
                         ("folder/a.md", "folder/old.md"))
        self.assertEqual(self.outcomes[-1].added_files[0].path, "folder/a.md")
        self.assertEqual(kilin.find_source_changes(project)["added"],
                         ["sources/folder/b.md"])

    def test_mirror_creation_and_partial_sync(self):
        a = self.file("original/a.md")
        self.file("original/old.md")
        project = kilin.prepare_project_workspace(
            a.parent, "reviewing", self.root / "mirrors",
            on_organization=self.outcomes.append,
        )
        self.edit(project, kilin.RoleEdit("a.md", "under_review"))
        (a.parent / "old.md").unlink()
        self.file("original/b.md")
        self.file("original/c.md")
        copy = shutil.copy2

        def fail_second(source, destination, **options):
            if source.name == "c.md":
                destination.write_bytes(b"partial copy")
                raise OSError("mirror copy failed")
            return copy(source, destination, **options)

        with patch("kilin.project.shutil.copy2", side_effect=fail_second):
            with self.assertRaisesRegex(OSError, "mirror copy failed"):
                kilin.synchronize_project_workspace(
                    a.parent, project.root,
                    on_organization=self.outcomes.append,
                )
        self.assertEqual(self.roles(project), {"a.md": "under_review",
                                               "b.md": "unassigned"})
        self.assertEqual(self.outcomes[-1].inspection.inactive_files[0].path,
                         "old.md")
        self.assertFalse((project.source / "c.md").exists())

    def test_a_profile_with_another_source_folder_is_rejected(self):
        project = self.create(self.file("a.md"))
        self.edit(project, kilin.RoleEdit("a.md", "under_review"))
        external = self.file("external/a.md").parent
        profile = project.root / "profile.ini"
        config = ConfigParser()
        config.read(profile, encoding="utf-8")
        config.set("project", "source", str(external))
        with profile.open("w", encoding="utf-8") as stream:
            config.write(stream)
        before = (project.root / SOURCE_MANIFEST_FILE).read_bytes()
        result = kilin.refresh_source_manifest(project)
        self.assertIsNotNone(result.error)
        self.assertIsNone(result.inspection)
        self.assertEqual(before,
                         (project.root / SOURCE_MANIFEST_FILE).read_bytes())
        with self.assertRaisesRegex(ValueError, "sources"):
            kilin.remove_workspace_sources(project, ["sources/a.md"])
        with self.assertRaisesRegex(ValueError, "sources"):
            kilin.sync_project_sources(project)
        with self.assertRaisesRegex(ValueError, "sources"):
            kilin.open_project(project.root)
        with self.assertRaises(TypeError):
            self.edit(project, rebind=True)
        self.assertEqual(before,
                         (project.root / SOURCE_MANIFEST_FILE).read_bytes())
        self.assertIsNone(selected_source_file(
            project.root, external, Path("a.md"), {Path("a.md")},
        ))

    def test_missing_corrupt_metadata_is_not_repaired_by_import(self):
        project = self.create()
        manifest = project.root / SOURCE_MANIFEST_FILE
        manifest.unlink()
        result = kilin.refresh_source_manifest(project)
        self.assertIn("initialize", result.error)
        self.assertFalse(manifest.exists())
        lock = project.root / ".source_manifest.json.lock"
        self.assertFalse(lock.exists())
        manifest.write_bytes(b"invalid json")
        a = self.file("a.md")
        kilin.add_project_sources(project.root, [a],
                                  on_organization=self.outcomes.append)
        self.assertIsNotNone(self.outcomes[-1].error)
        self.assertTrue((project.source / "a.md").is_file())
        self.assertEqual(manifest.read_bytes(), b"invalid json")

    def test_trace_failure_does_not_rollback_semantic_refresh(self):
        project = self.create()
        (project.source / "a.md").write_text("manual source\n")
        trace = Mock()
        trace.emit.side_effect = OSError("trace unavailable")
        result = kilin.refresh_source_manifest(project, trace=trace)
        self.assertTrue(result.changed)
        self.assertIsNone(result.error)
        self.assertIn("trace unavailable", result.trace_error)
        self.assertEqual(result.inspection, self.inspect(project))
        self.assertEqual(self.roles(project), {"a.md": "unassigned"})

    def test_observer_failure_does_not_rollback(self):
        project = self.create()
        observer = Mock(side_effect=RuntimeError("observer failed"))
        with self.assertRaisesRegex(RuntimeError, "observer failed"):
            kilin.add_project_sources(project.root, [self.file("a.md")],
                                      on_organization=observer)
        observer.assert_called_once()
        self.assertEqual(self.roles(project), {"a.md": "unassigned"})

    def test_without_an_observer_a_failed_refresh_is_a_warning(self):
        project = self.create()
        (project.root / SOURCE_MANIFEST_FILE).write_bytes(b"invalid json")
        # Avoid assertWarns inspecting lazy-loaded optional modules.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            kilin.add_project_sources(project.root, [self.file("a.md")])
        self.assertTrue(any(
            issubclass(item.category, RuntimeWarning)
            and "organization refresh" in str(item.message)
            for item in caught
        ), caught)
        self.assertTrue((project.source / "a.md").is_file())
        with self.assertRaisesRegex(TypeError, "callable"):
            kilin.add_project_sources(project.root, [self.file("b.md")],
                                      on_organization="print")
        self.assertFalse((project.source / "b.md").exists())

    def test_the_error_of_an_operation_stays_the_error(self):
        project = self.create()
        (project.root / SOURCE_MANIFEST_FILE).write_bytes(b"invalid json")
        for observer, note in (
            (None, "organization refresh: ValueError"),
            (Mock(side_effect=RuntimeError("observer")), "refresh failed"),
        ):
            with self.subTest(note=note), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with self.assertRaisesRegex(OSError, "disk full") as caught:
                    with source_manifest._reconcile_source_operation(
                        project, callback=observer,
                    ):
                        raise OSError("disk full")
                self.assertIn(note, "\n".join(caught.exception.__notes__))

    def test_a_change_during_the_refresh_is_left_for_the_next_one(self):
        project = self.create(self.file("a.md"))
        manifest = project.root / SOURCE_MANIFEST_FILE
        preview = source_manifest._preview

        def late_file():
            (project.source / "late.md").write_text("late\n")

        def other_writer():
            manifest.write_bytes(manifest.read_bytes() + b"\n")

        for change in (late_file, other_writer):
            (project.source / f"{change.__name__}.md").write_text("new\n")
            before = self.roles(project)

            def interrupted(*args, **options):
                result = preview(*args, **options)
                change()
                return result

            with self.subTest(change=change.__name__):
                with patch.object(source_manifest, "_preview", interrupted):
                    result = kilin.refresh_source_manifest(project)
                self.assertIn("refresh again", result.error)
                self.assertEqual(self.roles(project), before)
                self.assertTrue(
                    kilin.refresh_source_manifest(project).changed
                )
        self.assertEqual(set(self.roles(project)), {
            "a.md", "late.md", "late_file.md", "other_writer.md",
        })

    def test_relocation_and_untracked_version_directory(self):
        project = kilin.initialize_project(self.destination, "reviewing")
        archive = project.source / ".kilin_versions"
        archive.mkdir()
        (archive / "old.md").write_text("untracked version\n")
        (project.source / "a.md").write_text("content\n")
        kilin.refresh_source_manifest(project)
        self.edit(project, kilin.RoleEdit("a.md", "under_review"))
        relocated = self.root / "relocated"
        project.root.rename(relocated)
        project = kilin.open_project(relocated)
        self.assertEqual(self.inspect(project).selected, ("a.md",))
        self.assertEqual(self.roles(project), {"a.md": "under_review"})
        self.assertFalse(kilin.refresh_source_manifest(project).changed)

    def test_metadata_refresh_keeps_models_vectors_cards_and_history(self):
        project = self.create(self.file("a.md"), self.file("b.md"))
        session = _session(project.root)
        session.project = project
        session.chunks = [chunk("a", path="a.md"), chunk("b", path="b.md")]
        session.source_cards = sentinel.cards
        session.source_card_vectors = sentinel.card_vectors
        session._prepare_retrieval = Mock(side_effect=AssertionError("index"))
        session._prepare_source_cards = Mock(
            side_effect=AssertionError("card")
        )
        session._ask_router = Mock(side_effect=AssertionError("router"))
        index = project.indexes / "physical_index.json"
        index.write_bytes(b"existing vectors")
        previous = (session.chunks, session.indexes, session.turns,
                    session.chat_session, session.embedding_session)
        self.edit(project, kilin.RoleEdit("a.md", "under_review"),
                  kilin.RelationEdit("b.md", "a.md", "supplement_to"))
        result = session.refresh_source_metadata()
        self.assertEqual(result.inspection, self.inspect(project))
        self.assertEqual(result.inspection.pending_roles, ("b.md",))
        self.assertEqual(len(result.inspection.active_relations), 1)
        for actual, expected in zip(
            (session.chunks, session.indexes, session.turns,
             session.chat_session, session.embedding_session), previous,
        ):
            self.assertIs(actual, expected)
        self.assertIs(session.source_cards, sentinel.cards)
        self.assertIs(session.source_card_vectors, sentinel.card_vectors)
        self.assertEqual(index.read_bytes(), b"existing vectors")
        session._prepare_retrieval.assert_not_called()
        session._prepare_source_cards.assert_not_called()
        session._ask_router.assert_not_called()
        session.chat_session.assert_not_called()
        session.embedding_session.assert_not_called()


if __name__ == "__main__":
    unittest.main()
