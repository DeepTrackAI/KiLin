"""Exclude unsupported binaries without damaging existing workspaces.

Use real ownership and semantic manifests, source selection, synchronization,
and index preparation. Only model computation uses an offline substitute.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import errno
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from kilin import workspace
from kilin.project import configure_project, initialize_project, open_project
from kilin.repository import scan_repository, build_repository_manifest
from kilin.repository_reason_codes import (
    SELECTION_REASON_UNSUPPORTED_SOURCE_FORMAT,
)
from kilin.source_manifest import inspect_source_manifest
from kilin.sources import read_repository_files
from kilin.trace_logging import TraceConfig, TraceLogger
from kilin.system_testing.traces import read_recording
from tests.kilin._rag_support import _session
from tests.kilin.retrievals._support import FakeEmbeddings


class TestWorkspaceSourceFormats(unittest.TestCase):
    """Exercise the shared source-format gate at each lifecycle boundary."""

    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.destination = self.root / "workspace"
        self.inputs = self.root / "inputs"
        self.inputs.mkdir()
        self.text = self.inputs / "notes.odd"
        self.text.write_text("A useful observation about cells.\n",
                             encoding="utf-8")
        self.binary = self.inputs / "presentation.pptx"
        with ZipFile(self.binary, "w") as archive:
            archive.writestr("ppt/slides/slide1.xml", "<slide/>")

    def _project(self, *, binary: bool = False):
        """Create a project, optionally with a copy that cannot be read."""

        files = [self.text, self.binary] if binary else [self.text]
        if binary:
            # An import refuses such a file, so its check is switched off.
            with patch.object(workspace, "_unsupported_format_reason",
                              return_value=None):
                return workspace.prepare_sources_workspace(
                    files, "grounded_brainstorming", self.destination,
                )
        return workspace.prepare_sources_workspace(
            files, "grounded_brainstorming", self.destination,
        )

    def _selection(self, project):
        """Return the same final scan used for ordinary RAG indexing."""

        report = scan_repository(
            project.source, extensions=project.profile.extensions,
            max_file_bytes=project.profile.max_file_bytes,
        )
        return workspace.include_explicit_imports(project, report)

    def _assert_skipped(self, report, name):
        """Check the actual selection and the machine-readable reason."""

        row = next(item for item in report["entries"]
                   if item["path"] == name)
        self.assertEqual(row["status"], "skipped")
        self.assertEqual(row["reason_code"],
                         SELECTION_REASON_UNSUPPORTED_SOURCE_FORMAT)
        self.assertIn("no extraction adapter", row["reason"])
        self.assertNotIn(name, report["selected_files"])
        self.assertTrue(report["complete"])

    def test_mixed_preview_and_import_preflight(self) -> None:
        """A rejected explicit file cannot partially modify a project."""

        project = workspace.prepare_sources_workspace(
            [], "grounded_brainstorming", self.destination,
        )
        plan = workspace.preview_project_sources(
            project, [self.text, self.binary],
        )
        self.assertEqual(plan["sources"], [str(self.text)])
        self.assertEqual(plan["files"], [{
            "path": self.binary.name,
            "reason_code": SELECTION_REASON_UNSUPPORTED_SOURCE_FORMAT,
        }])
        with self.assertRaisesRegex(ValueError, "unsupported source format"):
            workspace.add_project_sources(
                project.root, [self.text, self.binary],
            )
        self.assertEqual(list(project.source.iterdir()), [])
        workspace.add_project_sources(project.root, plan["sources"])
        self.assertEqual(self._selection(project)["selected_files"],
                         [self.text.name])
        self.assertTrue(self.binary.is_file())

    def test_new_project_invalid_explicit_source_rolls_back(self) -> None:
        """Reject an unsupported direct source before publishing a project."""

        with self.assertRaisesRegex(ValueError, "unsupported source format"):
            workspace.prepare_sources_workspace(
                [self.text, self.binary], "literature", self.destination,
            )
        self.assertFalse((self.destination / "profile.ini").exists())
        self.assertTrue(self.binary.is_file())

    def test_configured_suffix_does_not_make_binary_readable(self) -> None:
        """Filter directory imports even if their suffix was enabled."""

        settings = {"extensions": [".odd", ".pptx"]}
        project = workspace.prepare_sources_workspace(
            [self.inputs], "literature", self.destination, settings=settings,
        )
        self.assertEqual(self._selection(project)["selected_files"],
                         [f"inputs/{self.text.name}"])
        self.assertFalse((project.source / "inputs" / self.binary.name)
                         .exists())
        with self.assertRaisesRegex(ValueError, "Unsupported source format"):
            workspace.add_project_sources(
                project.root, [self.inputs], selected_files={
                    str(self.inputs): [self.binary.name],
                },
            )

    def test_existing_binary_is_preserved_and_excluded(self) -> None:
        """Open a project with an unreadable copy without changing it."""

        project = self._project(binary=True)
        project = open_project(project.root)
        manifest = project.root / "sources.json"
        before = manifest.read_bytes()
        copy = project.source / self.binary.name
        copied = copy.read_bytes()
        report = self._selection(project)
        self._assert_skipped(report, self.binary.name)
        self.assertEqual(report["selected_files"], [self.text.name])
        self.assertEqual(report["selected_bytes"], self.text.stat().st_size)
        self.assertEqual([item.path.name for item in
                          read_repository_files(report)], [self.text.name])
        self.assertEqual(inspect_source_manifest(project).selected,
                         (self.text.name,))
        self.assertEqual(copy.read_bytes(), copied)
        self.assertEqual(manifest.read_bytes(), before)
        self.assertEqual(self.binary.read_bytes(), copied)

    def test_untracked_configured_binary_is_also_excluded(self) -> None:
        """Apply the final gate even without cumulative import ownership."""

        project = initialize_project(self.destination, "literature")
        project = configure_project(project.root, {"extensions": [".pptx"]})
        copy = project.source / self.binary.name
        copy.write_bytes(self.binary.read_bytes())
        report = self._selection(project)
        self._assert_skipped(report, copy.name)
        self.assertEqual(report["selected_files"], [])
        self.assertEqual(report["selected_bytes"], 0)
        self.assertTrue(copy.is_file())

    def test_sync_rejects_binary_replacement_without_losing_copy(self) -> None:
        """A changed original must not replace a readable snapshot."""

        project = self._project()
        copy = project.source / self.text.name
        before = copy.read_bytes()
        self.text.write_bytes(self.binary.read_bytes())
        path = f"sources/{self.text.name}"
        self.assertIn(path, workspace.find_source_changes(project)["changed"])
        for action in (None, "replace", "keep_both"):
            with self.subTest(action=action):
                decisions = None if action is None else {path: action}
                with self.assertRaisesRegex(ValueError,
                                            "unsupported source format"):
                    workspace.sync_project_sources(project,
                                                   decisions=decisions)
                self.assertEqual(copy.read_bytes(), before)
                self.assertEqual(workspace.list_source_versions(project), [])
        workspace.sync_project_sources(project, decisions={path: "keep"})
        self.assertEqual(copy.read_bytes(), before)

    def test_sync_discovers_only_readable_new_sources(self) -> None:
        """Do not offer unsupported new files for synchronization."""

        self.binary.unlink()
        project = workspace.prepare_sources_workspace(
            [self.inputs], "literature", self.destination,
            settings={"extensions": [".odd", ".pptx"]},
        )
        self.binary.write_bytes(b"PK\x00\xff")
        another = self.inputs / "more.odd"
        another.write_text("A new observation.", encoding="utf-8")
        added = f"sources/inputs/{another.name}"
        self.assertEqual(workspace.find_source_changes(project)["added"],
                         [added])
        workspace.sync_project_sources(project, decisions={added: "import"})
        self.assertEqual(len(self._selection(project)["selected_files"]), 2)

    def test_binary_version_is_preserved_but_not_indexed(self) -> None:
        """Retain the archived bytes when the original becomes readable."""

        project = self._project(binary=True)
        before = self.binary.read_bytes()
        self.binary.write_text("A readable text replacement.",
                               encoding="utf-8")
        workspace.sync_project_sources(project, decisions={
            f"sources/{self.binary.name}": "keep_both",
        })
        versions = workspace.list_source_versions(project)
        self.assertEqual(len(versions), 1)
        report = self._selection(project)
        row = next(item for item in report["entries"]
                   if item["path"].startswith(".kilin_versions/"))
        self._assert_skipped(report, row["path"])
        self.assertIn(self.binary.name, report["selected_files"])
        self.assertEqual((project.source / row["path"]).read_bytes(), before)

    def test_bad_supported_format_remains_extraction_error(self) -> None:
        """Do not mislabel a malformed supported PDF as unsupported."""

        pdf = self.inputs / "broken.pdf"
        pdf.write_bytes(b"not a PDF")
        project = workspace.prepare_sources_workspace(
            [pdf], "literature", self.destination,
        )
        report = self._selection(project)
        self.assertEqual(report["selected_files"], [pdf.name])
        with self.assertRaises(ValueError):
            read_repository_files(report)

    def test_rebuild_reuse_and_trace_with_an_unreadable_copy(self) -> None:
        """Index only the remaining readable data with real RAG code."""

        project = self._project(binary=True)
        session = _session(project.root)
        session.project = project
        embedding = FakeEmbeddings()
        embedding.model_id = "test-embedding"
        embedding.model_source = "test-source"
        embedding._retrieval_model_identity = "test-identity"
        embedding.count_tokens = lambda text: max(1, len(text.split()))
        session.embedding_session = embedding
        logger = TraceLogger(
            TraceConfig(enabled=True, failure_policy="raise",
                        output_path=project.logs / "traces" / "project.json"),
            default_directory=project.logs / "traces",
            project_directory=project.root, scope="project",
        )
        self.addCleanup(logger.close)
        session.project_trace = logger
        chunks, _, status, _ = session._prepare_retrieval(embedding)
        self.assertEqual(status, "rebuilt")
        self.assertTrue(chunks)
        self.assertEqual({chunk.path.name for chunk in chunks},
                         {self.text.name})
        self.assertEqual(session.skipped_source_formats, (self.binary.name,))
        self.assertEqual(session._current_index_source_state,
                         build_repository_manifest(self._selection(project)))
        chunks2, _, status, _ = session._prepare_retrieval(embedding)
        self.assertEqual(status, "reused")
        self.assertEqual(chunks, chunks2)
        logger.close()
        scans = [event for event in read_recording(project.root).events
                 if event.event_type == "source.scan.completed"]
        self.assertEqual(len(scans), 2)
        for event in scans:
            self._assert_skipped(event.details, self.binary.name)
        self.assertTrue((project.source / self.binary.name).is_file())

    def test_damaged_scans_are_refused(self) -> None:
        """Do not index files of a list that is not complete."""

        project = self._project()
        scan = {"entries": [], "selected_files": [],
                "repository": str(project.source)}
        for report, message in (
            ({**scan, "entries": None}, "scan report"),
            ({**scan, "entries": ["a.md"]}, "scan entry"),
            ({**scan, "selected_files": "a.md"}, "scan selection"),
            ({**scan, "selected_files": ["missing.odd"]},
             "Unsafe or missing"),
        ):
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    workspace.include_explicit_imports(project, report)

    def test_a_large_version_is_kept_but_not_indexed(self) -> None:
        """The size limit of the project counts for old versions too."""

        project = self._project()
        self.text.write_text("Short.", encoding="utf-8")
        workspace.sync_project_sources(project, decisions={
            f"sources/{self.text.name}": "keep_both",
        })
        version = workspace.list_source_versions(project)[0]["version"]
        name = version.removeprefix("sources/")
        self.assertIn(name, self._selection(project)["selected_files"])
        project = configure_project(project.root, {"max_file_bytes": 10})
        report = self._selection(project)
        self.assertEqual(report["selected_files"], [self.text.name])
        self.assertTrue((project.root / version).is_file())

    def test_an_unreadable_file_stays_in_the_project(self) -> None:
        """Keep it for the index, which says so; a preview refuses it."""

        project = self._project()
        denied = PermissionError(errno.EACCES, "denied")
        limit = OSError(errno.EMFILE, "too many open files")
        for error, kept in ((denied, True), (limit, False)):
            with self.subTest(error=error), patch.object(
                workspace, "_unsupported_format_reason", side_effect=error,
            ):
                if kept:
                    self.assertEqual(
                        self._selection(project)["selected_files"],
                        [self.text.name],
                    )
                else:
                    with self.assertRaisesRegex(OSError, "too many"):
                        self._selection(project)
                with self.assertRaises(OSError):
                    workspace._filter_source_formats({
                        "repository": str(project.source), "entries": [],
                        "selected_files": [self.text.name],
                    })


if __name__ == "__main__":
    unittest.main()
