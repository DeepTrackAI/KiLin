"""Prepare, reuse and rebuild the indexes of a session.

Embeddings are deterministic, and scans and saved files are made for each
test, so no model is needed. Reuse with real index files is tested in
``test_rag__index_provenance.py``.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from kilin import rag
from kilin.chunking import Chunk
from kilin.retrievals.code_graph import CodeGraph
from kilin.sources._text_cache import _TEXT_CACHE
from kilin.sources.extensions.sources_pdf import PDF_TEXT_EXTRACTOR
from kilin.workspace import (
    list_source_versions, prepare_sources_workspace, sync_project_sources,
)
from tests.kilin._rag_support import _session, _source_project
from tests.kilin.retrievals._support import FakeEmbeddings, chunk


class TestRAGSourcePreparation(unittest.TestCase):
    """Check extracted-text caching and incremental source chunk reuse."""

    def setUp(self) -> None:
        """Create isolated state and arrange test-specific fixtures."""
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.session = _session(self.root)
        self.session.project = _source_project(self.root)
        self.session.project.source.mkdir()
        self.session.project.indexes.mkdir()
        self.first = self.session.project.source / "a.py"
        self.second = self.session.project.source / "b.py"
        self.first.write_text("def foo():\n    return 1\n", encoding="utf-8")
        self.second.write_text("def bar():\n    return 2\n", encoding="utf-8")
        self.embedding = SimpleNamespace(
            count_tokens=lambda text: len(text.split())
        )

    def _report(self, names: list[str] | None = None) -> dict:
        """Make a selected-file scan report for the temporary repository."""
        return {
            "repository": str(self.session.project.source),
            "complete": True,
            "selected_files": ["a.py", "b.py"] if names is None else names,
            "entries": [],
        }

    def test_preserved_versions_are_separately_indexed(self) -> None:
        """Retained and current copies yield distinct indexed evidence."""

        original = self.root / "external"
        original.mkdir()
        file = original / "analysis.py"
        file.write_text(
            "def evaluate():\n    return 10\n", encoding="utf-8"
        )
        project = prepare_sources_workspace(
            [original], "code", self.root / "managed"
        )
        file.write_text(
            "def evaluate():\n    return 20\n", encoding="utf-8"
        )
        sync_project_sources(project, decisions={
            "sources/external/analysis.py": "keep_both",
        })
        versions = list_source_versions(project)
        self.assertEqual(len(versions), 1)
        self.session.project = project
        embedding = FakeEmbeddings()
        embedding.model_id = "fake-embedding"
        embedding.model_source = "local-test-model"
        embedding.count_tokens = lambda text: len(text.split())
        with patch.object(
            rag, "embedding_model_identity", return_value="fake-id"
        ):
            chunks, indexes, status, _ = self.session._prepare_retrieval(
                embedding
            )
        self.assertEqual(status, "rebuilt")
        expected = {
            Path("external/analysis.py"),
            Path(versions[0]["version"]).relative_to("sources"),
        }
        self.assertEqual({item.path for item in chunks}, expected)
        self.assertEqual(
            {item.path for item in indexes.semantic.chunks}, expected
        )
        manifest = json.loads(
            (project.indexes / "index_source_state.json").read_text()
        )
        self.assertEqual(set(manifest["files"]), {
            item.as_posix() for item in expected
        })
        self.assertEqual(len(embedding.calls), 1)
        self.assertEqual(len(embedding.calls[0]), 2)
        self.assertEqual({
            item.path.as_posix(): item.text for item in chunks
        }["external/analysis.py"], "def evaluate():\n    return 20\n")
        self.assertIn(
            "return 10", next(
                item.text for item in chunks
                if item.path != Path("external/analysis.py")
            )
        )

        # The retained version is unchanged on the next refresh, so the
        # source identity and its embedding can be reused as-is.
        file.write_text(
            "def evaluate():\n    return 30\n", encoding="utf-8"
        )
        sync_project_sources(project, decisions={
            "sources/external/analysis.py": "replace",
        })
        with patch.object(
            rag, "embedding_model_identity", return_value="fake-id"
        ):
            updated, _, refreshed, delta = self.session._prepare_retrieval(
                embedding
            )
        self.assertEqual(refreshed, "rebuilt")
        self.assertEqual(
            {item.path for item in updated}, expected
        )
        self.assertEqual(delta["modified"], ["external/analysis.py"])
        self.assertEqual(len(embedding.calls[-1]), 1)

    def test_source_preparation_extracts_chunks_and_code_graph(self) -> None:
        """Build source chunks and code graphs from the repository."""
        chunks, code_graph = self.session._prepare_source(
            self.embedding, report=self._report()
        )
        self.assertEqual({value.path for value in chunks},
                         {Path("a.py"), Path("b.py")})
        self.assertTrue(code_graph.entities)
        cached = rag._read_text_cache(self.session.project.indexes)
        self.assertEqual(set(cached), {"a.py", "b.py"})
        self.assertIn("return 1", cached["a.py"]["text"])

    def test_html_text_does_not_create_code_graph_links(self) -> None:
        """Preserve code relations but exclude visible HTML examples."""

        page = self.session.project.source / "page.html"
        page.write_text(
            "<pre>&lt;button onclick=\"ghost()\"&gt;"
            "example&lt;/button&gt;</pre>",
            encoding="utf-8",
        )
        self.session.project = replace(
            self.session.project,
            profile=replace(
                self.session.project.profile, extensions=(".py", ".html")
            ),
        )
        with patch.object(rag, "project_type") as lookup:
            lookup.return_value.code_graph = "auto"
            chunks, code_graph = self.session._prepare_source(
                self.embedding, report=self._report(["a.py", "page.html"])
            )
        self.assertEqual({c.path for c in chunks}, {
            Path("a.py"), Path("page.html")
        })
        self.assertIn("a.foo", {e.name for e in code_graph.entities})
        self.assertFalse(any(
            relation.target.endswith("ghost")
            for relation in code_graph.relations
        ))

    def test_html_without_visible_text_has_no_graph(self) -> None:
        """An HTML page of scripts alone must not prevent indexing."""

        page = self.session.project.source / "page.html"
        page.write_text(
            '<html><head><script src="app.js"></script></head></html>',
            encoding="utf-8",
        )
        self.session.project = replace(
            self.session.project,
            profile=replace(
                self.session.project.profile, extensions=(".html",)
            ),
        )
        with patch.object(rag, "project_type") as lookup:
            lookup.return_value.code_graph = "auto"
            chunks, code_graph = self.session._prepare_source(
                self.embedding, report=self._report(["page.html"])
            )
        self.assertEqual(chunks, [])
        self.assertEqual(code_graph, CodeGraph((), ()))

    def test_html_cache_representation_does_not_invalidate_python(
        self,
    ) -> None:
        """Switching HTML modes rereads HTML but reuses Python text."""

        page = self.session.project.source / "page.html"
        page.write_text("<h1>Notes</h1>", encoding="utf-8")
        self.session.project = replace(
            self.session.project,
            profile=replace(
                self.session.project.profile, extensions=(".py", ".html")
            ),
        )
        report = self._report(["a.py", "page.html"])
        self.session._prepare_source(self.embedding, report=report)
        with patch.object(
            rag, "read_repository_files", wraps=rag.read_repository_files
        ) as reader:
            self.session._prepare_source(self.embedding, report=report)
            reader.assert_not_called()
        with patch.object(rag, "project_type") as lookup:
            lookup.return_value.code_graph = "auto"
            with patch.object(
                rag, "read_repository_files", wraps=rag.read_repository_files
            ) as reader:
                self.session._prepare_source(self.embedding, report=report)
                self.assertEqual(
                    reader.call_args.args[0]["selected_files"],
                    ["page.html"],
                )

    def test_unchanged_text_cache_skips_source_reader(self) -> None:
        """Reuse unchanged text without rereading the original source."""
        self.session._prepare_source(self.embedding, report=self._report())
        with patch.object(
            rag, "read_repository_files",
            side_effect=AssertionError("Reader should not be called"),
        ):
            chunks, _ = self.session._prepare_source(
                self.embedding, report=self._report()
            )
        self.assertTrue(chunks)

    def test_changed_source_reuses_other_file_chunks(self) -> None:
        """Reprocess modified sources while preserving unaffected chunks."""
        chunks, _ = self.session._prepare_source(
            self.embedding, report=self._report()
        )
        saved = {Path("a.py"): [
            value for value in chunks if value.path == Path("a.py")
        ]}
        self.second.write_text(
            "def bar():\n    return 999\n", encoding="utf-8"
        )
        with patch.object(
            rag, "read_repository_files", wraps=rag.read_repository_files
        ) as reader, patch.object(
            rag, "chunk_source_units", wraps=rag.chunk_source_units
        ) as chunker:
            updated, _ = self.session._prepare_source(
                self.embedding, report=self._report(),
                cached_chunks=saved,
            )
        self.assertEqual(
            reader.call_args.args[0]["selected_files"], ["b.py"]
        )
        self.assertTrue(all(
            unit.path == Path("b.py")
            for unit in chunker.call_args.args[0]
        ))
        self.assertEqual(
            [value for value in updated if value.path == Path("a.py")],
            saved[Path("a.py")],
        )
        self.assertTrue(any("999" in value.text for value in updated))

    def test_removed_sources_are_pruned_from_text_cache(self) -> None:
        """Remove cached text for files no longer in the repository."""
        self.session._prepare_source(self.embedding, report=self._report())
        chunks, _ = self.session._prepare_source(
            self.embedding, report=self._report(["b.py"])
        )
        self.assertEqual({value.path for value in chunks}, {Path("b.py")})
        self.assertEqual(set(rag._read_text_cache(
            self.session.project.indexes
        )), {"b.py"})

    def test_empty_source_returns_empty_graph_and_chunks(self) -> None:
        """Handle empty source files without generating false entities."""
        chunks, code_graph = self.session._prepare_source(
            self.embedding, report=self._report([])
        )
        self.assertEqual(chunks, [])
        self.assertEqual(code_graph, CodeGraph((), ()))

    def test_disabled_code_graph_skips_graph_extraction(self) -> None:
        """Skip code-graph work when the profile disables that feature."""
        with patch.object(rag, "project_type") as project:
            project.return_value.code_graph = False
            with patch.object(rag, "build_code_graph") as build:
                chunks, graph_result = self.session._prepare_source(
                    self.embedding, report=self._report()
                )
        self.assertTrue(chunks)
        self.assertEqual(graph_result, CodeGraph((), ()))
        build.assert_not_called()

    def test_missing_source_fails_instead_of_using_stale_text(self) -> None:
        """Fail on missing files instead of relying on cached source text."""
        with self.assertRaises(OSError):
            self.session._prepare_source(
                self.embedding, report=self._report(["missing.py"])
            )

    def test_source_preparation_scans_when_no_report_is_supplied(self) -> None:
        """Scan the repository when no source report was provided."""
        with patch.object(
            rag, "scan_repository", return_value=self._report()
        ) as scan:
            chunks, _ = self.session._prepare_source(self.embedding)
        self.assertTrue(chunks)
        self.assertEqual(scan.call_args.args[0],
                         self.session.project.source)


class TestRAGSourceInventory(unittest.TestCase):
    """Keep tool file inventories aligned with the source manifest."""

    def setUp(self) -> None:
        """Create isolated state and arrange test-specific fixtures."""
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.session = _session(Path(temporary.name))
        self.session.project.indexes.mkdir()

    def test_source_files_reads_manifest_sizes(self) -> None:
        """Read source inventory and file sizes from the saved manifest."""
        manifest = self.session.project.indexes / "index_source_state.json"
        manifest.write_text(json.dumps({
            "files": {
                "a.py": {"size_bytes": 123},
                "b.py": {"size_bytes": 0},
                "c.py": {},
            },
        }), encoding="utf-8")
        self.assertEqual(self.session._source_files(), {
            Path("a.py"): 123, Path("b.py"): 0, Path("c.py"): 0,
        })
        self.assertEqual(
            self.session._unsearchable_sources([Path("a.py")]),
            [Path("b.py"), Path("c.py")],
        )

    def test_source_files_ignores_obsolete_cache(self) -> None:
        """Prefer only the current cache and the latest in-memory state."""

        old_path = self.session.project.indexes / "source_manifest.json"
        old_path.write_text(json.dumps({
            "files": {"old.py": {"size_bytes": 10}},
        }), encoding="utf-8")
        self.assertEqual(self.session._source_files(), {})

        state_path = self.session.project.indexes / "index_source_state.json"
        state_path.write_text(json.dumps({
            "files": {"new.py": {"size_bytes": 20}},
        }), encoding="utf-8")
        self.assertEqual(self.session._source_files(), {Path("new.py"): 20})

        # An explicitly empty current inventory must not use stale disk data.
        self.session._current_index_source_state = {"files": {}}
        self.assertEqual(self.session._source_files(), {})

    def test_invalid_source_manifest_yields_empty_inventory(self) -> None:
        """Return an empty inventory for malformed manifests."""
        manifest = self.session.project.indexes / "index_source_state.json"
        self.assertEqual(self.session._source_files(), {})
        for value in ("bad JSON", "{}", '{"files": []}',
                      '{"files": {"a": {"size_bytes": "oops"}}}'):
            with self.subTest(value=value):
                manifest.write_text(value, encoding="utf-8")
                self.assertEqual(self.session._source_files(), {})


class TestRAGIndexMetadataRecovery(unittest.TestCase):
    """Check recovery from malformed manifest and metadata files."""

    def setUp(self) -> None:
        """Create isolated state and arrange test-specific fixtures."""
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name).resolve()
        self.session = _session(root)
        self.session.project = _source_project(root)
        self.session.project.indexes.mkdir()
        self.session.project.source.mkdir()
        self.embedding = FakeEmbeddings()
        self.embedding.model_id = "embedding"
        self.embedding.model_source = "resolved-source"
        self.manifest = (
            self.session.project.indexes / "index_source_state.json"
        )
        self.settings = self.session.project.indexes / "settings.json"
        self.report = {
            "repository": str(self.session.project.source),
            "complete": True,
            "selected_files": ["a.py"],
            "entries": [],
        }
        self.changes = {
            "matches": False, "added": ["a.py"], "modified": [],
            "removed": [],
        }

    @contextmanager
    def _index_patches(self):
        """Exercise real index writes with a controlled empty scan."""
        with patch.object(
            rag, "scan_repository", return_value=self.report
        ), patch.object(
            rag, "build_repository_manifest", return_value={
                "selected_files": ["a.py"], "files": {},
            }
        ), patch.object(
            rag, "compare_repository_manifests",
            return_value=dict(self.changes),
        ) as compare, patch.object(
            rag, "embedding_model_identity", return_value="model-hash"
        ), patch.object(
            self.session, "_prepare_source", return_value=(
                [chunk("id", "alpha beta", path="a.py")],
                CodeGraph((), ())
            )
        ) as prepare:
            yield SimpleNamespace(compare=compare, prepare=prepare)

    def test_invalid_manifest_json_triggers_clean_rebuild(self) -> None:
        """Rebuild indexes when the saved manifest is malformed."""
        self.manifest.write_text("invalid JSON", encoding="utf-8")
        with self._index_patches() as mocks:
            _, _, status, _ = self.session._prepare_retrieval(
                self.embedding
            )
        self.assertEqual(status, "rebuilt")
        self.assertIsNone(mocks.compare.call_args.args[0])
        self.assertIsInstance(
            json.loads(self.manifest.read_text(encoding="utf-8")), dict
        )

    def test_nonmapping_manifest_is_treated_as_missing(self) -> None:
        """Treat a non-object manifest as unavailable metadata."""
        self.manifest.write_text("[]", encoding="utf-8")
        with self._index_patches() as mocks:
            self.session._prepare_retrieval(self.embedding)
        self.assertIsNone(mocks.compare.call_args.args[0])

    def test_invalid_settings_json_triggers_clean_rebuild(self) -> None:
        """Rebuild indexes after invalid stored settings JSON."""
        self.settings.write_text("invalid JSON", encoding="utf-8")
        with self._index_patches():
            _, _, status, _ = self.session._prepare_retrieval(
                self.embedding
            )
        self.assertEqual(status, "rebuilt")
        self.assertIn("embedding_model_identity",
                      json.loads(self.settings.read_text(encoding="utf-8")))

    def test_nonmapping_settings_are_replaced(self) -> None:
        """Replace saved settings that are not object mappings."""
        self.settings.write_text("[]", encoding="utf-8")
        with self._index_patches():
            self.session._prepare_retrieval(self.embedding)
        self.assertIsInstance(
            json.loads(self.settings.read_text(encoding="utf-8")), dict
        )

    def test_invalid_saved_manifest_is_compared_against_none(self) -> None:
        """Ignore malformed prior manifests during change comparison."""
        self.manifest.write_text('{"files": {}}', encoding="utf-8")
        with self._index_patches() as mocks:
            mocks.compare.side_effect = [
                ValueError("bad manifest"), dict(self.changes)
            ]
            self.session._prepare_retrieval(self.embedding)
        self.assertEqual(mocks.compare.call_count, 2)
        self.assertIsNone(mocks.compare.call_args.args[0])

    def test_missing_model_source_is_rejected(self) -> None:
        """Reject incomplete model-source descriptions."""
        self.embedding.model_source = None
        with self._index_patches() as mocks:
            with self.assertRaisesRegex(ValueError, "source"):
                self.session._prepare_retrieval(self.embedding)
        mocks.prepare.assert_not_called()


class TestRAGSavedVectors(unittest.TestCase):
    """Reuse only valid vectors of files that are still selected."""

    def setUp(self) -> None:
        """Create isolated state and arrange test-specific fixtures."""
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.session = _session(self.root)
        self.session.project = _source_project(self.root)
        self.session.project.indexes.mkdir()
        self.session.project.source.mkdir()
        self.embedding = FakeEmbeddings()
        self.embedding.model_id = "embedding"
        self.embedding.model_source = "resolved-source"
        self.current = chunk("id", "alpha beta", path="a.py")
        metadata = {
            **self.session._index_metadata(),
            "embedding_model_source": "resolved-source",
            "embedding_model_identity": "model-hash",
        }
        (self.session.project.indexes / "settings.json").write_text(
            json.dumps(metadata), encoding="utf-8"
        )
        state_path = self.session.project.indexes / "index_source_state.json"
        state_path.write_text(
            json.dumps({"selected_files": ["a.py"], "files": {}}),
            encoding="utf-8",
        )

    @contextmanager
    def _prepared_index(self, stored: object):
        """Provide an unchanged configuration with modified source files."""
        report = {
            "repository": str(self.session.project.source),
            "complete": True,
            "selected_files": ["a.py"],
            "entries": [],
        }
        changes = {
            "matches": False, "added": [], "modified": [],
            "removed": ["obsolete.py"],
        }
        with patch.object(
            rag, "scan_repository", return_value=report
        ), patch.object(
            rag, "build_repository_manifest", return_value={
                "selected_files": ["a.py"], "files": {},
            }
        ), patch.object(
            rag, "compare_repository_manifests", return_value=changes
        ), patch.object(
            rag, "embedding_model_identity", return_value="model-hash"
        ), patch.object(
            rag, "load_indexes", return_value=stored
        ), patch.object(
            self.session, "_prepare_source", return_value=(
                [self.current], CodeGraph((), ())
            )
        ) as source:
            yield source

    def test_invalid_cached_vectors_force_reembedding(self) -> None:
        """Recompute embeddings when cached vectors are invalid."""
        bad = SimpleNamespace(
            embedding_model_identity="model-hash",
            semantic=SimpleNamespace(
                chunks=(self.current,),
                embeddings=((float("nan"), 1.0),),
            ),
        )
        with self._prepared_index(bad):
            chunks, _, status, _ = self.session._prepare_retrieval(
                self.embedding
            )
        self.assertEqual(status, "rebuilt")
        self.assertEqual(chunks, [self.current])
        self.assertEqual(self.embedding.calls, [["a.py\n\nalpha beta"]])

    def test_removed_file_vectors_are_not_reused(self) -> None:
        """Exclude vectors belonging to source files that were removed."""
        obsolete = chunk("old", "obsolete", path="obsolete.py")
        saved = SimpleNamespace(
            embedding_model_identity="model-hash",
            semantic=SimpleNamespace(
                chunks=(self.current, obsolete),
                embeddings=((1.0, 2.0), (3.0, 4.0)),
            ),
        )
        with self._prepared_index(saved) as source:
            chunks, indexes, status, _ = self.session._prepare_retrieval(
                self.embedding
            )
        self.assertEqual(status, "rebuilt")
        self.assertEqual(chunks, [self.current])
        self.assertEqual(self.embedding.calls, [])
        self.assertEqual(
            source.call_args.kwargs["cached_chunks"],
            {Path("a.py"): [self.current]},
        )
        self.assertEqual(indexes.semantic.embeddings, ((1.0, 2.0),))


class TestRAGIndexSettings(unittest.TestCase):
    """Record what decides whether a saved index can be reused."""

    def setUp(self) -> None:
        """Create a session without models."""
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.session = _session(self.root)

    def test_index_metadata_and_turn_parameters(self) -> None:
        """Expose index provenance and effective turn parameters."""
        session = _session()
        metadata = session._index_metadata()
        self.assertEqual(metadata["embedding_model"], "embedding-model")
        self.assertEqual(metadata["extensions"], [".py"])
        self.assertNotIn("pdf_text_extractor", metadata)
        self.assertNotIn("format_version", metadata)
        parameters = session._parameters(8)
        self.assertEqual(parameters["retrieval_count"], 8)
        self.assertEqual(parameters["chat_model"], "chat-model")
        session.chat_session.model_id = "switched-27b"
        self.assertEqual(
            session._parameters()["chat_model"], "switched-27b"
        )
        self.assertEqual(
            session.project.profile.chat_model("mlx"), "chat-model"
        )
        self.assertEqual(parameters["temperature"], 0.2)
        self.assertEqual(session._parameters()["retrieval_count"], 5)
        session.project.profile.extensions = (".pdf",)
        self.assertEqual(
            session._index_metadata()["pdf_text_extractor"],
            PDF_TEXT_EXTRACTOR,
        )
        with patch.object(rag, "project_type") as lookup:
            lookup.return_value.code_graph = False
            self.assertFalse(session._index_metadata()["code_graph"])

    def test_html_is_read_as_code_only_when_code_graph_is_true(self) -> None:
        """Record how HTML is read, so changing it indexes HTML again."""
        session = _session()
        self.assertNotIn("html_as_code", session._index_metadata())
        session.project.profile.extensions = (".html",)
        for setting, as_code in (
            (True, True),
            ("auto", False),
            (False, False),
        ):
            with self.subTest(code_graph=setting), patch.object(
                rag, "project_type"
            ) as lookup:
                lookup.return_value.code_graph = setting
                self.assertIs(session._reads_as_code(), as_code)
                self.assertIs(
                    session._index_metadata()["html_as_code"], as_code
                )

    def test_projects_reading_js_or_r_record_code_path_languages(
        self,
    ) -> None:
        """Only projects with JS or R passages re-index for their paths."""
        session = _session()
        for extensions, recorded in (
            ((".pdf", ".md"), False),
            ((".py", ".m"), False),
            ((".py", ".js"), True),
            ((".r",), True),
        ):
            with self.subTest(extensions=extensions):
                session.project.profile.extensions = extensions
                self.assertIs(
                    "code_path_languages" in session._index_metadata(),
                    recorded,
                )

    def test_code_graph_format_invalidates_only_graph_profiles(
        self,
    ) -> None:
        """Rebuild affected graph indexes without touching prose projects."""

        session = _session()
        for extensions, setting, recorded in (
            ((".pdf", ".md"), True, False),
            ((".json",), True, False),
            ((".py",), True, True),
            ((".m",), "auto", True),
            ((".ipynb",), True, True),
            ((".js",), True, True),
            ((".r",), True, True),
            ((".html",), True, True),
            ((".html",), "auto", False),
            ((".py", ".html"), "auto", True),
            ((".py", ".js"), False, False),
        ):
            with self.subTest(extensions=extensions, code_graph=setting):
                session.project.profile.extensions = extensions
                with patch.object(rag, "project_type") as lookup:
                    lookup.return_value.code_graph = setting
                    metadata = session._index_metadata()
                self.assertEqual(
                    "code_graph_format" in metadata, recorded
                )
                if recorded:
                    self.assertEqual(
                        metadata["code_graph_format"],
                        rag.CODE_GRAPH_FORMAT,
                    )
                    legacy = dict(metadata)
                    legacy.pop("code_graph_format")
                    self.assertNotEqual(legacy, metadata)
                    legacy["code_graph_format"] = (
                        "qualified-cross-language-v3"
                    )
                    self.assertNotEqual(legacy, metadata)
                if ".json" in extensions:
                    self.assertEqual(
                        metadata["json_source_units"],
                        rag.JSON_SOURCE_UNITS_FORMAT,
                    )

    def test_js_and_r_passages_are_searched_with_their_path(self) -> None:
        for kind, path in (("js_function", "web/app.js"),
                           ("r_function", "r/calc.R")):
            with self.subTest(kind=kind):
                chunk = Chunk(
                    identifier="c1", path=Path(path), text="body",
                    start_line=1, end_line=2, kind=kind, symbol="f",
                    section=None,
                )
                self.assertTrue(
                    rag._retrieval_text(chunk, {}).startswith(path)
                )

    def test_json_source_format_reindexes_only_json_profiles(self) -> None:
        """Distinguish legacy JSON chunks without changing other indexes."""

        session = _session()
        self.assertNotIn("json_source_units", session._index_metadata())
        session.project.profile.extensions = (".json",)
        metadata = session._index_metadata()
        self.assertEqual(
            metadata["json_source_units"], rag.JSON_SOURCE_UNITS_FORMAT
        )
        self.assertEqual(metadata["json_source_units"], "top-level-keys-v2")
        # Pre-fix indexes still have the earlier format version.
        prior = dict(metadata)
        prior["json_source_units"] = "top-level-keys-v1"
        self.assertNotEqual(prior, metadata)
        # Older indexes have the same configured options, but no version.
        legacy = dict(metadata)
        legacy.pop("json_source_units")
        self.assertNotEqual(legacy, metadata)
        # The version is stable for repeated reads of the same profile.
        self.assertEqual(session._index_metadata(), metadata)
        session.project.profile.extensions = (".py", ".md")
        self.assertNotIn("json_source_units", session._index_metadata())

    def test_source_text_cache_discards_invalid_entries(self) -> None:
        """Ignore malformed cached source text and retain valid records."""
        indexes = self.root / "indexes"
        self.assertEqual(rag._read_text_cache(indexes), {})
        rag._write_text_cache(indexes, {
            "good.py": {"sha256": "hash", "text": "source"},
        })
        self.assertEqual(rag._read_text_cache(indexes)["good.py"]["text"],
                         "source")
        cache = indexes / _TEXT_CACHE
        cache.write_text(json.dumps({
            "good": {"sha256": "hash", "text": "source"},
            "bad": {"sha256": 1, "text": "source"},
            "missing": {"sha256": "hash"},
            "null": None,
        }), encoding="utf-8")
        self.assertEqual(list(rag._read_text_cache(indexes)), ["good"])
        cache.write_text("not JSON", encoding="utf-8")
        self.assertEqual(rag._read_text_cache(indexes), {})
        cache.write_text("[]", encoding="utf-8")
        self.assertEqual(rag._read_text_cache(indexes), {})


if __name__ == "__main__":
    unittest.main()
