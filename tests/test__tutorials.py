"""Check that the tutorial notebooks remain runnable source examples.

Most tests inspect notebook JSON as data. Selected model-free exercises
also execute their actual code cells in temporary directories. Capture
notebook display text independently of the host console encoding. No test
loads models, downloads files or touches a real user's project.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
TUTORIALS = ROOT / "tutorials"
LINK_PATTERN = re.compile(r"\]\(([^)]+)\)")


def notebooks() -> list[Path]:
    """Return the current numbered tutorial notebooks in order.

    Returns
    -------
    list[pathlib.Path]
        Tutorial notebooks ordered by their numeric prefixes.

    """

    return sorted(
        TUTORIALS.glob("[0-9]*_*.ipynb"),
        key=lambda path: int(path.name.split("_", 1)[0]),
    )


class TestTutorials(unittest.TestCase):
    """Detect broken notebook structure and stale source references."""

    def test_numbered_series_and_guide(self) -> None:
        items = notebooks()
        self.assertEqual(
            [int(item.name.split("_", 1)[0]) for item in items],
            list(range(10, 240, 10)),
        )
        self.assertTrue((TUTORIALS / "README.md").is_file())
        for file in items:
            with self.subTest(file=file.name):
                document = json.loads(file.read_text(encoding="utf-8"))
                introduction = "".join(document["cells"][0]["source"])
                self.assertIn("[tutorial guide](./README.md)", introduction)

    def test_numbered_notebook_cell_ids_are_unique(self) -> None:
        """Require valid, unique IDs in all numbered notebook cells."""

        for file in notebooks():
            document = json.loads(file.read_text(encoding="utf-8"))
            identifiers = []
            for index, cell in enumerate(document["cells"]):
                with self.subTest(file=file.name, cell=index):
                    identifier = cell.get("id")
                    self.assertIsInstance(identifier, str)
                    self.assertRegex(identifier, r"^[A-Za-z0-9_-]{1,64}$")
                    identifiers.append(identifier)
            self.assertEqual(len(identifiers), len(set(identifiers)))

    def test_guide_and_notebook_navigation_match_series(self) -> None:
        """Keep tutorial titles, index links, and navigation synchronized."""

        items = notebooks()
        guide = (TUTORIALS / "README.md").read_text(
            encoding="utf-8"
        )
        for index, path in enumerate(items):
            with self.subTest(file=path.name):
                number = int(path.name.split("_", 1)[0])
                notebook = json.loads(path.read_text(encoding="utf-8"))
                first = "".join(notebook["cells"][0]["source"])
                last = "".join(notebook["cells"][-1]["source"])
                self.assertTrue(first.startswith(f"# Tutorial {number} "))
                self.assertIn(f"./{path.name}", guide)
                self.assertRegex(
                    guide,
                    rf"\[{number} · [^\]]+\]\(\./{re.escape(path.name)}\)",
                )
                if index:
                    self.assertIn(f"./{items[index - 1].name}", last)
                    previous = int(items[index - 1].name.split("_", 1)[0])
                    self.assertIn(f"**Previous:** [Tutorial {previous} ", last)
                else:
                    self.assertNotIn("**Previous:**", last)
                if index < len(items) - 1:
                    self.assertIn(f"./{items[index + 1].name}", last)
                    following = int(items[index + 1].name.split("_", 1)[0])
                    self.assertIn(f"**Next:** [Tutorial {following} ", last)
                else:
                    self.assertNotIn("**Next:**", last)

    def test_code_cells_compile_and_outputs_are_empty(self) -> None:
        for file in notebooks():
            document = json.loads(file.read_text(encoding="utf-8"))
            for index, cell in enumerate(document["cells"]):
                with self.subTest(file=file.name, cell=index):
                    if cell["cell_type"] != "code":
                        continue
                    code = "".join(cell["source"])
                    compile(code, f"{file.name}:cell{index}", "exec")
                    self.assertIsNone(cell.get("execution_count"))
                    self.assertFalse(cell.get("outputs"))

    def test_static_local_links_exist(self) -> None:
        for file in [*notebooks(), TUTORIALS / "README.md"]:
            if file.suffix == ".ipynb":
                document = json.loads(file.read_text(encoding="utf-8"))
                content = "\n".join(
                    "".join(cell["source"])
                    for cell in document["cells"]
                    if cell["cell_type"] == "markdown"
                )
            else:
                content = file.read_text(encoding="utf-8")
            for link in LINK_PATTERN.findall(content):
                if link.startswith(("http:", "https:", "#")):
                    continue
                target = link.split("#", 1)[0]
                if not target or target.startswith("../sandbox/"):
                    continue
                with self.subTest(file=file.name, link=link):
                    self.assertTrue((file.parent / target).exists())

    def test_ocr_tutorial_preserves_physical_page_provenance(self) -> None:
        """Use a bundled fixture and local recognition in tutorial 60."""

        notebook = json.loads((
            TUTORIALS / "60_source_structure.ipynb"
        ).read_text(encoding="utf-8"))
        cells = {cell["id"]: "".join(cell["source"])
                 for cell in notebook["cells"]}
        extraction = cells["ocr-page-extraction"]
        self.assertIn('pdf_ocr_mode="auto"', extraction)
        self.assertIn("pdf_file.pdf_pages", extraction)
        self.assertIn("chunk.pdf_extraction", cells["ocr-page-chunks"])
        fixture = (ROOT / "tests/kilin/sources/extensions/fixtures"
                   / "ocr_mixed.pdf")
        self.assertTrue(fixture.is_file())

    def test_source_card_tutorial_is_offline_and_provenance_based(
        self,
    ) -> None:
        """Keep card examples independent of downloaded inference models."""

        path = TUTORIALS / "140_source_cards.ipynb"
        document = json.loads(path.read_text(encoding="utf-8"))
        code = "\n".join(
            "".join(cell["source"])
            for cell in document["cells"]
            if cell["cell_type"] == "code"
        )
        for name in (
            "SourceDescriptor", "parse_card", "save_source_cards",
            "source_first_search", "chunk_ids",
        ):
            with self.subTest(name=name):
                self.assertIn(name, code)
        self.assertNotIn("SourceCardGenerator(", code)
        self.assertNotIn("download_model(", code)

    def test_llm_tutorial_explores_parameters_without_loading_by_default(
        self,
    ) -> None:
        """Execute settings exercises while rejecting real model creation."""

        import kilin

        notebook = json.loads((
            TUTORIALS / "30_llm_generation.ipynb"
        ).read_text(encoding="utf-8"))
        code = "\n".join(
            "".join(cell["source"])
            for cell in notebook["cells"]
            if cell["cell_type"] == "code"
        )
        for api in (
            "GenerationSettings", "parameter_schema", "describe_llm",
            "create_llm", "resolved_settings", "requested_settings",
            "configure_generation", "ChatSession",
        ):
            with self.subTest(api=api):
                self.assertIn(api, code)
        self.assertIn("RUN_REAL_MODEL = False", code)
        self.assertIn("ALLOW_DOWNLOAD = False", code)
        self.assertNotIn("download_model(", code)

        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            namespace = {"root": Path(directory), "Path": Path}
            with (
                patch.object(kilin, "create_llm", side_effect=AssertionError(
                    "The tutorial must not load a real model by default."
                )),
                patch.object(kilin, "ChatSession", side_effect=AssertionError(
                    "Model-free exercises must not construct a conversation."
                )),
            ):
                for cell in notebook["cells"]:
                    if (cell["cell_type"] != "code" or cell["id"] in {
                        "llm-root", "llm-import-path", "llm-environment",
                    }):
                        continue
                    exec(compile("".join(cell["source"]), cell["id"],
                                 "exec"), namespace)
            self.assertEqual(namespace["defaults"].temperature, 0.0)
            self.assertEqual(namespace["configured"].max_new_tokens, 128)
            self.assertIsNone(namespace["automatic"].max_new_tokens)
            self.assertIsNone(namespace["llm"])

    def test_source_organization_tutorial_runs_without_models(self) -> None:
        """Execute the actual source-organization exercise in isolation."""

        import kilin

        notebook = json.loads((
            TUTORIALS / "170_project_types.ipynb"
        ).read_text(encoding="utf-8"))
        cells = [cell for cell in notebook["cells"]
                 if cell["id"].startswith("organization-")
                 and cell["cell_type"] == "code"]
        self.assertEqual([cell["id"] for cell in cells], [
            "organization-create", "organization-preview",
            "organization-view", "organization-refresh",
        ])
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            namespace = {"root": Path(directory), "kilin": kilin,
                         "Path": Path, "json": json}
            for cell in cells:
                with self.subTest(cell=cell["id"]):
                    exec(compile("".join(cell["source"]), cell["id"],
                                 "exec"), namespace)
            project = namespace["review"]
            inspection = kilin.inspect_source_manifest(project)
            self.assertFalse(inspection.pending_roles)
            self.assertEqual(inspection.snapshot.manifest.revision, 2)
            self.assertEqual(len(inspection.active_relations), 3)
            manifest = inspection.snapshot.manifest
            self.assertEqual(len(manifest.suppressed_automatic), 1)
            for name, content in namespace["texts"].items():
                with self.subTest(source=name):
                    self.assertEqual(
                        (project.source / name).read_bytes(),
                        content.encode("utf-8"),
                    )
                    self.assertEqual(
                        (namespace["originals"] / name).read_bytes(),
                        content.encode("utf-8"),
                    )

    def test_project_type_tutorial_uses_isolated_router_calls(self) -> None:
        """Run the real routing exercise against its model-free stand-in."""

        from kilin.project_type import project_type

        notebook = json.loads((
            TUTORIALS / "170_project_types.ipynb"
        ).read_text(encoding="utf-8"))
        cells = {cell["id"]: cell for cell in notebook["cells"]}
        namespace = {"project_type_literature": project_type("literature")}
        with redirect_stdout(StringIO()):
            for identifier in (
                "t150-routing-2", "t150-routing-4", "t150-routing-6",
            ):
                exec(compile("".join(cells[identifier]["source"]),
                             identifier, "exec"), namespace)
            decision = namespace["decision"]
            self.assertEqual(decision.intent, "document_reading")
            self.assertTrue(decision.standalone)
            router = namespace["router"]
            self.assertFalse(router.thinking)
            self.assertEqual(router.temperature, 0.0)
            self.assertIsNone(router.max_new_tokens)
            with patch.object(router, "generate", side_effect=AssertionError(
                "A shortcut must bypass the router's model call."
            )):
                cell = cells["t150-routing-10"]
                exec(compile("".join(cell["source"]), cell["id"],
                             "exec"), namespace)
            self.assertTrue(namespace["decision"].shortcut)

    def test_capstone_bundled_corpus_and_model_gate(self) -> None:
        """Keep the capstone offline-first and its data complete."""

        path = TUTORIALS / "200_end_to_end_research_assistant.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        code = "\n".join(
            "".join(cell["source"])
            for cell in notebook["cells"]
            if cell["cell_type"] == "code"
        )
        for name in (
            "prepare_project_workspace", "read_repository_files",
            "chunk_source_units", "build_lexical_index", "lexical_search",
            "source_coverage", "sha256", "TraceConfig",
        ):
            with self.subTest(api=name):
                self.assertIn(name, code)
        self.assertIn("RUN_REAL_MODEL = False", code)
        self.assertIn("allow_download", code)
        self.assertNotIn("download_model(", code)

        source_dir = TUTORIALS / "data" / "200_research_pilot"
        expected = {
            "study_plan.md", "automated_tracking.md",
            "manual_tracking.md", "interpretation.md",
        }
        self.assertEqual(
            {path.name for path in source_dir.iterdir()}, expected
        )
        for file in sorted(source_dir.glob("*.md")):
            with self.subTest(source=file.name):
                self.assertIn(
                    "Fictional teaching dataset",
                    file.read_text(encoding="utf-8"),
                )

    def test_optional_article_corpus_paths(self) -> None:
        for number in (160, 190):
            file = next(TUTORIALS.glob(f"{number}_*.ipynb"))
            document = json.loads(file.read_text(encoding="utf-8"))
            code = "\n".join(
                "".join(cell["source"])
                for cell in document["cells"]
                if cell["cell_type"] == "code"
            )
            with self.subTest(file=file.name):
                self.assertIn('root / "_si_article_"', code)
                self.assertIn(
                    'root / "tests" / "fixtures" / "pdfs"', code
                )
                self.assertNotIn('root / "example_repos"', code)

    def test_conversation_memory_tutorial_uses_real_local_contracts(
        self,
    ) -> None:
        """Keep the memory tutorial complete without model downloads."""

        notebook = json.loads((
            TUTORIALS / "180_conversation_memory.ipynb"
        ).read_text(encoding="utf-8"))
        code = "\n".join(
            "".join(cell["source"])
            for cell in notebook["cells"]
            if cell["cell_type"] == "code"
        )
        for api in (
            "ConversationStore", "ConversationTurn", "TraceLogger",
            "FeedbackStore", "synchronize_memory", "search_memory",
            "render_memory_hits", "recall_topic", "model_identity",
            'reaction="disliked"', "excluded=True", "excluded=False",
        ):
            with self.subTest(api=api):
                self.assertIn(api, code)
        self.assertNotIn("download_model(", code)
        self.assertNotIn("ChatSession(", code)
        self.assertNotIn("RAGSession(", code)
        self.assertTrue((TUTORIALS / "190_tool_execution_flow.svg").is_file())
        self.assertFalse(
            (TUTORIALS / "170_tool_execution_flow.svg").exists()
        )
        self.assertFalse(
            (TUTORIALS / "data" / "180_research_pilot").exists()
        )
        self.assertFalse(
            (TUTORIALS / "180_tool_execution_flow.svg").exists()
        )
        self.assertFalse(
            (TUTORIALS / "data" / "190_research_pilot").exists()
        )

    def test_conversation_memory_tutorial_runs_without_models(self) -> None:
        """Exercise saved conversations, feedback, recall and branching."""

        from kilin.conversation_format import validate_conversation_payload

        notebook = json.loads((
            TUTORIALS / "180_conversation_memory.ipynb"
        ).read_text(encoding="utf-8"))
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            namespace = {"root": Path(directory), "Path": Path,
                         "__name__": __name__}
            # Skip only the checkout and environment preparation cells.
            for cell in notebook["cells"]:
                if (cell["cell_type"] != "code"
                        or cell["id"] in {"memory-02", "memory-03"}):
                    continue
                exec(compile("".join(cell["source"]), cell["id"],
                             "exec"), namespace)
                if cell["id"] == "memory-08":
                    original = namespace["path"].read_bytes()

            # Feedback and branch archival must not rewrite saved messages.
            path = namespace["path"]
            self.assertEqual(path.read_bytes(), original)
            state = validate_conversation_payload(json.loads(original))
            self.assertIsInstance(state["system_prompt"], str)
            self.assertEqual(len(state["turns"]), 2)
            self.assertEqual(
                [turn["conversation_turn_uuid"] for turn in state["turns"]],
                [turn.conversation_turn_uuid for turn in namespace["turns"]],
            )
            self.assertEqual([turn["evidence"] for turn in state["turns"]],
                             [[], []])
            self.assertEqual(len(namespace["index"].records), 3)
            # Only ordinary semantic retrieval should embed a query.
            self.assertEqual(namespace["embedding"].queries, [
                "How could we use optical tweezers?",
            ])
            self.assertTrue(all(
                len(record.origins) == 1
                for record in namespace["index"].records
            ))

    def test_conversation_memory_tutorial_resolves_workspace(self) -> None:
        """Save checkpoints through an aliased workspace parent."""

        notebook = json.loads((
            TUTORIALS / "180_conversation_memory.ipynb"
        ).read_text(encoding="utf-8"))
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            parent = Path(directory).resolve()
            target = parent / "target"
            target.mkdir()
            alias = parent / "alias"
            try:
                alias.symlink_to(target, target_is_directory=True)
            except (OSError, NotImplementedError) as error:
                self.skipTest(f"Directory symlinks unavailable: {error}")

            # Reproduce distinct path spellings, as with /var and
            # /private/var on macOS, using the actual notebook cells.
            namespace = {"root": alias, "Path": Path, "__name__": __name__}
            for cell in notebook["cells"]:
                if cell["id"] in {"memory-07", "memory-08"}:
                    exec(compile("".join(cell["source"]), cell["id"],
                                 "exec"), namespace)

            workspace = namespace["workspace"]
            path = namespace["path"]
            self.assertEqual(workspace, namespace["store"].project_directory)
            self.assertEqual(workspace.parent, target / "sandbox")
            self.assertTrue(path.is_file())
            self.assertEqual(path.relative_to(workspace).parent,
                             Path("logs/traces"))

    def test_custom_tool_tutorial_runs_without_models(self) -> None:
        """Exercise a managed workspace and real scoped report services."""

        import kilin

        notebook = json.loads((
            TUTORIALS / "190_create_custom_tool.ipynb"
        ).read_text(encoding="utf-8"))
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            root = Path(directory)
            # Force the bundled PDF fallback without accessing the article
            # corpus. Copy the trusted custom-tool package into the fixture.
            fixture = Path("tests/fixtures/pdfs/patil25deep.pdf")
            paper = root / fixture
            paper.parent.mkdir(parents=True)
            shutil.copyfile(ROOT / fixture, paper)
            original = paper.read_bytes()
            example = Path("examples/plugins/tools/word_count")
            shutil.copytree(ROOT / example, root / example)
            namespace = {"root": root, "Path": Path, "__name__": __name__}
            # Skip environment setup and the display-only IPython cell.
            # Guard the default-off real-model exercise against model loading.
            with (
                patch.object(kilin, "ChatSession", side_effect=AssertionError(
                    "The tutorial must not create a real chat by default."
                )),
                patch.object(kilin, "create_llm", side_effect=AssertionError(
                    "The tutorial must not load a real model by default."
                )),
            ):
                for cell in notebook["cells"]:
                    if (cell["cell_type"] != "code" or cell["id"] in {
                        "cell-02", "cell-03", "cell-04", "t160-31-10",
                    }):
                        continue
                    exec(compile("".join(cell["source"]), cell["id"],
                                 "exec"), namespace)

            project = namespace["project"]
            result = namespace["result"]
            self.assertTrue(result.summary["valid"])
            self.assertEqual(result.summary["template"], "lab_summary")
            saved = project.root / result.summary["saved"]
            self.assertEqual(saved.parent, project.root / "outputs")
            self.assertTrue(saved.is_file())
            self.assertEqual(paper.read_bytes(), original)
            copied = project.source / paper.name
            self.assertEqual(copied.read_bytes(), original)
            briefing = namespace["templates"] / "research_briefing.md"
            self.assertEqual(briefing.read_bytes(),
                             namespace["briefing_file"].read_bytes())
            self.assertEqual(
                namespace["word_count_result"].summary["count"],
                len(saved.read_text(encoding="utf-8").split()),
            )

            # The stand-in host resolves real views without a retrieval
            # index. Empty restrictions and stale identities fail closed.
            bind = namespace["bind_sources"]
            policy = kilin.SourcePolicy()
            member = Path(paper.name)
            services = bind(policy, kilin.SourceScope(
                "restricted", (member,),
            ))
            self.assertEqual(services.view.targets, (member,))
            self.assertTrue(services.chunks)
            self.assertEqual(services.read_bytes(member), original)
            empty = bind(policy, kilin.SourceScope("restricted"))
            self.assertEqual(empty.chunks, ())
            self.assertEqual(empty.files, ())
            with self.assertRaises(kilin.SourceViewConflict):
                empty.read_bytes(member)
            with self.assertRaises(RuntimeError):
                services.rank("a question")
            copied.write_bytes(original + b"\n")
            with self.assertRaises(kilin.SourceViewConflict):
                services.validate()
            with self.assertRaises(kilin.SourceViewConflict):
                services.read_bytes(member)
            self.assertEqual(paper.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()


class TestGenerationSweepTutorial(unittest.TestCase):
    def test_planning_and_assessment_do_not_load_or_write_by_default(self):
        notebook = json.loads((
            TUTORIALS / "230_evaluate_llm_generation.ipynb"
        ).read_text(encoding="utf-8"))
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            namespace = {"root": Path(directory), "Path": Path}
            with (
                patch("kilin.system_testing.sweep.create_llm",
                      side_effect=AssertionError("Unexpected model load")),
                patch.object(Path, "cwd", return_value=Path(directory)),
            ):
                for cell in notebook["cells"]:
                    if (cell["cell_type"] != "code" or cell["id"] in {
                        "llm-root", "llm-import-path", "llm-environment",
                    }):
                        continue
                    exec(compile("".join(cell["source"]), cell["id"],
                                 "exec"), namespace)
            self.assertEqual(namespace["planned"], 8)
            self.assertFalse(namespace["RUN_SWEEP"])
            self.assertFalse(namespace["ALLOW_DOWNLOAD"])
            self.assertEqual(namespace["OUTPUT"].name,
                             "generation-sweep-230")
            self.assertFalse(namespace["OUTPUT"].exists())
