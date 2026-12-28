"""Verify the LLM-assisted tutorial assets and their offline contracts.

The reference packages are reviewed repository code. The integration checks
run them only in a disposable store with model and retrieval services that
fail on use. Notebook cells do not install plugins in the user's store.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import ast
import json
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tests._tutorial_support import TUTORIALS, run_tutorial, tutorial_root


DATA = TUTORIALS / "data" / "210_220_llm_plugins"
TYPES = DATA / "project_types"
BASE = TYPES / "tutorial-research-notes.json"
CSV_TYPE = TYPES / "tutorial-research-notes-csv.json"
TOOL = DATA / "tools" / "tutorial_csv_stats"
CHECKER = DATA / "check_drafts.py"
FIXTURE = DATA / "fixtures" / "measurements.csv"


class TestLLMPluginTutorials(unittest.TestCase):
    """Keep the tutorial authoring exercise reproducible and offline-first."""

    def test_reference_configuration(self) -> None:
        base = json.loads(BASE.read_text(encoding="utf-8"))
        extended = json.loads(CSV_TYPE.read_text(encoding="utf-8"))
        self.assertEqual(base["version"], "0.1.0")
        self.assertEqual(extended["version"], "0.1.0")
        self.assertEqual(base["schema_version"], 2)
        self.assertEqual(extended["schema_version"], 2)
        self.assertEqual(base["default_intent"], "evidence")
        organization = base["source_organization"]
        self.assertEqual(extended["source_organization"], organization)
        self.assertEqual(organization["roles"],
                         ["notes", "data", "supporting"])
        self.assertEqual(organization["default_role"], "notes")
        self.assertEqual(organization["relation_types"], {
            "attached_to": {"behavior": "dependency"},
            "related_to": {"behavior": "association"},
        })
        self.assertEqual(organization["automatic_rules"], [])
        self.assertFalse(base["conversation_memory"]["enabled"])
        # KíLín's own instructions ask for citations, if there is evidence.
        self.assertEqual(base["conditional_prompts"], {
            "evidence_available": True, "evidence_unavailable": True,
            "multiple_sources": True, "incomplete_coverage": True,
        })
        self.assertEqual(
            extended["conditional_prompts"], base["conditional_prompts"],
        )
        for text in (base["system_prompt"], *(
            intent["system_prompt"] for intent in base["intents"].values()
        )):
            self.assertNotRegex(text, r"(?i)\bcit(e|ation)")
        self.assertEqual(set(base["intents"]), {"evidence", "hypotheses"})
        self.assertEqual(set(extended["intents"]),
                         {"evidence", "hypotheses", "statistics"})
        for name, intent in base["intents"].items():
            self.assertEqual(extended["intents"][name], intent)
            self.assertNotIn("tool", intent)
            # A file attached to another one is searched together with it.
            self.assertEqual(intent["retrieval"], {
                "mode": "search", "related_evidence": ["attached_to"],
            })
        statistics = extended["intents"]["statistics"]
        self.assertEqual(statistics["tool"],
                         {"name": TOOL.name, "max_rows": 1000})
        self.assertEqual(statistics["retrieval"], {"mode": "none"})
        self.assertEqual(statistics["history"], {"policy": "none"})
        self.assertEqual(FIXTURE.read_text(encoding="utf-8"),
                         "value\n1\n2\n3\n")
        self.assertTrue((TOOL / "README.md").is_file())

    def test_pure_computation(self) -> None:
        # Import only the standalone numerical module, not the plugin.
        compute = runpy.run_path(str(TOOL / "_statistics.py"))["compute_csv"]
        result = compute(FIXTURE.read_bytes(), 3)
        self.assertEqual(result, {
            "count": 3, "mean": 2.0, "minimum": 1.0, "maximum": 3.0,
            "sample_std": 1.0,
        })
        singleton = compute(b"value\r\n-2.5e1\r\n", 1)
        self.assertEqual(singleton["mean"], -25.0)
        self.assertIsNone(singleton["sample_std"])
        result = compute(b'value\n" 1.5 "\n-1.5\n', 2)
        self.assertAlmostEqual(result["sample_std"], (4.5) ** 0.5)
        self.assertEqual(result["mean"], 0.0)
        extreme = compute(b"value\n1e100\n-1e100\n", 2)
        json.dumps(extreme, allow_nan=False)
        self.assertEqual(extreme["mean"], 0.0)
        for data, limit in (
            (b"value\n", 1), (b"value\n\n", 1), (b"other\n1\n", 1),
            (b"value\nNaN\n", 1), (b"value\ninf\n", 1),
            (b"value\n1e101\n", 1), (b"value\n1,2\n", 1),
            (b"value\n\xff\n", 1), (b'value\n"1\n', 1),
            (FIXTURE.read_bytes(), 2), (b"x" * (1024 * 1024 + 1), 1),
            (FIXTURE.read_bytes(), True), (FIXTURE.read_bytes(), 0),
            (FIXTURE.read_bytes(), 10001),
        ):
            with self.subTest(data=data[:30], limit=limit):
                with self.assertRaises(ValueError):
                    compute(data, limit)

    def test_source_style_and_public_imports(self) -> None:
        for path in (CHECKER, *sorted(TOOL.glob("*.py"))):
            with self.subTest(path=path):
                source = path.read_text(encoding="utf-8")
                self.assertTrue(all(len(line) <= 79
                                    for line in source.splitlines()))
                tree = ast.parse(source)
                for node in ast.walk(tree):
                    if isinstance(node, (ast.Module, ast.ClassDef,
                                         ast.FunctionDef)):
                        self.assertTrue(ast.get_docstring(node), node)
                    if path.parent != TOOL:
                        continue
                    if isinstance(node, ast.ImportFrom):
                        if (node.module or "").startswith("kilin"):
                            self.assertEqual(node.module, "kilin.tools")
                    elif isinstance(node, ast.Import):
                        for alias in node.names:
                            self.assertFalse(alias.name.startswith("kilin"))

    def test_notebooks_are_offline_first(self) -> None:
        for number in (210, 220):
            path = next(TUTORIALS.glob(f"{number}_*.ipynb"))
            notebook = json.loads(path.read_text(encoding="utf-8"))
            code = "\n".join("".join(cell["source"])
                             for cell in notebook["cells"]
                             if cell["cell_type"] == "code")
            with self.subTest(notebook=path.name):
                self.assertIn("RUN_REVIEWED_DRAFT = False", code)
                self.assertIn("USE_REFERENCE = True", code)
                self.assertIn("check_drafts.py", code)
                self.assertIn("mkdtemp(", code)
                self.assertNotIn("install_tool(", code)
                self.assertNotIn("install_project_type(", code)
                self.assertNotIn("ChatSession(", code)
                self.assertNotIn("RAGSession(", code)
                self.assertTrue(all(len(line) <= 79
                                    for line in code.splitlines()))

    def _check(self, *args: object) -> subprocess.CompletedProcess:
        """Run the actual checker from an independent current directory."""
        with TemporaryDirectory() as name:
            return subprocess.run(
                [sys.executable, "-B", str(CHECKER),
                 *(str(arg) for arg in args)],
                cwd=name, capture_output=True, text=True, encoding="utf-8",
                timeout=600, check=False,
            )

    def test_structure_rejects_invalid_drafts(self) -> None:
        with TemporaryDirectory() as name:
            root = Path(name)
            invalid = root / BASE.name
            raw = json.loads(BASE.read_text(encoding="utf-8"))
            raw["schema_version"] = 999
            invalid.write_text(json.dumps(raw), encoding="utf-8")
            result = self._check(invalid)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Project-type structure:", result.stderr)
            raw["schema_version"] = 2
            raw["source_organization"]["automatic_rules"] = [{
                "id": "unknown", "detector": "custom.detector",
                "relation": "attached_to", "mode": "apply",
            }]
            invalid.write_text(json.dumps(raw), encoding="utf-8")
            result = self._check(invalid)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("detector", result.stderr)
            incomplete = root / TOOL.name
            incomplete.mkdir()
            result = self._check(CSV_TYPE, "--tool", incomplete)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Tool structure:", result.stderr)

    def test_trust_is_required_before_execution(self) -> None:
        result = self._check(CSV_TYPE, "--tool", TOOL, "--verify")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--trusted", result.stderr)

    def _run(self, number: int) -> str:
        """Run a notebook with its last check and return what it prints."""
        with TemporaryDirectory() as directory:
            # The checker starts processes that import this copy of KíLín.
            root = tutorial_root(
                directory, "kilin", "examples/plugins",
                "tutorials/data/210_220_llm_plugins",
                "docs/PROJECT_TYPE_SCHEMA.md", "docs/PLUGIN_AUTHORING.md",
                "docs/PLUGIN_API.md",
            )
            run = run_tutorial(
                number, root, changes={"RUN_REVIEWED_DRAFT": "True"},
            )
            self.assertTrue(run.names["draft"].is_relative_to(
                root / "sandbox",
            ))
        self.assertIn("Tutorial draft verification: PASS", run.output)
        return run.output

    def test_project_type_tutorial(self) -> None:
        output = self._run(210)
        self.assertIn("schema_version 999 is unsupported", output)

    def test_tool_tutorial(self) -> None:
        output = self._run(220)
        self.assertIn("CSV execution, settings, rejection and repeat checks",
                      output)


if __name__ == "__main__":
    unittest.main()
