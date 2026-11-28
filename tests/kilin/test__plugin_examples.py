"""Keep the complete user-plugin authoring examples executable offline."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples" / "plugins"


class TestPluginExamples(unittest.TestCase):
    """Exercise documented source packages, not synthetic substitutes."""

    def test_minimal_snippets_match_copyable_package(self):
        guide = (ROOT / "docs/PLUGIN_API.md").read_text(encoding="utf-8")
        code = re.search(r"```python\n(.*?)\n```", guide, re.S)[1]
        path = EXAMPLES / "tools/repeat_question/__init__.py"
        self.assertEqual(
            code.strip(), path.read_text(encoding="utf-8").strip()
        )
        raw = re.search(r"```json\n(.*?)\n```", guide, re.S)[1]
        path = EXAMPLES / "project_types/repetition.json"
        self.assertEqual(json.loads(raw), json.loads(path.read_bytes()))

    def test_example_packages_use_public_api_and_style(self):
        for path in sorted((EXAMPLES / "tools").rglob("*.py")):
            with self.subTest(path=path.relative_to(ROOT)):
                source = path.read_text(encoding="utf-8")
                self.assertTrue(all(len(line) <= 79
                                    for line in source.splitlines()))
                tree = ast.parse(source)
                self.assertTrue(ast.get_docstring(tree))
                for node in ast.walk(tree):
                    if isinstance(node, ast.ImportFrom):
                        if (node.module or "").startswith("kilin"):
                            self.assertEqual(node.module, "kilin.tools")
                    elif isinstance(node, ast.Import):
                        for alias in node.names:
                            self.assertFalse(alias.name.startswith("kilin"))

    def test_offline_lifecycle(self):
        with TemporaryDirectory() as name:
            result = subprocess.run(
                [sys.executable, "-B", str(EXAMPLES / "check_examples.py")],
                cwd=name, env=dict(os.environ, PYTHONPATH=str(ROOT)),
                capture_output=True, text=True, encoding="utf-8",
                timeout=240, check=False,
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Verified example plugin lifecycle", result.stdout)

    def test_schema_reference_example(self):
        from kilin import plugins

        text = (ROOT / "docs/PROJECT_TYPE_SCHEMA.md").read_text(
            encoding="utf-8"
        )
        raw = re.search(r"```json\n(.*?)\n```", text, re.S)[1]
        with TemporaryDirectory() as name:
            path = Path(name) / "text-inventory.json"
            path.write_text(raw, encoding="utf-8")
            result = plugins.validate_project_type(path, bind_tools=False)
            self.assertIsNone(result.error)
            bound = plugins.validate_project_type(path)
            self.assertTrue(bound.available, bound.error)
            self.assertEqual(bound.required_tools, ("project_inventory",))
