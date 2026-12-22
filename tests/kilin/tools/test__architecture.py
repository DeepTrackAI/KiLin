"""Guard package ownership and private shared-service boundaries.

Every registered executable tool must be independently packaged, with a
validated local configuration and no cross-tool implementation imports.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import ast
import json
from pathlib import Path
import unittest

from kilin.tools import registered_tools

_ROOT = Path(__file__).resolve().parents[3] / "kilin" / "tools"
_REGISTERED = frozenset(registered_tools())
# The functions whose model call writes text for the user. Calls that find
# something (notes, checks, selections) keep their own system prompt; see
# "Behavioral instructions for tools" in docs/tool_packages.md.
_COMPOSED = {
    ("batch_review", "run"),
    ("find_fact", "run"),
    ("generate_paper_summary", "_write_headline"),
    ("generate_paper_summary", "_write_section"),
    ("paper_overview", "run"),
    ("project_summary", "ask_writing"),
    ("show_source", "run"),
    ("writing_check", "_rewrite"),
}


def _callers(tree: ast.AST, method: str, inside: str = "") -> set[str]:
    """Name the innermost functions that call a method of any object.

    Parameters
    ----------
    tree: ast.AST
        Parsed module or node to search.
    method: str
        Attribute name of the call.
    inside: str, optional
        Enclosing function name. Defaults to ``""`` for a module.

    Returns
    -------
    set[str]
        Names of the enclosing functions.

    """

    found: set[str] = set()
    for node in ast.iter_child_nodes(tree):
        if (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == method):
            found.add(inside)
        named = isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        found |= _callers(node, method, node.name if named else inside)
    return found


class TestToolPackageArchitecture(unittest.TestCase):
    """Reject flat executable modules and cross-tool dependencies."""

    def test_each_registered_tool_has_local_resources(self) -> None:
        """Require the standard tool layout and documented JSON keys.

        """

        for name in sorted(_REGISTERED):
            with self.subTest(tool=name):
                folder = _ROOT / name
                self.assertTrue((folder / "__init__.py").is_file())
                self.assertTrue((folder / "tool.py").is_file())
                self.assertTrue((folder / "_configuration.py").is_file())
                self.assertFalse((_ROOT / f"{name}.py").exists())
                data = json.loads(
                    (folder / "defaults.json").read_text(encoding="utf-8")
                )
                readme = (folder / "README.md").read_text(encoding="utf-8")
                self.assertIn("SETTINGS", data)
                for section, values in data.items():
                    self.assertIn(f"`{section}`", readme)
                    self.assertIsInstance(values, dict)
                    for key in values:
                        self.assertIn(f"`{key}`", readme)

    def test_executable_tools_do_not_import_each_other(self) -> None:
        """Keep reusable algorithms in private shared modules.

        """

        for name in sorted(_REGISTERED):
            for file in (_ROOT / name).rglob("*.py"):
                with self.subTest(tool=name, module=file.name):
                    tree = ast.parse(file.read_text(encoding="utf-8"))
                    for node in ast.walk(tree):
                        imported = ""
                        if isinstance(node, ast.ImportFrom):
                            imported = node.module or ""
                        elif isinstance(node, ast.Import):
                            imported = " ".join(
                                alias.name for alias in node.names
                            )
                        for other in _REGISTERED - {name}:
                            prefix = f"kilin.tools.{other}"
                            self.assertNotIn(prefix, imported)

    def test_only_writing_calls_compose_behavioral_instructions(self) -> None:
        """Keep project text out of extraction, checks and selection.

        """

        composed = {
            (file.relative_to(_ROOT).parts[0], caller)
            for file in _ROOT.rglob("*.py")
            for caller in _callers(
                ast.parse(file.read_text(encoding="utf-8")), "instruct"
            )
        }
        self.assertEqual(composed, _COMPOSED)

    def test_private_shared_modules_do_not_import_tools(self) -> None:
        """Prevent circular dependencies from shared infrastructure.

        """

        for file in (_ROOT / "_shared").glob("*.py"):
            with self.subTest(module=file.name):
                tree = ast.parse(file.read_text(encoding="utf-8"))
                for node in ast.walk(tree):
                    if isinstance(node, ast.ImportFrom):
                        imported = node.module or ""
                        for name in _REGISTERED:
                            self.assertFalse(
                                imported.startswith(f"kilin.tools.{name}")
                            )


if __name__ == "__main__":
    unittest.main()
