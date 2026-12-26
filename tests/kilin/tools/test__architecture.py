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
    ("find_fact", "_write"),
    ("generate_paper_summary", "_write_headline"),
    ("generate_paper_summary", "_write_section"),
    ("paper_overview", "run"),
    ("project_summary", "write"),
    ("show_source", "run"),
    ("writing_check", "_rewrite"),
}
# The calls that can limit the answering model's reply: those for a headline
# and for the numbers of references, and functions that pass on a limit.
_LIMITED = {
    ("_shared/report_headlines.py", "max_tokens"),
    ("generate_paper_summary/tool.py", "_config.REFERENCES_TOKENS"),
    ("project_summary/tool.py", "limit"),
    ("reference_check/tool.py", "tokens"),
    ("writing_check/tool.py", "tokens"),
}
# Modules whose results differ from one run to the next. A tool that uses one
# of them can give another answer to the same question with the same seed.
_UNREPEATABLE = frozenset((
    "asyncio", "concurrent", "datetime", "http", "huggingface_hub", "mlx",
    "mlx_lm", "multiprocessing", "numpy", "random", "requests", "secrets",
    "socket", "subprocess", "time", "torch", "transformers", "urllib", "uuid",
    "kilin.chat", "kilin.embeddings", "kilin.huggingface", "kilin.llm",
))
# The only places where the shipped tools use them, and why the answer still
# depends on the question, the sources, the settings and the seed alone.
_ALLOWED = {
    # The type of ``ToolContext.rng``.
    ("_contract.py", "random"),
    ("assistant_guide/tool.py", "random"),
    # The identity of a plan in the trace.
    ("_shared/planning.py", "uuid"),
    # Durations for the progress display, the trace and the tool summary.
    ("_shared/document_notes.py", "time"),
    ("batch_classify/tool.py", "time"),
    ("batch_review/tool.py", "time"),
    ("find_fact/tool.py", "time"),
    ("generate_paper_summary/tool.py", "time"),
    # The online lookup, only if the user agrees to it. Its answers can
    # change, which the README says.
    ("reference_check/_resolution.py", "urllib"),
}


def _calls(tree: ast.AST, module: str) -> set[str]:
    """Name what a module calls from another one, however it is imported.

    Parameters
    ----------
    tree: ast.AST
        Parsed module.
    module: str
        Imported module, such as ``"random"``.

    Returns
    -------
    set[str]
        Called names, such as ``{"Random", "choice"}``.

    """

    names: dict[str, str] = {}
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == module:
            names |= {a.asname or a.name: a.name for a in node.names}
        elif isinstance(node, ast.Import):
            modules |= {a.asname or a.name for a in node.names
                        if a.name == module}
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            called = node.func
            if isinstance(called, ast.Name) and called.id in names:
                found.add(names[called.id])
            elif (isinstance(called, ast.Attribute)
                    and isinstance(called.value, ast.Name)
                    and called.value.id in modules):
                found.add(called.attr)
    return found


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

    def test_only_short_replies_have_a_limit(self) -> None:
        """Leave the length of notes, checks and texts to the model."""

        limits = set()
        for file in _ROOT.rglob("*.py"):
            for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Call) and len(node.args) == 3 and (
                    getattr(node.func, "attr", getattr(node.func, "id", ""))
                    in ("ask_model", "write")
                ):
                    limits.add((file.relative_to(_ROOT).as_posix(),
                                ast.unparse(node.args[2])))
        self.assertEqual(
            {item for item in limits if item[1] != "None"}, _LIMITED
        )

    def test_nothing_random_comes_from_outside_the_turn(self) -> None:
        """Give the same answer to the same question with the same seed."""

        used = set()
        for file in _ROOT.rglob("*.py"):
            name = file.relative_to(_ROOT).as_posix()
            tree = ast.parse(file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                imported = (
                    [node.module or ""] if isinstance(node, ast.ImportFrom)
                    else [alias.name for alias in node.names]
                    if isinstance(node, ast.Import) else []
                )
                used |= {(name, module) for item in imported
                         for module in _UNREPEATABLE
                         if item == module or item.startswith(f"{module}.")}
            with self.subTest(module=name):
                # Not even the allowed ones make a generator of their own.
                self.assertEqual(_calls(tree, "random"), set())
                self.assertLessEqual(_calls(tree, "time"), {"perf_counter"})
        self.assertEqual(used, _ALLOWED)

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
