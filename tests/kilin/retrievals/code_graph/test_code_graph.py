"""Test structural code-graph construction and name resolution.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from kilin.retrievals.code_graph import code_graph as cg
from kilin.sources import extract_source_units
from tests.kilin.retrievals._support import (
    known_names,
    source_file,
    source_unit,
)


class TestCodeGraphNames(unittest.TestCase):
    """Check stable qualified naming and name resolution."""

    def test_module_name_uses_relative_path(self) -> None:
        """Convert paths without importing modules or collapsing init names.

        """
        self.assertEqual(cg._module_name(Path("pkg/helper.py")),
                         "pkg.helper")
        self.assertEqual(cg._module_name(Path("pkg/__init__.py")),
                         "pkg.__init__")

    def test_qualified_names_and_contexts(self) -> None:
        """Avoid adding an artificial name for context-only units.

        """
        parent = "pkg.code"
        cases = (
            ("method", "python_function", "pkg.code.method"),
            ("code.method", "python_method", "pkg.code.method"),
            ("code.method", "python_class", "pkg.code.method"),
            ("code", "python_class", "pkg.code.code"),
            ("context", "python_class_context", parent),
            ("context", "python_module_context", parent),
            ("method", "markdown_block", parent),
            (None, "python_function", parent),
            # A period in the name of an R function divides nothing.
            ("code.method", "r_function", "pkg.code.code.method"),
            ("code.method", "r_method", "pkg.code.method"),
        )
        for symbol, kind, expected in cases:
            with self.subTest(symbol=symbol, kind=kind):
                unit = source_unit(
                    "pkg/code.py", "x", symbol=symbol, kind=kind
                )
                self.assertEqual(cg._unit_name(unit, parent), expected)

    def test_known_name_resolution_is_conservative(self) -> None:
        """Resolve unique names, leave ambiguous names unchanged.

        """
        known = known_names()
        cg._remember_name(known, "pkg.alpha")
        self.assertEqual(cg._resolve_name("alpha", known), "pkg.alpha")
        self.assertEqual(cg._resolve_name("missing", known), "missing")
        cg._remember_name(known, "other.alpha")
        self.assertEqual(cg._resolve_name("alpha", known), "alpha")
        # An explicit qualified reference names its own entity.
        self.assertEqual(cg._resolve_name("pkg.alpha", known), "pkg.alpha")

    def test_dotted_suffix_and_enclosing_scope_resolve_names(self) -> None:
        """Qualified suffixes and Python's scope lookup break ties.

        """
        known = known_names()
        for name in (
            "pkg.py_ext.extract", "pkg.pdf_ext.extract",
            "pkg.match._candidate", "pkg.store._candidate",
            "pkg.store.Store._candidate", "pkg.other.close",
            "pkg.store.Store.close",
        ):
            cg._remember_name(known, name)
        self.assertEqual(
            cg._resolve_name("py_ext.extract", known), "pkg.py_ext.extract"
        )
        self.assertEqual(cg._resolve_name("extract", known), "extract")
        self.assertEqual(
            cg._resolve_name(
                "_candidate", known, "pkg.match.find", "pkg.match"
            ),
            "pkg.match._candidate",
        )
        scope = ("pkg.store.Store.add", "pkg.store")
        # A plain name in a method is the module's, not the class's.
        self.assertEqual(
            cg._resolve_name("_candidate", known, *scope),
            "pkg.store._candidate",
        )
        self.assertEqual(
            cg._resolve_name("self._candidate", known, *scope),
            "pkg.store.Store._candidate",
        )
        self.assertEqual(
            cg._resolve_name("self.close", known, *scope),
            "pkg.store.Store.close",
        )
        # Another object's attribute is not resolved by the caller's scope.
        self.assertEqual(
            cg._resolve_name("stream.close", known, *scope), "stream.close"
        )
        self.assertEqual(
            cg._resolve_name("_candidate", known, "pkg.other.f", "pkg.other"),
            "_candidate",
        )

    def test_a_module_does_not_hide_the_function_of_its_name(self) -> None:
        """Take the only candidate that is not the name as written."""

        known = known_names()
        cg._remember_name(known, "helper")
        cg._remember_name(known, "pkg.helper")
        self.assertEqual(cg._resolve_name("helper", known), "pkg.helper")
        cg._remember_name(known, "other.helper")
        self.assertEqual(cg._resolve_name("helper", known), "helper")

    def test_an_attribute_of_another_class_is_not_guessed(self) -> None:
        """Leave ``self.close`` alone if its own class does not define it."""

        known = known_names()
        for name in ("pkg.other.close", "pkg.other.Writer.close",
                     "pkg.store.Store.close"):
            cg._remember_name(known, name)
        self.assertEqual(cg._resolve_name(
            "self.close", known, "pkg.other.Reader.read", "pkg.other",
        ), "self.close")

    def test_class_equal_to_parent_uses_named_fallback(self) -> None:
        """A special class-name collision receives a qualified suffix.

        """
        cls = source_unit("pkg.py", "x", symbol="pkg",
                          kind="python_class")
        same = source_unit("pkg.py", "x", symbol="pkg",
                           kind="python_function")
        self.assertEqual(cg._unit_name(cls, "pkg"), "pkg.pkg")
        self.assertEqual(cg._unit_name(same, "pkg"), "pkg")


class TestBuildCodeGraph(unittest.TestCase):
    """Verify structural graph content and extension boundaries."""

    def test_empty_inputs_are_rejected(self) -> None:
        """Both file records and source units are required.

        """
        f = source_file("src/example.py", "def run(): pass\n")
        u = source_unit("src/example.py", f.text, symbol="run")
        for files, units in (([], [u]), ([f], []), ([], [])):
            with self.subTest(files=files, units=units):
                with self.assertRaises(ValueError):
                    cg.build_code_graph(files, units)

    def test_nested_entities_and_containment(self) -> None:
        """Retain code hierarchy and deterministically sort graph members.

        """
        f = source_file("src/code.py", "class Example: pass\n")
        child = source_unit(
            "src/code.py", "def run(): pass", symbol="Example.run",
            kind="python_method"
        )
        parent = source_unit(
            "src/code.py", "class Example: pass", symbol="Example",
            kind="python_class", children=(child,)
        )
        result = cg.build_code_graph([f], [parent, parent])
        names = [item.name for item in result.entities]
        self.assertEqual(names, ["src.code", "src.code.Example",
                                 "src.code.Example.run"])
        relations = {(r.source, r.relation, r.target)
                     for r in result.relations}
        self.assertIn(("src.code", "contains", "src.code.Example"),
                      relations)
        self.assertIn(("src.code.Example", "contains",
                       "src.code.Example.run"), relations)
        self.assertEqual(len(result.entities), len(set(result.entities)))
        with self.assertRaises(FrozenInstanceError):
            result.entities = ()

    def test_context_only_unit_does_not_create_self_edge(self) -> None:
        """A module context may map to its parent without self containment.

        """
        f = source_file("code.py", "x = 1")
        unit = source_unit(
            "code.py", "x = 1", kind="python_module_context"
        )
        result = cg.build_code_graph([f], [unit])
        self.assertEqual(result.relations, ())

    def test_missing_extension_keeps_structural_graph(self) -> None:
        """Ignore an unsupported suffix extension, not the source content.

        """
        f = source_file("readme.unknown", "hello")
        u = source_unit("readme.unknown", "hello", symbol="text")
        result = cg.build_code_graph([f], [u])
        self.assertEqual(len(result.entities), 2)
        self.assertIn(cg.CodeRelation("readme", "contains", "readme.text"),
                      result.relations)

    def test_extension_validation(self) -> None:
        """Reject extensions that return wrong relation containers or types.

        """
        f = source_file("src/file.fake", "hello")
        u = source_unit("src/file.fake", "hello", symbol="function")
        for returned in ([], {"wrong"}):
            with self.subTest(returned=returned):
                extension = SimpleNamespace(
                    extract_code_relations=lambda *_: returned
                )
                with patch.object(cg, "import_module", return_value=extension):
                    with self.assertRaisesRegex(RuntimeError, "extension"):
                        cg.build_code_graph([f], [u])

    def test_extension_internal_import_error_propagates(self) -> None:
        """Do not conceal missing dependencies inside a recognized hook.

        """
        f = source_file("src/file.foo", "hello")
        u = source_unit("src/file.foo", "hello", symbol="function")

        def missing(_: str) -> object:
            """Simulate an extension dependency failure.

            Parameters
            ----------
            _: str
                Requested extension module.

            Returns
            -------
            object
                Never returned.

            """
            raise ModuleNotFoundError("missing helper", name="helper_dep")

        with patch.object(cg, "import_module", side_effect=missing):
            with self.assertRaises(ModuleNotFoundError):
                cg.build_code_graph([f], [u])

    def test_python_extensions_extract_import_and_call(self) -> None:
        """Use real syntax-tree extraction for code relationships.

        """
        text = (
            "from math import sqrt\n"
            "def helper():\n    return 2\n"
            "def run():\n    return helper() + sqrt(9)\n"
        )
        f = source_file("pkg/number.py", text)
        units = [
            source_unit("pkg/number.py", text, symbol="helper"),
            source_unit("pkg/number.py", text, symbol="run"),
        ]
        graph = cg.build_code_graph([f], units)
        relations = {(r.source, r.relation, r.target)
                     for r in graph.relations}
        self.assertIn(("pkg.number", "imports", "math.sqrt"), relations)
        self.assertIn(("pkg.number.run", "calls", "pkg.number.helper"),
                      relations)

    def test_suffixless_file_keeps_only_structural_entities(self) -> None:
        """A source without an extension is indexed without a language hook.

        """
        f = source_file("README", "Title")
        unit = source_unit("README", "Title", symbol="title")
        result = cg.build_code_graph([f], [unit])
        self.assertEqual(len(result.entities), 2)
        self.assertEqual(len(result.relations), 1)

    def test_module_constant_names_resolve_across_files(self) -> None:
        """The graph builder registers module constants before visiting uses.

        """
        definition = source_file("settings.py", "MODE = 4\n")
        use = source_file(
            "client.py", "def run():\n    return MODE\n"
        )
        unit = source_unit("client.py", use.text, symbol="run")
        result = cg.build_code_graph([use, definition], [unit])
        self.assertIn(
            cg.CodeRelation("client.run", "references", "settings"),
            result.relations,
        )


class TestCodeGraphLanguages(unittest.TestCase):
    """Match calls within a language, and across one only when declared."""

    @staticmethod
    def _calls(files):
        graph = cg.build_code_graph(files, extract_source_units(files))
        return {
            (relation.source, relation.target)
            for relation in graph.relations
            if relation.relation == "calls"
        }

    def test_plain_call_stays_in_its_language(self) -> None:
        calls = self._calls(
            [
                source_file("lib/stats.py", "def max(values):\n    pass\n"),
                source_file("run.m", "function run(x)\ny = max(x);\nend\n"),
            ]
        )
        self.assertIn(("run.run", "max"), calls)
        self.assertNotIn(("run.run", "lib.stats.max"), calls)

    def test_matlab_py_prefix_links_to_python(self) -> None:
        calls = self._calls(
            [
                source_file("lib/stats.py", "def smooth(x):\n    pass\n"),
                source_file(
                    "run.m",
                    "function run(x)\n"
                    "y = py.lib.stats.smooth(x);\n"
                    "z = py.numpy.sum(x);\n"
                    "end\n",
                ),
            ]
        )
        self.assertIn(("run.run", "lib.stats.smooth"), calls)
        # A Python package outside the repository stays as written.
        self.assertIn(("run.run", "py.numpy.sum"), calls)

    def test_matlab_qualified_python_calls_do_not_guess_by_leaf(
        self,
    ) -> None:
        """An unrelated Python function is not a prefixed call target."""

        calls = self._calls(
            [
                source_file(
                    "project/real.py", "def smooth(x):\n    return x\n"
                ),
                source_file(
                    "run.m",
                    "function run(x)\n"
                    "a = py.project.real.smooth(x);\n"
                    "b = py.numpy.smooth(x);\n"
                    "c = py.different.smooth(x);\n"
                    "d = py.smooth(x);\n"
                    "end\n",
                ),
            ]
        )
        self.assertIn(("run.run", "project.real.smooth"), calls)
        self.assertIn(("run.run", "py.numpy.smooth"), calls)
        self.assertIn(("run.run", "py.different.smooth"), calls)
        # An unqualified cross-language call can still use a unique leaf.
        self.assertNotIn(("run.run", "py.smooth"), calls)
        self.assertEqual(
            {target for caller, target in calls if caller == "run.run"},
            {"project.real.smooth", "py.numpy.smooth",
             "py.different.smooth"},
        )

    def test_a_function_of_python_is_not_one_of_the_project(self) -> None:
        """Keep ``py.len`` apart from the project's own MATLAB ``len``."""

        calls = self._calls([
            source_file("len.m", "function n = len(x)\nn = 1;\nend\n"),
            source_file("lib/stats.py", "def smooth(x):\n    pass\n"),
            source_file("run.m", "function run(x)\nn = py.len(x);\nend\n"),
        ])
        self.assertEqual(
            {target for caller, target in calls if caller == "run.run"},
            {"py.len"},
        )

    def test_prefixed_qualified_suffix_requires_unique_target(
        self,
    ) -> None:
        """Qualified suffixes match only one full candidate."""

        known = {
            ".py": {
                "smooth": {"pkg.real.smooth", "other.real.smooth"}
            },
            ".m": {},
        }
        reachable = cg._reachable_names(
            known, ".m", {"py": ".py"}, qualified_targets={},
            file_targets={"run.m": "run"}, caller=Path("run.m"),
            entity_names=frozenset(),
        )
        self.assertEqual(
            cg._resolve_name("py.pkg.real.smooth", reachable),
            "pkg.real.smooth",
        )
        self.assertEqual(
            cg._resolve_name("py.real.smooth", reachable),
            "py.real.smooth",
        )
        self.assertEqual(
            cg._resolve_name("py.numpy.smooth", reachable),
            "py.numpy.smooth",
        )

    def test_html_handler_reaches_javascript(self) -> None:
        files = [
            source_file("app.js", "function save() {\n  return 1;\n}\n"),
            source_file(
                "index.html", '<button onclick="save()">Save</button>\n'
            ),
        ]
        units = extract_source_units(files, as_code=True)
        graph = cg.build_code_graph(files, units)
        self.assertIn(
            cg.CodeRelation("index", "calls", "app.save"), graph.relations
        )

    def test_notebook_and_python_share_names(self) -> None:
        self.assertEqual(cg._language(Path("a.ipynb")), ".py")
        self.assertEqual(cg._language(Path("A.R")), ".r")

    def test_file_named_after_its_function_means_the_function(self) -> None:
        calls = self._calls(
            [
                source_file(
                    "lib/helper.m", "function y = helper(x)\ny = x;\nend\n"
                ),
                source_file(
                    "lib/main.m", "function main()\nhelper(1);\nend\n"
                ),
            ]
        )
        self.assertIn(("lib.main.main", "lib.helper.helper"), calls)

    def test_a_call_into_python_means_one_function_or_none(self) -> None:
        """Prefer a function to the file of its name, and guess nothing."""

        for names, expected in (
            ({"smooth"}, "smooth"),
            ({"lib.smooth"}, "lib.smooth"),
            # "smooth.py" at the top holds its own function, or none.
            ({"smooth", "smooth.smooth"}, "smooth.smooth"),
            ({"smooth", "lib.smooth"}, "lib.smooth"),
            ({"smooth", "smooth.smooth", "lib.smooth"}, "py.smooth"),
            ({"lib.smooth", "pkg.smooth"}, "py.smooth"),
            (set(), "py.smooth"),
        ):
            known = known_names()
            known.prefixed["py"] = {"smooth": names}
            known.prefixed_targets["py"] = {}
            with self.subTest(names=names):
                self.assertEqual(
                    cg._resolve_name("py.smooth", known), expected,
                )

    def test_resolution_never_changes_the_known_names(self) -> None:
        known = {".py": {"f": {"a.f"}}, ".m": {"f": {"b.f"}}}
        names = cg._reachable_names(
            known, ".m", {"py": ".py"}, qualified_targets={},
            file_targets={"run.m": "run"}, caller=Path("run.m"),
            entity_names=frozenset(),
        )
        names["f"].add("changed")
        self.assertEqual(known[".m"]["f"], {"b.f"})
        self.assertEqual(cg._resolve_name("py.a.f", names), "a.f")
        self.assertEqual(cg._resolve_name("f", names), "f")


class TestGraphOrder(unittest.TestCase):
    """Check the order of entities that share a name."""

    def test_equal_name_order_independent_of_hash_seed(self) -> None:
        """Equal-name entities are reproducibly ordered across processes.

        Notes
        -----
        A module context and its source file may share a qualified name.
        Their sorted order must not depend on hash randomization because
        graph serialization contributes to the repository fingerprint.

        """
        program = (
            "from pathlib import Path; "
            "from kilin.sources.sources import SourceFile, SourceUnit; "
            "from kilin.retrievals.code_graph import build_code_graph; "
            "from kilin.retrievals.persistence import "
            "_repository_fingerprint; "
            "p=Path('x.py'); "
            "k=['python_module_context','python_class_context',"
            "'matlab_file_context','extra_context']; "
            "u=[SourceUnit(p,'hello',1,1,t) for t in k]; "
            "g=build_code_graph([SourceFile(p,'hello')],u); "
            "print(','.join(e.kind for e in g.entities)); "
            "print(_repository_fingerprint([],g))"
        )
        outputs = []
        for seed in (1, 2, 3, 4):
            env = dict(os.environ, PYTHONHASHSEED=str(seed))
            process = subprocess.run(
                [sys.executable, "-c", program],
                check=True, capture_output=True, text=True, env=env,
            )
            outputs.append(process.stdout.strip())
        self.assertEqual(len(set(outputs)), 1)
        kinds, digest = outputs[0].splitlines()
        self.assertEqual(
            kinds,
            "extra_context,matlab_file_context,python_class_context,"
            "python_module_context,source_file",
        )
        self.assertEqual(len(digest), 64)

    def test_equal_name_and_kind_order_by_path(self) -> None:
        """Path breaks remaining ties even when names and kinds match.

        Notes
        -----
        Both paths would become the module name ``a.b``, with the same file
        type, so each is qualified by its whole path (issue 188). Their
        records must survive deduplication and keep their order even when
        source inputs arrive in a different order.

        """
        files = [
            source_file("a.b.py", "value = 1\n"),
            source_file("a/b.py", "value = 2\n"),
        ]
        units = [
            source_unit(
                "a.b.py", "value = 1\n", kind="python_module_context"
            ),
            source_unit(
                "a/b.py", "value = 2\n", kind="python_module_context"
            ),
        ]
        expected = [
            ("a.b:a.b.py", "python_module_context", "a.b.py"),
            ("a.b:a.b.py", "source_file", "a.b.py"),
            ("a.b:a/b.py", "python_module_context", "a/b.py"),
            ("a.b:a/b.py", "source_file", "a/b.py"),
        ]
        graph = cg.build_code_graph(files, units)
        actual = [
            (item.name, item.kind, item.path.as_posix())
            for item in graph.entities
        ]
        self.assertEqual(actual, expected)
        self.assertEqual(
            graph,
            cg.build_code_graph(files[::-1], units[::-1]),
        )


class TestDistinctModuleNames(unittest.TestCase):
    """Files sharing a module name keep distinct names (issue 188)."""

    def _graph(self, files: dict[str, str]) -> cg.CodeGraph:
        """Build the graph of source texts keyed by their paths."""

        sources = [source_file(path, text) for path, text in files.items()]
        return cg.build_code_graph(
            sources, extract_source_units(sources, as_code=True)
        )

    def test_same_name_in_two_languages(self) -> None:
        graph = self._graph({
            "pkg/utils.py": "def helper(x):\n    return x + 1\n",
            "pkg/utils.js": "function helper(x) {\n  return x + 1;\n}\n",
            "pkg/main.py": (
                "from pkg.utils import helper\n\n"
                "def run():\n    return helper(1)\n"
            ),
            "pkg/page.js": "function go() { return helper(2); }\n",
        })
        names = {(e.name, e.path.as_posix()) for e in graph.entities}
        self.assertLessEqual({
            ("pkg.utils:py", "pkg/utils.py"),
            ("pkg.utils:py.helper", "pkg/utils.py"),
            ("pkg.utils:js", "pkg/utils.js"),
            ("pkg.utils:js.helper", "pkg/utils.js"),
            # Files without a collision keep their plain names.
            ("pkg.main", "pkg/main.py"),
            ("pkg.main.run", "pkg/main.py"),
            ("pkg.page.go", "pkg/page.js"),
        }, names)
        self.assertFalse(any(name == "pkg.utils" for name, _ in names))
        relations = set(graph.relations)
        for relation in (
            cg.CodeRelation("pkg.utils:py", "contains", "pkg.utils:py.helper"),
            cg.CodeRelation("pkg.utils:js", "contains", "pkg.utils:js.helper"),
            # Each call reaches the function of its own language.
            cg.CodeRelation("pkg.main", "imports", "pkg.utils:py.helper"),
            cg.CodeRelation("pkg.main.run", "calls", "pkg.utils:py.helper"),
            cg.CodeRelation("pkg.page.go", "calls", "pkg.utils:js.helper"),
        ):
            with self.subTest(relation=relation):
                self.assertIn(relation, relations)

    def test_calls_into_other_languages_reach_the_right_file(self) -> None:
        graph = self._graph({
            "pkg/utils.py": "def helper(x):\n    return x + 1\n",
            "pkg/utils.js": "function helper(x) {\n  return x + 1;\n}\n",
            "pkg/utils.m": (
                "function y = utils(x)\n    y = py.pkg.utils.helper(x);\n"
                "end\n"
            ),
            "pkg/utils.R": "read.data <- function(path) {\n  path\n}\n",
            "index.html": (
                '<script src="pkg/utils.js"></script>'
                '<button onclick="helper(3)">x</button>\n'
            ),
        })
        relations = set(graph.relations)
        for relation in (
            # MATLAB's py. calls reach Python, HTML reaches JavaScript.
            cg.CodeRelation(
                "pkg.utils:m.utils", "calls", "pkg.utils:py.helper"
            ),
            cg.CodeRelation("index", "imports", "pkg.utils:js"),
            cg.CodeRelation("index", "calls", "pkg.utils:js.helper"),
            cg.CodeRelation(
                "pkg.utils:R", "contains", "pkg.utils:R.read.data"
            ),
        ):
            with self.subTest(relation=relation):
                self.assertIn(relation, relations)

    def test_matlab_same_name_keeps_explicit_and_local_calls(self) -> None:
        """A prefixed Python call must not become a MATLAB self-edge."""

        graph = self._graph({
            "pkg/utils.py": "def helper(x):\n    return x\n",
            "pkg/utils.m": (
                "function y = helper(x)\n"
                "y = py.pkg.utils.helper(x);\n"
                "z = helper(x);\n"
                "end\n"
            ),
            "bridge.m": (
                "function bridge(x)\n"
                "y = py.pkg.utils.helper(x);\n"
                "z = py.external.helper(x);\n"
                "end\n"
            ),
        })
        calls = {r for r in graph.relations if r.relation == "calls"}
        self.assertEqual(calls, {
            cg.CodeRelation("pkg.utils:m.helper", "calls",
                            "pkg.utils:py.helper"),
            cg.CodeRelation("pkg.utils:m.helper", "calls",
                            "pkg.utils:m.helper"),
            cg.CodeRelation("bridge.bridge", "calls",
                            "pkg.utils:py.helper"),
            cg.CodeRelation("bridge.bridge", "calls",
                            "py.external.helper"),
        })

    def test_module_named_like_prefix_keeps_local_containment(self):
        graph = self._graph({
            "py.py": "def helper():\n    return 1\n",
            "py.m": "function helper()\nhelper();\npy.helper();\nend\n",
        })
        self.assertIn(cg.CodeRelation("py:m", "contains", "py:m.helper"),
                      graph.relations)
        self.assertIn(cg.CodeRelation(
            "py:m.helper", "calls", "py:m.helper",
        ), graph.relations)
        self.assertIn(cg.CodeRelation(
            "py:m.helper", "calls", "py:py.helper",
        ), graph.relations)

    def test_local_lexical_call_but_not_ambiguous_qualified_call(self):
        graph = self._graph({
            "a.b.py": "def f():\n    return 1\n"
                      "def run():\n    f()\n    a.b.f()\n",
            "a/b.py": "def f():\n    return 2\n",
        })
        calls = {r.target for r in graph.relations
                 if r.source == "a.b:a.b.py.run" and r.relation == "calls"}
        self.assertEqual(calls, {"a.b:a.b.py.f", "a.b.f"})

    def test_prefixed_same_language_physical_ambiguity(self) -> None:
        """Do not collapse identical Python spellings into one operand."""

        graph = self._graph({
            "a.b.py": "def f():\n    return 1\n",
            "a/b.py": "def f():\n    return 2\n",
            "a/b.m": "function f()\nend\n",
            "main.m": "function run()\npy.a.b.f();\nend\n",
        })
        calls = {r.target for r in graph.relations
                 if r.source == "main.run" and r.relation == "calls"}
        self.assertEqual(calls, {"py.a.b.f"})

    def test_unresolved_prefix_cannot_name_another_language(self) -> None:
        """A missing Python target cannot reach a same-spelled MATLAB one."""

        from kilin.retrievals.context_expansion import (
            _direct_function_neighbors,
        )

        graph = self._graph({
            "py/external.m": "function helper()\nend\n",
            "bridge.m": (
                "function invoke()\n"
                "py.external.helper();\n"
                "py.missing.helper();\n"
                "end\n"
            ),
        })
        calls = {r.target for r in graph.relations
                 if r.source == "bridge.invoke" and r.relation == "calls"}
        self.assertEqual(calls, {
            "unresolved:py.external.helper", "py.missing.helper",
        })
        self.assertEqual(
            _direct_function_neighbors(("bridge.invoke",), graph), (),
        )

    def test_prefixed_notebook_and_python_module_ambiguity(self) -> None:
        """The two physical files still belong to the Python language."""

        graph = self._graph({
            "pkg/utils.py": "value = 1\n",
            "pkg/utils.ipynb": (
                '{"cells": [{"cell_type": "code", "source": "value = 2"}]}'
            ),
            "run.m": "function run()\npy.pkg.utils();\nend\n",
        })
        self.assertIn(cg.CodeRelation("run.run", "calls", "py.pkg.utils"),
                      graph.relations)
        self.assertFalse(any(
            r.source == "run.run" and r.target.startswith("pkg.utils:")
            for r in graph.relations
        ))

    def test_html_imports_literal_colliding_script_paths(self) -> None:
        """Exact script paths disambiguate even identical module names."""

        graph = self._graph({
            "web.app.js": "function save() { return 1; }\n",
            "web/app.js": "function save() { return 2; }\n",
            "web/app.html": (
                '<script src="/web.app.js"></script>'
                '<script src="app.js"></script>'
                '<button onclick="save()">x</button>'
            ),
        })
        imports = {r.target for r in graph.relations
                   if r.relation == "imports"}
        self.assertEqual(imports, {
            "web.app:web.app.js", "web.app:web/app.js",
        })
        # A handler whose two reachable implementations share a name
        # remains unresolved, rather than choosing an arbitrary script.
        self.assertIn(cg.CodeRelation(
            "web.app:web/app.html", "calls", "save",
        ), graph.relations)

    def test_missing_literal_script_does_not_import_another_file(self):
        graph = self._graph({
            "web.app.js": "function save() { return 1; }\n",
            "web/app.html": '<script src="app.js"></script>',
        })
        self.assertIn(cg.CodeRelation(
            "web.app:html", "imports", "web/app.js",
        ), graph.relations)
        self.assertNotIn(cg.CodeRelation(
            "web.app:html", "imports", "web.app:js",
        ), graph.relations)

    def test_r_source_uses_exact_path_and_dotted_symbol(self):
        graph = self._graph({
            "lib.data.R": "read.data <- function() { 1 }\n",
            "lib/data.R": "read.data <- function() { 2 }\n",
            "run.R": 'source("lib/data.R")\nread.data()\n',
        })
        self.assertIn(cg.CodeRelation(
            "run", "imports", "lib.data:lib/data.R",
        ), graph.relations)
        self.assertNotIn(cg.CodeRelation(
            "run", "imports", "lib.data:lib.data.R",
        ), graph.relations)

    def test_prefixed_graph_search_and_scoped_expansion(self) -> None:
        """A graph hop reaches Python, never the colliding MATLAB file."""

        from kilin.chunking import chunk_source_units
        from kilin.retrievals import context_expansion
        from kilin.retrievals._scope import scoped_graph
        from kilin.retrievals.persistence import _repository_fingerprint
        from kilin.retrievals.strategies import retrieval_code

        sources = [source_file(path, text) for path, text in {
            "pkg/utils.py": "def helper(x):\n    return x\n",
            "pkg/utils.m": "function y = helper(x)\ny = x;\nend\n",
            "bridge.m": "function invoke(x)\npy.pkg.utils.helper(x);\nend\n",
        }.items()]
        units = extract_source_units(sources)
        graph = cg.build_code_graph(sources, units)
        reordered = cg.build_code_graph(sources[::-1], units[::-1])
        self.assertEqual(graph, reordered)
        self.assertEqual(_repository_fingerprint([], graph),
                         _repository_fingerprint([], reordered))
        chunks = chunk_source_units(
            units, count_tokens=len, target_tokens=100, max_tokens=150,
            overlap_tokens=0,
        )
        query = "What does invoke call?"
        found = retrieval_code.code_search(graph, chunks, query, count=10)
        self.assertEqual({result.chunk.path for result in found}, {
            Path("bridge.m"), Path("pkg/utils.py"),
        })
        self.assertEqual(
            context_expansion._direct_function_neighbors(
                ("bridge.invoke",), graph
            ), ("pkg.utils:py.helper",),
        )
        allowed = frozenset({Path("bridge.m"), Path("pkg/utils.m")})
        restricted = scoped_graph(graph, allowed)
        self.assertEqual(
            context_expansion._direct_function_neighbors(
                ("bridge.invoke",), restricted
            ), (),
        )
        found = retrieval_code.code_search(restricted, chunks, query,
                                           count=10)
        self.assertEqual({result.chunk.path for result in found},
                         {Path("bridge.m")})

    def test_same_language_collision_stays_ambiguous(self) -> None:
        # Two Python files would both be module a.b, so each is qualified
        # by its path, and a call naming their shared function cannot tell
        # which is meant: it stays as written.
        graph = self._graph({
            "a.b.py": "def f():\n    return 1\n",
            "a/b.py": "def f():\n    return 2\n",
            "main.py": "import a.b\n\ndef run():\n    return a.b.f()\n",
        })
        names = {e.name for e in graph.entities}
        self.assertLessEqual({"a.b:a.b.py.f", "a.b:a/b.py.f"}, names)
        self.assertIn(
            cg.CodeRelation("main.run", "calls", "a.b.f"),
            set(graph.relations),
        )

    def test_inheritance_reaches_the_right_file(self) -> None:
        graph = self._graph({
            "pkg/utils.py": "class Base:\n    pass\n",
            "pkg/utils.js": "class Base {\n}\n",
            "pkg/main.py": (
                "from pkg.utils import Base\n\n"
                "class Child(Base):\n    pass\n"
            ),
        })
        self.assertIn(
            cg.CodeRelation("pkg.main.Child", "inherits", "pkg.utils:py.Base"),
            set(graph.relations),
        )

    def test_search_and_expansion_keep_the_files_apart(self) -> None:
        from kilin.chunking import chunk_source_units
        from kilin.retrievals import context_expansion
        from kilin.retrievals.strategies import retrieval_code

        sources = [source_file(path, text) for path, text in {
            "pkg/utils.py": "def helper(x):\n    return x + 1\n",
            "pkg/utils.js": "function helper(x) {\n  return x + 1;\n}\n",
            "pkg/main.py": (
                "from pkg.utils import helper\n\n"
                "def run():\n    return helper(1)\n"
            ),
            "pkg/page.js": "function go() { return helper(2); }\n",
        }.items()]
        units = extract_source_units(sources)
        graph = cg.build_code_graph(sources, units)
        chunks = chunk_source_units(
            units, count_tokens=len, target_tokens=100, max_tokens=150,
            overlap_tokens=0,
        )
        # The JavaScript caller reaches the JavaScript function only, not the
        # one of the same name in pkg/utils.py.
        found = retrieval_code.code_search(
            graph, chunks, "What does go call?", count=5
        )
        self.assertEqual(
            [(r.chunk.path.as_posix(), r.chunk.symbol) for r in found],
            [("pkg/page.js", "go"), ("pkg/utils.js", "helper")],
        )
        # A question naming a module by its file still matches its words.
        self.assertIn("pkg.utils:py", {
            entity.name for entity in retrieval_code.resolve_code_entities(
                graph, "Explain the utils module"
            )
        })
        self.assertEqual(
            context_expansion._direct_function_neighbors(
                ("pkg.utils:py.helper",), graph
            ),
            ("pkg.main.run",),
        )
        self.assertEqual(
            cg.plain_name(cg.CodeEntity(
                "pkg.utils:py.helper", "python_function",
                Path("pkg/utils.py"),
            )),
            "pkg.utils.helper",
        )

    def test_page_loading_a_script_of_its_name(self) -> None:
        """index.html loading index.js imports the script, not itself."""

        graph = self._graph({
            "index.js": "function save() {\n  return 1;\n}\n",
            "index.html": (
                '<script src="index.js"></script>\n'
                '<button onclick="save()">Save</button>\n'
            ),
        })
        relations = set(graph.relations)
        self.assertIn(
            cg.CodeRelation("index:html", "imports", "index:js"), relations
        )
        self.assertIn(
            cg.CodeRelation("index:html", "calls", "index:js.save"), relations
        )
        self.assertFalse(any(
            relation.source == relation.target for relation in relations
        ))

    def test_question_naming_a_shared_dotted_name(self) -> None:
        """Context expansion matches the plain dotted name of both files."""

        from kilin.retrievals import context_expansion

        graph = self._graph({
            "pkg/utils.py": "def helper(x):\n    return x + 1\n",
            "pkg/utils.js": "function helper(x) {\n  return x + 1;\n}\n",
        })
        self.assertEqual(
            context_expansion._explicit_functions(
                "Who calls pkg.utils.helper?", graph, ()
            ),
            ("pkg.utils:js.helper", "pkg.utils:py.helper"),
        )

    def test_module_names(self) -> None:
        self.assertEqual(
            cg.module_names(Path("pkg/utils.py")),
            ("pkg.utils", "pkg.utils:py", "pkg.utils:pkg/utils.py"),
        )
        # The file type keeps its case, as an R file's ".R".
        self.assertEqual(
            cg.module_names(Path("lib/Tools.R")),
            ("lib.Tools", "lib.Tools:R", "lib.Tools:lib/Tools.R"),
        )

    def test_mixed_file_types_qualify_each_file_by_its_path(self) -> None:
        """Two colliding files share a type, so all three use their path."""

        graph = self._graph({
            "a.b.py": "def f():\n    return 1\n",
            "a/b.py": "def f():\n    return 2\n",
            "a/b.js": "function f() {\n  return 3;\n}\n",
            "main.py": "import a.b\n\ndef run():\n    return a.b.f()\n",
            "page.js": "function go() {\n  return f();\n}\n",
        })
        names = {(e.name, e.path.as_posix()) for e in graph.entities}
        self.assertLessEqual({
            ("a.b:a.b.py.f", "a.b.py"),
            ("a.b:a/b.py.f", "a/b.py"),
            ("a.b:a/b.js.f", "a/b.js"),
        }, names)
        relations = set(graph.relations)
        # The JavaScript caller reaches the one JavaScript file; the Python
        # caller cannot tell the two Python files apart.
        self.assertIn(
            cg.CodeRelation("page.go", "calls", "a.b:a/b.js.f"), relations
        )
        self.assertIn(cg.CodeRelation("main.run", "calls", "a.b.f"), relations)

    def test_nested_function_stays_with_its_file(self) -> None:
        """A caller no entity records keeps its file's qualified module."""

        graph = self._graph({
            "pkg/utils.py": (
                "def helper():\n    return 1\n\n"
                "def outer():\n    def inner():\n"
                "        return helper()\n    return inner()\n"
            ),
            "pkg/utils.js": "function helper() {\n  return 2;\n}\n",
        })
        relations = set(graph.relations)
        self.assertIn(
            cg.CodeRelation(
                "pkg.utils:py.outer.inner", "calls", "pkg.utils:py.helper"
            ),
            relations,
        )
        self.assertNotIn(
            "pkg.utils:py.outer.inner", {e.name for e in graph.entities}
        )
        self.assertFalse(any(
            name.startswith("pkg.utils.")
            for relation in relations
            for name in (relation.source, relation.target)
        ))

    def test_r_function_named_by_its_plain_dotted_name(self) -> None:
        """The module and R name, as written, name a qualified function."""

        from kilin.retrievals import context_expansion
        from kilin.retrievals.strategies import retrieval_code

        graph = self._graph({
            "pkg/utils.py": "def helper(x):\n    return x\n",
            "pkg/utils.R": "read.data <- function(path) {\n  path\n}\n",
        })
        question = "Who calls pkg.utils.read.data?"
        self.assertEqual(
            context_expansion._explicit_functions(question, graph, ()),
            ("pkg.utils:R.read.data",),
        )
        self.assertEqual(
            [e.name for e in retrieval_code.resolve_code_entities(
                graph, question
            )],
            ["pkg.utils:R.read.data"],
        )

    def test_names_outside_a_module_are_unchanged(self) -> None:
        """Only names under a colliding file's module are qualified."""

        py, js = Path("pkg/utils.py"), Path("pkg/utils.js")
        files = [source_file(path.as_posix(), "") for path in (py, js)]
        entities = {
            cg.CodeEntity("pkg.utils.f", "python_function", py),
            # A name a language hook gave outside the file's module.
            cg.CodeEntity("helper", "python_function", py),
            cg.CodeEntity("pkg.utils.f", "javascript_function", js),
        }
        relations_of = {
            py: {
                cg.CodeRelation("pkg.utils.f", "calls", "helper"),
                cg.CodeRelation("elsewhere.g", "calls", "pkg.utils:py.f"),
            },
            js: set(),
        }
        renamed, relations = cg._distinct_names(
            entities, relations_of, {}, cg._qualified_modules(files),
        )
        self.assertEqual({(e.name, e.path) for e in renamed}, {
            ("pkg.utils:py.f", py), ("helper", py), ("pkg.utils:js.f", js),
        })
        self.assertEqual(relations, {
            cg.CodeRelation("pkg.utils:py.f", "calls", "helper"),
            # A source the file does not define stays as written.
            cg.CodeRelation("elsewhere.g", "calls", "pkg.utils:py.f"),
        })

    def test_plain_name_of_each_form(self) -> None:
        """Every qualified form is written back as the plain name."""

        for name, path, plain in (
            ("pkg.utils:py.helper", "pkg/utils.py", "pkg.utils.helper"),
            ("pkg.utils:py", "pkg/utils.py", "pkg.utils"),
            ("a.b:a/b.py.f", "a/b.py", "a.b.f"),
            ("pkg.utils:R.read.data", "pkg/utils.R", "pkg.utils.read.data"),
            # A file without a collision already has plain names.
            ("pkg.main.run", "pkg/main.py", "pkg.main.run"),
        ):
            with self.subTest(name=name):
                self.assertEqual(
                    cg.plain_name(
                        cg.CodeEntity(name, "python_function", Path(path))
                    ),
                    plain,
                )

    def test_qualified_r_module_in_search_and_expansion(self) -> None:
        """R functions under a qualified module match chunks and questions."""

        from kilin.chunking import Chunk
        from kilin.retrievals import context_expansion
        from kilin.retrievals.strategies import retrieval_code

        text = "read.data <- function(path) {\n  path\n}\n"
        graph = self._graph({
            "pkg/utils.py": "def helper(x):\n    return x\n",
            "pkg/utils.R": text,
        })
        entity = next(e for e in graph.entities if e.kind == "r_function")
        self.assertEqual(entity.name, "pkg.utils:R.read.data")
        chunk = Chunk(
            identifier="r1", path=Path("pkg/utils.R"), text=text,
            start_line=1, end_line=3, kind="r_function",
            symbol="read.data", section=None,
        )
        self.assertTrue(
            context_expansion._chunk_matches_function(chunk, entity)
        )
        self.assertTrue(
            retrieval_code._chunk_symbol_matches(entity.name, chunk)
        )
        self.assertEqual(
            context_expansion._explicit_functions(
                "Who calls read.data?", graph, ()
            ),
            (entity.name,),
        )
        # The period belongs to the R name, so "data" alone does not name
        # read.data, as without the qualifier.
        self.assertEqual(
            context_expansion._explicit_functions(
                "Who calls data?", graph, ()
            ),
            (),
        )
        module = next(e for e in graph.entities if e.name == "pkg.utils:py")
        self.assertEqual(retrieval_code._entity_leaf_name(module), "utils")
        # An R function named outside its file's module has no dotted
        # name under it.
        self.assertIsNone(cg._dotted_r_symbol(
            cg.CodeEntity("other.read.data", "r_function", Path("pkg/utils.R"))
        ))

    def test_r_function_named_like_its_file_is_found(self) -> None:
        """Methods of R stand in the file of their generic function."""

        from kilin.chunking import chunk_source_units
        from kilin.retrievals.strategies import retrieval_code

        sources = [source_file("R/summary.R", (
            "summary.lm <- function(object, ...) {\n  collect(object)\n}\n\n"
            "collect <- function(object) {\n  object\n}\n"
        ))]
        units = extract_source_units(sources)
        graph = cg.build_code_graph(sources, units)
        self.assertIn(
            cg.CodeRelation("R.summary.summary.lm", "calls",
                            "R.summary.collect"),
            graph.relations,
        )
        names = {entity.name for entity in graph.entities}
        for relation in graph.relations:
            self.assertLessEqual({relation.source, relation.target}, names)
        found = retrieval_code.code_search(
            graph, chunk_source_units(units, count_tokens=len),
            "What does summary.lm do?",
        )
        self.assertEqual([result.chunk.symbol for result in found],
                         ["summary.lm", "collect"])

    def test_r_dotted_names_under_a_qualified_module(self) -> None:
        entity = cg.CodeEntity(
            "pkg.utils:R.read.data", "r_function", Path("pkg/utils.R")
        )
        self.assertEqual(cg._dotted_r_symbol(entity), "read.data")
