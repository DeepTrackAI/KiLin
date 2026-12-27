"""Test MATLAB code-graph extraction and relationship detection.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import unittest

from kilin.retrievals.code_graph import code_graph as cg
from kilin.retrievals.code_graph.extensions import code_graph_m as matlab
from tests.kilin.retrievals._support import known_names, source_file


class TestMatlabCodeGraphExtension(unittest.TestCase):
    """Verify MATLAB relation extraction with realistic source patterns."""

    def test_class_inheritance_calls_and_control_keywords(self) -> None:
        """Detect methods and omit MATLAB control constructs from call hints.

        """
        f = source_file(
            "pkg/Matrix.m",
            "classdef Matrix < Base\n"
            "function out = transform(obj)\n"
            "if(flag)\n    helper(1);\nend\n"
            "function out = other(obj)\n"
            "for(i)\n    transform(obj);\nend\n",
        )
        known = known_names({"Base": {"pkg.Base"},
                             "transform": {"pkg.Matrix.transform"}})
        relations = matlab.extract_code_relations(f, known)
        self.assertIn(cg.CodeRelation("pkg.Matrix.Matrix", "inherits",
                                      "pkg.Base"), relations)
        self.assertIn(cg.CodeRelation("pkg.Matrix.Matrix.transform", "calls",
                                      "helper"), relations)
        self.assertIn(cg.CodeRelation("pkg.Matrix.Matrix.other", "calls",
                                      "pkg.Matrix.transform"), relations)
        self.assertFalse(any(r.target.lower() in ("if", "for")
                             for r in relations))

    def test_simple_functions_without_class(self) -> None:
        """Use the module name when a MATLAB class declaration is absent.

        """
        f = source_file("fit.m", "function out = fit(x)\nhelper(x);\n")
        result = matlab.extract_code_relations(f, known_names())
        self.assertIn(cg.CodeRelation("fit.fit", "calls", "helper"), result)

    def test_every_form_of_declaration_has_its_calls(self) -> None:
        """Find the calls of functions without inputs and of properties.

        """
        for declaration, name in (
            ("function run", "run"),
            ("function r = run", "run"),
            ("function [r, ... run(x)\n  s] = ...\n  run(x)", "run"),
            ("function r = get.Power(obj)", "get.Power"),
            ("function obj = set.Power(obj, value)", "set.Power"),
        ):
            f = source_file("fit.m", f"{declaration}\nhelper(1);\nend\n")
            with self.subTest(declaration=declaration):
                self.assertEqual(
                    matlab.extract_code_relations(f, known_names()),
                    {cg.CodeRelation(f"fit.{name}", "calls", "helper")},
                )

    def test_no_functions_produces_no_relations(self) -> None:
        """Non-function MATLAB content should not invent relationships.

        """
        f = source_file("notes.m", "x = 1;\n")
        self.assertEqual(
            matlab.extract_code_relations(f, known_names()), set(),
        )

    def test_matlab_class_without_inheritance(self) -> None:
        """A MATLAB class without a superclass yields no inherits edge.

        """
        f = source_file(
            "Sample.m", "classdef Sample\nfunction x = run(obj)\n"
            "helper(obj);\n",
        )
        relations = matlab.extract_code_relations(f, known_names())
        self.assertIn(
            cg.CodeRelation("Sample.Sample.run", "calls", "helper"),
            relations,
        )
        self.assertFalse(any(r.relation == "inherits" for r in relations))


class TestMatlabCommentsAndStrings(unittest.TestCase):
    """Comments and strings never look like calls."""

    def test_comments_and_strings_are_skipped(self) -> None:
        text = (
            "%{\nfunction old(x)\nblock(1)\n%{\n%}\nblock(2)\n%}\n"
            "function out = run(x)\n"
            "% RUN(X) calls helper(x) in this comment\n"
            "%{\nblock(1)\n%}\n"
            "msg = 'quoted(1)';\n"
            'other = "double(2)";\n'
            "y = x';\n"
            "out = helper(y, ... continued(2)\n    1); % trailing(3)\n"
            "end\n"
        )
        relations = matlab.extract_code_relations(
            source_file("run.m", text), known_names()
        )
        self.assertEqual(
            {relation.target for relation in relations},
            {"helper"},
        )
