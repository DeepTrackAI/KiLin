"""Test what KíLín checks in a tool's settings and in a host's services.

The checks of settings must name the place of a mistake in the project type.
A tool that needs scoped sources must stop when the host cannot give them.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from kilin._instructions import InstructionContext
from kilin.project_type import project_type
from kilin.source_views import SourcePolicy, SourceScope
from kilin.tools import Tool, ToolContext, registered_tools
from kilin.tools._contract import (
    _validate_tool_policies,
    check_bool,
    check_choice,
    check_int,
    check_source_ids,
    reject_unknown,
    require_source_services,
)
from tests.kilin.tools._shared._support import (
    bind_sources,
    chunk,
    tool_context,
)


class TestSettings(unittest.TestCase):
    """Check settings of a project type."""

    def _refused(self, check, values) -> None:
        """Assert that a check refuses values and names their place.

        Parameters
        ----------
        check: Callable[[dict], object]
            Reads the setting ``x``.
        values: Iterable[object]
            Values to refuse.

        """

        for value in values:
            with self.subTest(value=value), self.assertRaisesRegex(
                ValueError, "code.tool.*x"
            ):
                check({"x": value})

    def test_flag(self) -> None:
        def check(data):
            return check_bool("code.tool", data, "x", True)

        self.assertEqual((check({}), check({"x": False})), (True, False))
        self._refused(check, (0, 1, None, "true"))

    def test_whole_number(self) -> None:
        def check(data):
            return check_int("code.tool", data, "x", 5, 1, 9)

        self.assertEqual(
            [check(data) for data in ({}, {"x": 1}, {"x": 9})], [5, 1, 9]
        )
        self._refused(check, (0, 10, True, 2.0, "2", None))

    def test_choice(self) -> None:
        def check(data):
            return check_choice("code.tool", data, "x", "a", ("a", "b"))

        self.assertEqual((check({}), check({"x": "b"})), ("a", "b"))
        self._refused(check, ("c", "A", "", None, 1))

    def test_role_or_relation_identifiers(self) -> None:
        def check(data):
            return check_source_ids("code.tool", data, "x", ("note",))

        self.assertEqual(check({}), ("note",))
        self.assertEqual(check({"x": ["data", "code"]}), ("data", "code"))
        self.assertEqual(check({"x": []}), ())
        self._refused(check, ("data", None, ["data", "data"], [1], [""]))

    def test_unknown_names(self) -> None:
        reject_unknown("code.tool", {"a": 1}, ("a", "b"))
        with self.assertRaisesRegex(ValueError, "code.tool.*settings: c, d"):
            reject_unknown("code.tool", {"d": 1, "a": 1, "c": 1}, ("a",))


class TestSourceServices(unittest.TestCase):
    """Bind sources only as the tool asked for them."""

    def setUp(self) -> None:
        self.context = tool_context(chunks=[
            chunk("a", "First", path="a.md"), chunk("b", "Second", path="b.md")
        ])

    def test_requested_view(self) -> None:
        bind_sources(self.context, selected=[Path(name) for name in (
            "a.md", "b.md", "scan.pdf"
        )])
        scope = SourceScope("restricted", (Path("b.md"),))
        services = require_source_services(
            self.context, SourcePolicy(), scope
        )
        self.assertEqual([c.identifier for c in services.chunks], ["b"])
        self.assertEqual([item.path.name for item in services.files],
                         ["b.md"])
        everything = require_source_services(self.context)
        self.assertEqual([item.path.name for item in everything.files],
                         ["a.md", "b.md", "scan.pdf"])

    def test_host_without_scoped_sources(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "source_view"):
            require_source_services(self.context)
        self.context.source_view = lambda policy, scope: None
        with self.assertRaisesRegex(RuntimeError, "did not return"):
            require_source_services(self.context)

    def test_host_with_another_view(self) -> None:
        bind_sources(self.context)
        bind = self.context.source_view
        wanted = SourceScope("restricted", (Path("a.md"),))
        for policy, scope in (
            (SourcePolicy(purpose="lookup"), wanted),
            (SourcePolicy(), SourceScope()),
            (SourcePolicy(), SourceScope("restricted", (Path("b.md"),))),
        ):
            view = bind(policy, scope)
            self.context.source_view = lambda *_, view=view: view
            with self.subTest(policy=policy, scope=scope):
                with self.assertRaisesRegex(RuntimeError, "different"):
                    require_source_services(
                        self.context, SourcePolicy(), wanted
                    )


class TestInstructions(unittest.TestCase):
    """Add the project's instructions to a prompt of a tool."""

    def test_project_and_intent_instructions(self) -> None:
        context = tool_context(
            instructions=InstructionContext("Project.", "Intent."),
            trace=SimpleNamespace(emit=Mock()), trace_turn_id="t",
        )
        prompt = ToolContext.instruct(context, "Write.")
        self.assertIn("Write.", prompt)
        self.assertIn("Project.", prompt)
        self.assertIn("Intent.", prompt)
        data = context.trace.emit.call_args.kwargs["data"]
        self.assertEqual((data["project"], data["intent"]), (True, True))
        self.assertEqual(data["added_characters"],
                         len(prompt) - len("Write."))

    def test_empty_prompt(self) -> None:
        for system in ("", "  ", None):
            with self.subTest(system=system), self.assertRaisesRegex(
                ValueError, "nonempty"
            ):
                ToolContext.instruct(tool_context(), system)


class TestTool(unittest.TestCase):
    """Check a descriptor and the source policies that it declares."""

    def test_package_belongs_to_the_registry(self) -> None:
        tool = Tool("example", "Example", Mock(), Mock(), version="1.0.0",
                    api_version=1)
        for name in ("resource_root", "model_calls", "internal_defaults"):
            with self.subTest(name=name), self.assertRaisesRegex(
                RuntimeError, "'example' is not registered"
            ):
                getattr(tool, name)

    def test_source_policies(self) -> None:
        vocabulary = project_type("literature").source_organization
        tool = registered_tools()["paper_overview"]
        settings = tool.parse_settings({}, "test")
        _validate_tool_policies(tool, settings, vocabulary)
        _validate_tool_policies(
            replace(tool, source_policies=None), settings, vocabulary
        )
        for policies, message in (
            ([SourcePolicy()], "invalid source policies"),
            (("document",), "invalid source policies"),
            ((SourcePolicy(target_roles=("unknown",)),), "unknown"),
            ((SourcePolicy(related_evidence=("unknown",)),), "unknown"),
        ):
            changed = replace(
                tool, source_policies=lambda _, found=policies: found
            )
            with self.subTest(policies=policies), self.assertRaisesRegex(
                ValueError, message
            ):
                _validate_tool_policies(changed, settings, vocabulary)


if __name__ == "__main__":
    unittest.main()
