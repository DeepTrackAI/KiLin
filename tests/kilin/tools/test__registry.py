"""Test how the registry checks descriptors, settings and results.

A tool is trusted code, but a slip in it must be reported with its name
instead of failing later, when a turn is saved. The descriptors here are
small ones, registered without a package of KíLín or of the user.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
import unittest
from unittest.mock import patch

from kilin.tools import (
    Tool,
    ToolRequest,
    ToolResult,
    ToolUse,
    _registry,
    parse_tool,
    run_tool,
)
from kilin.tools._registry import (
    _discover_user_tools,
    _parse_settings,
    _register_tool,
    _tool_registry,
    _validate_descriptor,
)


@dataclass(frozen=True)
class _Settings:
    """Settings with a value of any kind."""

    value: object = 1


def _tool(**changes) -> Tool:
    """Return a descriptor that is valid without changes.

    Parameters
    ----------
    **changes
        Other fields of the descriptor.

    Returns
    -------
    Tool
        The tool ``example``.

    """

    return replace(Tool(
        "example", "Example", lambda data, where: _Settings(**data),
        lambda settings, request, context: ToolResult("Done", (), {}),
        version="1.0.0", api_version=1,
    ), **changes)


class TestDescriptors(unittest.TestCase):
    """Refuse a package whose descriptor cannot be used."""

    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name) / "example"
        self.folder.mkdir()
        self.module = ModuleType("example")
        self.module.__file__ = str(self.folder / "__init__.py")
        Path(self.module.__file__).touch()
        self.module.PLUGIN = _tool()

    def test_fields(self) -> None:
        _validate_descriptor("example", _tool())
        for change, message in (
            ({"summary": ""}, "summary"),
            ({"summary": " Example"}, "summary"),
            ({"summary": None}, "summary"),
            ({"follows_up": 1}, "follows_up"),
            ({"second_opinion": "yes"}, "second_opinion"),
            ({"repetitive_replies": 1}, "repetitive_replies"),
            ({"run": "run"}, "callable run"),
            ({"follows_up_when": True}, "follows_up_when"),
            ({"workspace_resources": ()}, "workspace_resources"),
            ({"source_policies": ()}, "source_policies"),
            ({"version": "1.0"}, "version"),
        ):
            with self.subTest(change=change), self.assertRaisesRegex(
                ValueError, f"'example'.*{message}"
            ):
                _validate_descriptor("example", _tool(**change))
        with self.assertRaisesRegex(ValueError, "must export a Tool"):
            _validate_descriptor("example", object())

    def test_module_of_another_folder(self) -> None:
        self.assertEqual(
            _register_tool(self.module, self.folder).resource_root,
            self.folder.resolve(),
        )
        for file in (None, str(self.folder / "tool.py")):
            self.module.__file__ = file
            with self.subTest(file=file), self.assertRaisesRegex(
                ValueError, "'example' has unexpected origin"
            ):
                _register_tool(self.module, self.folder)

    def test_settings_that_differ_only_in_case(self) -> None:
        (self.folder / "defaults.json").write_text(
            json.dumps({"SETTINGS": {"VALUE": 1, "value": 2}}),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "duplicate settings"):
            _register_tool(self.module, self.folder)

    def test_files_changed_while_registering(self) -> None:
        with self.assertRaisesRegex(ValueError, "changed during"):
            _register_tool(self.module, self.folder, digest="0" * 64)

    def test_registry_is_not_built_twice(self) -> None:
        with patch.object(_registry, "_registry", None), patch.object(
            _registry, "_initializing", True
        ), self.assertRaisesRegex(RuntimeError, "Recursive"):
            _tool_registry()

    def test_folder_of_the_user_is_a_link(self) -> None:
        self.assertEqual(
            _discover_user_tools({}, self.folder.parent / "missing"), ()
        )
        link = self.folder.parent / "tools"
        try:
            link.symlink_to(self.folder, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("Symbolic links are unavailable")
        rejected, = _discover_user_tools({}, link)
        self.assertEqual(rejected.name, "<tools directory>")
        self.assertIn("Linked", rejected.error)


class TestSettings(unittest.TestCase):
    """Accept only settings that can be saved as JSON."""

    def test_values(self) -> None:
        for value in ("text", 1, 0.5, None, True, ("a", 1), {"a": [1]}):
            with self.subTest(value=value):
                self.assertEqual(
                    _parse_settings(_tool(), {"value": value}, "test"),
                    _Settings(value),
                )
        for value in ({1: "a"}, {"a"}, Path("a"), float("nan"), b"a"):
            with self.subTest(value=value), self.assertRaisesRegex(
                ValueError, "'example' settings must be JSON"
            ):
                _parse_settings(_tool(), {"value": value}, "test")

    def test_other_objects(self) -> None:
        for settings in ({"value": 1}, None, _Settings):
            tool = _tool(parse_settings=lambda *_, found=settings: found)
            with self.subTest(settings=settings), self.assertRaisesRegex(
                ValueError, "must be a dataclass"
            ):
                _parse_settings(tool, {}, "test")

    def test_parser_that_exits(self) -> None:
        def parse(data, where):
            raise SystemExit("no")

        with self.assertRaisesRegex(ValueError, "attempted to exit: no"):
            _parse_settings(_tool(parse_settings=parse), {}, "test")

    def test_tool_of_an_intent(self) -> None:
        use = parse_tool("test", {"name": "assistant_guide", "max_listed": 3})
        self.assertEqual((use.name, use.settings.max_listed),
                         ("assistant_guide", 3))
        for data in (None, "assistant_guide", ["assistant_guide"]):
            with self.subTest(data=data), self.assertRaisesRegex(
                ValueError, "'test' tool must be an object"
            ):
                parse_tool("test", data)


class TestResults(unittest.TestCase):
    """Accept only results that can be shown and saved."""

    def _result(self, result: object) -> ToolResult:
        """Run a tool that returns a given result.

        Parameters
        ----------
        result: object
            What the tool returns.

        Returns
        -------
        ToolResult
            What the caller gets.

        """

        tool = _tool(run=lambda *_: result)
        with patch.object(_registry, "_registry", {"example": tool}):
            return run_tool(
                ToolUse("example", _Settings()), ToolRequest("q", "q"), None
            )

    def test_result(self) -> None:
        evidence = ({"citation": 1, "path": Path("a.md"), "text": "A"},)
        result = self._result(ToolResult("A [1]", evidence, {"n": (1, 2)}))
        self.assertEqual(result.answer, "A [1]")
        self.assertEqual(result.evidence[0]["path"], Path("a.md"))
        self.assertFalse(result.streamed)

    def test_fields_of_a_wrong_type(self) -> None:
        for result, message in (
            ("answer", "must return ToolResult"),
            (ToolResult(None, (), {}), "invalid ToolResult"),
            (ToolResult("", [], {}), "invalid ToolResult"),
            (ToolResult("", ("a",), {}), "invalid ToolResult"),
            (ToolResult("", (), None), "invalid ToolResult"),
            (ToolResult("", (), {}, streamed=1), "invalid ToolResult"),
            (ToolResult("", ({"path": "a.md"},), {}), "JSON-compatible"),
            (ToolResult("", ({"path": Path("a"), "x": {1}},), {}),
             "JSON-compatible"),
            (ToolResult("", (), {"file": Path("a")}), "JSON-compatible"),
        ):
            with self.subTest(result=result), self.assertRaisesRegex(
                ValueError, f"'example'.*{message}"
            ):
                self._result(result)


if __name__ == "__main__":
    unittest.main()
