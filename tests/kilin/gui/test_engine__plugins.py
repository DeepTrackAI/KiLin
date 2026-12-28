"""Exercise the application-level plugin protocol and the real core API."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kilin import plugins
from kilin.gui.engine import ChatEngine
from kilin.plugins import InstalledPlugin, PendingPluginChange

_ROOT = Path(__file__).resolve().parents[3]


class TestPluginProtocol(unittest.TestCase):
    """Keep the GUI adapter independent of a workspace or model session."""

    def setUp(self):
        self.events = []
        self.engine = ChatEngine(Path('/unused'), self.events.append)
        self.addCleanup(self.engine.close)

    def request(self, operation, **data):
        self.engine.plugin_management({
            "request_id": "request-1", "operation": operation, **data,
        })
        response = self.events[-1]
        self.assertEqual(response["event"], "plugins")
        self.assertEqual(response["request_id"], "request-1")
        self.assertEqual(response["operation"], operation)
        json.dumps(response)
        return response

    def test_inventory_and_failure_isolation(self):
        root = Path('/plugins')
        installed = InstalledPlugin("tool", "broken", root / "broken")
        pending = PendingPluginChange("tool", "later", "install")
        with (
            patch.object(plugins, "list_tools", side_effect=ValueError(
                "Distribution catalog invalid",
            )),
            patch.object(plugins, "list_installed_plugins",
                         return_value=(installed,)),
            patch.object(plugins, "pending_changes",
                         return_value=(pending,)),
        ):
            data = self.request("list")["inventory"]
        self.assertEqual(data["installed"], [
            {**asdict(installed), "path": str(installed.path)},
        ])
        self.assertEqual(data["pending"], [asdict(pending)])
        self.assertEqual(data["tools"], [])
        self.assertEqual(data["errors"]["tools"],
                         "Distribution catalog invalid")
        self.assertTrue(data["project_types"])
        self.assertIsNone(self.engine.session)

    def test_untrusted_or_mismatched_updates_do_not_reach_core(self):
        with (
            TemporaryDirectory() as temporary,
            patch.object(plugins, "install_tool") as install,
            patch.object(plugins, "update_tool") as update,
            patch.object(plugins, "validate_tool") as validate,
        ):
            path = str(Path(temporary).resolve() / "example")
            for operation in ("install", "update", "validate"):
                for trust in (False, None, 1, "true"):
                    with self.subTest(operation=operation, trust=trust):
                        result = self.request(
                            operation, kind="tool", path=path,
                            name="example", trusted=trust,
                        )
                        self.assertIn("Confirm trust", result["error"])
            result = self.request("update", kind="tool", path=path,
                                  name="other", trusted=True)
            self.assertIn("same plugin ID", result["error"])
            install.assert_not_called()
            update.assert_not_called()
            validate.assert_not_called()

    def test_structural_request_does_not_import_candidate(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary).resolve() / "example"
            path.mkdir()
            marker = path.parent / "executed"
            (path / "__init__.py").write_text(
                "from pathlib import Path\n"
                f"Path({str(marker)!r}).touch()\n",
                encoding="utf-8",
            )
            data = self.request("structure", kind="tool", path=str(path),
                                trusted=True)
            self.assertFalse(marker.exists())
            self.assertFalse(data["validation"]["runtime_checked"])
            self.assertIsNone(data["validation"]["error"])
            self.assertNotIn("inventory", data)
            data = self.request("validate", kind="tool", path=str(path),
                                trusted=True)
            self.assertTrue(marker.exists())
            self.assertTrue(data["validation"]["runtime_checked"])
            self.assertIsNotNone(data["validation"]["error"])

    def test_management_failure_does_not_release_active_session(self):
        session = object()
        self.engine.session = session
        try:
            with patch.object(plugins, "uninstall_tool",
                              side_effect=ValueError("Not installed")):
                data = self.request("remove", kind="tool", name="missing")
            self.assertEqual(data["error"], "Not installed")
            self.assertIn("inventory", data)
            self.assertIs(self.engine.session, session)
        finally:
            self.engine.session = None

    def test_broken_removal_and_cancel_use_user_management_api(self):
        change = PendingPluginChange("tool", "broken", "remove")
        with (
            patch.object(plugins, "uninstall_tool", return_value=change)
            as remove,
            patch.object(plugins, "cancel_pending_change") as cancel,
        ):
            result = self.request("remove", kind="tool", name="broken")
            self.assertEqual(result["change"], asdict(change))
            remove.assert_called_once_with("broken")
            result = self.request("cancel", kind="tool", name="broken")
            self.assertTrue(result["canceled"])
            cancel.assert_called_once_with("tool", "broken")

    def test_each_operation_uses_its_function_of_the_core(self):
        with TemporaryDirectory() as temporary:
            folder = Path(temporary).resolve()
            for kind, name, operation, function, options in (
                ("tool", "mine", "install", "install_tool",
                 {"trusted": True}),
                ("tool", "mine", "update", "update_tool", {"trusted": True}),
                ("project_type", "mine.json", "install",
                 "install_project_type", {}),
                ("project_type", "mine.json", "update",
                 "update_project_type", {}),
                ("project_type", "mine.json", "structure",
                 "validate_project_type", {"bind_tools": False}),
                ("project_type", "mine.json", "validate",
                 "validate_project_type", {"bind_tools": True}),
            ):
                with self.subTest(kind=kind, operation=operation):
                    result = PendingPluginChange(kind, "mine", "install")
                    with patch.object(plugins, function,
                                      return_value=result) as call:
                        reply = self.request(
                            operation, kind=kind, path=str(folder / name),
                            name="mine", trusted=True)
                    call.assert_called_once_with(folder / name, **options)
                    changes = operation in ("install", "update")
                    self.assertEqual(
                        reply["change" if changes else "validation"],
                        asdict(result))
                    # The page shows the plugins again after a change.
                    self.assertEqual("inventory" in reply, changes)
        with patch.object(plugins, "uninstall_project_type",
                          return_value=result) as remove:
            self.request("remove", kind="project_type", name="mine")
        remove.assert_called_once_with("mine")

    def test_incomplete_requests_say_what_is_missing(self):
        for operation, fields, reason in (
            ("install", {"kind": "theme"}, "Unknown plugin category."),
            ("install", {"kind": "tool"}, "Choose a plugin source first."),
            ("install", {"kind": "tool", "path": " "},
             "Choose a plugin source first."),
            ("install", {"kind": "tool", "path": "mine"},
             "Choose an absolute plugin source path."),
            ("remove", {"kind": "tool"}, "A plugin ID is required."),
            ("cancel", {"kind": "tool", "name": ""},
             "A plugin ID is required."),
            ("rename", {"kind": "tool", "name": "mine"},
             "Unknown plugin management operation."),
        ):
            with self.subTest(operation=operation, fields=fields):
                self.assertEqual(
                    self.request(operation, **fields)["error"], reason)

    def test_bad_envelope_is_not_a_catalog_request(self):
        with patch.object(plugins, "list_tools") as load:
            self.engine.plugin_management(None)
            self.assertIn("error", self.events[-1])
            self.assertEqual(self.events[-1]["event"], "plugins")
            load.assert_not_called()

    def test_real_engine_protocol_without_models_and_restart(self):
        """Activate, execute, update and remove through fresh interpreters."""

        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            env = dict(
                os.environ, KILIN_PLUGINS_DIR=str(root / "plugins"),
                KILIN_WORKSPACES_DIR=str(root / "workspaces"),
                KILIN_PREFERENCES_FILE=str(root / "preferences.json"),
            )
            source = root / "example"
            source.mkdir()
            (source / "__init__.py").write_text(
                'from dataclasses import dataclass\n'
                'from kilin.tools import Tool, ToolResult\n'
                '@dataclass(frozen=True)\n'
                'class Settings:\n    pass\n'
                'def parse_settings(raw, where):\n    return Settings()\n'
                'def run(settings, request, context):\n'
                '    return ToolResult("example", (), {})\n'
                'PLUGIN = Tool(name="example", summary="Example",\n'
                '    parse_settings=parse_settings, run=run,\n'
                '    version="1.0.0", api_version=1)\n',
                encoding="utf-8",
            )

            definition = root / "example-type.json"
            raw = json.loads((_ROOT / "kilin/project_types/writing.json")
                             .read_text(encoding="utf-8"))
            raw["schema_version"] = 2
            raw["display_name"] = "Example type"
            definition.write_text(json.dumps(raw), encoding="utf-8")

            def protocol(*requests):
                text = "".join(json.dumps({
                    "action": "plugin_management",
                    "request": {"request_id": str(i), **request},
                }) + "\n" for i, request in enumerate(requests))
                process = subprocess.run(
                    [sys.executable, "-m", "kilin.gui.engine"],
                    input=text, capture_output=True, text=True,
                    encoding="utf-8", cwd=_ROOT, env=env, timeout=60,
                )
                self.assertEqual(process.returncode, 0, process.stderr)
                events = [json.loads(line) for line in
                          process.stdout.splitlines()]
                self.assertEqual(len(events), len(requests), events)
                for i, event in enumerate(events):
                    self.assertEqual(event["event"], "plugins")
                    self.assertEqual(event["request_id"], str(i))
                    self.assertNotIn("error", event, event)
                return events

            def execute_tool(expected):
                # The engine must have activated this cohort before the
                # independent core dispatch verifies the installed callback.
                script = (
                    "from kilin.tools import ToolRequest, parse_tool, "
                    "run_tool\n"
                    "use = parse_tool('test', {'name': 'example'})\n"
                    "result = run_tool(use, ToolRequest('q', 'q'), None)\n"
                    "assert result.answer == " + repr(expected) + "\n"
                    "assert result.evidence == () and result.summary == {}\n"
                )
                process = subprocess.run(
                    [sys.executable, "-c", script], cwd=_ROOT, env=env,
                    capture_output=True, encoding="utf-8", timeout=60,
                )
                self.assertEqual(process.returncode, 0,
                                 process.stderr + process.stdout)

            def tool_info(event):
                return next(row for row in event["inventory"]["tools"]
                            if row["name"] == "example")

            def type_info(event):
                return next(row for row in
                            event["inventory"]["project_types"]
                            if row["type_id"] == "example-type")

            queued, type_queued, listed = protocol({
                "operation": "install", "kind": "tool", "trusted": True,
                "path": str(source),
            }, {
                "operation": "install", "kind": "project_type",
                "path": str(definition),
            }, {"operation": "list"})
            self.assertEqual(queued["change"]["action"], "install")
            self.assertEqual(type_queued["change"]["action"], "install")
            self.assertEqual({row["name"] for row in
                              listed["inventory"]["pending"]},
                             {"example", "example-type"})
            self.assertEqual(listed["inventory"]["installed"], [])

            init = source / "__init__.py"
            init.write_text(init.read_text(encoding="utf-8").replace(
                'ToolResult("example"', 'ToolResult("replacement"',
            ), encoding="utf-8")
            raw["display_name"] = "Updated example type"
            definition.write_text(json.dumps(raw), encoding="utf-8")
            active, = protocol({"operation": "list"})
            info = tool_info(active)
            self.assertTrue(info["available"])
            self.assertEqual(info["origin"], "user")
            self.assertEqual(info["version"], "1.0.0")
            self.assertTrue(type_info(active)["available"])
            self.assertEqual(type_info(active)["version"], raw["version"])
            self.assertEqual(type_info(active)["schema_version"], 2)
            execute_tool("example")

            updated_tool, updated_type = protocol({
                "operation": "update", "kind": "tool", "name": "example",
                "trusted": True, "path": str(source),
            }, {
                "operation": "update", "kind": "project_type",
                "name": "example-type", "path": str(definition),
            })
            self.assertEqual(updated_tool["change"]["action"], "update")
            self.assertEqual(updated_type["change"]["action"], "update")
            self.assertEqual(tool_info(updated_tool), info)
            self.assertEqual(type_info(updated_type), type_info(active))

            changed, = protocol({"operation": "list"})
            self.assertTrue(tool_info(changed)["available"])
            self.assertTrue(type_info(changed)["available"])
            self.assertNotEqual(tool_info(changed)["sha256"], info["sha256"])
            self.assertNotEqual(type_info(changed)["sha256"],
                                type_info(active)["sha256"])
            execute_tool("replacement")

            removal, type_removal = protocol({
                "operation": "remove", "kind": "tool", "name": "example",
            }, {"operation": "remove", "kind": "project_type",
                "name": "example-type"})
            self.assertEqual(removal["change"]["action"], "remove")
            self.assertEqual(type_removal["change"]["action"], "remove")
            finished, = protocol({"operation": "list"})
            self.assertEqual(finished["inventory"]["pending"], [])
            self.assertEqual(finished["inventory"]["installed"], [])
            self.assertFalse(any(row["name"] == "example" for row in
                                 finished["inventory"]["tools"]))
            self.assertFalse(any(row["type_id"] == "example-type" for row in
                                 finished["inventory"]["project_types"]))


if __name__ == "__main__":
    unittest.main()
