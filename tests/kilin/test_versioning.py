"""Verify the unified version inventory and model-free CLI reporting."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO, TextIOWrapper
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import kilin
from kilin import plugins
from kilin.cli import main
from kilin.plugins import InstalledPlugin, PendingPluginChange, ToolPluginInfo
from kilin.tools import PLUGIN_API_VERSION, registered_tools


_TOOL = '''
from dataclasses import dataclass
from pathlib import Path
from kilin.tools import Tool, ToolResult
print("discovery message")
Path(__file__).resolve().parents[3].joinpath("discovered.txt").touch()
@dataclass(frozen=True)
class Settings:
    pass
def parse_settings(data, where):
    return Settings()
def run(settings, request, context):
    raise AssertionError("reporting must not run tools")
PLUGIN = Tool("report_example", "Example", parse_settings, run,
              version="0.3.0", api_version=1)
'''


class TestVersionInfo(unittest.TestCase):
    """Check authorities, diagnostics, and runtime/queue distinctions."""

    def test_bundled_inventory_and_independent_records(self):
        first = kilin.version_info()
        second = kilin.version_info()
        self.assertEqual(first, second)
        self.assertIn("version_info", kilin.__all__)
        self.assertEqual(first["application"]["version"], kilin.__version__)
        self.assertEqual(first["contracts"], {
            "tool_api": PLUGIN_API_VERSION,
            "project_type_schema": kilin.PROJECT_TYPE_SCHEMA_VERSION,
            "trace_format": kilin.TRACE_FORMAT_VERSION,
        })
        self.assertEqual(len(first["tools"]), 15)
        self.assertEqual(len(first["project_types"]), 6)
        # Compare against each component's own declaration; bundled
        # plugins are versioned independently of one another.
        tools = registered_tools()
        types = Path(kilin.__file__).parent / "project_types"
        for item in first["tools"]:
            self.assertEqual(item["version"], tools[item["name"]].version)
        for item in first["project_types"]:
            declared = json.loads(
                Path(item["path"]).read_text(encoding="utf-8")
            )["version"]
            self.assertEqual(Path(item["path"]).parent, types)
            self.assertEqual(item["version"], declared)
        for item in first["tools"] + first["project_types"]:
            self.assertTrue(item["available"])
            self.assertEqual(item["origin"], "distribution")
            self.assertEqual(len(item["sha256"]), 64)
        self.assertEqual(json.loads(json.dumps(first)), first)
        first["tools"][0]["version"] = "changed"
        self.assertEqual(kilin.version_info(), second)

    def test_format_authorities_are_read_not_duplicated(self):
        from kilin import repository, rag
        from kilin.system_testing import comparison
        with (
            patch.object(repository, "_MANIFEST_VERSION", 7),
            patch.object(rag, "CODE_GRAPH_FORMAT", "test-v99"),
            patch.object(comparison, "COMPARISON_FORMAT_VERSION", 9),
        ):
            formats = kilin.version_info()["persistent_formats"]
        self.assertEqual(formats["repository_manifest"], 7)
        self.assertEqual(formats["code_graph"], "test-v99")
        self.assertEqual(formats["comparison_report"], 9)
        self.assertEqual(formats["project_behavior"], "project-behavior")
        self.assertEqual(list(formats), sorted(formats))

    def test_independent_diagnostics_and_pending_versions(self):
        active = ToolPluginInfo(
            "user_example", Path("active"), "user", "0.1.0",
            PLUGIN_API_VERSION, "a" * 64,
        )
        broken = ToolPluginInfo(
            "broken", Path("broken"), "user", error="Invalid declaration",
        )
        pending = PendingPluginChange(
            "tool", "user_example", "update", "b" * 64,
            PLUGIN_API_VERSION, version="0.2.0",
        )
        installed = InstalledPlugin("tool", "user_example", Path("active"))
        with (
            patch.object(plugins, "list_tools", return_value=(active, broken)),
            patch.object(plugins, "list_project_types",
                         side_effect=ValueError("Unavailable catalog")),
            patch.object(plugins, "list_installed_plugins",
                         return_value=(installed,)),
            patch.object(plugins, "pending_changes", return_value=(pending,)),
        ):
            info = kilin.version_info()
        self.assertEqual(info["tools"][0]["version"], "0.1.0")
        self.assertTrue(info["tools"][0]["available"])
        self.assertFalse(info["tools"][1]["available"])
        self.assertIsNone(info["tools"][1]["version"])
        self.assertEqual(info["pending"][0]["version"], "0.2.0")
        self.assertEqual(info["pending"][0]["sha256"], "b" * 64)
        self.assertNotIn("version", info["installed"][0])
        self.assertEqual(info["project_types"], [])
        self.assertEqual(info["errors"]["project_types"],
                         "Unavailable catalog")
        self.assertEqual(json.loads(json.dumps(info)), info)

    def test_read_installed_and_pending_after_runtime_discovery(self):
        calls = []

        def reader(name):
            calls.append(name)
            return ()

        with (
            patch.object(plugins, "list_tools",
                         side_effect=lambda: reader("tools")),
            patch.object(plugins, "list_project_types",
                         side_effect=lambda: reader("types")),
            patch.object(plugins, "list_installed_plugins",
                         side_effect=lambda: reader("installed")),
            patch.object(plugins, "pending_changes",
                         side_effect=lambda: reader("pending")),
        ):
            kilin.version_info()
        self.assertEqual(calls, ["tools", "types", "installed", "pending"])

    def test_every_saved_format_is_listed(self):
        """A module that declares a format cannot be forgotten here."""

        formats = kilin.version_info()["persistent_formats"]
        self.assertEqual(formats["generation_sweep"], 1)
        listed = set(map(str, formats.values()))
        root = Path(kilin.__file__).parent
        found = {}
        for path in sorted(root.rglob("*.py")):
            text = path.read_text(encoding="utf-8")
            for name, value in re.findall(
                r'^(_?(?:[A-Z]+_)*FORMAT)(?:: Final\[\w+\])? = "?([\w-]+)"?$',
                text, flags=re.MULTILINE,
            ):
                found[f"{path.relative_to(root).as_posix()}:{name}"] = value
        self.assertGreater(len(found), 10)
        self.assertEqual({name: value for name, value in found.items()
                          if value not in listed}, {})


class TestVersionCommands(unittest.TestCase):
    """Keep version reports separate from GUI preparation and tool runs."""

    def test_application_only_does_not_collect_inventory(self):
        output = StringIO()
        with (
            patch.object(kilin, "version_info", side_effect=AssertionError),
            patch("kilin.cli._ensure_gui_environment",
                  side_effect=AssertionError),
            redirect_stdout(output),
        ):
            self.assertEqual(main(["--version"]), 0)
        self.assertEqual(output.getvalue(), f"KíLín {kilin.__version__}\n")

    def test_reports_share_one_inventory(self):
        info = kilin.version_info()
        for args in (["--versions"], ["--versions", "--json"]):
            with self.subTest(args=args):
                output = StringIO()
                with (
                    patch.object(kilin, "version_info", return_value=info)
                    as inventory,
                    patch("kilin.cli._ensure_gui_environment",
                          side_effect=AssertionError),
                    redirect_stdout(output),
                ):
                    self.assertEqual(main(args), 0)
                inventory.assert_called_once_with()
                if "--json" in args:
                    self.assertEqual(json.loads(output.getvalue()), info)
                else:
                    for heading in ("Compatibility contracts", "Tools",
                                    "Project types", "Persistent formats",
                                    "Pending plugin changes"):
                        self.assertIn(heading, output.getvalue())

    def test_json_preserves_unicode_on_ascii_output(self):
        info = {
            "directory": "plugins-\u00e9-\u7814",
            "errors": {"tools": "Unavailable: \u00e9 \u7814"},
        }
        output = BytesIO()
        with (
            TextIOWrapper(output, encoding="ascii", errors="strict")
            as stream,
            patch.object(kilin, "version_info", return_value=info),
            redirect_stdout(stream),
        ):
            self.assertEqual(main(["--versions", "--json"]), 0)
            stream.flush()
            self.assertEqual(
                json.loads(output.getvalue().decode("ascii")), info,
            )

    def test_invalid_combinations_fail_before_discovery(self):
        for args in (["--json"], ["--gui", "--versions"],
                     ["--version", "--versions"], ["--version", "--json"]):
            with self.subTest(args=args), redirect_stderr(StringIO()):
                with patch.object(kilin, "version_info",
                                  side_effect=AssertionError):
                    with self.assertRaises(SystemExit) as error:
                        main(args)
                self.assertEqual(error.exception.code, 2)

    def test_real_discovery_and_clean_json_in_fresh_processes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            package = root / "plugins/tools/report_example"
            package.mkdir(parents=True)
            (package / "__init__.py").write_text(_TOOL, encoding="utf-8")
            environment = dict(
                os.environ, KILIN_PLUGINS_DIR=str(root / "plugins"),
                KILIN_PREFERENCES_FILE=str(root / "defaults.json"),
                PYTHONPATH=str(Path(kilin.__file__).resolve().parents[1]),
                PYTHONIOENCODING="utf-8",
            )
            script = (
                "import sys; from kilin.cli import main; "
                "raise SystemExit(main(sys.argv[1:]))"
            )
            for args in (["--version"], ["--versions", "--json"]):
                result = subprocess.run(
                    [sys.executable, "-B", "-c", script, *args],
                    env=environment, cwd=root, capture_output=True,
                    text=True, encoding="utf-8", timeout=60, check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                marker = root / "discovered.txt"
                if args == ["--version"]:
                    self.assertFalse(marker.exists())
                    self.assertEqual(result.stdout.strip(),
                                     f"KíLín {kilin.__version__}")
                else:
                    info = json.loads(result.stdout)
                    self.assertIn("discovery message", result.stderr)
                    self.assertTrue(marker.is_file())
                    plugin = next(x for x in info["tools"]
                                  if x["name"] == "report_example")
                    self.assertTrue(plugin["available"], plugin)
                    self.assertEqual(plugin["version"], "0.3.0")
                    self.assertEqual(plugin["origin"], "user")

    def test_a_report_ends_with_what_could_not_be_read(self):
        """Name each part of the inventory that is missing, and why."""

        with patch("kilin.plugins.plugin_directory",
                   side_effect=OSError("no home folder")):
            info = kilin.version_info()
        self.assertEqual(info["directory"], "")
        self.assertEqual(info["errors"]["directory"], "no home folder")
        output = StringIO()
        with (
            patch.object(kilin, "version_info", return_value=info),
            redirect_stdout(output),
        ):
            self.assertEqual(main(["--versions"]), 0)
        self.assertIn("Inventory diagnostics\n  directory: no home folder",
                      output.getvalue())
