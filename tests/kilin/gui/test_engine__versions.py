"""Exercise version reporting through the model-free desktop engine."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import kilin
from kilin.gui.engine import ChatEngine
from kilin.gui._plugin_management import plugin_inventory


class TestVersionProtocol(unittest.TestCase):
    """Keep GUI version reports read-only, correlated and model-free."""

    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.events = []
        self.engine = ChatEngine(self.root, self.events.append)

    def test_application_inventory_without_open_project(self):
        expected = kilin.version_info()
        with patch.object(kilin, "version_info", return_value=expected) as get:
            self.engine.versions("first")
        get.assert_called_once_with()
        self.assertEqual(self.events, [{
            "event": "versions", "request_id": "first", "inventory": expected,
            "project": "", "creation_provenance": None,
        }])
        self.assertIsNone(self.engine.session)
        self.assertEqual(json.loads(json.dumps(self.events)), self.events)
        self.assertEqual(plugin_inventory(), {
            key: expected[key] for key in (
                "directory", "errors", "tools", "project_types", "installed",
                "pending",
            )
        })

    def test_selected_project_origin_is_separate_and_historical(self):
        project = kilin.initialize_project(self.root / "created", "code")
        before = (project.root / "profile.ini").read_bytes()
        historical = replace(
            project.creation_provenance, created_with_kilin="0.0.1",
            created_with_project_type_version="0.0.2",
        )
        self.engine.session = SimpleNamespace(project=replace(
            project, creation_provenance=historical,
        ))
        self.engine.versions("project")
        event = self.events[-1]
        self.assertEqual(event["project"], str(project.root))
        self.assertEqual(event["creation_provenance"], asdict(historical))
        self.assertEqual(event["inventory"]["application"]["version"],
                         kilin.__version__)
        with self.assertRaisesRegex(TypeError, "creation_provenance"):
            replace(project, creation_provenance=None)
        self.engine.versions("current")
        self.assertEqual(self.events[-1]["project"], str(project.root))
        self.assertEqual(self.events[-1]["creation_provenance"],
                         asdict(historical))
        self.assertEqual((project.root / "profile.ini").read_bytes(), before)

    def test_diagnostics_retain_request_correlation(self):
        for request_id in (None, 7, True, ""):
            with self.subTest(request_id=request_id):
                with patch.object(kilin, "version_info",
                                  side_effect=AssertionError):
                    self.engine.versions(request_id)
                self.assertEqual(self.events[-1]["request_id"], "")
                self.assertIn("request ID", self.events[-1]["error"])
                self.assertNotIn("inventory", self.events[-1])
        with patch.object(kilin, "version_info",
                          side_effect=RuntimeError("Report unavailable")):
            self.engine.versions("retry")
        self.assertEqual(self.events[-1]["request_id"], "retry")
        self.assertEqual(self.events[-1]["error"], "Report unavailable")

    def test_real_protocol_without_models(self):
        env = dict(
            os.environ, KILIN_PLUGINS_DIR=str(self.root / "plugins"),
            KILIN_PREFERENCES_FILE=str(self.root / "defaults.json"),
            PYTHONPATH=str(Path(kilin.__file__).resolve().parents[1]),
            PYTHONIOENCODING="utf-8",
        )
        result = subprocess.run(
            [sys.executable, "-B", "-m", "kilin.gui.engine"],
            cwd=self.root, env=env, text=True, encoding="utf-8",
            input=json.dumps({"action": "versions", "request_id": "wire"})
            + "\n", capture_output=True, timeout=60, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        events = [json.loads(line) for line in result.stdout.splitlines()]
        event, = [item for item in events if item["event"] == "versions"]
        self.assertEqual(event["request_id"], "wire")
        self.assertEqual(event["project"], "")
        self.assertEqual(len(event["inventory"]["tools"]), 15)
        self.assertEqual(len(event["inventory"]["project_types"]), 6)
        self.assertFalse(any(item["event"] == "error" for item in events))
