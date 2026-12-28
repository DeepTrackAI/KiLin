"""Check explicit project-type versions and recorded plugin identities."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from kilin.plugins import validate_project_type
from kilin.project_type import (
    PROJECT_TYPES_DIR, PROJECT_TYPE_SCHEMA_VERSION, _parse_project_type,
    project_type, project_type_catalog,
)
from kilin.system_testing._plugin_provenance import (
    compare_plugins, plugin_observations,
)
from kilin.system_testing.timeline import TimelineOperation
from kilin.system_testing.traces import TraceEvent


class TestProjectTypeVersions(unittest.TestCase):
    """Enforce explicit, independent type versions and portable identity."""

    def setUp(self):
        self.definition = json.loads(
            (PROJECT_TYPES_DIR / "writing.json").read_text(encoding="utf-8")
        )

    def test_missing_and_invalid_declarations(self):
        for field, values in (
            ("version", (None, True, "dev", "0.1.0b2", "1.2.3-01")),
            ("schema_version", (None, True, 2.0, "2", 0, 1,
                                PROJECT_TYPE_SCHEMA_VERSION + 1)),
        ):
            with self.subTest(field=field, missing=True):
                raw = deepcopy(self.definition)
                del raw[field]
                with self.assertRaisesRegex(ValueError, field):
                    _parse_project_type("example", raw, bind_tools=False)
            for value in values:
                with self.subTest(field=field, value=value):
                    raw = {**self.definition, field: value}
                    with self.assertRaisesRegex(ValueError, field):
                        _parse_project_type("example", raw, bind_tools=False)

    def test_candidate_versions_are_captured_without_binding(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "example-version.json"
            raw = {**self.definition, "version": "2.1.0-rc.1+build.02"}
            content = json.dumps(raw).encode("utf-8")
            path.write_bytes(content)
            info = validate_project_type(path, bind_tools=False)
            self.assertIsNone(info.error)
            self.assertFalse(info.bound)
            self.assertEqual(info.version, raw["version"])
            self.assertEqual(info.schema_version, raw["schema_version"])
            self.assertEqual(info.sha256, sha256(content).hexdigest())
            self.assertEqual(info.identity(), {
                "type_id": path.stem, "origin": "user",
                "version": raw["version"],
                "schema_version": raw["schema_version"],
                "sha256": sha256(content).hexdigest(),
            })
            del raw["version"]
            path.write_text(json.dumps(raw), encoding="utf-8")
            info = validate_project_type(path, bind_tools=False)
            self.assertIsNone(info.version)
            self.assertIn("version", info.error)
            self.assertFalse(info.available)

    def test_bundled_catalog_and_parsed_definition_agree(self):
        for name, info in project_type_catalog().items():
            if info.origin != "distribution":
                continue
            with self.subTest(name=name):
                self.assertTrue(info.available, info.error)
                definition = project_type(name)
                self.assertEqual(info.version, definition.version)
                self.assertEqual(info.schema_version,
                                 definition.schema_version)
                self.assertEqual(info.identity()["version"], info.version)
                self.assertEqual(info.schema_version,
                                 PROJECT_TYPE_SCHEMA_VERSION)

    def test_recorded_identity_compares_declared_versions(self):
        identity = {
            "type_id": "writing", "origin": "distribution",
            "version": "0.1.0", "schema_version": 1,
            "sha256": "a" * 64,
        }
        event = TraceEvent(
            "trace.json", "event",
            {"sequence": 1, "event_type": "turn.settings.snapshot"},
            {"project_type_id": "writing", "project_type_plugin": identity},
        )
        operation = TimelineOperation("ask", 1, 1, "completed", {}, (event,))
        self.assertEqual(plugin_observations((event,))[0]["status"],
                         "recorded")
        changed = {**identity, "version": "0.2.0"}
        replay = replace(event, details={**event.details,
                                        "project_type_plugin": changed})
        comparison = compare_plugins(
            operation, replace(operation, events=(replay,)),
        )
        self.assertEqual(comparison[0]["status"], "changed")
        for invalid in ({key: value for key, value in identity.items()
                         if key != "version"}, {**identity, "version": "dev"}):
            with self.subTest(identity=invalid):
                damaged = replace(
                    event, details={**event.details,
                                    "project_type_plugin": invalid},
                )
                result = plugin_observations((damaged,))[0]
                self.assertEqual(result["status"], "invalid")
                self.assertIsNone(result["identity"])
