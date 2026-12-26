"""Test compact-context configuration through schema and project settings.

The tests use real packaged definitions and isolated headless projects,
without loading models or creating a conversation-memory index.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from copy import deepcopy
import json
import unittest

from kilin.project_type import (
    CompactContextSettings,
    PROJECT_TYPES_DIR,
    _parse_project_type,
    project_type,
    project_type_raw,
)
from tests.kilin._project_behavior_support import ProjectBehaviorFixture


class TestCompactContextDefinition(unittest.TestCase):
    """Check strict optional fields and fallbacks in every profile."""

    def test_bundled_defaults(self):
        for path in PROJECT_TYPES_DIR.glob("*.json"):
            with self.subTest(type_id=path.stem):
                self.assertEqual(
                    project_type(path.stem).compact_context,
                    CompactContextSettings(True, 512),
                )

    def test_sparse_definition(self):
        raw = project_type_raw("literature")
        for value, expected in (
            ({}, CompactContextSettings(True, 512)),
            ({"enabled": False}, CompactContextSettings(False, 512)),
            ({"max_tokens": 0}, CompactContextSettings(True, 0)),
            ({"max_tokens": 4096}, CompactContextSettings(True, 4096)),
        ):
            with self.subTest(value=value):
                raw["history"]["compact_context"] = value
                self.assertEqual(
                    _parse_project_type("literature", raw).compact_context,
                    expected,
                )

    def test_invalid_definition_values(self):
        for value in (
            None,
            7,
            [],
            {"extra": True},
            {"enabled": 1},
            {"enabled": "true"},
            {"enabled": None},
            {"max_tokens": True},
            {"max_tokens": -1},
            {"max_tokens": 4097},
            {"max_tokens": 1.0},
            {"max_tokens": "512"},
        ):
            with self.subTest(value=value):
                raw = project_type_raw("literature")
                raw["history"]["compact_context"] = value
                with self.assertRaisesRegex(ValueError, "compact_context"):
                    _parse_project_type("literature", raw)


class TestCompactContextSettings(ProjectBehaviorFixture):
    """Check persisted sparse overrides, older callers and restore."""

    def test_save_reopen_restore_and_legacy_editor(self):
        from kilin.project_behavior import (
            PROJECT_BEHAVIOR_FILE,
            effective_project_type,
            project_behavior_settings,
            save_project_behavior,
        )

        initial = project_behavior_settings(self.first)
        values = deepcopy(initial["global"]["values"])
        values["history"]["compact_context"]["enabled"] = False
        save_project_behavior(self.first, "global", values)
        path = self.first / PROJECT_BEHAVIOR_FILE
        saved = json.loads(path.read_text())
        self.assertEqual(
            saved["global"]["history"],
            {
                "compact_context": {"enabled": False},
            },
        )
        self.assertEqual(
            effective_project_type(self.first).compact_context,
            CompactContextSettings(False, 512),
        )
        self.save_global(history={"recent_turns": 4})
        self.assertEqual(
            effective_project_type(self.first).compact_context,
            CompactContextSettings(False, 512),
        )
        self.save_global(
            history={
                "recent_turns": 4,
                "compact_context": {"max_tokens": 0},
            }
        )
        self.assertEqual(
            effective_project_type(self.first).compact_context,
            CompactContextSettings(False, 0),
        )
        self.assertEqual(
            effective_project_type(self.second).compact_context,
            CompactContextSettings(True, 512),
        )
        save_project_behavior(
            self.first, "global", initial["global"]["defaults"]
        )
        self.assertEqual(
            effective_project_type(self.first).compact_context,
            CompactContextSettings(True, 512),
        )
        self.assertEqual(json.loads(path.read_text())["global"], {})

    def test_invalid_save_and_sparse_overrides(self):
        from kilin.project_behavior import (
            PROJECT_BEHAVIOR_FILE,
            effective_project_type,
        )

        for value in (
            {"enabled": 1},
            {"max_tokens": False},
            {"max_tokens": -1},
            {"max_tokens": 4097},
            {"unrecognized": True},
            None,
            [],
        ):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "compact_context"):
                    self.save_global(
                        history={
                            "recent_turns": 2,
                            "compact_context": value,
                        }
                    )
        self.save_global(
            history={
                "recent_turns": 2,
                "compact_context": {"enabled": False},
            }
        )
        path = self.first / PROJECT_BEHAVIOR_FILE
        saved = json.loads(path.read_text())
        for value in (
            {"max_tokens": True},
            {"enabled": None},
            {"extra": 1},
            [],
        ):
            with self.subTest(value=value):
                saved["global"]["history"]["compact_context"] = value
                path.write_text(json.dumps(saved))
                with self.assertRaisesRegex(ValueError, "compact_context"):
                    effective_project_type(self.first)
