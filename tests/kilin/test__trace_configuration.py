"""Preserve exact configuration content when its observed path changes."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from copy import deepcopy
import json
import unittest

from kilin._trace_configuration import (
    CONFIGURATION_CONTENT_REFERENCE,
    configuration_content_bytes,
    configuration_content_reference,
    resolve_configuration_reference,
)
from kilin._trace_snapshots import snapshot_bytes
from tests.kilin.test_trace_logging__configuration import _configuration


class TestConfigurationContent(unittest.TestCase):
    """Check exact path reconstruction and narrow content extraction."""

    def test_only_behavior_project_is_excluded(self):
        original = _configuration("C:\\workspace\\old")
        original["extra"] = {"project": "separate", "unknown": [1, True, 1.0]}
        before = deepcopy(original)
        encoded = configuration_content_bytes(original)
        expected = deepcopy(original)
        expected["behavior"].pop("project")
        self.assertEqual(json.loads(encoded), expected)
        moved = deepcopy(original)
        moved["behavior"]["project"] = "../KíLín new"
        self.assertEqual(encoded, configuration_content_bytes(moved))
        self.assertNotEqual(snapshot_bytes(original),
                            snapshot_bytes(moved))
        moved["extra"]["project"] = "changed"
        self.assertNotEqual(encoded, configuration_content_bytes(moved))
        self.assertEqual(original, before)

    def test_current_path_value_and_json_types_round_trip(self):
        full = _configuration("original")
        before = deepcopy(full)
        encoded = configuration_content_bytes(full)
        paths = (None, "", "../KíLín/../copy", "C:\\work\\copy",
                 1, 1.0, True, {"unknown": [None, False, 1.0]})
        for project in paths:
            with self.subTest(project=project):
                reference = configuration_content_reference(2, encoded,
                                                            project)
                result = resolve_configuration_reference(reference, 3,
                                                         (2, full))
                expected = deepcopy(full)
                expected["behavior"]["project"] = project
                self.assertEqual(snapshot_bytes(result),
                                 snapshot_bytes(expected))
                self.assertIsNot(result["behavior"], full["behavior"])
                if isinstance(project, dict):
                    self.assertIsNot(reference["project"], project)
                    self.assertIsNot(result["behavior"]["project"],
                                     reference["project"])
        self.assertEqual(full, before)

    def test_obsolete_reference_cannot_be_resolved(self):
        full = _configuration("original")
        reference = {"configuration_reference": {
            "sequence": 1, "sha256": "0" * 64,
        }}
        with self.assertRaises(ValueError):
            resolve_configuration_reference(reference, 2, (1, full))
        with self.assertRaises(ValueError):
            configuration_content_bytes(reference)

    def test_missing_or_incomplete_content_is_rejected(self):
        full = _configuration("original")
        missing = deepcopy(full)
        missing["behavior"].pop("project")
        wrong_type = deepcopy(full)
        wrong_type["behavior"] = []
        incomplete = deepcopy(full)
        incomplete.pop("tools")
        compact = configuration_content_reference(
            1, configuration_content_bytes(full), "moved",
        )
        mixed = {**full, **compact}
        for data in (missing, wrong_type, incomplete, compact, mixed):
            with self.subTest(data=data):
                with self.assertRaises(ValueError):
                    configuration_content_bytes(data)
        self.assertEqual(set(compact),
                         {CONFIGURATION_CONTENT_REFERENCE, "project"})


if __name__ == "__main__":
    unittest.main()
