"""Validate historical profiles across the PDF OCR schema extension.

Use real recorded engine histories with model-free fixtures. A historical
reference lacks the OCR field in both the trace and the saved profile.
Validation must preserve that reference without accepting unrelated edits.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from configparser import ConfigParser
import json
import unittest

from kilin._trace_configuration import CONFIGURATION_EVENT
from tests.kilin.system_testing._replay_support import (
    ExperimentFixture,
    _snapshot,
)


class TestHistoricalOcrProfile(ExperimentFixture):
    """Keep the OCR compatibility exception limited to historical inputs."""

    def setUp(self):
        super().setUp()
        self.engine.close()
        self.assertValid()
        self.profile_path = self.root / "profile.ini"
        self.trace_path = self.root / "logs/traces/project.json"

    def _read_profile(self):
        parser = ConfigParser(interpolation=None)
        with self.profile_path.open(encoding="utf-8") as stream:
            parser.read_file(stream)
        return parser

    def _write_profile(self, parser):
        with self.profile_path.open("w", encoding="utf-8") as stream:
            parser.write(stream)

    def _set_ocr(self, mode):
        parser = self._read_profile()
        if not parser.has_section("pdf"):
            parser.add_section("pdf")
        parser.set("pdf", "ocr_mode", mode)
        self._write_profile(parser)

    def _make_historical(self):
        # The fixture has one opening and therefore one complete profile
        # observation, with no later compact configuration references.
        payload = json.loads(self.trace_path.read_text(encoding="utf-8"))
        nodes = [node for session in payload["sessions"].values()
                 for node in session.get("operations", {}).values()
                 if node["event"]["event_type"] == CONFIGURATION_EVENT]
        self.assertEqual(len(nodes), 1)
        self.assertEqual(nodes[0]["details"]["profile"].pop("ocr_mode"),
                         "auto")
        self.trace_path.write_text(json.dumps(payload), encoding="utf-8")
        parser = self._read_profile()
        self.assertEqual(parser.get("pdf", "ocr_mode"), "auto")
        self.assertTrue(parser.remove_section("pdf"))
        self._write_profile(parser)

    def _assert_invalid_profile(self):
        before = _snapshot(self.root)
        report = self.experiment.validate()
        self.assertFalse(report.valid)
        self.assertIn("configuration.state", {i.code for i in report.issues})
        self.assertTrue(any(
            issue.message == "Saved profile differs from the last recorded "
                             "profile."
            for issue in report.issues
        ), report.issues)
        self.assertEqual(before, _snapshot(self.root))

    def test_historical_profile_is_accepted_without_mutation(self):
        self._make_historical()
        before = _snapshot(self.root)
        report = self.assertValid()
        profiles = [event.details["profile"] for event in report.events
                    if event.event_type == CONFIGURATION_EVENT]
        self.assertEqual(len(profiles), 1)
        self.assertNotIn("ocr_mode", profiles[0])
        self.assertEqual(before, _snapshot(self.root))

    def test_historical_profile_replays_with_current_defaults(self):
        self._make_historical()
        before = _snapshot(self.root)
        result = self.experiment.replay()
        self.assertTrue(result.validation.valid, result.validation.issues)
        profiles = [event.details["profile"]
                    for event in result.validation.events
                    if event.event_type == CONFIGURATION_EVENT]
        self.assertEqual(len(profiles), 1)
        self.assertEqual(profiles[0]["ocr_mode"], "auto")
        self.assertEqual(before, _snapshot(self.root))

    def test_historical_profile_rejects_unrecorded_ocr(self):
        self._make_historical()
        for mode in ("auto", "off", "force"):
            with self.subTest(mode=mode):
                self._set_ocr(mode)
                self._assert_invalid_profile()

    def test_historical_profile_rejects_other_setting_change(self):
        self._make_historical()
        parser = self._read_profile()
        value = parser.getint("project", "max_file_bytes")
        parser.set("project", "max_file_bytes", str(value + 1))
        self._write_profile(parser)
        self._assert_invalid_profile()

    def test_current_profile_is_accepted_without_mutation(self):
        before = _snapshot(self.root)
        report = self.assertValid()
        profiles = [event.details["profile"] for event in report.events
                    if event.event_type == CONFIGURATION_EVENT]
        self.assertEqual(len(profiles), 1)
        self.assertEqual(profiles[0]["ocr_mode"], "auto")
        self.assertEqual(before, _snapshot(self.root))

    def test_current_profile_rejects_changed_ocr(self):
        self._set_ocr("off")
        self._assert_invalid_profile()


if __name__ == "__main__":
    unittest.main()
