"""Compare the receipt of a replay with the recordings that it names.

A receipt counts the events and commands of a recording. This part has to end
with a closed project, and has to be the same as at the time of the replay.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from kilin.system_testing.reference import _prefix_digest
from kilin.system_testing.replay_management import (
    REPLAY_RECEIPT_FORMAT_VERSION, _write_receipt, execution_provenance,
    reference_execution_match,
)
from tests.kilin.system_testing._analysis_support import recording

_BASE = ["create_project", "ask", "close_project"]
_TAIL = ["open_project", "select_conversation", "close_project"]


class TestReplayReceipts(unittest.TestCase):

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.replay = self.root / "010_replay"
        (self.replay / "logs").mkdir(parents=True)
        self.receipt = self.replay / "logs/system_testing_execution.json"
        self.long = recording(self.replay, _BASE + _TAIL)

    def _part(self, events=3, operations=3, digest=None):
        """Describe the first part of the longer recording."""
        if digest is None:
            digest = _prefix_digest(self.long.events, events) if (
                type(events) is int and 0 < events <= 6) else "0" * 64
        return {"event_count": events, "operation_count": operations,
                "prefix_sha256": digest}

    def _data(self, **changes):
        return {"format_version": REPLAY_RECEIPT_FORMAT_VERSION,
                "status": "completed", "reference": self._part(),
                "replayed": self._part(), **changes}

    def _provenance(self, report=None, **changes):
        self.receipt.unlink(missing_ok=True)
        _write_receipt(self.replay, self._data(**changes))
        return execution_provenance(self.replay, report or self.long)

    def test_part_that_is_still_the_same(self):
        for kinds, additional, match in ((_BASE, 0, "exact"),
                                         (_BASE + _TAIL, 3, "prefix")):
            with self.subTest(kinds=kinds):
                report = recording(self.replay, kinds)
                result = self._provenance(report)
                self.assertEqual(
                    (result["status"], result["additional_events"]),
                    ("recorded", additional))
                self.assertEqual(result["recorded"], self._data())
                self.assertEqual(
                    reference_execution_match(result, report), match)

    def test_part_has_to_end_with_a_closed_project(self):
        for part, status in (
            (self._part(2, 2), "changed"),
            (self._part(4, 4), "changed"),
            # The counts belong to different places.
            (self._part(3, 2), "changed"),
            (self._part(4, 3), "changed"),
            (self._part(2, 3), "changed"),
            (self._part(3, 9), "changed"),
            (self._part(9, 6), "changed"),
            (self._part(digest="0" * 64), "changed"),
            (self._part(0, 3), "error"),
            (self._part(True, 3), "error"),
            (self._part(3, "3"), "error"),
            ({"event_count": 3}, "error"),
        ):
            with self.subTest(part=part):
                self.assertEqual(
                    self._provenance(replayed=part)["status"], status)
                self.assertEqual(reference_execution_match(
                    {"status": "recorded", "recorded": {"reference": part}},
                    self.long), status)

    def test_recordings_that_cannot_be_compared(self):
        invalid = recording(self.replay, _BASE, valid=False)
        result = self._provenance(invalid)
        self.assertEqual(result, {"status": "not_validated",
                                  "recorded": self._data()})
        for provenance, report in ((result, self.long),
                                   ({"status": "recorded"}, invalid),
                                   ({"status": "unavailable"}, self.long)):
            self.assertEqual(reference_execution_match(provenance, report),
                             "unavailable")
        other = recording(self.root / "020_replay", _BASE)
        self.assertEqual(self._provenance(other), {
            "status": "error",
            "message": "Validation describes another workspace."})

    def test_damaged_receipt(self):
        intervention = {"field": "interaction.diagnostic", "sequence": 2,
                        "original": [], "replayed": {}}
        diagnostic = {"interaction_policy": "diagnostic"}
        self.assertEqual(self._provenance(
            **diagnostic, diagnostic_interventions=[intervention])["status"],
            "recorded")
        for changes, reason in (
            ({"format_version": 99}, "Invalid execution receipt format."),
            ({"format_version": True}, "Invalid execution receipt format."),
            ({"status": "started"}, "Invalid execution receipt format."),
            ({"interaction_policy": "loose"}, "interaction policy"),
            (diagnostic, "Invalid diagnostic intervention record."),
            ({"diagnostic_interventions": [intervention]},
             "Invalid diagnostic intervention record."),
            ({**diagnostic, "diagnostic_interventions": [
                {**intervention, "sequence": 0}]},
             "Invalid diagnostic intervention record."),
        ):
            with self.subTest(changes=changes):
                result = self._provenance(**changes)
                self.assertEqual(result["status"], "error")
                self.assertIn(reason, result["message"])
        self.receipt.write_text("{", encoding="utf-8")
        self.assertEqual(execution_provenance(
            self.replay, self.long)["status"], "error")

    def test_receipt_is_written_once(self):
        _write_receipt(self.replay, self._data())
        before = self.receipt.read_bytes()
        with self.assertRaises(FileExistsError):
            _write_receipt(self.replay, self._data(status="other"))
        self.assertEqual(self.receipt.read_bytes(), before)
        with self.assertRaises(ValueError):
            _write_receipt(self.replay, {"value": float("nan")})
        self.assertEqual(json.loads(before), self._data())
        self.assertEqual(list(self.receipt.parent.iterdir()), [self.receipt])


if __name__ == "__main__":
    unittest.main()
