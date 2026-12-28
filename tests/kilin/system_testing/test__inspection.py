"""Tell a tail of commands that only look from one that changes something."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
from types import SimpleNamespace
import unittest

from kilin.system_testing._inspection import inspection_suffix, note_inspection
from tests.kilin.system_testing._analysis_support import recording


class TestInspection(unittest.TestCase):
    """Recognize a tail of commands that only look."""

    def setUp(self):
        self.original = Path("010_original")
        self.base = ["create_project", "ask", "close_project"]
        self.tail = ["open_project", "select_conversation", "close_project"]

    def test_invalid_and_incomplete_tails(self):
        for tail, valid in [(self.tail, False), (self.tail[:-1], True),
                            (["select_conversation"], True),
                            (["open_project", "add_sources",
                              "close_project"], True)]:
            with self.subTest(tail=tail, valid=valid):
                report = recording(self.original, self.base + tail,
                                   valid=valid)
                self.assertIsNone(inspection_suffix(report, 3))
        report = recording(self.original, self.base + self.tail)
        report.operations[-1].status = "failed"
        self.assertIsNone(inspection_suffix(report, 3))

    def test_relocation_not_inspection(self):
        report = recording(self.original, self.base + self.tail)
        report.operations[3].request["relocation"] = {}
        self.assertIsNone(inspection_suffix(report, 3))

    def test_source_change_notice(self):
        report = recording(self.original, self.base + self.tail)
        notice = SimpleNamespace(sequence=4,
                                 event_type="gui.sources.changes.found",
                                 details=dict(added=[], changed=[],
                                              deleted=[], edited=[]))
        report.events.append(notice)
        self.assertIsNotNone(inspection_suffix(report, 3))
        notice.details["added"] = ["extra.txt"]
        self.assertIsNone(inspection_suffix(report, 3))
        notice.details = {}
        self.assertIsNone(inspection_suffix(report, 3))

    def test_strict_alignment_preserved(self):
        report = recording(self.original, self.base + self.tail)
        alignment = dict(status="diverged", matched_operations=3,
                         reason="Recorded command counts differ.",
                         original_unmatched=[{"sequence": i}
                                             for i in (4, 5, 6)],
                         replayed_unmatched=[])
        data = dict(alignment=alignment,
                    original=dict(valid=True, operations=self.base+self.tail,
                                  event_count=6),
                    replayed=dict(valid=True, operations=self.base))
        self.assertEqual(note_inspection(data, report)["status"],
                         "inspection_only")
        self.assertEqual(alignment["status"], "diverged")
        data["original"]["event_count"] = 7
        self.assertIsNone(note_inspection(data, report))
        data["original"]["event_count"] = 6
        alignment["replayed_unmatched"] = [{"sequence": 4}]
        self.assertIsNone(note_inspection(data, report))
        alignment["replayed_unmatched"] = []
        alignment["reason"] = "Different command."
        self.assertIsNone(note_inspection(data, report))
