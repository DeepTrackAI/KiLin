"""Test the records of what each document states, without a model."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import re
import unittest

from kilin.tools._shared.document_notes import NOTHING
from kilin.tools.find_fact._record import (
    DocumentRecord, Finding, coverage_rule, findings_prompt, limit_findings,
    only_remarks, record_summary, record_text,
)


def _record(lines, texts=(), name="organ.md", passages=1, read=1):
    """Return the record of a document with these reported lines."""

    record = DocumentRecord(name, passages=passages, read=read)
    record.add(lines, dict(enumerate(
        texts or ["A text without any detail."] * 9, start=1)))
    return record


def _several(whole, partly):
    """Return records of documents read completely, and in part."""

    return [
        DocumentRecord(f"{kind}{number}.md", passages=4, read=read)
        for kind, count, read in (("whole", whole, 4), ("part", partly, 1))
        for number in range(1, count + 1)
    ]


class TestFindingsPrompt(unittest.TestCase):

    def test_notes_on_a_part(self) -> None:
        """Ask for the facts, and for nothing that is absent."""

        system, prompt = findings_prompt(
            "How many pipes does the organ have?", "organ.md", 2, 5,
            [(7, " It has 900 pipes. "), (8, "They are of tin.")],
        )
        self.assertIn("You do not answer the question yet", system)
        self.assertIn("Question: How many pipes does the organ have?", prompt)
        self.assertIn("part 2 of 5 of organ.md", prompt)
        self.assertIn("\n\n[7] It has 900 pipes.\n\n[8] They are of tin.\n\n",
                      prompt)
        self.assertIn("each ending with its passage number", prompt)
        self.assertIn("Write no note about what this part does not say",
                      prompt)
        self.assertTrue(prompt.endswith(f"\n{NOTHING}"))

    def test_no_number_that_is_not_in_the_part(self) -> None:
        """A small model that copies the one of the example cites a passage."""

        _, prompt = findings_prompt(
            "How many pipes?", "organ.md", 1, 1,
            [(30, "It has 900 pipes."), (31, "They are of tin.")])
        self.assertEqual(re.findall(r"\[\d+\]", prompt),
                         ["[30]", "[31]", "[30]"])


class TestDocumentRecord(unittest.TestCase):

    def test_begins_with_nothing_found(self) -> None:
        """What may be said then depends on how much was read."""

        record = DocumentRecord("organ.md", passages=8)
        self.assertEqual(record.findings, [])
        self.assertFalse(record.complete)
        record.read = 8
        self.assertTrue(record.complete)

    def test_one_place_for_each_thing(self) -> None:
        """Findings about the same thing stand together, others apart."""

        record = _record([
            "- pipes: 900 [1]", "- wind pressure: 80 mm [2]",
            "- Pipes: 640 before the repair [3]",
            "- wind pressure: 80 mm. [5]",
        ])
        self.assertEqual([finding.line() for finding in record.findings], [
            "- pipes: 900 [1]", "- Pipes: 640 before the repair [3]",
            "- wind pressure: 80 mm [2, 5]",
        ])

    def test_another_value_replaces_nothing(self) -> None:
        """A document that contradicts itself keeps both values."""

        record = _record(["- pipes: 900 [1]", "- pipes: 940 [2]",
                          "- pipes: < 900 [3]", "- pipes: 900 [4]"])
        self.assertEqual([f.statement for f in record.findings],
                         ["900", "940", "< 900"])
        self.assertEqual(record.findings[0].citations, {1, 4})

    def test_a_remark_is_no_finding(self) -> None:
        """What a part does not state changes nothing in the record."""

        text = "List of figures. 1 The case. 2 The bellows of the organ."
        remarks = (
            "- wind pressure: not specified [1]",
            "- cost of the work: not reported [1]",
            "- number of pipes: not given in this part [1]",
            "- The text does not mention who tuned the organ [1]",
            "- year of the last tuning: no information [1]",
            "- number of stops: unspecified [1]",
            "- tuning pitch: n/a [1]",
            "- length of the pipes: \u2013 [1]",
            "- name of the builder: the passage doesn't provide it [1]",
            "- The document does not explicitly state the cost [1]",
            "- number of visitors: the part says nothing about visitors [1]",
            "- date of the move: the passage gives no date [1]",
            "- not stated: weight of the bells [1]",
            "- The text discusses bellows, but does not mention pipes [1]",
            "- The number of stops is mentioned but not specified [1]",
            "- number of stops: NOTHING [1]",
            "- number of stops: not found. [1]",
            "- The part does not contain any information on the stops [1]",
            "- There is no reference to the builder [1]",
            "- Nothing in this part is relevant to the question [1]",
        )
        for line in remarks:
            with self.subTest(line=line):
                record = _record(["- pipes: 900 [2]", line], [text, "900"])
                self.assertEqual([f.line() for f in record.findings],
                                 ["- pipes: 900 [2]"])
                self.assertEqual(record.remarks, 1)

    def test_what_the_document_says_is_missing(self) -> None:
        """A remark stays if a cited passage says so itself."""

        for text, line in (
            ("The original pitch is not known.", "original pitch: not stated"),
            ("The parish did not state what the work cost.",
             "cost of the work: not stated by the parish"),
            ("The contract does not name the builder.",
             "name of the builder: not mentioned in the contract"),
            ("It rains. No reason was given for the lower pitch.",
             "reason for the lower pitch: not given"),
            ("The weight of the case is unknown.",
             "weight of the case: not reported"),
            ("The tuner wasn't named.", "name of the tuner: not mentioned"),
            ("The minutes lack a list of donors.",
             "not listed: the donors in the minutes"),
        ):
            with self.subTest(line=line):
                record = _record([f"- {line} [1]"], [text])
                self.assertEqual([f.line() for f in record.findings],
                                 [f"- {line} [1]"])
        # A negative sentence about something else does not say so, also if
        # it has one of the words.
        for text in (
            "The bellows were not repaired. The case is of oak.",
            "The case was not moved.",
        ):
            self.assertFalse(_record(
                ["- weight and height of the case: not reported [1]"], [text],
            ).findings)

    def test_the_example_of_the_prompt_is_no_finding(self) -> None:
        """The smallest models copy it, whatever the part is about."""

        line = "- The software was written in Python 3.11 [1]"
        self.assertIn(line, findings_prompt("Why?", "a.md", 1, 1,
                                            [(1, "Tin.")])[1])
        record = _record([line], ["The pipes are of tin."])
        self.assertEqual((record.findings, record.remarks), ([], 1))
        self.assertEqual([f.line() for f in _record(
            [line], ["The scripts were written in Python 3.11, a software "
                     "that is free."]).findings], [line])

    def test_facts_in_negative_words_stay(self) -> None:
        """"Not painted" is a fact, and so is "none"."""

        for line in (
            "pedal pipes: not treated against beetles",
            "leaks after the repair: none",
            "tuning in winter: never done",
            "serial number of the blower: missing on its plate",
            "The wind chest was not opened",
            "visitors on the gallery: not allowed during the work",
            "old varnish: could not be removed",
            "metal of the old pipes: an unspecified alloy with much lead",
            "temperature in the tower: -4 degrees",
            "alloy of the pipes: does not contain antimony",
            "The contract does not include the tuning",
            "pitch: measured with no reference pipe",
            "Nothing in the tower was moved",
        ):
            with self.subTest(line=line):
                self.assertEqual(
                    [f.line() for f in _record([f"- {line} [1]"]).findings],
                    [f"- {line} [1]"])

    def test_only_the_remark_leaves_a_line(self) -> None:
        """The fact beside it stays."""

        for line, kept in (
            ("pipes: 900, but the weight is not given", "pipes: 900"),
            ("pipes: 900, number of stops not specified", "pipes: 900"),
            ("pipes: 900; the weight is not reported", "pipes: 900"),
            ("pipes: not given for the pedal, but 640 for the swell",
             "pipes: 640 for the swell"),
            ("The text mentions 640 pipes, but does not state their weight",
             "The text mentions 640 pipes"),
        ):
            with self.subTest(line=line):
                record = _record([f"- {line} [1]"])
                self.assertEqual([f.line() for f in record.findings],
                                 [f"- {kept} [1]"])

    def test_forms_of_a_line(self) -> None:
        """Read the subject also when a model writes it in another form."""

        for line, about, statement in (
            ("- **pipes:** 900 [2]", "pipes", "900"),
            ("- **pipes**: 900 [2]", "pipes", "900"),
            ("- 900 pipes of tin [2]", "", "900 pipes of tin"),
            ("- The organ was sold: a museum bought it [2]",
             "The organ was sold", "a museum bought it"),
            ("- After the fire of 1911, in which the old organ burnt, the "
             "parish wrote to four builders and asked them for their plans: "
             "two answered [2]", "",
             "After the fire of 1911, in which the old organ burnt, the "
             "parish wrote to four builders and asked them for their plans: "
             "two answered"),
            ("- ratio of tin to lead: 3:1 [2]", "ratio of tin to lead", "3:1"),
            ("- After the repair [1], it has: 900 pipes [2]", "",
             "After the repair [1], it has: 900 pipes"),
            ("- pipes: 900 [2].", "pipes", "900"),
        ):
            with self.subTest(line=line):
                self.assertEqual(_record([line]).findings,
                                 [Finding(about, statement, frozenset({2}))])

    def test_citations_between_the_words(self) -> None:
        """They stay there and count as cited."""

        record = _record(["- pipes: 640 [1], later 900 [2], [4]"])
        finding, = record.findings
        self.assertEqual(finding.line(), "- pipes: 640 [1], later 900 [2, 4]")
        self.assertEqual(finding.cited, {1, 2, 4})
        # Without any at the end, all stand between the words.
        finding, = _record(["- In [3], the organ has 900 pipes"]).findings
        self.assertEqual(finding.cited, {3})
        self.assertEqual(finding.line(),
                         "- In [3], the organ has 900 pipes [3]")


    def test_passage_next_to_the_right_one(self) -> None:
        """The number is corrected by what is stated, not by the subject."""

        texts = (
            "The software for the filtering, the alignment and the analysis "
            "of the images is described below.",
            "Everything was calculated in OCTAVE, with a macro for sheets.",
            "The exposure time was 37 ms for the red light.",
            "Two cracks in the crown of the bell were welded in spring.",
        )
        for line, corrected in (
            # The first passage has only the words of the question.
            ("software for the filtering and analysis of the images: OCTAVE "
             "[2]", None),
            ("software for the filtering, alignment and analysis of the "
             "images: a macro for sheets of the library [2]", None),
            ("exposure time for the red light: 37 ms [3]", None),
            ("exposure time for the red light: 37 ms [2, 4]", None),
            ("exposure time for the red light: 37 ms [2]",
             "exposure time for the red light: 37 ms [3]"),
            ("repair of the bell: two cracks in the crown welded [3]",
             "repair of the bell: two cracks in the crown welded [4]"),
            ("In [3], two cracks in the crown of the bell were welded",
             "In [4], two cracks in the crown of the bell were welded [4]"),
        ):
            with self.subTest(line=line):
                record = _record([f"- {line}"], texts)
                self.assertEqual([f.line() for f in record.findings],
                                 [f"- {corrected or line}"])
                self.assertEqual(record.moved, corrected is not None)


class TestOnlyRemarks(unittest.TestCase):

    def test_nothing_to_note_in_other_words(self) -> None:
        """Models of every size write this, often with an invalid range."""

        for reply in (
            NOTHING,
            "- The number of pipes is not mentioned in this part [12-30].",
            "- No information on the pipes is given in this section [12-30]",
            "- pipes: not stated\n- wind pressure: not stated",
            "**Pipes:** NOTHING\n\n**Wind pressure:** NOTHING",
            "The part does not state how many pipes there are. NOTHING",
            "- The text describes the case, but does not mention its pipes",
            "- The document does not contain information about the tuning.",
            "The passages don't include any specific details of the pipes.",
            "- There is no reference to the pipes in this part [12-30]",
            "Nothing in this part is relevant to the question.",
            "This part has nothing relevant.",
        ):
            with self.subTest(reply=reply):
                self.assertTrue(only_remarks(reply))

    def test_something_to_note(self) -> None:
        """It must not disappear without a word if its passage is wrong."""

        for reply in (
            "",
            "---",
            "- The organ has 900 pipes [12-30]",
            "- pipes: 900\n- wind pressure: not stated",
            "- pipes: 900, but the wind pressure is not given [12-30]",
            "The text mentions 900 pipes, but does not say where they are.",
            # In negative words, a document can state all of these.
            "- The pipes were not painted [12-30]",
            "- No leaks were reported after the repair [12-30]",
            "- The age of the bellows could not be determined [12-30]",
            "- The alloy does not contain antimony [12-30]",
            "- Nothing was changed on the case [12-30]",
            "- stops: none [12-30]",
        ):
            with self.subTest(reply=reply):
                self.assertFalse(only_remarks(reply))


class TestRecordText(unittest.TestCase):

    def test_documents_without_a_finding_share_a_line(self) -> None:
        """Findings stand by document; the others are only named."""

        records = [
            _record([], name="a.md"),
            _record(["- pipes: 900 [2]", "- stops: 14 [3]"], name="b.md"),
            _record(["- pipes: not stated [1]"], name="c.md"),
            _record([], name="d.md", read=0),
        ]
        self.assertEqual(record_text(records), (
            "b.md:\n- pipes: 900 [2]\n- stops: 14 [3]\n\n"
            "Nothing was found in a.md and c.md.\n\nNot read: d.md."
        ))
        self.assertEqual(record_summary(records), {
            "documents": 4, "with_findings": 1, "read_completely": 3,
            "findings": 2, "remarks": 1, "moved_citations": 0,
            "left_out": 0,
        })

    def test_many_documents_are_counted(self) -> None:
        """A long list of names helps nobody."""

        for count, expected in ((30, "part29.md and part30.md."),
                                (31, "Nothing was found in 31 documents.")):
            with self.subTest(count=count):
                self.assertTrue(
                    record_text(_several(0, count)).endswith(expected))

    def test_places_of_the_passages(self) -> None:
        """Every passage that a line cites gets its place."""

        text = record_text(
            [_record(["- pipes: 640 [1], later 900 [2]"])],
            lambda numbers: f" (from {sorted(numbers)})",
        )
        self.assertEqual(
            text, "organ.md:\n- pipes: 640 [1], later 900 [2] (from [1, 2])")


class TestLimitFindings(unittest.TestCase):

    def _records(self) -> list[DocumentRecord]:
        """Return the records of three files, read completely."""

        return [
            _record(["- pipes: 900 [1]", "- pipes: 940 [2, 5]",
                     "- stops: 14 [3]"], name="a.md"),
            _record(["- pipes: 640 [4]"], name="b.md"),
            _record([], name="c.md"),
        ]

    @staticmethod
    def _size(finding: Finding) -> int:
        """Measure a finding in characters of its line."""

        return len(finding.line())

    def test_all_that_fit_stay(self) -> None:
        """Change nothing, whatever the ranking says."""

        records = self._records()
        size = sum(self._size(finding) for record in records
                   for finding in record.findings)
        limit_findings(records, size, [], self._size)
        self.assertEqual(record_text(records), record_text(self._records()))
        self.assertEqual(record_summary(records)["left_out"], 0)
        self.assertTrue(all(record.complete for record in records))

    def test_the_best_ranked_ones_stay(self) -> None:
        """A finding counts by the best of its passages."""

        records = self._records()
        # Two lines fit. The second finding is from passages 2 and 5, and 5
        # is ranked best.
        limit_findings(records, 40, [5, 3, 4, 1], self._size)
        self.assertEqual(record_text(records), (
            "a.md:\n- pipes: 940 [2, 5]\n- stops: 14 [3]\n\n"
            "Nothing was found in c.md.\n\n"
            "Something was found in b.md, but it does not fit here."
        ))
        self.assertEqual([record.complete for record in records],
                         [False, False, True])
        rule = coverage_rule(records)
        self.assertIn("does not cover every passage of a.md and b.md", rule)
        self.assertIn("every passage of c.md was read", rule)
        self.assertEqual(record_summary(records)["left_out"], 2)

    def test_passages_without_a_place_are_last(self) -> None:
        """In a tie, the first ones of the reading order stay."""

        records = self._records()
        limit_findings(records, 40, [4], self._size)
        self.assertEqual(
            [f.line() for record in records for f in record.findings],
            ["- pipes: 900 [1]", "- pipes: 640 [4]"])


class TestCoverageRule(unittest.TestCase):

    def test_what_may_be_called_absent(self) -> None:
        """Only a document that was read completely "does not state" it."""

        absent = "say plainly that it is not stated there"
        unknown = "not found in the passages read"
        for whole, partly, expected, both in (
            (1, 0, "Every passage of whole1.md was read.", False),
            (3, 0, "Every passage of these documents was read.", False),
            (0, 1, "does not cover every passage of part1.md.", False),
            (0, 3, "does not cover every passage of these documents.", False),
            (2, 1, "But every passage of whole1.md and whole2.md was read",
             True),
            (1, 12, "does not cover every passage of the other documents.",
             True),
            (12, 1, "But every passage of the other documents was read",
             True),
            (12, 12, "does not cover every passage of these documents.",
             False),
        ):
            with self.subTest(whole=whole, partly=partly):
                rule = coverage_rule(_several(whole, partly))
                self.assertIn(expected, rule)
                self.assertEqual(absent in rule, not partly)
                self.assertEqual(unknown in rule, bool(partly))
                self.assertEqual(
                    "say plainly what is not stated there" in rule, both)


if __name__ == "__main__":
    unittest.main()
