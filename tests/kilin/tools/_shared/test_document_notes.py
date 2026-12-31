"""Test shared document-reading helpers independently of executable tools.

The shared notes service groups passages, validates citations and
calls a fake model without needing a running backend.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from kilin._model_completion import IncompleteModelResponse
from kilin.chunking import Chunk
from kilin.tools._shared.document_notes import (
    NOTHING,
    clean_notes,
    notes_prompt,
    page_citations,
    place_notes,
    plan_parts,
    quote_citations,
    source_coordinates,
    take_notes,
)


class TestDocumentNotes(unittest.TestCase):
    """Exercise shared note-taking with deterministic synthetic data."""

    @staticmethod
    def _chunk(number: int, text: str) -> Chunk:
        """Construct one source passage.

        Parameters
        ----------
        number: int
            Stable passage identifier.
        text: str
            Passage text.

        Returns
        -------
        Chunk
            Source fragment with deterministic metadata.

        """

        return Chunk(
            identifier=str(number), path=Path("paper.md"), text=text,
            start_line=number, end_line=number, kind="markdown",
            symbol=None, section=None,
        )

    def test_plan_parts_preserves_all_passages(self) -> None:
        """Keep consecutive source order and assign no passage twice.

        """

        chunks = [self._chunk(i, "many text words " * 5)
                  for i in range(4)]
        parts = plan_parts(chunks, 8)
        self.assertEqual([i for part in parts for i in part], list(range(4)))
        self.assertEqual(plan_parts([], 100), [])

    def test_note_prompts_keep_original_passage_numbers(self) -> None:
        """Prompts keep the citation contract across tools.

        """

        system, prompt = notes_prompt(
            "Summarize", "paper.md", 2, 3, [(5, "Physical result.")]
        )
        self.assertIn("short bullet notes", system)
        self.assertIn("part 2 of 3", prompt)
        self.assertIn("[5] Physical result.", prompt)
        self.assertIn(NOTHING, prompt)

    def test_clean_notes_checks_scope_and_sentinel(self) -> None:
        """Discard uncited notes and notes citing the wrong part.

        """

        self.assertEqual(clean_notes(NOTHING, [1, 2]), [])
        self.assertEqual(
            clean_notes(
                "- Fact [2]\n- Fake [3]\n- No citation\n- Both [1, 2]",
                [1, 2],
            ),
            ["- Fact [2]", "- Both [1, 2]"],
        )

    def test_ranges_in_notes_are_checked_against_part(self) -> None:
        """Accept supported ranges and reject partly unsupported ones.

        """

        reply = "- Supported [1-2]\n- Wrong [1, 3-9]"
        self.assertEqual(clean_notes(reply, [1, 2]), ["- Supported [1-2]"])

    def test_quote_citations_move_to_the_passage_with_the_quote(self) -> None:
        """Cite the one given passage that contains a quoted phrase.

        """

        passages = {
            1: "BRAPH is a graph theory software.",
            10: "It provides a clear modular\nstruc- ture for new objects.",
            12: "Results in patients with MCI.",
        }
        answer, counts = quote_citations(
            'It has a "clear modular structure" [1]. It is software [1].',
            passages,
        )

        self.assertEqual(
            answer,
            'It has a "clear modular structure" [10]. It is software [1].',
        )
        self.assertEqual(counts, {"moved": 1, "unplaced": 0})

    def test_quote_citations_leave_supported_or_unclear_quotes(self) -> None:
        """Change nothing when the cited passage, or no single one, fits.

        """

        passages = {1: "one two three four", 2: "one two three five"}
        cases = (
            ('Says “two three four” [1].', {"moved": 0, "unplaced": 0}),
            ('Says "one two three" [9].', {"moved": 0, "unplaced": 0}),
            ('Says "six seven eight" [1].', {"moved": 0, "unplaced": 1}),
            ('Says "BRAPH" [2].', {"moved": 0, "unplaced": 0}),
            ('Says "two three four" [2] and [1].',
             {"moved": 0, "unplaced": 0}),
        )
        for text, counts in cases:
            with self.subTest(text=text):
                self.assertEqual(
                    quote_citations(text, passages), (text, counts)
                )

    def test_quote_citations_do_not_rewrite_invalid_ranges(self) -> None:
        """Leave incorrect spans for explicit validation reporting.

        """

        passages = {1: "a clear modular structure"}
        answer = 'It has a "clear modular structure" [1-999999999].'
        self.assertEqual(quote_citations(answer, passages)[0], answer)

    def test_take_notes_uses_fake_model_and_traces_results(self) -> None:
        """Generate cited notes with callbacks and no real model.

        """

        progress, emit = Mock(), Mock()
        context = SimpleNamespace(
            ask_model=Mock(return_value="- Observation [1]"),
            progress=progress,
            trace=SimpleNamespace(include_content=True, emit=emit),
            trace_turn_id="turn-1",
        )
        notes = take_notes(
            "Read a paper", "paper.md", ["Observation"],
            [[0]], context, what="paper",
        )
        self.assertEqual(notes, [(1, ["- Observation [1]"])])
        self.assertEqual(context.ask_model.call_count, 1)
        self.assertIsNone(context.ask_model.call_args.args[-1])
        progress.assert_called_once()
        emit.assert_called_once()
        self.assertEqual(emit.call_args.kwargs["data"]["notes"], 1)
        self.assertIn("raw", emit.call_args.kwargs["data"])

    def test_notes_do_not_receive_behavioral_instructions(self) -> None:
        """Send only the reading prompt.

        With the project instructions in front, a model wrapped the word for
        an empty part in a bullet, and the part was reported as failed.

        """

        question = (
            "What maintenance interval is reported for ALDER in the linked "
            "supplement?"
        )
        text = (
            "CALIBRATION means comparing an instrument to a reference "
            "under stated conditions."
        )
        context = SimpleNamespace(
            instruct=Mock(side_effect=AssertionError("composed notes")),
            ask_model=Mock(return_value=f"- {text} [1]"),
            progress=Mock(),
            trace=SimpleNamespace(include_content=False, emit=Mock()),
            trace_turn_id=None,
        )
        take_notes(question, "background.md", [text], [[0]], context)
        context.instruct.assert_not_called()
        self.assertEqual(
            context.ask_model.call_args.args,
            (*notes_prompt(question, "background.md", 1, 1, [(1, text)]),
             None),
        )

    def test_another_form_of_notes(self) -> None:
        """A caller can ask for them with a prompt of its own."""

        prompts = Mock(return_value=("Task for the model", "Text to read"))
        context = SimpleNamespace(
            ask_model=Mock(return_value="- colour: red [2]"),
            progress=Mock(),
            trace=SimpleNamespace(include_content=False, emit=Mock()),
            trace_turn_id=None,
        )
        notes = take_notes("Which colour?", "paper.md", ["one", "two"],
                           [[0, 1]], context, prompts=prompts)
        self.assertEqual(notes, [(1, ["- colour: red [2]"])])
        prompts.assert_called_once_with(
            "Which colour?", "paper.md", 1, 1, [(1, "one"), (2, "two")])
        context.ask_model.assert_called_once_with(
            "Task for the model", "Text to read", None)

    def test_failed_model_call_is_recorded_without_notes(self) -> None:
        """Record a failed reading part without treating it as empty notes.

        """

        context = SimpleNamespace(
            ask_model=Mock(side_effect=RuntimeError("offline")),
            progress=Mock(),
            trace=SimpleNamespace(include_content=False, emit=Mock()),
            trace_turn_id=None,
        )
        with self.assertRaises(IncompleteModelResponse) as failure:
            take_notes(
                "Summarize", "paper.md", ["Example"], [[0]], context
            )
        self.assertEqual(failure.exception.reason, "model_error")
        context.ask_model.assert_called_once()
        event = context.trace.emit.call_args.kwargs["data"]
        self.assertEqual(event["notes"], 0)
        self.assertNotIn("raw", event)

    def test_sentinel_in_another_form_is_an_empty_part(self) -> None:
        """Accept a bullet, small letters and a full stop: "- Nothing."."""

        replies = ("- NOTHING", NOTHING, "- Nothing", "nothing.",
                   "- NOTHING about ALDER", "Nothing about ALDER is stated.")
        context = SimpleNamespace(
            ask_model=Mock(side_effect=replies),
            progress=Mock(),
            trace=SimpleNamespace(include_content=False, emit=Mock()),
            trace_turn_id=None,
        )
        failures: list[dict[str, object]] = []
        notes = take_notes(
            "What maintenance interval is reported for ALDER in the linked "
            "supplement?", "background.md", ["text"] * len(replies),
            [[index] for index in range(len(replies))], context,
            failures=failures,
        )
        self.assertEqual(notes, [(1, []), (2, []), (3, []), (4, [])])
        self.assertEqual([f["part"] for f in failures], [5, 6])
        self.assertEqual({f["reason"] for f in failures}, {"invalid_output"})

    def test_a_caller_knows_other_words_for_an_empty_part(self) -> None:
        """Such a part counts as read; any other reply is still no use."""

        replies = ("- No colour is given [1-9]", "- The door is red [9]",
                   "- The roof is green [3]", NOTHING)
        context = SimpleNamespace(
            ask_model=Mock(side_effect=replies),
            progress=Mock(),
            trace=SimpleNamespace(include_content=False, emit=Mock()),
            trace_turn_id=None,
        )
        empty = Mock(side_effect=lambda reply: "No colour" in reply)
        failures: list[dict[str, object]] = []
        notes = take_notes(
            "Which colour?", "house.md", ["text"] * len(replies),
            [[index] for index in range(len(replies))], context,
            failures=failures, empty=empty,
        )
        self.assertEqual(notes, [
            (1, []), (3, ["- The roof is green [3]"]), (4, [])])
        self.assertEqual([f["part"] for f in failures], [2])
        # It is not asked about notes that can be used.
        self.assertEqual([call.args for call in empty.call_args_list],
                         [(replies[0],), (replies[1],)])


class TestPagesCitedAsPassages(unittest.TestCase):
    """A scanned document has text on pages 1, 3 and 4 only.

    These are its passages 1, 2 and 3. A model cites the page of a passage
    that it reads alone. Such a note counts for the passage on this page;
    otherwise the question would have no answer.

    """

    PAGES = {
        1: "NATIVE PANEL: LARK-01\n\nThe calibration wavelength is 520 nm.\n\n"
           "This is synthetic test information.",
        3: "SCAN PANEL: ORCHID-17\nExposure time: 37 milliseconds.\n"
           "Synthetic test information.",
        4: "Mixed panel\nMIXED PANEL: IRIS-29\nFrame count: 240.\n"
           "Synthetic test information.",
    }
    EXPOSURE = "- ORCHID-17's exposure time is 37 milliseconds"
    FRAMES = "- Frame count: 240"

    def _take(self, question, part, *replies, pages=None, failures=None):
        """Read passages of the PDF; return their notes and trace data.

        Parameters
        ----------
        question: str
            Question the notes are for.
        part: list[int]
            Indices of the passages, which are read in one part.
        *replies: str | Exception
            What the model answers to each request.
        pages: Sequence[tuple[int, str]] | None, optional
            Page and text of every passage; by default those of the PDF.
        failures: list[dict[str, object]] | None, optional
            Collects the part if it fails.

        Returns
        -------
        tuple[list[str], dict[str, object], str]
            Notes without their source coordinates, the data of the last
            traced event, and the last prompt.

        """

        passages = [
            Chunk(
                identifier=str(page), path=Path("ocr_pages.pdf"), text=text,
                start_line=1, end_line=1 + text.count("\n"), kind="pdf_page",
                symbol=None, section=f"Page {page}",
            )
            for page, text in pages or self.PAGES.items()
        ]
        context = SimpleNamespace(
            ask_model=Mock(side_effect=replies), progress=Mock(),
            trace=SimpleNamespace(include_content=True, emit=Mock()),
            trace_turn_id="turn-2",
        )
        notes = take_notes(
            question, "ocr_pages.pdf", [chunk.text for chunk in passages],
            [part], context, what="paper", whole=False, failures=failures,
            passages=passages,
        )
        return (
            [line.split(" (source")[0] for _, lines in notes
             for line in lines],
            context.trace.emit.call_args.kwargs["data"],
            context.ask_model.call_args.args[1],
        )

    def test_recorded_notes_cite_the_passage_of_their_page(self) -> None:
        """Keep the notes that the model gave on Q1, Q2, Q3 and Q5."""

        cases = (
            ("What calibration wavelength does LARK-01 have?", 0,
             "- The calibration wavelength is 520 nm [1]",
             ["- The calibration wavelength is 520 nm [1]"]),
            ("What is ORCHID-17's exposure time?", 1,
             f"{self.EXPOSURE} [3]", [f"{self.EXPOSURE} [2]"]),
            ("How many frames does IRIS-29 have?", 2,
             f"{self.FRAMES} [4]", [f"{self.FRAMES} [3]"]),
            ("From the scanned page, give the ORCHID-17 exposure.", 1,
             "- SCAN PANEL: ORCHID-17 [3]  \n"
             "- Exposure time: 37 milliseconds [3]  \n"
             "- Synthetic test information [3]",
             ["- SCAN PANEL: ORCHID-17 [2]",
              "- Exposure time: 37 milliseconds [2]",
              "- Synthetic test information [2]"]),
        )
        for question, index, reply, expected in cases:
            with self.subTest(question=question):
                notes, data, prompt = self._take(question, [index], reply)
                page = list(self.PAGES)[index]
                self.assertIn(
                    f"[{index + 1}] Source: ocr_pages.pdf | Page {page} |",
                    prompt,
                )
                self.assertEqual(notes, expected)
                self.assertEqual(data["raw"], reply)
                self.assertEqual(
                    data.get("page_citations"),
                    len(expected) if page != index + 1 else None,
                )

    def test_whole_reply_decides_about_numbers_that_can_be_both(self) -> None:
        """Read 3 as page 3, not as passage 3, next to a cited page 4."""

        question = (
            "Give the wavelength, exposure and frame count of the three "
            "instruments, citing each physical page."
        )
        facts = (
            "- The calibration wavelength is 520 nm", self.EXPOSURE,
            self.FRAMES,
        )
        expected = [f"{fact} [{n}]" for n, fact in enumerate(facts, start=1)]
        for numbers, changed in (((1, 3, 4), 2), ((1, 2, 3), None)):
            with self.subTest(cited=numbers):
                notes, data, _ = self._take(
                    question, [0, 1, 2], "\n".join(
                        f"{fact} [{n}]" for fact, n in zip(facts, numbers)
                    ),
                )
                self.assertEqual(notes, expected)
                self.assertEqual(data.get("page_citations"), changed)

    def test_halves_look_up_only_the_pages_they_show(self) -> None:
        """Cite the passage that was read if a page is split by halving."""

        limit = IncompleteModelResponse(
            "The model reached its output-token limit before finishing.",
            reason="token_limit", finish_reason="length", raw_text="- Cut",
        )
        # Passages 1 to 4: page 7 begins in one half and ends in the other.
        notes, data, _ = self._take(
            "Describe the method.", [0, 1, 2, 3], limit,
            "- Start [6]\n- First [7]", "- Second [7]\n- End [8]",
            pages=[(6, "Start"), (7, "First"), (7, "Second"), (8, "End")],
        )
        self.assertEqual(notes, [
            "- Start [1]", "- First [2]", "- Second [3]", "- End [4]",
        ])
        self.assertEqual((data["pieces"], data["page_citations"]), (2, 4))

    def test_notes_without_page_or_passage_still_fail(self) -> None:
        """Reject no citation, another number, and the prompt's example."""

        for reply in (
            self.EXPOSURE, f"{self.EXPOSURE} (3)", f"{self.EXPOSURE} [4]",
            f"{self.EXPOSURE} [Page 4]",
            "- The software was written in Python 3.11 [12]",
        ):
            with self.subTest(reply=reply):
                failures: list[dict[str, object]] = []
                notes, _, _ = self._take(
                    "What is ORCHID-17's exposure time?", [1], reply,
                    failures=failures,
                )
                self.assertEqual(notes, [])
                self.assertEqual(failures[0]["reason"], "invalid_output")

    def test_page_stands_for_all_its_passages(self) -> None:
        """Cite both passages if they overlap on one page of a paper."""

        pages = {11: 7, 12: 7, 13: 8}
        for reply, expected in (
            ("- A [7]\n- B [8]", "- A [11, 12]\n- B [13]"),
            ("- A [7, 8]", "- A [11, 12, 13]"),
            ("- A [7-8]", "- A [11, 12, 13]"),
            # A passage is cited together with its page.
            ("- A [12, Page 7]", "- A [12]"), ("- A [12, 7]", "- A [12]"),
        ):
            with self.subTest(reply=reply):
                self.assertEqual(page_citations(reply, pages)[0], expected)

    def test_replies_that_cite_passages_stay_as_they_are(self) -> None:
        """Take no other number for a page."""

        # Passages 20-24 of patil25deep.pdf are on pages 11-13.
        pages = {20: 11, 21: 12, 22: 12, 23: 13, 24: 13}
        example = "- The software was written in Python 3.11 [12]"
        for reply in (
            "- A [20]\n- B [23]\n- C [24]",
            f"- A [20]\n- B [23]\n{example}",
            "- A [20]\n- As others found [13]\n- C [24]",
        ):
            with self.subTest(reply=reply):
                self.assertEqual(page_citations(reply, pages), (reply, 0))
        # Every number can be both: they count as passages.
        self.assertEqual(
            page_citations("- A [3]\n- B [1]", {1: 1, 2: 3, 3: 4}),
            ("- A [3]\n- B [1]", 0),
        )

    def test_forms_of_citations(self) -> None:
        """Read numbers and named pages; leave any other bracket alone."""

        pages = {1: 1, 2: 3, 3: 4}
        for group, expected in (
            ("[Page 3]", "[2]"), ("[page 3]", "[2]"), ("[p. 3]", "[2]"),
            ("[Pages 1, 3]", "[1, 2]"), ("[Pages 3-4]", "[2, 3]"),
            ("[2, Page 3]", "[2]"), ("[ 4 ]", "[3]"), ("[3, 4]", "[2, 3]"),
            ("[4] [3]", "[3] [2]"), ("[Page 1]", "[1]"),
        ):
            with self.subTest(group=group):
                text, changed = page_citations(f"- A {group}.\r\n", pages)
                self.assertEqual(text, f"- A {expected}.\r\n")
                self.assertEqual(changed, group.count("["))
        for group in (
            "[Page 9]", "[3, Page 9]", "[Page 3, Lines 1-3]", "[4-]", "[4,,3]",
            "[Page 3,,4]", "[0, 4]", "[ref 4]", "[4a]", "[]",
            "[" + "4" * 5000 + "]",
        ):
            with self.subTest(group=group[:20]):
                self.assertEqual(
                    page_citations(f"- A {group}", pages), (f"- A {group}", 0)
                )
        # Files without pages.
        self.assertEqual(
            page_citations("- A [3]", {2: None}), ("- A [3]", 0)
        )


class TestNeighbouringPassages(unittest.TestCase):
    """Credit notes to the passage with their facts."""

    TEXTS = (
        "It is mandatory to publicly share the code referred to in your "
        "software article.",
        "Our word limit is 4,000 words.\nLimit figures to a maximum of six.",
        "Provide at least one illustrative example.",
    )

    def test_only_the_number_changes(self) -> None:
        """Keep the words of a note, and notes with several citations."""

        passages = dict(enumerate(self.TEXTS, start=1))
        lines = [
            "- The word limit is 4,000 words [1].",
            "- The word limit is 4,000 words [2].",
            "- The word limit is 4,000 words [1, 3].",
            "- [1] The word limit is 4,000 words [1]",
        ]
        placed, moved = place_notes(lines, passages)
        self.assertEqual(placed, [
            "- The word limit is 4,000 words [2].",
            "- The word limit is 4,000 words [2].",
            "- The word limit is 4,000 words [1, 3].",
            "- [2] The word limit is 4,000 words [2]",
        ])
        self.assertEqual(moved, 2)
        self.assertEqual(place_notes([], passages), ([], 0))

    def _notes(self, reply, passages=None, **options):
        context = SimpleNamespace(
            ask_model=Mock(return_value=reply), progress=Mock(),
            trace=SimpleNamespace(emit=Mock(), include_content=True),
            trace_turn_id="test",
        )
        notes = take_notes(
            "What does the template ask for?", "template.tex",
            self.TEXTS, [[0, 1, 2]], context, passages=passages, **options,
        )
        return notes, context.trace.emit.call_args.kwargs["data"]

    def test_reading_reports_corrected_notes(self) -> None:
        """Count them in the trace, and keep the reply as it was."""

        reply = ("- The code must be publicly shared [1]\n"
                 "- The word limit is 4,000 words [1]")
        notes, data = self._notes(reply)
        self.assertEqual(notes, [(1, [
            "- The code must be publicly shared [1]",
            "- The word limit is 4,000 words [2]",
        ])])
        self.assertEqual(data["moved_citations"], 1)
        self.assertEqual(data["raw"], reply)
        _, data = self._notes("- The word limit is 4,000 words [2]")
        self.assertNotIn("moved_citations", data)

    def test_location_is_that_of_the_right_passage(self) -> None:
        """Correct the number before the location is added."""

        passages = [
            Chunk(str(page), Path("template.pdf"), text, 1, 1, "pdf_page",
                  None, f"Page {page}")
            for page, text in enumerate(self.TEXTS, start=7)
        ]
        notes, _ = self._notes("- The word limit is 4,000 words [1]",
                               passages)
        self.assertEqual(notes[0][1], [
            "- The word limit is 4,000 words [2] (source coordinates: "
            "citation 2: template.pdf | Page 8 | Lines 1-1)",
        ])
        # A caller that places its notes itself gets them as they were
        # written, and can ask for the coordinates of several passages.
        notes, data = self._notes("- The word limit is 4,000 words [1]",
                                  passages, placed=False)
        self.assertEqual(notes[0][1],
                         ["- The word limit is 4,000 words [1]"])
        self.assertNotIn("moved_citations", data)
        self.assertEqual(source_coordinates([3, 1], passages), (
            " (source coordinates: citation 1: template.pdf | Page 7 | "
            "Lines 1-1; citation 3: template.pdf | Page 9 | Lines 1-1)"))
        self.assertEqual(source_coordinates({1}, [
            Chunk("1", Path("notes.md"), "Text", None, None, "markdown",
                  None, None)]), "")


class TestPartsAtTheOutputLimit(unittest.TestCase):
    """Notes on passages 20-38 of a paper reach the limit on passage 29.

    Read in halves, the part is complete, and so is the report on it.

    """

    def setUp(self) -> None:
        """Number the passages as in the paper; read its first two parts."""

        self.texts = [f"Passage {number}." for number in range(1, 115)]
        self.parts = [range(0, 19), range(19, 38)]
        self.read: list[tuple[int, int]] = []

    def _context(self, fits, reply=None,
                 reason="token_limit") -> SimpleNamespace:
        """Fake a model whose notes fit only some ranges of passages.

        Parameters
        ----------
        fits: Callable[[int, int], bool]
            Whether the notes on passages first-last stay in the limit.
        reply: Callable[[int, int], str] | None, optional
            Notes on a range that fits; one note per passage by default.
        reason: str, optional
            Why the notes on another range are no use. Defaults to
            ``"token_limit"``.

        Returns
        -------
        types.SimpleNamespace
            Tool services that record the ranges read.

        """

        def notes(first, last):
            return "\n".join(
                f"- Fact {n} [{n}]" for n in range(first, last + 1)
            )

        def ask(system, prompt, tokens):
            numbers = [int(line[1:line.index("]")])
                       for line in prompt.splitlines()
                       if line.startswith("[")]
            span = numbers[0], numbers[-1]
            self.assertEqual(numbers, list(range(span[0], span[1] + 1)))
            self.assertIsNone(tokens)
            self.read.append(span)
            if fits(*span):
                return (reply or notes)(*span)
            raise IncompleteModelResponse(
                "The reply cannot be used.", reason=reason,
                finish_reason={"token_limit": "length"}.get(reason, reason),
                raw_text="- Truncated fact [20]",
            )

        return SimpleNamespace(
            ask_model=Mock(side_effect=ask), progress=Mock(),
            trace=SimpleNamespace(include_content=True, emit=Mock()),
            trace_turn_id="turn-8",
        )

    def _take(self, context, failures=None):
        """Read parts 1 and 2 for the report's note-taking task."""

        return take_notes(
            "Notes for a Popular Science Summary of this paper.",
            "patil25deep.pdf", self.texts, self.parts, context,
            what="paper", failures=failures,
        )

    @staticmethod
    def _events(context, name):
        """Return the data of the traced events of one type."""

        return [call.kwargs["data"]
                for call in context.trace.emit.call_args_list
                if call.args[0] == name]

    def test_part_is_read_again_in_halves(self) -> None:
        """Complete the part from two readings of nine and ten passages."""

        context = self._context(lambda first, last: last - first < 18
                                or first == 1)
        failures: list[dict[str, object]] = []
        notes = self._take(context, failures)
        self.assertEqual(self.read,
                         [(1, 19), (20, 38), (20, 28), (29, 38)])
        self.assertEqual(failures, [])
        self.assertEqual([number for number, _ in notes], [1, 2])
        self.assertEqual(notes[1][1],
                         [f"- Fact {n} [{n}]" for n in range(20, 39)])
        for call in context.ask_model.call_args_list[1:]:
            self.assertIn("part 2 of 2 of patil25deep.pdf", call.args[1])
            self.assertNotIn("Truncated", call.args[1])
        self.assertEqual(
            self._events(context, "tool.part.halved"),
            [{"part": 2, "passages": [20, 38], "reason": "token_limit",
              "finish_reason": "length"}],
        )
        first, second = self._events(context, "tool.part.notes")
        self.assertNotIn("pieces", first)
        self.assertEqual(second["pieces"], 2)
        self.assertEqual(second["passages"], [20, 38])
        self.assertEqual(second["notes"], 19)
        self.assertNotIn("Truncated", second["raw"])
        self.assertIn(
            "Output limit reached; reading part 2 of 2 again in halves: "
            "patil25deep.pdf",
            [call.args[0] for call in context.progress.call_args_list],
        )

    def test_part_with_repeated_notes_is_read_again_in_halves(self) -> None:
        """Lose no passage when the model repeats a note until it is stopped.

        The notes before the repetition are often about one passage of many,
        so they do not stand for the part.

        """

        self.parts = [range(19, 38)]
        context = self._context(lambda first, last: last - first < 18,
                                reason="repetition")
        failures: list[dict[str, object]] = []
        notes = self._take(context, failures)
        self.assertEqual(self.read, [(20, 38), (20, 28), (29, 38)])
        self.assertEqual(failures, [])
        self.assertEqual(notes, [
            (1, [f"- Fact {n} [{n}]" for n in range(20, 39)])])
        self.assertEqual(
            self._events(context, "tool.part.halved"),
            [{"part": 1, "passages": [20, 38], "reason": "repetition",
              "finish_reason": "repetition"}],
        )
        self.assertIn(
            "The model repeated itself; reading it again in halves: "
            "patil25deep.pdf",
            [call.args[0] for call in context.progress.call_args_list],
        )
        # No piece is small enough: the part is incomplete, and says why.
        self.read.clear()
        context = self._context(lambda first, last: False,
                                reason="repetition")
        self.assertEqual(self._take(context, failures), [])
        self.assertEqual(self.read, [(20, 38), (20, 28), (20, 23)])
        self.assertEqual(failures[0]["reason"], "repetition")

    def test_halves_have_the_prompt_of_the_part(self) -> None:
        """Another form of notes also holds for them."""

        context = self._context(lambda first, last: last - first < 18
                                or first == 1)
        prompts = Mock(side_effect=notes_prompt)
        take_notes("Notes on this paper.", "paper.pdf", self.texts,
                   self.parts, context, prompts=prompts)
        self.assertEqual([len(call.args[4]) for call in
                          prompts.call_args_list], [19, 19, 9, 10])

    def test_a_half_without_anything_to_note(self) -> None:
        """What the caller takes for that holds for the halves, too."""

        context = self._context(
            lambda first, last: (first, last) != (20, 38),
            reply=lambda first, last: (
                "- Fact [20]" if first == 20 else "Not in these passages."),
        )
        self.parts = [range(19, 38)]
        notes = take_notes(
            "Notes on this paper.", "paper.pdf", self.texts, self.parts,
            context, empty=lambda reply: reply == "Not in these passages.")
        self.assertEqual(self.read, [(20, 38), (20, 28), (29, 38)])
        self.assertEqual(notes, [(1, ["- Fact [20]"])])

    def test_halves_are_halved_once_more_but_no_further(self) -> None:
        """Spend at most six more calls on a part."""

        context = self._context(lambda first, last: last - first < 5)
        self.parts = [range(19, 38)]
        failures: list[dict[str, object]] = []
        notes = self._take(context, failures)
        self.assertEqual(self.read, [
            (20, 38), (20, 28), (20, 23), (24, 28),
            (29, 38), (29, 33), (34, 38),
        ])
        self.assertEqual(failures, [])
        self.assertEqual(len(notes[0][1]), 19)
        self.read.clear()
        context = self._context(lambda first, last: last - first < 4)
        self.assertEqual(self._take(context, failures), [])
        self.assertEqual(self.read,
                         [(20, 38), (20, 28), (20, 23), (24, 28)])

    def test_a_failed_piece_fails_the_whole_part(self) -> None:
        """Never count a part as read from the notes of one half."""

        context = self._context(
            lambda first, last: (first, last) != (20, 38),
            reply=lambda first, last: (
                "- Fact [20]" if first == 20 else "Notes without a citation"
            ),
        )
        self.parts = [range(19, 38)]
        failures: list[dict[str, object]] = []
        self.assertEqual(self._take(context, failures), [])
        self.assertEqual(self.read, [(20, 38), (20, 28), (29, 38)])
        self.assertEqual(len(failures), 1)
        self.assertEqual(failures[0]["part"], 1)
        self.assertEqual(failures[0]["reason"], "invalid_output")
        self.assertEqual(failures[0]["passage_numbers"],
                         list(range(20, 39)))
        self.assertEqual(self._events(context, "tool.part.notes"), [])
        self.assertNotIn("Truncated", repr(failures))

    def test_halving_also_applies_without_a_failure_collector(self) -> None:
        """Recover, or raise the limit's own failure, in strict mode."""

        self.parts = [range(19, 38)]
        context = self._context(lambda first, last: last - first < 18)
        self.assertEqual(len(self._take(context)[0][1]), 19)
        context = self._context(lambda first, last: False)
        with self.assertRaises(IncompleteModelResponse) as failure:
            self._take(context)
        self.assertEqual(failure.exception.reason, "token_limit")

    def test_other_failures_are_not_read_again(self) -> None:
        """Leave them, and single passages, as they were."""

        for reason, part in (
            ("empty_answer", range(19, 38)),
            ("unfinished_thinking", range(19, 38)),
            ("token_limit", [19]), ("repetition", [19]),
        ):
            with self.subTest(reason=reason, passages=len(part)):
                context = self._context(lambda first, last: False)
                context.ask_model = Mock(side_effect=IncompleteModelResponse(
                    "Rejected.", reason=reason,
                ))
                self.parts = [part]
                failures: list[dict[str, object]] = []
                self.assertEqual(self._take(context, failures), [])
                context.ask_model.assert_called_once()
                self.assertEqual(failures[0]["reason"], reason)
                self.assertEqual(
                    self._events(context, "tool.part.halved"), []
                )


if __name__ == "__main__":
    unittest.main()
