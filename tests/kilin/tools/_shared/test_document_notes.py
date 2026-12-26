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
    plan_parts,
    quote_citations,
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
        """Send only the reading prompt, as 130 Q2 reads background.md.

        With the project instructions in front, the model wrapped the
        sentinel in a bullet there, and the part was reported as failed.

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

    def test_bulleted_sentinel_is_an_empty_part(self) -> None:
        """Accept the reply 130 Q2 gave on background.md, "- NOTHING"."""

        context = SimpleNamespace(
            ask_model=Mock(side_effect=[
                "- NOTHING", NOTHING, "- NOTHING about ALDER",
            ]),
            progress=Mock(),
            trace=SimpleNamespace(include_content=False, emit=Mock()),
            trace_turn_id=None,
        )
        failures: list[dict[str, object]] = []
        notes = take_notes(
            "What maintenance interval is reported for ALDER in the linked "
            "supplement?", "background.md", ["one", "two", "three"],
            [[0], [1], [2]], context, failures=failures,
        )
        self.assertEqual(notes, [(1, []), (2, [])])
        self.assertEqual([f["part"] for f in failures], [3])
        self.assertEqual(failures[0]["reason"], "invalid_output")


class TestPartsAtTheOutputLimit(unittest.TestCase):
    """Follow 120 Q8's second part: passages 20-38 of patil25deep.pdf.

    Its notes reached the 4,096-token limit while on passage 29, so the
    popular-science report was partial and had no PDF.

    """

    def setUp(self) -> None:
        """Number the passages as in the paper; read its first two parts."""

        self.texts = [f"Passage {number}." for number in range(1, 115)]
        self.parts = [range(0, 19), range(19, 38)]
        self.read: list[tuple[int, int]] = []

    def _context(self, fits, reply=None) -> SimpleNamespace:
        """Fake a model whose notes fit only some ranges of passages.

        Parameters
        ----------
        fits: Callable[[int, int], bool]
            Whether the notes on passages first-last stay in the limit.
        reply: Callable[[int, int], str] | None, optional
            Notes on a range that fits; one note per passage by default.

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
                "The model reached its output-token limit before "
                "finishing.", reason="token_limit", finish_reason="length",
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

    def test_only_the_output_limit_is_read_again(self) -> None:
        """Leave other failures, and single passages, as they were."""

        for reason, part in (
            ("repetition", range(19, 38)), ("empty_answer", range(19, 38)),
            ("unfinished_thinking", range(19, 38)), ("token_limit", [19]),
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
