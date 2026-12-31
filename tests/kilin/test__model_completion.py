"""Test completed, truncated and thinking-only model replies.

Validate termination independently of either inference backend. These tests
never load models and deliberately include parseable but truncated outputs.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import unittest

from kilin._model_completion import (
    IncompleteModelResponse,
    before_repetition,
    extract_thinking,
    require_complete_reply,
    strip_thinking,
    thinking_is_open,
)


class TestModelCompletion(unittest.TestCase):
    """Distinguish valid negative results from incomplete generation."""

    def test_completed_replies_and_template_delimiters(self) -> None:
        """Retain explicit negatives and both supported thinking formats."""

        for text in (
            "NONE", "1, 2", "A final answer.",
            "<think>Reasoning</think>Answer",
            "Template-opened reasoning</think>Answer",
            "<think>A</think><think>B</think>Answer",
        ):
            with self.subTest(text=text):
                require_complete_reply(text, "stop")
                require_complete_reply(text)
                self.assertFalse(thinking_is_open(text))
                self.assertTrue(strip_thinking(text))

    def test_length_is_failure_even_when_output_is_parseable(self) -> None:
        """Do not accept valid-looking text terminated by a token cap."""

        for text in ("NONE", "1, 2", '{"result": true}', "Partial prose"):
            with self.subTest(text=text):
                with self.assertRaises(IncompleteModelResponse) as failure:
                    require_complete_reply(text, "length")
                error = failure.exception
                self.assertEqual(error.reason, "token_limit")
                self.assertEqual(error.finish_reason, "length")
                self.assertEqual(error.raw_text, text)
                self.assertEqual(error.to_dict()["status"], "incomplete")
                self.assertNotIn("raw_text", error.to_dict())

    def test_unclosed_thinking_never_becomes_an_answer(self) -> None:
        """Reject incomplete blocks even without backend metadata."""

        for text in ("<think>draft", "Answer<think>more"):
            with self.subTest(text=text):
                self.assertTrue(thinking_is_open(text))
                with self.assertRaises(IncompleteModelResponse) as failure:
                    require_complete_reply(text)
                self.assertEqual(
                    failure.exception.reason, "unfinished_thinking"
                )

    def test_no_final_text_is_not_a_success(self) -> None:
        """Reject empty replies and completed thinking without an answer."""

        for text in ("", "  ", "<think>draft</think>", "draft</think>"):
            with self.subTest(text=text):
                with self.assertRaises(IncompleteModelResponse) as failure:
                    require_complete_reply(text, "stop")
                self.assertEqual(failure.exception.reason, "empty_answer")

    def test_block_that_the_prompt_has_opened(self) -> None:
        """Give the opening back to text that has none, for the display."""

        for text, finish, phase, reason, raw in (
            ("Reasoning", None, None, "unfinished_thinking",
             "<think>Reasoning"),
            ("Reasoning", "length", None, "token_limit", "<think>Reasoning"),
            ("<think>Reasoning", "length", None, "token_limit",
             "<think>Reasoning"),
            ("Reasoning</think>Part", "length", None, "token_limit",
             "Reasoning</think>Part"),
            ("Again again", "repetition", "answer", "repetition",
             "<think>Again again"),
        ):
            with self.subTest(text=text, finish=finish):
                with self.assertRaises(IncompleteModelResponse) as failure:
                    require_complete_reply(
                        text, finish, prompt_opens_thinking=True,
                        repetition_phase=phase)
                self.assertEqual(
                    (failure.exception.reason, failure.exception.raw_text),
                    (reason, raw))
        require_complete_reply("Reasoning</think>Answer", "stop",
                               prompt_opens_thinking=True)

    def test_repetition_is_no_answer(self) -> None:
        """Say whether the model has repeated its reasoning or its answer."""

        for text, phase, raw, where in (
            ("Again again", "answer", "Again again", "finished"),
            ("Again again", "thinking", "<think>Again again", "thinking"),
            ("<think>Again", "thinking", "<think>Again", "thinking"),
            ("<think>Again", None, "<think>Again", "thinking"),
            ("a</think>Again", "thinking", "a</think>Again", "thinking"),
        ):
            with self.subTest(text=text, phase=phase):
                with self.assertRaises(IncompleteModelResponse) as failure:
                    require_complete_reply(
                        text, "repetition", repetition_phase=phase)
                error = failure.exception
                self.assertEqual(
                    (error.reason, error.finish_reason, error.raw_text),
                    ("repetition", "repetition", raw))
                self.assertIn(where, str(error))
                self.assertEqual("thinking" in str(error),
                                 where == "thinking")


class TestTextBeforeRepetition(unittest.TestCase):
    """Keep what a model has written before it was caught in a loop."""

    def _keeps(self, start: str, loop: str, kept: str) -> None:
        """Repeat a text until the reply is cut off in the middle of it."""

        reply = start + loop * 40
        for cut in (1, len(loop) // 2, len(loop) - 1):
            with self.subTest(kept=kept, cut=cut):
                self.assertEqual(before_repetition(reply[:-cut]), kept)

    def test_what_is_said_again_goes(self) -> None:
        """Keep the first time, up to a whole sentence or line."""

        lamp = "The lamp was lit for the first time on 3 May 1871 [2]."
        for start, loop, kept in (
            (f"{lamp} ", "The keeper wound the clockwork every night. ",
             f"{lamp} The keeper wound the clockwork every night."),
            # Paragraphs in a circle, and a citation behind the full stop.
            (f"{lamp}\n\n",
             "Nobody says who paid for the oil. [4, 7]\n\n"
             "The logbook has no entry for that week.\n\n",
             f"{lamp}\n\nNobody says who paid for the oil. [4, 7]\n\n"
             "The logbook has no entry for that week."),
            (f"{lamp}\n\n", "**No other passage gives a year.** [3] ",
             f"{lamp}\n\n**No other passage gives a year.** [3]"),
            # A new statement can have the words of others.
            ("The lamp was lit by the keeper. The bell was cast in Lund. ",
             "The lamp was cast by the keeper in Lund. ",
             "The lamp was lit by the keeper. The bell was cast in Lund. "
             "The lamp was cast by the keeper in Lund."),
            ("| Year | Ships |\n|---|---|\n| 1903 | 212 |\n",
             "| not recorded in the logbook | not recorded |\n",
             "| Year | Ships |\n|---|---|\n| 1903 | 212 |\n"
             "| not recorded in the logbook | not recorded |"),
            (f"{lamp}\n\n", "Ingen vet vem som betalade för oljan.\n\n",
             f"{lamp}\n\nIngen vet vem som betalade för oljan."),
        ):
            self._keeps(start, loop, kept)

    def test_another_number_says_nothing_new(self) -> None:
        """A list or a heading goes on counting although the text returns."""

        body = ("The fog bell rang for three hours, and later a horn with "
                "compressed air took its place [7].")
        signals = ("The bell", "The horn", "The lantern", "The flag")
        for first, others in (
            ("- Lamp 1 was out [1].\n",
             [f"- Lamp {n} was out [{n}].\n" for n in range(2, 90)]),
            # The name of a section says nothing without its text.
            (f"## 1. The signal\n\n{body}\n\n",
             [f"## {n}. {signals[n % 4]}\n\n{body}\n\n"
              for n in range(2, 30)]),
        ):
            with self.subTest(first=first):
                self.assertEqual(before_repetition(first + "".join(others)),
                                 first.strip())

    def test_loop_within_a_sentence_goes_with_the_sentence(self) -> None:
        """The sentence has no end that could be shown."""

        self._keeps("The lens came from Paris [2]. In towns.csv stand ",
                    "Lund, Malmö, Ystad, ", "The lens came from Paris [2].")

    def test_block_of_code_is_closed(self) -> None:
        """Otherwise, all that follows the text would look like code."""

        start = "This is the function:\n\n```python\ndef flash(times):\n"
        loop = "    assert len(times) > 1, 'one flash is no signal'\n"
        self._keeps(start, loop, f"{start}{loop}```")
        self._keeps(f"{start}{loop}```\n\n", "It counts the flashes. ",
                    f"{start}{loop}```\n\nIt counts the flashes.")

    def test_thoughts_stay_if_they_are_complete(self) -> None:
        """Only the answer is looked at."""

        loop = "No other passage gives the year of the lamp. "
        self._keeps("<think>The year.</think>\n\n", loop,
                    f"<think>The year.</think>\n\n{loop.strip()}")
        self._keeps("The year.</think>", loop,
                    f"The year.</think>{loop.strip()}")
        self.assertEqual(before_repetition("<think>" + loop * 40), "")

    def test_long_loop_of_marks_is_searched_in_time(self) -> None:
        """Do not look through the rest of the loop at each of its marks."""

        for loop in ("....", ".-", "3.[1, "):
            with self.subTest(loop=loop):
                self.assertEqual(
                    before_repetition("The lamp was lit. " + loop * 9000),
                    "The lamp was lit.")

    def test_nothing_is_left(self) -> None:
        """A loop from the first word on is no answer."""

        for reply in ("lighthouse " * 300, "31 and " * 300, "", "The lamp",
                      ("31 and " * 6 + "31. ") * 50, "<think>a</think>",
                      "<think>The year.</think>" + "31 and " * 300):
            with self.subTest(reply=reply[:30]):
                self.assertEqual(before_repetition(reply), "")


class TestThinking(unittest.TestCase):
    """Separate the reasoning of a model from its answer."""

    def test_reasoning_and_answer(self) -> None:
        """Take each reply apart, whichever of its blocks are complete."""

        for text, thinking, answer in (
            ("  Plain answer  ", "", "Plain answer"),
            ("", "", ""),
            ("<think>First</think>Body.<think> Second </think> End.",
             "First\n\nSecond", "Body. End."),
            # The template of the model has opened the first block.
            ("Reasoning</think> Answer", "Reasoning", "Answer"),
            ("Reasoning</think><think>More</think>Answer",
             "Reasoning\n\nMore", "Answer"),
            ("One</think>Two</think>Three", "One", "Two</think>Three"),
            # A block that is not closed is no answer.
            ("Text <think>draft", "draft", "Text"),
            ("<think></think>Answer <think>a</think><think>b", "a\n\nb",
             "Answer"),
        ):
            with self.subTest(text=text):
                self.assertEqual(extract_thinking(text), thinking)
                self.assertEqual(strip_thinking(text), answer)

    def test_open_block(self) -> None:
        """Tell whether the last block is still open."""

        for text, is_open in (
            ("Answer", False), ("<think>a", True), ("a</think>", False),
            ("<think>a</think>b", False), ("a</think><think>b", True),
            ("<think><think>a</think>", True),
            ("a</think></think><think>b", True),
        ):
            with self.subTest(text=text):
                self.assertIs(thinking_is_open(text), is_open)


if __name__ == "__main__":
    unittest.main()
