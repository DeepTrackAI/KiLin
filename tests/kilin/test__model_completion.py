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
