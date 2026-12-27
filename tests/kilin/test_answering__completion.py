"""Check side-request completion and safe restoration of failed turns.

Use the same deterministic chat fixture as the answering tests. Preserve
router behavior while enforcing the stricter tool completion contract.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import unittest
from unittest.mock import patch

from kilin import answering
from kilin.llm._backends import BackendResult
from kilin._model_completion import IncompleteModelResponse
from tests.kilin._llm_fakes import fake_chat as _session
from tests.kilin._answering_support import _FakeChat, _turn


class TestSideReplyCompletion(unittest.TestCase):
    """Keep failed calls isolated from the ongoing conversation."""

    def test_router_gets_what_is_left_of_an_unfinished_reply(self) -> None:
        """Return the text without its reasoning, which may be nothing."""

        for text, opened, expected in (
            ("<think>unfinished", False, ""), ("unfinished", True, ""),
            ("reasons</think>Answer", True, "Answer"),
            ("<think>reasons</think>Answer", True, "Answer"),
            ("Answer <think>more", True, "Answer"),
            ("Answer", False, "Answer"),
        ):
            with self.subTest(text=text, opened=opened):
                chat = _FakeChat(response=text)
                chat.last_finish_reason = "length"
                chat._last_prompt_opens_thinking = opened
                self.assertEqual(answering.side_reply(
                    chat, "s", "q", max_new_tokens=64), expected)

    def test_repetition_is_never_returned(self) -> None:
        """Stop also the router if the model repeats itself."""

        chat = _FakeChat(response="Again again")
        chat.last_finish_reason = "repetition"
        chat.repetition = (("phase", "thinking"),)
        with self.assertRaises(IncompleteModelResponse) as failure:
            answering.side_reply(chat, "s", "q", max_new_tokens=64)
        self.assertEqual(
            (failure.exception.reason, failure.exception.raw_text),
            ("repetition", "<think>Again again"))

    def test_history_omits_marked_and_unmarked_incomplete_pairs(self) -> None:
        """Keep stored numbering but never restore an empty assistant."""

        turns = [
            _turn("Q1", "<think>unfinished"),
            _turn("Q2", "<think>complete</think>"),
            _turn("Q3", "Incomplete operation"),
            _turn("Q4", "Usable answer"),
        ]
        turns[2].parameters["completion"] = {"status": "incomplete"}
        history = answering.history_messages(turns, [1, 2, 3, 4])
        self.assertEqual(history, [
            {"role": "user", "content": "Q4"},
            {"role": "assistant", "content": "Usable answer"},
        ])
        self.assertEqual(len(turns), 4)
        self.assertEqual(turns[0].answer, "<think>unfinished")


class TestImplicitThinkingPrefix(unittest.TestCase):
    """Check template-opened reasoning without loading an actual model."""

    @staticmethod
    def _run(raw: str, *, thinking: bool, finish: str | None,
             prompt_open: bool) -> tuple[str | None, Exception | None,
                                         int, object]:
        """Exercise the actual chat and side-reply completion boundary.

        Parameters
        ----------
        raw: str
            Generated text, excluding the prompt's assistant prefix.
        thinking: bool
            Whether thinking is enabled for the request.
        finish: str | None
            Simulated model termination reason.
        prompt_open: bool
            Whether the rendered assistant prefix ends with ``<think>``.

        Returns
        -------
        tuple[str | None, Exception | None, int, object]
            Returned reply or failure, generation count and chat session.

        """

        chat = _session(
            thinking=thinking, max_new_tokens=100,
            block_unrequested_cjk=False,
        )
        history = [dict(message) for message in chat.messages]

        def template(*args, tokenize, **kwargs):
            """Represent either a Qwen3 or Qwen3.8 chat template."""

            if tokenize:
                return [4, 5, 6]
            return (
                "assistant\n<think>\n" if prompt_open
                else "assistant\n"
            )

        chat.llm._runtime.tokenizer.apply_chat_template.side_effect = template
        generated = []

        def generate(*args, **kwargs):
            """Return fixed model output and simulated termination."""

            generated.append(raw)
            return BackendResult(raw, finish_reason=finish)

        result = None
        error = None
        with patch.object(chat.llm._runtime, "generate",
                          side_effect=generate):
            try:
                result = answering.side_reply(
                    chat, "system", "prompt", max_new_tokens=None,
                    inherit_settings=True, preserve_thinking=True,
                    require_complete=True,
                )
            except IncompleteModelResponse as failure:
                error = failure

        assert chat.messages == history
        assert chat.thinking is thinking
        assert chat.temperature == 0.0
        return result, error, len(generated), chat

    def test_opening_of_the_template_is_recognized(self) -> None:
        """Know from the prompt whether text without a tag is reasoning.

        Qwen3 writes the opening itself, the template of Qwen3.8 does it for
        the model, and a template may also open a block although no thinking
        was asked for.

        """

        for raw, thinking, finish, prompt_open, reason, rejected, opens in (
            ("Reasoning", True, "length", True, "token_limit",
             "<think>Reasoning", True),
            ("<think>Reasoning", True, "length", False, "token_limit",
             "<think>Reasoning", False),
            ("Reasoning</think>Part", True, "length", True, "token_limit",
             "Reasoning</think>Part", False),
            # A stop, or a missing reason for it, closes no block.
            ("Reasoning", True, "stop", True, "unfinished_thinking",
             "<think>Reasoning", True),
            ("Reasoning", True, None, True, "unfinished_thinking",
             "<think>Reasoning", True),
            ("Reasoning", False, "length", True, "token_limit",
             "<think>Reasoning", True),
            ("Reasoning", False, "stop", True, "unfinished_thinking",
             "<think>Reasoning", True),
            ("Part", False, "length", False, "token_limit", "Part", False),
            # A request for thinking does not itself prove an open block.
            ("Final", True, "stop", False, None, None, False),
            ("Reasoning</think>Final", True, "stop", True, None, None,
             False),
        ):
            with self.subTest(raw=raw, thinking=thinking, finish=finish,
                              prompt_open=prompt_open):
                result, error, count, chat = self._run(
                    raw, thinking=thinking, finish=finish,
                    prompt_open=prompt_open)
                self.assertEqual(result, raw if reason is None else None)
                if reason is None:
                    self.assertIsNone(error)
                else:
                    self.assertEqual(
                        (error.reason, error.finish_reason, error.raw_text),
                        (reason, finish, rejected))
                self.assertEqual(count, 1)
                self.assertIs(chat._last_prompt_opens_thinking, opens)
                self.assertEqual(
                    chat.llm._runtime.tokenizer.apply_chat_template.call_count,
                    2)


if __name__ == "__main__":
    unittest.main()
