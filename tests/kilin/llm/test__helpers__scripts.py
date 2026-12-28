"""Decide which scripts a reply may use, and block the others.

Only the user's own words permit Chinese, Japanese or Korean characters. The
tests replace the generation, so no model is needed.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from kilin import chat
from kilin.llm import GenericLLM, _core, _helpers
from kilin.llm._helpers import _cjk_token_ids
from kilin.trace_logging import TRACE_EVENT_LLM_CALL_INPUT
from tests.kilin._llm_fakes import (
    blocked_tokens as _blocked, fake_cjk_chat as _session,
    mixed_tokenizer as _tokenizer, mock_generation,
)


class TestUserLanguagePolicy(unittest.TestCase):
    """Only original user text can change output-script permission."""

    def test_positive_requests_and_script_use(self) -> None:
        for text in (
            "Translate the abstract into Chinese.",
            "What is the kanji for river?",
            "Write it in KOREAN hangul.",
            "Chinese, please.",
            "Use Japanese.",
            "Give me the hanzi for water.",
            "\u4f60\u597d", "\u1100", "\U00020000", "\U0001b001",
        ):
            with self.subTest(text=text):
                self.assertTrue(_helpers._allows_cjk((text,)))

    def test_topics_and_negative_requests_do_not_authorize_scripts(self):
        for text in (
            "Explain Japanese culture.",
            "Please avoid Korean text in the reply.",
            "Do not reply in Japanese.",
            "Don't translate this into Chinese.",
            "Explain it: Japanese regex not needed.",
            "What are Asian language models?",
            "Use pinyin only.",
            "Write it in romaji.",
            "Which chinesewall function is used?",
            "Explain this punctuation: \u3001\u3002\uff01",
            "Explain this fullwidth Latin: \uff21\uff22\uff23",
        ):
            with self.subTest(text=text):
                self.assertFalse(_helpers._allows_cjk((text,)))

    def test_later_user_directives_override_prior_authorization(self):
        for text in (
            "And now in English?", "Use Swedish instead.",
            "Please avoid Korean text.",
            "Translate \u4f60\u597d into English.",
            "Use pinyin only.",
        ):
            with self.subTest(text=text):
                self.assertFalse(_helpers._allows_cjk(("\u4f60\u597d", text)))
        self.assertTrue(_helpers._allows_cjk(("Use Japanese.", "Continue.")))
        self.assertTrue(_helpers._allows_cjk((
            "Use Japanese.", "Now in English.", "Use Korean instead.",
        )))
        self.assertTrue(_helpers._allows_cjk((
            "Do not answer in Korean; use Japanese.",
        )))
        self.assertFalse(_helpers._allows_cjk((
            "Use Japanese; do not answer in Chinese.",
        )))

    def test_system_and_assistant_content_are_not_user_permission(self):
        session = _session(system_prompt="Use \u4f60\u597d.")
        session.restore_history([
            {"role": chat.SYSTEM_ROLE, "content": "Use Japanese."},
            {"role": chat.USER_ROLE, "content": "Explain the code."},
            {"role": chat.ASSISTANT_ROLE, "content": "\u4f60\u597d"},
        ])
        with mock_generation(session) as generate:
            session.reply("Continue.")
        self.assertEqual(_blocked(generate), (0,))

    def test_explicit_user_context_excludes_generated_prompt(self):
        session = _session()
        with mock_generation(session) as generate:
            session.reply(
                "Question plus evidence: \u4f60\u597d. Use Japanese.",
                language_context=("Explain this code.",),
            )
            self.assertEqual(_blocked(generate), (0,))
            session.reply("Generated prompt", language_context=())
            self.assertEqual(_blocked(generate), (0,))
            session.reply(
                "Generated prompt", language_context=("Use Japanese.",)
            )
            self.assertEqual(_blocked(generate), ())

    def test_invalid_context_fails_before_generation(self):
        session = _session()
        for value in ("question", b"question", 3, {"question"}, [None]):
            with self.subTest(value=value):
                with mock_generation(session) as generate:
                    with self.assertRaisesRegex(
                        ValueError, "language_context"
                    ):
                        session.reply("Question", language_context=value)
                generate.assert_not_called()
        self.assertEqual(session.messages, [])

    def test_reset_restore_and_explicit_override(self):
        session = _session()
        with mock_generation(session) as generate:
            session.reply("Use Japanese.")
            session.reply("Continue.")
            self.assertEqual(_blocked(generate), ())
            session.reset()
            session.reply("Continue.")
            self.assertEqual(_blocked(generate), (0,))
            session.restore_history([
                {"role": chat.USER_ROLE, "content": "Use Korean."},
                {"role": chat.ASSISTANT_ROLE, "content": "Answer"},
            ])
            session.reply("Continue.")
            self.assertEqual(_blocked(generate), ())
            session.reply("Now in English.")
            self.assertEqual(_blocked(generate), (0,))
        unrestricted = _session(block_unrequested_cjk=False)
        with mock_generation(unrestricted, return_value="OK") as generate:
            unrestricted.reply("Avoid Japanese.", language_context=())
        self.assertEqual(_blocked(generate), ())

    def test_failed_reply_does_not_commit_language_permission(self):
        session = _session()
        with mock_generation(session, side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                session.reply("Use Chinese.")
        self.assertEqual(session.messages, [])
        with mock_generation(session) as generate:
            session.reply("Continue.")
        self.assertEqual(_blocked(generate), (0,))


class TestScriptVocabulary(unittest.TestCase):
    """Check covered ranges, tokenizer limits, caching, and mask dtypes."""

    def test_extended_ranges_and_benign_characters(self):
        for text in (
            "\u4f60", "\u3042", "\u30a2", "\uac00", "\u1100",
            "\u3131", "\ua960", "\ud7b0", "\uff76", "\uffa1",
            "\u3105", "\U00020000", "\U0002a700", "\U0002ebf0",
            "\U0002f800", "\U00030000", "\U000323b0", "\U0001b001",
            "\U0001aff0", "\U0001b130",
        ):
            with self.subTest(text=text):
                self.assertIsNotNone(_helpers._CJK.search(text))
        for text in (
            "English", "\u00e9", "\u03bb", "\u0e01", "\uff21",
            "\u3000", "\u3001", "\u3002", "\uff01", "\uff10",
        ):
            with self.subTest(text=text):
                self.assertIsNone(_helpers._CJK.search(text))

    def test_scan_is_cached_and_special_ids_are_preserved(self):
        tokenizer = Mock()
        tokenizer.get_vocab.return_value = {
            "han": 0, "ascii": 1, "special": 2,
            "bad": -1, "invalid": "x", "bool": True,
        }
        tokenizer.all_special_ids = [2]
        tokenizer.decode.side_effect = (
            lambda ids: "\u4f60" if ids == [0] else "x"
        )
        session = _session()
        runtime = session.llm._runtime
        runtime.tokenizer = tokenizer
        self.assertEqual(runtime.blocked_token_ids(True), (0,))
        self.assertEqual(runtime.blocked_token_ids(True), (0,))
        self.assertEqual(tokenizer.decode.call_count, 2)
        self.assertEqual(runtime.blocked_token_ids(False), ())
        self.assertEqual(tokenizer.decode.call_count, 2)

    def test_byte_fallback_trace_does_not_claim_effective_suppression(self):
        session = _session(max_new_tokens=8)
        tokenizer = session.llm._runtime.tokenizer
        tokenizer.get_vocab.return_value = {"byte_a": 0, "byte_b": 1}
        tokenizer.decode.side_effect = None
        tokenizer.decode.return_value = "\ufffd"
        session.trace = Mock()
        session.trace.enabled = False
        session.trace.include_content = False
        session.trace.include_token_ids = False
        session.trace.span.return_value.__enter__ = Mock()
        session.trace.span.return_value.__exit__ = Mock(return_value=False)
        with mock_generation(session):
            session.reply("English question")
        event = next(
            call for call in session.trace.emit.call_args_list
            if call.args[0] == TRACE_EVENT_LLM_CALL_INPUT
        )
        generation = event.kwargs["data"]["generation"]
        self.assertTrue(generation["cjk_blocking_requested"])
        self.assertFalse(generation["cjk_tokens_blocked"])
        self.assertEqual(generation["cjk_suppressed_token_count"], 0)

    def test_mlx_mask_preserves_dtype_and_ignores_out_of_bounds(self):
        modules = {
            "mlx.core": SimpleNamespace(array=np.asarray), "numpy": np,
        }
        with patch.object(_helpers, "import_module", side_effect=modules.get):
            block = _helpers._mlx_token_blocker((-1, 1, 99))
            for dtype in (np.float16, np.float32):
                with self.subTest(dtype=dtype):
                    scores = np.ones((2, 4), dtype=dtype)
                    result = block(None, scores)
                    self.assertEqual(result.dtype, scores.dtype)
                    self.assertTrue(np.isneginf(result[:, 1]).all())
                    np.testing.assert_array_equal(result[:, [0, 2, 3]], 1)
                    np.testing.assert_array_equal(scores, 1)
                    np.testing.assert_array_equal(block(None, scores), result)


class TestCjkTokens(unittest.TestCase):
    def test_vocabulary_that_cannot_be_read_blocks_nothing(self):
        for tokenizer in (
            SimpleNamespace(), SimpleNamespace(get_vocab=lambda: ["a"]),
            SimpleNamespace(get_vocab=lambda: {"\u4e2d": 1}),
            SimpleNamespace(get_vocab=lambda: {"\u4e2d": 1},
                            decode=lambda ids: None),
        ):
            with self.subTest(tokenizer=tokenizer):
                self.assertEqual(_cjk_token_ids(tokenizer), ())


class TestBlockedScripts(unittest.TestCase):
    """Block Chinese, Japanese, and Korean tokens unless the user has them."""

    def test_finds_tokens_with_cjk_characters(self) -> None:
        """Only tokens containing CJK script characters are found."""

        self.assertEqual(_helpers._cjk_token_ids(_tokenizer()), (2, 5))
        self.assertEqual(_helpers._cjk_token_ids(Mock()), ())

    def test_reply_blocks_only_without_cjk_input(self) -> None:
        """English input blocks the tokens; CJK input allows them."""

        session = _session()
        session.llm._runtime.tokenizer = _tokenizer()
        with mock_generation(session, return_value="Answer") as generate:
            session.reply("Which device is used?")
            self.assertEqual(
                generate.call_args.args[2].blocked_token_ids, (2, 5)
            )
            session.reply("使用哪个设备?")
            self.assertEqual(generate.call_args.args[2].blocked_token_ids, ())
            session.reply("And now in English?")
            self.assertEqual(
                generate.call_args.args[2].blocked_token_ids, (2, 5)
            )

    def test_request_words_allow_cjk_without_characters(self) -> None:
        """Explicit language or script requests allow the tokens."""

        session = _session()
        session.llm._runtime.tokenizer = _tokenizer()
        with mock_generation(session, return_value="Answer") as generate:
            for message in (
                "What is the kanji for river?",
                "Translate the abstract into Chinese.",
                "Write it in KOREAN hangul.",
            ):
                session.reset()
                session.reply(message)
                self.assertEqual(
                    generate.call_args.args[2].blocked_token_ids, ()
                )
            session.reset()
            session.reply("Which chinesewall function is used?")
            self.assertEqual(
                generate.call_args.args[2].blocked_token_ids, (2, 5)
            )

    def test_blocking_can_be_turned_off(self) -> None:
        """A session created without blocking never blocks tokens."""

        session = _session(block_unrequested_cjk=False)
        session.llm._runtime.tokenizer = _tokenizer()
        with mock_generation(session, return_value="Answer") as generate:
            session.reply("Which device is used?")
        self.assertEqual(generate.call_args.args[2].blocked_token_ids, ())
        with patch.object(_core, "load_backend"):
            with self.assertRaisesRegex(ValueError, "block_unrequested_cjk"):
                GenericLLM(
                    "group/model", backend="torch", block_unrequested_cjk=1
                )


if __name__ == "__main__":
    unittest.main()
