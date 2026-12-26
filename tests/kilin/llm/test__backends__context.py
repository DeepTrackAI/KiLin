"""Find how many tokens a model can still generate.

The configurations that models bring name the size of their context in
different ways. The tests need no model.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from kilin.llm import _helpers
from tests.kilin._llm_fakes import (
    assert_generation_call as _assert_generation_call, fake_chat as _session,
    mock_generation, set_backend as _set_backend,
)


class TestChatContext(unittest.TestCase):
    """Test context-window calculations and token counting."""

    def test_remaining_context_for_both_backends(self) -> None:
        """Read the selected backend's context-size configuration."""

        session = _session()
        self.assertEqual(session.llm._runtime.remaining_context(3), 29)
        _set_backend(session, "mlx")
        session.llm._runtime.model = SimpleNamespace(
            args=SimpleNamespace(max_position_embeddings=16)
        )
        self.assertEqual(session.llm._runtime.remaining_context(3), 13)

    def test_rejects_invalid_and_exhausted_context(self) -> None:
        """Reject missing usable context and exhausted token budgets."""

        session = _session()
        for context in (None, 0, -1, "32", 2.5, True, False):
            with self.subTest(context=context):
                session.llm._runtime.model.config.max_position_embeddings = (
                    context
                )
                with self.assertRaisesRegex(ValueError, "context size"):
                    session.llm._runtime.remaining_context(3)
        session.llm._runtime.model.config.max_position_embeddings = 3
        with self.assertRaisesRegex(ValueError, "filled"):
            session.llm._runtime.remaining_context(3)
        with self.assertRaisesRegex(ValueError, "filled"):
            session.llm._runtime.remaining_context(4)

    def test_unavailable_context_reports_manual_limit(self) -> None:
        """Report missing metadata without leaking an AttributeError."""

        for backend in ("torch", "mlx"):
            for model in (object(), SimpleNamespace(config=None, args=None)):
                with self.subTest(backend=backend, model=model):
                    session = _session()
                    _set_backend(session, backend)
                    session.llm._runtime.model = model
                    with self.assertRaisesRegex(
                        ValueError, "max_new_tokens.*Auto"
                    ):
                        session.llm._runtime.remaining_context(3)

    def test_explicit_limit_avoids_context_lookup(self) -> None:
        """Do not require context metadata with an explicit token limit."""

        for backend in ("torch", "mlx"):
            with self.subTest(backend=backend):
                session = _session(max_new_tokens=4)
                _set_backend(session, backend)
                session.llm._runtime.model = SimpleNamespace(
                    config=SimpleNamespace()
                )
                with (
                    mock_generation(
                        session, return_value="Answer"
                    ) as generate,
                    patch.object(
                        session.llm._runtime, "remaining_context"
                    ) as context,
                ):
                    session.reply("Hello")
                    _assert_generation_call(self, generate, [4, 5, 6], 4)
                    session.reply("Again", max_new_tokens=9)
                    self.assertEqual(
                        (
                            generate.call_args.args[0],
                            generate.call_args.args[1].max_new_tokens,
                        ),
                        ([4, 5, 6], 9),
                    )
                    session.configure_generation({"max_new_tokens": None})
                    session.reply("Third", max_new_tokens=7)
                    self.assertEqual(
                        (
                            generate.call_args.args[0],
                            generate.call_args.args[1].max_new_tokens,
                        ),
                        ([4, 5, 6], 7),
                    )
                    context.assert_not_called()

    def test_mlx_config_without_runtime_context_attribute(self) -> None:
        """Recover the reported size when MLX arguments omit the field."""

        session = _session()
        _set_backend(session, "mlx")
        session.llm._runtime.model = SimpleNamespace(args=SimpleNamespace())
        session.llm._runtime.mlx_config = {
            "model_type": "qwen3_5",
            "text_config": {"max_position_embeddings": 262144},
        }
        with mock_generation(session, return_value="Answer") as generate:
            session.reply("Question")
        _assert_generation_call(self, generate, [4, 5, 6], 262141)
        self.assertIsNone(session.max_new_tokens)

    def test_mlx_config_precedes_runtime_context(self) -> None:
        """Use the loaded snapshot's metadata before runtime arguments."""

        session = _session()
        _set_backend(session, "mlx")
        session.llm._runtime.model = SimpleNamespace(
            args=SimpleNamespace(max_position_embeddings=128)
        )
        session.llm._runtime.mlx_config = {"max_position_embeddings": 64}
        self.assertEqual(session.llm._runtime.remaining_context(3), 61)
        session.llm._runtime.mlx_config = {"max_position_embeddings": False}
        self.assertEqual(session.llm._runtime.remaining_context(3), 125)

    def test_nested_config_precedes_outer_context(self) -> None:
        """Resolve the text-model rather than outer model context."""

        for backend in ("torch", "mlx"):
            with self.subTest(backend=backend):
                session = _session()
                _set_backend(session, backend)
                config = {
                    "max_position_embeddings": 64,
                    "text_config": {"max_position_embeddings": 32},
                }
                if backend == "mlx":
                    session.llm._runtime.mlx_config = config
                else:
                    session.llm._runtime.model.config = SimpleNamespace(
                        max_position_embeddings=64,
                        text_config=SimpleNamespace(
                            max_position_embeddings=32
                        ),
                    )
                self.assertEqual(session.llm._runtime.remaining_context(3), 29)

    def test_context_field_aliases_and_precedence(self) -> None:
        """Recognize explicit architecture-specific context field names."""

        fields = (
            "max_position_embeddings",
            "n_positions",
            "max_seq_len",
            "max_sequence_length",
            "seq_length",
        )
        for index, field in enumerate(fields):
            with self.subTest(field=field):
                config = {
                    name: 100 + offset
                    for offset, name in enumerate(fields)
                    if offset >= index
                }
                self.assertEqual(
                    _helpers._configured_context_size(config), 100 + index
                )
                self.assertEqual(
                    _helpers._configured_context_size(
                        SimpleNamespace(**config)
                    ),
                    100 + index,
                )
        self.assertEqual(
            _helpers._configured_context_size(
                {
                    "max_position_embeddings": "64",
                    "text_config": {"n_positions": 32},
                    "n_positions": 128,
                }
            ),
            32,
        )
        self.assertEqual(
            _helpers._configured_context_size(
                {
                    "max_position_embeddings": 64,
                    "text_config": {"max_position_embeddings": -1},
                }
            ),
            64,
        )

    def test_context_does_not_use_tokenizer_or_attention_limits(self) -> None:
        """Do not invent a context size from other length metadata."""

        session = _session()
        session.llm._runtime.model.config = SimpleNamespace(
            sliding_window=4096,
            model_max_length=8192,
            rope_scaling={"factor": 4, "original_max_position_embeddings": 64},
        )
        session.llm._runtime.tokenizer.model_max_length = 2048
        with self.assertRaisesRegex(ValueError, "max_new_tokens.*Auto"):
            session.llm._runtime.remaining_context(3)

    def test_auto_budget_uses_rendered_prompt_and_allows_one_token(
        self,
    ) -> None:
        """Budget actual input tokens including retained history."""

        session = _session()
        session.llm._runtime.model.config.max_position_embeddings = 7
        template = session.llm._runtime.tokenizer.apply_chat_template
        template.side_effect = [[4, 5, 6], "prompt", [1] * 6, "prompt"]
        with mock_generation(session, return_value="Answer") as generate:
            session.reply("First")
            self.assertEqual(
                (
                    generate.call_args.args[0],
                    generate.call_args.args[1].max_new_tokens,
                ),
                ([4, 5, 6], 4),
            )
            session.reply("Second")
            self.assertEqual(
                (
                    generate.call_args.args[0],
                    generate.call_args.args[1].max_new_tokens,
                ),
                ([1] * 6, 1),
            )

    def test_auto_budget_failure_does_not_generate_or_commit(self) -> None:
        """Leave the session usable when Auto cannot compute a budget."""

        for backend in ("torch", "mlx"):
            for context_size in (None, 2, 3):
                with self.subTest(backend=backend, size=context_size):
                    session = _session()
                    _set_backend(session, backend)
                    config = {"max_position_embeddings": context_size}
                    session.llm._runtime.model = SimpleNamespace(
                        config=config, args=None
                    )
                    session.llm._runtime.mlx_config = (
                        config if backend == "mlx" else None
                    )
                    with mock_generation(
                        session, return_value="Answer"
                    ) as generate:
                        with self.assertRaises(ValueError):
                            session.reply("Question")
                        generate.assert_not_called()
                        self.assertEqual(session.messages, [])
                        self.assertEqual(session.input_token_total, 0)
                        self.assertEqual(session.output_token_total, 0)
                        session.reply("Question", max_new_tokens=4)
                        _assert_generation_call(self, generate, [4, 5, 6], 4)

    def test_retokenizes_text_with_supported_encoders(self) -> None:
        """Count decoded tokens with both encoder call signatures."""

        tokenizer = Mock()
        tokenizer.encode.return_value = [1, 2]
        self.assertEqual(_helpers._text_token_count(tokenizer, "answer"), 2)
        tokenizer.encode.assert_called_once_with(
            "answer", add_special_tokens=False
        )
        tokenizer.encode.reset_mock()
        tokenizer.encode.side_effect = [TypeError("keyword"), [1, 2, 3]]
        self.assertEqual(_helpers._text_token_count(tokenizer, "answer"), 3)
        self.assertEqual(tokenizer.encode.call_count, 2)
        tokenizer.encode.assert_any_call("answer")

    def test_token_count_returns_none_when_unavailable(self) -> None:
        """Treat supported tokenizer failures as unknown counts."""

        self.assertIsNone(_helpers._text_token_count(object(), "answer"))
        tokenizer = Mock()
        tokenizer.encode.side_effect = ValueError("encode")
        self.assertIsNone(_helpers._text_token_count(tokenizer, "answer"))
        tokenizer.encode.side_effect = TypeError("bad")
        self.assertIsNone(_helpers._text_token_count(tokenizer, "answer"))


if __name__ == "__main__":
    unittest.main()
