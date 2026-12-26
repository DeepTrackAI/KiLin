"""Generate with the adapters of both backends.

The functions of PyTorch and MLX are replaced, so no model is loaded. The
tests check the tokens that are counted, why a reply ends, what a stop does,
and the tokens that must not be generated.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from kilin._model_completion import GenerationCancelled
from kilin.llm import GenericLLM, _backends, _core, _helpers
from tests.kilin._llm_fakes import (
    fake_chat as _session, mock_generation, run_backend as _run_backend,
    torch_inputs as _torch_inputs,
)


class TestTorchGeneration(unittest.TestCase):
    """Test PyTorch token generation using an isolated tensor interface."""

    def test_greedy_generation_tracks_tokens_and_stop_reason(self) -> None:
        """Decode new IDs, account for tokens, and recognize EOS."""
        session = _session()
        torch, model, _ = _torch_inputs([7, 99])
        session.llm._runtime.model = model
        session.llm._runtime.tokenizer.eos_token_id = 99
        session.llm._runtime.tokenizer.decode.return_value = "Answer"
        with patch.object(_backends, "import_module", return_value=torch):
            answer = _run_backend(session, [4, 5], 4)
        self.assertEqual(answer.text, "Answer")
        self.assertEqual(session.output_token_total, 2)
        self.assertEqual(answer.finish_reason, "stop")
        self.assertEqual(answer.output_token_count, 2)
        self.assertEqual(
            answer.output_token_count_source, "generated_token_ids"
        )
        self.assertEqual(model.generate.call_args.kwargs["max_new_tokens"], 4)
        self.assertFalse(model.generate.call_args.kwargs["do_sample"])
        self.assertNotIn("temperature", model.generate.call_args.kwargs)
        torch.tensor.assert_called_once_with(
            [[4, 5]], dtype="long", device="cpu"
        )
        self.assertIs(
            model.generate.call_args.kwargs["input_ids"],
            torch.tensor.return_value,
        )
        self.assertIs(
            model.generate.call_args.kwargs["attention_mask"],
            torch.ones_like.return_value,
        )
        session.llm._runtime.tokenizer.decode.assert_called_once_with(
            [7, 99], skip_special_tokens=True
        )

    def test_sampling_and_length_finish_reason(self) -> None:
        """Pass positive temperatures and detect budget exhaustion."""
        session = _session(temperature=0.8)
        torch, model, _ = _torch_inputs([7, 8])
        session.llm._runtime.model = model
        session.llm._runtime.tokenizer.eos_token_id = 99
        with patch.object(_backends, "import_module", return_value=torch):
            result = _run_backend(session, [4], 2)
        options = model.generate.call_args.kwargs
        self.assertTrue(options["do_sample"])
        self.assertEqual(options["temperature"], 0.8)
        self.assertEqual(result.finish_reason, "length")
        self.assertEqual(session.output_token_total, 2)

    def test_multiple_eos_ids_are_recognized(self) -> None:
        """Accept sequence-valued EOS configuration from the model."""
        session = _session()
        torch, model, _ = _torch_inputs([7, 88])
        model.generation_config.eos_token_id = [88, 99]
        session.llm._runtime.model = model
        with patch.object(_backends, "import_module", return_value=torch):
            result = _run_backend(session, [4], 2)
        self.assertEqual(result.finish_reason, "stop")

    def test_falls_back_to_tokenizer_eos_when_model_has_none(self) -> None:
        """Use tokenizer EOS when generation configuration omits it."""
        session = _session()
        torch, model, _ = _torch_inputs([7, 99])
        model.generation_config.eos_token_id = None
        session.llm._runtime.model = model
        session.llm._runtime.tokenizer.eos_token_id = 99
        with patch.object(_backends, "import_module", return_value=torch):
            result = _run_backend(session, [4], 2)
        self.assertEqual(result.finish_reason, "stop")

    def test_stop_ends_generation_without_a_reply(self) -> None:
        """Stop is a stopping criterion; a stopped reply is not returned."""
        session = _session()
        torch, model, _ = _torch_inputs([7, 8])
        session.llm._runtime.model = model
        stopped = False
        session.stop_requested = lambda: stopped
        with patch.object(_backends, "import_module", return_value=torch):
            _run_backend(session, [4], 2)
            (criterion,) = model.generate.call_args.kwargs["stopping_criteria"]
            criterion(Mock(shape=(1, 3)), None)
            self.assertEqual(torch.full.call_args.args[1], False)
            stopped = True
            with self.assertRaises(GenerationCancelled):
                _run_backend(session, [4], 2)

    def test_no_stopping_criterion_without_stop(self) -> None:
        """Generation options are unchanged when Stop is not offered."""
        session = _session()
        torch, model, _ = _torch_inputs([7, 8])
        session.llm._runtime.model = model
        with patch.object(_backends, "import_module", return_value=torch):
            _run_backend(session, [4], 2)
        self.assertNotIn("stopping_criteria", model.generate.call_args.kwargs)

    def test_generation_failure_propagates(self) -> None:
        """Do not account for tokens when model.generate raises."""
        session = _session()
        torch, model, _ = _torch_inputs([])
        model.generate.side_effect = RuntimeError("inference")
        session.llm._runtime.model = model
        with patch.object(_backends, "import_module", return_value=torch):
            with self.assertRaisesRegex(RuntimeError, "inference"):
                _run_backend(session, [4], 3)
        self.assertEqual(session.output_token_total, 0)


class TestMlxGeneration(unittest.TestCase):
    """Test MLX streaming, callback delivery, and token accounting."""

    def test_streaming_counts_empty_decoded_fragments(self) -> None:
        """Count each generated token while emitting only text fragments."""
        session = _session(temperature=0.4, backend="mlx")
        responses = [
            SimpleNamespace(text="A", finish_reason=None),
            SimpleNamespace(text="", finish_reason=None),
            SimpleNamespace(text="B", finish_reason="stop"),
        ]
        mlx_lm = Mock()
        mlx_lm.stream_generate.return_value = iter(responses)
        sampling = Mock()
        sampling.make_sampler.return_value = object()
        modules = {"mlx_lm": mlx_lm, "mlx_lm.sample_utils": sampling}
        callback = Mock()
        with patch.object(_backends, "import_module", side_effect=modules.get):
            answer = _run_backend(session, [4, 5], 5, token_callback=callback)
        self.assertEqual(answer.text, "AB")
        self.assertEqual(session.output_token_total, 3)
        self.assertEqual(answer.output_token_count, 3)
        self.assertEqual(answer.output_token_count_source, "generated_tokens")
        self.assertEqual(answer.finish_reason, "stop")
        sampling.make_sampler.assert_called_once_with(temp=0.4)
        self.assertEqual(
            mlx_lm.stream_generate.call_args.kwargs["prompt"], [4, 5]
        )
        self.assertEqual(
            mlx_lm.stream_generate.call_args.kwargs["max_tokens"], 5
        )
        self.assertEqual(
            [call.args[0] for call in callback.call_args_list], ["A", "B"]
        )

    def test_callback_error_interrupts_stream(self) -> None:
        """Propagate callback errors after accounting for the streamed ID."""
        session = _session(backend="mlx")
        mlx_lm = Mock()
        mlx_lm.stream_generate.return_value = iter(
            [SimpleNamespace(text="A", finish_reason=None)]
        )
        sampling = Mock()
        modules = {"mlx_lm": mlx_lm, "mlx_lm.sample_utils": sampling}
        callback = Mock(side_effect=RuntimeError("callback"))
        with patch.object(_backends, "import_module", side_effect=modules.get):
            with self.assertRaisesRegex(RuntimeError, "callback"):
                _run_backend(session, [4], 3, token_callback=callback)
        self.assertEqual(session.output_token_total, 1)

    def test_stop_ends_the_stream_at_the_next_token(self) -> None:
        """Stop after the first token: it is shown, then the reply ends."""
        session = _session(backend="mlx")
        responses = [
            SimpleNamespace(text="A", finish_reason=None),
            SimpleNamespace(text="B", finish_reason=None),
        ]
        mlx_lm = Mock()
        mlx_lm.stream_generate.return_value = iter(responses)
        modules = {"mlx_lm": mlx_lm, "mlx_lm.sample_utils": Mock()}
        shown: list[str] = []
        session.stop_requested = lambda: bool(shown)
        with patch.object(_backends, "import_module", side_effect=modules.get):
            with self.assertRaises(GenerationCancelled):
                _run_backend(
                    session, [4], 3, token_callback=shown.append
                )
        self.assertEqual(shown, ["A"])
        self.assertEqual(session.output_token_total, 1)


class TestUnpromptedScriptBlocking(unittest.TestCase):
    """Block Chinese, Japanese, and Korean tokens unless the input has them."""

    @staticmethod
    def _tokenizer() -> Mock:
        """Create a tokenizer whose vocabulary mixes scripts."""

        pieces = {
            0: "The",
            1: " first",
            2: "优先",
            3: "、",
            4: "é",
            5: "の",
        }
        tokenizer = Mock()
        tokenizer.get_vocab.return_value = {
            text: token for token, text in pieces.items()
        }
        tokenizer.decode.side_effect = lambda ids, **_: pieces.get(ids[0], "x")
        tokenizer.apply_chat_template.return_value = [4, 5, 6]
        return tokenizer

    def test_finds_tokens_with_cjk_characters(self) -> None:
        """Only tokens containing CJK script characters are found."""

        self.assertEqual(_helpers._cjk_token_ids(self._tokenizer()), (2, 5))
        self.assertEqual(_helpers._cjk_token_ids(Mock()), ())

    def test_reply_blocks_only_without_cjk_input(self) -> None:
        """English input blocks the tokens; CJK input allows them."""

        session = _session()
        session.llm._runtime.tokenizer = self._tokenizer()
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
        session.llm._runtime.tokenizer = self._tokenizer()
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
        session.llm._runtime.tokenizer = self._tokenizer()
        with mock_generation(session, return_value="Answer") as generate:
            session.reply("Which device is used?")
        self.assertEqual(generate.call_args.args[2].blocked_token_ids, ())
        with patch.object(_core, "load_backend"):
            with self.assertRaisesRegex(ValueError, "block_unrequested_cjk"):
                GenericLLM(
                    "group/model", backend="torch", block_unrequested_cjk=1
                )

    def test_torch_generation_suppresses_blocked_tokens(self) -> None:
        """PyTorch generation receives the blocked IDs."""
        session = _session()
        torch, model, _ = _torch_inputs([7, 99])
        session.llm._runtime.model = model
        session.llm._runtime.tokenizer = self._tokenizer()
        session.llm._runtime.tokenizer.eos_token_id = 99
        with patch.object(_backends, "import_module", return_value=torch):
            _run_backend(
                session,
                [4, 5],
                4,
                blocked_token_ids=session.llm._runtime.blocked_token_ids(True),
            )
        self.assertEqual(
            model.generate.call_args.kwargs["suppress_tokens"], [2, 5]
        )

    def test_mlx_generation_uses_a_logits_processor(self) -> None:
        """MLX generation masks the blocked IDs with minus infinity."""
        numpy = __import__("numpy")
        session = _session(backend="mlx")
        session.llm._runtime.tokenizer = self._tokenizer()
        mlx_lm = Mock()
        mlx_lm.stream_generate.return_value = iter(
            [SimpleNamespace(text="A", finish_reason="stop")]
        )
        modules = {
            "mlx_lm": mlx_lm,
            "mlx_lm.sample_utils": Mock(),
            "mlx.core": SimpleNamespace(array=numpy.asarray),
            "numpy": numpy,
        }
        with (
            patch.object(_backends, "import_module", side_effect=modules.get),
            patch.object(_helpers, "import_module", side_effect=modules.get),
        ):
            _run_backend(
                session,
                [4, 5],
                5,
                blocked_token_ids=session.llm._runtime.blocked_token_ids(True),
            )
            (processor,) = mlx_lm.stream_generate.call_args.kwargs[
                "logits_processors"
            ]
            logits = processor(None, numpy.zeros((1, 6), dtype="float32"))
        self.assertEqual(
            numpy.isinf(logits[0]).tolist(),
            [False, False, True, False, False, True],
        )

    def test_nothing_blocked_keeps_generation_options(self) -> None:
        """Without blocked tokens, MLX gets no logits processor."""
        session = _session(backend="mlx")
        mlx_lm = Mock()
        mlx_lm.stream_generate.return_value = iter(
            [SimpleNamespace(text="A", finish_reason="stop")]
        )
        modules = {"mlx_lm": mlx_lm, "mlx_lm.sample_utils": Mock()}
        with patch.object(_backends, "import_module", side_effect=modules.get):
            _run_backend(session, [4, 5], 5)
        self.assertNotIn(
            "logits_processors", mlx_lm.stream_generate.call_args.kwargs
        )


if __name__ == "__main__":
    unittest.main()
