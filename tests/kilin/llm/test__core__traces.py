"""Verify generation evidence persisted by real file-backed trace writers.

Native interfaces are controlled without loading weights. The tests inspect
closed JSON files rather than relying on emission calls to a mock logger.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import unittest
from unittest.mock import Mock, patch

import numpy as np

from kilin._model_completion import (
    GenerationCancelled, IncompleteModelResponse,
)
from kilin.chat import ChatSession
from kilin.llm._backends import BackendResult
from kilin.trace_logging import TraceConfig, TraceLogger
from tests.kilin._llm_fakes import fake_llm, fake_torch


_MESSAGES = [{"role": "user", "content": "Question"}]


def _nodes(value):
    """Yield recorded operation nodes without interpreting artifact content."""
    if isinstance(value, dict):
        if isinstance(value.get("event"), dict):
            yield value
        for key, child in value.items():
            if key not in ("event", "details", "exact_content", "completion"):
                yield from _nodes(child)
    elif isinstance(value, list):
        for item in value:
            yield from _nodes(item)


def _response(text, token, reason=None):
    """Represent a native MLX stream response including its terminal token."""
    return SimpleNamespace(text=text, token=token, finish_reason=reason)


class TestGenerationTraces(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "generation.json"
        self.trace = TraceLogger(
            TraceConfig(enabled=True, output_path=self.path,
                        failure_policy="raise"),
            default_directory=self.path.parent,
        )
        self.addCleanup(self.trace.close)

    def _llm(self, backend="mlx", **settings):
        values = dict(temperature=0, max_new_tokens=8,
                      block_unrequested_cjk=False,
                      detect_repetition_thinking=False,
                      detect_repetition_answer=False)
        values.update(settings)
        llm = fake_llm(backend=backend, **values)
        self.addCleanup(llm.close)
        tokenizer = llm._runtime.tokenizer
        tokenizer.eos_token_id = 99
        tokenizer.apply_chat_template.side_effect = (
            lambda messages, tokenize, **kwargs:
            [4, 5, 6] if tokenize else "Prompt"
        )
        return llm

    def _mlx(self, stream):
        native = Mock()
        native.stream_generate.return_value = stream
        modules = {"mlx_lm": native, "mlx_lm.sample_utils": Mock()}
        return patch("kilin.llm._backends.import_module",
                     side_effect=modules.__getitem__)

    def _torch(self, llm, generate):
        runtime = llm._runtime
        runtime.model.generation_config = SimpleNamespace(eos_token_id=99)
        runtime.model.generate = Mock(side_effect=generate)
        runtime.tokenizer.decode.return_value = "  AB\n"
        return patch("kilin.llm._backends.import_module",
                     return_value=fake_torch())

    def _read(self, kind):
        self.trace.close()
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertFalse(payload["trace_incomplete"])
        return sorted(
            (node for node in _nodes(payload)
             if node["event"]["event_type"] == kind),
            key=lambda node: node["event"]["sequence"],
        )

    def _one(self, kind):
        nodes = self._read(kind)
        self.assertEqual(len(nodes), 1, kind)
        return nodes[0]

    def _assert_output(self, *, outcome, raw, ids, complete,
                       finish=None, ids_complete=True, source=None):
        first = self._one("llm.call.input")
        native = self._one("llm.call.started")
        tokens = self._one("llm.call.output.tokens")
        output = self._one("llm.call.output")
        call_id = first["details"]["call_id"]
        for node in (native, tokens, output):
            self.assertEqual(node["details"]["call_id"], call_id)
            self.assertEqual(node["event"]["trace_id"],
                             first["event"]["trace_id"])
        span = native["event"]["span_id"]
        self.assertEqual(tokens["event"]["span_id"], span)
        self.assertEqual(output["details"]["generation_span_id"], span)
        self.assertLess(first["event"]["sequence"],
                        tokens["event"]["sequence"])
        self.assertLess(tokens["event"]["sequence"],
                        output["event"]["sequence"])
        data = output["details"]
        self.assertEqual(data["outcome"], outcome)
        self.assertEqual(data["finish_reason"], finish)
        self.assertEqual(data["output_token_count"], len(ids))
        self.assertIs(data["output_token_count_complete"], complete)
        if source is not None:
            self.assertEqual(data["output_token_count_source"], source)
        self.assertEqual(tokens["details"]["output_token_count"], len(ids))
        self.assertIs(tokens["details"]["output_token_count_complete"],
                      complete)
        self.assertIs(tokens["details"]["output_token_ids_complete"],
                      ids_complete)
        self.assertEqual(tokens["details"]["output_token_ids_observed_count"],
                         sum(token is not None for token in ids))
        self.assertEqual(tokens["exact_content"]["01_output_token_ids"][
            "value"], ids)
        if raw is None:
            self.assertNotIn("exact_content", output)
        else:
            exact = output["exact_content"]
            self.assertEqual(exact["02_raw_generated_text"]["value"], raw)
            self.assertEqual(exact["01_generated_answer"]["value"],
                             raw.strip())
        return data

    def test_mlx_retains_terminal_eos_and_exact_raw_text(self):
        llm = self._llm()
        stream = iter([_response("  A", 70), _response("", 71),
                       _response("B\n", 99, "stop")])
        callback, usage = Mock(), Mock()
        with self._mlx(stream):
            result = llm.generate(_MESSAGES, trace=self.trace,
                                  token_callback=callback,
                                  usage_callback=usage)
        self.assertEqual(result.raw_text, "  AB\n")
        self.assertEqual(result.text, "AB")
        self.assertEqual([call.args for call in callback.call_args_list],
                         [("  A",), ("B\n",)])
        self.assertEqual([call.args for call in usage.call_args_list],
                         [(3, 0), (0, 1), (0, 1), (0, 1)])
        self._assert_output(outcome="returned", raw="  AB\n",
                            ids=[70, 71, 99], complete=True, finish="stop",
                            source="generated_tokens")
        llm._runtime.tokenizer.encode.assert_not_called()

    def test_mlx_missing_id_is_not_reconstructed(self):
        llm = self._llm()
        stream = iter([_response("A", 70), _response("", None),
                       _response("B", 71, "length")])
        with self._mlx(stream):
            result = llm.generate(_MESSAGES, trace=self.trace)
        self.assertEqual(result.output_token_count, 3)
        self._assert_output(outcome="returned", raw="AB",
                            ids=[70, None, 71], complete=True,
                            finish="length", ids_complete=False)
        llm._runtime.tokenizer.encode.assert_not_called()

    def test_mlx_stop_preserves_partial_output_without_history(self):
        llm = self._llm()
        chat = ChatSession(llm, trace=self.trace)
        shown = []
        closed = []

        def stream():
            try:
                yield _response("  A", 70)
                yield _response("B", 71, "stop")
            finally:
                closed.append(True)

        with self._mlx(stream()), self.assertRaises(GenerationCancelled):
            chat.reply("Question", token_callback=shown.append,
                       stop_requested=lambda: bool(shown))
        self.assertEqual(shown, ["  A"])
        self.assertEqual(closed, [True])
        self.assertEqual(chat.messages, [])
        self.assertIsNone(chat.last_result)
        self.assertEqual(chat.output_token_total, 1)
        data = self._assert_output(outcome="cancelled", raw="  A",
                                   ids=[70], complete=True)
        self.assertEqual(data["reason"], "user_stop")

    def test_mlx_failure_preserves_yielded_prefix_as_partial(self):
        llm = self._llm()
        usage = Mock()

        def stream():
            yield _response("A", 70)
            raise RuntimeError("native failure")

        with self._mlx(stream()), self.assertRaisesRegex(
            RuntimeError, "native failure",
        ):
            llm.generate(_MESSAGES, trace=self.trace, usage_callback=usage)
        data = self._assert_output(outcome="failed", raw="A", ids=[70],
                                   complete=False)
        self.assertEqual(data["error_type"], "RuntimeError")
        self.assertEqual(usage.call_args.args, (0, 1))

    def test_mlx_callback_failure_preserves_fragment_and_ids(self):
        llm = self._llm()
        stream = iter([_response("  A", 70)])
        callback = Mock(side_effect=RuntimeError("callback failure"))
        with self._mlx(stream), self.assertRaisesRegex(
            RuntimeError, "callback failure",
        ):
            llm.generate(_MESSAGES, trace=self.trace, token_callback=callback)
        self._assert_output(outcome="failed", raw="  A", ids=[70],
                            complete=False)

    def test_torch_stop_extracts_structured_result_and_accounts_usage(self):
        llm = self._llm("torch")
        chat = ChatSession(llm, trace=self.trace)
        callback = Mock()
        with self._torch(llm, lambda **kw: {
            "sequences": np.array([[4, 5, 6, 70, 71]]),
        }), self.assertRaises(GenerationCancelled):
            chat.reply("Question", stop_requested=lambda: True,
                       token_callback=callback)
        callback.assert_not_called()
        self.assertEqual(chat.messages, [])
        self.assertIsNone(chat.last_result)
        self.assertEqual(chat.input_token_total, 3)
        self.assertEqual(chat.output_token_total, 2)
        self._assert_output(outcome="cancelled", raw="  AB\n",
                            ids=[70, 71], complete=True,
                            source="generated_token_ids")

    @unittest.skipUnless(find_spec("torch") is not None,
                         "Torch is not installed.")
    def test_real_cpu_tensor_cancellation(self):
        import torch

        llm = self._llm("torch")
        runtime = llm._runtime
        runtime.model.generation_config = SimpleNamespace(eos_token_id=99)
        runtime.model.generate = Mock(return_value=torch.tensor(
            [[4, 5, 6, 70, 71]], dtype=torch.long, device="cpu",
        ))
        runtime.tokenizer.decode.return_value = "  AB\n"
        usage = Mock()
        with self.assertRaises(GenerationCancelled):
            llm.generate(_MESSAGES, trace=self.trace,
                         stop_requested=lambda: True, usage_callback=usage)
        self.assertEqual([c.args for c in usage.call_args_list],
                         [(3, 0), (0, 2)])
        self._assert_output(outcome="cancelled", raw="  AB\n",
                            ids=[70, 71], complete=True)

    @unittest.skipUnless(
        all(find_spec(name) is not None
            for name in ("torch", "transformers")),
        "Native CPU generation requires Torch and Transformers.",
    )
    def test_native_cpu_generation_retains_cancelled_result(self):
        import torch
        from transformers import GPT2Config, GPT2LMHeadModel

        llm = self._llm("torch")
        runtime = llm._runtime
        config = GPT2Config(
            vocab_size=16, n_positions=32, n_embd=8, n_layer=1, n_head=1,
            bos_token_id=1, eos_token_id=2, pad_token_id=2,
        )
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            model = GPT2LMHeadModel(config).to("cpu").eval()
            for parameter in model.parameters():
                parameter.zero_()
        runtime.model = model
        model.generation_config.return_dict_in_generate = True
        runtime.tokenizer.eos_token_id = 2
        runtime.tokenizer.decode.side_effect = (
            lambda ids, **kwargs: " ".join(map(str, ids))
        )
        usage = Mock()
        with self.assertRaises(GenerationCancelled):
            llm.generate(_MESSAGES, trace=self.trace,
                         stop_requested=lambda: True, usage_callback=usage)
        self.assertEqual([c.args for c in usage.call_args_list],
                         [(3, 0), (0, 1)])
        self._assert_output(outcome="cancelled", raw="0", ids=[0],
                            complete=True, source="generated_token_ids")

    def test_torch_decode_failure_preserves_ids_and_usage(self):
        llm = self._llm("torch")
        usage = Mock()
        with self._torch(llm, lambda **kw: np.array([[4, 5, 6, 70, 99]])):
            llm._runtime.tokenizer.decode.side_effect = ValueError("decode")
            with self.assertRaisesRegex(ValueError, "decode"):
                llm.generate(_MESSAGES, trace=self.trace,
                             usage_callback=usage)
        self.assertEqual(usage.call_args.args, (0, 2))
        self._assert_output(outcome="failed", raw=None, ids=[70, 99],
                            complete=True, finish="stop")

    def test_torch_cancellation_survives_diagnostic_decode_failure(self):
        llm = self._llm("torch")
        with self._torch(llm, lambda **kw: np.array([[4, 5, 6, 70]])):
            llm._runtime.tokenizer.decode.side_effect = ValueError("decode")
            with self.assertRaises(GenerationCancelled):
                llm.generate(_MESSAGES, trace=self.trace,
                             stop_requested=lambda: True)
        data = self._assert_output(outcome="cancelled", raw=None,
                                   ids=[70], complete=True)
        self.assertEqual(data["observation_errors"]["decode"]["error_type"],
                         "ValueError")

    def test_torch_failed_native_call_retains_exposed_snapshot(self):
        llm = self._llm("torch")
        usage = Mock()

        def generate(**options):
            options["stopping_criteria"][0](
                np.array([[4, 5, 6, 70, 71]]), None)
            raise RuntimeError("native failure")

        with self._torch(llm, generate), self.assertRaisesRegex(
            RuntimeError, "native failure",
        ):
            llm.generate(_MESSAGES, trace=self.trace,
                         stop_requested=lambda: False, usage_callback=usage)
        self.assertEqual(usage.call_args.args, (0, 2))
        self._assert_output(outcome="failed", raw="  AB\n", ids=[70, 71],
                            complete=False,
                            source="stopping_criteria_token_ids")

    def test_torch_failed_call_survives_an_unreadable_snapshot(self):
        llm = self._llm("torch")

        def generate(**options):
            options["stopping_criteria"][0](
                SimpleNamespace(shape=(1, 5), device="cpu"), None)
            raise RuntimeError("native failure")

        with self._torch(llm, generate), self.assertRaisesRegex(
            RuntimeError, "native failure",
        ):
            llm.generate(_MESSAGES, trace=self.trace,
                         stop_requested=lambda: False, usage_callback=Mock())
        details = self._one("llm.call.output")["details"]
        self.assertEqual(details["outcome"], "failed")
        self.assertIsNone(details["output_token_count"])
        self.assertEqual(
            details["observation_errors"]["token_extraction"]["error_type"],
            "TypeError",
        )

    def test_torch_failing_observers_do_not_hide_the_output(self):
        """A stop that fails is the error; a usage observer is a note."""
        llm = self._llm("torch")
        usage = Mock(side_effect=[None, RuntimeError("usage")])
        with self._torch(
            llm, lambda **kw: np.array([[4, 5, 6, 70]]),
        ), self.assertRaisesRegex(RuntimeError, "stop button"):
            llm.generate(
                _MESSAGES, trace=self.trace, usage_callback=usage,
                stop_requested=Mock(side_effect=RuntimeError("stop button")),
            )
        data = self._assert_output(outcome="failed", raw="  AB\n",
                                   ids=[70], complete=True)
        self.assertEqual(data["observation_errors"]["usage_callback"], {
            "error_type": "RuntimeError", "message": "usage",
        })

    def test_empty_reply_records_rejection_and_native_observations(self):
        llm = self._llm()
        chat = ChatSession(llm, trace=self.trace)
        with self._mlx(iter([_response(" \n", 99, "stop")])):
            with self.assertRaises(IncompleteModelResponse) as caught:
                chat.reply("Question")
        self.assertEqual(caught.exception.raw_text, " \n")
        self.assertEqual(chat.messages, [])
        self.assertIsNone(chat.last_result)
        data = self._assert_output(outcome="incomplete", raw=" \n",
                                   ids=[99], complete=True, finish="stop")
        self.assertEqual(data["reason"], "empty_answer")

    def test_empty_stream_distinguishes_zero_tokens_from_unknown(self):
        llm = self._llm()
        with self._mlx(iter(())), self.assertRaises(IncompleteModelResponse):
            llm.generate(_MESSAGES, trace=self.trace)
        self._assert_output(outcome="incomplete", raw="", ids=[],
                            complete=True)

    def test_mlx_repetition_retains_ids_and_flushed_text(self):
        llm = self._llm(max_new_tokens=1000, detect_repetition_answer=True)
        llm._runtime.tokenizer.get_added_vocab.return_value = {
            "<think>": 10000, "</think>": 10001,
        }
        detokenizer = Mock()
        detokenizer.text = "x" * 640 + " tail"
        llm._runtime.tokenizer.detokenizer = detokenizer
        chat = ChatSession(llm, trace=self.trace)
        stream = (_response("x", 1) for _ in range(1000))
        with self._mlx(stream), self.assertRaises(IncompleteModelResponse):
            chat.reply("Question")
        self.assertEqual(chat.messages, [])
        self.assertEqual(chat.last_result.raw_text, detokenizer.text)
        data = self._assert_output(
            outcome="returned", raw=detokenizer.text, ids=[1] * 640,
            complete=True, finish="repetition",
        )
        self.assertTrue(data["repetition"]["detected"])
        self.assertEqual(data["repetition"]["phase"], "answer")

    def test_error_before_output_leaves_text_and_usage_unknown(self):
        def stream():
            raise RuntimeError("native failure")
            yield

        llm = self._llm()
        with self._mlx(stream()), self.assertRaisesRegex(
            RuntimeError, "native failure",
        ):
            llm.generate(_MESSAGES, trace=self.trace)
        node = self._one("llm.call.output")
        self.assertEqual(node["details"]["outcome"], "failed")
        self.assertIsNone(node["details"]["output_token_count"])
        self.assertIsNone(node["details"]["output_token_count_complete"])
        self.assertNotIn("exact_content", node)
        self.assertEqual(self._read("llm.call.output.tokens"), [])

    def test_result_callback_failure_keeps_raw_observation_once(self):
        llm = self._llm()
        callback = Mock(side_effect=RuntimeError("result consumer"))
        with patch.object(llm._runtime, "generate", return_value=BackendResult(
            "  Answer\n", "stop", 2, "generated_tokens",
        )), self.assertRaisesRegex(RuntimeError, "result consumer"):
            llm.generate(_MESSAGES, trace=self.trace,
                         result_callback=callback)
        node = self._one("llm.call.output")
        self.assertEqual(node["details"]["outcome"], "failed")
        self.assertEqual(node["details"]["output_token_count"], 2)
        self.assertEqual(node["exact_content"]["02_raw_generated_text"][
            "value"], "  Answer\n")
        callback.assert_called_once()

    def test_repeated_calls_in_same_turn_have_distinct_identities(self):
        llm = self._llm()
        for token in (70, 71):
            with self._mlx(iter([_response(str(token), token, "stop")])):
                llm.generate(_MESSAGES, trace=self.trace,
                             trace_turn_id="turn-1")
        inputs = self._read("llm.call.input")
        outputs = self._read("llm.call.output")
        tokens = self._read("llm.call.output.tokens")
        self.assertEqual(len(inputs), 2)
        self.assertEqual(len(outputs), 2)
        self.assertEqual(len(tokens), 2)
        ids = {node["details"]["call_id"] for node in inputs}
        self.assertEqual(len(ids), 2)
        for nodes in (outputs, tokens):
            self.assertEqual({node["details"]["call_id"] for node in nodes},
                             ids)
            self.assertTrue(all(node["event"]["turn_id"] == "turn-1"
                                for node in nodes))
        for node, token in zip(tokens, (70, 71), strict=True):
            self.assertEqual(node["exact_content"]["01_output_token_ids"][
                "value"], [token])
