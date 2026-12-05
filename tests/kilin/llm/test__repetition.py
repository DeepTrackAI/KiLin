"""Exercise deterministic phase-aware stopping without loading model weights.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from kilin._model_completion import (
    GenerationCancelled, IncompleteModelResponse, require_complete_reply,
)
from kilin.chat import ChatSession
from kilin.llm import GenerationSettings, inspect_llm_settings
from kilin.llm._backends import BackendResult, CallState, TorchBackend
from kilin.llm._repetition import (
    RepetitionMonitor, RepetitionPolicy, thinking_markers,
)
from kilin.llm._preferences import resolve_overrides
from kilin.trace_logging import NullTraceLogger
from tests.kilin._llm_fakes import fake_llm
from tests.kilin.llm.test__calls import _trace


# Dedicated markers are deliberately outside the synthetic ordinary tokens.
_MARKERS = (10000, 10001)
_MESSAGES = [{"role": "user", "content": "Question"}]


def _monitor(*, initial=True, markers=_MARKERS, answer=False):
    """Use production thresholds with a controlled phase protocol.

    Parameters
    ----------
    initial: bool or None, optional
        Initial prompt opener observation.
    markers: tuple or None, optional
        Dedicated thinking IDs.
    answer: bool, optional
        Opt into monitoring other phases.

    """
    return RepetitionMonitor(
        RepetitionPolicy(), markers, initial, True, answer,
    )


def _feed(monitor, tokens):
    """Return the one-based index of the first detection, or None.

    Parameters
    ----------
    monitor: RepetitionMonitor
        Current call's observer.
    tokens: iterable of int
        Generated token IDs, never the prompt.

    """
    for index, token in enumerate(tokens, 1):
        if monitor.observe(token):
            return index
    return None


class TestDetector(unittest.TestCase):
    def test_constant_and_interleaved_phrases_stop_deterministically(self):
        for tokens in (
            [1] * 1000,
            [1, 2, 3, 4] * 300,
            [token for i in range(160)
             for token in [1, 2, 3, 4, 5, 6, 100 + i]],
        ):
            with self.subTest(length=len(tokens)):
                monitor = _monitor()
                first = _feed(monitor, tokens)
                self.assertEqual(first, 640)
                self.assertEqual(_feed(_monitor(), tokens), first)
                self.assertTrue(monitor.report()["detected"])
                self.assertLessEqual(len(monitor.tokens), 512)

    def test_diverse_and_transient_repetition_does_not_stop(self):
        self.assertIsNone(_feed(_monitor(), range(2000)))
        self.assertIsNone(_feed(_monitor(), [1] * 200 + list(range(2000))))
        # A long recurring structural prefix alone is not sufficient.
        rows = [token for i in range(200)
                for token in [1, 2, 3, 100 + i * 6, 101 + i * 6,
                              102 + i * 6, 103 + i * 6, 104 + i * 6,
                              105 + i * 6]]
        self.assertIsNone(_feed(_monitor(), rows))

    def test_phase_transition_resets_evidence_and_protects_final_answer(self):
        monitor = _monitor()
        tokens = [1] * 575 + [_MARKERS[1]] + [2] * 1500
        self.assertIsNone(_feed(monitor, tokens))
        self.assertEqual(monitor.phase, "answer")
        self.assertEqual(monitor.consecutive, 0)
        self.assertEqual(len(monitor.tokens), 0)
        self.assertEqual(_feed(monitor, [_MARKERS[0]] + [3] * 640), 641)

    def test_unknown_phase_and_explicit_final_answer_opt_in(self):
        self.assertIsNone(_feed(_monitor(markers=None), [2] * 2000))
        self.assertIsNone(_feed(_monitor(initial=False), [2] * 2000))
        self.assertEqual(_feed(_monitor(initial=False, answer=True),
                               [2] * 2000), 640)
        self.assertEqual(_feed(_monitor(markers=None, answer=True),
                               [2] * 2000), 640)

    def test_marker_detection_requires_dedicated_distinct_ids(self):
        tokenizer = Mock()
        tokenizer.get_added_vocab.return_value = {
            "<think>": 1, "</think>": 2,
        }
        self.assertEqual(thinking_markers(tokenizer), (1, 2))
        for vocab in ({}, {"<think>": 1, "</think>": 1},
                      {"<think>": True, "</think>": 2}):
            tokenizer.get_added_vocab.return_value = vocab
            self.assertIsNone(thinking_markers(tokenizer))
        for kwargs in ({"window": 0}, {"stride": 999}, {"density": 0},
                       {"patterns": ((1000, 3),)}):
            with self.assertRaises(ValueError):
                replace(RepetitionPolicy(), **kwargs)


class TestRepetitionSettings(unittest.TestCase):
    def test_schema_flags_and_saved_validation(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "config.json").write_text("{}", encoding="utf-8")
            view = inspect_llm_settings(str(path), "torch", True, 1., {})
        rows = {item["name"]: item for item in view["parameters"]}
        self.assertTrue(rows["detect_repetition_thinking"]["value"])
        self.assertFalse(rows["detect_repetition_answer"]["value"])
        self.assertEqual(rows["detect_repetition_thinking"]["activity"],
                         "conditional")
        values = {"detect_repetition_thinking": False}
        self.assertEqual(resolve_overrides(values, "mlx"), (values, ()))
        self.assertEqual(GenerationSettings().updated(values).to_dict()[
            "detect_repetition_thinking"], False)
        with self.assertRaises(ValueError):
            resolve_overrides({"detect_repetition_answer": 1}, "torch")

    def test_call_local_policy_and_independent_calls(self):
        llm = fake_llm(max_new_tokens=1000, thinking=True)
        self.addCleanup(llm.close)
        tokenizer = llm._runtime.tokenizer
        tokenizer.get_added_vocab.return_value = dict(zip(
            ("<think>", "</think>"), _MARKERS,
        ))
        tokenizer.apply_chat_template.side_effect = (
            lambda messages, tokenize, **kwargs:
            [1, 2, 3] if tokenize else "Prompt <think>\n"
        )

        def generate(tokens, settings, call):
            if call.repetition is None:
                return BackendResult("Answer", "stop", 1)
            self.assertEqual(call.repetition.generated, 0)
            _feed(call.repetition, [3] * 640)
            return BackendResult("draft", "repetition", 640)

        trace = _trace()
        with patch.object(llm._runtime, "generate", side_effect=generate):
            first = llm.generate(_MESSAGES, trace=trace)
            second = llm.generate(_MESSAGES)
            independent = llm.generate(_MESSAGES, inherit_sampling=False)
        self.assertEqual(first.finish_reason, "repetition")
        self.assertEqual(first.repetition, second.repetition)
        self.assertTrue(dict(first.repetition)["detected"])
        self.assertEqual(dict(first.repetition)["phase"], "thinking")
        self.assertTrue(first.prompt_opens_thinking)
        self.assertEqual(independent.finish_reason, "stop")
        self.assertFalse(independent.resolved_settings.to_dict()[
            "detect_repetition_thinking"])
        self.assertFalse(independent.repetition)
        output = [c.kwargs["data"] for c in trace.emit.call_args_list
                  if c.args[0] == "llm.call.output"][-1]
        self.assertTrue(output["repetition"]["detected"])

    def test_chat_repetition_retains_result_but_not_history(self):
        llm = fake_llm(max_new_tokens=1000)
        self.addCleanup(llm.close)
        chat = ChatSession(llm)
        before = list(chat.messages)
        with patch.object(llm._runtime, "generate", return_value=BackendResult(
            "<think>draft", "repetition", 640,
        )) as generate, self.assertRaises(IncompleteModelResponse) as caught:
            chat.reply("Question")
        self.assertEqual(caught.exception.reason, "repetition")
        self.assertEqual(chat.messages, before)
        self.assertEqual(chat.last_result.finish_reason, "repetition")
        self.assertEqual(chat.last_result.raw_text, "<think>draft")
        self.assertFalse(llm.closed)
        generate.assert_called_once()
        with self.assertRaises(IncompleteModelResponse) as caught:
            require_complete_reply("Draft", "repetition",
                                   repetition_phase="thinking")
        self.assertEqual(caught.exception.raw_text, "<think>Draft")

    def test_blank_decoded_repetition_keeps_native_reason_and_usage(self):
        llm = fake_llm(max_new_tokens=1000)
        self.addCleanup(llm.close)
        chat = ChatSession(llm)
        with patch.object(llm._runtime, "generate", return_value=BackendResult(
            "   ", "repetition", 640,
        )), self.assertRaises(IncompleteModelResponse) as caught:
            chat.reply("Question")
        self.assertEqual(caught.exception.reason, "repetition")
        self.assertEqual(chat.last_result.raw_text, "   ")
        self.assertEqual(chat.last_result.output_token_count, 640)
        self.assertEqual(chat.messages, [])



class TestBackendRepetition(unittest.TestCase):
    def test_mlx_early_stop_closes_stream_counts_and_flushes(self):
        llm = fake_llm(backend="mlx", max_new_tokens=1000)
        self.addCleanup(llm.close)
        runtime = llm._runtime
        closed = []
        consumed = []

        def stream(*args, **kwargs):
            try:
                for i in range(1000):
                    consumed.append(i)
                    yield SimpleNamespace(text="x", token=1,
                                          finish_reason=None)
            finally:
                closed.append(True)

        detokenizer = Mock()
        detokenizer.text = "x" * 640 + " tail"
        runtime.tokenizer.detokenizer = detokenizer
        backend, sampler = Mock(), Mock()
        backend.stream_generate = stream
        callback, usage = Mock(), Mock()
        monitor = _monitor()
        state = CallState(NullTraceLogger(), token_callback=callback,
                          usage_callback=usage, repetition=monitor)
        with patch("kilin.llm._backends.import_module", side_effect=lambda n:
                   backend if n == "mlx_lm" else sampler):
            result = runtime.generate([1, 2], llm.settings, state)
        self.assertEqual(result.finish_reason, "repetition")
        self.assertEqual(result.output_token_count, 640)
        self.assertEqual(len(consumed), 640)
        self.assertEqual(closed, [True])
        self.assertEqual(usage.call_count, 640)
        self.assertEqual(result.text, detokenizer.text)
        detokenizer.finalize.assert_called_once()
        self.assertEqual(callback.call_args.args, (" tail",))

    def test_torch_stopping_criterion_observes_generated_ids_only(self):
        from importlib.util import find_spec

        if find_spec("torch") is None:
            self.skipTest("PyTorch is not installed.")
        import torch

        runtime = TorchBackend("example/model")
        runtime.device = "cpu"
        runtime.tokenizer = Mock(eos_token_id=9999)
        runtime.tokenizer.decode.return_value = "draft"
        runtime.model = Mock(generation_config=SimpleNamespace(
            eos_token_id=9999,
        ))
        prompt = [4] * 800
        seen = []

        def generate(**options):
            ids = options["input_ids"]
            for i in range(1000):
                ids = torch.cat((ids, torch.tensor([[2]])), dim=1)
                seen.append(i)
                if bool(options["stopping_criteria"][0](ids, None)[0]):
                    break
            return ids

        runtime.model.generate.side_effect = generate
        settings = GenerationSettings(max_new_tokens=1000).updated({
            "detect_repetition_thinking": True,
        })
        state = CallState(NullTraceLogger(), repetition=_monitor())
        result = runtime.generate(prompt, settings, state)
        self.assertEqual(len(seen), 640)
        self.assertEqual(result.finish_reason, "repetition")
        self.assertEqual(result.output_token_count, 640)
        self.assertNotIn("detect_repetition_thinking",
                         runtime.model.generate.call_args.kwargs)

    def test_cancellation_precedes_detection(self):
        llm = fake_llm(backend="mlx", max_new_tokens=1000)
        self.addCleanup(llm.close)
        monitor = _monitor()
        _feed(monitor, [1] * 639)
        backend, sampler = Mock(), Mock()
        backend.stream_generate.return_value = iter([
            SimpleNamespace(text="x", token=1, finish_reason=None),
        ])
        state = CallState(NullTraceLogger(), stop_requested=lambda: True,
                          repetition=monitor)
        with patch("kilin.llm._backends.import_module", side_effect=lambda n:
                   backend if n == "mlx_lm" else sampler):
            with self.assertRaises(GenerationCancelled):
                llm._runtime.generate([1], llm.settings, state)
        self.assertFalse(monitor.detected)
