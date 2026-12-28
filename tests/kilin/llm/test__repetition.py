"""Exercise deterministic phase-aware stopping without loading model weights.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from dataclasses import replace
from itertools import cycle, islice
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from kilin._model_completion import (
    GenerationCancelled, IncompleteModelResponse, require_complete_reply,
)
from kilin.answering import side_reply
from kilin.chat import ChatSession
from kilin.llm import (
    GenerationSettings, inspect_llm_settings, write_llm_overrides,
)
from kilin.llm._backends import BackendResult, CallState, TorchBackend
from kilin.llm._repetition import (
    RepetitionMonitor, RepetitionPolicy, thinking_markers,
)
from kilin.llm._preferences import resolve_overrides
from kilin.trace_logging import NullTraceLogger
from tests.kilin._llm_fakes import _trace, fake_llm, fake_torch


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

    def test_answers_may_repeat_what_was_asked_for(self):
        """230 asks: "write 80 numbered lines each containing the words
        'sample measured'". Qwen writes numbers digit by digit, so number
        lists and JSON repeat short sequences even more.

        """
        cases = {
            # Eight of eleven tokens recur in every line.
            "numbered lines": [
                token for i in range(80)
                for token in (1000 + i, *range(1, 9), 2000 + i, 3000 + i)],
            # One token per character.
            "numbers": [ord(c) for i in range(1, 401) for c in f"{i}\n"],
            "JSON": [ord(c) for i in range(100)
                     for c in f'{{"t": {i}, "v": {i * 37 % 90 / 10}}}, '],
        }
        for name, tokens in cases.items():
            with self.subTest(output=name):
                # Thinking that looks like this is stopped.
                self.assertIsNotNone(_feed(_monitor(), tokens))
                for markers in (_MARKERS, None):  # answer, unknown phase
                    monitor = _monitor(initial=False, markers=markers,
                                       answer=True)
                    self.assertIsNone(_feed(monitor, tokens))
                    self.assertGreater(monitor.checked, 3)
                    self.assertLess(monitor.peak_density, 0.65)

    def test_looping_answer_stops_long_before_the_limit(self):
        """170 Q6 at eebe901: four sentences, 126 tokens, repeat from token
        200 to the limit of 4,096. The recorded ids stop at 832 as well.

        """
        answer = [*range(200), *islice(cycle(range(1000, 1126)), 3896)]
        monitor = _monitor(initial=False, answer=True)
        self.assertEqual(_feed(monitor, answer), 832)
        self.assertEqual(monitor.phase, "answer")
        policy = monitor.report()["policy"]
        self.assertEqual(policy["answer_density"], 0.9)
        self.assertEqual(policy["answer_patterns"], ((16, 2),))

    def test_looping_answer_with_a_running_number_stops(self):
        """Light answers 170 Q4 with "[19] SI.tex describes the software
        architecture in Section 3.1.1, but does not mention […]" for every
        passage: only the number changes.

        """
        lines = [token for i in range(1, 100)
                 for token in (*map(ord, f"[{i}]"), *range(200, 224))]
        self.assertEqual(_feed(_monitor(initial=False, answer=True), lines),
                         640)

    def test_each_phase_keeps_its_own_evidence(self):
        # Six of ten tokens recur, in runs of six.
        rows = [token for i in range(200) for token in (
            *range(1, 7), *range(1000 + 4 * i, 1004 + 4 * i))]
        for policy, thinking, answer in (
            (RepetitionPolicy(density=0.5), 640, None),
            (RepetitionPolicy(density=0.5, answer_density=0.5), 640, None),
            (RepetitionPolicy(answer_density=0.5, answer_patterns=((6, 4),)),
             None, 640),
        ):
            for initial, expected in ((True, thinking), (False, answer)):
                with self.subTest(policy=policy, thinking=initial):
                    monitor = RepetitionMonitor(policy, _MARKERS, initial,
                                                True, True)
                    self.assertEqual(_feed(monitor, rows), expected)

    def test_detection_is_final_and_can_be_disabled(self):
        monitor = _monitor()
        self.assertEqual(_feed(monitor, [1] * 1000), 640)
        self.assertTrue(monitor.observe(2))
        self.assertEqual(monitor.generated, 640)
        monitor = _monitor()
        monitor.disable("Unknown tokens.")
        self.assertIsNone(_feed(monitor, [1] * 1000))
        self.assertEqual(monitor.generated, 0)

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
        for other in (object(), Mock(get_added_vocab=lambda: None),
                      Mock(get_added_vocab=Mock(side_effect=ValueError))):
            self.assertIsNone(thinking_markers(other))
        for kwargs in ({"window": 0}, {"stride": 999}, {"density": 0},
                       {"answer_density": 0}, {"answer_density": 1.1},
                       {"answer_density": True}, {"answer_patterns": ()},
                       {"answer_patterns": ((16, 1),)},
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
        for name in ("detect_repetition_thinking", "detect_repetition_answer"):
            self.assertTrue(rows[name]["value"])
            self.assertEqual(rows[name]["source"], "class_default")
            self.assertEqual(rows[name]["activity"], "conditional")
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

    def test_answer_detection_covers_replies_but_not_tool_calls(self):
        """A tool call is monitored only when a setting turns it on."""

        name = "detect_repetition_answer"
        for instance, saved, reply, tool in (
            ({}, {}, (True, "class_default"), (False, "side_call_policy")),
            ({name: True}, {}, (True, "instance"), (True, "instance")),
            ({name: False}, {}, (False, "instance"), (False, "instance")),
            ({}, {name: True}, (True, "project_override"),
             (True, "project_override")),
            ({}, {name: False}, (False, "project_override"),
             (False, "project_override")),
            # The project's saved value comes after the instance's.
            ({name: False}, {name: True}, (True, "project_override"),
             (True, "project_override")),
        ):
            with (self.subTest(instance=instance, saved=saved),
                  TemporaryDirectory() as directory):
                llm = fake_llm(max_new_tokens=1000, **instance)
                self.addCleanup(llm.close)
                llm._runtime.tokenizer.get_added_vocab.return_value = {
                    "<think>": _MARKERS[0], "</think>": _MARKERS[1],
                }
                chat = ChatSession(llm)
                if saved:
                    (Path(directory) / "profile.ini").touch()
                    write_llm_overrides(directory, llm.model_id, llm.backend,
                                        False, saved)
                    chat.bind_project_generation(Path(directory), {
                        "temperature": 0.0, "thinking_temperature": 1.0,
                        "thinking": False, "max_new_tokens": 1000,
                    })
                monitors = []

                def generate(tokens, settings, call, seen=monitors):
                    seen.append(call.repetition)
                    return BackendResult("Answer", "stop", 1)

                with patch.object(llm._runtime, "generate",
                                  side_effect=generate):
                    chat.reply("Question")
                    results = [chat.last_result]
                    # Tools reach the model through side_reply.
                    side_reply(chat, "System", "Request",
                               max_new_tokens=None, inherit_settings=True)
                    results.append(chat.last_result)
                    side_reply(chat, "System", "Route", max_new_tokens=8)
                    router = chat.last_result
                for monitor, result, (value, source) in zip(
                        monitors, results, (reply, tool)):
                    self.assertIs(monitor.detect_answer, value)
                    self.assertTrue(monitor.detect_thinking)
                    self.assertIs(dict(result.applied_settings)[name], value)
                    self.assertIs(
                        result.resolved_settings.to_dict()[name], value)
                    self.assertEqual(dict(result.settings_sources)[name],
                                     source)
                self.assertIsNone(monitors[2])
                self.assertFalse(router.resolved_settings.to_dict()[name])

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
        self.assertIn("while thinking", str(caught.exception))
        with self.assertRaises(IncompleteModelResponse) as caught:
            require_complete_reply("Draft", "repetition",
                                   repetition_phase="answer")
        self.assertEqual(caught.exception.raw_text, "Draft")
        self.assertNotIn("thinking", str(caught.exception))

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

    def test_finalized_text_replaces_fragments_that_it_corrects(self):
        """A character of several tokens can be complete only at the end."""
        for finalized, text in (("\u00e9" * 640, "\u00e9" * 640),
                                ("", "x" * 640), (None, "x" * 640)):
            with self.subTest(finalized=finalized):
                llm = fake_llm(backend="mlx", max_new_tokens=1000)
                self.addCleanup(llm.close)
                llm._runtime.tokenizer.detokenizer.text = finalized
                backend, callback = Mock(), Mock()
                backend.stream_generate.return_value = (SimpleNamespace(
                    text="x", token=1, finish_reason=None,
                ) for _ in range(1000))
                state = CallState(NullTraceLogger(), token_callback=callback,
                                  repetition=_monitor())
                with patch("kilin.llm._backends.import_module",
                           return_value=backend):
                    result = llm._runtime.generate([1], llm.settings, state)
                self.assertEqual(result.text, text)
                self.assertEqual(callback.call_count, 640)

    def _torch(self, generate, monitor, limit=1000):
        """Run the Torch adapter with a stand-in for its generation."""
        runtime = TorchBackend("example/model")
        runtime.device = "cpu"
        runtime.tokenizer = Mock(eos_token_id=9999)
        runtime.tokenizer.decode.return_value = "draft"
        runtime.model = Mock(generation_config=SimpleNamespace(
            eos_token_id=9999,
        ))
        runtime.model.generate.side_effect = generate
        settings = GenerationSettings(max_new_tokens=limit).updated({
            "detect_repetition_thinking": True,
        })
        with patch("kilin.llm._backends.import_module",
                   return_value=fake_torch()):
            result = runtime.generate([4] * 800, settings, CallState(
                NullTraceLogger(), repetition=monitor,
            ))
        self.assertNotIn("detect_repetition_thinking",
                         runtime.model.generate.call_args.kwargs)
        return result

    def test_torch_stopping_criterion_observes_generated_ids_only(self):
        def generate(**options):
            ids = options["input_ids"]
            for _ in range(limit):
                ids = np.append(ids, [[2]], axis=1)
                if options["stopping_criteria"][0](ids, None)[0]:
                    break
            return ids

        # The last token of the limit ends the reply before a repetition.
        for limit, count, reason in ((1000, 640, "repetition"),
                                     (640, 640, "length")):
            with self.subTest(limit=limit):
                result = self._torch(generate, _monitor(), limit)
                self.assertEqual(result.output_token_count, count)
                self.assertEqual(result.finish_reason, reason)

    def test_torch_observes_neither_eos_nor_several_sequences(self):
        def generate(**options):
            [stop] = options["stopping_criteria"]
            ids = np.append(options["input_ids"], [[2] * 639], axis=1)
            stopped.extend(stop(ids, None))
            stopped.extend(stop(np.append(ids, [[9999]], axis=1), None))
            stopped.extend(stop(np.repeat(ids, 2, axis=0), None))
            stopped.extend(stop(np.append(ids, [[2] * 9], axis=1), None))
            return ids

        stopped = []
        monitor = _monitor()
        self._torch(generate, monitor)
        self.assertEqual(stopped, [False] * 5)
        self.assertEqual(monitor.generated, 639)
        self.assertEqual(monitor.unavailable, "Multiple decoding sequences.")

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
