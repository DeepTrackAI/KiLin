"""Verify standalone calls share resources without sharing execution state.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from dataclasses import FrozenInstanceError
import unittest
from unittest.mock import Mock, patch

from kilin._model_completion import (
    GenerationCancelled, IncompleteModelResponse,
)
from kilin.llm import GenerationSettings, GenericLLM, ModelSignature, _core
from kilin.llm._backends import BackendResult
from kilin.llm._core import _CompactContextPreflight
from kilin.trace_logging import (
    TRACE_EVENT_LLM_CALL_OUTPUT,
    NullTraceLogger,
)
from tests.kilin._llm_fakes import fake_llm, _trace


class TestStandaloneCalls(unittest.TestCase):
    """Exercise immutable configuration and call-scoped services."""

    def setUp(self):
        self.llm = fake_llm(temperature=0.6, max_new_tokens=16)
        self.messages = [{"role": "user", "content": "Question"}]

    def test_result_retains_raw_text_settings_and_available_usage(self):
        def generate(tokens, settings, call):
            call.count(0, 2)
            return BackendResult("  Answer\n", "stop", 2, "generated_tokens")

        usage = Mock()
        with patch.object(self.llm._runtime, "generate", side_effect=generate):
            result = self.llm.generate(
                self.messages, settings={"temperature": 0},
                usage_callback=usage,
            )
        self.assertEqual(result.raw_text, "  Answer\n")
        self.assertEqual(result.text, "Answer")
        self.assertEqual(result.input_token_count, 3)
        self.assertEqual(result.output_token_count, 2)
        self.assertEqual(result.output_token_count_source, "generated_tokens")
        self.assertEqual(result.requested_settings.temperature, 0)
        self.assertEqual(result.resolved_settings.max_new_tokens, 16)
        self.assertEqual(dict(result.settings_sources)["temperature"], "call")
        self.assertEqual(self.llm.settings.temperature, 0.6)
        self.assertEqual(usage.call_args_list[0].args, (3, 0))
        self.assertEqual(usage.call_args_list[1].args, (0, 2))
        self.assertFalse(hasattr(self.llm, "messages"))
        self.assertFalse(hasattr(self.llm, "last_finish_reason"))
        with self.assertRaises(FrozenInstanceError):
            result.resolved_settings.temperature = 1.0

    def test_omitted_limit_inherits_and_explicit_auto_resolves(self):
        with patch.object(
            self.llm._runtime, "generate", return_value=BackendResult("Answer")
        ) as generate:
            inherited = self.llm.generate(self.messages)
            automatic = self.llm.generate(
                self.messages, settings={"max_new_tokens": None}
            )
        self.assertEqual(inherited.resolved_settings.max_new_tokens, 16)
        self.assertIsNone(automatic.requested_settings.max_new_tokens)
        self.assertEqual(automatic.resolved_settings.max_new_tokens, 29)
        self.assertEqual(generate.call_args.args[1].max_new_tokens, 29)
        self.assertEqual(self.llm.settings.max_new_tokens, 16)

    def test_explicit_limit_bypasses_context_lookup(self):
        with (
            patch.object(self.llm._runtime, "remaining_context") as remaining,
            patch.object(
                self.llm._runtime, "generate",
                return_value=BackendResult("Answer"),
            ),
        ):
            result = self.llm.generate(
                self.messages, settings={"max_new_tokens": 1000}
            )
        remaining.assert_not_called()
        self.assertEqual(result.resolved_settings.max_new_tokens, 1000)

    def test_instance_edit_during_call_changes_only_later_calls(self):
        seen = []

        def generate(tokens, settings, call):
            seen.append(settings.temperature)
            self.llm.configure_generation({"temperature": 1.2})
            self.assertEqual(settings.temperature, seen[-1])
            return BackendResult("Answer")

        with patch.object(self.llm._runtime, "generate", side_effect=generate):
            first = self.llm.generate(self.messages)
            second = self.llm.generate(self.messages)
        self.assertEqual(seen, [0.6, 1.2])
        self.assertEqual(first.resolved_settings.temperature, 0.6)
        self.assertEqual(second.resolved_settings.temperature, 1.2)

    def test_call_services_do_not_leak_to_the_next_request(self):
        traces = [_trace(), _trace()]
        stop = Mock(return_value=False)
        callback, usage = Mock(), Mock()
        with patch.object(
            self.llm._runtime, "generate", return_value=BackendResult("Answer")
        ) as generate:
            self.llm.generate(
                self.messages, trace=traces[0], stop_requested=stop,
                token_callback=callback, usage_callback=usage,
                language_context=[],
            )
            self.llm.generate(self.messages, trace=traces[1])
        first = generate.call_args_list[0].args[2]
        second = generate.call_args_list[1].args[2]
        self.assertIs(first.trace, traces[0])
        self.assertIs(first.stop_requested, stop)
        self.assertIs(first.token_callback, callback)
        self.assertIs(first.usage_callback, usage)
        self.assertIs(second.trace, traces[1])
        self.assertIsNone(second.stop_requested)
        self.assertIsNone(second.token_callback)
        self.assertIsNone(second.usage_callback)

    def test_loading_trace_is_not_retained_as_generation_trace(self):
        loading_trace = _trace()
        with patch(
            "kilin.llm._core.load_backend", return_value=self.llm._runtime
        ):
            model = GenericLLM(
                "group/model", backend="torch", trace=loading_trace
            )
        with patch.object(
            model._runtime, "generate", return_value=BackendResult("Answer")
        ) as generate:
            model.generate(self.messages)
        self.assertIsInstance(
            generate.call_args.args[2].trace, NullTraceLogger
        )
        loading_trace.emit.assert_not_called()

    def test_overlap_and_close_preserve_the_active_runtime(self):
        def generate(tokens, settings, call):
            with self.assertRaisesRegex(RuntimeError, "already generating"):
                self.llm.generate(self.messages)
            with self.assertRaisesRegex(
                RuntimeError, "while it is generating"
            ):
                self.llm.close()
            return BackendResult("Answer")

        with patch.object(self.llm._runtime, "generate", side_effect=generate):
            self.llm.generate(self.messages)
            self.llm.generate(self.messages)
        self.llm._runtime.close.assert_not_called()
        self.llm.close()
        self.llm.close()
        self.llm._runtime.close.assert_called_once()

    def test_cancellation_and_backend_errors_release_the_call_guard(self):
        for error in (GenerationCancelled("Stop"), RuntimeError("backend")):
            with self.subTest(error=type(error).__name__):
                with patch.object(
                    self.llm._runtime, "generate",
                    side_effect=[error, BackendResult("Recovered")],
                ):
                    with self.assertRaises(type(error)):
                        self.llm.generate(self.messages)
                    result = self.llm.generate(self.messages)
                self.assertEqual(result.text, "Recovered")

    def test_normalized_result_hook_precedes_output_trace(self):
        trace = _trace()
        committed = []

        def emit(event, **kwargs):
            if event == TRACE_EVENT_LLM_CALL_OUTPUT:
                self.assertEqual(committed[0].text, "Answer")
                raise OSError("output trace failed")

        trace.emit.side_effect = emit
        with patch.object(
            self.llm._runtime, "generate",
            return_value=BackendResult(" Answer ")
        ):
            with self.assertRaisesRegex(OSError, "output trace failed"):
                self.llm.generate(
                    self.messages, trace=trace,
                    result_callback=committed.append
                )
            result = self.llm.generate(self.messages)
        self.assertEqual(len(committed), 1)
        self.assertEqual(result.text, "Answer")

    def test_empty_output_never_invokes_result_hook(self):
        committed = Mock()
        with patch.object(
            self.llm._runtime, "generate", return_value=BackendResult("  ")
        ):
            with self.assertRaises(IncompleteModelResponse):
                self.llm.generate(self.messages, result_callback=committed)
        committed.assert_not_called()

    def test_template_supplied_thinking_opener_survives_result_boundary(self):
        tokenizer = self.llm._runtime.tokenizer
        tokenizer.apply_chat_template.side_effect = (
            lambda messages, tokenize, **kwargs:
            [4, 5, 6] if tokenize else "prompt<think>"
        )
        with patch.object(
            self.llm._runtime, "generate",
            return_value=BackendResult("unfinished thoughts", "length", 16),
        ):
            result = self.llm.generate(self.messages)
        self.assertTrue(result.prompt_opens_thinking)
        self.assertTrue(result.thinking_observed)
        self.assertEqual(result.raw_text, "unfinished thoughts")
        self.assertEqual(result.finish_reason, "length")

    def test_input_messages_and_override_mappings_are_copied(self):
        overrides = {"temperature": 0.2}
        with patch.object(
            self.llm._runtime, "generate", return_value=BackendResult("Answer")
        ):
            result = self.llm.generate(self.messages, settings=overrides)
        self.messages[0]["content"] = "Changed"
        overrides["temperature"] = 1.5
        render = self.llm._runtime.tokenizer.apply_chat_template
        rendered = render.call_args.args[0]
        self.assertEqual(rendered[0]["content"], "Question")
        self.assertEqual(result.requested_settings.temperature, 0.2)

    def test_invalid_inputs_do_not_execute_the_backend(self):
        complete = GenerationSettings()
        invalid = [
            ([], {}), ("Question", {}), (["Question"], {}),
            ([{"role": "tool", "content": "text"}], {}),
            ([{"role": "user", "content": " "}], {}),
            ([*self.messages, {"role": "system", "content": "Rule"}], {}),
            (self.messages, {"settings": complete, "_settings_sources": 1}),
            (self.messages, {"settings": complete, "_settings_sources": {}}),
            (self.messages, {"token_callback": 3}),
            (self.messages, {"stop_requested": True}),
            (self.messages, {"language_context": "Japanese"}),
            (self.messages, {"settings": {"max_new_tokens": False}}),
        ]
        with patch.object(self.llm._runtime, "generate") as generate:
            for messages, options in invalid:
                with self.subTest(messages=messages, options=options):
                    with self.assertRaises(ValueError):
                        self.llm.generate(messages, **options)
            for arguments, message in (
                ([], "must be a mapping"), ({"tokenize": 1}, "transport"),
                ({"return_dict": True}, "transport"),
            ):
                with self.subTest(arguments=arguments), patch.object(
                    self.llm, "template_arguments", return_value=arguments,
                ), self.assertRaisesRegex(ValueError, message):
                    self.llm.generate(self.messages)
        generate.assert_not_called()

    def test_tokens_of_a_text_are_counted_while_the_model_is_open(self):
        self.llm._runtime.tokenizer.encode.return_value = [4, 5]
        self.assertEqual(self.llm.count_text_tokens("Two words"), 2)
        with self.assertRaisesRegex(ValueError, "text to tokenize"):
            self.llm.count_text_tokens(None)
        self.llm.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            self.llm.count_text_tokens("Two words")

    def test_complete_settings_come_from_the_call(self):
        settings = GenerationSettings(temperature=0.3, max_new_tokens=4)
        with patch.object(
            self.llm._runtime, "generate", return_value=BackendResult("Answer")
        ):
            result = self.llm.generate(self.messages, settings=settings)
        self.assertEqual(result.requested_settings, settings)
        self.assertEqual(dict(result.settings_sources)["temperature"], "call")

    def test_an_added_setting_is_reported_even_if_it_changes_nothing(self):
        trace = _trace()
        changed = "generation.settings.overrides.changed"
        for settings, added in (({"top_p": 1.0}, ["top_p"]),
                                ({"top_p": 0.5}, None),
                                ({"top_k": 5, "seed": 1}, ["seed", "top_k"])):
            with self.subTest(settings=settings):
                trace.emit.reset_mock()
                self.llm.configure_generation(settings, trace=trace)
                self.assertEqual(
                    [(entry.args[0], entry.kwargs["data"]["added"])
                     for entry in trace.emit.call_args_list],
                    [(changed, added)] if added else [],
                )

    def test_a_longer_prompt_is_judged_without_generating(self):
        """The model of these tests has room for 32 tokens."""
        render = self.llm._runtime.tokenizer.apply_chat_template
        for limit, lengths, reason in (
            (16, (10, 14), "accepted"),
            (16, (10, 15), "actual_budget_exceeded"),
            (16, (0, 4), "preflight_unavailable"),
            (16, (17, 17), "baseline_output_no_room"),
            (16, (14, 17), "context_no_room"),
            (None, (10, 10), "accepted"),
            (None, (10, 11), "auto_output_allowance"),
        ):
            with self.subTest(limit=limit, lengths=lengths):
                render.side_effect = [[4] * length for length in lengths]
                result = self.llm._preflight_compact_context(
                    self.messages, self.messages,
                    GenerationSettings(max_new_tokens=limit), 4,
                )
                self.assertEqual(result, _CompactContextPreflight(
                    reason, *lengths,
                ))

    def test_judging_a_prompt_never_disturbs_generation(self):
        def judge():
            return self.llm._preflight_compact_context(
                self.messages, self.messages, GenerationSettings(), 4)

        unknown = _CompactContextPreflight("preflight_unavailable")
        render = self.llm._runtime.tokenizer.apply_chat_template
        with self.llm._generation_lock:
            self.assertEqual(judge(), unknown)
        render.side_effect = RuntimeError("template")
        self.assertEqual(judge(), unknown)
        render.side_effect = GenerationCancelled("Stop")
        with self.assertRaises(GenerationCancelled):
            judge()
        self.assertFalse(self.llm._generation_lock.locked())
        self.llm.close()
        self.assertEqual(judge(), unknown)


class TestConstruction(unittest.TestCase):
    """What the model refuses must not leave it in memory."""

    def _refused(self, message, **options):
        with patch("kilin.llm._core.choose_backend", return_value="mlx"):
            with self.assertRaisesRegex(ValueError, message) as caught:
                GenericLLM(backend="mlx", **options)
        return caught.exception

    def test_refused_settings_close_only_a_model_loaded_here(self):
        runtime = fake_llm(backend="mlx")._runtime
        runtime.model.args.vocab_size = 10
        runtime.close = Mock()
        options = {"model_id": "group/model", "top_k": 10}
        self._refused("top_k", **options, _runtime=runtime)
        self._refused("does not match", model_id="group/other",
                      _runtime=runtime)
        runtime.close.assert_not_called()
        with patch("kilin.llm._core.load_backend", return_value=runtime):
            self._refused("top_k", **options)
            runtime.close.assert_called_once()
            runtime.close.side_effect = RuntimeError("busy")
            error = self._refused("top_k", **options)
        self.assertEqual(error.__notes__, ["Model cleanup also failed: busy"])

    def test_family_decides_the_mode_and_its_values(self):
        signature = ModelSignature("group/model", "torch")
        for capability, modes in (
            ("always_thinking", [True, True]), ("controllable", [False, True]),
            ("nonthinking_only", [False, False]), ("unknown", [False, True]),
        ):
            family = type("Family", (GenericLLM,), {
                "thinking_capability": capability,
                "recommended_sampling": classmethod(
                    lambda cls, thinking, backend: {"top_p": 2, "top_k": 7}),
            })
            with self.subTest(capability=capability):
                self.assertEqual([family.sampling_mode(signature, thinking)
                                  for thinking in (False, True)], modes)
                values, sources, notes = family.resolve_sampling_defaults(
                    signature, False, {}, {})
                known = capability != "unknown"
                self.assertEqual(values["top_p"], 1.0)
                self.assertEqual(values["top_k"], 7 if known else 50)
                self.assertEqual(sources["top_k"], "family_profile"
                                 if known else "backend_default")
                self.assertEqual(len(notes), known)
                self.assertTrue(all("Ignored family_profile" in note
                                    for note in notes))
        self.assertFalse(GenericLLM.matches(signature))
        with self.assertRaisesRegex(ValueError, "must not exceed 2"):
            GenericLLM.map_temperature(2.1, False)
        with self.assertRaisesRegex(ValueError, "mlx or torch"):
            GenericLLM.parameter_schema("auto")

    def test_rejects_invalid_model_ids_before_loading(self) -> None:
        """Reject empty and non-string identifiers without model I/O."""

        with patch.object(_core, "load_backend") as load:
            for model_id in ("", "  ", None, 17):
                with self.subTest(model_id=model_id):
                    with self.assertRaises(ValueError):
                        GenericLLM(model_id, backend="torch")
        load.assert_not_called()

    def test_invalid_backend_prevents_loading(self) -> None:
        """Delegate invalid backend selection to the runtime policy."""

        with patch.object(_core, "load_backend") as load:
            with self.assertRaises(ValueError):
                GenericLLM("group/model", backend="invalid")
        load.assert_not_called()

    def test_rejects_invalid_constructor_settings(self) -> None:
        """Refuse every invalid setting before the model is loaded."""

        invalid = (
            {"thinking": "yes"},
            {"thinking": 1},
            {"temperature": -1},
            {"temperature": True},
            {"temperature": "0.5"},
            {"temperature": float("nan")},
            {"temperature": float("inf")},
            {"temperature": float("-inf")},
            {"temperature": 10**400},
            {"max_new_tokens": 0},
            {"max_new_tokens": True},
            {"max_new_tokens": 1.5},
            {"allow_download": "no"},
        )
        with patch.object(_core, "load_backend") as load:
            for settings in invalid:
                with self.subTest(settings=settings):
                    with self.assertRaises(ValueError):
                        GenericLLM("group/model", backend="torch", **settings)
        load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
