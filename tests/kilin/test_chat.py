"""Unit tests for local chat sessions and generation helpers.

Tests isolate model loading and backend inference to verify conversation
state, validation, token accounting, tracing, and resource cleanup.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from kilin import chat
from kilin.llm import GenericLLM
from kilin.llm import _backends, _core
from kilin.trace_logging import (
    TRACE_EVENT_LLM_CALL_INPUT,
    TRACE_EVENT_LLM_CALL_OUTPUT,
    TRACE_EVENT_LLM_CALL_OUTPUT_TOKENS,
)
from tests.kilin._llm_fakes import (
    assert_generation_call as _assert_generation_call, fake_chat as _session,
    fake_llm, mock_generation, run_backend as _run_backend,
    set_backend as _set_backend, torch_inputs as _torch_inputs,
)


class TestChatSessionInitialization(unittest.TestCase):
    """Test independent model construction and borrowed conversations."""

    def test_default_settings_and_initial_history(self) -> None:
        """Preserve defaults while assigning model ownership explicitly."""

        runtime = fake_llm()._runtime
        with (
            patch.object(
                _core, "choose_backend", return_value="torch"
            ) as choose,
            patch.object(_core, "load_backend", return_value=runtime) as load,
        ):
            llm = GenericLLM("group/model")
            session = chat.ChatSession(llm)
        choose.assert_called_once_with("auto")
        load.assert_called_once_with(
            "group/model",
            "torch",
            allow_download=True,
            revision=None,
            trace=None,
        )
        self.assertEqual(session.backend, "torch")
        self.assertEqual(session.model_id, "group/model")
        self.assertFalse(session.thinking)
        self.assertEqual(session.temperature, 0.0)
        self.assertIsNone(session.max_new_tokens)
        self.assertEqual(session.messages, [])
        self.assertEqual(session.input_token_total, 0)
        self.assertEqual(session.output_token_total, 0)
        self.assertIs(session.llm._runtime.model, runtime.model)
        self.assertIsNone(session.llm._runtime.mlx_config)
        self.assertIs(session.llm._runtime.tokenizer, runtime.tokenizer)
        self.assertIsInstance(session.trace, chat.NullTraceLogger)
        self.assertIs(session.llm, llm)

    def test_normalizes_prompt_and_forwards_loader_options(self) -> None:
        """Retain a stripped instruction and forward model loader options."""

        trace = Mock()
        runtime = fake_llm()._runtime
        with patch.object(_core, "load_backend", return_value=runtime) as load:
            llm = GenericLLM(
                "group/model",
                backend="torch",
                thinking=True,
                temperature=0.25,
                max_new_tokens=12,
                allow_download=False,
                revision="abc123",
                trace=trace,
            )
            session = chat.ChatSession(
                llm,
                system_prompt="  Answer briefly.  ",
                trace=trace,
            )
        load.assert_called_once_with(
            "group/model",
            "torch",
            allow_download=False,
            revision="abc123",
            trace=trace,
        )
        self.assertIs(session.trace, trace)
        self.assertTrue(session.thinking)
        self.assertEqual(session.temperature, 0.25)
        self.assertEqual(session.max_new_tokens, 12)
        self.assertEqual(
            session.messages,
            [{"role": chat.SYSTEM_ROLE, "content": "Answer briefly."}],
        )

    def test_rejects_invalid_model_ids_before_loading(self) -> None:
        """Reject empty and non-string identifiers without model I/O."""

        with patch.object(_core, "load_backend") as load:
            for model_id in ("", "  ", None, 17):
                with self.subTest(model_id=model_id):
                    with self.assertRaises(ValueError):
                        GenericLLM(model_id, backend="torch")
        load.assert_not_called()

    def test_rejects_invalid_constructor_settings(self) -> None:
        """Validate every old constructor field at its new owning layer."""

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
            llm = fake_llm()
            for prompt in ("  ", 5):
                with self.subTest(system_prompt=prompt):
                    with self.assertRaises(ValueError):
                        chat.ChatSession(llm, system_prompt=prompt)
        load.assert_not_called()

    def test_invalid_backend_prevents_loading(self) -> None:
        """Delegate invalid backend selection to the runtime policy."""

        with patch.object(_core, "load_backend") as load:
            with self.assertRaises(ValueError):
                GenericLLM("group/model", backend="invalid")
        load.assert_not_called()


class TestGenerationSettings(unittest.TestCase):
    """Test updating generation settings without reloading a model."""

    def test_updates_only_requested_settings(self) -> None:
        """Keep omitted settings, the loaded model, and history unchanged."""

        session = _session(system_prompt="Instruction", temperature=0.1)
        model = session.llm._runtime.model
        history = session.messages.copy()
        session.configure_generation({"thinking": True, "max_new_tokens": 9})
        self.assertEqual(session.temperature, 0.1)
        self.assertTrue(session.thinking)
        self.assertEqual(session.max_new_tokens, 9)
        self.assertIs(session.llm._runtime.model, model)
        self.assertEqual(session.messages, history)
        session.configure_generation({"max_new_tokens": None})
        self.assertIsNone(session.max_new_tokens)

    def test_invalid_updates_are_atomic(self) -> None:
        """Reject all changes when any updated setting is invalid."""

        session = _session(temperature=0.25, thinking=True, max_new_tokens=12)
        initial = (
            session.temperature,
            session.thinking,
            session.max_new_tokens,
        )
        invalid = (
            None,
            [],
            {"backend": "mlx"},
            {"temperature": -1},
            {"temperature": float("nan")},
            {"temperature": float("inf")},
            {"temperature": float("-inf")},
            {"temperature": 10**400},
            {"thinking": "true"},
            {"max_new_tokens": 0},
            {"temperature": 0.75, "thinking": "true"},
            {"thinking": False, "max_new_tokens": -1},
        )
        for settings in invalid:
            with self.subTest(settings=settings):
                with self.assertRaises(ValueError):
                    session.configure_generation(settings)
                self.assertEqual(
                    (
                        session.temperature,
                        session.thinking,
                        session.max_new_tokens,
                    ),
                    initial,
                )

    def test_settings_change_is_reported_with_turn_id(self) -> None:
        """Report previous and updated settings to the supplied sink."""

        trace = Mock()
        session = _session(trace=trace, max_new_tokens=5)
        session.configure_generation(
            {"temperature": 0.7}, trace_turn_id="turn-1"
        )
        trace.settings_changed.assert_called_once_with(
            "generation.settings.changed",
            component="chat",
            before={
                "temperature": 0.0,
                "thinking": False,
                "max_new_tokens": 5,
            },
            after={
                "temperature": 0.7,
                "thinking": False,
                "max_new_tokens": 5,
            },
            turn_id="turn-1",
        )

    def test_trace_error_does_not_rollback_settings(self) -> None:
        """Document settings committed before a tracing failure."""

        trace = Mock()
        trace.settings_changed.side_effect = OSError("trace unavailable")
        session = _session(trace=trace)
        with self.assertRaisesRegex(OSError, "trace unavailable"):
            session.configure_generation({"temperature": 0.5})
        self.assertEqual(session.temperature, 0.5)


class TestConversationHistory(unittest.TestCase):
    """Test initial, restored, and reset conversation histories."""

    def test_restore_normalizes_and_copies_history(self) -> None:
        """Strip content, omit extras, and keep an independent copy."""

        session = _session(system_prompt="Original")
        incoming = [
            {"role": chat.SYSTEM_ROLE, "content": "  New  ", "id": "1"},
            {"role": chat.USER_ROLE, "content": "  Hello ", "id": "2"},
            {"role": chat.ASSISTANT_ROLE, "content": " Hi  "},
        ]
        session.restore_history(incoming)
        self.assertEqual(
            session.messages,
            [
                {"role": chat.SYSTEM_ROLE, "content": "New"},
                {"role": chat.USER_ROLE, "content": "Hello"},
                {"role": chat.ASSISTANT_ROLE, "content": "Hi"},
            ],
        )
        incoming[1]["content"] = "Changed"
        self.assertEqual(session.messages[1]["content"], "Hello")
        self.assertIsNot(session.messages[1], incoming[1])

    def test_restore_accepts_empty_and_non_alternating_history(self) -> None:
        """Permit empty history and repeated non-system roles."""

        session = _session(system_prompt="Initial")
        session.restore_history([])
        self.assertEqual(session.messages, [])
        session.restore_history(
            [
                {"role": chat.USER_ROLE, "content": "one"},
                {"role": chat.USER_ROLE, "content": "two"},
            ]
        )
        self.assertEqual(len(session.messages), 2)

    def test_invalid_restoration_preserves_existing_history(self) -> None:
        """Reject malformed histories without committing partial changes."""

        session = _session(system_prompt="Initial")
        original = session.messages.copy()
        invalid = (
            None,
            {},
            "text",
            ["message"],
            [{}],
            [{"role": "tool", "content": "text"}],
            [{"role": chat.USER_ROLE, "content": ""}],
            [{"role": chat.USER_ROLE, "content": "  "}],
            [{"role": chat.USER_ROLE, "content": 5}],
            [
                {"role": chat.USER_ROLE, "content": "Valid"},
                {"role": chat.SYSTEM_ROLE, "content": "Late"},
            ],
        )
        for history in invalid:
            with self.subTest(history=history):
                with self.assertRaises(ValueError):
                    session.restore_history(history)
                self.assertEqual(session.messages, original)

    def test_unhashable_history_role_propagates_type_error(self) -> None:
        """Retain the current role-validation contract for list values."""

        session = _session()
        with self.assertRaises(TypeError):
            session.restore_history([{"role": [], "content": "text"}])

    def test_reset_restores_constructor_prompt_only(self) -> None:
        """Restore original instructions without changing model settings."""

        session = _session(system_prompt="  Original ", temperature=0.3)
        model = session.llm._runtime.model
        session.restore_history(
            [{"role": chat.SYSTEM_ROLE, "content": "Replacement"}]
        )
        session.configure_generation({"thinking": True})
        session.reset()
        self.assertEqual(
            session.messages,
            [{"role": chat.SYSTEM_ROLE, "content": "Original"}],
        )
        self.assertIs(session.llm._runtime.model, model)
        self.assertTrue(session.thinking)
        self.assertEqual(session.temperature, 0.3)


class TestChatReply(unittest.TestCase):
    """Test reply orchestration independently of backend generation."""

    def setUp(self) -> None:
        """Initialize a chat with a fake loaded model and tokenizer."""

        self.session = _session(system_prompt="Instruction")

    def test_thinking_override_and_inheritance_on_both_backends(self) -> None:
        """Use the effective policy at tokenization without changing state."""

        for backend in ("torch", "mlx"):
            for configured in (True, False):
                for options in (
                    {},
                    {"thinking": None},
                    {"thinking": True},
                    {"thinking": False},
                ):
                    with self.subTest(
                        backend=backend,
                        configured=configured,
                        options=options,
                    ):
                        session = _session(
                            thinking=configured, max_new_tokens=8
                        )
                        _set_backend(session, backend)
                        override = options.get("thinking")
                        expected = configured if override is None else override
                        with mock_generation(
                            session, return_value="Answer"
                        ) as generate:
                            session.reply("Question", **options)
                        _assert_generation_call(self, generate, [4, 5, 6], 8)
                        template = (
                            session.llm._runtime.tokenizer.apply_chat_template
                        )
                        calls = template.call_args_list
                        self.assertEqual(len(calls), 2)
                        self.assertEqual(
                            [call.kwargs["tokenize"] for call in calls],
                            [True, False],
                        )
                        for call in calls:
                            self.assertIs(
                                call.kwargs["enable_thinking"], expected
                            )
                        self.assertIs(session.thinking, configured)

    def test_thinking_override_does_not_leak_to_next_reply(self) -> None:
        """Explicit on and off overrides affect exactly one invocation."""

        for backend in ("torch", "mlx"):
            for configured in (True, False):
                with self.subTest(backend=backend, configured=configured):
                    session = _session(thinking=configured, max_new_tokens=8)
                    _set_backend(session, backend)
                    with mock_generation(session, return_value="Answer"):
                        session.reply("First", thinking=not configured)
                        session.reply("Second")
                    template = (
                        session.llm._runtime.tokenizer.apply_chat_template
                    )
                    calls = template.call_args_list
                    self.assertEqual(
                        [call.kwargs["enable_thinking"] for call in calls],
                        [
                            not configured,
                            not configured,
                            configured,
                            configured,
                        ],
                    )
                    self.assertIs(session.thinking, configured)

    def test_invalid_thinking_is_rejected_before_model_work(self) -> None:
        """Validate request overrides without changing history or counters."""

        session = self.session
        history = list(session.messages)
        with mock_generation(session) as generate:
            for value in ("false", "true", 0, 1, 0.0, [], {}):
                with self.subTest(value=value):
                    with self.assertRaisesRegex(ValueError, "thinking"):
                        session.reply("Question", thinking=value)
        generate.assert_not_called()
        session.llm._runtime.tokenizer.apply_chat_template.assert_not_called()
        self.assertEqual(session.messages, history)
        self.assertFalse(session.thinking)
        self.assertEqual(session.input_token_total, 0)
        self.assertEqual(session.output_token_total, 0)

    def test_failed_thinking_override_preserves_configured_setting(
        self,
    ) -> None:
        """Tokenization and inference failures cannot persist an override."""

        for backend in ("torch", "mlx"):
            for stage in ("template", "generation"):
                for configured in (True, False):
                    with self.subTest(
                        backend=backend, stage=stage, configured=configured
                    ):
                        session = _session(
                            thinking=configured, max_new_tokens=8
                        )
                        _set_backend(session, backend)
                        template = (
                            session.llm._runtime.tokenizer.apply_chat_template
                        )
                        if stage == "template":
                            template.side_effect = RuntimeError("failed")
                        with mock_generation(
                            session, side_effect=RuntimeError("failed")
                        ):
                            with self.assertRaisesRegex(
                                RuntimeError, "failed"
                            ):
                                session.reply(
                                    "Question", thinking=not configured
                                )
                        self.assertIs(session.thinking, configured)
                        self.assertEqual(session.messages, [])
                        template.side_effect = None
                        with mock_generation(session, return_value="Answer"):
                            session.reply("Retry")
                        self.assertIs(
                            template.call_args.kwargs["enable_thinking"],
                            configured,
                        )

    def test_successful_reply_updates_history(self) -> None:
        """Commit exactly one stripped user/assistant exchange."""

        with mock_generation(
            self.session, return_value="  Answer.  "
        ) as generate:
            answer = self.session.reply("  Question?  ")

        self.assertEqual(answer, "Answer.")
        self.assertEqual(
            self.session.messages,
            [
                {"role": chat.SYSTEM_ROLE, "content": "Instruction"},
                {"role": chat.USER_ROLE, "content": "Question?"},
                {"role": chat.ASSISTANT_ROLE, "content": "Answer."},
            ],
        )
        self.assertEqual(self.session.input_token_total, 3)
        self.assertEqual(
            (
                generate.call_args.args[0],
                generate.call_args.args[1].max_new_tokens,
            ),
            ([4, 5, 6], 29),
        )
        template = self.session.llm._runtime.tokenizer.apply_chat_template
        self.assertEqual(
            template.call_args_list[0].kwargs,
            {
                "tokenize": True,
                "return_dict": False,
                "add_generation_prompt": True,
                "enable_thinking": False,
            },
        )

    def test_follow_up_uses_retained_messages(self) -> None:
        """Provide prior history to the tokenizer on each new turn."""

        with mock_generation(self.session, side_effect=["First", "Second"]):
            self.session.reply("One")
            self.session.reply("Two")

        template = self.session.llm._runtime.tokenizer.apply_chat_template
        calls = template.call_args_list
        self.assertEqual(len(calls), 4)
        self.assertEqual(
            [call.kwargs["tokenize"] for call in calls],
            [True, False, True, False],
        )
        self.assertEqual(
            [item["role"] for item in calls[-2].args[0]],
            ["system", "user", "assistant", "user"],
        )
        self.assertEqual(self.session.input_token_total, 6)
        self.assertEqual(len(self.session.messages), 5)

    def test_rejects_invalid_message_and_callback(self) -> None:
        """Reject invalid requests before tokenization or generation."""

        with mock_generation(self.session) as generate:
            for message in ("", "  ", None, 7):
                with self.subTest(message=message):
                    with self.assertRaises(ValueError):
                        self.session.reply(message)
            with self.assertRaisesRegex(ValueError, "token_callback"):
                self.session.reply("Hello", token_callback=7)
        generate.assert_not_called()
        template = self.session.llm._runtime.tokenizer.apply_chat_template
        template.assert_not_called()
        self.assertEqual(len(self.session.messages), 1)

    def test_rejects_invalid_per_reply_token_limits(self) -> None:
        """Disallow invalid overrides without starting model generation."""

        with mock_generation(self.session) as generate:
            for limit in (0, -1, True, 1.5, "3"):
                with self.subTest(limit=limit):
                    with self.assertRaises(ValueError):
                        self.session.reply("Hello", max_new_tokens=limit)
        generate.assert_not_called()
        self.assertEqual(len(self.session.messages), 1)

    def test_per_reply_limit_overrides_session_and_context(self) -> None:
        """Prioritize explicit limits without clamping to context size."""

        self.session.configure_generation({"max_new_tokens": 8})
        with mock_generation(self.session, return_value="Answer") as generate:
            self.session.reply("Hello", max_new_tokens=50)
            self.assertEqual(
                (
                    generate.call_args.args[0],
                    generate.call_args.args[1].max_new_tokens,
                ),
                ([4, 5, 6], 50),
            )
            self.session.reply("Again")
            self.assertEqual(
                (
                    generate.call_args.args[0],
                    generate.call_args.args[1].max_new_tokens,
                ),
                ([4, 5, 6], 8),
            )

    def test_blank_or_non_string_answers_leave_history_unchanged(
        self,
    ) -> None:
        """Treat whitespace-only or non-text outputs as failed turns."""

        for answer in ("", "  ", None, 5):
            with self.subTest(answer=answer):
                with mock_generation(self.session, return_value=answer):
                    with self.assertRaisesRegex(RuntimeError, "no text"):
                        self.session.reply("Hello")
                self.assertEqual(len(self.session.messages), 1)

    def test_generation_exception_does_not_commit_history(self) -> None:
        """Propagate inference failures while leaving history unchanged."""

        with mock_generation(
            self.session, side_effect=RuntimeError("generation failed")
        ):
            with self.assertRaisesRegex(RuntimeError, "generation failed"):
                self.session.reply("Hello")
        self.assertEqual(len(self.session.messages), 1)
        self.assertEqual(self.session.input_token_total, 3)

    def test_torch_callback_receives_complete_response(self) -> None:
        """Send the unstripped whole PyTorch reply in one callback."""

        callback = Mock()
        torch, model, _ = _torch_inputs([7, 99])
        runtime = self.session.llm._runtime
        runtime.model = model
        runtime.tokenizer.eos_token_id = 99
        runtime.tokenizer.decode.return_value = "  Answer  "
        with patch.object(_backends, "import_module", return_value=torch):
            self.assertEqual(
                self.session.reply("Hello", token_callback=callback),
                "Answer",
            )
        callback.assert_called_once_with("  Answer  ")

    def test_callback_exception_does_not_commit_history(self) -> None:
        """Propagate callback failures without committing conversation text."""

        callback = Mock(side_effect=RuntimeError("callback failed"))
        torch, model, _ = _torch_inputs([7, 99])
        runtime = self.session.llm._runtime
        runtime.model = model
        runtime.tokenizer.eos_token_id = 99
        runtime.tokenizer.decode.return_value = "Answer"
        with patch.object(_backends, "import_module", return_value=torch):
            with self.assertRaisesRegex(RuntimeError, "callback failed"):
                self.session.reply("Hello", token_callback=callback)
        self.assertEqual(len(self.session.messages), 1)
        self.assertEqual(self.session.input_token_total, 3)
        self.assertEqual(self.session.output_token_total, 2)

    def test_mlx_dispatch_forwards_streaming_callback(self) -> None:
        """Dispatch to the streaming MLX interface when selected."""

        _set_backend(self.session, "mlx")
        self.session.llm._runtime.model = SimpleNamespace(
            args=SimpleNamespace(max_position_embeddings=32)
        )
        callback = Mock()
        with mock_generation(
            self.session, return_value="Streamed"
        ) as generate:
            answer = self.session.reply("Hello", token_callback=callback)
        self.assertEqual(answer, "Streamed")
        _assert_generation_call(
            self, generate, [4, 5, 6], 29, token_callback=callback
        )
        callback.assert_not_called()

    def test_mlx_dispatch_without_callback_or_trace(self) -> None:
        """Pass only tokens and budget for untraced MLX generation."""

        _set_backend(self.session, "mlx")
        self.session.llm._runtime.model = SimpleNamespace(
            args=SimpleNamespace(max_position_embeddings=32)
        )
        with mock_generation(self.session, return_value="Answer") as generate:
            self.assertEqual(self.session.reply("Hello"), "Answer")
        _assert_generation_call(self, generate, [4, 5, 6], 29)

    def test_mlx_dispatch_includes_trace_turn(self) -> None:
        """Keep trace correlation in orchestration, not MLX dispatch."""

        trace = Mock()
        trace.enabled = True
        trace.include_content = False
        trace.include_token_ids = False
        trace.span.side_effect = lambda *args, **kwargs: nullcontext()
        self.session.trace = trace
        _set_backend(self.session, "mlx")
        self.session.llm._runtime.model = SimpleNamespace(
            args=SimpleNamespace(max_position_embeddings=32)
        )
        callback = Mock()
        with mock_generation(self.session, return_value="Answer") as generate:
            self.assertEqual(
                self.session.reply(
                    "Hello",
                    trace_turn_id="turn-1",
                    token_callback=callback,
                ),
                "Answer",
            )
        _assert_generation_call(
            self, generate, [4, 5, 6], 29, token_callback=callback
        )
        callback.assert_not_called()
        self.assertEqual(trace.emit.call_count, 2)
        first, second = trace.emit.call_args_list
        self.assertEqual(first.args[0], TRACE_EVENT_LLM_CALL_INPUT)
        self.assertEqual(second.args[0], TRACE_EVENT_LLM_CALL_OUTPUT)
        self.assertEqual(first.kwargs["turn_id"], "turn-1")
        self.assertEqual(second.kwargs["turn_id"], "turn-1")
        self.assertEqual(trace.span.call_count, 1)
        self.assertEqual(trace.span.call_args.args[0], "llm.call")
        self.assertEqual(trace.span.call_args.kwargs["turn_id"], "turn-1")
        call_id = first.kwargs["data"]["call_id"]
        self.assertEqual(second.kwargs["data"]["call_id"], call_id)
        self.assertEqual(
            trace.span.call_args.kwargs["data"]["call_id"], call_id
        )

    def test_closed_session_rejects_reply(self) -> None:
        """Fail before accessing tokenizer when resources are released."""

        self.session.llm._runtime.model = None
        with self.assertRaisesRegex(RuntimeError, "closed"):
            self.session.reply("Hello")
        template = self.session.llm._runtime.tokenizer.apply_chat_template
        template.assert_not_called()


class TestChatTracing(unittest.TestCase):
    """Test trace metadata, artifacts, and failure ordering."""

    @staticmethod
    def _trace(*, content: bool = False, tokens: bool = False) -> Mock:
        """Create a fake sink with explicit artifact capabilities."""

        trace = Mock()
        trace.enabled = True
        trace.include_content = content
        trace.include_token_ids = tokens
        trace.span.side_effect = lambda *args, **kwargs: nullcontext()
        trace.new_id.side_effect = lambda prefix: prefix + "-1"
        trace.artifact.side_effect = lambda name, value, **kwargs: {
            "name": name,
            "value": value,
        }
        return trace

    def test_trace_and_rendering_use_effective_thinking(self) -> None:
        """Keep forensic prompts, input metadata, and tokenization aligned."""

        for backend in ("torch", "mlx"):
            for configured in (True, False):
                for override in (None, True, False):
                    with self.subTest(
                        backend=backend,
                        configured=configured,
                        override=override,
                    ):
                        trace = self._trace(content=True)
                        session = _session(
                            thinking=configured,
                            trace=trace,
                            max_new_tokens=8,
                        )
                        _set_backend(session, backend)
                        template = (
                            session.llm._runtime.tokenizer.apply_chat_template
                        )
                        template.side_effect = ["prompt", [4, 5, 6]]
                        session.llm._runtime.tokenizer.encode.return_value = [
                            7
                        ]
                        expected = configured if override is None else override
                        with mock_generation(session, return_value="Answer"):
                            session.reply("Question", thinking=override)
                        self.assertEqual(template.call_count, 2)
                        for call in template.call_args_list:
                            self.assertIs(
                                call.kwargs["enable_thinking"], expected
                            )
                        self.assertEqual(trace.emit.call_count, 2)
                        call = trace.emit.call_args_list[0]
                        self.assertEqual(
                            call.args[0], TRACE_EVENT_LLM_CALL_INPUT
                        )
                        data = call.kwargs["data"]
                        self.assertIs(data["thinking"], expected)
                        self.assertIs(
                            data["chat_template"]["enable_thinking"], expected
                        )
                        self.assertIs(session.thinking, configured)
                        trace.settings_changed.assert_not_called()

    def test_observes_thinking_independently_of_requested_mode(self) -> None:
        """Record only nonempty recognized thinking, without extra calls."""

        cases = (
            ("assistant", "<think>Reasoning</think>Answer", True),
            ("assistant", "<think>\n\n</think>Answer", False),
            ("assistant", "Plain answer", False),
            ("assistant\n<think>", "Reasoning</think>Answer", True),
            ("assistant\n<think>", "Unfinished thought", True),
            ("assistant", "<think>Unfinished thought", True),
            ("assistant\n<think>", "</think>Answer", False),
            ("assistant\n<think>\n\n</think>", "Answer", False),
        )
        for backend in ("mlx", "torch"):
            for requested in (True, False):
                for content in (True, False):
                    for prompt, raw, observed in cases:
                        with self.subTest(
                            backend=backend,
                            requested=requested,
                            content=content,
                            prompt=prompt,
                            raw=raw,
                        ):
                            trace = self._trace(content=content)
                            session = _session(
                                trace=trace,
                                thinking=requested,
                                max_new_tokens=16,
                            )
                            _set_backend(session, backend)
                            tokenizer = session.llm._runtime.tokenizer
                            template = tokenizer.apply_chat_template
                            template.side_effect = lambda *args, **options: (
                                [4, 5, 6] if options["tokenize"] else prompt
                            )
                            tokenizer.encode.return_value = [7]
                            with mock_generation(
                                session, return_value=raw
                            ) as generate:
                                self.assertEqual(
                                    session.reply("Question"), raw
                                )
                            generate.assert_called_once()
                            self.assertIs(session.thinking, requested)
                            self.assertIs(
                                session.last_thinking_observed, observed
                            )
                            first, last = trace.emit.call_args_list
                            self.assertIs(
                                first.kwargs["data"]["thinking"], requested
                            )
                            self.assertIs(
                                last.kwargs["data"]["thinking_observed"],
                                observed,
                            )
                            self.assertEqual(
                                session.messages[-1]["content"], raw
                            )

    def test_failed_reply_does_not_reuse_thinking_observation(self) -> None:
        """A later failure must not report an earlier model's thinking."""

        session = _session(max_new_tokens=16)
        self.assertIsNone(session.last_thinking_observed)
        with mock_generation(
            session,
            side_effect=[
                "<think>Thought</think>Answer",
                "Answer",
                RuntimeError("failed"),
            ],
        ):
            session.reply("First")
            self.assertIs(session.last_thinking_observed, True)
            session.reply("Second")
            self.assertIs(session.last_thinking_observed, False)
            with self.assertRaisesRegex(RuntimeError, "failed"):
                session.reply("Third")
        self.assertIsNone(session.last_thinking_observed)

    def test_implicit_thinking_reuses_content_trace_prompt(self) -> None:
        """Inspect the recorded template without modifying model output."""

        for backend in ("mlx", "torch"):
            with self.subTest(backend=backend):
                trace = self._trace(content=True)
                session = _session(
                    trace=trace,
                    thinking=False,
                    max_new_tokens=8,
                )
                _set_backend(session, backend)
                template = session.llm._runtime.tokenizer.apply_chat_template
                template.side_effect = [[4, 5, 6], "assistant\n<think>\n"]
                session.llm._runtime.tokenizer.encode.return_value = [7]

                def generate(*args, **kwargs):
                    """Simulate a stop before the reasoning delimiter."""

                    return _backends.BackendResult(
                        "Unfinished reasoning", "stop"
                    )

                with mock_generation(session, side_effect=generate):
                    answer = session.reply("Question")
                self.assertEqual(answer, "Unfinished reasoning")
                self.assertTrue(session._last_prompt_opens_thinking)
                self.assertEqual(template.call_count, 2)
                self.assertEqual(session.last_finish_reason, "stop")
                self.assertEqual(session.messages[-1]["content"], answer)
                data = trace.emit.call_args_list[-1].kwargs["data"]
                self.assertEqual(data["answer_artifact"]["value"], answer)

    def test_enabled_trace_emits_input_and_output_metadata(self) -> None:
        """Forward call IDs and record retokenized output counts."""

        trace = self._trace()
        session = _session(trace=trace)
        session.llm._runtime.tokenizer.encode.return_value = [7, 8]
        with mock_generation(session, return_value="Answer") as generate:
            result = session.reply("Hello", trace_turn_id="turn-1")

        self.assertEqual(result, "Answer")
        _assert_generation_call(
            self, generate, [4, 5, 6], 29, trace_turn_id="turn-1"
        )
        self.assertEqual(trace.emit.call_count, 2)
        first, second = trace.emit.call_args_list
        self.assertEqual(first.args[0], TRACE_EVENT_LLM_CALL_INPUT)
        self.assertEqual(second.args[0], TRACE_EVENT_LLM_CALL_OUTPUT)
        self.assertEqual(first.kwargs["data"]["input_token_count"], 3)
        self.assertEqual(first.kwargs["data"]["message_count"], 1)
        self.assertEqual(first.kwargs["data"]["roles"], ["user"])
        self.assertEqual(first.kwargs["turn_id"], "turn-1")
        self.assertEqual(second.kwargs["data"]["output_token_count"], 2)
        self.assertEqual(
            second.kwargs["data"]["output_token_count_source"],
            "retokenized_decoded_text",
        )
        self.assertEqual(
            second.kwargs["data"]["call_id"],
            first.kwargs["data"]["call_id"],
        )
        trace.artifact.assert_not_called()

    def test_traced_mlx_generation_keeps_call_and_turn_ids(self) -> None:
        """Correlate actual streaming generation with or without a callback."""

        for streaming in (True, False):
            with self.subTest(streaming=streaming):
                trace = self._trace(content=True, tokens=True)
                session = _session(trace=trace, max_new_tokens=8)
                _set_backend(session, "mlx")
                template = (
                    session.llm._runtime.tokenizer.apply_chat_template
                )
                template.side_effect = [[4, 5, 6], "rendered prompt"]
                mlx_lm = Mock()
                mlx_lm.stream_generate.return_value = iter(
                    [
                        SimpleNamespace(text="A", finish_reason=None),
                        SimpleNamespace(text="", finish_reason=None),
                        SimpleNamespace(text="B", finish_reason="stop"),
                    ]
                )
                sampling = Mock()
                modules = {"mlx_lm": mlx_lm, "mlx_lm.sample_utils": sampling}
                callback = Mock() if streaming else None
                with patch.object(
                    _backends, "import_module", side_effect=modules.get
                ):
                    answer = session.reply(
                        "Hello",
                        trace_turn_id="turn-1",
                        token_callback=callback,
                    )
                self.assertEqual(answer, "AB")
                mlx_lm.stream_generate.assert_called_once()
                self.assertEqual(session.input_token_total, 3)
                self.assertEqual(session.output_token_total, 3)
                self.assertEqual(trace.emit.call_count, 3)
                first, tokens, second = trace.emit.call_args_list
                self.assertEqual(first.args[0], TRACE_EVENT_LLM_CALL_INPUT)
                self.assertEqual(second.args[0], TRACE_EVENT_LLM_CALL_OUTPUT)
                self.assertEqual(
                    tokens.args[0], TRACE_EVENT_LLM_CALL_OUTPUT_TOKENS
                )
                self.assertEqual(
                    tokens.kwargs["data"]["output_token_ids_observed_count"], 0
                )
                self.assertFalse(
                    tokens.kwargs["data"]["output_token_ids_complete"]
                )
                for event in (first, tokens, second, trace.span.call_args):
                    self.assertEqual(event.kwargs["turn_id"], "turn-1")
                    self.assertEqual(
                        event.kwargs["data"]["call_id"], "llm-call-1"
                    )
                data = second.kwargs["data"]
                self.assertEqual(data["output_token_count"], 3)
                self.assertEqual(
                    data["output_token_count_source"], "generated_tokens"
                )
                self.assertEqual(data["finish_reason"], "stop")
                self.assertEqual(data["answer_artifact"]["value"], "AB")
                session.llm._runtime.tokenizer.encode.assert_not_called()
                if callback is not None:
                    self.assertEqual(
                        [c.args for c in callback.call_args_list],
                        [("A",), ("B",)],
                    )

    def test_content_and_token_flags_create_artifacts(self) -> None:
        """Record structured input, rendered prompt, and answer content."""

        trace = self._trace(content=True, tokens=True)
        session = _session(trace=trace)
        template = session.llm._runtime.tokenizer.apply_chat_template
        template.side_effect = [[4, 5, 6], "rendered prompt"]
        session.llm._runtime.tokenizer.encode.return_value = [7]
        with mock_generation(session, return_value="Answer"):
            session.reply("Hello", trace_turn_id="turn-2")

        first, second = trace.emit.call_args_list
        input_data = first.kwargs["data"]
        output_data = second.kwargs["data"]
        self.assertIn("messages_artifact", input_data)
        self.assertIn("rendered_prompt_artifact", input_data)
        self.assertIn("input_token_ids_artifact", input_data)
        self.assertIn("answer_artifact", output_data)
        self.assertEqual(
            [call.kwargs["tokenize"] for call in template.call_args_list],
            [True, False],
        )

    def test_rendered_prompt_error_does_not_block_generation(self) -> None:
        """Continue when optional prompt rendering is unsupported."""

        trace = self._trace(content=True)
        session = _session(trace=trace)
        session.llm._runtime.tokenizer.apply_chat_template.side_effect = [
            [4, 5, 6],
            TypeError("text rendering unsupported"),
        ]
        with mock_generation(session, return_value="Answer"):
            self.assertEqual(session.reply("Hello"), "Answer")
        self.assertNotIn(
            "rendered_prompt_artifact",
            trace.emit.call_args_list[0].kwargs["data"],
        )

    def test_output_trace_failure_preserves_committed_reply(self) -> None:
        """Document that final tracing happens after history is saved."""

        trace = self._trace()
        trace.emit.side_effect = [None, OSError("output trace failed")]
        session = _session(trace=trace)
        with mock_generation(session, return_value="Answer"):
            with self.assertRaisesRegex(OSError, "output trace failed"):
                session.reply("Hello")
        self.assertEqual(
            [item["role"] for item in session.messages],
            ["user", "assistant"],
        )

    def test_torch_generated_ids_are_traced_when_requested(self) -> None:
        """Record generated ID artifacts through the PyTorch helper."""
        trace = self._trace(tokens=True)
        session = _session(trace=trace)
        torch = Mock()
        torch.long = "long"
        torch.inference_mode.return_value = nullcontext()
        model = Mock()
        model.generation_config.eos_token_id = 99
        output = MagicMock()
        output.__getitem__.return_value.tolist.return_value = [7, 8]
        model.generate.return_value = output
        session.llm._runtime.model = model
        with patch.object(_backends, "import_module", return_value=torch):
            _run_backend(session, [4], 2, trace_turn_id="turn-3")
        trace.emit.assert_called_once()
        args = trace.emit.call_args
        self.assertEqual(args.args[0], TRACE_EVENT_LLM_CALL_OUTPUT_TOKENS)
        self.assertEqual(args.kwargs["data"]["output_token_count"], 2)
        self.assertIn("output_token_ids_artifact", args.kwargs["data"])


class TestChatSessionClose(unittest.TestCase):
    """Test session shutdown and device-specific resource cleanup."""

    def test_close_clears_references_and_resets_history(self) -> None:
        """Clear model references while preserving initial instructions."""

        session = _session(system_prompt="Instruction", native_cleanup=True)
        session.llm._runtime.mlx_config = {"max_position_embeddings": 32}
        session.restore_history(
            [{"role": chat.USER_ROLE, "content": "Conversation"}]
        )
        with (
            patch.object(_backends.gc, "collect") as collect,
            patch.object(_backends, "import_module") as imports,
        ):
            session.close()
            session.close()
            self.assertIsNotNone(session.llm._runtime.model)
            session.llm.close()
            session.llm.close()

        collect.assert_called_once_with()
        imports.assert_not_called()
        self.assertIsNone(session.llm._runtime.model)
        self.assertIsNone(session.llm._runtime.mlx_config)
        self.assertIsNone(session.llm._runtime.tokenizer)
        self.assertEqual(
            session.messages,
            [{"role": chat.SYSTEM_ROLE, "content": "Instruction"}],
        )
        with self.assertRaisesRegex(RuntimeError, "closed"):
            session.reply("Hello")

    def test_device_specific_cleanup(self) -> None:
        """Clear caches only for supported accelerator devices."""

        for backend, device, method in (
            ("torch", "cpu", None),
            ("torch", "cuda", "cuda.empty_cache"),
            ("torch", "mps", "mps.empty_cache"),
            ("mlx", "metal", "clear_cache"),
        ):
            with self.subTest(backend=backend, device=device):
                session = _session(backend=backend, native_cleanup=True)
                session.llm._runtime.device = device
                backend_module = Mock()
                with (
                    patch.object(
                        _backends, "import_module", return_value=backend_module
                    ) as imported,
                    patch.object(_backends.gc, "collect"),
                ):
                    session.close()
                    session.llm.close()
                if method is None:
                    imported.assert_not_called()
                else:
                    imported.assert_called_once_with(
                        "mlx.core" if backend == "mlx" else "torch"
                    )
                    target = backend_module
                    for part in method.split("."):
                        target = getattr(target, part)
                    target.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
