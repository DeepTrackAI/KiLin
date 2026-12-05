"""Verify conversation isolation across shared, independently owned LLMs.

These tests use the real LLM call pipeline with a model-free backend. They
exercise ownership, per-call settings, callbacks, and history boundaries rather
than duplicating backend implementation details.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from contextlib import nullcontext
from unittest import TestCase
from unittest.mock import Mock, patch

from kilin import ChatSession
from kilin._model_completion import GenerationCancelled
from kilin.llm._backends import BackendResult
from tests.kilin._llm_fakes import fake_chat, fake_llm, mock_generation


class TestSharedConversationLLM(TestCase):
    """Protect ownership and isolation at the new conversation boundary."""

    def test_shared_weights_keep_independent_histories_and_preferences(self):
        llm = fake_llm(max_new_tokens=7)
        first = ChatSession(llm, system_prompt="First instruction")
        second = ChatSession(llm, system_prompt="Second instruction")
        first.configure_generation({"temperature": 0.7, "thinking": True})
        with mock_generation(first, side_effect=["First", "Second"]) as run:
            first.reply("One")
            second.reply("Two")
        self.assertIs(first.llm, second.llm)
        self.assertEqual(first.messages[-2]["content"], "One")
        self.assertEqual(second.messages[-2]["content"], "Two")
        self.assertEqual(first.messages[0]["content"], "First instruction")
        self.assertEqual(second.messages[0]["content"], "Second instruction")
        self.assertEqual(first.input_token_total, 3)
        self.assertEqual(second.input_token_total, 3)
        self.assertEqual(llm.settings.temperature, 0)
        self.assertEqual(second.temperature, 0)
        self.assertEqual(run.call_args_list[0].args[1].temperature, 0.7)
        self.assertEqual(run.call_args_list[1].args[1].temperature, 0)
        self.assertTrue(run.call_args_list[0].args[1].thinking)
        self.assertFalse(run.call_args_list[1].args[1].thinking)

    def test_closing_borrower_does_not_close_shared_model(self):
        llm = fake_llm()
        first, second = ChatSession(llm), ChatSession(llm)
        first.close()
        first.close()
        self.assertFalse(llm.closed)
        llm._runtime.close.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            first.reply("Closed")
        with mock_generation(second):
            self.assertEqual(second.reply("Still open"), "Answer")
        llm.close()
        llm.close()
        llm._runtime.close.assert_called_once_with()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            second.reply("Model closed")

    def test_side_generation_leaves_history_and_defaults_untouched(self):
        chat = fake_chat(thinking=True, temperature=0.6, max_new_tokens=9)
        chat.restore_history([{"role": "user", "content": "Old question"}])
        history = [dict(message) for message in chat.messages]
        configured = chat.settings
        messages = [
            {"role": "system", "content": "Choose one"},
            {"role": "user", "content": "Options"},
        ]
        with mock_generation(chat, return_value="Choice") as run:
            result = chat.generate(
                messages, thinking=False, temperature=0, max_new_tokens=4,
            )
        self.assertEqual(result.text, "Choice")
        self.assertIs(chat.last_result, result)
        self.assertEqual(chat.messages, history)
        self.assertEqual(chat.settings, configured)
        self.assertFalse(run.call_args.args[1].thinking)
        self.assertEqual(run.call_args.args[1].temperature, 0)
        self.assertEqual(run.call_args.args[1].max_new_tokens, 4)
        self.assertEqual(chat.input_token_total, 3)

    def test_explicit_auto_differs_from_omitted_reply_limit(self):
        chat = fake_chat(max_new_tokens=8)
        with mock_generation(chat) as run:
            chat.reply("Inherit")
            chat.reply("Use Auto", max_new_tokens=None)
        self.assertEqual(run.call_args_list[0].args[1].max_new_tokens, 8)
        self.assertEqual(run.call_args_list[1].args[1].max_new_tokens, 29)
        self.assertEqual(chat.max_new_tokens, 8)
        self.assertIsNone(chat.last_result.requested_settings.max_new_tokens)

    def test_call_snapshot_survives_conversation_settings_edit(self):
        chat = fake_chat(temperature=0.2, max_new_tokens=8)
        applied = []

        def generate(tokens, settings, call):
            applied.append(settings.temperature)
            chat.configure_generation({"temperature": 0.9})
            return BackendResult("Answer")

        with patch.object(chat.llm._runtime, "generate", side_effect=generate):
            chat.reply("First")
            first_result = chat.last_result
            chat.reply("Second")
        self.assertEqual(applied, [0.2, 0.9])
        self.assertEqual(first_result.resolved_settings.temperature, 0.2)
        self.assertEqual(chat.temperature, 0.9)
        self.assertEqual(chat.llm.settings.temperature, 0.2)

    def test_later_llm_defaults_do_not_replace_conversation_preferences(self):
        llm = fake_llm(temperature=0.2)
        old = ChatSession(llm)
        llm.configure_generation({"temperature": 0.8})
        new = ChatSession(llm)
        self.assertEqual(old.temperature, 0.2)
        self.assertEqual(new.temperature, 0.8)
        self.assertEqual(llm.settings.temperature, 0.8)

    def test_cancelled_call_does_not_leak_its_trace_or_stop_predicate(self):
        llm = fake_llm(max_new_tokens=4)

        def trace():
            sink = Mock()
            sink.include_content = sink.include_token_ids = False
            sink.span.side_effect = lambda *args, **kwargs: nullcontext()
            return sink

        first, second = ChatSession(llm, trace=trace()), ChatSession(
            llm, trace=trace()
        )
        first.stop_requested = lambda: True
        calls = []

        def generate(tokens, settings, call):
            calls.append(call)
            if call.stopped():
                raise GenerationCancelled("Stopped")
            return BackendResult("Answer")

        with patch.object(llm._runtime, "generate", side_effect=generate):
            with self.assertRaises(GenerationCancelled):
                first.reply("Stop", trace_turn_id="first")
            second.reply("Continue", trace_turn_id="second")
            first.reply("Explicitly clear Stop", stop_requested=None)
        self.assertIs(calls[0].trace, first.trace)
        self.assertEqual(calls[0].trace_turn_id, "first")
        self.assertIs(calls[1].trace, second.trace)
        self.assertEqual(calls[1].trace_turn_id, "second")
        self.assertIsNone(calls[1].stop_requested)
        self.assertIsNone(calls[2].stop_requested)
        self.assertEqual(len(first.messages), 2)
        self.assertEqual(first.messages[0]["content"], "Explicitly clear Stop")
        self.assertEqual(second.messages[0]["content"], "Continue")

    def test_requires_an_open_explicit_llm(self):
        for invalid in (None, "group/model", object()):
            with self.subTest(value=invalid):
                with self.assertRaises(TypeError):
                    ChatSession(invalid)
        llm = fake_llm()
        llm.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            ChatSession(llm)
