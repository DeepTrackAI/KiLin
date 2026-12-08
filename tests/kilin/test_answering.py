"""Unit tests for routing, side replies, and conversation history.

Tests use packaged project types and deterministic fake model sessions. They
exercise observable routing contracts and malformed-input recovery without
loading models or accessing the network.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import re
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from kilin import answering
from kilin.chat import ASSISTANT_ROLE, SYSTEM_ROLE, USER_ROLE
from kilin.project_type import (
    HISTORY_POLICY_NONE,
    HISTORY_POLICY_RECENT,
    HISTORY_POLICY_RELEVANT,
    project_type,
)
from kilin.rag import Evidence


def _turn(
    question: str,
    answer: str,
    citations: tuple[int, ...] = (1,),
    *,
    intent: str | None = None,
) -> SimpleNamespace:
    """Construct an earlier turn without a model or retrieval index.

    Parameters
    ----------
    question: str
        User question retained for the conversation.
    answer: str
        Model answer, possibly containing numbered citations.
    citations: tuple[int, ...], optional
        Evidence citation numbers. Defaults to ``(1,)``.
    intent: str | None, optional
        Stored intent identifier. Defaults to ``None``.

    Returns
    -------
    SimpleNamespace
        Minimal turn with question, answer, evidence, and parameters.

    """

    evidence = tuple(
        Evidence(number, Path(f"src/file{number}.py"), 1, 2, "fit", "text")
        for number in citations
    )
    parameters = {"intent": intent} if intent is not None else {}
    return SimpleNamespace(
        question=question,
        answer=answer,
        evidence=evidence,
        parameters=parameters,
    )


class _FakeChat:
    """Simulate side replies while retaining mutable conversation state.

    Attributes
    ----------
    messages: list[dict[str, str]]
        In-memory chat history, including the original system instruction.
    thinking: bool
        Current generation setting.
    temperature: float
        Current sampling temperature.
    response: str
        Text returned by the fake reply operation.
    reply_error: Exception | None
        Error raised instead of generating a reply, when supplied.
    observations: list[dict[str, object]]
        State and arguments captured at the time of each reply.

    """

    def __init__(
        self,
        *,
        response: str = "<think>draft</think>Final reply.",
        reply_error: Exception | None = None,
    ) -> None:
        """Initialize a fake chat with nondefault generation settings.

        Parameters
        ----------
        response: str, optional
            Generated text. Defaults to a reply with a thinking block.
        reply_error: Exception | None, optional
            Exception raised by ``reply``. Defaults to ``None``.

        """

        self.messages = [
            {"role": SYSTEM_ROLE, "content": "Original instructions"},
            {"role": USER_ROLE, "content": "Earlier question"},
            {"role": ASSISTANT_ROLE, "content": "Earlier answer"},
        ]
        self.thinking = True
        self.temperature = 0.6
        self.response = response
        self.reply_error = reply_error
        self.observations: list[dict[str, object]] = []

    def restore_history(self, messages: list[dict[str, str]]) -> None:
        """Copy replacement messages to the mutable conversation state.

        Parameters
        ----------
        messages: list[dict[str, str]]
            Replacement chat messages.

        """

        self.messages = [dict(message) for message in messages]

    def configure_generation(self, settings: dict[str, object]) -> None:
        """Apply the generation settings supplied by ``side_reply``.

        Parameters
        ----------
        settings: dict[str, object]
            Settings containing thinking and temperature.

        """

        self.thinking = bool(settings["thinking"])
        self.temperature = float(settings["temperature"])

    def generate(
        self,
        messages,
        *,
        max_new_tokens=None,
        thinking=None,
        temperature=None,
        inherit_sampling=True,
        token_callback=None,
        language_context=(),
    ):
        """Observe explicit call inputs without mutating configured state."""

        self.observations.append(
            {
                "message": messages[-1]["content"],
                "max_new_tokens": max_new_tokens,
                "thinking": self.thinking if thinking is None else thinking,
                "temperature": (
                    self.temperature if temperature is None else temperature
                ),
                "history": [dict(item) for item in messages[:-1]],
                "token_callback": token_callback,
                "language_context": language_context,
                "inherit_sampling": inherit_sampling,
            }
        )
        if self.reply_error is not None:
            raise self.reply_error
        if token_callback is not None:
            token_callback(self.response)
        result = SimpleNamespace(
            text=self.response,
            finish_reason=getattr(self, "last_finish_reason", None),
            repetition=(),
            prompt_opens_thinking=getattr(
                self, "_last_prompt_opens_thinking", False,
            ),
        )
        self.last_result = result
        return result


class TestPackagedAnsweringDefaults(unittest.TestCase):
    """Test that routing uses the validated packaged answering settings."""

    def test_configured_limits_match_runtime_constants(self) -> None:
        """Keep numerical routing limits consistent with the JSON values."""

        path = Path(answering.__file__).with_name("kilin_defaults.json")
        config = json.loads(path.read_text(encoding="utf-8"))["ANSWERING"]
        names = {
            "MAX_RELATED_TURNS": answering.MAX_RELATED_TURNS,
            "MAX_LISTED_TURNS": answering.MAX_LISTED_TURNS,
            "ROUTER_MAX_TOKENS": answering._ROUTER_MAX_TOKENS,
            "SUMMARY_MAX_TOKENS": answering._SUMMARY_MAX_TOKENS,
            "SUMMARY_ANSWER_MAX_CHARACTERS": (
                answering._SUMMARY_ANSWER_MAX_CHARACTERS
            ),
            "REPRESENTATION_MAX_CHARACTERS": (
                answering._REPRESENTATION_MAX_CHARACTERS
            ),
            "REPRESENTATION_MAX_SOURCES": (
                answering._REPRESENTATION_MAX_SOURCES
            ),
            "SHORT_QUESTION_MAX_WORDS": answering._SHORT_QUESTION_MAX_WORDS,
        }
        for name, current in names.items():
            with self.subTest(name=name):
                self.assertEqual(current, config[name])
                self.assertGreater(current, 0)

    def test_configured_language_heuristics_match_runtime(self) -> None:
        """Compile exactly the stored regex and use the stored vocabulary."""

        path = Path(answering.__file__).with_name("kilin_defaults.json")
        config = json.loads(path.read_text(encoding="utf-8"))["ANSWERING"]
        self.assertEqual(
            answering._REFERS_BACK.pattern, config["REFERS_BACK_PATTERN"]
        )
        self.assertEqual(
            answering._COMMON_WORDS, frozenset(config["COMMON_WORDS"])
        )
        self.assertEqual(
            answering._REFERS_BACK.flags & re.I, re.I
        )
        self.assertTrue(answering.refers_back("Frob quux?"))
        self.assertFalse(answering.refers_back("Frob quux baz?"))

    def test_section_has_only_documented_answering_keys(self) -> None:
        """Prevent unreviewed default keys or accidental format additions."""

        path = Path(answering.__file__).with_name("kilin_defaults.json")
        config = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(
            set(config["ANSWERING"]),
            {
                "MAX_RELATED_TURNS",
                "MAX_LISTED_TURNS",
                "ROUTER_MAX_TOKENS",
                "SUMMARY_MAX_TOKENS",
                "SUMMARY_ANSWER_MAX_CHARACTERS",
                "REPRESENTATION_MAX_CHARACTERS",
                "REPRESENTATION_MAX_SOURCES",
                "SHORT_QUESTION_MAX_WORDS",
                "REFERS_BACK_PATTERN",
                "COMMON_WORDS",
            },
        )
        self.assertNotIn("EMBEDDING", config)
        self.assertNotIn("DEFAULT_QUERY_FORMAT", config)


class TestStripThinking(unittest.TestCase):
    """Test extraction and removal of model-generated thinking text."""

    def test_extracts_complete_and_template_opened_thinking(self) -> None:
        """Read thinking separately from answer text in common formats."""

        self.assertEqual(
            answering.extract_thinking(
                "<think>First</think>Body<think>Second</think>"
            ),
            "First\n\nSecond",
        )
        self.assertEqual(
            answering.extract_thinking("Template reasoning</think>Answer"),
            "Template reasoning",
        )
        self.assertEqual(
            answering.extract_thinking("Implicit</think><think>More</think>"),
            "Implicit\n\nMore",
        )

    def test_extracts_open_thinking_without_inventing_answer(self) -> None:
        """Keep an unfinished thought without retaining ordinary text."""

        self.assertEqual(
            answering.extract_thinking("Text<think>unfinished"),
            "unfinished",
        )
        self.assertEqual(answering.extract_thinking("Plain answer"), "")
        self.assertEqual(answering.extract_thinking(""), "")

    def test_removes_complete_thinking_blocks(self) -> None:
        """Remove multiple reasoning blocks without removing answer text."""

        self.assertEqual(
            answering.strip_thinking(
                "<think>reason 1</think>Answer. <think>reason 2</think>Done."
            ),
            "Answer. Done.",
        )

    def test_handles_template_opened_thinking(self) -> None:
        """Discard text before a closing tag without an opening tag."""

        self.assertEqual(
            answering.strip_thinking("model reasoning</think> Result"),
            "Result",
        )

    def test_discards_unclosed_thinking_and_strips_whitespace(self) -> None:
        """Do not leak text following an unfinished thinking opener."""

        self.assertEqual(answering.strip_thinking("Text <think>draft"), "Text")
        self.assertEqual(answering.strip_thinking("  Answer  "), "Answer")


class TestSideReply(unittest.TestCase):
    """Test restoration of model state after temporary side requests."""

    def test_side_reply_restores_history_and_generation_settings(self) -> None:
        """Use greedy nonthinking generation and restore the caller state."""

        chat = _FakeChat()
        original = [dict(message) for message in chat.messages]

        result = answering.side_reply(
            chat, "Side instructions", "Classify this", max_new_tokens=23
        )

        self.assertEqual(result, "Final reply.")
        self.assertEqual(chat.messages, original)
        self.assertTrue(chat.thinking)
        self.assertEqual(chat.temperature, 0.6)
        self.assertEqual(
            chat.observations,
            [
                {
                    "message": "Classify this",
                    "max_new_tokens": 23,
                    "thinking": False,
                    "temperature": 0.0,
                    "history": [
                        {"role": SYSTEM_ROLE, "content": "Side instructions"}
                    ],
                    "token_callback": None,
                    "language_context": (),
                    "inherit_sampling": False,
                }
            ],
        )

    def test_side_reply_never_temporarily_mutates_caller(self) -> None:
        """Streaming observes the original history and configured values."""

        chat = _FakeChat(response="Result")
        original_history = chat.messages
        chat.restore_history = Mock(side_effect=AssertionError("history"))
        chat.configure_generation = Mock(
            side_effect=AssertionError("settings"),
        )

        def observe(_text):
            self.assertIs(chat.messages, original_history)
            self.assertTrue(chat.thinking)
            self.assertEqual(chat.temperature, 0.6)

        self.assertEqual(
            answering.side_reply(
                chat, "Router", "Decide", max_new_tokens=16,
                token_callback=observe,
            ), "Result",
        )
        chat.restore_history.assert_not_called()
        chat.configure_generation.assert_not_called()

    def test_side_reply_strips_prompt_boundaries(self) -> None:
        """Preserve prompt normalization without changing caller history."""

        chat = _FakeChat(response="Result")
        original_history = chat.messages
        answering.side_reply(
            chat, "  System instructions\n", "\n Question  ",
            max_new_tokens=7,
        )
        self.assertEqual(chat.observations[0]["history"], [
            {"role": SYSTEM_ROLE, "content": "System instructions"},
        ])
        self.assertEqual(chat.observations[0]["message"], "Question")
        self.assertIs(chat.messages, original_history)

    def test_side_reply_rejects_empty_prompts_before_generation(self):
        """Keep the validated chat boundary for independent messages."""

        for system, prompt in (
            (" \n", "Question"), (None, "Question"),
            ("System", " \n"), ("System", None),
        ):
            with self.subTest(system=system, prompt=prompt):
                chat = _FakeChat()
                original_history = chat.messages
                with self.assertRaisesRegex(ValueError, "nonempty"):
                    answering.side_reply(
                        chat, system, prompt, max_new_tokens=7,
                    )
                self.assertEqual(chat.observations, [])
                self.assertIs(chat.messages, original_history)

    def test_tool_side_reply_inherits_generation_settings(self) -> None:
        """Inherit thinking/temperature and cap the tool output budget."""

        chat = _FakeChat()
        chat.max_new_tokens = 64
        original = [dict(message) for message in chat.messages]
        result = answering.side_reply(
            chat, "Tool system", "Tool question", max_new_tokens=250,
            inherit_settings=True,
        )
        self.assertEqual(result, "Final reply.")
        self.assertEqual(chat.messages, original)
        observation = chat.observations[0]
        self.assertTrue(observation["thinking"])
        self.assertEqual(observation["temperature"], 0.6)
        self.assertEqual(observation["max_new_tokens"], 64)
        # Router calls retain their existing deterministic behavior.
        answering.side_reply(
            chat, "Router", "Choose", max_new_tokens=30,
        )
        self.assertFalse(chat.observations[1]["thinking"])
        self.assertEqual(chat.observations[1]["temperature"], 0.0)

    def test_visible_tool_reply_preserves_thinking_and_stream(self) -> None:
        """Return the raw tool answer without altering the streamed text."""

        chat = _FakeChat()
        history = [dict(message) for message in chat.messages]
        streamed: list[str] = []

        answer = answering.side_reply(
            chat, "Tool", "Summarize", max_new_tokens=120,
            token_callback=streamed.append, inherit_settings=True,
            preserve_thinking=True,
        )

        self.assertEqual(answer, "<think>draft</think>Final reply.")
        self.assertEqual(streamed, [answer])
        self.assertEqual(chat.messages, history)
        self.assertTrue(chat.thinking)
        self.assertEqual(chat.temperature, 0.6)
        self.assertTrue(chat.observations[0]["thinking"])

    def test_internal_tool_reply_strips_thinking_by_default(self) -> None:
        """Do not expose thinking from tool calls used internally."""

        chat = _FakeChat()
        answer = answering.side_reply(
            chat, "Tool", "Inspect", max_new_tokens=120,
            inherit_settings=True,
        )

        self.assertEqual(answer, "Final reply.")
        self.assertTrue(chat.observations[0]["thinking"])

    def test_tool_side_reply_inherits_token_budget_by_default(self) -> None:
        """No tool cap: use the active user-selected output allowance."""

        chat = _FakeChat()
        chat.max_new_tokens = 4096
        original = [dict(message) for message in chat.messages]
        result = answering.side_reply(
            chat, "Tool system", "Check the quotation",
            max_new_tokens=None, inherit_settings=True,
        )
        self.assertEqual(result, "Final reply.")
        self.assertEqual(chat.messages, original)
        observation = chat.observations[0]
        self.assertEqual(observation["max_new_tokens"], 4096)
        self.assertTrue(observation["thinking"])
        self.assertEqual(observation["temperature"], 0.6)

        # Thinking bypasses a local cap, while respecting the user maximum.
        answering.side_reply(
            chat, "Tool system", "Check the quotation",
            max_new_tokens=2048, inherit_settings=True,
        )
        self.assertEqual(chat.observations[1]["max_new_tokens"], 4096)
        answering.side_reply(
            chat, "Tool system", "Check the quotation",
            max_new_tokens=8192, inherit_settings=True,
        )
        self.assertEqual(chat.observations[2]["max_new_tokens"], 4096)

    def test_tool_side_reply_restores_history_after_failure(self) -> None:
        """An inherited tool reply cannot corrupt the conversation."""

        chat = _FakeChat(reply_error=RuntimeError("model failed"))
        original = [dict(message) for message in chat.messages]
        with self.assertRaisesRegex(RuntimeError, "model failed"):
            answering.side_reply(
                chat, "Tool", "Question", max_new_tokens=120,
                inherit_settings=True,
            )
        self.assertEqual(chat.messages, original)
        self.assertTrue(chat.thinking)
        self.assertEqual(chat.temperature, 0.6)

    def test_side_reply_passes_token_callback(self) -> None:
        """Forward streaming output without retaining side messages."""

        chat = _FakeChat(response="Streamed reply")
        received: list[str] = []
        original = [dict(message) for message in chat.messages]

        callback = received.append
        result = answering.side_reply(
            chat,
            "Side instructions",
            "Side question",
            max_new_tokens=9,
            token_callback=callback,
        )

        self.assertEqual(result, "Streamed reply")
        self.assertEqual(received, ["Streamed reply"])
        self.assertIs(chat.observations[0]["token_callback"], callback)
        self.assertEqual(chat.messages, original)

    def test_reply_exception_restores_history_and_settings(self) -> None:
        """Restore the original state even after partial reply mutation."""

        chat = _FakeChat(reply_error=RuntimeError("generation failed"))
        original = [dict(message) for message in chat.messages]

        with self.assertRaisesRegex(RuntimeError, "generation failed"):
            answering.side_reply(
                chat, "Side instructions", "Question", max_new_tokens=12
            )

        self.assertEqual(chat.messages, original)
        self.assertTrue(chat.thinking)
        self.assertEqual(chat.temperature, 0.6)

    def test_token_callback_exception_restores_history(self) -> None:
        """Do not leak an in-progress side reply after callback failure."""

        chat = _FakeChat(response="Streamed reply")
        original = [dict(message) for message in chat.messages]

        def failing_callback(_text: str) -> None:
            """Represent a callback that rejects generated output."""

            raise RuntimeError("stream callback failed")

        with self.assertRaisesRegex(RuntimeError, "stream callback failed"):
            answering.side_reply(
                chat,
                "Side instructions",
                "Side question",
                max_new_tokens=8,
                token_callback=failing_callback,
            )

        self.assertEqual(chat.messages, original)
        self.assertTrue(chat.thinking)
        self.assertEqual(chat.temperature, 0.6)

    def test_repeated_side_replies_never_accumulate_history(self) -> None:
        """Begin each independent side request with only its own system."""

        chat = _FakeChat(response="Result")
        original = [dict(message) for message in chat.messages]

        for number in (1, 2):
            answer = answering.side_reply(
                chat, f"System {number}", "Question", max_new_tokens=8
            )
            self.assertEqual(answer, "Result")
            self.assertEqual(chat.messages, original)

        self.assertEqual(len(chat.observations), 2)
        self.assertEqual(
            [item["history"][0]["content"] for item in chat.observations],
            ["System 1", "System 2"],
        )

    def test_setting_configuration_exception_restores_history(self) -> None:
        """Keep history when validating per-call settings fails."""

        chat = _FakeChat()
        original = [dict(message) for message in chat.messages]
        failure = RuntimeError("invalid generation settings")
        with patch.object(chat, "generate", side_effect=failure) as generate:
            with self.assertRaisesRegex(RuntimeError, "invalid generation"):
                answering.side_reply(
                    chat, "System", "Question", max_new_tokens=8
                )

        self.assertEqual(chat.messages, original)
        self.assertEqual(chat.observations, [])
        self.assertTrue(chat.thinking)
        self.assertEqual(chat.temperature, 0.6)
        generate.assert_called_once()


class TestRouting(unittest.TestCase):
    """Test router output validation and deterministic fallback choices."""

    def setUp(self) -> None:
        """Create code-project turns without loading a language model."""

        self.config = project_type("code")
        self.turns = [_turn(f"q{n}", f"a{n} [1].") for n in range(1, 5)]

    def _route(
        self, reply: str, question: str = "next?"
    ) -> answering.RouteDecision:
        """Return a decision using deterministic mocked router output.

        Parameters
        ----------
        reply: str
            Model-produced router response.
        question: str, optional
            User question being classified. Defaults to ``'next?'``.

        Returns
        -------
        answering.RouteDecision
            Checked router decision.

        """

        with patch.object(answering, "side_reply", return_value=reply):
            return answering.route_question(
                object(), self.config, self.turns, question
            )

    def test_valid_reply_is_used(self) -> None:
        """Use a valid intent and deduplicate bounded turn references."""

        decision = self._route(
            'Sure: {"intent": "code_generation", "standalone": false, '
            '"related_turns": [1, 9, 2, 2]}'
        )
        self.assertEqual(decision.intent, "code_generation")
        self.assertEqual(decision.related_turn_ids, (1, 2))
        self.assertTrue(decision.refers_back)
        self.assertFalse(decision.standalone)
        self.assertIsNone(decision.fallback)
        self.assertIn("code_generation", decision.raw)

    def test_writing_router_uses_default_only_as_fallback(self) -> None:
        """Preserve source-free edits and use grounded fallback on errors.

        """

        writing = project_type("writing")
        cases = (
            (
                '{"intent": "writing", "standalone": true}',
                "Help me improve my draft", "writing",
            ),
            (
                "invalid router output",
                "Help me improve my draft", "grounded_writing",
            ),
            (
                '{"intent": "grounded_writing", "standalone": true}',
                "Rewrite this abstract for clarity", "writing",
            ),
        )
        for reply, question, expected in cases:
            with self.subTest(reply=reply, question=question):
                with patch.object(answering, "side_reply",
                                  return_value=reply):
                    decision = answering.route_question(
                        object(), writing, [], question
                    )
                self.assertEqual(decision.intent, expected)

    def test_unknown_intent_falls_back(self) -> None:
        """Preserve the default intent and explain an unknown identifier."""

        decision = self._route('{"intent": "poetry", "standalone": true}')
        self.assertEqual(decision.intent, self.config.default_intent)
        self.assertIn("poetry", decision.fallback)
        self.assertTrue(decision.standalone)

    def test_non_string_intents_fall_back_without_raising(self) -> None:
        """Reject non-string model intent IDs without failing routing."""

        for value in ([], {}, ["code_explanation"], 3, False, None):
            with self.subTest(value=value):
                reply = json.dumps(
                    {"intent": value, "standalone": True}
                )
                decision = self._route(reply)
                self.assertEqual(decision.intent, self.config.default_intent)
                self.assertEqual(decision.related_turn_ids, ())
                self.assertEqual(
                    decision.fallback, "intent was not a string"
                )

    def test_non_list_related_turns_preserve_valid_intent(self) -> None:
        """Discard invalid history fields without replacing the intent."""

        for value in (
            3, {"turn": 2}, True, 1.5, "turn 2", "1, bad, 2", "",
            "[1,2]", "1-2", "1,,2", "1.0",
        ):
            with self.subTest(value=str(value)[:60]):
                reply = json.dumps(
                    {
                        "intent": "code_generation",
                        "standalone": False,
                        "related_turns": value,
                    }
                )
                decision = self._route(reply)
                self.assertEqual(decision.intent, "code_generation")
                self.assertFalse(decision.standalone)
                self.assertEqual(decision.related_turn_ids, ())
                self.assertEqual(
                    decision.fallback, "related_turns was not a list"
                )
                self.assertEqual(decision.raw, reply)

    def test_numeric_string_related_turns_are_normalized(self) -> None:
        """Recover only explicit integer IDs and apply ordinary bounds."""

        for value, expected in (
            ("1,2", (1, 2)),
            ("2", (2,)),
            (" 4, 1, 2, 3, 2, 0, 99 ", (2, 3, 4)),
            ("0,99", ()),
            ("2," + "9" * 5000, (2,)),
            ("0" * 5000 + "3", (3,)),
        ):
            with self.subTest(value=value[:60]):
                reply = json.dumps({
                    "intent": "code_generation", "standalone": False,
                    "related_turns": value,
                })
                decision = self._route(reply)
                self.assertEqual(decision.intent, "code_generation")
                self.assertEqual(decision.related_turn_ids, expected)
                self.assertFalse(decision.standalone)
                self.assertIn("normalized to a list", decision.fallback)
                self.assertEqual(decision.raw, reply)

    def test_related_string_overrides_true_standalone(self) -> None:
        """Use the same consistency check as for integer arrays."""

        decision = self._route(
            '{"intent": "code_generation", "standalone": true, '
            '"related_turns": "2"}'
        )
        self.assertFalse(decision.standalone)
        self.assertEqual(decision.related_turn_ids, (2,))

    def test_combined_router_field_errors_keep_intent_diagnostic(self) -> None:
        """Report independent invalid fields instead of masking one."""

        decision = self._route(
            '{"intent": "unknown", "standalone": "true", '
            '"related_turns": {"turn": 1}}'
        )
        self.assertEqual(decision.intent, self.config.default_intent)
        self.assertFalse(decision.standalone)
        self.assertEqual(decision.related_turn_ids, ())
        self.assertIn("unknown intent", decision.fallback)
        self.assertIn("standalone was not a boolean", decision.fallback)
        self.assertIn("related_turns was not a list", decision.fallback)

    def test_bad_history_keeps_valid_standalone(self) -> None:
        """Do not replace a valid standalone flag with the default."""

        decision = self._route(
            '{"intent": "code_generation", "standalone": true, '
            '"related_turns": "unusable"}'
        )
        self.assertEqual(decision.intent, "code_generation")
        self.assertTrue(decision.standalone)
        self.assertEqual(decision.related_turn_ids, ())
        self.assertEqual(decision.fallback, "related_turns was not a list")

    def test_writing_followup_recovers_numeric_string(self) -> None:
        """Preserve the grammar-check intent from the observed failure."""

        config = project_type("writing")
        turns = [
            _turn("Check the grammar of SI.tex.", "Grammar issue.",
                  intent="writing_check"),
            _turn("Check the grammar of SI.tex.", "Grammar correction.",
                  intent="writing_check"),
        ]
        raw = (
            '{"intent": "writing_check", "standalone": false, '
            '"related_turns": "1,2"}'
        )
        with patch.object(answering, "side_reply", return_value=raw) as rt:
            decision = answering.route_question(
                object(), config, turns, "I meant the grammar"
            )
        rt.assert_called_once()
        self.assertEqual(decision.intent, "writing_check")
        self.assertEqual(decision.related_turn_ids, (1, 2))
        self.assertFalse(decision.standalone)
        self.assertIn("normalized to a list", decision.fallback)
        self.assertEqual(decision.raw, raw)

    def test_recovered_history_does_not_bypass_required_words(self) -> None:
        """Retain the independent wording restriction on writing checks."""

        config = project_type("writing")
        turns = [_turn("Check the grammar of SI.tex.", "Grammar issue.",
                       intent="writing_check")]
        raw = (
            '{"intent": "writing_check", "standalone": false, '
            '"related_turns": "1"}'
        )
        retry = '{"intent": "grounded_writing", "standalone": false}'
        with patch.object(answering, "side_reply",
                          side_effect=(raw, retry)) as rt:
            decision = answering.route_question(
                object(), config, turns, "Can you check lso the main text?"
            )
        self.assertEqual(rt.call_count, 2)
        self.assertNotIn("- writing_check:", rt.call_args.args[2])
        self.assertEqual(decision.intent, "grounded_writing")
        self.assertEqual(decision.related_turn_ids, (1,))
        self.assertIn("lacks its required words", decision.fallback)
        self.assertIn("normalized to a list", decision.fallback)

    def test_null_related_turns_is_treated_as_absent(self) -> None:
        """Allow null in the optional related-turn field for compatibility."""

        reply = (
            '{"intent": "code_generation", "standalone": false, '
            '"related_turns": null}'
        )
        decision = self._route(reply)
        self.assertEqual(decision.intent, "code_generation")
        self.assertEqual(decision.related_turn_ids, ())
        self.assertIsNone(decision.fallback)

    def test_non_boolean_standalone_uses_safe_default(self) -> None:
        """Use position-based standalone defaults for malformed flags."""

        reply = (
            '{"intent": "code_generation", "standalone": "false"}'
        )
        decision = self._route(reply)
        self.assertFalse(decision.standalone)
        self.assertEqual(
            decision.fallback, "standalone was not a boolean"
        )

    def test_invalid_json_falls_back_without_related_turns(self) -> None:
        """Use the default intent for non-JSON or non-object replies."""

        for reply in ("REUSE", "[1, 2]", '{"intent": missing}'):
            with self.subTest(reply=reply):
                decision = self._route(reply)
                self.assertEqual(decision.intent, self.config.default_intent)
                self.assertEqual(decision.related_turn_ids, ())
                self.assertEqual(decision.fallback, "reply was not JSON")

    def test_invalid_related_turn_ids_are_excluded(self) -> None:
        """Reject booleans, strings, duplicates, and out-of-range numbers."""

        decision = self._route(
            '{"intent": "code_generation", "standalone": false, '
            '"related_turns": [false, true, -1, 0, "2", 2, 2, 99]}'
        )
        self.assertEqual(decision.related_turn_ids, (2,))
        self.assertIsNone(decision.fallback)

    def test_router_uses_newest_three_related_turns(self) -> None:
        """Bound related turns by the configured maximum and recency."""

        decision = self._route(
            '{"intent": "code_explanation", "standalone": false, '
            '"related_turns": [4, 1, 3, 2]}'
        )
        self.assertEqual(
            decision.related_turn_ids,
            (2, 3, 4),
        )
        self.assertEqual(
            len(decision.related_turn_ids), answering.MAX_RELATED_TURNS
        )

    def test_missing_standalone_defaults_by_conversation_position(
        self,
    ) -> None:
        """A missing standalone flag is true only without earlier turns."""

        raw = '{"intent": "code_explanation"}'
        decision = self._route(raw)
        self.assertFalse(decision.standalone)

        with patch.object(answering, "side_reply", return_value=raw):
            first = answering.route_question(
                object(), self.config, [], "Explain the repository"
            )
        self.assertTrue(first.standalone)

    def test_related_ids_override_a_true_standalone_flag(self) -> None:
        """Treat explicit related turns as a nonstandalone decision."""

        decision = self._route(
            '{"intent": "code_explanation", "standalone": true, '
            '"related_turns": [2]}'
        )
        self.assertEqual(decision.related_turn_ids, (2,))
        self.assertFalse(decision.standalone)

    def test_small_talk_shortcut_skips_the_router_model(self) -> None:
        """Only whole-message greetings skip classification."""

        reply = '{"intent": "code_explanation", "standalone": true}'
        with patch.object(
            answering, "side_reply", return_value=reply
        ) as router:
            decision = answering.route_question(
                object(), self.config, self.turns, "How are you today?"
            )
            mixed = answering.route_question(
                object(), self.config, self.turns, "hi, what does fit do?"
            )

        self.assertEqual(decision.intent, "small_talk")
        self.assertTrue(decision.standalone)
        self.assertIsNotNone(decision.shortcut)
        self.assertIsNone(mixed.shortcut)
        router.assert_called_once()

    def test_follow_up_tools_need_an_earlier_answer(self) -> None:
        """Replace an answer-inspecting tool for a new question on a file."""

        literature = project_type("literature")
        reply = '{"intent": "source_context", "standalone": true}'
        cases = (
            ("In Figure 1G of smith20.pdf, what does 79.7 represent?",
             literature.default_intent),
            ("Show the sentence you cited from smith20.pdf.",
             "source_context"),
            ("Show the context of the first cited passage.",
             "source_context"),
        )
        for question, intent in cases:
            with self.subTest(question=question):
                with patch.object(answering, "side_reply",
                                  return_value=reply):
                    decision = answering.route_question(
                        object(), literature, self.turns, question
                    )
                self.assertEqual(decision.intent, intent)
                if intent == literature.default_intent:
                    self.assertIn("names a file", decision.fallback)

    def test_follow_up_tools_are_rerouted_without_them(self) -> None:
        """Ask the router again without tools that need an earlier answer."""

        literature = project_type("literature")
        replies = [
            '{"intent": "source_context", "standalone": true}',
            '{"intent": "topic_listing", "standalone": true}',
        ]
        question = (
            "Which passages of smith20.pdf explain how its interface works?"
        )
        with patch.object(
            answering, "side_reply", side_effect=replies
        ) as reply:
            decision = answering.route_question(
                object(), literature, self.turns, question
            )

        self.assertEqual(decision.intent, "topic_listing")
        self.assertIn("source_context replaced by topic_listing",
                      decision.fallback)
        first, second = (call.args[2] for call in reply.call_args_list)
        self.assertIn("- source_context:", first)
        self.assertNotIn("- source_context:", second)
        self.assertIn("- topic_listing:", second)

    def test_wording_cues_set_the_intent(self) -> None:
        """Let clear wording overrule the router's intent."""

        literature = project_type("literature")
        cases = (
            ("Give me an overview of the BRAPH 2 paper.", "research_briefing",
             "paper_overview"),
            ("Prepare a research briefing for smith20.pdf.",
             "research_briefing", "research_briefing"),
            ("Summarize its main contributions and limitations.",
             "question_answering", "question_answering"),
            ("How does BRAPH 2 differ from the earlier BRAPH framework?",
             "question_answering", "compare_sources"),
            ("Write a structured report comparing the methods of a.pdf "
             "and b.pdf.", "report_generation", "report_generation"),
            ("Of the BRAPH mentions you listed, which describe software "
             "features?", "mention_classification", "refine_results"),
            ("Find new passages discussing interfaces, not just the "
             "earlier matches.", "refine_results", "topic_listing"),
        )
        for question, routed, expected in cases:
            with self.subTest(question=question):
                reply = json.dumps({"intent": routed, "standalone": True})
                with patch.object(answering, "side_reply",
                                  return_value=reply) as call:
                    decision = answering.route_question(
                        object(), literature, self.turns, question
                    )
                self.assertEqual(decision.intent, expected)
                self.assertEqual(call.call_count, 1)
                if routed != expected:
                    self.assertIn("set by the question's wording",
                                  decision.fallback)

    def test_recorded_source_grounding_and_overview_requests(self) -> None:
        """Preserve source-based drafting and ordinary evidence queries."""

        cases = (
            ("literature", "Summarize the acquisition and analysis "
             "parameters reported in the new notes, with evidence for each.",
             "question_answering", "question_answering"),
            ("literature", "Summarize article.tex.",
             "question_answering", "paper_overview"),
            ("writing", "Write a concise abstract from study_a.txt. "
             "Preserve the reported sample size, drift values and units; "
             "identify the data as synthetic.", "writing", "grounded_writing"),
            ("writing", "Suggest a clearer abstract for article.tex, keeping "
             "its scientific meaning and LaTeX commands.",
             "writing", "grounded_writing"),
            ("writing", "Rewrite the paragraph about retrieval-augmented "
             "generation in article.tex for clarity.",
             "grounded_writing", "grounded_writing"),
            ("writing", "Rewrite this abstract for clarity.",
             "grounded_writing", "writing"),
            ("creative_brainstorming", "Design a feasible first experiment "
             "using the constraints in constraints.md and state a falsifying "
             "result.", "develop_idea", "grounded_ideation"),
            ("creative_brainstorming", "Invent three wild ideas from "
             "imagination alone.", "open_ideation", "open_ideation"),
        )
        for kind, question, routed, expected in cases:
            with self.subTest(kind=kind, question=question):
                config = project_type(kind)
                reply = json.dumps({"intent": routed, "standalone": True})
                with patch.object(answering, "side_reply",
                                  return_value=reply):
                    decision = answering.route_question(
                        object(), config, [], question,
                    )
                self.assertEqual(decision.intent, expected)
                if expected in ("grounded_writing", "grounded_ideation"):
                    self.assertEqual(
                        config.intents[expected].retrieval_mode, "search",
                    )

    def test_code_routing_cues_preserve_listing_and_generation(
        self,
    ) -> None:
        """Apply code relation cues without hijacking other code intents."""

        code = project_type("code")
        cases = (
            ("Which functions call save?", "mention_listing",
             "code_explanation"),
            ("What calls save?", "mention_listing", "code_explanation"),
            ("Find every use of save.", "mention_listing",
             "mention_listing"),
            ("List every call to save.", "mention_listing",
             "mention_listing"),
            ("Write a function which calls save.", "code_generation",
             "code_generation"),
            ("Which functions handle loading?", "topic_listing",
             "topic_listing"),
        )
        for question, routed, expected in cases:
            with self.subTest(question=question):
                reply = json.dumps({"intent": routed, "standalone": True})
                with patch.object(
                    answering, "side_reply", return_value=reply
                ) as router:
                    decision = answering.route_question(
                        object(), code, [], question
                    )
                self.assertEqual(decision.intent, expected)
                router.assert_called_once()

    def test_required_words_rule_out_an_intent(self) -> None:
        """Ask again without an intent whose required words are absent."""

        literature = project_type("literature")
        replies = [
            '{"intent": "reference_check", "standalone": true}',
            '{"intent": "question_answering", "standalone": true}',
        ]
        question = "Did the original paper a.pdf support plug-ins?"
        with patch.object(
            answering, "side_reply", side_effect=replies
        ) as reply:
            decision = answering.route_question(
                object(), literature, self.turns, question
            )

        self.assertEqual(decision.intent, "question_answering")
        self.assertIn("lacks its required words", decision.fallback)
        self.assertNotIn("- reference_check:",
                         reply.call_args_list[1].args[2])
        with patch.object(
            answering, "side_reply",
            return_value='{"intent": "reference_check", "standalone": true}',
        ):
            kept = answering.route_question(
                object(), literature, self.turns,
                "Check the references of a.pdf.",
            )
        self.assertEqual(kept.intent, "reference_check")

    def test_router_errors_do_not_stop_answers(self) -> None:
        """Use a fallback when generation of the route raises."""

        with patch.object(
            answering, "side_reply", side_effect=OSError("offline")
        ):
            decision = answering.route_question(
                object(), self.config, self.turns, "why?"
            )

        self.assertEqual(decision.intent, self.config.default_intent)
        self.assertIn("router failed: offline", decision.fallback)
        self.assertTrue(decision.refers_back)
        self.assertFalse(decision.standalone)
        self.assertEqual(decision.related_turn_ids, ())

    def test_router_failure_on_first_turn_is_standalone(self) -> None:
        """Avoid attributing related turns to a failed first routing call."""

        with patch.object(
            answering, "side_reply", side_effect=RuntimeError("failure")
        ):
            decision = answering.route_question(
                object(), self.config, [], "What is fit?"
            )

        self.assertTrue(decision.standalone)
        self.assertEqual(decision.related_turn_ids, ())
        self.assertEqual(decision.intent, self.config.default_intent)


class TestHistoryPrerequisites(unittest.TestCase):
    """Require usable active-chat history before offering follow-up intents."""

    def setUp(self) -> None:
        self.code = project_type("code")
        self.question = (
            "Where does KíLín decide which earlier turns enter the prompt?"
        )
        self.followups = (
            "source_context", "refine_results", "conversation_followup",
            "rephrase_previous",
        )

    def test_prompt_offers_only_eligible_intents_across_project_types(
        self,
    ) -> None:
        """Exclude by declarations, not by project type or intent name."""
        expected = {
            "code": self.followups,
            "literature": self.followups,
            "reviewing": ("source_context",),
            "writing": (),
            "grounded_brainstorming": (),
            "creative_brainstorming": (),
        }
        for kind, unavailable in expected.items():
            with self.subTest(kind=kind):
                config = project_type(kind)
                reply = json.dumps({
                    "intent": config.default_intent, "standalone": True,
                })
                with patch.object(answering, "side_reply",
                                  return_value=reply) as router:
                    decision = answering.route_question(
                        object(), config, [], self.question,
                    )
                router.assert_called_once()
                self.assertEqual(decision.intent, config.default_intent)
                prompt = router.call_args.args[2]
                for name in config.intents:
                    self.assertEqual(f"- {name}:" in prompt,
                                     name not in unavailable, name)
                self.assertNotIn('Example for intent', prompt)

    def test_rejects_followup_choices_without_eligible_history(self) -> None:
        """Even an ignored prompt restriction cannot restore a follow-up."""
        greeting = _turn("Hi", "Hello.", (), intent="small_talk")
        useful = _turn("Explain fitting", "Fit a model.")
        cases = (
            ("empty", [], frozenset()),
            ("small talk", [greeting], frozenset()),
            ("rejected", [useful], frozenset({1})),
            ("mixed skipped", [greeting, useful], frozenset({2})),
        )
        for label, turns, rejected in cases:
            for name in self.followups:
                with self.subTest(history=label, intent=name):
                    reply = json.dumps({
                        "intent": name, "standalone": True,
                    })
                    with patch.object(answering, "side_reply",
                                      return_value=reply) as router:
                        decision = answering.route_question(
                            object(), self.code, turns, self.question,
                            excluded_turn_ids=rejected,
                        )
                    self.assertEqual(decision.intent, "code_explanation")
                    self.assertEqual(decision.related_turn_ids, ())
                    self.assertIn("no eligible earlier turn",
                                  decision.fallback)
                    self.assertEqual(router.call_count, 2)
                    for call in router.call_args_list:
                        prompt = call.args[2]
                        self.assertIn("Earlier turns:\nnone", prompt)
                        for forbidden in self.followups:
                            self.assertNotIn(f"- {forbidden}:", prompt)

    def test_reroute_can_select_a_nondefault_eligible_intent(self) -> None:
        """A wrong first choice does not force the default unnecessarily."""
        replies = (
            '{"intent": "source_context", "standalone": true}',
            '{"intent": "debugging", "standalone": true}',
        )
        with patch.object(answering, "side_reply",
                          side_effect=replies) as router:
            decision = answering.route_question(
                object(), self.code, [], self.question,
            )
        self.assertEqual(decision.intent, "debugging")
        self.assertEqual(decision.raw, replies[0])
        self.assertIn("source_context replaced by debugging",
                      decision.fallback)
        self.assertEqual(router.call_count, 2)

    def test_reroute_accepts_valid_intent_with_bad_history(self) -> None:
        """Do not reject an allowed second intent for a history error."""

        first = '{"intent": "source_context", "standalone": true}'
        for history in (
            {"standalone": "true"},
            {"standalone": True, "related_turns": "invalid"},
            {"standalone": True, "related_turns": "1,2"},
        ):
            with self.subTest(history=history):
                retry = json.dumps({"intent": "debugging", **history})
                with patch.object(answering, "side_reply",
                                  side_effect=(first, retry)) as rt:
                    decision = answering.route_question(
                        object(), self.code, [], self.question,
                    )
                self.assertEqual(decision.intent, "debugging")
                self.assertEqual(decision.related_turn_ids, ())
                self.assertTrue(decision.standalone)
                self.assertEqual(rt.call_count, 2)

    def test_reroute_rejects_invalid_intent_with_recoverable_history(
        self,
    ) -> None:
        """Never accept an invented or excluded intent after repair."""

        first = '{"intent": "source_context", "standalone": true}'
        for intent in ("unknown", "source_context", [], None):
            with self.subTest(intent=intent):
                retry = json.dumps({
                    "intent": intent, "standalone": False,
                    "related_turns": "1,2",
                })
                with patch.object(answering, "side_reply",
                                  side_effect=(first, retry)) as rt:
                    decision = answering.route_question(
                        object(), self.code, [], self.question,
                    )
                self.assertEqual(decision.intent, "code_explanation")
                self.assertEqual(decision.related_turn_ids, ())
                self.assertEqual(rt.call_count, 2)

    def test_retry_error_cannot_restore_an_unavailable_default(self) -> None:
        """Use a safe fallback even if the second router call fails."""
        config = replace(self.code, default_intent="conversation_followup")
        replies = (
            '{"intent": "source_context", "standalone": true}',
            RuntimeError("router offline"),
        )
        with patch.object(answering, "side_reply",
                          side_effect=replies) as router:
            decision = answering.route_question(
                object(), config, [], self.question,
            )
        self.assertEqual(decision.intent, "code_explanation")
        self.assertEqual(decision.related_turn_ids, ())
        self.assertEqual(router.call_count, 2)
        self.assertIn("no eligible earlier turn", decision.fallback)

    def test_wording_reroute_retains_hard_exclusions(self) -> None:
        """A retry due to wording cannot choose a history-only tool."""
        config = project_type("literature")
        replies = (
            '{"intent": "reference_check", "standalone": true}',
            '{"intent": "source_context", "standalone": true}',
        )
        with patch.object(answering, "side_reply",
                          side_effect=replies) as router:
            decision = answering.route_question(
                object(), config, [], "How does the sensor work?",
            )
        self.assertEqual(decision.intent, config.default_intent)
        self.assertEqual(router.call_count, 2)
        prompt = router.call_args.args[2]
        self.assertNotIn("- reference_check:", prompt)
        for name in self.followups:
            self.assertNotIn(f"- {name}:", prompt)

    def test_refinement_cue_cannot_bypass_missing_history(self) -> None:
        """A built-in wording cue needs the same prerequisite as routing."""
        config = project_type("literature")
        question = "Of the passages you previously listed, which discuss X?"
        reply = '{"intent": "question_answering", "standalone": true}'
        for turns, expected in (
            ([], "question_answering"),
            ([_turn("List passages", "X is discussed [1].")],
             "refine_results"),
        ):
            with self.subTest(history=bool(turns)), patch.object(
                answering, "side_reply", return_value=reply
            ) as router:
                decision = answering.route_question(
                    object(), config, turns, question,
                )
                self.assertEqual(decision.intent, expected)
                self.assertEqual(decision.related_turn_ids,
                                 (1,) if turns else ())
                router.assert_called_once()

    def test_eligible_cue_after_an_unavailable_cue_is_not_lost(self) -> None:
        """Filter cue matches before applying their configured order."""
        pattern = re.compile(r"\bcalibration\b", re.I)
        intents = {
            name: replace(self.code.intents[name], cues=(pattern,))
            for name in ("source_context", "debugging")
        }
        intents["code_explanation"] = self.code.intents["code_explanation"]
        config = replace(self.code, intents=intents)
        reply = '{"intent": "code_explanation", "standalone": true}'
        with patch.object(answering, "side_reply", return_value=reply):
            decision = answering.route_question(
                object(), config, [], "Explain calibration.",
            )
        self.assertEqual(decision.intent, "debugging")

    def test_shortcut_cannot_bypass_missing_history(self) -> None:
        """Custom whole-message shortcuts obey history prerequisites."""
        pattern = re.compile(r"show the context", re.I)
        followup = replace(self.code.intents["source_context"],
                           shortcuts=(pattern,))
        intents = {**self.code.intents, "source_context": followup}
        config = replace(self.code, intents=intents)
        reply = '{"intent": "code_explanation", "standalone": true}'
        with patch.object(answering, "side_reply",
                          return_value=reply) as router:
            decision = answering.route_question(
                object(), config, [], "Show the context.",
            )
        self.assertEqual(decision.intent, "code_explanation")
        self.assertIsNone(decision.shortcut)
        router.assert_called_once()

    def test_followups_stay_available_with_one_usable_turn(self) -> None:
        """An eligible answer need not be latest or contain citations."""
        turns = [
            _turn("Explain calibration", "It uses a fixed reference.", ()),
            _turn("Thanks", "You're welcome.", (), intent="small_talk"),
            _turn("Another answer", "Excluded."),
        ]
        for name in self.followups:
            with self.subTest(intent=name):
                reply = json.dumps({"intent": name, "standalone": False})
                with patch.object(answering, "side_reply",
                                  return_value=reply) as router:
                    decision = answering.route_question(
                        object(), self.code, turns, "Explain that further.",
                        excluded_turn_ids=frozenset({3}),
                    )
                self.assertEqual(decision.intent, name)
                self.assertEqual(decision.related_turn_ids, (1,))
                self.assertFalse(decision.standalone)
                prompt = router.call_args.args[2]
                for allowed in self.followups:
                    self.assertIn(f"- {allowed}:", prompt)
                self.assertIn("Turn 1:", prompt)
                self.assertNotIn("Turn 2:", prompt)
                self.assertNotIn("Turn 3:", prompt)
                router.assert_called_once()

    def test_stored_no_history_policy_remains_authoritative(self) -> None:
        """A saved source-free turn may have a changed current intent."""
        turn = _turn("Old task", "Old answer.", (),
                     intent="code_explanation")
        turn.parameters.update({
            "intent_history_policy": "none",
            "intent_retrieval_mode": "none",
            "intent_tool_used": False,
        })
        reply = '{"intent": "source_context", "standalone": true}'
        with patch.object(answering, "side_reply",
                          return_value=reply) as router:
            decision = answering.route_question(
                object(), self.code, [turn], self.question,
            )
        self.assertEqual(decision.intent, "code_explanation")
        self.assertNotIn("Turn 1:", router.call_args.args[2])

    def test_conditional_writing_tool_is_available_on_first_turn(self) -> None:
        """Conditional follow-up metadata is not a hard prerequisite."""
        for kind in ("literature", "reviewing", "writing"):
            config = project_type(kind)
            for question in (
                "Check the grammar of draft.tex.",
                "Rewrite line 75 of draft.tex.",
            ):
                with self.subTest(kind=kind, question=question):
                    reply = '{"intent": "writing_check", "standalone": true}'
                    with patch.object(answering, "side_reply",
                                      return_value=reply) as router:
                        decision = answering.route_question(
                            object(), config, [], question,
                        )
                    self.assertEqual(decision.intent, "writing_check")
                    self.assertEqual(decision.related_turn_ids, ())
                    self.assertIn("- writing_check:",
                                  router.call_args.args[2])
                    router.assert_called_once()

    def test_custom_tool_and_reuse_intent_use_the_same_contract(self) -> None:
        """Use the registered tool declaration, not a built-in name list."""
        name = "external_followup"
        registry = dict(answering.registered_tools())
        registry[name] = replace(registry["show_source"], name=name)
        followup = self.code.intents["source_context"]
        intents = {
            "inspect_previous": replace(
                followup, intent_id="inspect_previous",
                tool=replace(followup.tool, name=name),
            ),
            "reuse_notes": replace(
                self.code.intents["conversation_followup"],
                intent_id="reuse_notes",
            ),
            "code_explanation": self.code.intents["code_explanation"],
        }
        config = replace(self.code, intents=intents)
        for selected in ("inspect_previous", "reuse_notes"):
            for turns in ([], [_turn("Explain X", "X is a value.")]):
                with self.subTest(intent=selected, history=bool(turns)):
                    reply = json.dumps({"intent": selected})
                    with (
                        patch.object(answering, "registered_tools",
                                     return_value=registry),
                        patch.object(answering, "side_reply",
                                     return_value=reply) as router,
                    ):
                        decision = answering.route_question(
                            object(), config, turns, "Explain that further.",
                        )
                    self.assertEqual(decision.intent, selected if turns
                                     else "code_explanation")
                    self.assertEqual(f"- {selected}:" in
                                     router.call_args.args[2], bool(turns))

    def test_unavailable_default_cannot_be_restored_by_invalid_reply(
        self,
    ) -> None:
        """Reject an unavailable configured default on every fallback."""
        config = replace(self.code, default_intent="source_context")
        cases = (
            RuntimeError("offline"), "not JSON", '{"intent": "missing"}',
            '{"intent": "source_context", "standalone": true}',
            '{"intent": 17}',
            '{"intent": "code_explanation", "related_turns": "invalid"}',
        )
        for response in cases:
            with self.subTest(response=response):
                options = ({"side_effect": response}
                           if isinstance(response, Exception)
                           else {"return_value": response})
                with patch.object(answering, "side_reply", **options) as rt:
                    decision = answering.route_question(
                        object(), config, [], self.question,
                    )
                self.assertEqual(decision.intent, "code_explanation")
                self.assertEqual(decision.related_turn_ids, ())
                self.assertIsNotNone(decision.fallback)
                self.assertLessEqual(rt.call_count, 2)
                for call in rt.call_args_list:
                    self.assertNotIn("- source_context:", call.args[2])
                    self.assertNotIn('Example: {"intent": "source_context"',
                                     call.args[2])

    def test_all_followup_configuration_fails_before_model_call(self) -> None:
        """Do not invent an intent when no configured choice is eligible."""
        config = replace(
            self.code, default_intent="source_context",
            intents={name: self.code.intents[name] for name in self.followups},
        )
        with patch.object(answering, "side_reply") as router:
            with self.assertRaisesRegex(ValueError, "No available intents"):
                answering.route_question(object(), config, [], self.question)
        router.assert_not_called()

    def test_tool_only_alternative_requires_a_valid_model_choice(self) -> None:
        """An available tool can be chosen, but not silently guessed."""
        config = replace(
            self.code, default_intent="source_context",
            intents={name: self.code.intents[name]
                     for name in ("source_context", "project_inventory")},
        )
        first = '{"intent": "source_context", "standalone": true}'
        second = '{"intent": "project_inventory", "standalone": true}'
        with patch.object(answering, "side_reply",
                          side_effect=(first, second)):
            decision = answering.route_question(
                object(), config, [], "Which files are in the project?",
            )
        self.assertEqual(decision.intent, "project_inventory")
        with patch.object(answering, "side_reply", return_value=first):
            with self.assertRaisesRegex(ValueError, "No suitable alternative"):
                answering.route_question(object(), config, [], self.question)

    def test_repeat_cannot_reinstate_unavailable_saved_route(self) -> None:
        """A formerly source-free intent may now require earlier history."""
        turn = _turn(self.question, "Old answer.", (), intent="source_context")
        turn.parameters.update({
            "intent_history_policy": "none",
            "intent_retrieval_mode": "none",
            "intent_tool_used": False,
            "standalone": True, "related_turn_ids": [],
        })
        choose = Mock(return_value=0)
        reply = '{"intent": "code_explanation", "standalone": true}'
        with patch.object(answering, "side_reply", return_value=reply):
            decision = answering.route_question(
                object(), self.code, [turn], self.question, choose=choose,
            )
        choose.assert_not_called()
        self.assertEqual(decision.intent, "code_explanation")
        self.assertEqual(decision.repeated_turn, 1)

    def test_another_way_keeps_history_prerequisites(self) -> None:
        """Exclude both the repeated route and unavailable follow-up tools."""
        turn = _turn(self.question, "Old answer.", (),
                     intent="code_explanation")
        turn.parameters.update({
            "intent_history_policy": "none",
            "intent_retrieval_mode": "none",
            "intent_tool_used": False,
            "standalone": True, "related_turn_ids": [],
        })
        choose = Mock(return_value=1)
        reply = '{"intent": "source_context", "standalone": true}'
        with patch.object(answering, "side_reply",
                          return_value=reply) as router:
            decision = answering.route_question(
                object(), self.code, [turn], self.question, choose=choose,
            )
        choose.assert_called_once()
        router.assert_called_once()
        self.assertTrue(decision.another_way)
        self.assertNotIn(
            decision.intent, (*self.followups, "code_explanation")
        )
        for forbidden in (*self.followups, "code_explanation"):
            self.assertNotIn(f"- {forbidden}:", router.call_args.args[2])


class TestRepeatedQuestions(unittest.TestCase):
    """Test that the router is told when a question repeats a turn."""

    def setUp(self) -> None:
        """Create a conversation whose second of three turns used a tool."""

        self.config = project_type("code")
        self.turns = [
            _turn("Explain the fit function", "Fit trains [1]. More."),
            _turn("List every MRI scanner", "Two scanners [1]. More."),
            _turn("Explain the predict function", "It predicts [1]. More."),
        ]
        self.turns[1].parameters = {"intent": "code_generation"}

    def _route(
        self,
        question: str,
        excluded: frozenset[int] = frozenset(),
    ) -> tuple[answering.RouteDecision, str]:
        """Route a question and return the router's user prompt.

        Parameters
        ----------
        question: str
            User question being classified.
        excluded: frozenset[int], optional
            Turns excluded from routing. Defaults to none.

        Returns
        -------
        tuple[answering.RouteDecision, str]
            The decision, and the prompt the router model received.

        """

        reply = '{"intent": "debugging", "standalone": true}'
        with patch.object(
            answering, "side_reply", return_value=reply
        ) as side:
            decision = answering.route_question(
                object(), self.config, self.turns, question,
                excluded_turn_ids=excluded,
            )
        return decision, side.call_args.args[2]

    def test_router_is_told_about_a_repeat_and_decides(self) -> None:
        """Name the turn and its intent; keep the router's choice."""

        for question in (
            "List every MRI scanner",
            "list every mri scanner?",
        ):
            with self.subTest(question=question):
                decision, prompt = self._route(question)
                self.assertIn(
                    "repeats turn 2, which was answered as code_generation.",
                    prompt,
                )
                self.assertEqual(decision.repeated_turn, 2)
                self.assertEqual(decision.intent, "debugging")

    def test_repeat_of_the_last_turn_only_names_it(self) -> None:
        """Without the user, the note never suggests another intent."""

        del self.turns[2]
        decision, prompt = self._route("List every MRI scanner")
        self.assertIn(
            "repeats turn 2, which was answered as code_generation.", prompt
        )
        self.assertNotIn("different", prompt.split("New question:")[1])
        self.assertEqual(decision.repeated_turn, 2)

    def test_user_chooses_how_to_answer_a_back_to_back_repeat(self) -> None:
        """Same way reuses the saved route; another way reroutes."""

        del self.turns[2]
        self.turns[1].parameters = {
            "intent": "project_inventory",
            "standalone": True,
            "related_turn_ids": [],
        }
        reply = '{"intent": "debugging", "standalone": true}'
        for choice, intent, asked in (
            (0, "project_inventory", False),
            (1, "debugging", True),
        ):
            with self.subTest(choice=choice):
                choose = Mock(return_value=choice)
                with patch.object(
                    answering, "side_reply", return_value=reply
                ) as side:
                    decision = answering.route_question(
                        object(), self.config, self.turns,
                        "List every MRI scanner", choose=choose,
                    )
                question, options = choose.call_args.args
                self.assertIn("right after the last answer", question)
                self.assertEqual(
                    options,
                    ("Same way again (Project inventory)", "Try another way"),
                )
                self.assertEqual(decision.intent, intent)
                self.assertEqual(decision.repeated_turn, 2)
                self.assertEqual(decision.another_way, asked)
                self.assertEqual(side.called, asked)
                if asked:
                    intents = side.call_args.args[2].split("Earlier")[0]
                    self.assertNotIn("- project_inventory:", intents)
                    # Reuse intents would answer from the same passages.
                    self.assertNotIn("- conversation_followup:", intents)
                    self.assertNotIn("- rephrase_previous:", intents)
                    self.assertIn("- debugging:", intents)

    def test_cancelled_or_unusable_choice_leaves_it_to_the_router(
        self,
    ) -> None:
        """Route with the repeat note when the user cancels."""

        del self.turns[2]
        self.turns[1].parameters = {
            "intent": "project_inventory",
            "standalone": True,
            "related_turn_ids": [],
        }
        choose = Mock(return_value=None)
        reply = '{"intent": "debugging", "standalone": true}'
        with patch.object(answering, "side_reply", return_value=reply):
            decision = answering.route_question(
                object(), self.config, self.turns,
                "List every MRI scanner", choose=choose,
            )
        self.assertEqual(decision.intent, "debugging")

        # Without a saved route there is nothing to repeat, so no question.
        self.turns[1].parameters = {}
        choose.reset_mock()
        with patch.object(answering, "side_reply", return_value=reply):
            answering.route_question(
                object(), self.config, self.turns,
                "List every MRI scanner", choose=choose,
            )
        choose.assert_not_called()

    def test_earlier_repeats_are_not_asked_about(self) -> None:
        """Only a question asked twice in a row asks the user."""

        choose = Mock(return_value=0)
        reply = '{"intent": "debugging", "standalone": true}'
        with patch.object(answering, "side_reply", return_value=reply):
            answering.route_question(
                object(), self.config, self.turns,
                "List every MRI scanner", choose=choose,
            )
        choose.assert_not_called()

    def test_back_to_back_repeat_counts_even_when_it_points_back(
        self,
    ) -> None:
        """Right after the same question, "they" means the same thing."""

        self.turns[2].question = "Which dataset did they use?"
        decision, prompt = self._route("which dataset did they use")
        self.assertEqual(decision.repeated_turn, 3)
        self.assertIn("repeats turn 3", prompt)

    def test_singular_and_plural_are_different_for_repeat_matching(
        self,
    ) -> None:
        """Plural heuristics must not trigger a repeat-choice dialog."""

        decision, _ = self._route("List every MRI scanners")
        self.assertIsNone(decision.repeated_turn)
        self.assertEqual(answering._singular("studies"), "study")
        for word in ("analysis", "process", "corpus", "gas"):
            with self.subTest(word=word):
                self.assertEqual(answering._singular(word), word)

    def test_repeats_preserve_negation_order_names_and_counts(self) -> None:
        """Avoid offering rerouting for semantically distinct questions."""

        pairs = (
            ("Use model A", "Do not use model A"),
            ("The result works", "The result does not work"),
            ("What is the new result?", "What is the news result?"),
            ("List 2 scanners", "List 3 scanners"),
            ("Model A compares with B", "Model B compares with A"),
            ("Use MRI once", "Use MRI twice"),
        )
        for earlier, question in pairs:
            with self.subTest(question=question):
                self.turns[1].question = earlier
                decision, prompt = self._route(question)
                self.assertIsNone(decision.repeated_turn)
                self.assertNotIn("repeats turn", prompt)

    def test_another_way_keeps_new_related_turns(self) -> None:
        """Use rerouting context, not the prior answer's saved context."""

        del self.turns[2]
        self.turns[0].question = "List every MRI scanner model"
        self.turns[1].parameters = {
            "intent": "project_inventory", "standalone": True,
            "related_turn_ids": [],
        }
        reply = (
            '{"intent": "debugging", "standalone": false, '
            '"related_turns": [1]}'
        )
        with patch.object(answering, "side_reply", return_value=reply):
            decision = answering.route_question(
                object(), self.config, self.turns,
                "List every MRI scanner", choose=lambda *_: 1,
            )
        self.assertEqual(decision.intent, "debugging")
        self.assertEqual(decision.related_turn_ids, (1,))
        self.assertFalse(decision.standalone)
        self.assertTrue(decision.another_way)

    def test_another_way_keeps_recovered_related_turns(self) -> None:
        """Keep the alternative intent and recheck its recovered IDs."""

        del self.turns[2]
        self.turns[0].question = "List every MRI scanner model"
        self.turns[1].parameters = {
            "intent": "project_inventory", "standalone": True,
            "related_turn_ids": [],
        }
        raw = (
            '{"intent": "debugging", "standalone": false, '
            '"related_turns": "1,2"}'
        )
        with patch.object(answering, "side_reply", return_value=raw) as rt:
            decision = answering.route_question(
                object(), self.config, self.turns,
                "List every MRI scanner", choose=lambda *_: 1,
                excluded_turn_ids=frozenset((1,)),
            )
        rt.assert_called_once()
        self.assertEqual(decision.intent, "debugging")
        self.assertEqual(decision.related_turn_ids, (2,))
        self.assertFalse(decision.standalone)
        self.assertTrue(decision.another_way)
        self.assertIn("normalized to a list", decision.fallback)

    def test_alternative_never_falls_back_to_excluded_default(self) -> None:
        """An invalid router reply cannot restore the previous method."""

        del self.turns[2]
        self.turns[1].parameters = {
            "intent": self.config.default_intent,
            "standalone": True, "related_turn_ids": [],
        }
        for response in ("invalid JSON", '{"intent": "code_explanation"}'):
            with self.subTest(response=response), patch.object(
                answering, "side_reply", return_value=response
            ):
                decision = answering.route_question(
                    object(), self.config, self.turns,
                    "List every MRI scanner", choose=lambda *_: 1,
                )
                self.assertNotEqual(
                    decision.intent, self.config.default_intent
                )
                self.assertTrue(decision.another_way)

    def test_new_questions_are_not_repeats(self) -> None:
        """A changed name, an added word, or pointing back later is new."""

        self.turns[1].question = "List every MRI scanner it uses"
        for question in (
            "List every CT scanner",
            "List every MRI scanner model",
            "List every MRI scanner it uses",
        ):
            with self.subTest(question=question):
                decision, prompt = self._route(question)
                self.assertIsNone(decision.repeated_turn)
                self.assertNotIn("repeats turn", prompt)

    def test_excluded_turns_are_not_matched(self) -> None:
        """A disliked answer is never named as the repeated turn."""

        decision, prompt = self._route(
            "List every MRI scanner", frozenset({2})
        )
        self.assertIsNone(decision.repeated_turn)
        self.assertNotIn("repeats turn", prompt)


class TestRouterPrompt(unittest.TestCase):
    """Test the router prompt's scope and conversation representation."""

    def test_lists_configured_intents_and_question(self) -> None:
        """Show supported intent descriptions and the current question."""

        config = project_type("literature")
        with patch.object(
            answering, "side_reply", return_value="not JSON"
        ) as router:
            answering.route_question(
                object(), config, [], "What does MRI measure?"
            )

        system, prompt = router.call_args.args[1:3]
        self.assertIn("literature collection", system)
        self.assertIn("small_talk:", prompt)
        self.assertIn("question_answering:", prompt)
        self.assertIn("New question: What does MRI measure?", prompt)
        self.assertIn('"related_turns"', prompt)
        self.assertIn("Earlier turns:\nnone", prompt)
        self.assertIn(
            'Example: {"intent": "question_answering", '
            '"standalone": true}',
            prompt,
        )
        self.assertNotIn('"related_turns": [2]}', prompt)
        self.assertEqual(router.call_args.kwargs, {"max_new_tokens": 64})

    def test_limits_listed_turns_to_latest_thirty(self) -> None:
        """Keep the router prompt bounded even with a long conversation."""

        config = project_type("literature")
        turns = [_turn(f"Topic_{n}", "Response") for n in range(1, 36)]
        with patch.object(
            answering, "side_reply", return_value="not JSON"
        ) as router:
            answering.route_question(
                object(), config, turns, "How does it work?"
            )

        prompt = router.call_args.args[2]
        self.assertNotIn("Turn 5:", prompt)
        self.assertIn("Turn 6:", prompt)
        self.assertIn("Turn 35:", prompt)
        self.assertEqual(
            prompt.count(" | Sources: "), answering.MAX_LISTED_TURNS
        )

    def test_excludes_small_talk_from_router_context(self) -> None:
        """Do not show conversation-ignoring turns to the router."""

        config = project_type("literature")
        turns = [
            _turn("Hello", "Hi", intent="small_talk"),
            _turn("What is NOVA?", "A model."),
        ]
        with patch.object(
            answering, "side_reply", return_value="not JSON"
        ) as router:
            answering.route_question(
                object(), config, turns, "What is RFE?"
            )

        prompt = router.call_args.args[2]
        self.assertNotIn("Turn 1:", prompt)
        self.assertIn("Turn 2: Q: What is NOVA?", prompt)

    def test_uses_saved_turn_representation_when_available(self) -> None:
        """Prefer a saved summary over rebuilding it from current text."""

        config = project_type("code")
        turn = _turn("Newer question", "Newer answer")
        turn.parameters["representation"] = {
            "turn_id": 99,
            "question": "Saved question",
            "sources": ["saved.py:method"],
            "summary": "Saved summary.",
        }
        with patch.object(
            answering, "side_reply", return_value="not JSON"
        ) as router:
            answering.route_question(
                object(), config, [turn], "What happens next?"
            )

        prompt = router.call_args.args[2]
        self.assertIn("Turn 1: Q: Saved question", prompt)
        self.assertIn("Sources: saved.py:method", prompt)
        self.assertIn("A: Saved summary.", prompt)
        self.assertNotIn("Newer question", prompt)

    def test_rebuilds_malformed_saved_turn_representations(self) -> None:
        """Rebuild a turn when saved summary fields are incorrectly typed."""

        valid = {
            "question": "Saved question",
            "sources": ["saved.py:fit"],
            "summary": "Saved summary.",
        }
        malformed = (
            {**valid, "question": ["wrong type"]},
            {**valid, "question": "  "},
            {**valid, "sources": 42},
            {**valid, "sources": ["saved.py:fit", 17]},
            {**valid, "summary": {"text": "wrong type"}},
            {**valid, "question": "Q" * 201},
            {**valid, "summary": "S" * 201},
            {**valid, "sources": ["f.py"] * 6},
        )
        config = project_type("code")
        for stored in malformed:
            with self.subTest(stored=stored):
                turn = _turn("Original question", "Original answer.")
                turn.parameters["representation"] = stored
                with patch.object(
                    answering, "side_reply", return_value="not JSON"
                ) as router:
                    answering.route_question(
                        object(), config, [turn], "What happens next?"
                    )
                prompt = router.call_args.args[2]
                self.assertIn("Turn 1: Q: Original question", prompt)
                self.assertIn("A: Original answer.", prompt)
                self.assertNotIn("Saved summary.", prompt)
                self.assertIs(turn.parameters["representation"], stored)

    def test_missing_saved_fields_rebuild_representation(self) -> None:
        """Missing sources and summary must not crash prompt formatting."""

        config = project_type("code")
        turn = _turn("Original question", "Original answer")
        turn.parameters["representation"] = {"question": "Saved"}
        with patch.object(
            answering, "side_reply", return_value="not JSON"
        ) as router:
            answering.route_question(
                object(), config, [turn], "What happens next?"
            )
        self.assertIn(
            "Turn 1: Q: Original question", router.call_args.args[2]
        )

    def test_invalid_turn_parameters_do_not_break_routing(self) -> None:
        """Treat malformed persisted turn metadata as nonrestrictive."""

        config = project_type("code")
        turn = _turn("Original question", "Original answer")
        for parameters in (["invalid metadata"], {"intent": []}):
            with self.subTest(parameters=parameters):
                turn.parameters = parameters
                with patch.object(
                    answering, "side_reply", return_value="not JSON"
                ) as router:
                    decision = answering.route_question(
                        object(), config, [turn], "What happens next?"
                    )
                self.assertEqual(decision.intent, config.default_intent)
                self.assertIn(
                    "Turn 1: Q: Original question",
                    router.call_args.args[2],
                )

    def test_includes_example_for_reuse_intent(self) -> None:
        """Use a structural example without mislabeling user wording."""

        config = project_type("code")
        turns = [_turn("How is it loaded?", "With a loader.")]
        with patch.object(
            answering, "side_reply", return_value="not JSON"
        ) as router:
            answering.route_question(
                object(), config, turns, "What happens next?"
            )

        prompt = router.call_args.args[2]
        self.assertIn("- conversation_followup:", prompt)
        self.assertIn(
            'Example for intent "conversation_followup" referring to turn 1: '
            '{"intent": "conversation_followup", "standalone": false, '
            '"related_turns": [1]}',
            prompt,
        )
        self.assertNotIn('Example: "just in two sentences"', prompt)
        self.assertIn("- rephrase_previous:", prompt)


class TestRelatedTurnChecks(unittest.TestCase):
    """Test related-turn acceptance and search-query construction."""

    def setUp(self) -> None:
        """Prepare a small-talk turn and an evidence-bearing turn."""

        self.config = project_type("literature")
        self.turns = [
            _turn("how are you", "Fine, thanks.", (), intent="small_talk"),
            _turn("what is NOVA", "NOVA analyses infrared spectra [1]."),
        ]

    def _route(
        self, question: str, related: str, intent: str = "question_answering"
    ) -> tuple[answering.RouteDecision, str]:
        """Return a checked decision and captured router prompt.

        Parameters
        ----------
        question: str
            Question to route.
        related: str
            JSON list of related turn numbers.
        intent: str, optional
            Intent in the mocked reply. Defaults to question answering.

        Returns
        -------
        tuple[answering.RouteDecision, str]
            Checked routing result and user prompt.

        """

        reply = (
            f'{{"intent": "{intent}", "standalone": false, '
            f'"related_turns": {related}}}'
        )
        with patch.object(
            answering, "side_reply", return_value=reply
        ) as router:
            decision = answering.route_question(
                object(), self.config, self.turns, question
            )
        return decision, router.call_args.args[2]

    def test_question_naming_its_own_topic_drops_unrelated_turns(
        self,
    ) -> None:
        """Discard unrelated turns despite the model's related labels."""

        decision, prompt = self._route("what is RFE", "[1, 2]")
        self.assertEqual(decision.related_turn_ids, ())
        self.assertTrue(decision.standalone)
        self.assertEqual(
            [number for number, _ in decision.dropped_turns], [1, 2]
        )
        self.assertIn("ignores the conversation", decision.dropped_turns[0][1])
        self.assertNotIn("Turn 1:", prompt)
        self.assertIn("what is NOVA", prompt)
        self.assertEqual(
            answering.search_text("what is RFE", self.turns, decision),
            "what is RFE",
        )

    def test_recovered_ids_do_not_bypass_relevance_or_small_talk(self) -> None:
        """String IDs are subject to the same relation checks as arrays."""

        for question, expected in (
            ("what is RFE", ()),
            ("what are NOVA's limitations", (2,)),
            ("What did you say earlier?", (2,)),
        ):
            with self.subTest(question=question):
                decision, _ = self._route(question, '"1,2,99"')
                canonical, _ = self._route(question, "[1,2,99]")
                self.assertEqual(decision.intent, canonical.intent)
                self.assertEqual(decision.related_turn_ids, expected)
                self.assertEqual(decision.standalone, canonical.standalone)
                self.assertEqual(decision.dropped_turns,
                                 canonical.dropped_turns)
                self.assertIn("normalized to a list", decision.fallback)

    def test_shared_term_keeps_a_turn_without_extending_search(
        self,
    ) -> None:
        """Keep a topical reference but do not rewrite standalone search."""

        question = "what are NOVA's limitations"
        decision, _ = self._route(question, "[2]")
        self.assertEqual(decision.related_turn_ids, (2,))
        self.assertFalse(decision.refers_back)
        self.assertEqual(
            answering.search_text(question, self.turns, decision), question
        )

    def test_pointing_back_adds_related_questions_to_search(self) -> None:
        """Expand deictic queries using earlier user wording only."""

        question = "how do I install it?"
        decision, _ = self._route(question, "[2]")
        self.assertEqual(decision.related_turn_ids, (2,))
        self.assertTrue(decision.refers_back)
        self.assertEqual(
            answering.search_text(question, self.turns, decision),
            "how do I install it? what is NOVA",
        )

    def test_ignored_conversation_turn_is_never_related(self) -> None:
        """Reject small talk even if a question explicitly refers back."""

        decision, _ = self._route("What did you say earlier?", "[1]")
        self.assertEqual(decision.related_turn_ids, ())
        self.assertEqual(
            decision.dropped_turns,
            ((1, "turn ignores the conversation"),),
        )

    def test_reuse_intent_falls_back_to_latest_non_small_talk(self) -> None:
        """Reuse the last meaningful turn when no related ID is retained."""

        decision, _ = self._route(
            "Just in two sentences", "[]", "rephrase_previous"
        )
        self.assertEqual(decision.related_turn_ids, (2,))
        self.assertFalse(decision.standalone)

    def test_followup_tool_falls_back_to_latest_non_small_talk(self) -> None:
        """Resolve follow-up tools against an earlier meaningful answer."""

        decision, _ = self._route(
            "Show that source", "[]", "source_context"
        )
        self.assertEqual(decision.related_turn_ids, (2,))
        self.assertFalse(decision.standalone)

    def test_rewrite_of_a_line_relates_the_last_turn(self) -> None:
        """Pass a writing check to its line-rewrite follow-up."""

        # Cued to writing_check whatever the router says, with no word
        # pointing back: the tool still needs the check's answer.
        decision, _ = self._route(
            "suggest a better phrasing for line 75", "[]"
        )
        self.assertEqual(decision.intent, "writing_check")
        self.assertEqual(decision.related_turn_ids, (2,))
        decision, _ = self._route(
            "check the grammar of draft.tex", "[]", "writing_check"
        )
        self.assertEqual(decision.related_turn_ids, ())

    def test_reuse_without_meaningful_turn_has_no_related_id(self) -> None:
        """Never reuse a small-talk-only conversation as evidence."""

        self.turns = self.turns[:1]
        decision, _ = self._route(
            "Explain the earlier answer", "[]", "conversation_followup"
        )
        self.assertEqual(decision.related_turn_ids, ())

    def test_related_turn_with_unknown_intent_remains_eligible(self) -> None:
        """Do not exclude older turns with unknown stored intent IDs."""

        self.turns[1].parameters = {"intent": "old_intent"}
        decision, _ = self._route("explain NOVA", "[2]")
        self.assertEqual(decision.related_turn_ids, (2,))

    def test_refers_back_cues(self) -> None:
        """Recognize pronouns, references, ellipses, and short questions."""

        for question in (
            "how do I install it?",
            "explain the second point",
            "what do you think so far?",
            "and for MATLAB?",
            "Compare the methods you mentioned",
            "can you compare the two methods we discussed?",
            "why?",
        ):
            with self.subTest(question=question):
                self.assertTrue(answering.refers_back(question))

    def test_questions_without_context_cues_do_not_refer_back(self) -> None:
        """Do not classify independent, named questions as follow-ups."""

        for question in (
            "what is RFE",
            "why NOV A not NOVA?",
            "can you explain recursive feature elimination",
        ):
            with self.subTest(question=question):
                self.assertFalse(answering.refers_back(question))


class TestSearchText(unittest.TestCase):
    """Test user-authored retrieval queries for contextual follow-ups."""

    def setUp(self) -> None:
        """Prepare non-model previous turns for search construction."""

        self.turns = [
            _turn("  Topic alpha  ", "An answer about alpha."),
            _turn("Topic   beta", "An answer about beta."),
            _turn("Topic gamma", "An answer about gamma."),
        ]

    def test_unrelated_or_standalone_query_is_unchanged(self) -> None:
        """Return the original query when no expansion is requested."""

        query = "  How does beta work?  "
        decisions = (
            answering.RouteDecision("x", True, related_turn_ids=(2,)),
            answering.RouteDecision("x", False, related_turn_ids=()),
        )
        for decision in decisions:
            with self.subTest(decision=decision):
                self.assertEqual(
                    answering.search_text(query, self.turns, decision),
                    query,
                )

    def test_expands_with_multiple_questions_not_answers(self) -> None:
        """Retain only selected user questions in their supplied order."""

        decision = answering.RouteDecision(
            "x", False, related_turn_ids=(1, 3), refers_back=True
        )
        self.assertEqual(
            answering.search_text("  And why?  ", self.turns, decision),
            "And why? Topic alpha Topic gamma",
        )

    def test_drops_out_of_range_numbers_and_blank_questions(self) -> None:
        """Avoid selecting missing turns or adding empty query segments."""

        self.turns[0].question = "  "
        decision = answering.RouteDecision(
            "x", False, related_turn_ids=(-1, 1, 4, 2), refers_back=True
        )
        self.assertEqual(
            answering.search_text("Why?", self.turns, decision),
            "Why? Topic beta",
        )


class TestHistory(unittest.TestCase):
    """Test history policies, citation handling, and compact summaries."""

    def test_selection_policies(self) -> None:
        """Combine recent and related turns according to intent policy."""

        related = answering.RouteDecision("x", False, (2, 9))
        standalone = answering.RouteDecision("x", True)
        self.assertEqual(
            answering.select_history(
                10, HISTORY_POLICY_RELEVANT, 2, related
            ),
            [2, 9, 10],
        )
        self.assertEqual(
            answering.select_history(
                10, HISTORY_POLICY_RELEVANT, 2, standalone
            ),
            [10],
        )
        self.assertEqual(
            answering.select_history(
                10, HISTORY_POLICY_RECENT, 2, standalone
            ),
            [9, 10],
        )
        self.assertEqual(
            answering.select_history(
                10, HISTORY_POLICY_NONE, 2, related
            ),
            [],
        )
        self.assertEqual(
            answering.select_history(
                0, HISTORY_POLICY_RELEVANT, 2, related
            ),
            [],
        )

    def test_recent_history_respects_requested_window(self) -> None:
        """Keep a chronological window, capped by conversation length."""

        decision = answering.RouteDecision("x", False)
        self.assertEqual(
            answering.select_history(3, HISTORY_POLICY_RECENT, 2, decision),
            [2, 3],
        )
        self.assertEqual(
            answering.select_history(3, HISTORY_POLICY_RECENT, 6, decision),
            [1, 2, 3],
        )

    def test_relevant_history_is_sorted_and_deduplicated(self) -> None:
        """Merge older related turns with the recent history in order."""

        decision = answering.RouteDecision(
            "x", False, related_turn_ids=(7, 2, 9, 2)
        )
        self.assertEqual(
            answering.select_history(10, HISTORY_POLICY_RELEVANT, 2, decision),
            [2, 7, 9, 10],
        )

    def test_history_has_no_evidence_and_neutral_citations(self) -> None:
        """Include questions and cleaned answers without source evidence."""

        turns = [
            _turn("What is fit?", "<think>hm</think>It trains [1]."),
        ]
        self.assertEqual(
            answering.history_messages(turns, [1]),
            [
                {"role": USER_ROLE, "content": "What is fit?"},
                {"role": ASSISTANT_ROLE, "content": "It trains [source]."},
            ],
        )

    def test_history_preserves_selected_turn_order(self) -> None:
        """Emit only the requested turns as user/assistant pairs."""

        turns = [_turn("Q1", "A1"), _turn("Q2", "A2"), _turn("Q3", "A3")]
        self.assertEqual(
            answering.history_messages(turns, [1, 3]),
            [
                {"role": USER_ROLE, "content": "Q1"},
                {"role": ASSISTANT_ROLE, "content": "A1"},
                {"role": USER_ROLE, "content": "Q3"},
                {"role": ASSISTANT_ROLE, "content": "A3"},
            ],
        )
        self.assertEqual(answering.history_messages(turns, []), [])

    def test_history_neutralizes_multiple_citation_formats(self) -> None:
        """Replace numbered groups without changing unrelated brackets."""

        turns = [
            _turn("Q", "Result [1, 2] and [3] with [source] and [abc].")
        ]
        messages = answering.history_messages(turns, [1])
        self.assertEqual(
            messages[-1]["content"],
            "Result [source] and [source] with [source] and [abc].",
        )

    def test_representation_lists_cited_sources_and_first_sentence(
        self,
    ) -> None:
        """List cited evidence and summarize the first answer sentence."""

        turn = _turn("Explain fit", "Fit trains the model [2]. More.", (1, 2))
        representation = answering.turn_representation(turn, 7)
        self.assertEqual(representation["turn_id"], 7)
        self.assertEqual(representation["question"], "Explain fit")
        self.assertEqual(representation["sources"], ["file2.py:fit"])
        self.assertEqual(representation["summary"], "Fit trains the model.")

    def test_representation_uses_a_given_summary(self) -> None:
        """Replace the first sentence with a model-written summary."""

        turn = _turn("Explain fit", "Fit trains [1]. More.")
        representation = answering.turn_representation(
            turn, 1, summary="S" * 250
        )
        self.assertEqual(representation["summary"], "S" * 200)

    def test_representation_handles_foreign_platform_paths(self) -> None:
        """Read POSIX and Windows evidence labels on every host platform."""

        for raw in (
            "src/module.py",
            r"src\module.py",
            r"C:\repo\src\module.py",
            r"\\server\share\src\module.py",
        ):
            with self.subTest(path=raw):
                turn = _turn("Q", "Answer [1].", (1,))
                turn.evidence = (
                    Evidence(1, Path(raw), 1, 2, "fit", "text"),
                )
                representation = answering.turn_representation(turn, 1)
                self.assertEqual(
                    representation["sources"], ["module.py:fit"]
                )

    def test_representation_without_citations_lists_all_sources(self) -> None:
        """List all distinct evidence labels if no citation was used."""

        turn = _turn("Q", "An uncited answer.", (1, 2, 2, 3))
        representation = answering.turn_representation(turn, 1)
        self.assertEqual(
            representation["sources"],
            ["file1.py:fit", "file2.py:fit", "file3.py:fit"],
        )

    def test_representation_limits_question_summary_and_sources(self) -> None:
        """Bound compact representations without altering the stored turn."""

        question = "Q" * 250
        answer = "A" * 250 + ". An additional sentence."
        turn = _turn(question, answer, tuple(range(1, 10)))
        representation = answering.turn_representation(turn, 2)
        self.assertEqual(len(representation["question"]), 200)
        self.assertEqual(len(representation["summary"]), 200)
        self.assertEqual(len(representation["sources"]), 5)
        self.assertEqual(turn.question, question)
        self.assertEqual(turn.answer, answer)

    def test_representation_ignores_citations_inside_thinking(self) -> None:
        """Only cited evidence in the visible answer selects sources."""

        turn = _turn(
            "Explain fit", "<think>Inspect [1]</think>Result [2].", (1, 2)
        )
        representation = answering.turn_representation(turn, 4)
        self.assertEqual(representation["sources"], ["file2.py:fit"])
        self.assertEqual(representation["summary"], "Result.")

    def test_representation_strips_thinking_and_collapses_spaces(self) -> None:
        """Exclude thinking text and normalize whitespace in summaries."""

        turn = _turn(
            "  Explain   NOVA\n briefly  ",
            "<think>reason</think> First   sentence. Second sentence.",
        )
        representation = answering.turn_representation(turn, 3)
        self.assertEqual(representation["question"], "Explain NOVA briefly")
        self.assertEqual(representation["summary"], "First sentence.")


if __name__ == "__main__":
    unittest.main()


class TestAnswerSummary(unittest.TestCase):
    """Test the router model's one-sentence answer summary."""

    def test_long_answer_is_summarized_without_citations(self) -> None:
        """Send the visible answer only and collapse the reply."""

        chat = _FakeChat(response="  Fit trains\n the model.  ")
        summary = answering.summarize_answer(
            chat, "Explain fit",
            "<think>Inspect [1]</think>Status line [1]. Fit trains it [2].",
        )
        self.assertEqual(summary, "Fit trains the model.")
        prompt = chat.observations[0]["message"]
        self.assertIn("Status line. Fit trains it.", prompt)
        self.assertNotIn("Inspect", prompt)
        self.assertEqual(
            chat.observations[0]["max_new_tokens"],
            answering._SUMMARY_MAX_TOKENS,
        )
        self.assertEqual(chat.messages[0]["content"], "Original instructions")

    def test_one_sentence_answer_needs_no_model(self) -> None:
        """Keep the first sentence when it is the whole answer."""

        chat = _FakeChat()
        self.assertIsNone(
            answering.summarize_answer(chat, "Q", "Only one sentence [1].")
        )
        self.assertEqual(chat.observations, [])

    def test_failed_or_empty_summaries_are_none(self) -> None:
        """A failed call never stops saving the turn."""

        for chat in (
            _FakeChat(reply_error=RuntimeError("out of memory")),
            _FakeChat(response="<think>unfinished"),
            _FakeChat(response="   "),
        ):
            with self.subTest(response=chat.response):
                self.assertIsNone(
                    answering.summarize_answer(chat, "Q", "One. Two.")
                )
