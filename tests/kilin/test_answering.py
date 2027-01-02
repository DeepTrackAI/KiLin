"""Unit tests for routing, side replies, and conversation history.

Tests use packaged project types and deterministic fake model sessions. They
exercise observable routing contracts and malformed-input recovery without
loading models or accessing the network.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
import json
from pathlib import Path
import re
import unittest
from unittest.mock import Mock, patch

from kilin import answering
from kilin._model_completion import IncompleteModelResponse
from kilin.chat import ASSISTANT_ROLE, SYSTEM_ROLE, USER_ROLE
from kilin.project_type import (
    HISTORY_POLICY_NONE,
    HISTORY_POLICY_RECENT,
    HISTORY_POLICY_RELEVANT,
    project_type,
)
from kilin.rag import Evidence
from kilin.statements import STATEMENT
from tests.kilin._answering_support import _turn, _FakeChat
from tests.kilin._llm_fakes import (
    blocked_tokens as _blocked, fake_cjk_chat as _session, mock_generation,
)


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
            "JUDGE_MAX_TOKENS": answering._JUDGE_MAX_TOKENS,
            "STATEMENT_MAX_CHARACTERS": answering._STATEMENT_MAX_CHARACTERS,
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
                "JUDGE_MAX_TOKENS",
                "STATEMENT_MAX_CHARACTERS",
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


class TestSideReply(unittest.TestCase):
    """Ask a model something besides the chat, and leave the chat alone."""

    def test_request_stands_alone(self) -> None:
        """Send only the instruction and the question, greedy by default."""

        chat = _FakeChat()
        result = answering.side_reply(
            chat, "  Side instructions\n", "\n Classify this  ",
            max_new_tokens=23,
        )
        self.assertEqual(result, "Final reply.")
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
                    "sampling": None,
                }
            ],
        )

    def test_settings_of_the_chat_and_their_override(self) -> None:
        """Take over thinking and temperature for a tool, if it asks."""

        for configured in (True, False):
            for override in (None, True, False):
                with self.subTest(configured=configured, override=override):
                    chat = _FakeChat(response="Final text")
                    chat.thinking = configured
                    reply = answering.side_reply(
                        chat, "s", "p", max_new_tokens=120,
                        inherit_settings=True, thinking=override,
                    )
                    observed = chat.observations[0]
                    self.assertIs(
                        observed["thinking"],
                        configured if override is None else override)
                    self.assertEqual(observed["temperature"], 0.6)
                    self.assertTrue(observed["inherit_sampling"])
                    self.assertIs(chat.thinking, configured)
                    self.assertEqual(reply, "Final text")

    def test_limit_of_a_reply(self) -> None:
        """Use the limit of the tool only without thinking.

        It is never above the limit of the user, and thinking counts towards
        the latter.

        """

        for own, limit, thinking, expected in (
            (4096, None, True, 4096), (4096, None, False, 4096),
            (4096, 2048, True, 4096), (4096, 2048, False, 2048),
            (64, 250, False, 64), (None, 2048, False, 2048),
            (None, 2048, True, None), (None, None, False, None),
        ):
            for override in (None, not thinking):
                with self.subTest(own=own, limit=limit, thinking=thinking,
                                  override=override):
                    chat = _FakeChat()
                    chat.max_new_tokens = own
                    chat.thinking = thinking if override is None else override
                    answering.side_reply(
                        chat, "s", "p", max_new_tokens=limit,
                        inherit_settings=True,
                        thinking=None if override is None else thinking)
                    self.assertEqual(
                        chat.observations[0]["max_new_tokens"], expected)
        # The router has short answers, whatever the user has chosen.
        for own, limit, expected in ((4096, 64, 64), (16, 64, 64),
                                     (4096, None, 4096)):
            with self.subTest(own=own, limit=limit):
                chat = _FakeChat()
                chat.max_new_tokens = own
                answering.side_reply(chat, "s", "p", max_new_tokens=limit)
                self.assertEqual(
                    chat.observations[0]["max_new_tokens"], expected)

    def test_invalid_requests_reach_no_model(self) -> None:
        """Refuse empty texts and wrong options before the model is asked."""

        chat = _FakeChat()
        for message, options in (
            ("nonempty", {"system": " \n"}), ("nonempty", {"system": None}),
            ("nonempty", {"prompt": " \n"}), ("nonempty", {"prompt": None}),
            *(("positive integer", {"max_new_tokens": value})
              for value in (0, -1, True, 1.5, "8")),
            *(("requires a boolean", {"inherit_settings": True,
                                      "thinking": value})
              for value in ("off", 0, 1)),
            *(("inherit_settings=True", {"thinking": value})
              for value in (True, False)),
        ):
            with self.subTest(options=options):
                with self.assertRaisesRegex(ValueError, message):
                    answering.side_reply(chat, **{
                        "system": "s", "prompt": "p", "max_new_tokens": 1,
                        **options})
        self.assertEqual(chat.observations, [])

    def test_thinking_is_returned_only_on_request(self) -> None:
        """Stream everything, but keep thinking from a tool that parses."""

        for preserve, expected in (
            (False, "Final reply."),
            (True, "<think>draft</think>Final reply."),
        ):
            with self.subTest(preserve=preserve):
                chat, streamed = _FakeChat(), []
                chat.last_finish_reason = "stop"
                self.assertEqual(answering.side_reply(
                    chat, "Tool", "Summarize", max_new_tokens=120,
                    token_callback=streamed.append, inherit_settings=True,
                    preserve_thinking=preserve, require_complete=True,
                ), expected)
                self.assertEqual(streamed, [chat.response])

    def test_chat_stays_as_it_is(self) -> None:
        """Change nothing for a reply, nor for any failure."""

        def stop(_text: str) -> None:
            """Fail like a page that is gone."""
            raise RuntimeError("callback failed")

        for name, options, callback, error in (
            ("reply", {}, None, None),
            ("unfinished", {"response": "<think>draft"}, None,
             IncompleteModelResponse),
            ("failed model", {"reply_error": RuntimeError("model failed")},
             None, RuntimeError),
            ("failed callback", {}, stop, RuntimeError),
        ):
            for given in ({}, {"inherit_settings": True},
                          {"inherit_settings": True, "thinking": False}):
                with self.subTest(name=name, given=given):
                    chat = _FakeChat(**options)
                    chat.restore_history = Mock(side_effect=AssertionError)
                    chat.configure_generation = Mock(
                        side_effect=AssertionError)
                    messages = chat.messages
                    before = [dict(message) for message in messages]
                    with (self.assertRaises(error) if error is not None
                          else nullcontext()):
                        answering.side_reply(
                            chat, "s", "p", max_new_tokens=8,
                            token_callback=callback, require_complete=True,
                            **given)
                    self.assertIs(chat.messages, messages)
                    self.assertEqual(messages, before)
                    self.assertTrue(chat.thinking)
                    self.assertEqual(chat.temperature, 0.6)
                    self.assertEqual(len(chat.observations), 1)

    def test_side_requests_default_to_no_user_authorization(self):
        session = _session(max_new_tokens=32)
        before = list(session.messages)
        with mock_generation(session) as generate:
            answering.side_reply(
                session, "Use Japanese.", "Source: \u4f60\u597d",
                max_new_tokens=8,
            )
            self.assertEqual(_blocked(generate), (0,))
            answering.side_reply(
                session, "Generated", "Source: \u4f60\u597d",
                max_new_tokens=8, language_context=("Use Chinese.",),
            )
            self.assertEqual(_blocked(generate), ())
        self.assertEqual(session.messages, before)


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
                "Help me improve my draft: The beads was slow.", "writing",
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

    def test_reviewing_examples_reach_the_editing_of_comments(self) -> None:
        """Do what the example of an empty project says, not the help page.

        The router often takes a request to edit a comment for a question
        about KíLín, so the words of the example have to decide.
        """

        config = project_type("reviewing")
        reply = json.dumps({"intent": "assistant_help", "standalone": True})
        for question in config.suggestions[2:]:
            with self.subTest(question=question):
                with patch.object(answering, "side_reply",
                                  return_value=reply):
                    decision = answering.route_question(
                        object(), config, [], question
                    )
                self.assertEqual(decision.intent, "review_writing")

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


class TestSecondOpinion(unittest.TestCase):
    """Ask another model before a tool reports instead of answering."""

    def _decide(
        self, intent: str, question: str, reply: str | Exception,
        turns: tuple = (), kind: str = "literature", **options,
    ) -> tuple[answering.RouteDecision, _FakeChat]:
        """Route a question whose tool the router model has chosen.

        Parameters
        ----------
        intent: str
            Choice of the router model.
        question: str
            Message of the user.
        reply: str | Exception
            What the other model says, or how its call fails.
        turns: tuple, optional
            Earlier turns. Defaults to none.
        kind: str, optional
            Project type. Defaults to ``"literature"``.
        **options
            Further options of ``route_question``.

        Returns
        -------
        tuple[RouteDecision, _FakeChat]
            The decision, and the other model with what it was asked.

        """

        router = _FakeChat(response=json.dumps(
            {"intent": intent, "standalone": not turns,
             "related_turns": [len(turns)] if turns else []}))
        judge = (_FakeChat(reply_error=reply) if isinstance(reply, Exception)
                 else _FakeChat(response=reply))
        decision = answering.route_question(
            router, project_type(kind), list(turns), question, judge=judge,
            **options)
        self.assertEqual(len(router.observations), 1)
        return decision, judge

    def test_answer_takes_the_place_of_a_report(self) -> None:
        """Answer in the ordinary way what no list can answer."""

        for kind, intent, question in (
            ("literature", "project_inventory",
             "When were the tulips planted?"),
            ("literature", "mention_listing",
             "Which bulbs did not flower, and why?"),
            ("literature", "topic_listing", "What is the diary about?"),
            ("literature", "mention_classification",
             "Which of the gardens are open in winter?"),
            ("literature", "suggest_reference",
             "Suggest a name for the new rose."),
            ("code", "mention_listing", "Which of these are deprecated?"),
            ("reviewing", "passage_finding", "Was the trial blinded?"),
        ):
            with self.subTest(kind=kind, intent=intent):
                decision, judge = self._decide(
                    intent, question, "2", kind=kind)
                default = project_type(kind).default_intent
                self.assertEqual(decision.intent, default)
                self.assertEqual(
                    decision.fallback,
                    f"intent {intent} replaced by {default}: an ordinary "
                    "answer fits the message better")
                self.assertEqual(len(judge.observations), 1)

    def test_report_stays_unless_the_reply_is_clear(self) -> None:
        """Keep the choice of the router model in every other case."""

        question = "Where does the diary mention frost?"
        for reply in ("1", "Reply 1.", "1. The first way", "Neither", "",
                      "12", "<think>2", OSError("offline")):
            with self.subTest(reply=reply):
                decision, judge = self._decide(
                    "mention_listing", question, reply)
                self.assertEqual(decision.intent, "mention_listing")
                self.assertIsNone(decision.fallback)
                self.assertEqual(len(judge.observations), 1)
        for reply in ("2", "Reply 2.", " 2\n", "Way 2 fits, not 1."):
            with self.subTest(reply=reply):
                self.assertEqual(
                    self._decide("mention_listing", question,
                                 reply)[0].intent, "question_answering")

    def test_model_reads_both_ways_and_the_message(self) -> None:
        """Ask with the words of the project type, briefly and greedily."""

        turns = (_turn("Which roses are old?", "Three of them [1]."),)
        _, judge = self._decide(
            "mention_listing", "And the lilies?", "1", turns)
        config = project_type("literature")
        asked = judge.observations[0]
        self.assertEqual(asked["message"], (
            "Two ways to reply:\n"
            f"1: {config.intents['mention_listing'].description}\n"
            f"2: {config.intents['question_answering'].description}\n\n"
            'Message of the user: "And the lilies?"\n\n'
            "Which way fits the message? Reply 1 or 2."))
        self.assertNotIn("roses", str(asked))
        self.assertIn("You only judge what the user wants",
                      asked["history"][0]["content"])
        self.assertEqual(
            (asked["max_new_tokens"], asked["thinking"],
             asked["temperature"]),
            (answering._JUDGE_MAX_TOKENS, False, 0.0))

    def test_history_of_the_router_stays(self) -> None:
        """Keep the related turns, also of a tool that shows a source."""

        turns = (_turn("How was the frost measured?", "With a sensor [1]."),)
        decision, _ = self._decide(
            "source_context", "Show me how the sensor was tested.", "2",
            turns)
        self.assertEqual(decision.intent, "question_answering")
        self.assertEqual(decision.related_turn_ids, (1,))
        self.assertFalse(decision.standalone)

    def test_no_second_opinion_is_needed(self) -> None:
        """Ask nobody about answers, other tools and clear requests."""

        for intent, question in (
            ("question_answering", "Why did the lilies fail?"),
            ("fact_finding", "How deep were the bulbs planted?"),
            # A cue of the project type names the passages.
            ("topic_listing", "List passages about frost."),
            ("question_answering", "List passages about frost."),
        ):
            with self.subTest(question=question, intent=intent):
                _, judge = self._decide(intent, question, "2")
                self.assertEqual(judge.observations, [])
        # The user has chosen "Try another way".
        asked = _turn("What is in the shed?", "Two rakes [1].")
        asked.parameters.update(intent="question_answering", standalone=True,
                                related_turn_ids=[])
        decision, judge = self._decide(
            "mention_listing", "What is in the shed?", "2", (asked,),
            choose=lambda question, options: 1)
        self.assertTrue(decision.another_way)
        self.assertEqual(decision.intent, "mention_listing")
        self.assertEqual(judge.observations, [])

    def test_choice_stands_without_another_model(self) -> None:
        router = _FakeChat(
            response='{"intent": "mention_listing", "standalone": true}')
        self.assertEqual(answering.route_question(
            router, project_type("literature"), [],
            "Which bulbs did not flower, and why?",
        ).intent, "mention_listing")

    def test_ordinary_way_must_be_allowed(self) -> None:
        """Do not judge against a default that the wording rules out."""

        config = project_type("literature")
        default = replace(config.intents["question_answering"],
                          requires=(re.compile("why", re.I),))
        config = replace(config, intents={
            **config.intents, "question_answering": default})
        router = _FakeChat(
            response='{"intent": "mention_listing", "standalone": true}')
        for question, asked in (("When did the frost come?", 0),
                                ("Why did the frost come?", 1)):
            with self.subTest(question=question):
                judge = _FakeChat(response="2")
                decision = answering.route_question(
                    router, config, [], question, judge=judge)
                self.assertEqual(len(judge.observations), asked)
                self.assertEqual(decision.intent, (
                    "question_answering" if asked else "mention_listing"))


class TestSmallTalk(unittest.TestCase):
    """Ask the larger model before a message is answered as small talk."""

    def _decide(
        self, message: str, kind: str | Exception, *others: str,
        project: object = "literature", turns: tuple = (), **options,
    ) -> tuple[answering.RouteDecision, list[str], list[str]]:
        """Route a message that the router takes for small talk at first.

        Parameters
        ----------
        message: str
            Message of the user.
        kind: str | Exception
            What the larger model says about the message, or how its calls
            fail.
        *others: str
            What the router chooses when it is asked again.
        project: str | ProjectType, optional
            Project type. Defaults to ``"literature"``.
        turns: tuple, optional
            Earlier turns. Defaults to none.
        **options
            Further options of ``route_question``.

        Returns
        -------
        tuple[RouteDecision, list[str], list[str]]
            The decision, what the router was asked, and what the larger
            model was asked.

        """

        choices = iter(("small_talk", *others))
        asked: dict[str, list[str]] = {"router": [], "judge": []}

        def reply(chat, system, prompt, **_):
            asked[chat].append(prompt)
            if chat == "router":
                return json.dumps({"intent": next(choices)})
            if isinstance(kind, Exception):
                raise kind
            return kind

        config = project_type(project) if isinstance(
            project, str) else project
        with patch.object(answering, "side_reply", reply):
            decision = answering.route_question(
                "router", config, list(turns), message,
                **{"judge": "judge", "statement": STATEMENT, **options})
        return decision, asked["router"], asked["judge"]

    def test_it_stays_if_the_larger_model_agrees(self) -> None:
        for kind in ("literature", "code", "grounded_brainstorming",
                     "creative_brainstorming"):
            for message in ("You are very kind today!", "Did you sleep?"):
                with self.subTest(kind=kind, message=message):
                    decision, router, judge = self._decide(
                        message, "4", project=kind)
                    self.assertEqual(decision.intent, "small_talk")
                    self.assertIsNone(decision.fallback)
                    self.assertEqual((len(router), len(judge)), (1, 1))

    def test_router_chooses_again_for_everything_else(self) -> None:
        """Ask it once more, without the intent for small talk."""
        for kind, other in (("literature", "fact_finding"),
                            ("code", "code_explanation"),
                            ("grounded_brainstorming", "grounded_ideation"),
                            ("creative_brainstorming", "open_ideation")):
            for reply in ("1", "2", "3", "2: the user asks something"):
                with self.subTest(kind=kind, reply=reply):
                    decision, router, judge = self._decide(
                        "How cold is the tower?", reply, other, project=kind)
                    self.assertEqual(decision.intent, other)
                    self.assertEqual(
                        decision.fallback,
                        f"intent small_talk replaced by {other}: the "
                        "message is no small talk")
                    self.assertIn("- small_talk: ", router[0])
                    self.assertNotIn("- small_talk: ", router[1])
                    self.assertEqual((len(router), len(judge)), (2, 1))

    def test_choice_stands_if_in_doubt(self) -> None:
        for reply in ("", "Yes", "12", OSError("offline")):
            with self.subTest(reply=reply):
                decision, router, _ = self._decide("How cold is it?", reply)
                self.assertEqual(decision.intent, "small_talk")
                self.assertEqual(len(router), 1)
        decision, router, judge = self._decide(
            "How cold is it?", "2", judge=None)
        self.assertEqual(decision.intent, "small_talk")
        self.assertEqual((len(router), judge), (1, []))

    def test_model_is_asked_once_about_a_message(self) -> None:
        """The reply also tells whether the message is a statement."""
        for message, reply, intent in (
                ("Ring the bells.", "2", "fact_finding"),
                ("Ring the bells.", "1", "statement"),
                ("What a day!", "4", "small_talk")):
            with self.subTest(message=message, reply=reply):
                decision, _, judge = self._decide(
                    message, reply, "fact_finding")
                self.assertEqual(decision.intent, intent)
                self.assertEqual(len(judge), 1)
                self.assertIn(f'Message of the user: "{message}"', judge[0])

    def test_clear_words_are_not_judged(self) -> None:
        for message in ("Thanks!", "How are you today?"):
            with self.subTest(message=message):
                decision, router, judge = self._decide(message, "2")
                self.assertEqual(decision.intent, "small_talk")
                self.assertEqual((router, judge), ([], []))
        # The wording names another intent.
        decision, router, judge = self._decide(
            "List passages about the bells?", "2")
        self.assertEqual(decision.intent, "topic_listing")
        self.assertEqual((len(router), judge), (1, []))

    def test_second_choice_gets_its_second_opinion(self) -> None:
        """A report in the place of small talk is judged like any other."""
        decision, _, judge = self._decide(
            "How many bells are there?", "2", "mention_listing")
        self.assertEqual(decision.intent, "question_answering")
        self.assertIn("What is this message?", judge[0])
        self.assertIn("Which way fits the message?", judge[1])
        self.assertEqual(len(judge), 2)

    def test_settings_and_not_the_name_tell_what_small_talk_is(self) -> None:
        config = project_type("literature")
        small = config.intents["small_talk"]
        for changes, asked in (
                ({}, 1), ({"history_policy": "recent"}, 0),
                ({"retrieval_mode": "search"}, 0)):
            with self.subTest(changes=changes):
                changed = replace(config, intents={
                    **config.intents, "small_talk": replace(small, **changes)})
                decision, _, judge = self._decide(
                    "How cold is the tower?", "2", "fact_finding",
                    project=changed)
                self.assertEqual(len(judge), asked)
                self.assertEqual(
                    decision.intent, "fact_finding" if asked else "small_talk")
        # Nothing else can answer.
        for intents in ({"small_talk": small},
                        {"small_talk": small, "project_inventory":
                         config.intents["project_inventory"]}):
            with self.subTest(intents=list(intents)):
                decision, _, judge = self._decide(
                    "How cold is the tower?", "2",
                    project=replace(config, default_intent=list(intents)[-1],
                                    intents=intents))
                self.assertEqual((decision.intent, judge), ("small_talk", []))

    def test_another_way_is_judged_too(self) -> None:
        question = "How cold is the tower?"
        asked = _turn(question, "The papers do not tell.")
        asked.parameters.update(intent="question_answering", standalone=True,
                                related_turn_ids=[])
        for reply, intent in (("2", "fact_finding"), ("4", "small_talk")):
            with self.subTest(reply=reply):
                decision, router, judge = self._decide(
                    question, reply, "fact_finding", turns=(asked,),
                    choose=lambda question, options: 1)
                self.assertTrue(decision.another_way)
                self.assertEqual(decision.intent, intent)
                self.assertEqual(len(judge), 1)
                for prompt in router:
                    self.assertNotIn("- question_answering: ", prompt)


class TestStatements(unittest.TestCase):
    """Tell what only informs KíLín from what asks for something."""

    def _decide(
        self, message: str, reply: str | Exception = "1",
        turns: tuple = (), kind: str = "literature", **options,
    ) -> tuple[answering.RouteDecision, _FakeChat, _FakeChat]:
        """Route a message that may be a statement.

        Parameters
        ----------
        message: str
            Message of the user.
        reply: str | Exception, optional
            What the judging model says, or how its call fails. Defaults to
            ``"1"``, for a statement.
        turns: tuple, optional
            Earlier turns. Defaults to none.
        kind: str, optional
            Project type. Defaults to ``"literature"``.
        **options
            Further options of ``route_question``.

        Returns
        -------
        tuple[RouteDecision, _FakeChat, _FakeChat]
            The decision, the router model and the judging one.

        """

        config = project_type(kind)
        router = _FakeChat(response=json.dumps(
            {"intent": config.default_intent, "standalone": True}))
        judge = (_FakeChat(reply_error=reply) if isinstance(reply, Exception)
                 else _FakeChat(response=reply))
        decision = answering.route_question(
            router, config, list(turns), message,
            **{"judge": judge, "statement": STATEMENT, **options})
        return decision, router, judge

    def test_statement_needs_no_router(self) -> None:
        for kind in ("literature", "code", "writing", "reviewing",
                     "grounded_brainstorming"):
            for reply in ("1", "1.", "Reply 1", "1: the user tells a fact"):
                with self.subTest(kind=kind, reply=reply):
                    decision, router, judge = self._decide(
                        "We take the night train.", reply, kind=kind)
                    self.assertEqual(decision, answering.RouteDecision(
                        "statement", True))
                    self.assertEqual(router.observations, [])
                    self.assertEqual(len(judge.observations), 1)

    def test_router_decides_about_everything_else(self) -> None:
        for reply in ("2", "3", "4", "2, not 1", "", "Yes", "12",
                      OSError("offline")):
            with self.subTest(reply=reply):
                decision, router, _ = self._decide(
                    "The trains to the north.", reply)
                self.assertEqual(decision.intent, "question_answering")
                self.assertEqual(len(router.observations), 1)

    def test_model_reads_the_kind_of_project_and_the_message(self) -> None:
        turns = (_turn("Which trains are late?", "The night train [1]."),)
        _, _, judge = self._decide("We take the bus then.", turns=turns)
        asked = judge.observations[0]
        self.assertEqual(asked["message"], (
            "The user works in this kind of project: "
            f"{project_type('literature').description}\n\n"
            'Message of the user: "We take the bus then."\n\n'
            "What is this message?\n"
            "1: the user tells a fact, a decision or a change of plan\n"
            "2: the user asks or wants something\n"
            "3: a piece of text that the user wants to have edited or "
            "checked\n"
            "4: a greeting, thanks or small talk\n\n"
            "Reply with one number."))
        self.assertNotIn("night train", str(asked))
        self.assertEqual(
            (asked["max_new_tokens"], asked["thinking"],
             asked["temperature"]),
            (answering._JUDGE_MAX_TOKENS, False, 0.0))

    def test_wording_and_length_come_first(self) -> None:
        """Ask no model about what cannot be a statement or is clear."""

        longest = answering._STATEMENT_MAX_CHARACTERS
        for message, kind, asked in (
            ("Is the night train late?", "literature", False),
            ("We take the bus. Is it late?", "literature", False),
            ("\u591c\u884c\u5217\u8f66\u665a\u70b9\u4e86\u5417\uff1f",
             "literature", False),
            ("\u0647\u0644 \u062a\u0623\u062e\u0631\u061f", "literature",
             False),
            ("Thanks a lot!", "literature", False),
            ("List passages about the trains.", "literature", False),
            # It says nothing that could be noted.
            ("Yes, please.", "literature", False),
            ("Exactly.", "literature", False),
            ("Yes, we take the night train.", "literature", True),
            ("a" * longest, "literature", True),
            ("a" * (longest + 1), "literature", False),
            ("The night train is late.", "literature", True),
            # The answer would use no document, and takes up what is told.
            ("The night train is late.", "creative_brainstorming", False),
            # Without a shortcut of the project type, a model decides.
            ("Thanks a lot!", "writing", True),
        ):
            with self.subTest(message=message[:40], kind=kind):
                decision, _, judge = self._decide(message, kind=kind)
                self.assertEqual(len(judge.observations), int(asked))
                self.assertEqual(decision.intent == "statement", asked)

    def test_default_intent_that_uses_documents(self) -> None:
        """Ask also if it reads a whole one, or leaves it to a tool."""

        project = project_type("literature")
        for name, mode, asked in (
            ("question_answering", "document", True),
            ("question_answering", "none", False),
            ("fact_finding", "none", True),
        ):
            with self.subTest(name=name, mode=mode):
                changed = replace(project, default_intent=name, intents={
                    **project.intents, name: replace(
                        project.intents[name], retrieval_mode=mode)})
                self.assertIs(answering.takes_notes(changed), asked)
                self.assertIs(answering._may_be_statement(
                    changed, "We take the night train."), asked)

    def test_only_if_the_caller_and_a_model_allow_it(self) -> None:
        for options in ({"statement": None}, {"judge": None}):
            with self.subTest(options=options):
                decision, router, judge = self._decide(
                    "We take the night train.", **options)
                self.assertEqual(decision.intent, "question_answering")
                self.assertEqual(len(router.observations), 1)
                self.assertEqual(judge.observations, [])
        self.assertEqual(answering.route_question(
            _FakeChat(response='{"intent": "question_answering"}'),
            project_type("literature"), [], "We take the night train.",
            judge=_FakeChat(response="1"),
        ).intent, "question_answering")

    def test_it_belongs_to_the_last_turn_with_content(self) -> None:
        turns = (
            _turn("Which trains are late?", "The night train [1]."),
            _turn("And the buses?", "None [1]."),
            _turn("Thanks!", "You are welcome.", (), intent="small_talk"),
        )
        for message, back in (("We take the bus.", False),
                              ("Then we do not take it.", True)):
            with self.subTest(message=message):
                decision, _, _ = self._decide(message, turns=turns)
                self.assertEqual(
                    (decision.related_turn_ids, decision.standalone,
                     decision.refers_back), ((2,), False, back))
        decision, _, _ = self._decide(
            "We take the bus.", turns=turns,
            excluded_turn_ids=frozenset({2}))
        self.assertEqual(decision.related_turn_ids, (1,))

    def test_repeated_message_can_go_another_way(self) -> None:
        """A request that was taken for a statement can be sent again."""

        message = "Group the trains by country."
        noted = _turn(message, "Noted.", intent="statement")
        noted.parameters.update(standalone=True, related_turn_ids=[])
        for choice, intent, asked in (
                (0, "statement", 0), (1, "question_answering", 1)):
            with self.subTest(choice=choice):
                choose = Mock(return_value=choice)
                decision, router, judge = self._decide(
                    message, turns=(noted,), choose=choose)
                self.assertEqual(choose.call_args.args[1], (
                    "Same way again (Statement)", "Try another way"))
                self.assertEqual(decision.intent, intent)
                self.assertEqual(len(router.observations), asked)
                self.assertEqual(judge.observations, [])
        # A way that no longer exists is not offered.
        noted.parameters["intent"] = "no_longer_there"
        choose = Mock()
        self._decide(message, turns=(noted,), choose=choose)
        choose.assert_not_called()


class TestReplies(unittest.TestCase):
    """Take a short reply for one to the question that KíLín has asked."""

    ASKED = "By bus [1]. Shall I look for a train?"

    def _decide(
        self, message: str, answer: str = ASKED,
        intent: str | None = "question_answering", kind: str = "literature",
        **options,
    ) -> tuple[answering.RouteDecision, int]:
        """Route a message after one answer.

        Parameters
        ----------
        message: str
            Message of the user.
        answer: str, optional
            The last answer. Defaults to one that ends with a question.
        intent: str | None, optional
            Its intent. Defaults to ``"question_answering"``.
        kind: str, optional
            Project type. Defaults to ``"literature"``.
        **options
            Further options of ``route_question``.

        Returns
        -------
        tuple[RouteDecision, int]
            The decision, and how often the router model was asked.

        """

        config = project_type(kind)
        router = _FakeChat(response=json.dumps(
            {"intent": config.default_intent, "standalone": True}))
        decision = answering.route_question(
            router, config, [_turn("How do we get there?", answer,
                                   intent=intent)],
            message, **{"statement": STATEMENT, **options})
        return decision, len(router.observations)

    def test_reply_belongs_to_the_question(self) -> None:
        for message in (
            "OK", "ok.", "Yes", "Yes, please.", "Sure!", "Sounds good", "No",
            "No, thanks.", "Great, thanks!", "Not now.", "Yes, do that.",
            "Fine by me.", "Yes, that\u2019s right.",
        ):
            with self.subTest(message=message):
                self.assertEqual(self._decide(message), (
                    answering.RouteDecision(
                        "question_answering", False, (1,), refers_back=True),
                    0))

    def test_other_messages_go_their_way(self) -> None:
        for message, intent in (
            ("Thanks!", "small_talk"),
            ("I see.", "small_talk"),
            ("Bye", "small_talk"),
            ("Yes, but what does the plan say?", "question_answering"),
            ("OK, list the files.", "question_answering"),
            ("Right side or left side?", "question_answering"),
        ):
            with self.subTest(message=message):
                decision, asked = self._decide(message)
                self.assertEqual(decision.intent, intent)
                self.assertEqual(asked, int(intent != "small_talk"))

    def test_only_a_question_of_kilin_counts(self) -> None:
        for answer, intent, asks in (
            (self.ASKED, "question_answering", True),
            ("**Do you want a table?**", "question_answering", True),
            ("It costs 3 euros [1]. Is that too much? [2]",
             "question_answering", True),
            ("The bus is late [1].", "question_answering", False),
            ("Is it late? Yes, by ten minutes [1].", "question_answering",
             False),
            ("The survey asks:\n- How old are you?\n- Do you own a car?",
             "question_answering", False),
            ("1. Who pays?\n2. When?", "question_answering", False),
            ("Hello! How can I help you?", "small_talk", False),
            ("<think>Which one?", "question_answering", False),
            ("Noted: \u201cWe take the bus.\u201d", "statement", False),
        ):
            with self.subTest(answer=answer):
                decision, _ = self._decide("OK", answer, intent)
                self.assertEqual(decision.intent, "question_answering"
                                 if asks else "small_talk")
                self.assertEqual(decision.refers_back, asks)

    def test_reply_keeps_the_kind_of_answer(self) -> None:
        """Go on in the same way, but do not run a tool again."""

        for kind, before, after in (
            ("literature", "question_answering", "question_answering"),
            ("literature", "conversation_followup", "conversation_followup"),
            ("literature", "fact_finding", "question_answering"),
            ("literature", "no_longer_there", "question_answering"),
            ("literature", None, "question_answering"),
            ("literature", ["damaged"], "question_answering"),
            ("writing", "writing", "writing"),
            ("code", "debugging", "debugging"),
        ):
            with self.subTest(kind=kind, before=before):
                decision, asked = self._decide(
                    "Yes, please.", "Shall I go on?", before, kind)
                self.assertEqual((decision.intent, asked), (after, 0))

    def test_answer_that_is_not_used_asks_nothing(self) -> None:
        decision, _ = self._decide("OK", excluded_turn_ids=frozenset({1}))
        self.assertEqual(decision.intent, "small_talk")
        damaged = _turn("How do we get there?", self.ASKED)
        damaged.parameters = None
        for turns in ([], [damaged]):
            with self.subTest(turns=turns):
                self.assertEqual(answering.route_question(
                    _FakeChat(), project_type("literature"), turns, "OK",
                ).intent, "small_talk")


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
        for parameters in ({}, None):
            self.turns[1].parameters = parameters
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
        self.turns[2].question = "?!"
        for question in (
            "?!",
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
        # The router can be right all the same, but not about small talk.
        self.assertEqual(decision.router_turn_ids, (2,))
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
        self.assertEqual(decision.router_turn_ids, (2,))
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

    def test_intent_about_an_earlier_answer_takes_the_latest(self) -> None:
        """Take the last turn that is no small talk if none is named."""

        for question, intent in (
            ("Just in two sentences", "rephrase_previous"),
            ("Show that source", "source_context"),
        ):
            with self.subTest(intent=intent):
                decision, _ = self._route(question, "[]", intent)
                self.assertEqual(decision.intent, intent)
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
                {"role": ASSISTANT_ROLE, "content": "It trains."},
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
        """Remove historical groups without changing unrelated brackets."""

        turns = [
            _turn("Q", "Result [1, 2] and [3] with [source] and [abc].")
        ]
        messages = answering.history_messages(turns, [1])
        self.assertEqual(
            messages[-1]["content"],
            "Result and with and [abc].",
        )
        self.assertEqual(
            turns[0].answer,
            "Result [1, 2] and [3] with [source] and [abc].",
        )

    def test_history_does_not_remove_user_citation_references(self) -> None:
        """Keep the original question and the saved evidence unchanged."""

        turn = _turn("What is [1]?", "It trains [1].")
        evidence = turn.evidence
        messages = answering.history_messages([turn], [1])
        self.assertEqual(messages[0]["content"], "What is [1]?")
        self.assertEqual(messages[1]["content"], "It trains.")
        self.assertEqual(turn.answer, "It trains [1].")
        self.assertEqual(turn.evidence, evidence)

    def test_router_summary_drops_historical_citation_labels(self) -> None:
        """Do not prime the router with saved or newly generated labels."""

        turn = _turn("Q", "Result [1].")
        representation = answering.turn_representation(
            turn, 1, summary="Result [source]."
        )
        self.assertEqual(representation["summary"], "Result.")
        saved = {**representation, "summary": "Result [source]."}
        self.assertTrue(answering._representation_line(saved).endswith(
            "A: Result."
        ))
        self.assertEqual(saved["summary"], "Result [source].")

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

    def test_representation_ignores_numbers_in_code(self) -> None:
        """An index is no citation, so it selects no source."""

        turn = _turn("Explain fit", "It fits `rows[1]` [2].", (1, 2))
        representation = answering.turn_representation(turn, 4)
        self.assertEqual(representation["sources"], ["file2.py:fit"])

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
