"""Exercise incomplete model results across tools and conversation storage.

The coordinator must save an explicit failure notice, never a successful
empty search or thinking-only answer. All model calls are simulated.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from kilin import rag
from kilin._model_completion import (
    GenerationCancelled,
    IncompleteModelResponse,
)
from kilin.answering import RouteDecision
from kilin.llm._backends import BackendResult
from kilin.project_type import RETRIEVAL_MODE_NONE
from kilin.tools import ToolResult, ToolUse
from tests.kilin._llm_fakes import fake_chat
from tests.kilin._rag_support import (
    _answer_patches,
    _intent,
    _session,
    _turn,
)


class TestRAGCompletion(unittest.TestCase):
    """Do not confuse a completed request with a completed model answer."""

    def test_direct_truncation_is_saved_as_incomplete(self) -> None:
        """Keep usage and termination metadata without publishing a draft."""

        session = _session()
        session.chat_session.reply.return_value = "<think>draft"
        session.chat_session.last_finish_reason = "length"
        streamed = []
        with _answer_patches(session, _intent()):
            answer = session.ask(
                "Question", use_router=False, token_callback=streamed.append
            )
        turn = session.turns[-1]
        self.assertIn("could not be completed", answer)
        self.assertNotIn("<think>", answer)
        self.assertNotIn("draft", answer)
        self.assertEqual(turn.parameters["incomplete_thinking"], "draft")
        self.assertNotIn("incomplete_answer", turn.parameters)
        self.assertEqual(turn.evidence, ())
        self.assertEqual(turn.parameters["completion"]["status"], "incomplete")
        self.assertEqual(
            turn.parameters["completion"]["reason"], "token_limit"
        )
        self.assertEqual(turn.parameters["finish_reason"], "length")
        self.assertIn("usage", turn.parameters)
        self.assertIn("</think>", "".join(streamed))
        session.chat_session.reply.assert_called_once()

    def test_repetition_is_saved_as_incomplete_without_retry(self):
        session = _session()
        session.chat_session.reply.return_value = "<think>Repeated draft"
        session.chat_session.last_finish_reason = "repetition"
        with _answer_patches(session, _intent()):
            answer = session.ask("Question", use_router=False)
        turn = session.turns[-1]
        self.assertIn("kept repeating itself while thinking", answer)
        self.assertIn("**Thinking from incomplete generation**", answer)
        self.assertNotIn("Partial answer", answer)
        self.assertEqual(turn.parameters["completion"]["reason"],
                         "repetition")
        self.assertEqual(turn.parameters["incomplete_thinking"],
                         "Repeated draft")
        self.assertEqual(turn.parameters["finish_reason"], "repetition")
        self.assertEqual(rag.history_messages(session.turns, [1]), [])
        self.assertEqual(turn.evidence, ())
        session.chat_session.reply.assert_called_once()

    def test_looping_answer_points_to_its_draft_but_tools_run_on(self):
        """170 Q6 of the system tests repeats four sentences to the limit."""

        question = (
            "Suggest a concise LaTeX paragraph linking the main article to "
            "the supplementary evaluation details in SI.tex, using "
            "article.tex and SI.tex. Use only existing labels and state if "
            "an appropriate label is absent."
        )
        draft = (
            "Manuscript draft:\n\nThe SI.tex provides the detailed "
            "evaluation results. The SI.tex provides the detailed"
        )
        session = _session()
        chat = fake_chat(max_new_tokens=4096, block_unrequested_cjk=False)
        self.addCleanup(chat.llm.close)
        tokenizer = chat.llm._runtime.tokenizer
        tokenizer.get_added_vocab.return_value = {
            "<think>": 100, "</think>": 101,
        }
        tokenizer.apply_chat_template.side_effect = (
            lambda messages, **options: [1, 2, 3]
            if options["tokenize"] else str(messages)
        )
        session.chat_session = chat
        calls = []

        def generate(tokens, settings, call):
            """Repeat 126 tokens until the monitor or the limit stops it."""

            prompt = str(tokenizer.apply_chat_template.call_args.args[0])
            if question not in prompt and "Request" not in prompt:
                calls.append((prompt, 1, "stop"))
                return BackendResult("Complete.", "stop", 1)
            for count in range(1, settings.max_new_tokens + 1):
                token = 200 + (count if count < 200 else count % 126)
                if call.repetition.observe(token):
                    break
            finish = "repetition" if call.repetition.detected else "stop"
            calls.append((prompt, count, finish))
            return BackendResult(draft, finish, count, "generated_tokens")

        def run(use, request, context):
            """Ask for the same text from inside a tool."""

            answer = context.ask_model("System", "Request", None)
            return ToolResult(answer, (), {"name": use.name})

        streamed = []
        with patch.object(chat.llm._runtime, "generate",
                          side_effect=generate):
            with _answer_patches(session, _intent()):
                session.ask("Which files are there?", use_router=False)
                answer = session.ask(question, use_router=False,
                                     token_callback=streamed.append)
                session.ask("What is in SI.tex?", use_router=False)
            use = ToolUse("reference_check", object())
            with (
                _answer_patches(session, _intent(RETRIEVAL_MODE_NONE,
                                                 tool=use)) as mocks,
                patch.object(rag, "run_tool", side_effect=run),
            ):
                mocks.run.side_effect = lambda *args, **kwargs: (
                    rag.RAGSession._run_tool(session, *args, **kwargs)
                )
                from_tool = session.ask("Check it", use_router=False)
        # One call per question: a stop is not retried.
        self.assertEqual([finish for _, _, finish in calls],
                         ["stop", "repetition", "stop", "stop"])
        self.assertLess(calls[1][1], 900)
        self.assertEqual(answer, (
            "The model kept repeating itself and was stopped before it "
            "finished. The text written so far is under **Partial answer "
            "from incomplete generation**. It is an unchecked draft, and "
            "later answers do not use it. For a complete answer, ask for "
            "less at once or choose a higher effort level."
        ))
        self.assertTrue("".join(streamed).endswith("\n\n" + answer))
        turn = session.turns[1]
        self.assertEqual(turn.answer, answer)
        self.assertEqual(turn.parameters["incomplete_answer"], draft)
        self.assertNotIn("incomplete_thinking", turn.parameters)
        self.assertEqual(turn.parameters["finish_reason"], "repetition")
        self.assertEqual(turn.parameters["generation_repetition"]["phase"],
                         "answer")
        self.assertEqual(turn.evidence, ())
        # The next question gets the complete turn only.
        self.assertIn("Which files are there?", calls[2][0])
        self.assertNotIn("linking the main article", calls[2][0])
        self.assertNotIn("Manuscript draft", calls[2][0])
        self.assertNotIn("kept repeating itself", calls[2][0])
        # The same text runs to its end when a tool asks for it.
        self.assertEqual(calls[3][1], 4096)
        self.assertEqual(from_tool, draft)
        self.assertNotIn("completion", session.turns[3].parameters)

    def test_repetition_notice_names_only_sections_that_exist(self):
        """A decoder can return blank text for a repeated special token."""

        for raw, named in (
            ("Draft", "**Partial answer from incomplete generation**"),
            ("<think>Checked</think>Draft",
             "**Partial answer from incomplete generation**"),
            ("<think>Idea", "**Thinking from incomplete generation**"),
            ("", None),
            ("<think>  ", None),
        ):
            with self.subTest(raw=raw):
                notice = rag._incomplete_answer(IncompleteModelResponse(
                    "Stopped.", reason="repetition", raw_text=raw,
                ))
                self.assertTrue(notice.startswith("Stopped. "))
                self.assertIn("choose a higher effort level", notice)
                self.assertEqual("thinking off" in notice,
                                 raw in ("<think>Idea", "<think>  "))
                if named is None:
                    self.assertNotIn("**", notice)
                else:
                    self.assertEqual(notice.count("**"), 2)
                    self.assertIn(named, notice)

    def test_implicit_thinking_is_retained_on_stop_or_length(self) -> None:
        """A template opener can be absent from the generated text."""

        for finish, reason in (
            ("stop", "unfinished_thinking"), ("length", "token_limit"),
        ):
            with self.subTest(finish=finish):
                session = _session()
                session.chat_session.reply.return_value = "Reasoning [73]"
                session.chat_session._last_prompt_opens_thinking = True
                session.chat_session.last_finish_reason = finish
                with _answer_patches(session, _intent()):
                    answer = session.ask("Question", use_router=False)
                parameters = session.turns[-1].parameters
                self.assertEqual(parameters["completion"]["reason"], reason)
                self.assertEqual(parameters["incomplete_thinking"],
                                 "Reasoning [73]")
                self.assertNotIn("Reasoning", answer)
                self.assertNotIn("incomplete_answer", parameters)
                self.assertNotIn("invalid_citations", parameters)
                self.assertEqual(session.turns[-1].evidence, ())
                self.assertEqual(
                    rag.history_messages(session.turns, [1]), []
                )

    def test_closed_thinking_retained_but_truncated_answer_rejected(self):
        """Keep draft text separate from the published failure notice."""

        for reply, expected in (
            ("<think>Check</think>Partial final", "Check"),
            ("Check</think>Partial final", "Check"),
            ("Partial final", None),
        ):
            with self.subTest(reply=reply):
                session = _session()
                session.chat_session.reply.return_value = reply
                session.chat_session.last_finish_reason = "length"
                with _answer_patches(session, _intent()):
                    answer = session.ask("Question", use_router=False)
                self.assertNotIn("Partial final", answer)
                self.assertEqual(
                    session.turns[-1].parameters.get("incomplete_thinking"),
                    expected,
                )
                turn = session.turns[-1]
                self.assertEqual(turn.parameters["incomplete_answer"],
                                 "Partial final")
                self.assertEqual(turn.evidence, ())
                self.assertEqual(rag.history_messages([turn], [1]), [])
                session.chat_session.reply.assert_called_once()

    def test_stopped_answer_saves_nothing(self) -> None:
        """Stop ends the answer, keeps no turn, and restores the history."""

        session = _session()
        before = [dict(message) for message in session.chat_session.messages]
        session.chat_session.reply.side_effect = GenerationCancelled(
            "The answer was stopped."
        )
        stop = Mock(return_value=False)
        with _answer_patches(session, _intent()):
            with self.assertRaises(GenerationCancelled):
                session.ask("Question", use_router=False, stop_requested=stop)
        self.assertEqual(session.turns, [])
        self.assertIs(session.chat_session.stop_requested, stop)
        session.chat_session.restore_history.assert_called_with(before)

    def test_failed_tool_does_not_publish_a_negative_result(self) -> None:
        """Stop at the first incomplete internal call without extra calls."""

        session = _session()
        session.chat_session.reply.return_value = "<think>classify"
        session.chat_session.last_finish_reason = "length"
        consumed = Mock()

        def run(use, request, context):
            """Attempt a classification before creating its result."""

            reply = context.ask_model("s", "p", 120)
            consumed(reply)
            return ToolResult("0 matches", (), {"name": use.name})

        with patch.object(rag, "run_tool", side_effect=run):
            result = session._run_tool(
                ToolUse("find_passages", object()), "Find passages",
                RouteDecision("topic_listing", True),
                trace_turn_id=None, report_phase=Mock(),
            )
        consumed.assert_not_called()
        self.assertEqual(result.summary["status"], "incomplete")
        self.assertEqual(result.summary["finish_reason"], "length")
        self.assertNotIn("0 matches", result.answer)
        self.assertEqual(result.evidence, ())
        session.chat_session.generate.assert_called_once()

    def test_tool_writer_empty_final_is_incomplete(self) -> None:
        """Preserving thinking must not mask the absence of final content."""

        session = _session()
        session.chat_session.reply.return_value = "<think>done</think>"
        session.chat_session.last_finish_reason = "stop"

        def run(use, request, context):
            """Produce the user-visible tool reply."""

            return ToolResult(
                context.write("s", "p", 500), (), {"name": use.name},
                streamed=True,
            )

        with patch.object(rag, "run_tool", side_effect=run):
            result = session._run_tool(
                ToolUse("paper_overview", object()), "Overview",
                RouteDecision("paper_overview", True),
                trace_turn_id=None, report_phase=Mock(),
            )
        self.assertEqual(result.summary["reason"], "empty_answer")
        self.assertTrue(result.answer.strip())
        self.assertFalse(result.streamed)

    def test_tool_thinking_is_saved_separately_for_both_adapters(self):
        """Keep failed internal and final calls inspectable after saving."""

        for adapter in ("ask_model", "write"):
            with self.subTest(adapter=adapter):
                session = _session()
                session.chat_session.reply.return_value = "Unclosed reasoning"
                session.chat_session._last_prompt_opens_thinking = True
                session.chat_session.last_finish_reason = "stop"
                use = ToolUse("paper_overview", object())

                def run(use, request, context):
                    """Attempt an incomplete generation through the tool."""

                    result = getattr(context, adapter)("System", "Prompt", 500)
                    return ToolResult(result, (), {"name": use.name})

                intent = _intent(RETRIEVAL_MODE_NONE, tool=use)
                with (
                    _answer_patches(session, intent) as mocks,
                    patch.object(rag, "run_tool", side_effect=run),
                ):
                    mocks.run.side_effect = lambda *args, **kwargs: (
                        rag.RAGSession._run_tool(session, *args, **kwargs)
                    )
                    answer = session.ask("Overview", use_router=False)
                turn = session.turns[-1]
                self.assertEqual(turn.parameters["completion"]["reason"],
                                 "unfinished_thinking")
                self.assertIn("Unclosed reasoning",
                              turn.parameters["incomplete_thinking"])
                self.assertNotIn("Unclosed reasoning", answer)
                self.assertEqual(rag.history_messages([turn], [1]), [])
                session.chat_session.generate.assert_called_once()

    def test_incomplete_tool_status_reaches_saved_turn(self) -> None:
        """Save the tool's failure status with normal turn usage metadata."""

        session = _session()
        use = ToolUse("paper_overview", object())
        intent = _intent(RETRIEVAL_MODE_NONE, tool=use)
        with _answer_patches(session, intent) as mocks:
            mocks.run.return_value = ToolResult(
                "Incomplete operation", (), {
                    "name": "paper_overview", "status": "incomplete",
                    "reason": "empty_answer", "finish_reason": "stop",
                },
            )
            session.ask("Overview", use_router=False)
        self.assertEqual(
            session.turns[-1].parameters["completion"]["reason"],
            "empty_answer",
        )
        session.chat_session.reply.assert_not_called()

    def test_tool_draft_is_saved_only_for_user_facing_generation(self):
        """Do not present rejected internal parser input as an answer."""

        for adapter in ("write", "ask_model"):
            with self.subTest(adapter=adapter):
                session = _session()
                session.chat_session.reply.return_value = (
                    "<think>Check</think>Draft [99] **"
                )
                session.chat_session.last_finish_reason = "length"
                use = ToolUse("paper_overview", object())

                def run(use, request, context):
                    """Reject the incomplete reply before using its text."""

                    result = getattr(context, adapter)("System", "Prompt", 500)
                    return ToolResult(result, (), {"name": use.name})

                intent = _intent(RETRIEVAL_MODE_NONE, tool=use)
                with (
                    _answer_patches(session, intent) as mocks,
                    patch.object(rag, "run_tool", side_effect=run),
                ):
                    mocks.run.side_effect = lambda *args, **kwargs: (
                        rag.RAGSession._run_tool(session, *args, **kwargs)
                    )
                    answer = session.ask("Overview", use_router=False)
                turn = session.turns[-1]
                self.assertEqual(turn.parameters["completion"]["reason"],
                                 "token_limit")
                self.assertIn("Check", turn.parameters["incomplete_thinking"])
                self.assertNotIn("Draft", answer)
                self.assertNotIn("invalid_citations", turn.parameters)
                self.assertEqual(turn.evidence, ())
                self.assertEqual(rag.history_messages([turn], [1]), [])
                if adapter == "write":
                    self.assertEqual(turn.parameters["incomplete_answer"],
                                     "Draft [99] **")
                else:
                    self.assertNotIn("incomplete_answer", turn.parameters)
                session.chat_session.generate.assert_called_once()

    def test_real_checkpoint_reopens_and_next_question_can_run(self) -> None:
        """Keep failed turns inspectable but out of restored model history."""

        with TemporaryDirectory() as directory:
            session = _session(Path(directory))
            session.conversation_path.parent.mkdir(parents=True)
            session.turns = [_turn("Old question", "<think>unfinished")]
            session.chat_session.reply.return_value = "<think>new draft"
            session.chat_session.last_finish_reason = "length"
            with _answer_patches(session, _intent()) as mocks:
                mocks.save.side_effect = lambda **kwargs: (
                    rag.RAGSession._save_conversation(session, **kwargs)
                )
                session.ask("Overview", use_router=False)
            messages, turns, checkpoint = session._load_conversation()
            self.assertEqual(len(turns), 2)
            self.assertEqual(turns[-1].parameters["incomplete_thinking"],
                             "new draft")
            self.assertNotIn("new draft", turns[-1].answer)
            self.assertNotIn("new draft", str(messages))
            self.assertTrue(checkpoint)
            self.assertEqual(len(messages), 1)
            self.assertTrue(all(item["content"].strip() for item in messages))
            session.chat_session.reply.return_value = "Completed answer."
            session.chat_session.last_finish_reason = "stop"
            with _answer_patches(session, _intent()):
                answer = session.ask("Compare", use_router=False)
            self.assertEqual(answer, "Completed answer.")
            for call in session.chat_session.restore_history.call_args_list:
                self.assertTrue(
                    all(m["content"].strip() for m in call.args[0])
                )

    def test_truncated_answer_reopens_without_entering_history(self):
        """Preserve incomplete final text through the real checkpoint."""

        with TemporaryDirectory() as directory:
            session = _session(Path(directory))
            session.conversation_path.parent.mkdir(parents=True)
            session.chat_session.reply.return_value = (
                "<think>Checked</think>First point [99].\n\n2. **"
            )
            session.chat_session.last_finish_reason = "length"
            with _answer_patches(session, _intent()) as mocks:
                mocks.save.side_effect = lambda **kwargs: (
                    rag.RAGSession._save_conversation(session, **kwargs)
                )
                session.ask("Overview", use_router=False)
            messages, turns, checkpoint = session._load_conversation()
            self.assertEqual(len(turns), 1)
            turn = turns[0]
            self.assertEqual(turn.parameters["incomplete_thinking"],
                             "Checked")
            self.assertEqual(turn.parameters["incomplete_answer"],
                             "First point [99].\n\n2. **")
            self.assertNotIn("First point", turn.answer)
            self.assertNotIn("First point", str(messages))
            self.assertNotIn("Checked", str(messages))
            self.assertNotIn("invalid_citations", turn.parameters)
            self.assertTrue(checkpoint)
            self.assertEqual(len(messages), 1)
            session.chat_session.reply.return_value = "Completed answer."
            session.chat_session.last_finish_reason = "stop"
            with _answer_patches(session, _intent()):
                self.assertEqual(session.ask("Compare", use_router=False),
                                 "Completed answer.")
            for call in session.chat_session.restore_history.call_args_list:
                self.assertNotIn("First point", str(call.args[0]))
            self.assertNotIn("incomplete_answer", session.turns[-1].parameters)

    def test_empty_backend_response_is_reported_without_a_crash(self) -> None:
        """Handle the typed failure raised by ChatSession for no text."""

        session = _session()
        session.chat_session.reply.side_effect = IncompleteModelResponse(
            "The model returned no text.", reason="empty_answer"
        )
        with _answer_patches(session, _intent()):
            answer = session.ask("Question", use_router=False)
        self.assertTrue(answer)
        self.assertEqual(len(session.turns), 1)
        self.assertEqual(
            session.turns[0].parameters["completion"]["reason"], "empty_answer"
        )


if __name__ == "__main__":
    unittest.main()
