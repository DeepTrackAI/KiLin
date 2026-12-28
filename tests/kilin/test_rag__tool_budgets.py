"""Propagate user-selected budgets through the shared tool coordinator.

Use all shipped policies and the real ChatSession/RAG adapters with backend
inference replaced by deterministic replies. No GUI or model is loaded.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from copy import deepcopy
import unittest
from unittest.mock import Mock, patch

from kilin import rag
from kilin.answering import RouteDecision
from kilin.llm._backends import BackendResult
from kilin.project_type import CompactContextSettings, RETRIEVAL_MODE_NONE
from kilin.tools import ToolResult, ToolUse, registered_tools
from tests.kilin._llm_fakes import fake_chat
from tests.kilin._rag_support import (
    _answer_patches,
    _intent,
    _session,
    _turn,
    _type_config,
    _run_tool_plan as _run,
)
from tests.kilin._answering_support import _FakeChat


class TestToolUserBudgets(unittest.TestCase):
    """Use the interface budget without changing the model or call count."""

    def test_all_tool_adapters_inherit_user_ceiling(self) -> None:
        off = {
            "batch_classify", "batch_review", "filter_results",
            "find_passages", "generate_paper_summary", "writing_check",
            "project_summary",
        }
        for name in registered_tools():
            for thinking in (True, False):
                for ceiling in (128, 2048, 16384):
                    with self.subTest(tool=name, thinking=thinking,
                                      ceiling=ceiling):
                        chat = _FakeChat(response="Result")
                        chat.thinking = thinking
                        chat.max_new_tokens = ceiling
                        result, chat = _run(name, [None], chat=chat)
                        call = chat.observations[0]
                        self.assertEqual(call["max_new_tokens"], ceiling)
                        self.assertIs(call["thinking"],
                                      thinking if name not in off else False)
                        self.assertEqual(call["temperature"], 0.6)
                        self.assertEqual(len(chat.observations), 1)
                        self.assertIs(chat.thinking, thinking)
                        self.assertEqual(
                            result.summary["internal_generation"]["policy"],
                            {"thinking": "off" if name in off else "inherit"},
                        )

    def test_compact_context_never_reaches_tool_model_callbacks(self):
        """Compare every registered tool's five host callback invocations."""

        turns = [
            _turn("Old private decision", "Earlier compact-only decision."),
            _turn("Recent context", "Current topic."),
        ]

        def observe(name, enabled):
            session = _session()
            chat = fake_chat(
                model_id="test-model",
                backend="torch",
                max_new_tokens=128,
                block_unrequested_cjk=False,
            )
            self.addCleanup(chat.close)
            session.chat_session = chat
            session.router_model = chat.model_id
            session.turns = deepcopy(turns)
            chat.llm._runtime.model.config.max_position_embeddings = 8192
            use = ToolUse(name, object())
            intent = _intent(RETRIEVAL_MODE_NONE, tool=use, policy="relevant")
            config = _type_config(intent)
            config.compact_context = CompactContextSettings(enabled, 512)
            config.conditional_prompts = (
                ("evidence_available", "Current-source policy."),
            )
            config.conditional_answer_guidance = (
                ("evidence_available", "Deferred final guidance marker."),
            )
            requests = []

            def run(_use, request, context):
                requests.append(request)
                context.ask_router("Router system", "select ID", 8)
                context.ask_check("Check system", "YES or NO", 8)
                context.ask_model("Parser schema", '{"id": 1}', 64)
                context.ask_model(
                    context.instruct("Local notes", source_count=1),
                    "Document notes only",
                    None,
                )
                answer = context.write(
                    context.instruct("Final prose", source_count=1),
                    "Tool-owned final request",
                    None,
                )
                return ToolResult(answer, (), {"name": _use.name})

            runtime = chat.llm._runtime
            with (
                _answer_patches(
                    session, intent, RouteDecision(intent.intent_id, True)
                ) as mocks,
                patch.object(session, "_behavior_config", return_value=config),
                patch.object(rag, "run_tool", side_effect=run),
                patch.object(
                    runtime,
                    "generate",
                    return_value=BackendResult(
                        "Complete answer.",
                        "stop",
                    ),
                ) as generate,
                patch.object(
                    chat,
                    "_preflight_compact_context",
                    wraps=chat._preflight_compact_context,
                ) as check,
            ):
                mocks.run.side_effect = lambda *a, **k: (
                    rag.RAGSession._run_tool(session, *a, **k)
                )
                session.ask("Tool task", use_router=False)
            check.assert_not_called()
            self.assertEqual(generate.call_count, 5)
            template_calls = [
                (c.args[0], c.kwargs)
                for c in runtime.tokenizer.apply_chat_template.call_args_list
                if c.kwargs["tokenize"]
            ]
            self.assertEqual(len(template_calls), 5)
            self.assertNotIn("EARLIER CHAT CONTEXT", repr(template_calls))
            self.assertNotIn(
                "Deferred final guidance marker.", repr(template_calls)
            )
            return (
                requests,
                template_calls,
                [c.args[1] for c in generate.call_args_list],
            )

        for name in registered_tools():
            with self.subTest(tool=name):
                self.assertEqual(observe(name, True), observe(name, False))

    def test_per_question_interface_settings_reach_real_chat(self) -> None:
        """Exercise the same RAG.ask generation update used by the GUI.

        """

        session = _session()
        chat = fake_chat(
            model_id="test-model", backend="torch", thinking=True,
            max_new_tokens=16, block_unrequested_cjk=False,
        )
        self.addCleanup(chat.close)
        chat.llm._runtime.model = object()
        chat.llm._runtime.tokenizer = Mock()
        chat.llm._runtime.tokenizer.apply_chat_template.return_value = (
            [1, 2, 3]
        )
        chat.llm._runtime.tokenizer.encode.return_value = [4]
        session.chat_session = chat
        use = ToolUse("generate_paper_summary", object())
        intent = _intent(RETRIEVAL_MODE_NONE, tool=use)

        def run(_use, _request, context):
            """Exercise short metadata, analysis and final generation."""

            context.ask_model("System", "Metadata", 128)
            context.ask_model("System", "Analysis", None)
            answer = context.write("System", "Final", None)
            return ToolResult(answer, (), {"name": _use.name})

        for ceiling, thinking in ((2048, True), (16384, True),
                                  (4096, False), (64, False)):
            with self.subTest(ceiling=ceiling, thinking=thinking):
                with (
                    _answer_patches(session, intent) as mocks,
                    patch.object(rag, "run_tool", side_effect=run),
                    patch.object(
                        chat.llm._runtime, "generate",
                        return_value=BackendResult("Complete answer"),
                    ) as generate,
                ):
                    mocks.run.side_effect = lambda *args, **kwargs: (
                        rag.RAGSession._run_tool(session, *args, **kwargs)
                    )
                    answer = session.ask(
                        "A new request", use_router=False,
                        generation_settings={
                            "max_new_tokens": ceiling,
                            "thinking": thinking, "temperature": 0.25,
                        },
                    )
                expected = min(128, ceiling)
                self.assertEqual(
                    [call.args[1].max_new_tokens
                     for call in generate.call_args_list],
                    [expected, ceiling, ceiling],
                )
                self.assertEqual(answer, "Complete answer")
                self.assertEqual(chat.max_new_tokens, ceiling)
                self.assertIs(chat.thinking, thinking)
                self.assertEqual(chat.temperature, 0.25)
                self.assertEqual(
                    session.turns[-1].parameters["max_new_tokens"], ceiling
                )


if __name__ == "__main__":
    unittest.main()
