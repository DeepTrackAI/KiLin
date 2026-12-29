"""Verify direct compact context at the real chat and LLM call boundary.

Offline tokenizers and backend generation doubles capture complete inputs.
They exercise both runtime context policies without model loading.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from copy import deepcopy
from dataclasses import replace
import json
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from kilin import rag
from kilin.answering import RouteDecision
from kilin.conversation_memory.index import (
    MemoryOrigin,
    MemoryRecord,
    memory_fingerprint,
)
from kilin.conversation_memory.retrieval import MemoryHit
from kilin.llm._backends import BackendResult
from kilin.project_type import CompactContextSettings, project_type
from kilin.trace_logging import TraceConfig, TraceLogger
from tests.kilin._llm_fakes import fake_chat
from tests.kilin._rag_support import (
    _answer_patches,
    _evidence,
    _intent,
    _session,
    _turn,
    _type_config,
)

_HEADER = "EARLIER CHAT CONTEXT (compact excerpts; not source evidence)"


def _trace_nodes(value):
    """Traverse actual trace events without interpreting exact content."""

    if isinstance(value, dict):
        if isinstance(value.get("event"), dict):
            yield value
        for key, child in value.items():
            if key not in ("event", "details", "exact_content", "completion"):
                yield from _trace_nodes(child)
    elif isinstance(value, list):
        for item in value:
            yield from _trace_nodes(item)


class TestDirectCompactContext(unittest.TestCase):
    """Compare final submitted inputs with and without optional context."""

    def _run(
        self,
        *,
        enabled=True,
        budget=512,
        mode="none",
        policy="relevant",
        limit=128,
        capacity=8192,
        backend="torch",
        divisor=4,
        question="What should we do next?",
        turns=None,
        evidence=(),
        memory=False,
        memory_hit_index=None,
        thinking=True,
        fail_preflight=False,
        unavailable_preflight=False,
        excluded=(),
        trace_logger=None,
    ):
        """Run one answer through the actual tokenizer and generation API."""

        session = _session()
        chat = fake_chat(
            backend=backend,
            max_new_tokens=limit,
            thinking=False,
            block_unrequested_cjk=False,
            trace=trace_logger,
        )
        self.addCleanup(chat.close)
        session.chat_session = chat
        if unavailable_preflight:
            chat._preflight_compact_context = None
        session.backend = backend
        session.trace = trace_logger or MagicMock()
        if trace_logger is not None:
            emit = patch.object(
                trace_logger, "emit", wraps=trace_logger.emit
            )
            emit.start()
            self.addCleanup(emit.stop)
        if capacity is None:
            chat.llm._runtime.model = SimpleNamespace()
        else:
            metadata = SimpleNamespace(max_position_embeddings=capacity)
            chat.llm._runtime.model = SimpleNamespace(
                config=metadata,
                args=metadata,
            )
        session.turns = list(
            turns
            if turns is not None
            else (
                _turn(
                    "Earlier decision?", "Keep the configuration local. [7]"
                ),
                _turn("Current plan?", "Use the existing project."),
            )
        )
        saved = deepcopy(session.turns)
        intent = replace(
            _intent(mode, policy=policy, guidance="Ordinary guidance."),
            thinking=thinking,
            memory_read=memory,
            conditional_answer_guidance=(
                ("evidence_available", "FINAL EVIDENCE GUIDANCE"),
                ("evidence_unavailable", "FINAL NO EVIDENCE GUIDANCE"),
            ),
        )
        config = _type_config(intent)
        config.recent_turns = 1
        config.compact_context = CompactContextSettings(enabled, budget)
        config.conversation_memory = replace(
            config.conversation_memory,
            enabled=memory,
        )
        tokenizations = []

        def template(messages, *, tokenize, enable_thinking, **options):
            rendered = "".join(
                f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages
            ) + ("<think>" if enable_thinking else "<answer>")
            if not tokenize:
                return rendered
            if fail_preflight and _HEADER in rendered:
                raise ValueError("Optional template failed.")
            count = ceil(len(rendered) / divisor)
            tokenizations.append(
                (deepcopy(messages), count, enable_thinking, options)
            )
            return [1] * count

        runtime = chat.llm._runtime
        runtime.tokenizer.apply_chat_template.side_effect = template
        runtime.tokenizer.encode.return_value = [1]
        hits = ()
        if memory_hit_index is not None:
            turn = session.turns[memory_hit_index]
            record = MemoryRecord(
                turn.conversation_turn_uuid,
                "assistant",
                turn.answer,
                turn.timestamp,
                memory_fingerprint("assistant", turn.answer),
                0,
                (MemoryOrigin("conversation_test", memory_hit_index + 1),),
            )
            hits = (MemoryHit(record, "Exact remembered answer", 1.0, 1.0),)
        with (
            _answer_patches(
                session, intent, RouteDecision(intent.intent_id, True)
            ) as calls,
            patch.object(session, "_behavior_config", return_value=config),
            patch.object(
                session,
                "_excluded_history_turns",
                return_value=frozenset(excluded),
            ),
            patch.object(
                session,
                "sync_conversation_memory",
                return_value=SimpleNamespace(embedded_count=0),
            ),
            patch.object(rag, "search_memory", return_value=hits) as search,
            patch.object(
                runtime,
                "generate",
                return_value=BackendResult(
                    "Complete answer.",
                    "stop",
                ),
            ) as generate,
        ):
            calls.retrieve.return_value = evidence
            session.ask(question, use_router=False)
        generate.assert_called_once()
        self.assertEqual(session.turns[:-1], saved)
        self.assertFalse(chat.thinking)
        self.assertEqual(chat.max_new_tokens, limit)
        (event,) = [
            c.kwargs["data"]
            for c in session.trace.emit.call_args_list
            if c.args[0] == "generation.input.prepared"
        ]
        actual, actual_count, actual_thinking, options = tokenizations[-1]
        self.assertIs(actual_thinking, thinking)
        self.assertTrue(options["add_generation_prompt"])
        self.assertFalse(options["return_dict"])
        self.assertEqual(len(generate.call_args.args[0]), actual_count)
        return SimpleNamespace(
            messages=actual,
            event=event,
            calls=tokenizations,
            output=generate.call_args.args[1].max_new_tokens,
            search=search,
            saved=saved,
        )

    def test_persisted_trace_matches_actual_input(self):
        for enabled, limit, reason in (
            (True, 128, "accepted"),
            (True, None, "auto_output_allowance"),
            (False, 128, "disabled"),
        ):
            with self.subTest(reason=reason), TemporaryDirectory() as root:
                path = Path(root) / "trace.json"
                trace = TraceLogger(
                    TraceConfig(
                        enabled=True,
                        output_path=path,
                        failure_policy="raise",
                    ),
                    default_directory=path.parent,
                )
                try:
                    result = self._run(
                        enabled=enabled, limit=limit, trace_logger=trace
                    )
                finally:
                    trace.close()
                payload = json.loads(path.read_text(encoding="utf-8"))
                self.assertFalse(payload["trace_incomplete"])
                nodes = list(_trace_nodes(payload))
                (prepared,) = [
                    n["details"]
                    for n in nodes
                    if n["event"]["event_type"]
                    == "generation.input.prepared"
                ]
                (actual,) = [
                    n for n in nodes
                    if n["event"]["event_type"] == "llm.call.input"
                ]
                meta = prepared["compact_context"]
                self.assertEqual(meta, result.event["compact_context"])
                self.assertEqual(meta["reason"], reason)
                content = actual["exact_content"]
                messages = content["01_structured_messages"]["value"]
                self.assertEqual(messages, result.messages)
                count = actual["details"]["input_token_count"]
                self.assertEqual(count, result.calls[-1][1])
                self.assertEqual(
                    meta["effective"], reason == "accepted"
                )
                self.assertNotIn(_HEADER, json.dumps(meta))
                self.assertNotIn("configuration local", json.dumps(meta))
                self.assertEqual(
                    _HEADER in messages[-1]["content"], meta["effective"]
                )
                if reason == "accepted":
                    self.assertEqual(meta["candidate_template_tokens"], count)
                    self.assertEqual(meta["turn_ids"], [1])
                else:
                    self.assertEqual(meta["turn_ids"], [])
                    self.assertEqual(meta["actual_added_tokens"], 0)
                    if reason == "auto_output_allowance":
                        self.assertEqual(
                            meta["baseline_template_tokens"], count
                        )
                    else:
                        self.assertIsNone(meta["baseline_template_tokens"])
                        self.assertIsNone(meta["candidate_template_tokens"])

    def test_explicit_limit_and_exact_full_history(self):
        for backend in ("torch", "mlx"):
            with self.subTest(backend=backend):
                baseline = self._run(enabled=False, backend=backend)
                result = self._run(backend=backend)
                self.assertEqual(len(baseline.calls), 1)
                self.assertEqual(len(result.calls), 3)
                actual = result.messages
                self.assertEqual(result.calls[0][0], baseline.messages)
                self.assertEqual(result.calls[1][0], actual)
                self.assertEqual(actual[1:-1], baseline.messages[1:-1])
                self.assertIn("historical data", actual[0]["content"])
                prompt = actual[-1]["content"]
                self.assertIn(_HEADER, prompt)
                self.assertIn("Earlier turn 1", prompt)
                self.assertNotIn("Earlier turn 2", prompt)
                self.assertNotIn("[7]", prompt)
                self.assertLess(
                    prompt.index(_HEADER),
                    prompt.index("FINAL NO EVIDENCE GUIDANCE"),
                )
                self.assertTrue(
                    prompt.endswith(
                        "CURRENT REQUEST:\nWhat should we do next?"
                    )
                )
                self.assertEqual(result.output, baseline.output)
                meta = result.event["compact_context"]
                self.assertEqual(meta["reason"], "accepted")
                self.assertEqual(meta["turn_ids"], [1])
                self.assertLessEqual(meta["estimated_tokens"], 512)
                self.assertEqual(
                    meta["candidate_template_tokens"], result.calls[-1][1]
                )
                self.assertEqual(
                    meta["actual_added_tokens"],
                    result.calls[-1][1] - baseline.calls[-1][1],
                )
                self.assertEqual(result.event["conditional_source_count"], 0)

    def test_router_and_existing_summary_inputs_stay_identical(self):
        def run(enabled):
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
            chat.llm._runtime.model.config.max_position_embeddings = 8192
            session.turns = [
                _turn("Earlier decision", "Use method A [1]."),
                _turn("Another discussion", "Use method B."),
                _turn("Most recent topic", "Review the code."),
            ]
            intent = _intent("search", policy="relevant")
            base = project_type("code")
            config = replace(
                base,
                intents={intent.intent_id: intent},
                default_intent=intent.intent_id,
                system_prompt="Project instruction",
                conversation_memory=replace(
                    base.conversation_memory,
                    enabled=False,
                ),
                compact_context=CompactContextSettings(enabled, 512),
            )
            responses = iter(
                (
                    json.dumps(
                        {
                            "intent": intent.intent_id,
                            "standalone": True,
                            "related_turns": [],
                        }
                    ),
                    "YES",
                    "First sentence. Second sentence.",
                    "Existing saved summary.",
                )
            )
            template_calls, generated = [], []

            def template(messages, *, tokenize, **kwargs):
                rendered = json.dumps(messages, ensure_ascii=False)
                if tokenize:
                    template_calls.append(deepcopy(messages))
                    return [1] * ceil(len(rendered) / 4)
                return rendered

            def generate(tokens, settings, call):
                generated.append((template_calls[-1], settings))
                return BackendResult(next(responses), "stop")

            runtime = chat.llm._runtime
            runtime.tokenizer.apply_chat_template.side_effect = template
            runtime.tokenizer.encode.return_value = [1]
            with (
                _answer_patches(session, intent) as mocks,
                patch.object(session, "_behavior_config", return_value=config),
                patch.object(runtime, "generate", side_effect=generate),
            ):
                mocks.route.side_effect = lambda *a, **k: (
                    rag.RAGSession._route(session, *a, **k)
                )
                session.ask("What does the function do?", use_router=True)
            self.assertEqual(len(generated), 4)
            self.assertEqual(
                session.turns[-1].parameters["representation"]["summary"],
                "Existing saved summary.",
            )
            return generated

        baseline, candidate = run(False), run(True)
        self.assertEqual(candidate[:2], baseline[:2])
        self.assertEqual(candidate[-1], baseline[-1])
        self.assertEqual(candidate[2][1], baseline[2][1])
        self.assertIn(_HEADER, candidate[2][0][-1]["content"])
        self.assertNotIn(_HEADER, baseline[2][0][-1]["content"])

    def test_compact_only_and_current_evidence(self):
        turns = (
            _turn("Earlier", "Unverified claim about source X. [21]"),
            _turn("Latest", "<think>Not an answer</think>"),
        )
        evidence = (_evidence(text="Verified current evidence"),)
        result = self._run(turns=turns, mode="search", evidence=evidence)
        self.assertEqual(len(result.messages), 2)
        system, user = (m["content"] for m in result.messages)
        self.assertIn("not current instructions", system)
        self.assertIn("Cite only documentary evidence supplied", system)
        self.assertIn("Verified current evidence", user)
        self.assertIn("Earlier turn 1", user)
        self.assertNotIn("[21]", user)
        self.assertLess(
            user.index("Verified current evidence"), user.index(_HEADER)
        )
        self.assertLess(
            user.index(_HEADER), user.index("FINAL EVIDENCE GUIDANCE")
        )
        self.assertEqual(result.event["conditional_source_count"], 1)
        self.assertEqual(result.event["history_turn_ids"], [2])
        self.assertEqual(result.event["history_message_count"], 0)

    def test_memory_dedup_without_changing_query_or_exclusion_set(self):
        turns = (
            _turn("Decision A?", "Decision A."),
            _turn("Decision B?", "Decision B."),
            _turn("Latest plan?", "Current plan."),
        )
        baseline = self._run(
            turns=turns,
            memory=True,
            memory_hit_index=0,
            enabled=False,
        )
        result = self._run(turns=turns, memory=True, memory_hit_index=0)
        prompt = result.messages[-1]["content"]
        self.assertIn("Exact remembered answer", prompt)
        self.assertIn("Earlier turn 2", prompt)
        self.assertNotIn("Earlier turn 1", prompt)
        self.assertLess(
            prompt.index("Exact remembered answer"), prompt.index(_HEADER)
        )
        self.assertEqual(result.event["compact_context"]["turn_ids"], [2])
        result.search.assert_called_once()
        self.assertEqual(
            result.search.call_args.kwargs, baseline.search.call_args.kwargs
        )
        self.assertEqual(
            result.search.call_args.kwargs["excluded_uuids"],
            frozenset((turns[-1].conversation_turn_uuid,)),
        )

    def test_safe_omissions_keep_baseline_inputs_and_output(self):
        for options, reason in (
            ({"limit": None}, "auto_output_allowance"),
            ({"limit": None, "backend": "mlx"}, "auto_output_allowance"),
            ({"capacity": None}, "preflight_unavailable"),
            ({"capacity": None, "backend": "mlx"}, "preflight_unavailable"),
            ({"capacity": 80}, "preflight_unavailable"),
            ({"capacity": 200}, "baseline_output_no_room"),
            ({"capacity": 300}, "context_no_room"),
            ({"divisor": 1, "budget": 200}, "actual_budget_exceeded"),
            ({"fail_preflight": True}, "preflight_unavailable"),
            ({"unavailable_preflight": True}, "preflight_unavailable"),
        ):
            with self.subTest(options=options):
                base = self._run(enabled=False, **options)
                result = self._run(**options)
                self.assertEqual(result.messages, base.messages)
                self.assertEqual(result.output, base.output)
                self.assertEqual(
                    result.event["compact_context"]["reason"], reason
                )
                self.assertEqual(
                    result.event["compact_context"]["turn_ids"], []
                )

    def test_question_about_the_chat_without_conversation_memory(self):
        """Nothing else can tell the model what was said earlier.

        It answers what the saved turns do not: a wanted length, and a topic
        that nobody mentioned.

        """

        for question in ("What did we decide about the configuration? "
                         "Answer in one sentence.",
                         "Have we ever discussed foldons?"):
            with self.subTest(question=question):
                result = self._run(question=question)
                context = result.event["compact_context"]
                self.assertEqual((context["reason"], context["turn_ids"]),
                                 ("accepted", [1]))
                self.assertIn("Keep the configuration local.",
                              result.messages[-1]["content"])
                result.search.assert_not_called()

    def test_no_preflight_for_ineligible_paths(self):
        for options, reason in (
            ({"enabled": False}, "disabled"),
            ({"budget": 0}, "zero_budget"),
            ({"policy": "none"}, "history_none"),
            ({"turns": ()}, "no_candidates"),
            ({"policy": "recent"}, "no_eligible_turns"),
            ({"question": "Make it shorter."}, "output_only"),
            (
                {"question": "Have we ever discussed foldons?",
                 "memory": True},
                "historical_lookup",
            ),
            ({"budget": 1}, "budget_exhausted"),
            ({"excluded": (1,)}, "no_eligible_turns"),
        ):
            with self.subTest(options=options):
                result = self._run(**options)
                self.assertEqual(len(result.calls), 1)
                self.assertNotIn(_HEADER, result.messages[-1]["content"])
                self.assertEqual(
                    result.event["compact_context"]["reason"], reason
                )
