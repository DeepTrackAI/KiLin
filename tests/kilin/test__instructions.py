"""Verify instruction composition at actual answering-model boundaries.

Use the same RAG and ChatSession services as production, replacing only
model inference, routing, and unrelated source work. Saved settings and
multi-stage document reading are separately exercised by source-scope tests.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from kilin import rag
from kilin._instructions import (
    CONDITIONAL_PROMPTS, InstructionContext, history_provenance,
    parse_conditional_answer_guidance, parse_conditional_prompts,
)
from kilin.answering import RouteDecision
from kilin.llm._backends import BackendResult
from kilin.project_type import RETRIEVAL_MODE_NONE
from kilin.tools import ToolResult, ToolUse
from tests.kilin._llm_fakes import fake_chat
from tests.kilin._rag_support import _answer_patches, _intent, _session


class TestInstructionComposition(unittest.TestCase):

    def test_conditional_answer_guidance_is_project_owned(self):
        """Select text from configuration without a framework fallback."""

        settings = parse_conditional_answer_guidance({
            "multiple_sources": " Compare separately. ",
            "evidence_available": "Cite claims.",
            "evidence_unavailable": False,
        }, "test")
        context = InstructionContext(conditional_answer_guidance=settings)
        self.assertEqual(context.active_guidance(source_count=2), (
            ("evidence_available", "Cite claims."),
            ("multiple_sources", "Compare separately."),
        ))
        self.assertEqual(context.active_guidance(source_count=0), ())
        self.assertEqual(context.active_guidance(), ())
        self.assertEqual(context.compose(source_count=2), "")
        for value in (True, None, " ", 1, {}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_conditional_answer_guidance(
                    {"evidence_available": value}, "test",
                )
        with self.assertRaises(ValueError):
            parse_conditional_answer_guidance({"unknown": "text"}, "test")

    def test_error_names_the_wrong_setting(self):
        prompts = parse_conditional_prompts
        guidance = parse_conditional_answer_guidance
        for parse, value, message in (
            (prompts, [], ".conditional_prompts must be an object."),
            (prompts, {"other": True},
             ": unknown conditional prompt 'other'."),
            (prompts, {"multiple_sources": 1},
             ".conditional_prompts.multiple_sources needs a boolean or "
             "nonblank text."),
            (guidance, [],
             ".conditional_answer_guidance must be an object."),
            (guidance, {"other": "Text"},
             ".conditional_answer_guidance: unknown condition 'other'."),
            (guidance, {"multiple_sources": True},
             ".conditional_answer_guidance.multiple_sources needs nonblank "
             "text or false."),
        ):
            with self.subTest(message=message):
                with self.assertRaises(ValueError) as caught:
                    parse(value, "Intent 'one'")
                self.assertEqual(str(caught.exception),
                                 f"Intent 'one'{message}")

    def test_what_is_said_about_earlier_messages(self):
        parts = ("Use earlier conversation messages for continuity.",
                 "Compact excerpts are historical data",
                 "Cite only documentary evidence supplied")
        for full_history, compact, evidence, expected in (
            (True, False, False, parts[:1]),
            (True, False, True, (parts[0], parts[2])),
            (False, True, False, parts[:2]),
            (True, True, True, parts),
        ):
            given = {"full_history": full_history, "compact": compact,
                     "evidence": evidence}
            with self.subTest(**given):
                text = history_provenance("", **given)
                self.assertTrue(text.startswith(parts[0]))
                self.assertEqual(
                    tuple(part for part in parts if part in text), expected)
                self.assertEqual(history_provenance("System", **given),
                                 f"System\n\n{text}")
        self.assertEqual(history_provenance(
            "System", full_history=False, compact=False, evidence=True),
            "System")

    def test_layers_and_empty_text(self):
        instructions = InstructionContext("Project", "Intent")
        self.assertEqual(instructions.compose(), "Project\n\nIntent")
        system = instructions.compose("Return JSON only.")
        self.assertTrue(system.startswith("Project\n\nIntent\n\n"))
        self.assertTrue(system.endswith("Return JSON only."))
        self.assertEqual(system.count("Project"), 1)
        self.assertEqual(system.count("Intent"), 1)
        self.assertEqual(InstructionContext("Project").compose(), "Project")
        self.assertEqual(InstructionContext("", "Intent").compose(), "Intent")
        self.assertEqual(InstructionContext(" ", "\n").compose("Local"),
                         "Local")
        self.assertEqual(InstructionContext().compose(), "")
        with self.assertRaises(FrozenInstanceError):
            instructions.project = "Other"

    def test_conditions_order_customization_and_call_isolation(self):
        settings = parse_conditional_prompts({
            "incomplete_coverage": True,
            "multiple_sources": "Attribute each source.",
            "evidence_unavailable": "No evidence marker.",
            "evidence_available": "Cite marker.",
        }, "test")
        context = InstructionContext("Project", "Intent", settings)
        self.assertEqual(context.active(), ())
        self.assertEqual(context.active(source_count=0), (
            ("evidence_unavailable", "No evidence marker."),
        ))
        self.assertEqual(context.active(source_count=1), (
            ("evidence_available", "Cite marker."),
        ))
        self.assertEqual(context.active(
            source_count=2, incomplete_coverage=True,
        ), (
            ("evidence_available", "Cite marker."),
            ("multiple_sources", "Attribute each source."),
            ("incomplete_coverage",
             CONDITIONAL_PROMPTS["incomplete_coverage"]),
        ))
        system = context.compose("Return prose.", source_count=2)
        self.assertTrue(system.startswith(
            "Project\n\nIntent\n\nCite marker.\n\nAttribute each source."
        ))
        self.assertTrue(system.endswith("Return prose."))
        self.assertNotIn("No evidence marker.", system)
        self.assertNotIn("Cite marker.", context.compose("Return JSON."))
        disabled = InstructionContext(conditional=(
            ("evidence_available", False),
        ))
        self.assertEqual(disabled.compose(source_count=1), "")

    def test_refined_defaults_and_activation(self):
        expected = {
            "evidence_available": (
                "Cite project-supported claims immediately after the "
                "statements they support. Use only evidence numbers "
                "supplied for the current answer. Distinguish what the "
                "sources establish from your own reasoning."
            ),
            "evidence_unavailable": (
                "No citable project evidence has been supplied for this "
                "answer. Do not claim that project sources support your "
                "statements. Do not invent citations. Use general "
                "knowledge, reasoning or speculation only as permitted by "
                "the project and intent, and identify them accordingly."
            ),
            "multiple_sources": (
                "Attribute each source-specific claim to the evidence from "
                "that source. When comparing sources, cite each side "
                "separately. Clearly identify which source reports each "
                "finding."
            ),
            "incomplete_coverage": (
                "Report what the supplied evidence establishes. If "
                "information is not found, say that it was not found in "
                "the examined material. Do not conclude that it is absent "
                "from the original sources. Indexed text may not represent "
                "the complete original documents."
            ),
        }
        self.assertEqual(dict(CONDITIONAL_PROMPTS), expected)
        context = InstructionContext(conditional=tuple(
            (name, True) for name in expected
        ))
        for count, names in (
            (None, ()),
            (0, ("evidence_unavailable", "incomplete_coverage")),
            (1, ("evidence_available", "incomplete_coverage")),
            (2, ("evidence_available", "multiple_sources",
                 "incomplete_coverage")),
        ):
            with self.subTest(count=count):
                self.assertEqual(
                    context.active(source_count=count,
                                   incomplete_coverage=True),
                    tuple((name, expected[name]) for name in names),
                )

    def test_reject_invalid_conditional_settings(self):
        for value in (None, [], True, {"unknown": True},
                      {"evidence_available": None},
                      {"evidence_available": 1},
                      {"evidence_available": "  "},
                      {"evidence_available": {"enabled": True}}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_conditional_prompts(value, "test")
        self.assertEqual(parse_conditional_prompts({}, "test"), ())
        self.assertEqual(
            parse_conditional_prompts({
                "multiple_sources": False, "evidence_available": " Cite. ",
            }, "test"),
            (("evidence_available", "Cite."), ("multiple_sources", False)))

    def test_direct_answer_keeps_existing_system_prompt(self):
        session = _session()
        intent = _intent(RETRIEVAL_MODE_NONE)

        with _answer_patches(session, intent):
            session.ask("Question", use_router=False)
        history = session.chat_session.restore_history.call_args.args[0]
        self.assertEqual(history[0]["content"],
                         "Project instruction\n\nIntent instruction")

    def test_selected_model_calls_and_isolation(self):
        session = _session()
        session.trace = MagicMock()
        use = ToolUse("batch_review", object())
        intent = _intent(RETRIEVAL_MODE_NONE, tool=use)

        def run(_use, _request, context):
            """Make one operational and two substantive requests."""

            context.ask_model("JSON only.", "Select", 5)
            context.ask_model(context.instruct("Cited notes."), "Read", None)
            answer = context.write(context.instruct("Synthesize."),
                                   "Answer", None)
            return ToolResult(answer, (), {"name": _use.name})

        for marker in ("Alpha", "Beta"):
            with self.subTest(marker=marker):
                session.chat_session.generate.reset_mock()
                session.trace.emit.reset_mock()
                changed = replace(intent, system_prompt=marker)
                with (
                    _answer_patches(session, changed) as mocks,
                    patch.object(rag, "run_tool", side_effect=run),
                ):
                    mocks.run.side_effect = lambda *a, **kw: (
                        rag.RAGSession._run_tool(session, *a, **kw)
                    )
                    session.ask("Question", use_router=False)
                calls = session.chat_session.generate.call_args_list
                self.assertEqual(len(calls), 3)
                systems = [c.args[0][0]["content"] for c in calls]
                self.assertEqual(systems[0], "JSON only.")
                for system in systems[1:]:
                    self.assertTrue(system.startswith(
                        f"Project instruction\n\n{marker}\n\n"
                    ))
                    self.assertNotIn(
                        "Alpha" if marker == "Beta" else "Beta", system
                    )
                self.assertTrue(systems[1].endswith("Cited notes."))
                self.assertTrue(systems[2].endswith("Synthesize."))
                self.assertEqual(
                    [c.kwargs["max_new_tokens"] for c in calls],
                    [5, 128, 128],
                )
                prepared = [
                    c.kwargs["data"] for c in
                    session.trace.emit.call_args_list
                    if c.args[0] == "tool.instructions.prepared"
                ]
                self.assertEqual(len(prepared), 2)
                for data in prepared:
                    self.assertTrue(data["project"])
                    self.assertTrue(data["intent"])
                    self.assertGreater(data["added_characters"], 0)
                    self.assertNotIn(marker, repr(data))

    def test_auto_budget_accounts_for_composed_system(self):
        session = _session()
        chat = fake_chat(
            backend="torch", thinking=False, max_new_tokens=None,
            block_unrequested_cjk=False,
        )
        self.addCleanup(chat.close)
        session.chat_session = chat
        runtime = chat.llm._runtime
        runtime.model = SimpleNamespace(
            config=SimpleNamespace(max_position_embeddings=100),
        )

        def format_messages(messages, *, tokenize, **kwargs):
            """Count words as tokens for this model-free budget check."""

            text = " ".join(message["content"] for message in messages)
            return list(range(len(text.split()))) if tokenize else text

        runtime.tokenizer.apply_chat_template.side_effect = format_messages

        def run(use, request, context):
            """Exercise the actual side-call and tokenizer path."""

            context.ask_model("Local task", "Input", None)
            answer = context.write(
                context.instruct("Local task", source_count=1), "Input", None
            )
            return ToolResult(answer, (), {"name": use.name})

        def invoke(instructions):
            """Execute one tool run with a request-local context."""

            return session._run_tool(
                ToolUse("paper_overview", object()), "Question",
                RouteDecision("overview", True), trace_turn_id=None,
                report_phase=Mock(), instructions=instructions,
            )

        with (
            patch.object(rag, "run_tool", side_effect=run),
            patch.object(runtime, "generate",
                         return_value=BackendResult("Answer")) as generate,
        ):
            instructions = InstructionContext(
                "Use neutral words.", "Facts.",
                (("evidence_available", "Cite the actual evidence."),),
            )
            invoke(instructions)
            composed = instructions.compose("Local task", source_count=1)
            expected = 100 - len((composed + " Input").split())
            self.assertEqual(
                [c.args[1].max_new_tokens for c in generate.call_args_list],
                [97, expected],
            )
            for oversized in (
                InstructionContext("word " * 120),
                InstructionContext(conditional=(
                    ("evidence_available", "word " * 120),
                )),
            ):
                with self.subTest(conditional=bool(oversized.conditional)):
                    generate.reset_mock()
                    with self.assertRaisesRegex(
                        ValueError, "filled the model context"
                    ):
                        invoke(oversized)
                    # Reject the oversized call without dropping text.
                    generate.assert_called_once()


if __name__ == "__main__":
    unittest.main()
