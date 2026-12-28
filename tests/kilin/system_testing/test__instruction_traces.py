"""Check instruction-preparation diagnostics in real recorded workspaces.

The system-test recorder and trace inspector run without local model
weights. The model service is deterministic; its actual prompt is checked
separately from recording validation.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from dataclasses import replace
import unittest
from unittest.mock import patch

from kilin import rag
from kilin.project_type import RETRIEVAL_MODE_NONE
from kilin.tools import ToolResult, ToolUse
from tests.kilin._rag_support import _answer_patches, _intent
from tests.kilin.system_testing._replay_support import (
    ExperimentFixture, _snapshot,
)


class TestInstructionTraces(ExperimentFixture):

    def test_instruction_preparation_is_inspectable(self):
        session = self.engine.session
        use = ToolUse("project_inventory", object())
        intent = replace(_intent(RETRIEVAL_MODE_NONE, tool=use),
                         conditional_prompts=(
                             ("evidence_unavailable", "No source marker."),
                         ))

        def run(use, request, context):
            """Use both isolated and explicitly composed side prompts."""

            context.ask_model("Metadata only.", "Select", None)
            answer = context.write(
                context.instruct("Write the result.", source_count=0),
                request.question, None
            )
            return ToolResult(answer, (), {"name": use.name})

        with (
            _answer_patches(session, intent) as mocks,
            patch.object(rag, "run_tool", side_effect=run),
            patch.object(rag, "summarize_answer", return_value="Summary"),
        ):
            mocks.run.side_effect = lambda *a, **kw: (
                rag.RAGSession._run_tool(session, *a, **kw)
            )
            mocks.save.side_effect = lambda **kw: (
                rag.RAGSession._save_conversation(session, **kw)
            )
            self.engine.ask("Inspect sources")
        self.assertFalse(any(e["event"] == "error"
                             for e in self.fixture.events))
        calls = session.chat_session.generate.call_args_list
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0].args[0][0]["content"], "Metadata only.")
        self.assertIn("Project instruction\n\nIntent instruction",
                      calls[1].args[0][0]["content"])
        self.assertIn("No source marker.", calls[1].args[0][0]["content"])
        self.engine.close()

        before = _snapshot(self.root)
        report = self.assertValid()
        ask = next(op for op in report.operations if op.kind == "ask")
        events = ask.matching("tool.instructions.prepared")
        self.assertEqual(len(events), 1)
        self.assertTrue(events[0].details["project"])
        self.assertTrue(events[0].details["intent"])
        self.assertGreater(events[0].details["added_characters"], 0)
        self.assertEqual(events[0].details["conditional_prompts"],
                         ["evidence_unavailable"])
        self.assertEqual(events[0].details["conditional_source_count"], 0)
        self.assertNotIn("Project instruction", repr(events[0].details))
        self.assertNotIn("No source marker.", repr(events[0].details))
        self.assertEqual(before, _snapshot(self.root))


if __name__ == "__main__":
    unittest.main()
