"""Test the citations added to an answer inside a complete turn.

A real chat session answers from a simulated backend.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kilin import rag
from kilin.llm._backends import BackendResult
from kilin.project_type import RETRIEVAL_MODE_NONE
from kilin.trace_logging import TraceConfig, TraceLogger
from tests.kilin._llm_fakes import fake_chat
from tests.kilin._rag_support import (
    _answer_patches,
    _evidence,
    _intent,
    _session,
    _type_config,
)


# 130 Q8 of the system tests and the start of its answer, which cites nothing.
QUESTION = (
    "Compare the measurements in paper_c.md with the definitions in "
    "background.md. Which is experimental data?"
)
EVIDENCE = (
    _evidence(1, path="background.md", text=(
        "CALIBRATION means comparing an instrument to a reference under "
        "stated\nconditions."
    )),
    _evidence(2, path="paper_c.md", text=(
        "CEDAR used an 81 ms exposure with 405 nm illumination and 90 frames."
    )),
)
ANSWER = (
    "Paper_c.md reports measurements such as an 81 ms exposure, 405 nm "
    "illumination, and 90 frames. The background.md defines calibration as a "
    "process of comparing an instrument to a reference under stated "
    "conditions."
)
CITED = ANSWER.replace("frames.", "frames [2].").replace(
    "stated conditions.", "stated conditions [1]."
)


class TestMissingCitations(unittest.TestCase):
    """Add citations to a finished answer, or leave it as it is."""

    def setUp(self) -> None:
        """Give every session a temporary project folder."""

        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def _session(self, *replies: object) -> rag.RAGSession:
        """Create a session whose model gives these replies in order.

        Parameters
        ----------
        *replies: object
            Decoded output of each model call. A pair adds the finish
            reason.

        Returns
        -------
        kilin.RAGSession
            Session with a real chat. ``calls`` on it collects the messages
            of every model call.

        """

        session = _session(self.root)
        chat = fake_chat(
            backend="mlx", max_new_tokens=4096, block_unrequested_cjk=False,
        )
        self.addCleanup(chat.llm.close)
        session.chat_session = chat
        session.calls = []
        template = chat.llm._runtime.tokenizer.apply_chat_template
        template.side_effect = lambda messages, **options: (
            [1, 2, 3] if options["tokenize"] else str(messages)
        )
        remaining = iter(replies)

        def generate(tokens, settings, call):
            """Record the messages and give the next reply."""

            session.calls.append(template.call_args.args[0])
            reply = next(remaining)
            return BackendResult(
                *(reply if isinstance(reply, tuple) else (reply, "stop"))
            )

        patcher = patch.object(chat.llm._runtime, "generate",
                               side_effect=generate)
        patcher.start()
        self.addCleanup(patcher.stop)
        return session

    def _ask(self, session, question=QUESTION, *, intent=None, project=None,
             **options):
        """Answer one question from the two evidence passages."""

        intent = intent or _intent()
        with (
            _answer_patches(session, intent) as mocks,
            patch.object(rag, "project_type",
                         return_value=project or _type_config(intent)),
        ):
            mocks.retrieve.return_value = EVIDENCE
            return session.ask(question, use_router=False, **options)

    def test_citations_are_added_before_the_turn_is_saved(self) -> None:
        session = self._session(ANSWER, "It is shorter [1].")
        streamed = []
        self.assertEqual(
            self._ask(session, token_callback=streamed.append), CITED
        )
        self.assertNotIn("[2]", "".join(streamed))
        turn = session.turns[0]
        self.assertEqual(turn.answer, CITED)
        self.assertEqual(turn.evidence, EVIDENCE)
        self.assertEqual(turn.parameters["added_citations"], 2)
        # No model is asked for them, and they do not reach the next question.
        self.assertEqual(len(session.calls), 1)
        self._ask(session, "Which one is shorter?")
        self.assertEqual(
            [message["content"] for message in session.calls[1][1:-1]],
            [QUESTION, ANSWER],
        )
        self.assertNotIn("added_citations", session.turns[1].parameters)

    def test_list_of_all_passages_is_no_citation(self) -> None:
        more = tuple(
            _evidence(number, path="notes.md", text=f"Remark {number}.")
            for number in range(3, 6))
        everything = "\n\n" + "\n".join(f"[{item}]" for item in range(1, 6))
        for text, saved, added in (
            (ANSWER, CITED, 2),
            ("Nothing is said about the coffee machine.",
             "Nothing is said about the coffee machine.", 0),
            ("The exposure was 81 ms [2].", "The exposure was 81 ms [2].",
             None),
        ):
            with self.subTest(text=text), patch(
                    f"{__name__}.EVIDENCE", EVIDENCE + more):
                session = self._session(text + everything)
                self.assertEqual(self._ask(session), saved)
                turn = session.turns[-1]
                self.assertEqual(turn.answer, saved)
                self.assertEqual(turn.parameters.get("added_citations"),
                                 added)

    def test_answer_that_repeats_no_passage_is_kept(self) -> None:
        """100 Q10 is general knowledge although passages were found."""

        answer = (
            "Precision refers to the consistency of measurements, while "
            "accuracy refers to how close a measurement is to the true value."
        )
        session = self._session(answer)
        self.assertEqual(self._ask(session), answer)
        self.assertEqual(session.turns[0].parameters["added_citations"], 0)

    def test_other_answers_are_left_alone(self) -> None:
        off = _type_config(_intent())
        off.conditional_prompts = off.conditional_answer_guidance = (
            ("evidence_available", False),
        )
        notes = replace(_intent(), system_prompt=(
            "Return two sections: \"Manuscript draft\" and \"Evidence "
            "notes\"."
        ))
        for name, reply, options in (
            ("cited", ANSWER.replace("frames.", "frames [1]."), {}),
            ("cited in words", ANSWER + " [Citation 1]", {}),
            ("no evidence", ANSWER,
             {"intent": _intent(RETRIEVAL_MODE_NONE)}),
            ("stopped at the limit", (ANSWER, "length"), {}),
            ("citations switched off", ANSWER, {"project": off}),
            ("draft without notes", ANSWER, {"intent": notes}),
        ):
            with self.subTest(name=name):
                session = self._session(reply)
                self.assertNotIn("[2]", self._ask(session, **options))
                self.assertNotIn("added_citations",
                                 session.turns[0].parameters)
        with patch.object(rag, "_CITATION_MIN_MATCH", 0.0):
            session = self._session(ANSWER)
            self.assertEqual(self._ask(session), ANSWER)
        self.assertNotIn("added_citations", session.turns[0].parameters)

    def test_packaged_writing_type_gets_them_in_its_notes(self) -> None:
        project = rag.project_type("writing")
        writing = {"project": project,
                   "intent": project.intents["grounded_writing"]}
        draft = (
            "**Manuscript draft**  \nCEDAR used an 81 ms exposure with 90 "
            "frames."
        )
        notes = "\n\n**Evidence notes**  \n- 81 ms exposure, 90 frames"
        session = self._session(draft + notes)
        self.assertEqual(self._ask(session, **writing), draft + notes + " [2]")
        # An answer without the notes has no place for citations.
        session = self._session(draft)
        self.assertEqual(self._ask(session, **writing), draft)

    def test_thinking_stays_in_front_of_the_answer(self) -> None:
        thinking = (
            "<think>Paper C [2]: an 81 ms exposure and 90 frames.</think>\n\n"
        )
        session = self._session(thinking + ANSWER)
        self.assertEqual(
            self._ask(session, generation_settings={"thinking": True}),
            thinking + CITED,
        )

    def test_trace_records_the_passages_and_their_match(self) -> None:
        path = self.root / "conversation.json"
        session = self._session(ANSWER)
        trace = TraceLogger(TraceConfig(enabled=True, output_path=path),
                            default_directory=self.root)
        session.trace = session.chat_session.trace = trace
        self._ask(session)
        trace.close()
        details = []

        def collect(node):
            """Gather the details of the event for added citations."""

            if isinstance(node, dict):
                event = node.get("event")
                if isinstance(event, dict) and (
                    event.get("event_type") == "answer.citations.added"
                ):
                    details.append(node["details"])
                node = node.values()
            elif not isinstance(node, list):
                return
            for value in node:
                collect(value)

        collect(json.loads(path.read_text(encoding="utf-8")))
        (detail,) = details
        self.assertEqual([item["citation"] for item in detail["citations"]],
                         [2, 1])
        self.assertTrue(all(0.5 <= item["match"] <= 1
                            for item in detail["citations"]))


if __name__ == "__main__":
    unittest.main()
