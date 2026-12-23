"""Test the find_fact tool package without live model backends.

Check configuration ownership, public registry entries, settings validation,
and deterministic execution behavior.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from kilin._instructions import InstructionContext
from kilin.project_type import project_type
from kilin.retrievals.strategies.retrieval_hybrid import HybridResult
from kilin.tools import ToolRequest
from kilin.tools import find_fact as tool
from kilin.tools.find_fact.tool import _cited
from kilin.tools._shared.planning import (
    PLAN_CHOICE_CONTINUE,
    PLAN_CHOICE_QUICK,
)

from tests.kilin.tools._contract_support import (
    assert_packaged_defaults,
    assert_registry_entry,
)
from tests.kilin.tools._shared._support import bind_sources, chunk


def _quick_context(passages, terms, links=(), selected=None):
    """Return tool services that choose the quick answer."""

    reply = json.dumps({"terms": list(terms)})
    context = SimpleNamespace(
        instruct=lambda system, **kwargs: system,
        chunks=passages,
        ask_router=Mock(return_value=reply),
        ask_check=None,
        rank=Mock(return_value=[
            HybridResult(1.0, passage, ("semantic",))
            for passage in reversed(passages)
        ]),
        retrieval_count=2,
        confirm=Mock(return_value=PLAN_CHOICE_QUICK),
        write=Mock(return_value=(
            'It is "implemented in MATLAB with C++" [1].'
        )),
        progress=Mock(),
        done=Mock(),
        trace=SimpleNamespace(emit=Mock(), include_content=True),
        trace_turn_id="test",
        model_id="fake",
    )
    bind_sources(context, links=links, selected=selected)
    return context


class TestFindFact(unittest.TestCase):
    """Verify independent configuration and offline functionality."""

    def test_registry_uses_package_entry_points(self) -> None:
        """Resolve parser and runner to the packaged implementation.

        """

        assert_registry_entry(
            self, "find_fact", tool
        )

    def test_packaged_defaults_and_project_type_overrides(self) -> None:
        """Use the tool-local JSON when settings are not supplied.

        """

        assert_packaged_defaults(
            self, tool, tool.FactSettings,
        )

    def test_invalid_project_type_settings(self) -> None:
        """Reject out-of-range, mistyped and unknown overrides.

        """

        invalid_settings = (
            {'part_tokens': 15},
            {'max_model_calls': 0},
            {"unknown": True},
        )
        for values in invalid_settings:
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    tool.parse_settings(values, "example")

    def test_fact_prompts_distinguish_quick_and_full(self) -> None:
        """Distinguish ranked passages from complete-document notes.

        """

        _, full = tool.fact_prompt(
            "Which parameter?", [("paper.md", ["[3] value 12"])],
            None,
        )
        _, quick = tool.fact_prompt(
            "Which parameter?", [("paper.md", ["[3] value 12"])],
            "Be brief", quick=True,
        )
        self.assertIn("Notes by document", full)
        self.assertIn("Passages by document", quick)
        self.assertIn("Be brief", quick)
        system, empty = tool.fact_prompt(
            "Which parameter?", [("paper.md", [])], None,
        )
        self.assertIn("give no passage", empty)
        self.assertNotRegex(system + empty, r"\[\d+\]")

    def test_evidence_uses_only_valid_bounded_citations(self) -> None:
        """Reject oversized ranges without admitting partial evidence.

        """

        self.assertEqual(_cited("Found [1, 3-9]", 3), {1})
        self.assertEqual(_cited("Found [1-99999999]", 2), set())
        self.assertEqual(_cited("Found [1–2]", 2), {1, 2})

    def test_invalid_ranges_are_reported_in_tool_summary(self) -> None:
        """Preserve numeric diagnostics and report invalid range parts.

        """

        passages = [
            chunk("a", "An observation.", path="a.md"),
            chunk("b", "Another observation.", path="a.md"),
        ]
        context = _quick_context(passages, ["unmatched phrase"])
        context.write.return_value = "Supported [1, 2-9] and [7]."
        result = tool.run(
            tool.FactSettings(),
            ToolRequest("Which evidence?", "Which evidence?"),
            context,
        )
        self.assertEqual(result.summary["invalid_citations"], [7])
        self.assertEqual(
            result.summary["invalid_citation_groups"], ["2-9"]
        )
        self.assertEqual([e["citation"] for e in result.evidence], [1])

    def test_quick_answer_ranks_when_no_passage_has_the_terms(self) -> None:
        """Answer from ranked passages when the exact terms are absent.

        """

        passages = [
            chunk("a", "Introduction to brain networks.", path="a.md"),
            chunk("b", "Graph measures and statistics.", path="a.md"),
            chunk("c", "Implemented in MATLAB with C++ parts.", path="a.md"),
        ]
        question = "Which languages does metadata table C6 list?"
        context = _quick_context(passages, ["metadata table C6"])
        context.instruct = InstructionContext(
            "Project", "Intent", (
                ("evidence_available", "Evidence marker."),
                ("evidence_unavailable", "No evidence marker."),
                ("multiple_sources", "Multiple sources marker."),
                ("incomplete_coverage", "Coverage marker."),
            ),
        ).compose

        result = tool.run(
            tool.FactSettings(), ToolRequest(question, question), context
        )

        context.write.assert_called_once()
        self.assertTrue(context.write.call_args.args[0].startswith(
            "Project\n\nIntent\n\n"
        ))
        system = context.write.call_args.args[0]
        self.assertIn("Evidence marker.", system)
        self.assertIn("Coverage marker.", system)
        self.assertNotIn("No evidence marker.", system)
        self.assertNotIn("Multiple sources marker.", system)
        prompt = context.write.call_args.args[1]
        self.assertIn("Passages by document", prompt)
        # Ranked passages are numbered 1, 2... in reading order.
        self.assertIn("[1] Graph measures", prompt)
        self.assertIn("[2] Implemented in MATLAB", prompt)
        self.assertNotIn("Introduction to brain networks", prompt)
        # The quote is in passage [2], so the citation moves there.
        self.assertIn('C++" [2].', result.answer)
        self.assertEqual(
            result.summary["quote_citations"], {"moved": 1, "unplaced": 0}
        )
        self.assertIn("best-ranked passages", result.answer)
        self.assertIn("“metadata table C6”", result.answer)
        self.assertEqual(
            result.summary["terms_without_hits"], ["metadata table C6"]
        )
        self.assertEqual(
            [(item["citation"], item["text"]) for item in result.evidence],
            [(2, "Implemented in MATLAB with C++ parts.")],
        )
        plan = context.confirm.call_args.args[0]
        self.assertEqual(plan.quick_label, "Quick answer")
        self.assertIn("No passage mentions", plan.quick_note)

    def test_quick_answer_from_a_note_that_cites_the_page(self) -> None:
        """Answer 250 Q2, whose only note cites page 3 for passage 2."""

        passages = [
            replace(chunk(str(page), text, path="ocr_pages.pdf"),
                    kind="pdf_page", section=f"Page {page}")
            for page, text in (
                (1, "NATIVE PANEL: LARK-01\n\n"
                    "The calibration wavelength is 520 nm."),
                (3, "SCAN PANEL: ORCHID-17\nExposure time: 37 milliseconds."
                    "\nSynthetic test information."),
                (4, "Mixed panel\nMIXED PANEL: IRIS-29\nFrame count: 240."),
            )
        ]
        question = "What is ORCHID-17's exposure time?"
        note = "- ORCHID-17's exposure time is 37 milliseconds"
        context = _quick_context(passages, ["ORCHID-17"])
        context.ask_model = Mock(return_value=f"{note} [3]")
        context.write = Mock(return_value=f"{note[2:]} [2].")
        result = tool.run(
            tool.FactSettings(), ToolRequest(question, question), context
        )
        context.ask_model.assert_called_once()
        self.assertIn("[2] Source: ocr_pages.pdf | Page 3 | Lines 1-3\n",
                      context.ask_model.call_args.args[1])
        self.assertIn(
            f"{note} [2] (source coordinates: citation 2: ocr_pages.pdf | "
            "Page 3 | Lines 1-3)\n", context.write.call_args.args[1],
        )
        self.assertTrue(result.answer.startswith(f"{note[2:]} [2]."))
        self.assertEqual(
            [(item["citation"], item["page"]) for item in result.evidence],
            [(2, 3)],
        )

    def test_answer_that_names_its_citation_keeps_its_evidence(self) -> None:
        """Show the evidence of 130 Q2, which copies the word "citation"."""

        passages = [
            chunk("a", "ALDER uses a 37 ms exposure.", path="paper_a.md"),
            chunk("b", "The ALDER and BIRCH instruments share a maintenance "
                  "interval of 14 days.", path="shared_supplement.md"),
        ]
        question = ("What maintenance interval is reported for ALDER in the "
                    "linked supplement?")
        context = _quick_context(passages, ["ALDER"])
        context.ask_model = Mock(side_effect=[
            "- ALDER uses a 37 ms exposure [1]",
            "- The ALDER and BIRCH instruments share a maintenance interval "
            "of 14 days [2]",
        ])
        context.write = Mock(return_value=(
            "The maintenance interval for ALDER is reported as 14 days in "
            "the linked supplement.\n\nCitation: 2"
        ))
        result = tool.run(
            tool.FactSettings(), ToolRequest(question, question), context
        )
        self.assertIn("\n\nCitation: [2]\n\n*Quick answer", result.answer)
        self.assertEqual(
            [(item["citation"], item["path"].as_posix())
             for item in result.evidence],
            [(2, "shared_supplement.md")],
        )
        self.assertEqual(result.summary["linked_citations"], 1)
        # Another answer to the same notes needs no change.
        context.ask_model.side_effect = [
            "- ALDER uses a 37 ms exposure [1]",
            "- The ALDER and BIRCH instruments share a maintenance interval "
            "of 14 days [2]",
        ]
        context.write.return_value = "It is 14 days [2]."
        result = tool.run(
            tool.FactSettings(), ToolRequest(question, question), context
        )
        self.assertTrue(result.answer.startswith("It is 14 days [2]."))
        self.assertNotIn("linked_citations", result.summary)

    def test_notes_follow_selected_reading_plan(self) -> None:
        """Read exact-term passages or all passages through real notes."""

        passages = [
            chunk("a", "Implemented in MATLAB with C++.", path="a.md"),
            chunk("b", "Additional implementation details.", path="a.md"),
        ]
        question = "How is MATLAB used?"
        for choice, expected_count in ((PLAN_CHOICE_QUICK, 1),
                                       (PLAN_CHOICE_CONTINUE, 2)):
            with self.subTest(choice=choice):
                context = _quick_context(passages, ["MATLAB"])
                context.confirm.return_value = choice
                context.ask_model = Mock(return_value="- MATLAB and C++ [1]")
                result = tool.run(
                    tool.FactSettings(confirmation="always"),
                    ToolRequest(question, question), context,
                )
                context.ask_model.assert_called_once()
                prompt = context.ask_model.call_args.args[1]
                self.assertIn("[1] Implemented in MATLAB", prompt)
                self.assertEqual("[2] Additional implementation" in prompt,
                                 choice == PLAN_CHOICE_CONTINUE)
                self.assertEqual(result.summary["passages_read"],
                                 expected_count)
                self.assertEqual(result.summary["choice"], choice)
                context.write.assert_called_once()
                self.assertIn("- MATLAB and C++ [1]",
                              context.write.call_args.args[1])
                self.assertEqual([e["citation"] for e in result.evidence], [1])

    def _quick(self, texts, question, terms, closest, page=5):
        """Give a quick answer; ``closest`` ranks the passages per query."""

        passages = [chunk(str(number), text, path="a.md")
                    for number, text in enumerate(texts, 1)]
        context = _quick_context(passages, terms)
        context.retrieval_count = page
        context.rank.side_effect = lambda query: [
            HybridResult(1.0, passages[number - 1], ("semantic",))
            for number in closest.get(query, range(1, len(texts) + 1))
        ]
        context.ask_model = Mock(return_value="NOTHING")
        context.write.return_value = "Not stated."
        result = tool.run(
            tool.FactSettings(), ToolRequest(question, question), context,
        )
        read = [number for number, text in enumerate(texts, 1)
                if f"[{number}] {text}" in "".join(
                    call.args[1] for call in context.ask_model.call_args_list)]
        return read, context, result

    def test_quick_answer_reads_closest_to_an_absent_term(self) -> None:
        """150 Q1: the paper words "exposure time" as "37 ms exposure"."""

        texts = ("The authors thank the workshop.",
                 "Images used a 37 ms exposure.",
                 "The acquisition temperature was 22 C.",
                 "Drift was corrected afterwards.")
        read, context, result = self._quick(
            texts, "What exposure time and acquisition temperature are used?",
            ["exposure time", "acquisition temperature"],
            # Passage 3 is read anyway, so it does not use up the page.
            {"exposure time": (3, 2, 4, 1)}, page=1,
        )
        self.assertEqual(read, [2, 3])
        plan = context.confirm.call_args.args[0]
        self.assertEqual(
            (plan.quick_label, plan.quick_items, plan.quick_note),
            ("Quick answer", 2,
             "1 passage mentions “acquisition temperature”; none mentions "
             "“exposure time”, so the 1 closest passage is read too"),
        )
        self.assertEqual(result.summary["terms_without_hits"],
                         ["exposure time"])
        self.assertEqual(result.summary["passages_read"], 2)
        self.assertIn(
            "Quick answer from the 2 passages that mention acquisition "
            "temperature or are closest to “exposure time”;", result.answer)

    def test_absent_terms_take_turns(self) -> None:
        """Two absent terms share one page, and each gets its best match."""

        texts = [f"Passage {number}." for number in range(1, 9)]
        texts[7] = "The laser power is 5 mW."
        question = "What are the laser power, dwell time and pixel size?"
        terms = ["laser power", "dwell time", "pixel size"]
        ranks = {"dwell time": (1, 2, 3, 4, 5), "pixel size": (6, 1, 7, 5, 4)}
        for page, expected in ((5, [1, 2, 3, 6, 7, 8]), (1, [1, 6, 8])):
            with self.subTest(page=page):
                read, context, _ = self._quick(texts, question, terms, ranks,
                                               page)
                self.assertEqual(read, expected)
                self.assertIn(
                    "none mentions “dwell time” or “pixel size”, so the "
                    f"{len(expected) - 1} closest passages are read too",
                    context.confirm.call_args.args[0].quick_note)

    def test_document_names_are_not_absent_terms(self) -> None:
        """130 and 150 name files and linked evidence, not only content."""

        texts = ("The temperature was 22 C.", "Another passage.")
        question = ("What temperature do a.md and its linked supplementary "
                    "evidence report?")
        read, context, result = self._quick(
            texts, question,
            ["a.md", "temperature", "linked supplementary evidence"], {},
        )
        self.assertEqual(read, [1])
        context.rank.assert_called_once_with(question)
        plan = context.confirm.call_args.args[0]
        self.assertEqual(plan.quick_label, "Exact matches only")
        self.assertNotIn("none mentions", plan.quick_note)
        self.assertNotIn("terms_without_hits", result.summary)
        # With an absent term, only terms that occur are said to occur.
        question = question.replace("temperature", "temperature and humidity")
        read, context, result = self._quick(
            texts, question,
            ["a.md", "temperature", "humidity",
             "linked supplementary evidence"], {"humidity": (2, 1)},
        )
        self.assertEqual(read, [1, 2])
        self.assertEqual(
            context.confirm.call_args.args[0].quick_note,
            "1 passage mentions “temperature”; none mentions “humidity”, "
            "so the 1 closest passage is read too")
        self.assertIn("2 passages that mention temperature or are closest "
                      "to “humidity”;", result.answer)

    def test_only_the_answer_receives_project_instructions(self) -> None:
        """Read 130 Q2's files literally; compose only the final answer."""

        question = (
            "What maintenance interval is reported for ALDER in the linked "
            "supplement?"
        )
        context = _quick_context([
            chunk("b", "CALIBRATION means comparing an instrument to a "
                  "reference under stated conditions.", path="background.md"),
            chunk("s", "The ALDER and BIRCH instruments share a maintenance "
                  "interval of 14 days.", path="shared_supplement.md"),
        ], [])
        context.confirm.return_value = PLAN_CHOICE_CONTINUE
        context.ask_model = Mock(side_effect=[
            "- CALIBRATION means comparing an instrument to a reference [1]",
            "- ALDER and BIRCH share a maintenance interval of 14 days [2]",
        ])
        context.write.return_value = "The interval is 14 days [2]."
        literature = project_type("literature")
        context.instruct = InstructionContext(
            literature.system_prompt, "Intent marker.",
        ).compose

        result = tool.run(
            tool.FactSettings(), ToolRequest(question, question), context,
        )

        self.assertEqual(context.ask_model.call_count, 2)
        for call in context.ask_model.call_args_list:
            self.assertTrue(call.args[0].startswith(
                "You read one part of a document for KíLín and take notes."
            ))
            self.assertNotIn(literature.system_prompt, call.args[0])
            self.assertNotIn("Intent marker.", call.args[0])
        self.assertTrue(context.write.call_args.args[0].startswith(
            f"{literature.system_prompt}\n\nIntent marker.\n\n"
        ))
        self.assertNotEqual(result.summary.get("status"), "partial")
        self.assertEqual([e["citation"] for e in result.evidence], [2])

    def _read(self, question, passages, links, related, **options):
        """Read everything; return the files read, the plan and the tool."""

        context = _quick_context(passages, [], links, **options)
        context.confirm.return_value = PLAN_CHOICE_CONTINUE
        context.ask_model = Mock(return_value="NOTHING")
        context.write.return_value = "Not stated."
        result = tool.run(
            tool.FactSettings(related_evidence=related),
            ToolRequest(question, question), context,
        )
        read = "".join(call.args[1]
                       for call in context.ask_model.call_args_list)
        files = {item.path.name for item in passages if item.text in read}
        return files, context, result

    def test_linked_supplement_is_read_with_its_paper(self) -> None:
        """130 Q6 names the paper; the temperature is in the supplement."""

        question = (
            "Using only paper_a.md and its currently linked supplement, "
            "what is stated about acquisition temperature?"
        )
        passages = [
            chunk("a", "ALDER records 120 frames.", path="paper_a.md"),
            chunk("b", "BIRCH records 90 frames.", path="paper_b.md"),
            chunk("s", "Acquisition temperature was 22 C.",
                  path="supplement_a.md"),
        ]
        context = _quick_context(passages, [], (
            ("supplement_a.md", "paper_a.md", "supplement_to"),
        ))
        context.confirm.return_value = PLAN_CHOICE_CONTINUE
        context.ask_model = Mock(side_effect=lambda system, prompt, *_, **__:
                                 "- The temperature was 22 C [2]"
                                 if "22 C" in prompt else "NOTHING")
        context.write.return_value = "It was 22 C [2]."
        result = tool.run(
            tool.FactSettings(related_evidence=("supplement_to",)),
            ToolRequest(question, question), context,
        )
        self.assertEqual(context.ask_model.call_count, 2)
        self.assertEqual(
            context.confirm.call_args.args[0].scope,
            "paper_a.md (named in the question), with linked "
            "supplement_a.md",
        )
        self.assertIn("supplement_a.md (linked to paper_a.md):\n"
                      "- The temperature was 22 C [2]",
                      context.write.call_args.args[1])
        self.assertEqual([item["path"].name for item in result.evidence],
                         ["supplement_a.md"])

    def test_linked_files_follow_the_named_files(self) -> None:
        """Wording does not matter; naming a dependent file is exact."""

        names = ("paper_a.md", "paper_b.md", "supplement_a.md",
                 "shared.md", "note.md", "refs.bib")
        passages = [chunk(name, f"Text of {name}.", path=name)
                    for name in names]
        links = (
            ("supplement_a.md", "paper_a.md", "supplement_to"),
            ("shared.md", "paper_a.md", "supplement_to"),
            ("shared.md", "paper_b.md", "supplement_to"),
            ("note.md", "paper_a.md", "attached_to"),
            # A bibliography is no evidence, however it is linked.
            ("refs.bib", "paper_a.md", "attached_to"),
        )
        followed = ("supplement_to", "attached_to")
        with_a = {"paper_a.md", "supplement_a.md", "shared.md"}
        for question, related, expected in (
            ("What temperature is reported in paper_a.md?", (),
             {"paper_a.md"}),
            ("What temperature is reported in paper_a.md?",
             ("supplement_to",), with_a),
            ("What temperature is reported in paper_a.md?", followed,
             {*with_a, "note.md"}),
            ("What temperature does the paper paper_a.md report?", followed,
             {*with_a, "note.md"}),
            ("What temperatures are in paper_a.md and supplement_a.md?",
             followed, {"paper_a.md", "supplement_a.md"}),
            ("What temperature is reported in shared.md?", followed,
             {"shared.md"}),
            ("Which entries are in refs.bib?", followed, {"refs.bib"}),
            ("What sample size does each paper use?", followed,
             set(names) - {"refs.bib"}),
            ("What sample sizes are reported?", followed, set(names)),
        ):
            with self.subTest(question=question, related=related):
                files, context, _ = self._read(question, passages, links,
                                               related)
                self.assertEqual(files, expected)
                scope = context.confirm.call_args.args[0].scope
                self.assertEqual(
                    "with linked" in scope,
                    "paper_a.md" in question and bool(related)
                    and "and supplement_a.md" not in question,
                )

    def test_answer_prompt_names_what_a_file_is_linked_to(self) -> None:
        """The documents come first; a linked file gets no own answer."""

        passages = [chunk(name, f"Fact in {name}.", path=f"{name}.md")
                    for name in ("SI", "paper_a", "paper_b")]
        links = (("SI.md", "paper_a.md", "supplement_to"),
                 ("SI.md", "paper_b.md", "supplement_to"))
        papers = ["paper_a.md:", "paper_b.md:"]
        supplement = "SI.md (linked to paper_a.md, paper_b.md):"
        for question, expected, together in (
            ("What sample size does each paper use?",
             [*papers, supplement], True),
            # Without a word such as "paper", every file is in scope itself.
            ("What is in the linked supplement?",
             [supplement, *papers], False),
            ("What is reported in paper_b.md?",
             ["paper_b.md:", "SI.md (linked to paper_b.md):"], True),
        ):
            # Read everything, exact matches only, or the ranked passages.
            for choice, terms in ((PLAN_CHOICE_CONTINUE, ()),
                                  (PLAN_CHOICE_QUICK, ("Fact",)),
                                  (PLAN_CHOICE_QUICK, ())):
                with self.subTest(question=question, choice=choice,
                                  terms=terms):
                    asked = " ".join((question, *terms))
                    context = _quick_context(passages, terms, links)
                    context.confirm.return_value = choice
                    context.retrieval_count = 3
                    context.ask_model = Mock(
                        side_effect=lambda system, prompt, *_, **__:
                        f"- A fact [{prompt.split('[', 1)[1][0]}]")
                    tool.run(
                        tool.FactSettings(
                            related_evidence=("supplement_to",)),
                        ToolRequest(asked, asked), context,
                    )
                    prompt = context.write.call_args.args[1]
                    self.assertEqual(
                        "not in an answer of its own" in prompt, together)
                    blocks = prompt.split("\n\n")
                    self.assertEqual(
                        [block.splitlines()[0]
                         for block in blocks[1:1 + len(expected)]], expected)
                    self.assertIn("[1]", blocks[1])

    def test_answer_from_the_paper_alone_keeps_its_prompt(self) -> None:
        """A linked file without a matching passage is not mentioned."""

        question = "What gain is reported in paper_a.md?"
        passages = [chunk("a", "The gain was 4.", path="paper_a.md"),
                    chunk("s", "The stage was cold.", path="SI.md")]
        prompts = []
        for related in ((), ("supplement_to",)):
            context = _quick_context(
                passages, ("gain",), (("SI.md", "paper_a.md",
                                       "supplement_to"),))
            context.confirm.return_value = PLAN_CHOICE_QUICK
            context.ask_model = Mock(return_value="- The gain was 4 [1]")
            tool.run(tool.FactSettings(related_evidence=related),
                     ToolRequest(question, question), context)
            prompts.append(context.write.call_args.args[1])
        self.assertEqual(prompts[0], prompts[1])

    def test_linked_files_do_not_change_how_papers_are_read(self) -> None:
        """Papers keep their passage numbers and stay first in the budget."""

        passages = [chunk(name, f"Fact in {name}.", path=f"{name}.md")
                    for name in ("SI", "paper_a", "paper_b")]
        links = (("SI.md", "paper_a.md", "supplement_to"),)
        for question, extra in (
            ("What sample size does each paper use?", 1),
            ("What is reported in paper_a.md and paper_b.md?", 1),
            ("What is reported in paper_b.md?", 0),
        ):
            with self.subTest(question=question):
                before, after = (
                    [call.args for call in self._read(
                        question, passages, links, related,
                    )[1].ask_model.call_args_list]
                    for related in ((), ("supplement_to",))
                )
                self.assertEqual(after[:len(before)], before)
                self.assertEqual(len(after) - len(before), extra)

    def test_linked_file_without_text_is_reported(self) -> None:
        """An unreadable paper or supplement is a gap, not an absence."""

        links = (("scan.pdf", "paper.pdf", "supplement_to"),)
        question = "What temperature is reported in paper.pdf?"
        for readable, missing in (("paper.pdf", "scan.pdf"),
                                  ("scan.pdf", "paper.pdf")):
            with self.subTest(missing=missing):
                files, context, result = self._read(
                    question, [chunk("a", "Some text.", path=readable)],
                    links, ("supplement_to",),
                    selected=(Path("paper.pdf"), Path("scan.pdf")),
                )
                self.assertEqual(files, {readable})
                self.assertIn(f"No searchable text: {missing}.",
                              result.answer)
                self.assertIn("Do not infer facts or absence",
                              context.write.call_args.args[1])

    def test_project_types_choose_the_linked_files(self) -> None:
        """The packaged default follows nothing; the types opt in."""

        self.assertEqual(tool.FactSettings().related_evidence, ())
        followed = ("supplement_to", "attached_to")
        for name, expected in (("literature", followed),
                               ("reviewing", followed),
                               ("code", ("attached_to",))):
            with self.subTest(name=name):
                intent = project_type(name).intents["fact_finding"]
                settings = intent.tool.settings
                self.assertEqual(settings.related_evidence, expected)
                for policy in tool.source_policies(settings):
                    self.assertEqual(
                        (*policy.related_evidence, *policy.related_lookup),
                        expected)

    def test_empty_notes_activate_no_evidence(self) -> None:
        """A completed read without cited notes is not citable evidence."""

        passages = [chunk("a", "Implemented in MATLAB.", path="a.md")]
        context = _quick_context(passages, ["MATLAB"])
        context.ask_model = Mock(return_value="NOTHING")
        context.write.return_value = "Not found in the examined text."
        context.instruct = InstructionContext(conditional=(
            ("evidence_available", "Evidence marker."),
            ("evidence_unavailable", "No evidence marker."),
            ("incomplete_coverage", "Coverage marker."),
        )).compose
        result = tool.run(
            tool.FactSettings(), ToolRequest("MATLAB?", "MATLAB?"), context,
        )
        self.assertEqual(result.summary["passages_read"], 1)
        system, prompt, _ = context.write.call_args.args
        self.assertIn("No evidence marker.", system)
        self.assertNotIn("Evidence marker.", system)
        self.assertIn("Coverage marker.", system)
        self.assertNotRegex(system + prompt, r"\[\d+\]")
        self.assertFalse(result.evidence)

    def test_quick_plan_estimates_optional_extra_page(self) -> None:
        """Show a worst-case passage count before the user confirms."""

        passages = [
            chunk(str(i), f"Passage number {i}", path="paper.md")
            for i in range(5)
        ]
        context = _quick_context(passages, [])
        context.retrieval_count = 2
        context.ask_check = Mock(return_value="yes")
        tool.run(
            tool.FactSettings(), ToolRequest("Which?", "Which?"),
            context,
        )
        plan = context.confirm.call_args.args[0]
        self.assertEqual(plan.quick_items, 4)
        self.assertIn("up to 4 passages", plan.quick_note)
        self.assertGreater(plan.quick_seconds, 0)
        context.ask_check.assert_called_once()

    def test_quick_search_zero_disables_check(self) -> None:
        """One extra page is a default, not a mandatory model call."""

        passages = [
            chunk(str(i), f"Passage number {i}", path="paper.md")
            for i in range(5)
        ]
        context = _quick_context(passages, [])
        context.ask_check = Mock(return_value="no")
        result = tool.run(
            tool.FactSettings(extra_searches=0),
            ToolRequest("Which?", "Which?"), context,
        )
        context.ask_check.assert_not_called()
        self.assertEqual(result.summary["extra_searches"], 0)
        self.assertEqual(context.confirm.call_args.args[0].quick_items, 2)

    def test_quick_answer_reads_further_when_not_enough(self) -> None:
        """Add the next-ranked passages when the router says no.

        """

        passages = [
            chunk("a", "Introduction to brain networks.", path="a.md"),
            chunk("b", "Graph measures and statistics.", path="a.md"),
            chunk("c", "Implemented in MATLAB with C++ parts.", path="a.md"),
        ]
        question = "Which languages are used?"
        context = _quick_context(passages, [])
        context.retrieval_count = 1
        context.ask_check = Mock(return_value="No.")

        result = tool.run(
            tool.FactSettings(), ToolRequest(question, question), context
        )

        prompt = context.write.call_args.args[1]
        self.assertIn("[1] Graph measures", prompt)
        self.assertIn("[2] Implemented in MATLAB", prompt)
        self.assertEqual(result.summary["extra_searches"], 1)
        check = context.ask_check.call_args.args[1]
        self.assertIn("not the whole documents", check)
        self.assertIn("[1] Implemented in MATLAB", check)
        self.assertNotIn("Graph measures", check)
        context.ask_router.assert_called_once()  # Only to name terms.


if __name__ == "__main__":
    unittest.main()
