"""Test which linked files the fact search reads with a document.

Check supplements and attached files of the documents that a question
names, and how the answer tells them apart.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
import unittest
from unittest.mock import Mock

from kilin.project_type import project_type
from kilin.tools import ToolRequest, find_fact as tool
from kilin.tools._shared.planning import (
    PLAN_CHOICE_CONTINUE,
    PLAN_CHOICE_QUICK,
)
from tests.kilin.tools._shared._support import chunk
from tests.kilin.tools.find_fact._support import _quick_context


class TestLinkedFiles(unittest.TestCase):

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


if __name__ == "__main__":
    unittest.main()
