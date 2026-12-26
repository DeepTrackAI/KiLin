"""Test the reference_check tool package without live model backends.

Check configuration, registration and intent, and full runs on a small
Markdown project with a stand-in answering model.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import fields
from pathlib import Path
import unittest

from kilin.project_type import project_type
from kilin.tools import reference_check as tool
from kilin.tools._registry import TOOL_REFERENCE_CHECK
from kilin.tools.reference_check import _configuration as config
from tests.kilin.tools._contract_support import (
    assert_packaged_defaults,
    assert_registry_entry,
)
from tests.kilin.tools._shared._support import chunk
from tests.kilin.tools.reference_check._support import (
    PAPER,
    BRAPH,
    ReferenceCheckFixture,
)


# The same paper in an author-year style, with an alphabetical list.
AUTHOR_YEAR_PAPER = """Introduction
Brain networks can be analysed with graph theory (Sporns 2005). Software
such as BRAPH implements these measures (Mijalkov et al., 2017; Chang et
al., 2025). Deep learning helps too (LeCun et al., 2015).
Methods
We followed the protocol of Mijalkov et al. (2017). Others disagree (Gray
and Doe 2019).
References
Chang, Y.-W., Tiunn, I., & Zufiria, B. (2025). BRAPH 2: a flexible
framework for network analyses in neurosciences. bioRxiv, 1, 2.
LeCun, Y., Bengio, Y., & Hinton, G. (2015). Deep learning. Nature, 521,
436–444.
Mijalkov, M., Kakaei, E., & Pereira, J. B. (2017). BRAPH: A graph theory
software for the analysis of brain connectivity. PLoS ONE, 12, e0178798.
Never, C. (2020). A reference the text does not cite at all. Cell, 1, 2.
Sporns, O. (2005). The human connectome: a structural description. PLoS
Comput. Biol., 1, e42.
"""


class TestReferenceCheckPackage(unittest.TestCase):
    """Configuration, registry and intent."""

    def test_registry_uses_package_entry_points(self) -> None:
        assert_registry_entry(
            self, "reference_check", tool, non_followup=True
        )

    def test_packaged_defaults_are_documented(self) -> None:
        data = assert_packaged_defaults(
            self, tool, tool.ReferenceCheckSettings, check_values=False,
        )
        self.assertEqual(
            config.REFERENCE_LAYOUT.max_characters,
            data["REFERENCES"]["REFERENCE_CHARACTERS"],
        )
        self.assertEqual(
            config.MATCH_RULES.common_words,
            frozenset(data["MATCHING"]["COMMON_WORDS"]),
        )

    def test_verdict_tokens_inherit_session_by_default(self) -> None:
        """An omitted limit never imposes the historical 250-token cap."""

        settings = tool.parse_settings({}, "test")
        self.assertNotIn("answer_tokens", {f.name for f in fields(settings)})
        for obsolete in (None, 4096, 0, -1, "250", False, 131073):
            with self.subTest(value=obsolete):
                with self.assertRaisesRegex(ValueError, "unknown settings"):
                    tool.parse_settings({"answer_tokens": obsolete}, "test")

    def test_invalid_project_type_settings(self) -> None:
        for values in (
            {"max_listed": 0}, {"unknown": 1}, {"verify": "yes"},
            {"passages": 0}, {"confirmation": "sometimes"},
        ):
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    tool.parse_settings(values, "example")

    def test_literature_intent_uses_the_tool(self) -> None:
        literature = project_type("literature")
        intent = literature.intents["reference_check"]
        self.assertEqual(intent.tool.name, TOOL_REFERENCE_CHECK)


class TestReferenceCheckRun(ReferenceCheckFixture):
    """Reports and answers of full runs on a small Markdown project."""

    def test_report_and_answer(self) -> None:
        result, context = self._run((Path("paper.md"), "named", False))
        summary = result.summary
        self.assertEqual(summary["references"], 5)
        self.assertEqual(summary["numbers_printed"], 5)
        self.assertEqual(
            (summary["found"], summary["probable"], summary["missing"]),
            (1, 1, 3),
        )
        self.assertEqual(summary["citation_style"], "brackets")
        self.assertEqual(summary["uncited"], [5])
        self.assertIn("**2.** Mijalkov", result.answer)
        self.assertIn("→ `braph.md`", result.answer)
        self.assertIn("another version", result.answer)
        # One missing reference is listed, the others counted.
        self.assertIn("… and 2 more", result.answer)
        self.assertIn("Never cited in the text: 5", result.answer)
        self.assertNotIn("[2]", result.answer)
        context.done.assert_called_once()

        report = (self.root / summary["report"]).read_text(encoding="utf-8")
        self.assertTrue(report.startswith("# Reference check: paper.md"))
        section = report[report.index("### 2."):report.index("### 3.")]
        self.assertIn(
            "`braph.md` (found: first page and first author)", section
        )
        self.assertIn(
            "Software such as BRAPH implements these "
            "measures **⁽²,³⁾**.",
            section,
        )
        self.assertIn("We followed the protocol of **⁽²⁾**.", section)
        self.assertIn("not found in the text", report)

    def test_old_model_call_limit_is_rejected(self) -> None:
        """The renamed setting must not silently acquire two meanings."""

        with self.assertRaisesRegex(ValueError, "unknown settings"):
            tool.parse_settings({"max_model_calls": 1}, "test")
        self.assertEqual(
            tool.parse_settings(
                {"max_checked_claims": 1}, "test"
            ).max_checked_claims, 1,
        )

    def test_written_only_citations_are_reported(self) -> None:
        paper = (
            PAPER.replace("[1]", "Ref. 1")
            .replace("[2, 3]", "refs. 2,3")
            .replace("[4]", "Ref. 4")
            .replace("[2]", "Ref. 2")
        )
        self.chunks[0] = chunk("p1", paper, path="paper.md")
        result, _ = self._run(
            (Path("paper.md"), "named", False), verify=False
        )
        self.assertEqual(result.summary["citation_style"], "written")
        self.assertEqual(result.summary["uncited"], [5])
        self.assertIn("written-out citations", result.answer)

    def test_author_year_citations(self) -> None:
        self.chunks[0] = chunk("p1", AUTHOR_YEAR_PAPER, path="paper.md")
        result, context = self._run(
            (Path("paper.md"), "named", False), max_listed=5
        )
        summary = result.summary
        self.assertEqual(summary["references"], 5)
        self.assertEqual(summary["numbers_printed"], 0)
        self.assertEqual(summary["citation_style"], "author_year")
        self.assertEqual(summary["uncited"], [4])
        self.assertEqual(summary["unresolved"], ["Gray and Doe, 2019"])
        self.assertIn("author-year citations in the text", result.answer)
        self.assertIn("unnumbered, numbered in list order", result.answer)
        self.assertIn("cite 4 of them", result.answer)
        self.assertIn("Never cited in the text: 4", result.answer)
        self.assertIn(
            "Cited but not in the reference list: Gray and Doe, 2019",
            result.answer,
        )
        # The model sees the citation as printed, with its numbers.
        prompt = next(
            call.args[1] for call in context.ask_model.call_args_list
            if "citing reference [3]" in call.args[1]
        )
        self.assertIn(
            "(Mijalkov et al., 2017; Chang et al., 2025) [3,1]", prompt
        )
        report = (self.root / summary["report"]).read_text(encoding="utf-8")
        section = report[report.index("### 3."):report.index("### 4.")]
        self.assertIn("**Mijalkov et al. (2017)**", section)
        self.assertIn(
            "**(Mijalkov et al., 2017; Chang et al., 2025)**", section
        )

    def test_answer_has_no_bracketed_numbers(self) -> None:
        self.chunks[1] = chunk(
            "b1", BRAPH + "Earlier toolboxes [20, 21] exist.\n",
            path="braph.md",
        )
        result, _ = self._run(
            (Path("paper.md"), "named", False), max_listed=5
        )
        answer = result.answer.replace("[1]", "")
        self.assertNotRegex(answer, r"\[\d")
        self.assertNotIn("\\[", answer)
        self.assertIn("**3 claims checked:** 2 partly supported · 1 not "
                      "supported", result.answer)

    def test_cancelled_choice(self) -> None:
        result, context = self._run("Name the paper to check.")
        self.assertEqual(result.answer, "Name the paper to check.")
        self.assertEqual(result.summary, {"name": "reference_check"})
        context.done.assert_called_once()


if __name__ == "__main__":
    unittest.main()
