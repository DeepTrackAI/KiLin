"""Test that a project report keeps only what its documents say.

Check citations, quotes, table values and names in full runs with a
stand-in model.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import unittest

from tests.kilin.tools._shared._support import chunk
from tests.kilin.tools.project_summary._support import (
    PAPERS,
    ProjectReportFixture,
    _model,
)


class TestCitations(ProjectReportFixture):

    def test_complete_requires_source_supported_statements(self) -> None:
        report_template = """---
title: Lab Overview
description: A verified project report.
max_words: 200
scope: project
---

**Documents:** {documents}

## Findings (3-60 words)

What the documents report.
"""
        (self.templates / "lab_overview.md").write_text(report_template)
        self.chunks = [chunk(
            "a", "The measured change was -5%. The sample had 40 images.",
            path="a.md",
        )]

        for statement, complete, problem in (
            ("The measured change was -5% [1].", True, ""),
            ("The measured change was +5% [1].", False, "Value +5%"),
            (
                "The sample had 40 images [1]. The secret dataset "
                "contained 999 million samples.",
                False, "Uncited statement",
            ),
            (
                "The sample had 40 images [1]; the secret dataset "
                "contained 999 million samples.",
                False, "Uncited statement",
            ),
        ):
            with self.subTest(statement=statement):
                def model(system, prompt, tokens):
                    if "Document [1]" in prompt:
                        return "NOTE 1: The sample had 40 images."
                    if "Section: Findings" in prompt:
                        return statement
                    raise AssertionError(prompt)

                result, _ = self._run(
                    model=model, repair_attempts=0
                )
                saved = (
                    self.root / result.summary["report"]
                ).read_text(encoding="utf-8")
                self.assertIs(result.summary["valid"], complete)
                self.assertEqual(
                    result.summary["status"],
                    "complete" if complete else "partial",
                )
                if problem:
                    self.assertIn(problem, saved)
                    self.assertIn("**Check**", saved)
                    self.assertIn("> **Partial report:**", saved)
                else:
                    self.assertNotIn("**Check**", saved)
                    self.assertNotIn("> **Partial report:**", saved)

    def test_negative_report_stays_partial_without_clear_absence(
        self,
    ) -> None:
        (self.templates / "lab_overview.md").write_text("""---
title: Lab Overview
description: A single-model classification report.
max_words: 100
scope: project
---

**Documents:** {documents}

## Models (per document)

When: the document trains a deep-learning model.
Do: name the model.
""")
        for quote, complete in (
            ("We did not fail to train a deep-learning model.", False),
            ("The model was not trained on labeled data.", False),
            ("Not all documents trained a deep-learning model.", False),
            ("We did not train all deep-learning models.", False),
            ("We did not train a deep-learning model but later trained one.",
             False),
            ("We did not train any deep-learning model.", True),
        ):
            with self.subTest(quote=quote):
                self.chunks = [chunk("a", quote, path="a.md")]

                def model(system, prompt, tokens):
                    if "Document [1]" in prompt:
                        return f"CHECK A: NO\nQUOTE A: {quote}"
                    raise AssertionError(prompt)

                result, _ = self._run(
                    model=model, repair_attempts=0,
                )
                saved = (
                    self.root / result.summary["report"]
                ).read_text(encoding="utf-8")
                self.assertIs(result.summary["valid"], complete)
                self.assertEqual(
                    result.summary["status"],
                    "complete" if complete else "partial",
                )
                if complete:
                    self.assertEqual(result.summary["uncertain_checks"], [])
                    self.assertIn("None of the 1 documents", saved)
                    self.assertNotIn("**Partial report:**", saved)
                else:
                    self.assertEqual(
                        result.summary["uncertain_checks"][0]["document"],
                        1,
                    )
                    self.assertIn("> **Partial report:**", saved)
                    self.assertIn(
                        "No confirmed matches in 1 document.", saved,
                    )
                    self.assertIn("Unclear: [1]", saved)
                    self.assertIn(
                        "the quoted text does not clearly say no", saved,
                    )
                    self.assertNotIn("None of the 1 documents", saved)

    def test_shared_citations_validate_each_assertion(self) -> None:
        (self.templates / "lab_overview.md").write_text("""---
title: Lab Overview
description: A project report with shared citations.
max_words: 200
scope: project
---

**Documents:** {documents}

## Findings (3-60 words)

Compare the documents, with citations.
""")
        cases = (
            (
                "Study A enrolled 40 patients, while Study B enrolled "
                "20 patients [1, 2].",
                ("Study A enrolled 40 patients.",
                 "Study B enrolled 20 patients."),
                True,
            ),
            (
                "Study A enrolled 40 patients, while Study B enrolled "
                "20 patients [1, 2].",
                ("Study A enrolled 40 patients.",
                 "Study B enrolled 99 patients."),
                False,
            ),
            (
                "Study A measured +5%, and Study B measured -5% [1, 2].",
                ("Study A measured -5%.", "Study B measured +5%."),
                False,
            ),
            (
                "Both studies enrolled 40 patients [1, 2].",
                ("Study A enrolled 40 patients.",
                 "Study B enrolled 20 patients."),
                False,
            ),
            (
                "The papers describe brain graph methods, and show a "
                "guaranteed cure for a rare disease [1, 2].",
                ("Brain graph methods support connectivity research.",
                 "Rare disease genetics remains under investigation."),
                False,
            ),
        )
        for claim, sources, complete in cases:
            with self.subTest(claim=claim, sources=sources):
                self.chunks = [
                    chunk("a", sources[0], path="a.md"),
                    chunk("b", sources[1], path="b.md"),
                ]

                def model(system, prompt, tokens):
                    if "Document [1]" in prompt:
                        return f"NOTE 1: {sources[0]}"
                    if "Document [2]" in prompt:
                        return f"NOTE 1: {sources[1]}"
                    if "Section: Findings" in prompt:
                        return claim
                    raise AssertionError(prompt)

                result, _ = self._run(model=model, repair_attempts=0)
                saved = (
                    self.root / result.summary["report"]
                ).read_text(encoding="utf-8")
                self.assertIs(result.summary["valid"], complete)
                self.assertEqual(
                    result.summary["status"],
                    "complete" if complete else "partial",
                )
                if complete:
                    self.assertNotIn("**Check**", saved)
                    self.assertNotIn("**Partial report:**", saved)
                else:
                    self.assertIn("**Check**", saved)
                    self.assertTrue(any(
                        problem in saved for problem in (
                            "Shared citation", "shared citation",
                            "Value 40 cited",
                        )
                    ))
                    self.assertIn("**Partial report:**", saved)

    def test_citations_are_repaired_or_removed(self) -> None:
        def model(system, prompt, tokens):
            if "Section: Themes" in prompt:
                return "Networks are studied [n1], and plants [n3]."
            if "has a problem" in prompt:
                return "Networks are studied [1, 3], and plants [2]."
            return _model(system, prompt, tokens)
        result, context = self._run(model=model)
        report = (
            self.root / result.summary["report"]
        ).read_text(encoding="utf-8")
        self.assertIn("## Themes\n\nNetworks are studied [1, 3], and "
                      "plants [2].", report)
        fix = next(c.args[1] for c in context.ask_model.call_args_list
                   if "has a problem" in c.args[1])
        self.assertIn("[n1], [n3]", fix)
        # The synthetic claim about plants is absent from both sources.
        self.assertFalse(result.summary["valid"])
        self.assertIn("source passages", result.answer)

        def stubborn(system, prompt, tokens):
            if "Section: Themes" in prompt or "has a problem" in prompt:
                return "Document 1 studies networks [n1] and plants [2]."
            return _model(system, prompt, tokens)
        result, _ = self._run(model=stubborn)
        report = (
            self.root / result.summary["report"]
        ).read_text(encoding="utf-8")
        # "Document 1" is written as a citation; the bad bracket removed.
        self.assertIn("## Themes\n\n[1] studies networks and plants [2].",
                      report)
        self.assertIn("Themes: 1 citation was removed, because it belongs to "
                      "no document.", result.answer)
        # The check is saved with the report, before the documents.
        self.assertIn(
            "---\n\n**Check**\n\n- Themes: 1 citation was removed,", report,
        )
        self.assertIn("source passages", report)
        self.assertNotIn("names documents in the text", result.answer)
        self.assertFalse(result.summary["valid"])

    def test_citation_of_the_wrong_document_is_repaired(self) -> None:
        def model(system, prompt, tokens):
            if "Section: Themes" in prompt:
                return ("U-Net models segment nuclei [1], and transformers "
                        "classify cells [2].")
            if "has a problem" in prompt:
                return ("U-Net models segment nuclei [1], and ResNet "
                        "classifiers use private data [3].")
            return _model(system, prompt, tokens)
        result, context = self._run(model=model)
        fix = next(c.args[1] for c in context.ask_model.call_args_list
                   if "has a problem" in c.args[1])
        self.assertIn("“and transformers classify cells” cites [2] "
                      "without a recognizable anchor", fix)
        report = (
            self.root / result.summary["report"]
        ).read_text(encoding="utf-8")
        self.assertIn("ResNet classifiers use private data [3].", report)

    def test_evidence_excerpt_follows_checked_original_quote(self) -> None:
        self.chunks = [
            chunk("first", "Introduction with no dataset details.",
                  path="a.md", line=1),
            chunk("second", PAPERS["a.md"], path="a.md", line=20),
        ]
        result, _ = self._run()
        self.assertEqual(len(result.evidence), 1)
        self.assertEqual(result.evidence[0]["start_line"], 20)
        self.assertIn("public BBBC dataset", result.evidence[0]["text"])

    def test_summary_is_confirmed_by_the_whole_file(self) -> None:
        """Check what was copied from the source card with the document.

        The card covers passages that did not fit the excerpt. Its summary is
        cited to the passage that supports it.

        """

        def model(system, prompt, tokens):
            if "Document [1]" in prompt:
                self.assertNotIn("Paper A.", prompt)
                return (
                    "NOTE 1: NONE\nCHECK A: UNCLEAR\nCHECK B: YES\n"
                    "QUOTE B: The study trained a U-Net on 40 public images\n"
                    "VALUE B1 Dataset: 40 public images of the BBBC dataset, "
                    "covering diverse patient populations\n"
                    "VALUE B2 Size: 999 million images\n"
                )
            return _model(system, prompt, tokens)

        self.chunks = [
            chunk("first", "Introduction with no details.", path="a.md",
                  line=1),
            chunk("second", PAPERS["a.md"], path="a.md", line=20),
        ]
        result, _ = self._run(model=model, document_tokens=25)
        report = (
            self.root / result.summary["report"]
        ).read_text(encoding="utf-8")
        self.assertIn(
            "| Study A [1] | 40 public images of the BBBC dataset\u2026 | "
            "*not confirmed* |", report,
        )
        self.assertIn(
            "[1] Datasets (not confirmed by the document: Size)", report
        )
        self.assertFalse(result.summary["valid"])
        # This passage was not supplied, so that it is no evidence.
        self.assertEqual([e["start_line"] for e in result.evidence], [1])
        result, _ = self._run(model=lambda *args: model(
            args[0], args[1].replace("Paper A.", ""), args[2]
        ))
        self.assertEqual([e["start_line"] for e in result.evidence], [20])

    def test_fabricated_table_values_are_never_published_as_valid(
        self,
    ) -> None:
        def model(system, prompt, tokens):
            if "Document [1]" in prompt:
                return (
                    "NOTE 1: U-Net on BBBC.\n"
                    "CHECK A: YES\nQUOTE A: trained a U-Net\n"
                    "ENTRY A: U-Net\nCHECK B: YES\n"
                    "QUOTE B: public BBBC dataset\n"
                    "VALUE B1 Dataset: FraudData\n"
                    "VALUE B2 Size: 999 million images"
                )
            return _model(system, prompt, tokens)

        result, _ = self._run(model=model)
        report = (
            self.root / result.summary["report"]
        ).read_text(encoding="utf-8")
        self.assertFalse(result.summary["valid"])
        self.assertEqual(result.summary["status"], "partial")
        self.assertNotIn("FraudData", report)
        self.assertNotIn("999 million", report)
        self.assertIn("no value is confirmed by the document: Dataset, Size",
                      report)
        self.assertTrue(any(
            item["document"] == 1 and item["section"] == "Datasets"
            for item in result.summary["uncertain_checks"]
        ))

    def test_fabricated_model_name_is_not_published(self) -> None:
        def model(system, prompt, tokens):
            if "Document [1]" in prompt:
                return (
                    "NOTE 1: U-Net on BBBC.\n"
                    "CHECK A: YES\nQUOTE A: trained a U-Net\n"
                    "ENTRY A: FraudNet\n"
                    "CHECK B: YES\nQUOTE B: public BBBC dataset\n"
                    "VALUE B1 Dataset: BBBC\nVALUE B2 Size: 40 images"
                )
            return _model(system, prompt, tokens)

        result, _ = self._run(model=model)
        report = (
            self.root / result.summary["report"]
        ).read_text(encoding="utf-8")
        self.assertFalse(result.summary["valid"])
        self.assertNotIn("FraudNet", report)
        self.assertIn("the wording of the entry is not in the document",
                      report)

    def test_unverified_numeric_citation_is_visible_and_partial(self) -> None:
        def model(system, prompt, tokens):
            if "Section: Themes" in prompt or "has a problem" in prompt:
                return "BBBC includes 999 million images [1]."
            return _model(system, prompt, tokens)

        result, _ = self._run(model=model)
        report = (
            self.root / result.summary["report"]
        ).read_text(encoding="utf-8")
        self.assertFalse(result.summary["valid"])
        self.assertIn("Value 999 cited as [1]", report)
        self.assertIn("**Check**", report)

    def test_source_citation_not_verified_by_generated_notes(self) -> None:
        def model(system, prompt, tokens):
            if "Document [1]" in prompt:
                return (
                    "NOTE 1: Quantum photonic systems are investigated.\n"
                    "CHECK A: NO\nCHECK B: NO"
                )
            if "Section: Themes" in prompt or "has a problem" in prompt:
                return "Quantum photonic systems are investigated [1]."
            return _model(system, prompt, tokens)

        result, _ = self._run(model=model)
        report = (
            self.root / result.summary["report"]
        ).read_text(encoding="utf-8")
        self.assertFalse(result.summary["valid"])
        self.assertIn("without a recognizable anchor", report)


if __name__ == "__main__":
    unittest.main()
