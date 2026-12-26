"""Unit tests for reading each document of a project report.

Check how documents are chosen and excerpted, the map prompt, and how the
model's notes and per-document checks are parsed and checked.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import unittest

from kilin.chunking import Chunk
from kilin.source_views import SourceScope
from kilin.tools._contract import require_source_services
from kilin.tools.project_summary.tool import (
    ProjectSummarySettings, SHIPPED_TEMPLATES_DIR, source_policies,
)

from kilin.tools._shared.report_templates import (
    TemplateRules,
    parse_template,
)
from kilin.tools.project_summary._documents import (
    ProjectDocument,
    prepare_excerpt,
    group_documents,
    query_words,
)
from kilin.tools.project_summary._mapping import (
    CHECK_NO,
    CHECK_NOT_FOUND,
    CHECK_UNCLEAR,
    CHECK_YES,
    map_prompt,
    parse_notes,
    per_document_sections,
    quote_found,
    template_texts,
)
from kilin.tools.project_summary._reduce import per_document_markdown
from tests.kilin.tools._shared._support import bind_sources, chunk

TEMPLATE = parse_template("""---
title: Lab Overview
description: What our papers say together.
max_words: 300
scope: project
---

**Documents:** {documents}

## Main Themes (40-60 words)

The themes the documents share.

## Models (per document)

When: the document trains a deep-learning model.
Do: name the architecture (max 5 words).

## Datasets (per document, table)

When: the document uses a public dataset.
Do: | Dataset | Size |
""", "lab_overview", TemplateRules(0.1, 50))
EXCERPT = (
    "We trained a U-Net on 40 annotated images from the public\n"
    "BBBC dataset."
)


def _documents(chunks, card=None, scope=SourceScope()):
    """Bind the current report policy to model-free source fixtures."""

    context = SimpleNamespace(chunks=chunks, card=card)
    bind_sources(context)
    policy = source_policies(ProjectSummarySettings())[0]
    services = require_source_services(context, policy, scope)
    return group_documents(services, card_limit=len(chunks))


class TestDocuments(unittest.TestCase):

    def setUp(self) -> None:
        self.chunks = [
            chunk("b2", "Results: the networks segment nuclei well.",
                  path="b.pdf", line=20),
            chunk("a1", "Title A. Abstract.", path="a.pdf", line=1),
            chunk("b1", "Title B. Abstract.", path="b.pdf", line=1),
            chunk("b3", "Datasets: we used the public BBBC dataset.",
                  path="b.pdf", line=40),
            chunk("b4", "Acknowledgements and funding.", path="b.pdf",
                  line=60),
        ]

    def test_numbered_with_cards(self) -> None:
        def card(path):
            return {"title": "Study B", "aim": "Segment nuclei."} if (
                path == Path("b.pdf")) else None
        documents = _documents(self.chunks, card)
        self.assertEqual(
            [(d.number, d.path.name, d.title) for d in documents],
            [(1, "a.pdf", "a.pdf"), (2, "b.pdf", "Study B")],
        )
        self.assertEqual([c.start_line for c in documents[1].passages],
                         [1, 20, 40, 60])
        only = _documents(
            self.chunks, scope=SourceScope("restricted", (Path("b.pdf"),)),
        )
        self.assertEqual([(d.number, d.title) for d in only],
                         [(1, "b.pdf")])

    def test_notebook_cells_are_ordered_before_cell_local_lines(
        self,
    ) -> None:
        passages = [
            Chunk("a", Path("notes.ipynb"), "Cell one opening", 1, 1,
                  "python", None, None, 1),
            Chunk("b", Path("notes.ipynb"), "Cell one end", 40, 40,
                  "python", None, None, 1),
            Chunk("c", Path("notes.ipynb"), "Cell two opening", 1, 1,
                  "python", None, None, 2),
        ]
        document = _documents(list(reversed(passages)))[0]
        self.assertEqual(
            [item.text for item in document.passages],
            [item.text for item in passages],
        )
        excerpt = prepare_excerpt(document, {"opening"}, 1000)
        self.assertLess(excerpt.text.index("Cell one end"),
                        excerpt.text.index("Cell two opening"))
        self.assertEqual(excerpt.passages, tuple(passages))

    def test_pdf_pages_are_ordered_before_page_local_lines(self) -> None:
        first = Chunk("p1", Path("paper.pdf"), "Page one conclusion", 40,
                      40, "pdf", None, "Page 1")
        second = Chunk("p2", Path("paper.pdf"), "Page two opening", 1,
                       1, "pdf", None, "Page 2")
        document = _documents([second, first])[0]
        self.assertEqual(document.passages, (first, second))
        excerpt = prepare_excerpt(document, set(), 1000)
        self.assertLess(excerpt.text.index("Page one conclusion"),
                        excerpt.text.index("Page two opening"))
        self.assertEqual(excerpt.passages, (first, second))

    def test_excerpt(self) -> None:
        def card(path):
            return {"title": "Study B", "aim": "Segment nuclei."}
        document = _documents(self.chunks, card)[1]
        words = query_words(["Datasets", "the public dataset used"])
        excerpt = prepare_excerpt(document, words, 1000)
        self.assertTrue(excerpt.text.startswith(
            "From the document's card:\nTitle: Study B\nAim: Segment "
            "nuclei."
        ))
        self.assertIn("Title B. Abstract.", excerpt.text)
        self.assertIn("the public BBBC dataset", excerpt.text)
        self.assertNotIn("Acknowledgements", excerpt.text)
        self.assertEqual(excerpt.passages, document.passages[:3])
        # The opening comes first even when the budget is small.
        small = prepare_excerpt(document, words, 20)
        self.assertIn("Title B. Abstract.", small.text)
        self.assertNotIn("Datasets: we used", small.text)
        self.assertEqual(small.passages, document.passages[:1])


class TestMapping(unittest.TestCase):

    def test_prompt(self) -> None:
        document = _documents(
            [chunk("a", EXCERPT, path="a.pdf")], None
        )[0]
        system, user = map_prompt(TEMPLATE, document, EXCERPT)
        self.assertIn("Use only the excerpt", system)
        for part in (
            "Report: Lab Overview — What our papers say together.",
            "Document [1]: a.pdf",
            "1. Main Themes: The themes the documents share.",
            "A. Does the document meet this: the document trains a "
            "deep-learning model. If yes, write: name the architecture "
            "(at most 5 words).",
            "B. Does the document meet this: the document uses a public "
            "dataset. If yes, write: the document's Dataset, Size, one per "
            "VALUE line",
            "VALUE B1 Dataset: <for YES only: the document's dataset>",
            "VALUE B2 Size: <for YES only: the document's size>",
            "NOTE 1: <facts, or NONE>", "CHECK B: YES, NO or UNCLEAR",
        ):
            with self.subTest(part=part):
                self.assertIn(part, user)
        self.assertNotIn("Documents", user.split("Topics")[1])
        self.assertTrue(any("Datasets" in t for t in
                            template_texts(TEMPLATE)))

    def test_parse(self) -> None:
        notes = parse_notes(
            "NOTE 1: Segmentation of nuclei with deep learning.\n"
            "CHECK A: YES\nQUOTE A: “trained a U-Net”\n"
            "ENTRY A: U-Net with five levels and skip connections\n"
            "CHECK B: Yes.\nQUOTE B: the public ... BBBC dataset\n"
            "ENTRY B: BBBC | 40 annotated images\n",
            TEMPLATE, 3, EXCERPT +
            "\nThe U-Net with five levels and skip connections was used.",
        )
        self.assertEqual(notes.number, 3)
        self.assertEqual(notes.notes, {
            "Main Themes": "Segmentation of nuclei with deep learning."
        })
        model, data = notes.checks["Models"], notes.checks["Datasets"]
        self.assertEqual((model.answer, model.entry),
                         (CHECK_YES, "U-Net with five levels and…"))
        self.assertEqual(data.cells, ("BBBC", "40 annotated images"))

    def test_table_values(self) -> None:
        for reply, answer, cells in (
            ("VALUE B1 Dataset: BBBC\nVALUE B2 Size: 40 annotated images",
             CHECK_YES, ("BBBC", "40 annotated images")),
            ("VALUE B1: Dataset: BBBC\nVALUE B2 Size: **Size:** 40",
             CHECK_YES, ("BBBC", "40")),
            ("VALUE B1 Dataset: BBBC", CHECK_YES, ("BBBC", "not reported")),
            # The header echoed instead of values.
            ("ENTRY B: Dataset | Size", CHECK_UNCLEAR, ()),
            ("VALUE B1 Dataset: Dataset\nVALUE B2 Size: NONE",
             CHECK_UNCLEAR, ()),
        ):
            with self.subTest(reply=reply):
                check = parse_notes(
                    "CHECK B: YES\nQUOTE B: the public\n" + reply,
                    TEMPLATE, 1, EXCERPT,
                ).checks["Datasets"]
                self.assertEqual((check.answer, check.cells),
                                 (answer, cells))
                if answer == CHECK_UNCLEAR:
                    self.assertEqual(check.why, "no values were written")

    def test_checks_need_evidence(self) -> None:
        for reply, why in (
            ("CHECK A: YES\nQUOTE A: we trained a ResNet\nENTRY A: ResNet",
             "the quoted words are not in the document"),
            ("CHECK A: YES\nQUOTE A: trained a U-Net\nENTRY A: NONE",
             "no entry was written"),
            ("CHECK A: maybe", "no answer"),
            ("", "no answer"),
        ):
            with self.subTest(reply=reply):
                check = parse_notes(reply, TEMPLATE, 1, EXCERPT)
                self.assertEqual(check.checks["Models"].answer,
                                 CHECK_UNCLEAR)
                self.assertEqual(check.checks["Models"].why, why)
        check = parse_notes("NOTE 1: NONE\nCHECK A: NO\nQUOTE A: x",
                            TEMPLATE, 1, EXCERPT)
        self.assertEqual(check.notes, {})
        self.assertEqual(check.checks["Models"].answer, CHECK_NOT_FOUND)
        self.assertEqual(check.checks["Models"].why, "")
        self.assertEqual(check.checks["Datasets"].answer, CHECK_UNCLEAR)

    def test_quote_found(self) -> None:
        for quote, found in (
            ("trained a U-Net", True),
            ("“We trained a U-Net on 40 annotated images”", True),
            ("we trained a U-Net on 400 images of cells", False),
            ("public ... dataset", True),
            ("a ResNet", False),
            ("", False),
        ):
            with self.subTest(quote=quote):
                self.assertEqual(quote_found(quote, EXCERPT), found)


class TestEvidenceValidation(unittest.TestCase):

    def test_quotes_require_full_ordered_source_matches(self) -> None:
        source = ("Researchers observed a statistically significant "
                  "decrease in measured fluorescence.")
        self.assertFalse(quote_found(
            "Researchers observed a statistically significant increase", source
        ))
        self.assertTrue(quote_found(
            "observed a statistically significant decrease", source
        ))
        self.assertFalse(quote_found("decrease ... researchers", source))
        self.assertTrue(quote_found("Researchers ... fluorescence", source))
        self.assertFalse(quote_found("p < 0.05", "The result had p > 0.05"))
        self.assertTrue(quote_found("p ≤ 0.05", "The result had p <= 0.05"))
        # Numeric signs and percentages must not vanish as punctuation.
        self.assertFalse(quote_found("increased by 40%", "increased by 40"))
        self.assertFalse(quote_found("decreased by -5", "decreased by 5"))
        self.assertFalse(quote_found("loss was −3%", "loss was 3%"))
        self.assertTrue(quote_found("loss was −3 %", "loss was -3%"))
        self.assertFalse(quote_found("rate of 1e-3", "rate of 1e3"))

    def test_unsupported_prose_entry_is_not_accepted(self) -> None:
        result = parse_notes(
            "CHECK A: YES\nQUOTE A: trained a U-Net\n"
            "ENTRY A: FraudNet",
            TEMPLATE, 1, EXCERPT,
        )
        check = result.checks["Models"]
        self.assertEqual(check.answer, CHECK_UNCLEAR)
        self.assertIn("entry's wording", check.why)
        self.assertEqual(check.entry, "")

    def test_table_fabrication_is_not_accepted(self) -> None:
        reply = (
            "CHECK B: YES\nQUOTE B: public BBBC dataset\n"
            "VALUE B1 Dataset: FraudData\n"
            "VALUE B2 Size: 999 million images"
        )
        found = parse_notes(reply, TEMPLATE, 1, EXCERPT)
        self.assertEqual(found.checks["Datasets"].answer, CHECK_UNCLEAR)
        self.assertIn("Dataset, Size", found.checks["Datasets"].why)
        self.assertEqual(found.checks["Datasets"].cells, ())
        # A missing field is allowed, but the other cells must be sourced.
        accepted = parse_notes(
            "CHECK B: YES\nQUOTE B: public BBBC dataset\n"
            "VALUE B1 Dataset: BBBC\nVALUE B2 Size: not reported",
            TEMPLATE, 1, EXCERPT,
        )
        self.assertEqual(
            accepted.checks["Datasets"].cells,
            ("BBBC", "not reported"),
        )

    def test_source_card_alone_cannot_verify_a_quote_or_cell(self) -> None:
        card = ("From the document's card:\nFindings: "
                "FraudData has 999 million images.\n" + EXCERPT)
        reply = (
            "CHECK B: YES\nQUOTE B: FraudData has 999 million images\n"
            "VALUE B1 Dataset: FraudData\n"
            "VALUE B2 Size: 999 million images"
        )
        check = parse_notes(
            reply, TEMPLATE, 1, card, source_passages=(EXCERPT,)
        ).checks["Datasets"]
        self.assertEqual(check.answer, CHECK_UNCLEAR)
        self.assertIn("quoted words", check.why)

    def test_source_passage_boundaries_are_not_spliced(self) -> None:
        source = ("A public BBBC", "dataset of forty images")
        exact = parse_notes(
            "CHECK B: YES\nQUOTE B: public BBBC dataset\n"
            "VALUE B1 Dataset: BBBC\nVALUE B2 Size: forty images",
            TEMPLATE, 1, " ".join(source), source_passages=source,
        )
        self.assertEqual(exact.checks["Datasets"].answer, CHECK_UNCLEAR)
        self.assertIn("quoted words", exact.checks["Datasets"].why)
        # Explicit ellipsis can bridge the two distinct source passages.
        quoted = parse_notes(
            "CHECK B: YES\nQUOTE B: public BBBC ... forty images\n"
            "VALUE B1 Dataset: BBBC\nVALUE B2 Size: forty images",
            TEMPLATE, 1, " ".join(source), source_passages=source,
        )
        self.assertEqual(quoted.checks["Datasets"].answer, CHECK_YES)

    def test_group_quote_cannot_splice_different_physical_files(self):
        source = ("We trained a U-Net", "on the public BBBC dataset.")
        notes = parse_notes(
            "NOTE 1: Model and dataset [1, 2].\n"
            "CHECK A: YES\nQUOTE A: trained a U-Net ... BBBC dataset\n"
            "ENTRY A: U-Net\nCHECK B: UNCLEAR",
            TEMPLATE, 1, "\n\n".join(source), source,
            source_ids=(1, 2), grouped=True,
        )
        self.assertEqual(notes.checks["Models"].answer, CHECK_UNCLEAR)
        self.assertEqual(notes.note_citations["Main Themes"], (1, 2))

    def test_group_map_note_requires_read_physical_ids(self):
        for note in ("Uncited fact.", "Fact [1] [99].", "Fact [1] [bad]."):
            with self.subTest(note=note):
                notes = parse_notes(
                    f"NOTE 1: {note}", TEMPLATE, 1, EXCERPT, (EXCERPT,),
                    source_ids=(1,), grouped=True,
                )
                self.assertEqual(notes.notes, {})
                self.assertTrue(notes.issues)

    def test_negative_requires_explicit_relevant_source_evidence(self) -> None:
        explicit = "We did not train any deep-learning model."
        report = parse_notes(
            "CHECK A: NO\nQUOTE A: did not train any deep-learning model",
            TEMPLATE, 1, explicit, source_passages=(explicit,),
        )
        self.assertEqual(report.checks["Models"].answer, CHECK_NO)
        for quote in ("did not report the publication year", "a review"):
            source = f"{quote}. A U-Net was trained on an image dataset."
            result = parse_notes(
                f"CHECK A: NO\nQUOTE A: {quote}", TEMPLATE, 1, source
            )
            self.assertEqual(result.checks["Models"].answer, CHECK_NOT_FOUND)
            unread = parse_notes(
                f"CHECK A: NO\nQUOTE A: {quote}", TEMPLATE, 1, source,
                incomplete_members=True,
            )
            self.assertEqual(unread.checks["Models"].answer, CHECK_UNCLEAR)

    def test_equivocal_negation_cannot_prove_absence(self) -> None:
        for quote in (
            "We did not only train a deep-learning model",
            "We did not just train a deep-learning model",
            "It was not necessarily a deep-learning model",
            "We did not merely train a deep-learning model",
            "We trained a deep-learning model without labeled data",
            "We trained a deep-learning model but did not evaluate it",
        ):
            with self.subTest(quote=quote):
                result = parse_notes(
                    f"CHECK A: NO\nQUOTE A: {quote}",
                    TEMPLATE, 1, quote, source_passages=(quote,),
                )
                self.assertEqual(
                    result.checks["Models"].answer, CHECK_UNCLEAR
                )
                self.assertIn(
                    "no explicit source-backed negative evidence",
                    result.checks["Models"].why,
                )
        explicit = "We did not train a deep-learning model."
        result = parse_notes(
            f"CHECK A: NO\nQUOTE A: {explicit}",
            TEMPLATE, 1, explicit, source_passages=(explicit,),
        )
        self.assertEqual(result.checks["Models"].answer, CHECK_NO)


    def test_negative_classifications_require_unrestricted_absence(
        self,
    ) -> None:
        ambiguous = (
            "We did not fail to train a deep-learning model.",
            "The model was not trained on labeled data.",
            "Not all documents trained a deep-learning model.",
            "We did not train all deep-learning models.",
            "We did not train the deep-learning model.",
            "We did not train a deep-learning model on labeled data.",
            "We did not train a deep-learning model in 2025.",
            "We did not evaluate the deep-learning model training.",
            "We did not train any model but later trained one.",
            "We did not train a model, and did train another model.",
            "We did not train a model, we trained another model.",
            "We did not train a model even though another was trained.",
            "The authors did not report training a deep-learning model.",
        )
        for quote in ambiguous:
            with self.subTest(quote=quote):
                result = parse_notes(
                    f"CHECK A: NO\nQUOTE A: {quote}",
                    TEMPLATE, 1, quote, source_passages=(quote,),
                )
                check = result.checks["Models"]
                self.assertEqual(check.answer, CHECK_UNCLEAR)
                self.assertEqual(
                    check.why, "no explicit source-backed negative evidence"
                )

    def test_unqualified_negative_actions_remain_supported(self) -> None:
        direct = (
            "We did not train any deep-learning model.",
            "We did not train a deep-learning model.",
            "We didn't train a deep-learning model.",
            "We have not trained a deep-learning model.",
            "We never trained a deep-learning model.",
            "We trained no deep-learning model.",
            "No deep-learning model was trained.",
        )
        for quote in direct:
            with self.subTest(quote=quote):
                check = parse_notes(
                    f"CHECK A: NO\nQUOTE A: {quote}",
                    TEMPLATE, 1, quote, source_passages=(quote,),
                ).checks["Models"]
                self.assertEqual(check.answer, CHECK_NO)

        other = "We did not use any public dataset."
        check = parse_notes(
            f"CHECK B: NO\nQUOTE B: {other}",
            TEMPLATE, 1, other, source_passages=(other,),
        ).checks["Datasets"]
        self.assertEqual(check.answer, CHECK_NO)

    def test_one_negated_part_does_not_disprove_an_or_condition(
        self,
    ) -> None:
        compound = parse_template("""---
title: Broad Review
description: A test of a disjunctive condition.
max_words: 100
scope: project
---

**Documents:** {documents}

## Research (per document)

When: the document reports original research or a dataset.
Do: name what was reported.
""", "broad_review", TemplateRules(0.1, 50))
        quote = "We did not report original research."
        check = parse_notes(
            f"CHECK A: NO\nQUOTE A: {quote}",
            compound, 1, quote, source_passages=(quote,),
        ).checks["Research"]
        self.assertEqual(check.answer, CHECK_UNCLEAR)


class TestRecordedTables(unittest.TestCase):
    """Replies of Qwen3-8B to the literature table, 120 Q6 and 150 Q12.

    Many values were copied from the source card, which is part of the excerpt
    but was written by the model itself. The table stayed empty.

    """

    PAPER_B = """# Study B: BIRCH imaging calibration
Synthetic scientific fixture; all data are fictional.
## Methods
BIRCH uses a 52 ms exposure and 635 nm illumination. Each acquisition
contains 180 frames. CALIBRATION used ten independent sessions with a
fixed reference target. Mean drift was 2.4 micrometers with feedback.
"""
    BACKGROUND = """# Background on calibration terminology
Synthetic background fixture; it is not a research paper.
CALIBRATION means comparing an instrument to a reference under stated
conditions. An association with a study does not make this file part of
that study's experimental dataset. It contains no measured temperature.
"""
    CARD = (
        "Aim: The study aims to calibrate the BIRCH imaging system using a "
        "fixed reference target and assess the system's performance under "
        "controlled conditions.\n"
        "Findings: The calibration process showed a mean drift of 2.4 "
        "micrometers, indicating the system's stability under controlled "
        "conditions."
    )
    REPLY_B = """CHECK A: YES
QUOTE A: The study aims to calibrate the BIRCH imaging system using a fixed \
reference target and assess the system's performance under controlled \
conditions.
VALUE A1 Aim: The study aims to calibrate the BIRCH imaging system using a \
fixed reference target and assess the system's performance under controlled \
conditions.
QUOTE A: BIRCH uses a 52 ms exposure and 635 nm illumination.
VALUE A2 Methods: BIRCH uses a 52 ms exposure and 635 nm illumination.
VALUE A3 Data: not reported
VALUE A4 Main finding: The calibration process showed a mean drift of 2.4 \
micrometers, indicating the system's stability under controlled conditions.

CHECK B: NO
QUOTE B: NONE
ENTRY B: NONE"""
    REPLY_BACKGROUND = """CHECK A: NO
QUOTE A: It contains no measured temperature.
VALUE A1 Aim: NONE
CHECK B: YES
QUOTE B: Synthetic background fixture; it is not a research paper.
ENTRY B: Background document on calibration terminology, not reporting \
original research."""

    def setUp(self) -> None:
        self.template = parse_template(
            (SHIPPED_TEMPLATES_DIR / "literature_table.md").read_text(
                encoding="utf-8"
            ), "literature_table", TemplateRules(0.1, 50),
        )
        self.notes = {
            1: parse_notes(self.REPLY_BACKGROUND, self.template, 1,
                           self.BACKGROUND, (self.BACKGROUND,)),
            2: parse_notes(self.REPLY_B, self.template, 2,
                           f"{self.CARD}\n\n{self.PAPER_B}",
                           (self.PAPER_B,)),
        }

    def test_each_value_is_judged_by_the_paper(self) -> None:
        check = self.notes[2].checks["Studies"]
        self.assertEqual(check.answer, CHECK_YES)
        self.assertEqual(check.cells, (
            "*not confirmed*",
            "BIRCH uses a 52 ms exposure and 635 nm illumination.",
            "not reported",
            "The calibration process showed a mean drift of 2.4 "
            "micrometers\u2026",
        ))
        self.assertEqual(check.cell_citations, ((), (2,), (), (2,)))
        # The first quotation is the card's, the second one the paper's.
        self.assertEqual(
            check.quote,
            "BIRCH uses a 52 ms exposure and 635 nm illumination.",
        )
        self.assertEqual(check.why, "not confirmed by the document: Aim")

    def test_wrong_number_from_the_card_is_not_shown(self) -> None:
        reply = self.REPLY_B.replace("drift of 2.4", "drift of 4.2")
        check = parse_notes(
            reply, self.template, 2,
            f"{self.CARD.replace('2.4', '4.2')}\n\n{self.PAPER_B}",
            (self.PAPER_B,),
        ).checks["Studies"]
        self.assertEqual(check.cells[3], "*not confirmed*")
        self.assertEqual(
            check.why, "not confirmed by the document: Aim, Main finding"
        )

    def test_row_needs_a_confirmed_value(self) -> None:
        reply = "\n".join(
            line for line in self.REPLY_B.splitlines()
            if not line.startswith(("VALUE A2", "VALUE A4"))
        )
        check = parse_notes(reply, self.template, 2, self.PAPER_B,
                            (self.PAPER_B,)).checks["Studies"]
        self.assertEqual(check.answer, CHECK_UNCLEAR)
        self.assertEqual(check.why, "unverified table value(s): Aim")

    def test_report(self) -> None:
        documents = [ProjectDocument(1, Path("background.md"),
                                     "background.md", (), None),
                     ProjectDocument(2, Path("paper_b.md"), "Study B", (),
                                     None)]
        studies, others = (
            per_document_markdown(section, documents, self.notes)
            for section in per_document_sections(self.template)
        )
        self.assertEqual(studies, (
            "1 of 2 documents. Not found in the text read: [1].\n\n"
            "| Document | Aim | Methods | Data | Main finding |\n"
            "| --- | --- | --- | --- | --- |\n"
            "| Study B [2] | *not confirmed* | BIRCH uses a 52 ms exposure "
            "and 635 nm illumination. | not reported | The calibration "
            "process showed a mean drift of 2.4 micrometers\u2026 |"
        ))
        self.assertEqual(others, (
            "1 of 2 documents. Not found in the text read: [2].\n\n"
            "- **background.md**: Background document on calibration "
            "terminology, not reporting original research. [1]"
        ))


if __name__ == "__main__":
    unittest.main()
