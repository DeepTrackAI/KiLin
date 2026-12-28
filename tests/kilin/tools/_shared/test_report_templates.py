"""Unit tests for project report templates in the shared template format.

Check the ``scope`` key, the project placeholders, per-document sections
(entries and tables), the messages for broken templates, and the report
checks for code-written sections.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from types import SimpleNamespace
import unittest

from kilin.tools.generate_paper_summary import tool as paper_tool
from kilin.tools.project_summary import tool as project_tool
from kilin.tools._shared.report_templates import (
    SCOPE_DOCUMENT,
    SCOPE_PROJECT,
    SECTION_SOURCE_DOCUMENTS,
    SECTION_SOURCE_KEY_DOCUMENTS,
    SECTION_SOURCE_NOTES,
    SECTION_SOURCE_PER_DOCUMENT,
    TemplateRules,
    check_report,
    length_target,
    parse_template,
    without_request,
)

RULES = TemplateRules(limit_tolerance=0.1, min_total_words=50)
PROJECT = """---
title: Project Overview
description: What a collection of papers says, together.
max_words: 300
scope: project
---

# Headline (max 90 characters)

**Documents:** {documents}

## Main Themes (40-60 words)

The themes the documents share.

## Deep-Learning Models (per document)

When: the document trains or uses a deep-learning model.
Do: name the architecture and the task (max 30 words).
Write the entries in the document's own terms.

## Public Datasets (per document, table)

When: the document uses or releases a public dataset.
Do: | Dataset | Size | Licence |

## Where to Start (2-3 items)

The documents to read first, chosen from {key_documents}.
"""


def _template(body: str, scope: str = "project"):
    """Parse a small template of one scope.

    Parameters
    ----------
    body: str
        The sections.
    scope: str, optional
        The scope written in the front matter. Defaults to project.

    Returns
    -------
    ReportTemplate
        The parsed template.

    """

    return parse_template(
        f"---\ntitle: T\nscope: {scope}\n---\n\n{body}", "t", RULES
    )


class TestProjectTemplates(unittest.TestCase):

    def test_sections(self) -> None:
        template = parse_template(PROJECT, "project_overview", RULES)
        self.assertEqual(template.scope, SCOPE_PROJECT)
        self.assertEqual(
            [(s.name, s.source, s.inline) for s in template.sections],
            [("Documents", SECTION_SOURCE_DOCUMENTS, True),
             ("Main Themes", SECTION_SOURCE_NOTES, False),
             ("Deep-Learning Models", SECTION_SOURCE_PER_DOCUMENT, False),
             ("Public Datasets", SECTION_SOURCE_PER_DOCUMENT, False),
             ("Where to Start", SECTION_SOURCE_KEY_DOCUMENTS, False)],
        )
        models, datasets = template.sections[2:4]
        self.assertEqual(
            models.when,
            "the document trains or uses a deep-learning model.",
        )
        self.assertEqual(models.do, "name the architecture and the task")
        self.assertEqual(models.words, (0, 30))
        self.assertEqual(models.guidance,
                         "Write the entries in the document's own terms.")
        self.assertEqual(datasets.columns, ("Dataset", "Size", "Licence"))
        self.assertEqual(template.sections[4].items, (2, 3))

    def test_all_documents(self) -> None:
        template = _template("## A (10-20 words, all documents)\n\nT.\n"
                             "\n## B (10-20 words)\n\nT.\n")
        self.assertEqual([s.all_documents for s in template.sections],
                         [True, False])
        self.assertEqual(template.sections[0].words, (10, 20))

    def test_document_templates_are_unchanged(self) -> None:
        template = _template(
            "**Source:** {citation}\n\n## A (10-20 words)\n\nText.\n",
            "document",
        )
        self.assertEqual(template.scope, SCOPE_DOCUMENT)
        no_scope = parse_template("## A (10-20 words)\n\nText.\n", "a", RULES)
        self.assertEqual(no_scope.scope, SCOPE_DOCUMENT)

    def test_broken_templates(self) -> None:
        for body, scope, message in (
            ("## A (per document)\n\nWhen: x\nDo: y\n", "document",
             "per-document sections are for project templates"),
            ("## A (per document)\n\nDo: y\n", "project",
             "needs a When: line"),
            ("## A (per document)\n\nWhen: x\n", "project",
             "needs a When: line"),
            ("## A (per document, 2-3 items)\n\nWhen: x\nDo: y\n", "project",
             "has no limits in its heading"),
            ("## A (per document, table)\n\nWhen: x\nDo: list them\n",
             "project", "names its columns"),
            ("## A (table)\n\nWhen: x\nDo: | B |\n", "project",
             "(per document, table)"),
            ("## A (per document)\n\nWhen: x\nDo: y {documents}\n",
             "project", "has no placeholders"),
            ("**Source:** {citation}\n\n## A\n\nText.\n", "project",
             "{citation} is for document templates; use {documents} or "
             "{key_documents}"),
            ("## A (2 items)\n\nFrom {key_documents}.\n", "document",
             "{key_documents} is for project templates"),
            ("## A\n\nFrom {key_documents}.\n", "project",
             "{key_documents} needs an item limit"),
            ("## A\n\nText.\n", "folder", "scope must be document"),
            ("## A (10-20 words, all documents)\n\nText.\n", "document",
             "(all documents) is for sections of project templates"),
            ("## A (per document, all documents)\n\nWhen: x\nDo: y\n",
             "project", "already covers every document"),
            ("## A (2 items, all documents)\n\nFrom {key_documents}.\n",
             "project", "(all documents) is for sections of project"),
        ):
            with self.subTest(body=body, scope=scope):
                with self.assertRaisesRegex(ValueError, message.replace(
                    "(", r"\(").replace(")", r"\)").replace(
                    "{", r"\{").replace("}", r"\}")):
                    _template(body, scope)


class TestTemplateRules(unittest.TestCase):
    """Name the line and the problem of a template that breaks a rule."""

    def test_broken_templates(self) -> None:
        section = "## A (10-20 words)\n\nText.\n"
        for text, message in (
            ("---\ntitle: T\n" + section, "t, line 3: front matter lines"),
            ("---\ntitle: T\n\n", "no closing '---'"),
            ("---\ncolor: red\n---\n" + section, "t, line 2: .*title"),
            ("---\nmax_words: 20\n---\n" + section, "at least 50"),
            ("---\nmax_words: many\n---\n" + section, "whole number"),
            ("## (10-20 words)\n\nText.\n", "t, line 1: give .* a name"),
            ("## A # B\n\nText.\n", "t, line 1: give .* a name"),
            ("## A (20-10 words)\n\nText.\n", "larger than its maximum"),
            ("## A (short)\n\nText.\n", "cannot read the limit"),
            ("## A (max 90 characters)\n\nText.\n", "only the headline"),
            ("## A\n\nUse {author}.\n", "unknown placeholder {author}"),
            ("## A\n\nFrom {references}.\n", "needs an item limit"),
            (section + "\n## a\n\nText.\n", "'a' appears twice"),
            (section + "\n# Title\n", "t, line 5: the '#' headline"),
            ("# Title (max 9 words)\n\n" + section, "headline limit"),
            ("**A (per document):** Text.\n\n" + section, "only ## sect"),
            ("**A:**\n\n" + section, "t, line 1: write what"),
            ("**A:** Text.\n", "at least one ## section"),
            ("", "at least one ## section"),
        ):
            with self.subTest(text=text), self.assertRaisesRegex(
                ValueError, message.replace("{", r"\{")
            ):
                parse_template(text, "t", RULES)

    def test_limits(self) -> None:
        for heading, words, items in (
            ("A (10–20 words)", (10, 20), None),
            ("A (max 20 words)", (0, 20), None),
            ("A (3 items)", None, (3, 3)),
            ("A (5-9 words, 2-3 items)", (5, 9), (2, 3)),
            ("A", None, None),
        ):
            with self.subTest(heading=heading):
                section, = parse_template(
                    f"## {heading}\n\nText.\n", "t", RULES
                ).sections
                self.assertEqual((section.name, section.words, section.items),
                                 ("A", words, items))

    def test_template_without_front_matter(self) -> None:
        template = parse_template("## A\n\nText.\n", "lab_note", RULES)
        self.assertEqual((template.title, template.description,
                          template.max_total_words), ("Lab Note", "", None))
        template = parse_template("# Notes\n\n## A\n", "lab_note", RULES)
        self.assertEqual((template.title, template.headline_characters),
                         ("Notes", None))

    def test_length_in_words_for_the_model(self) -> None:
        for heading, text in (
            ("## A (40-60 words)", "about 50 words (40-60)"),
            ("## A (2-3 items)", "2-3 items, one per line"),
            ("## A", "a few concise sentences"),
        ):
            with self.subTest(heading=heading):
                section, = parse_template(
                    f"{heading}\n\nText.\n", "t", RULES
                ).sections
                self.assertTrue(length_target(section).startswith(text))
        line = parse_template("**B:** One line.\n\n## A\n", "t",
                              RULES).sections[0]
        self.assertEqual(length_target(line), "one line only")


class TestCopiedRequest(unittest.TestCase):
    """A section that begins with lines of the request, as models write it."""

    TEXT = ("The study addresses a common issue in microscopic imaging: "
            "apparent drift in synthetic recordings.")

    def test_copied_lines_are_removed(self) -> None:
        request = (
            "What it contains: Open with a concrete question or familiar "
            "phenomenon that leads naturally to the study. Explain why it is "
            "interesting without assuming prior knowledge.  \n"
            "Length: about 110 words (90-130)  \n\n"
        )
        for start in (
            request,
            "**What it should say:** The themes.\n**Length:** 2-3 items, one "
            "per line starting with '- '\n",
            "Length: a few concise sentences\n", "\n",
        ):
            with self.subTest(start=start):
                self.assertEqual(without_request(start + self.TEXT),
                                 self.TEXT)

    def test_other_text_stays(self) -> None:
        for text in (
            self.TEXT, "Length: 12 mm.\nWidth: 3 mm.",
            f"{self.TEXT}\nLength: about 110 words", "",
        ):
            with self.subTest(text=text):
                self.assertEqual(without_request(text), text)

    def test_both_report_tools_use_it(self) -> None:
        section = SimpleNamespace(name="The Puzzle", inline=False)
        for clean, line in (
            (paper_tool._content, "What it contains: Open with a question."),
            (project_tool._clean, "What it should say: The themes."),
        ):
            for reply in (f"{line}\nLength: about 110 words (90-130)\n\n",
                          f"## The Puzzle\n{line}\n"):
                with self.subTest(reply=reply):
                    self.assertEqual(clean(reply + self.TEXT, section),
                                     self.TEXT)


class TestProjectReportChecks(unittest.TestCase):

    def test_code_written_sections_are_only_checked_for_content(self) -> None:
        template = parse_template(PROJECT, "project_overview", RULES)
        themes = " ".join(["theme"] * 50)
        entries = "\n".join(
            f"- **doc{n}**: {' '.join(['word'] * 40)} [{n}]"
            for n in range(1, 30)
        )
        report = (
            "# A headline\n\n**Documents:** 29 documents.\n\n"
            f"## Main Themes\n\n{themes}\n\n"
            f"## Deep-Learning Models\n\n{entries}\n\n"
            "## Public Datasets\n\n| Dataset | Size | Licence |\n"
            "| --- | --- | --- |\n| A | 1 | MIT |\n\n"
            "## Where to Start\n\n- doc1\n- doc2\n"
        )
        check = check_report(report, template, RULES)
        # 1,160 words of entries, but max_words is 300: entries do not
        # count, and are not held to a section limit.
        self.assertTrue(check.valid, check)
        empty = report.replace(entries, "")
        self.assertIn("Deep-Learning Models",
                      check_report(empty, template, RULES).empty)


    def test_problems_of_the_structure(self) -> None:
        template = parse_template(
            "---\nmax_words: 50\n---\n\n**By:** Who.\n\n"
            "## A (max 40 words)\n\nText.\n\n## B (1-2 items)\n\nText.\n",
            "t", RULES,
        )
        good = "**By:** Berg\n\n## A\nOne.\n\n## B\n- Two\n"
        self.assertEqual(check_report(good, template, RULES).problems(), [])
        words = " ".join(["word"] * 60)
        for report, problem in (
            (good.replace("## B", "## A"), "more than once"),
            (good.replace("## B", "## A"), "missing sections"),
            ("## B\n- Two\n\n## A\nOne.\n\n**By:** Berg", "order"),
            (good + "\n## C\nThree.\n", "c"),
            (good.replace("Berg", ""), "empty sections: by"),
            (good.replace("- Two", "- Two\n- Three\n- Four"), "3 items"),
            (good.replace("One.", words), "a has 60 words"),
            (good.replace("One.", words), "at most 50"),
        ):
            with self.subTest(problem=problem):
                problems = check_report(report, template, RULES).problems()
                self.assertTrue(
                    any(problem in item.casefold() for item in problems),
                    problems,
                )

    def test_length_problems_are_separate_from_structure(self):
        template = parse_template(
            "# Headline (max 10 characters)\n\n"
            "## A (3-5 words)\n\nWrite.\n", "a", RULES,
        )
        good = "# Finding\n\n## A\n\nOne two three.\n"
        check = check_report(good, template, RULES)
        self.assertTrue(check.valid)
        self.assertFalse(check.only_length_problems)

        for report in (
            good.replace("# Finding", "# Excessively long headline"),
            good.replace("One two three.", "Short."),
        ):
            with self.subTest(report=report):
                check = check_report(report, template, RULES)
                self.assertFalse(check.valid)
                self.assertTrue(check.only_length_problems)

        for report in (
            good.replace("# Finding", ""),
            good.replace("## A", "## B"),
            good.replace("One two three.", ""),
            good.replace("## A", "## B").replace(
                "# Finding", "# Excessively long headline"
            ),
        ):
            with self.subTest(report=report):
                check = check_report(report, template, RULES)
                self.assertFalse(check.valid)
                self.assertFalse(check.only_length_problems)


if __name__ == "__main__":
    unittest.main()
