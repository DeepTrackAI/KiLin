"""Test the report templates with the limits of this tool.

Check a template and a report against it, and that only regular files of
the folder that is given are read.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import unittest

from kilin.tools.generate_paper_summary import (
    SHIPPED_TEMPLATES_DIR,
    check_report,
    load_template,
    parse_template,
    template_names,
)
from tests.kilin.tools.generate_paper_summary._support import (
    TemplateFolderFixture,
)


class TestReportTemplate(TemplateFolderFixture):

    def test_template_parser_and_report_checks(self) -> None:
        """Check deterministic template structure without model calls.

        """

        template = parse_template(
            "# Example\n\n## Summary (2-4 words)\nWrite a summary.\n",
            "example",
        )
        self.assertFalse(check_report("# Example\n", template).valid)
        report = "# Example\n\n## Summary\nTwo clear words.\n"
        self.assertTrue(check_report(report, template).valid)
        self.assertFalse(
            check_report("# Example\n\n## Summary\nOne.\n", template)
            .valid
        )
        with self.assertRaises(ValueError):
            load_template("../secret", SHIPPED_TEMPLATES_DIR)

    def test_templates_need_an_explicit_directory(self) -> None:
        """Avoid accidental fallback to packaged templates at runtime.

        """

        with self.assertRaises(TypeError):
            load_template("research_briefing")
        with self.assertRaises(TypeError):
            template_names()
        self.assertEqual(template_names(self.folder), [])
        with self.assertRaisesRegex(ValueError, "Unknown report template"):
            load_template("research_briefing", self.folder)

    def test_linked_template_is_not_read_or_listed(self) -> None:
        """Reject links from project templates to files outside the folder.

        """

        source = SHIPPED_TEMPLATES_DIR / "research_briefing.md"
        link = self.folder / "foreign.md"
        try:
            link.symlink_to(source)
        except (NotImplementedError, OSError):
            self.skipTest("Symbolic links are unavailable")
        self.assertEqual(template_names(self.folder), [])
        with self.assertRaisesRegex(ValueError, "Unknown report template"):
            load_template("foreign", self.folder)

    def test_linked_template_directory_is_rejected(self) -> None:
        """Do not follow symbolic links in the project template folder.

        """

        linked = self.root / "linked"
        try:
            linked.symlink_to(
                SHIPPED_TEMPLATES_DIR, target_is_directory=True
            )
        except (NotImplementedError, OSError):
            self.skipTest("Symbolic links are unavailable")
        with self.assertRaisesRegex(ValueError, "folder cannot be a link"):
            template_names(linked)
        with self.assertRaisesRegex(ValueError, "folder cannot be a link"):
            load_template("research_briefing", linked)


if __name__ == "__main__":
    unittest.main()
