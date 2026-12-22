"""Write report sections from recorded replies of the report system tests.

Run the real section writer on a shipped template with a fake model. No
model, PDF renderer or network is needed.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from kilin.tools.generate_paper_summary import tool

# 120 Q5: "Write a report of study_a.txt using the experimental_protocol
# template. Use only its reported procedure, results and references, and
# identify the study as synthetic."
CONTROLS = (
    "Negative controls included an ideal stationary reference sequence, "
    "while positive controls used a synthetic sequence translated by 2.0 "
    "micrometres [8]. Acceptance criteria required all 120 frames to be "
    "present and bead regions to have positive background-subtracted "
    "intensity [8]."
)
ANALYSIS = (
    "Uncorrected drift values ranged from 2.8 to 4.4 micrometres, with a "
    "median of 3.6 micrometres [9]."
)
NOTES = [(1, [
    "- Verify 120 frames and bead visibility [7]",
    "- Negative control: ideal stationary reference sequence [8]",
    "- Uncorrected drift range: 2.8 to 4.4 micrometres [9]",
])]


class SectionFixture(unittest.TestCase):
    """Write one section of the experimental protocol template."""

    def write(
        self, name: str, replies: list[str], attempts: int = 0,
        written: list[tuple[str, str]] | None = None,
    ) -> tuple[str, list[str], list[str]]:
        """Return the section, its fixes and the user prompts sent."""

        template = tool.load_template(
            "experimental_protocol", tool.SHIPPED_TEMPLATES_DIR
        )
        section = next(s for s in template.sections if s.name == name)
        context = SimpleNamespace(
            ask_model=Mock(side_effect=replies), progress=Mock(),
            instruct=lambda system: system,
        )
        content, fixes = tool._write_section(
            template, section, "study_a.txt", NOTES, written or [],
            tool.SummarySettings(repair_attempts=attempts), context,
        )
        prompts = [c.args[1] for c in context.ask_model.call_args_list]
        return content, fixes, prompts


class TestRepeatedSectionName(SectionFixture):
    """The report prints each heading, so the text must not repeat it."""

    def test_recorded_label_is_removed(self):
        for name, text in (
            ("Controls and Quality Checks", CONTROLS),
            ("Measurements and Analysis", ANALYSIS),
        ):
            with self.subTest(section=name):
                content, _, _ = self.write(name, [f"{name}: {text}"])
                self.assertEqual(content, text)

    def test_label_forms(self):
        name = "Controls and Quality Checks"
        for label in (
            f"**{name}:** ", f"**{name}**: ", f"### {name}: ",
            f"{name}:\n\n", f"{name}: {name}: ", f"{name.lower()}: ",
        ):
            with self.subTest(label=label):
                content, _, _ = self.write(name, [label + CONTROLS])
                self.assertEqual(content, CONTROLS)

    def test_label_of_a_rewrite_is_removed(self):
        name = "Measurements and Analysis"
        content, fixes, _ = self.write(
            name, [ANALYSIS, f"{name}: {ANALYSIS}"], attempts=1
        )
        self.assertEqual(len(fixes), 1)
        self.assertEqual(content, ANALYSIS)

    def test_name_inside_a_sentence_is_kept(self):
        # The b3 reply for this section.
        text = (
            "Measurements and Analysis involved comparing uncorrected and "
            "reference-bead-corrected drift in ten synthetic recordings [6]."
        )
        content, _, _ = self.write("Measurements and Analysis", [text])
        self.assertEqual(content, text)

    def test_bold_text_and_later_labels_are_kept(self):
        text = (
            "**Uncorrected drift** ranged from 2.8 to 4.4 micrometres [9].\n"
            "\nMeasurements and Analysis: see the notes."
        )
        content, _, _ = self.write(
            "Measurements and Analysis", [f"Measurements and Analysis: {text}"]
        )
        self.assertEqual(content, text)

    def test_next_prompt_lists_each_name_once(self):
        # The list of written sections has the form the model copied.
        name = "Controls and Quality Checks"
        content, _, _ = self.write(name, [f"{name}: {CONTROLS}"])
        _, _, prompts = self.write(
            "Measurements and Analysis", [ANALYSIS],
            written=[(name, content)],
        )
        self.assertIn(f"- {name}: Negative controls included", prompts[0])
        self.assertEqual(prompts[0].count(name), 1)


if __name__ == "__main__":
    unittest.main()
