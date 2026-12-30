"""Test the settings and the prompt of the explanation of a source.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import unittest
from unittest.mock import Mock

from kilin.tools import EarlierTurn, ToolRequest
from kilin.tools import show_source as tool
from kilin.tools._shared.sentences import split_sentences
from kilin.tools.show_source.tool import _join
from tests.kilin.tools._shared._support import chunk, run_context

HEADER = "Variable | Control | Treated"


def _answer(text: str, reply: str = "It is explained.", said: str = "") -> str:
    """Show a cited passage and return the answer.

    Parameters
    ----------
    text: str
        Text of the file, which an earlier answer has cited.
    reply: str, optional
        What the model writes. Defaults to a short explanation.
    said: str, optional
        The earlier answer. The sentence that has a word of it is the cited
        one. Defaults to ``""``: no sentence is marked.

    Returns
    -------
    str
        The answer of the tool.

    """

    passage = chunk("a", text)
    turn = EarlierTurn(
        1, "What is it?", (passage.path,), (text,), (1,), answer=said)
    request = ToolRequest("Show it", "Show it", earlier=(turn,))
    context = run_context([passage], ask_model=Mock(return_value=reply))
    return tool.run(tool.SourceSettings(), request, context).answer


class TestShowSource(unittest.TestCase):
    """Verify independent configuration and offline functionality."""

    def test_invalid_project_type_settings(self) -> None:
        """Reject out-of-range, mistyped and unknown overrides.

        """

        invalid_settings = (
            {'max_passages': 0},
            {'context_sentences': 11},
            {"unknown": True},
        )
        for values in invalid_settings:
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    tool.parse_settings(values, "example")

    def test_explanation_prompt_includes_exact_text(self) -> None:
        """Preserve the cited passage and its source label.

        """

        system, prompt = tool.explain_prompt(
            "Explain this", [(1, "paper.md", ">>Important<<")]
        )
        self.assertIn("Use only the text shown", system)
        self.assertIn("paper.md", prompt)
        self.assertIn(">>Important<<", prompt)

    def test_wishes_stand_after_the_question(self) -> None:
        passage = [(1, "paper.md", ">>Important<<")]
        system, prompt = tool.explain_prompt("Explain this", passage)
        self.assertTrue(prompt.endswith("Question: Explain this"))
        self.assertEqual(
            tool.explain_prompt("Explain this", passage, "In German."),
            (system, prompt + "\n\nIn German."))

    def test_rows_have_lines_of_their_own_below_their_header(self) -> None:
        sentences = split_sentences([chunk(
            "a", "All mice were quite old. All of them were weighed.\n\n"
            f"{HEADER}\nWomen |  |\nAge | 45.2 | 47.1\nWeight | 60 | 61\n"
            "Men |  |\nAge | 50.2 | 51.1\n\nAll of them were healthy.",
        )])
        text = "All mice were quite old. All of them were weighed."
        for first, focus, shown in (
            (0, 3, [text, HEADER, "Women", "**Age | 45.2 | 47.1**",
                    "Weight | 60 | 61", f"{HEADER} / Men",
                    "Age | 50.2 | 51.1", "All of them were healthy."]),
            # The first line that is shown is a row.
            (4, 0, [f"{HEADER} / Women", "**Weight | 60 | 61**",
                    f"{HEADER} / Men", "Age | 50.2 | 51.1",
                    "All of them were healthy."]),
            (6, None, ["All of them were healthy."]),
        ):
            with self.subTest(first=first):
                self.assertEqual(
                    _join(sentences[first:], focus, "**", "**", "\n> "),
                    "\n> ".join(shown),
                )

    def test_explanation_stands_below_the_quotation(self) -> None:
        text = "The bells were cast in one summer."
        for reply, below in (("\nThey are old. ", ["", "They are old."]),
                             ("", [])):
            with self.subTest(reply=reply):
                self.assertEqual(
                    _answer(text, reply).split("\n")[1:],
                    [f"> {text}", *below])

    def test_heading_does_not_make_a_heading_of_the_quotation(self) -> None:
        last = "The bells were cast in one summer."
        for begin, shown in (
            ("# How they were made\n\n", "How they were made"),
            ("###### Casting\nBronze is poured.\n",
             "Casting Bronze is poured."),
            ("> ## Casting\nBronze is poured.\n",
             "> Casting Bronze is poured."),
            # These begin no heading in Markdown.
            ("#3 is the oldest of the bells.\n\n",
             "#3 is the oldest of the bells."),
            ("####### Seven signs are no heading.\n\n",
             "####### Seven signs are no heading."),
            ("The tones are C# and F# today.\n\n",
             "The tones are C# and F# today."),
        ):
            with self.subTest(begin=begin):
                self.assertEqual(_answer(begin + last).split("\n")[1],
                                 f"> {shown} {last}")
        # The heading belongs to the marked sentence.
        self.assertIn("\n> **Casting Bronze is poured.** The bells",
                      _answer(f"# Casting\nBronze is poured.\n\n{last}",
                              said="Bronze"))

    def test_heading_sign_on_later_lines(self) -> None:
        rows = "# | Tone | Weight\n1 | C4 | 40\n2 | D4 | 38"
        self.assertEqual(
            _answer(f"All bells have a tone.\n\n{rows}").split("\n")[1:5],
            ["> All bells have a tone.  ", "> | Tone | Weight  ",
             "> 1 | C4 | 40  ", "> 2 | D4 | 38"])


if __name__ == "__main__":
    unittest.main()
