"""Test the settings and the prompt of the explanation of a source.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import replace
import unittest
from unittest.mock import Mock

from kilin._citation_text import cited_numbers
from kilin.tools import EarlierTurn, ToolRequest
from kilin.tools import show_source as tool
from kilin.tools._shared.sentences import split_sentences
from kilin.tools.show_source.tool import _join
from tests.kilin.tools._shared._support import chunk, run_context

HEADER = "Variable | Control | Treated"


def _answer(
    text: str, reply: str = "It is explained.", said: str = "",
    kind: str = "text", indexed: bool = True, kind_saved: bool = True,
    path: str = "paper.md",
) -> str:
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
    kind: str, optional
        Kind of the passage. Defaults to ``"text"``.
    indexed: bool, optional
        Whether the index still has the passage. Defaults to ``True``.
    kind_saved: bool, optional
        Whether the kind was saved with the answer. Defaults to ``True``.
    path: str, optional
        The file. Defaults to ``"paper.md"``.

    Returns
    -------
    str
        The answer of the tool.

    """

    passage = replace(
        chunk("a", text if indexed else "Another.", path=path), kind=kind)
    turn = EarlierTurn(
        1, "What is it?", (passage.path,), (text,), (1,), answer=said,
        kinds=(kind,) if kind_saved else ())
    request = ToolRequest("Explain it", "Explain it", earlier=(turn,))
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

    def test_explanation_does_not_repeat_the_text(self) -> None:
        for marked, heading in (
            (True, "Source text (the cited sentence is between >> and <<):"),
            (False, "Source text:"),
        ):
            with self.subTest(marked=marked):
                _, prompt = tool.explain_prompt(
                    "Explain this", [(1, "paper.md", "Important")],
                    marked=marked)
                self.assertTrue(prompt.startswith(
                    f"{heading}\n\n[1] paper.md:\nImportant\n\n"
                    "The user already sees this text, so do not repeat it."))

    def test_request_that_only_asks_to_see_the_text(self) -> None:
        text = "The bells were cast in one summer."
        for question, asked in (
            ("Show me that line.", False),
            ("Show these lines with the text around them, please.", False),
            ("Can I see that line?", True),
            ("Tell me what it says.", True),
            ("Explain that line.", True),
            ("Show me the line in simple words.", True),
            ("Show me the line on the bells.", True),
        ):
            turn = EarlierTurn(
                1, "What is it?", (chunk("a", text).path,), (text,), (1,),
                answer="They are old [1].", kinds=("text",), citations=(1,))
            context = run_context([replace(chunk("a", text), kind="text")],
                                  ask_model=Mock(return_value="It is old."))
            with self.subTest(question=question):
                result = tool.run(
                    tool.SourceSettings(),
                    ToolRequest(question, question, earlier=(turn,)), context)
                self.assertEqual(context.ask_model.called, asked)
                self.assertEqual(
                    result.answer.endswith("\n\nIt is old."), asked)
                self.assertNotIn("incomplete", result.summary)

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

    def test_block_of_code_becomes_code_inside_of_a_line(self) -> None:
        ring, after = "bells ring --tone C4", "This rings `C4` now."
        for text, shown in (
            (f"```sh\n{ring}\n```\n\n{after}", f"`{ring}` {after}"),
            (f"~~~\n{ring}\n~~~\n\n{after}", f"`{ring}` {after}"),
            (f"Ring it once:\n````c++\n{ring}\n````\n{after}",
             f"Ring it once: `{ring}` {after}"),
            # Inside of a line already, so the first word is no language.
            (f"Write ```{ring}``` to ring it.", f"Write `{ring}` to ring it."),
            # Stars and code marks of the file.
            ("```python\nring(*bells, **tones, **names)\n```",
             "`ring(*bells, **tones, **names)`"),
            (f"~~~sh\n{ring} --at `date`\n~~~", f"{ring} --at `date`"),
            # The passage ends or begins inside of a block.
            (f"```sh\n{ring}", ring),
            (f"{ring}\n```\n\n{after}", f"{ring} {after}"),
            (f"{ring}\n```\n\nNow ring it again:\n\n```sh\n{ring}\n```",
             f"{ring} Now ring it again: `{ring}`"),
            (f"{ring}\n```\n\nTone | Weight\nC4 | 40\nD4 | 38", f"{ring}  "),
            (f"ring(tower)  # This is loud.\n```\n```\n{ring}\n```",
             f"ring(tower) # This is loud. `{ring}`"),
            (f"{ring}\n```\n\nNow ring it again:\n```sh",
             f"{ring} Now ring it again:"),
            # These tildes underline a title.
            ("The bells\n~~~~~~~~~\nThey ring.\nThe tones\n~~~~~~~~~\nC4",
             "The bells ~~~~~~~~~ They ring. The tones ~~~~~~~~~ C4"),
        ):
            with self.subTest(text=text):
                self.assertEqual(_answer(text).split("\n")[1], f"> {shown}")

    def test_marked_sentence_in_a_block_of_code(self) -> None:
        text = ("```python\n# Ring the bell of the tower. It is quite loud.\n"
                "ring(tower)\n```\n\nThis rings one of the bells.")
        for said, shown in (
            ("ring", "**`# Ring the bell of the tower.`** "
             "`It is quite loud. ring(tower)` This rings one of the bells."),
            ("loud", "`# Ring the bell of the tower.` "
             "**`It is quite loud. ring(tower)`** "
             "This rings one of the bells."),
        ):
            with self.subTest(said=said):
                self.assertEqual(
                    _answer(text, said=said).split("\n")[1], f"> {shown}")
        # The rest of the block is not shown, so its first line is not code.
        self.assertIn("\n> **Ring the bell of the tower.**\n", _answer(
            "```python\n# Ring the bell of the tower.", said="tower"))

    def test_marks_of_the_prompt_are_not_in_the_explanation(self) -> None:
        text = ("The bells are of bronze. They were cast in 9 m\u00b2 in one "
                "sum-\nmer. Nobody plays in the winter.")
        cast = "They were cast in 9 m2 in one summer."
        for reply, below in (
            (f"It says when: >>{cast}<<", f"It says when: {cast}"),
            ("**>> they were cast in 9 m2\nin one summer <<** means 1650 [1].",
             "**they were cast in 9 m2\nin one summer** means 1650 [1]."),
            # The model has also marked another sentence.
            (f">>{cast}<< And >>Nobody plays in the winter.<< This is a rule.",
             f"{cast} And Nobody plays in the winter. This is a rule."),
            # These are no marks around a sentence of the passage.
            ("The text between >> and << is short.", None),
            ("The bells >>which play in the winter<< are of bronze.", None),
            ("Then `in >> bells; out << bells;` reads them.", None),
            (">>> cast(bells)\nThis casts them [1].", None),
        ):
            with self.subTest(reply=reply):
                self.assertEqual(
                    _answer(text, reply, said="cast").split("\n\n", 1)[1],
                    reply if below is None else below)

    def test_explanation_that_only_repeats_the_quotation(self) -> None:
        old, cast, last = (
            "The bells are of bronze [7].", "They were cast in one summer.",
            "Nobody plays in the winter.")
        text = f"# The old bells\n\n{old} {cast} {last}"
        for reply, repeats in (
            (f">>{cast}<<", True),
            (f"\u201c{cast}\u201d [1]", True),
            (f"[1] The old bells {old} {cast} {last}", True),
            (f"[1] paper.md:1-3:\n{old}\n\n>>{cast}<<\n{last}", True),
            # These say more or less than the marked sentence.
            ("In one summer [1].", False),
            (last, False),
            (f"{cast} This was in 1650.", False),
            (f"{cast} {old}", False),
            ("They were cast in two summers.", False),
        ):
            with self.subTest(reply=reply):
                below = _answer(text, reply, said="cast").split("\n")[2:]
                self.assertEqual(
                    below, [] if repeats else ["", *reply.split("\n")])

    def test_copy_of_a_quotation_without_a_marked_sentence(self) -> None:
        rows = "Tone | Weight\nC4 | 40\nD4 | 38"
        text = f"All bells have a tone.\n\n{rows}"
        for reply, repeats in ((text, True), (rows, False)):
            with self.subTest(reply=reply):
                self.assertEqual(
                    _answer(text, reply).endswith("\n> D4 | 38"), repeats)

    def test_marks_of_a_latex_file_are_shown_as_printed(self) -> None:
        text = "The ``old bells'' of P\\`ere Lang are \\emph{very} loud."
        for path, shown in (
            ("paper.tex",
             "The “old bells” of Père Lang are \\emph{very} loud."),
            ("notes.md", text),
        ):
            for said, mark in (("", ""), ("loud", "**")):
                with self.subTest(path=path, said=said):
                    self.assertEqual(
                        _answer(text, said=said, path=path).split("\n")[1],
                        f"> {mark}{shown}{mark}")

    def test_numbers_of_the_file_are_no_citations(self) -> None:
        for text, shown in (
            ("Bronze has more tin today [7].",
             "Bronze has more tin today (7)."),
            ("[4] Lind E., The bells of the north, 1986.",
             "(4) Lind E., The bells of the north, 1986."),
            ("They sing \u201clower\u201d[3, 5\u20137][12] in winter.",
             "They sing \u201clower\u201d(3, 5\u20137)(12) in winter."),
            ("A bell costs $120 [7] and a rope $35 [8].",
             "A bell costs $120 (7) and a rope $35 (8)."),
        ):
            with self.subTest(text=text):
                answer = _answer(text, "It is about bells [1].")
                self.assertEqual(answer.split("\n")[1], f"> {shown}")
                self.assertEqual(cited_numbers(answer), (1,))

    def test_other_numbers_in_brackets_stay(self) -> None:
        tones = "tones = [1, 2]"
        for text, shown in (
            ("Then tones[1][2] is the tone f(x)[1] of all.", None),
            (f"Now {tones} has two of them, `[3]` and ``[4]``.", None),
            ("To ring them, write ring([1, 2]) or tones=[1, 2] now.", None),
            ("```python\nring([1, 2])\n```", "`ring([1, 2])`"),
            # Only one end of the block of code is shown.
            ("Ring them all now:\nring([1, 2])\n```\nThey ring [7].",
             "Ring them all now: ring([1, 2]) They ring [7]."),
            ("So $l \\in [1, 2]$ and \\(l \\in [2, 3]\\) hold.", None),
            ("So \\[l \\in [1, 2]\\] and $$l \\in [2, 3]$$ hold.", None),
            ("Its share lies in [0, 1] for all bells.", None),
            ("It was cast in the year [1650] or later.", None),
            ("See [3](https://bells.example/3) for all bells.", None),
            ("Use \\newcommand \\tone [1]{#1} for all bells.", None),
            ("Use \\newcommand{\\tone}[2][C4]{#1} for all bells.", None),
        ):
            with self.subTest(text=text):
                self.assertEqual(
                    _answer(text).split("\n")[1], f"> {shown or text}")

    def test_code_is_a_block_as_in_the_file(self) -> None:
        text = "for tone in [1, 2]:\n    ring(tone, **[3])\n\n    `stop`"
        for kind in ("python_function", "r_script", "json_file",
                     "notebook_code", "html_element"):
            for known in ({}, {"indexed": False}, {"kind_saved": False}):
                with self.subTest(kind=kind, known=known):
                    answer = _answer(text, kind=kind, **known)
                    self.assertEqual(
                        answer.split("\n", 1)[1],
                        f"```\n{text}\n```\n\nIt is explained.")
                    self.assertEqual(cited_numbers(answer), (1,))
        for kind in ("notebook_markdown", "pdf_page"):
            with self.subTest(kind=kind):
                self.assertIn("\n> for tone in (1, 2): ring(",
                              _answer(text, kind=kind))


if __name__ == "__main__":
    unittest.main()
