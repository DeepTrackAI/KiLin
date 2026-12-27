"""Test the check of source numbers behind what the user has settled.

The answers are those of the tests of Remember, about small invented projects.
No model is called.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
import unittest

from kilin._settled_citations import (
    remove_settled_citations, remove_user_marks,
)
from kilin.rag import Evidence


def _passage(citation: int, path: str, text: str) -> Evidence:
    """Create one evidence passage."""

    return Evidence(citation, Path(path), 1, 9, None, text)


class TestRemoveSettledCitations(unittest.TestCase):

    EVIDENCE = (
        _passage(1, "survey_plan.md", (
            "Ten sites are planned, five at hedges and five in open fields. "
            "Every site is recorded on eight nights. A night with rain or "
            "with a wind above 6 m/s is repeated.")),
        _passage(2, "recorders.txt", (
            "Poles. The poles are made of aluminium, in three pieces. They "
            "are kept in the storage room of the museum. The forester "
            "changes the batteries every Monday.")),
        _passage(3, "earlier_surveys.md", (
            "2021. Six sites were recorded in May. There were 14 passes per "
            "night at hedges and 9 in the fields.")),
    )
    SETTLED = (
        "We decided to survey twelve sites, six of each kind.",
        "Remember that the poles are in the garage of the forester now.",
        "We agreed to record every site on five nights.",
        "Please note for later that Ines changes the batteries.",
    )

    def _check(self, answers, *, settled=SETTLED, evidence=EVIDENCE) -> None:
        """Compare answers with what is left of them.

        Each is a text that stays, or a pair of texts.

        """

        for item in answers:
            answer, expected = item if isinstance(item, tuple) else (
                item, item)
            with self.subTest(answer=answer):
                result, removed = remove_settled_citations(
                    answer, evidence, settled)
                self.assertEqual(result, expected)
                self.assertEqual(removed > 0, answer != expected)

    def test_citation_goes_if_the_passage_does_not_say_it(self) -> None:
        self._check((
            ("You decided to survey twelve sites [1].",
             "You decided to survey twelve sites."),
            ("Twelve sites are surveyed, six of each kind. [1] Rain matters.",
             "Twelve sites are surveyed, six of each kind. Rain matters."),
            ("The poles are in the garage of the forester [2].",
             "The poles are in the garage of the forester."),
            ("- Each site is recorded on five nights [1] [3]\n- Rain [1]",
             "- Each site is recorded on five nights\n- Rain [1]"),
            ("Five nights are planned.  \n[1]  \n\nIt can rain [1].",
             "Five nights are planned.\n\nIt can rain [1]."),
            # A number that the model has made up.
            ("Who does it? Ines changes the batteries [17].",
             "Who does it? Ines changes the batteries."),
            ("Twelve sites [7].", "Twelve sites."),
        ))

    def test_citation_of_what_a_document_says_stays(self) -> None:
        self._check((
            "Ten sites are planned [1].",
            "Every site is recorded on eight nights [1].",
            "The poles are kept in the storage room of the museum [2].",
            "The forester changes the batteries every Monday [2].",
            "Six sites were recorded in May [3].",
            "The noctule was heard only in the fields [3].",
            # Another passage says it. Its number is wrong, but not made up
            # for the words of the user.
            "Six sites were recorded in May [2].",
            "`sites[12]`", "",
        ))
        answer = "You decided to survey twelve sites [1]."
        self._check((answer,), settled=())

    def test_part_in_front_of_the_citation_counts(self) -> None:
        self._check((
            ("You decided on twelve sites [1], while the plan has ten [1].",
             "You decided on twelve sites, while the plan has ten [1]."),
            "You decided on twelve sites, while the plan names ten [1].",
            "Twelve sites are surveyed, instead of ten [1].",
            "It is your decision, not from the plan, which states that ten "
            "sites are planned [1].",
            "The survey plan has ten sites, not twelve as you decided [1].",
            # The sentence tells itself what does not come from the plan.
            "Ten sites are planned, but you decided on twelve [1].",
        ))

    def test_same_number_of_something_else(self) -> None:
        # The user has six sites of each kind.
        self._check((
            "The microphone fails in a wind above 6 m/s [2].",
            "Four AA batteries last for six nights [2].",
            # A sentence that names the user is about the user's number.
            ("As you told me, the number is twelve [1].",
             "As you told me, the number is twelve."),
        ))
        # Small numbers are everywhere.
        self._check((
            "Look at these three points from the test plan [1].",
            ("The cubes are tested after three days [1].",
             "The cubes are tested after three days."),
        ), settled=("We agreed to test the cubes after 3, 7 and 28 days.",))

    def test_number_without_a_word_beside_it(self) -> None:
        """Any other word that both have in common is enough."""
        self._check((
            ("The threshold for the detector is 0.35 [1].",
             "The threshold for the detector is 0.35."),
            "In the open field, it was 0.35 [1].",
        ), settled=("Threshold of the detector: 0.35.",))

    def test_number_that_stands_for_something_else(self) -> None:
        # The words are all in the plan, but not together.
        self._check((
            ("The mix with 10 % of ash is the reference [1].",
             "The mix with 10 % of ash is the reference."),
            "The mix without ash is the reference [1].",
            "Four mixes are planned, one of them with 10 % of ash [1].",
        ), settled=(
            "From now on, the reference is the mix with 10 % of ash.",
        ), evidence=(_passage(1, "test_plan.md", (
            "## Mixes\n\nFour mixes are planned, with 0 %, 10 %, 20 % and "
            "30 % of ash. The mix without ash is the reference.")),))
        # Another passage has all the words, but there five is that of teams.
        answer = "Every site is recorded on five nights"
        plan = _passage(1, "plan.md", "Every site is recorded on 8 nights.")
        for text, expected in (
            ("Five teams record every site at night.", f"{answer}."),
            ("They recorded every site on five nights.", f"{answer} [1]."),
        ):
            self._check(((f"{answer} [1].", expected),), evidence=(
                plan, _passage(2, "teams.md", text)))

    def test_several_citations(self) -> None:
        # The forester does it every Monday: passage 2 has a part of this.
        text = "Ines changes the batteries every Monday"
        self._check((
            (f"{text} [1][2].", f"{text} [2]."),
            (f"{text} [1, 2].", f"{text} [2]."),
            (f"{text} [1] and [2].", f"{text} [2]."),
            (f"{text} [2] and [1].", f"{text} [2]."),
            (f"{text} [1], [2], and [2].", f"{text} [2] and [2]."),
            (f"{text}, as noted in [1] and [2].",
             f"{text}, as noted in [2]."),
            ("Ines changes the batteries [1, 2].",
             "Ines changes the batteries."),
            ("Ines changes the batteries [1] and [3].",
             "Ines changes the batteries."),
            # These name more passages than they have numbers.
            "Twelve sites [1-3].", "Twelve sites [1]-[3].",
            "Twelve sites [1] to [3].",
        ))

    def test_words_that_lead_to_the_citation_go_with_it(self) -> None:
        text = "Ines changes the batteries"
        self._check((
            (f"{text}, as noted in [2].", f"{text}."),
            (f"{text} as clearly stated in the document [2].", f"{text}."),
            (f"{text} according to [2]. It rains.", f"{text}. It rains."),
            (f"{text}, as per evidence **[2]**.", f"{text}."),
            (f'- "{text}" is directly supported by [2]', f'- "{text}"'),
            (f"{text} (see [2]).", f"{text}."),
            (f"{text} (Evidence [1], [2]). It rains.", f"{text}. It rains."),
            (f"{text} (Evidence [2], as you said).",
             f"{text} (as you said)."),
            (f"{text} **[2]**.", f"{text}."),
        ))

    def test_citation_that_its_sentence_needs_stays(self) -> None:
        self._check((
            # What it supports comes behind it.
            "Ines changes the batteries. According to [2], poles are made.",
            "The survey has twelve sites, and [1] states that rain matters.",
            "We survey twelve sites. However, [3] mentions six.",
            "We survey twelve sites. [1] is about the rain.",
            "In [1], twelve sites are named.",
            "- [2] Ines changes the batteries.",
            # Without it, the sentence is broken.
            "Ines changes the batteries, which comes from [2].",
            "That Ines changes the batteries is in [2].",
        ))


class TestRemoveUserMarks(unittest.TestCase):

    def _check(self, answers, known=()) -> None:
        """Compare answers with what is left of them."""

        for answer, expected in answers:
            with self.subTest(answer=answer):
                result, removed = remove_user_marks(answer, known)
                self.assertEqual(result, expected)
                self.assertEqual(removed > 0, answer != expected)

    def test_user_is_no_source(self) -> None:
        for mark in ("user", "User instruction", "user's decision",
                     "user decided", "as you told me", "You decided",
                     "you've agreed on", "your request", "based on user input",
                     "as the user has said", "user preferences"):
            self._check(((f"The poles are 4 m high [{mark}].",
                          "The poles are 4 m high."),))
        self._check((
            ("- Hall 5 [user].  \n- It is **0.50** **[user memory]**\n- [1]",
             "- Hall 5.  \n- It is **0.50**\n- [1]"),
            ("The plan has ten [1] [user memory]. Rain matters [2].",
             "The plan has ten [1]. Rain matters [2]."),
            ("Hall 5 [user decision], which is new.", "Hall 5, which is new."),
            ("Hall 5 \u2013 [you decided].", "Hall 5."),
            ("Hall 5 ([user input]).", "Hall 5."),
            ("Hall 5.\n[user instruction]\n\nRain.", "Hall 5.\n\nRain."),
            ("- [User instruction] It is Hall 5.", "- It is Hall 5."),
            ("**[You decided]**: It is Hall 5.", "It is Hall 5."),
        ))

    def test_sentence_keeps_the_words_that_it_needs(self) -> None:
        self._check((
            ("This is based on [user instruction].",
             "This is based on user instruction."),
            ("[User instruction] states that it is Hall 5.",
             "User instruction states that it is Hall 5."),
        ))

    def test_other_brackets_stay(self) -> None:
        self._check([(text, text) for text in (
            "Best regards,\n[Your Name]\n[Your Institution]",
            "Fill in the [user] field.", "The yeast has [PSI+] [1].",
            "Call `ask([user input])`.", "```\n[user instruction]\n```",
            "```\n[user instruction]", "See [you decided](https://a.org).",
            "| Hall 5 | [user decision] |", "[inferred from context]",
            "\\[user input]", "",
        )])

    def test_brackets_that_somebody_else_has_written_stay(self) -> None:
        text = "The form has the field [User input]."
        self._check(((text, text),), ("Fields: [user input], [date].",))


if __name__ == "__main__":
    unittest.main()
