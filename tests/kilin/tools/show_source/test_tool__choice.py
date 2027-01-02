"""Test which earlier answer a request means, and which part of its sources."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import Mock

from kilin.chunking import Chunk
from kilin.tools import EarlierTurn, ToolRequest, ToolResult
from kilin.tools import show_source as tool
from tests.kilin.tools._shared._pdf_support import pdf_chunk
from tests.kilin.tools._shared._support import chunk, run_context

FARM = (
    "The barn is built of oak. Its roof was mended in May.",
    "The pond is two metres deep. Carp live in it.",
    "The orchard has nine old trees. Six of them still have apples.",
    "The mill stands by the river. Its wheel turns only in spring.",
)


def _turn(
    said: str, texts: Sequence[str] = FARM, number: int = 1, **options,
) -> EarlierTurn:
    """Make an earlier turn whose passages have the numbers 1, 2, 3, ...

    Parameters
    ----------
    said: str
        The answer.
    texts: Sequence[str], optional
        The passages, each of a file of its own. Defaults to four about a
        farm.
    number: int, optional
        Number of the turn. Defaults to ``1``.
    **options
        Other fields of the turn.

    Returns
    -------
    EarlierTurn
        The turn.

    """

    places = range(len(texts))
    return EarlierTurn(
        number, "What is there?", texts=tuple(texts), answer=said,
        paths=tuple(chunk("a", "", path=f"{number}_{index + 1}.md").path
                    for index in places),
        lines=(1,) * len(texts), kinds=("text",) * len(texts),
        citations=tuple(index + 1 for index in places), **options)


def _show(
    question: str, *turns: EarlierTurn, reply: str = "It says so.",
) -> ToolResult:
    """Ask for the source of an earlier answer.

    Parameters
    ----------
    question: str
        The request.
    *turns: EarlierTurn
        The earlier turns, the last one first.
    reply: str, optional
        What the model writes. Defaults to a short explanation.

    Returns
    -------
    ToolResult
        What the tool returns.

    """

    passages = [
        replace(chunk(f"{path}", text, path=path.as_posix()), kind="text")
        for turn in turns for path, text in zip(turn.paths, turn.texts)]
    return tool.run(
        tool.SourceSettings(), ToolRequest(question, question, earlier=turns),
        run_context(passages, ask_model=Mock(return_value=reply)))


class TestPassages(unittest.TestCase):

    def _shown(self, said: str, question: str = "Show me that.") -> list[str]:
        """Return the files of the passages that are shown.

        Parameters
        ----------
        said: str
            The earlier answer.
        question: str, optional
            The request. Defaults to one that only points back.

        Returns
        -------
        list[str]
            The names of the files, in their order.

        """

        result = _show(question, _turn(said))
        self.assertEqual([item["citation"] for item in result.evidence],
                         list(range(1, len(result.evidence) + 1)))
        return [item["path"].name for item in result.evidence]

    def test_what_the_answer_cites(self) -> None:
        for said, shown in (
            ("There are carp [2].", ["1_2.md"]),
            ("There are carp [2] and apples [3].", ["1_2.md", "1_3.md"]),
            ("There are apples and carp [3, 2].", ["1_2.md", "1_3.md"]),
            # An index is no citation, and no passage has the number 9.
            ("`trees[1]` has apples [3].", ["1_3.md"]),
            ("There is a mill [4][9].", ["1_4.md"]),
        ):
            with self.subTest(said=said):
                self.assertEqual(self._shown(said), shown)

    def test_answer_that_cites_nothing(self) -> None:
        for said in ("The wheel turns in spring.", "The wheel turns [9].",
                     "`wheel[1]` turns."):
            with self.subTest(said=said):
                self.assertEqual(self._shown(said), ["1_4.md"])

    def test_more_passages_than_are_shown(self) -> None:
        said = "An oak barn, a deep pond, trees, a mill, a wheel [1, 2, 3, 4]."
        self.assertEqual(self._shown(said), ["1_1.md", "1_2.md", "1_4.md"])

    def test_passage_that_the_request_names(self) -> None:
        said = "Carp [2], apples on old trees [3] and a wheel [4]."
        for question, shown in (
            ("Show me the lines on the apples.", ["1_3.md"]),
            ("Show me the carp and the wheel.", ["1_2.md", "1_4.md"]),
            # Only the passage says this, and not the answer.
            ("Show me the relevant lines on the river.", ["1_4.md"]),
            ("Show me the lines on the moon.",
             ["1_2.md", "1_3.md", "1_4.md"]),
        ):
            with self.subTest(question=question):
                self.assertEqual(self._shown(said, question), shown)


    def test_more_passages_that_the_request_names(self) -> None:
        texts = ("An oak is an old tree.", "One tree has apples.",
                 "One tree has pears.", "One tree has plums.")
        result = _show(
            "Show me the lines on the oak tree.",
            _turn("A tree has apples, pears or plums [1, 2, 3, 4].", texts))
        self.assertEqual([item["path"].name for item in result.evidence],
                         ["1_1.md", "1_2.md", "1_3.md"])


class TestSentence(unittest.TestCase):

    def test_words_of_the_request_come_first(self) -> None:
        said = "Oak was used for the barn, and the roof was mended in May [1]."
        roof, oak = "Its roof was mended in May.", "The barn is built of oak."
        for question, marked in (
            ("Show me that sentence.", roof),
            ("Show me the sentence about the oak.", oak),
            ("Show me the sentence that names the roof.", roof),
            ("Show me the sentence about what it is built of.", oak),
        ):
            with self.subTest(question=question):
                self.assertIn(f"**{marked}**",
                              _show(question, _turn(said)).answer)


class TestTurn(unittest.TestCase):

    BELLS = (
        "The great bell was cast in Lund. It rings on holidays.",
        "The small bell hangs in the old mill.",
    )

    def _number(self, question: str, *turns: EarlierTurn) -> int:
        """Return the number of the turn whose source is shown.

        Parameters
        ----------
        question: str
            The request.
        *turns: EarlierTurn
            The earlier turns, the last one first. Defaults to one about a
            farm behind one about bells, which the router names.

        Returns
        -------
        int
            The number.

        """

        return _show(question, *(turns or (
            _turn("There are carp in the pond [2].", number=5, linked=False),
            _turn("It was cast in Lund [1].", self.BELLS, number=2),
        ))).summary["turn"]

    def test_request_that_only_points_back(self) -> None:
        for question in (
            "Show me that line.", "Where exactly does it say that?",
            "Can I see the passage, please?", "Open it for me.",
            # The last answer has this word too.
            "Show me that in the old files.",
        ):
            with self.subTest(question=question):
                self.assertEqual(self._number(question), 5)

    def test_request_that_says_what_it_is_about(self) -> None:
        for question, number in (
            ("Show me where it was cast.", 2),
            ("Show me the line on Lund.", 2),
            ("Show me the line on the holidays.", 2),
            ("Show me the line on the carp.", 5),
            ("Show me the line on the moon.", 5),
        ):
            with self.subTest(question=question):
                self.assertEqual(self._number(question), number)

    def test_request_that_names_a_file(self) -> None:
        bells = replace(_turn("It is old [1].", self.BELLS, number=2),
                        paths=(Path("towers.txt"), Path("mills.txt")))
        farm = _turn("There are carp [2].", number=5, linked=False)
        for question, number in (
            ("Show me that line in towers.txt.", 2),
            ("Show me that line.", 5),
        ):
            with self.subTest(question=question):
                self.assertEqual(self._number(question, farm, bells), number)
        bells = replace(bells, answer="They are old [1][2].")
        result = _show("Show me the line in mills.txt.", bells)
        self.assertEqual([item["path"].name for item in result.evidence],
                         ["mills.txt"])

    def test_request_that_names_an_answer(self) -> None:
        for question in (
            "Show me the source of your first answer.",
            "What did the question before that cite?",
            "Show me the lines from two replies ago.",
            "Show me the passage you had earlier.",
        ):
            with self.subTest(question=question):
                self.assertEqual(self._number(question), 2)

    def test_answers_without_sources(self) -> None:
        last = EarlierTurn(6, "Thanks!", answer="You are welcome.",
                           linked=False)
        farm = _turn("There are carp [2].", number=5, linked=False)
        self.assertEqual(self._number("Show me that.", last, farm), 5)
        result = _show("Show me that.", last)
        self.assertEqual((result.evidence, "turn" in result.summary),
                         ((), False))


class TestLinesOfASentence(unittest.TestCase):
    """Show the whole sentence if only some of its lines are cited."""

    TEXT = (
        "The farm is old. Its owner, who was a\ncarpenter before he had a "
        "farm and who\nknew the wood of each tree, built the\nbarn of oak, "
        "the gate of ash, and the\nladder of the mill of pine, brought\n"
        "down the river. He died last year."
    )
    SENTENCE = (
        "Its owner, who was a carpenter before he had a farm and who knew the "
        "wood of each tree, built the barn of oak, the gate of ash, and the "
        "ladder of the mill of pine, brought down the river."
    )

    def _shown(self, said: str, first: int, last: int) -> str:
        """Show some lines of the text that an earlier answer cites.

        Parameters
        ----------
        said: str
            The earlier answer.
        first: int
            The first line.
        last: int
            The last line.

        Returns
        -------
        str
            The answer.

        """

        passage = replace(chunk("a", self.TEXT, path="farm.txt"), kind="text")
        cited = "\n".join(self.TEXT.split("\n")[first - 1:last])
        turn = EarlierTurn(
            1, "What is there?", (passage.path,), (cited,), (first,),
            answer=said, kinds=("text",), citations=(1,))
        return tool.run(
            tool.SourceSettings(),
            ToolRequest("Show me that.", "Show me that.", earlier=(turn,)),
            run_context([passage], ask_model=Mock(return_value=""))).answer

    def test_sentence_around_the_cited_lines(self) -> None:
        for said, first, last, lines in (
            ("The **gate** [1].", 3, 5, "1-6"),
            ("The **gate** [1].", 4, 4, "1-6"),
            # He also died, but this is not in the cited lines.
            ("A gate [1]. He died last year.", 4, 4, "1-6"),
        ):
            with self.subTest(first=first):
                self.assertEqual(
                    self._shown(said, first, last),
                    f"**farm.txt:{lines}** [1]\n> The farm is old. "
                    f"**{self.SENTENCE}** He died last year.")

    def test_sentences_that_share_the_cited_line(self) -> None:
        self.assertIn("**The farm is old.**",
                      self._shown("An old **farm** [1].", 1, 1))
        self.assertIn(f"**{self.SENTENCE}**",
                      self._shown("The **owner** [1].", 1, 1))
        # Nothing tells which one is meant.
        self.assertEqual(
            self._shown("Oh [1].", 6, 6),
            f"**farm.txt:1-6** [1]\n> {self.SENTENCE} He died last year.")


    def test_passage_without_a_sentence(self) -> None:
        passage = replace(chunk("a", "Two barns", path="farm.txt"),
                          kind="text")
        turn = EarlierTurn(
            1, "What is there?", (passage.path,), (passage.text,), (1,),
            answer="Two barns [1].", kinds=("text",), citations=(1,))
        answer = tool.run(
            tool.SourceSettings(),
            ToolRequest("Show me that.", "Show me that.", earlier=(turn,)),
            run_context([passage], ask_model=Mock(return_value=""))).answer
        self.assertEqual(answer, "**farm.txt:1-1** [1]\n> Two barns")

    def test_sentence_on_two_pages(self) -> None:
        pages = (
            pdf_chunk("a", "The pond has carp in it.\nThe owner keeps his\n"
                      "ladders in the old barn.\nIn spring, he takes them",
                      page=1),
            pdf_chunk("b", "out to mend the roof of the mill.\nSix trees "
                      "still have apples.", page=2),
        )
        for number, said, meant in (
            (0, "His ladders are old [1].",
             "The owner keeps his ladders in the old barn."),
            (0, "He mends the roof [1].",
             "In spring, he takes them out to mend the roof of the mill."),
            (1, "He mends the roof [1].",
             "In spring, he takes them out to mend the roof of the mill."),
            (1, "There are apples [1].", "Six trees still have apples."),
        ):
            page = pages[number]
            turn = EarlierTurn(
                1, "What is there?", (page.path,), (page.text,),
                (page.start_line,), answer=said, pages=(number + 1,),
                kinds=(page.kind,), sections=(page.section,), citations=(1,))
            with self.subTest(said=said):
                answer = tool.run(
                    tool.SourceSettings(),
                    ToolRequest("Show it.", "Show it.", earlier=(turn,)),
                    run_context(pages, ask_model=Mock(return_value=""))
                ).answer
                self.assertIn(f"**{meant}**", answer)
                self.assertNotIn("saved earlier", answer)


class TestCode(unittest.TestCase):
    """Find cited code in the index again, with its lines of today."""

    def _shown(
        self, text: str, line: int, *indexed: tuple[int, str], **fields,
    ) -> tuple[str, dict]:
        """Show a passage of code that an earlier answer cites.

        Parameters
        ----------
        text: str
            The passage as it was saved.
        line: int
            Its first line at that time.
        *indexed: tuple[int, str]
            First line and text of each passage of the file in the index.
        **fields
            Other saved fields of the passage.

        Returns
        -------
        tuple[str, dict]
            The answer and its only evidence.

        """

        path = Path("farm.py")
        passages = [Chunk(f"{first}", path, code, first,
                          first + code.count("\n"), "python_function",
                          code.partition("(")[0].removeprefix("def "), None)
                    for first, code in indexed]
        turn = EarlierTurn(
            1, "How?", (path,), (text,), (line,), citations=(1,),
            answer="So [1].", kinds=("python_function",), **fields)
        ask = Mock(return_value="")
        result = tool.run(
            tool.SourceSettings(),
            ToolRequest("Explain it.", "Explain it.", earlier=(turn,)),
            run_context(passages, ask_model=ask))
        # Nothing is marked in code, and the model is not told so.
        self.assertIn(f"\n{text}\n", ask.call_args.args[1])
        self.assertNotIn(">>", ask.call_args.args[1])
        evidence, = result.evidence
        self.assertIn(f"\n```\n{text}\n```", result.answer)
        return result.answer.split("\n")[0], evidence

    def test_short_functions(self) -> None:
        one, two = "def one():\n    return 1", "def two():\n    return 2"
        line, evidence = self._shown(two, 4, (1, one), (4, two),
                                     symbols=("two",))
        self.assertEqual(line, "**farm.py:4-5 (two)** [1]")
        self.assertEqual((evidence["start_line"], evidence["text"]), (4, two))

    def test_empty_line_in_a_function(self) -> None:
        line, _ = self._shown("def one():\n    x = 1\n\n    return x", 1,
                              (1, "def one():\n    x = 1\n\n    return x"))
        self.assertEqual(line, "**farm.py:1-4** [1]")

    def test_place_with_the_lines_around_it(self) -> None:
        """The lines around a name can belong to two functions."""
        line, _ = self._shown(
            "    return 1\n\n\ndef two():\n    return 2", 2,
            (1, "def one():\n    return 1"), (5, "def two():\n    return 2"))
        self.assertEqual(line, "**farm.py:2-6** [1]")

    def test_code_that_has_moved(self) -> None:
        two = "def two():\n    return 2"
        line, evidence = self._shown(two, 4, (9, two))
        self.assertEqual(line, "**farm.py:9-10** [1]")
        self.assertEqual((evidence["start_line"], evidence["end_line"]),
                         (9, 10))
        # The nearest one, if there are two.
        line, _ = self._shown(two, 14, (1, two), (12, two))
        self.assertEqual(line, "**farm.py:12-13** [1]")

    def test_code_that_has_changed(self) -> None:
        for now in ("def two():\n    return 3", "def two():\n  return 2",
                    "def two():\n    x = 2\n    return 2", "return 2"):
            with self.subTest(now=now):
                line, _ = self._shown("def two():\n    return 2", 4, (4, now))
                self.assertIn("saved earlier", line)
        # A passage that was saved without its text is nowhere in the file.
        line, _ = self._shown("", 4, (4, "def two():\n    return 2"))
        self.assertIn("saved earlier", line)


if __name__ == "__main__":
    unittest.main()
