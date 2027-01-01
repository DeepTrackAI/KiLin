"""Test the scan for every mention of a term, and what is said about it.

A scan must count an occurrence once although indexed passages overlap, and
give the place where it stands in the source. The terms come from the user's
words only; the router model here is a function that returns a fixed reply.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from kilin.tools import ToolRequest, ToolResult
from kilin.tools._shared.mentions import (
    collect_mentions,
    mention_evidence,
    mention_location,
    mention_snippet,
    other_spellings_note,
    scan_mentions,
)
from tests.kilin.tools._shared._pdf_support import pdf_chunk
from tests.kilin.tools._shared._support import (
    bind_sources,
    chunk,
    tool_context,
)


class TestScan(unittest.TestCase):
    """Find the occurrences of terms in indexed passages."""

    def test_overlapping_passages_count_once(self) -> None:
        scan = scan_mentions([
            chunk("a", "MRI of mice\nand MRI of rats", line=1),
            chunk("b", "and MRI of rats\nwithout it", line=2),
        ], ["MRI"])
        self.assertEqual([m.line for m in scan.mentions], [1, 2])
        self.assertEqual(scan.counts(), {Path("paper.md"): 2})
        self.assertEqual(scan.files_scanned, (Path("paper.md"),))

    def test_term_across_lines(self) -> None:
        scan = scan_mentions(
            [chunk("a", "One.\nThe gradient\ndescent ends.\nLast.", line=5)],
            ["gradient  descent"], context_lines=0,
        )
        mention, = scan.mentions
        self.assertEqual(scan.terms, ("gradient descent",))
        self.assertEqual((mention.line, mention.end_line), (6, 7))
        self.assertEqual(mention.context, "The gradient\ndescent ends.")
        self.assertEqual((mention.context_start, mention.context_end), (6, 7))
        self.assertEqual(mention.context[mention.offset:][:8], "gradient")

    def test_case_and_whole_words(self) -> None:
        passages = [chunk("a", "MRI, mri and MRIs")]
        for case_sensitive, whole_words, found in (
            (False, True, ["MRI", "mri"]), (True, True, ["MRI"]),
            (False, False, ["MRI", "mri", "MRI"]),
            (True, False, ["MRI", "MRI"]),
        ):
            with self.subTest(case=case_sensitive, whole=whole_words):
                scan = scan_mentions(
                    passages, ["MRI"], case_sensitive=case_sensitive,
                    whole_words=whole_words,
                )
                self.assertEqual([m.text for m in scan.mentions], found)

    def test_several_terms_and_chosen_files(self) -> None:
        passages = [chunk("a", "EEG then MRI", path="a.md"),
                    chunk("b", "MRI", path="b.md")]
        scan = scan_mentions(passages, ["MRI", "EEG", "CT", "MRI"])
        self.assertEqual([m.term for m in scan.mentions],
                         ["EEG", "MRI", "MRI"])
        self.assertEqual(scan.term_counts(), {"MRI": 2, "EEG": 1, "CT": 0})
        scan = scan_mentions(passages, ["MRI"], paths=[Path("b.md")])
        self.assertEqual(scan.counts(), {Path("b.md"): 1})

    def test_other_spellings_are_counted_apart(self) -> None:
        passages = [
            chunk("a", "A mill race, a mill_race and a Mill\nrace."),
            chunk("b", "The mill-race and the mill_race.", path="b.md"),
        ]
        scan = scan_mentions(passages, ["mill_race"])
        self.assertEqual([m.text for m in scan.mentions],
                         ["mill_race", "mill_race"])
        self.assertEqual(scan.counts(), {Path("paper.md"): 1, Path("b.md"): 1})
        self.assertEqual(scan.other_spellings,
                         (("mill race", 2), ("mill-race", 1)))
        self.assertEqual(
            other_spellings_note(scan), "Other spellings, not counted here: "
            "“mill race” (2), “mill-race” (1).")
        # What is asked for is none, and what is found twice counts once.
        scan = scan_mentions(passages, ["mill_race", "Mill race"])
        self.assertEqual(scan.term_counts(), {"mill_race": 2, "Mill race": 2})
        self.assertEqual(scan.other_spellings, (("Mill-race", 1),))
        scan = scan_mentions(passages, ["mill"])
        self.assertEqual(scan.other_spellings, ())
        self.assertEqual(other_spellings_note(scan), "")
        # Where capitals count, other ones are another spelling too.
        scan = scan_mentions(passages, ["mill_race"], case_sensitive=True)
        self.assertEqual(scan.term_counts(), {"mill_race": 2})
        self.assertEqual(
            scan.other_spellings,
            (("mill race", 1), ("Mill race", 1), ("mill-race", 1)))

    def test_wrong_requests(self) -> None:
        for terms, lines, message in (
            ([], 1, "At least one term"), ([""], 1, "At least one term"),
            (["MRI"], -1, "context_lines"),
        ):
            with self.subTest(terms=terms), self.assertRaisesRegex(
                ValueError, message
            ):
                scan_mentions([], terms, context_lines=lines)


class TestPresentation(unittest.TestCase):
    """Show a mention as evidence, as a place and as one line."""

    def test_evidence_of_a_pdf_page(self) -> None:
        scan = scan_mentions([
            pdf_chunk("a", "Before\nMRI here", page=3, line=4),
            pdf_chunk("b", "MRI there", page=4),
        ], ["MRI"])
        first, = mention_evidence(scan, 1)
        self.assertEqual(
            {name: first[name] for name in (
                "citation", "path", "page", "section", "kind", "start_line",
                "end_line", "text", "cell", "symbol",
            )},
            {"citation": 1, "path": Path("paper.pdf"), "page": 3,
             "section": "Page 3", "kind": "pdf_page", "start_line": 4,
             "end_line": 5, "text": "Before\nMRI here", "cell": None,
             "symbol": None},
        )
        self.assertEqual(len(mention_evidence(scan, 9)), 2)
        self.assertIn("4", mention_location(scan.mentions[1], "paper.pdf"))

    def test_evidence_of_code_and_notebooks(self) -> None:
        source = replace(
            chunk("a", "def fit():\n    run(MRI)", path="fit.py"),
            kind="python", symbol="fit",
        )
        mention, = scan_mentions([source], ["MRI"]).mentions
        self.assertEqual(mention.evidence(2)["symbol"], "fit")
        self.assertNotIn("page", mention.evidence(2))
        self.assertIn("fit", mention_location(mention, "fit.py"))
        cell = replace(chunk("b", "MRI", path="a.ipynb"), cell=7)
        mention, = scan_mentions([cell], ["MRI"]).mentions
        self.assertEqual(mention.evidence(1)["cell"], 7)
        self.assertNotIn("kind", replace(mention, kind=None).evidence(1))

    def test_one_line_of_text(self) -> None:
        text = "x" * 9 + " [3] some  MRI\nscan of mice " + "y" * 9
        mention, = scan_mentions([chunk("a", text)], ["MRI scan"]).mentions
        self.assertEqual(
            mention_snippet(mention, width=12),
            "…xxx (3) some **MRI scan** of mice yyyy…",
        )
        self.assertEqual(
            mention_snippet(mention),
            f"{'x' * 9} (3) some **MRI scan** of mice {'y' * 9}",
        )


class TestExcerpt(unittest.TestCase):
    """Show a place as it stands in its file."""

    def _shown(self, text, term="tide", kind="text", path="notes.md",
               **options):
        """Show every place of a term.

        Parameters
        ----------
        text: str
            Text of the file.
        term: str, optional
            The term. Defaults to "tide".
        kind: str, optional
            Kind of the passage. Defaults to that of ordinary text.
        path: str, optional
            Name of the file. Defaults to one with Markdown.
        **options
            Options of ``mention_snippet``.

        Returns
        -------
        list[str]
            One excerpt for each place.

        """

        source = replace(chunk("a", text, path=path), kind=kind)
        return [mention_snippet(mention, **options)
                for mention in scan_mentions([source], [term]).mentions]

    def test_line_of_code(self) -> None:
        for line, shown in (
            ("    low, tide = rows[1], rows[2]",
             "`low, tide = rows[1], rows[2]`"),
            ("def tide(**options):", "`def tide(**options):`"),
            ("tide = a * b * c | d  # <br>", "`tide = a * b * c | d  # <br>`"),
            # Code with backticks stands between more of them.
            ("\treturn `${tide}: ${height}`;",
             "``` return `${tide}: ${height}`; ```"),
            ("tide = '```'", "```` tide = '```' ````"),
        ):
            for kind in ("python_function", "matlab_script", "js_method",
                         "r_class", "json_key", "html_element",
                         "notebook_code"):
                with self.subTest(line=line, kind=kind):
                    self.assertEqual(self._shown(
                        f"before = [3]\n{line}\nafter()", kind=kind), [shown])

    def test_long_line_of_code(self) -> None:
        line = f"{'a' * 30} tide {'b' * 30}"
        for width, shown in (
            (31, f"`{line}`"),
            (11, f"…`{'a' * 10} tide {'b' * 10}`…"),
            # So few signs are not worth a cut.
            (28, f"`{line}`"), (27, f"…`{'a' * 26} tide {'b' * 26}`…"),
        ):
            with self.subTest(width=width):
                self.assertEqual(
                    self._shown(line, kind="js_function", width=width),
                    [shown])

    def test_name_on_two_lines_of_code(self) -> None:
        self.assertEqual(
            self._shown("x = 'low\n     tide'\ny = 1", "low tide",
                        kind="python_file"),
            ["`x = 'low tide'`"])

    def test_block_of_code_in_a_text(self) -> None:
        text = ("The tide is read.\n```bash\nharbour --tide rows[1]\n```\n"
                "Then the tide falls.\n```\nThe tide turns.")
        self.assertEqual(self._shown(text), [
            "The **tide** is read.", "`harbour --tide rows[1]`",
            "Then the **tide** falls.",
            # This block has no end, so it may be none.
            "The **tide** turns.",
        ])
        self.assertEqual(self._shown("Run:\n  ```tide\n  low\n  ```\n"),
                         ["```` ```tide ````"])

    def test_code_in_a_sentence(self) -> None:
        for text, shown in (
            # Bold type stands around the code. In it, stars would be code.
            ("Set `low_tide` in `rows[2]`.",
             "Set **`low_tide`** in `rows[2]`."),
            ("See ``tide``, not ```rows`[1]```.",
             "See **``tide``**, not ```rows`[1]```."),
            # Stars of its own would end the bold type.
            ("Give `**low_tide` [1].", "Give `**low_tide` (1)."),
        ):
            with self.subTest(text=text):
                self.assertEqual(
                    self._shown(text, "low_tide" if "_" in text else "tide"),
                    [shown])

    def test_no_cut_inside_of_marks(self) -> None:
        for text, width, shown in (
            # Short code is shown whole, long code not at all.
            ("It is `low` at tide and `high` later on.", 8,
             "…`low` at **tide** and `high`…"),
            ("It is `low_low_low` at tide and `high_high_high` later.", 8,
             "… at **tide** and …"),
            ("**It is low** at tide and **high** later on.", 8,
             "… at **tide** and **high**…"),
            # That with the term is always shown.
            ("It has `a long tide of a name` in it.", 3,
             "…**`a long tide of a name`**…"),
            ("It has **a long tide of a name** in it.", 3,
             "…**a long tide of a name**…"),
        ):
            with self.subTest(text=text):
                self.assertEqual(self._shown(text, width=width), [shown])

    def test_bold_text(self) -> None:
        self.assertEqual(
            self._shown("- **Low tide**: see `rows[1]` [7].", width=99),
            ["- **Low tide**: see `rows[1]` (7)."])

    def test_numbers_that_are_no_sources_of_the_answer(self) -> None:
        self.assertEqual(
            self._shown("[Note] the tide [3, 5\u20137] of rows[0] [see 2]."),
            ["[Note] the **tide** (3, 5\u20137) of rows[0] [see 2]."])

    def test_quotation_marks_of_latex(self) -> None:
        text = "The ``low tide'' and the ``high one''."
        self.assertEqual(self._shown(text, path="notes.tex"), [
            "The \u201clow **tide**\u201d and the \u201chigh one\u201d."])


class TestCollection(unittest.TestCase):
    """Take terms and documents from the question."""

    def setUp(self) -> None:
        """Prepare two files and a router model that names a term."""

        self.reply = {"terms": ["MRI"], "document": None}
        self.context = tool_context(
            chunks=[chunk("a", "MRI of mice", path="mice.md"),
                    chunk("b", "MRI and EEG", path="rats.md")],
            ask_router=Mock(side_effect=lambda *_: json.dumps(self.reply)),
            progress=Mock(), done=Mock(), trace_turn_id="t",
            trace=SimpleNamespace(
                emit=Mock(), include_content=False,
                span=lambda *_, **__: nullcontext(),
            ),
        )
        bind_sources(self.context)

    def _collect(self, question, text=None, **options):
        """Collect mentions with the usual options of a scan.

        Parameters
        ----------
        question: str
            The question.
        text: str | None, optional
            The question with earlier ones. Defaults to the question.
        **options
            Options of ``collect_mentions``.

        Returns
        -------
        MentionCollection | ToolResult
            What was found, or the answer without a scan.

        """

        settings = SimpleNamespace(
            case_sensitive=False, whole_words=True, context_lines=0
        )
        return collect_mentions(
            settings, ToolRequest(question, text or question), self.context,
            tool="example", **options,
        )

    def test_term_of_the_router_in_every_file(self) -> None:
        found = self._collect("Where is MRI mentioned?")
        self.assertEqual(found.summary["terms"], ["MRI"])
        self.assertEqual(found.summary["terms_from"], "router")
        self.assertEqual(found.summary["total_mentions"], 2)
        self.assertEqual(found.summary["files_with_mentions"], 2)
        self.assertIsNone(found.scope_note)
        self.assertEqual(found.unsearchable, ())

    def test_quoted_term_and_named_file(self) -> None:
        found = self._collect('List every "EEG" in rats.md')
        self.assertEqual(found.summary["terms_from"], "quoted")
        self.assertEqual(found.summary["scope"], ["rats.md"])
        self.assertEqual([m.text for m in found.scan.mentions], ["EEG"])
        self.assertIn("rats.md", found.scope_note)

    def test_named_file_and_the_others(self) -> None:
        found = self._collect("Where do rats.md and the other papers mention "
                              "MRI?")
        self.assertEqual([m.path.name for m in found.scan.mentions],
                         ["rats.md", "mice.md"])
        self.assertEqual(found.summary["scope"], [])
        self.assertIsNone(found.scope_note)

    def test_name_of_a_chosen_file_is_no_term(self) -> None:
        self.reply = {"terms": ["MRI", "rats"], "document": "rats.md"}
        found = self._collect("Where does rats.md mention MRI?")
        self.assertEqual(found.scan.terms, ("MRI",))
        self.assertEqual(found.summary["terms_as_scope"], ["rats"])
        self.reply = {"terms": ["rats"], "document": "rats.md"}
        found = self._collect("Where does rats.md mention rats?")
        self.assertEqual(found.scan.terms, ("rats",))

    def test_term_of_an_earlier_question(self) -> None:
        found = self._collect(
            "List every mention of it.",
            "List every mention of it.\nWhat is MRI?",
        )
        self.assertEqual(found.scan.terms, ("MRI",))
        self.assertEqual(self.context.ask_router.call_count, 2)

    def test_capitals_count_if_the_question_says_so(self) -> None:
        self.context.chunks = [chunk("a", "The Ebb and the ebb")]
        bind_sources(self.context)
        both = ["Ebb", "ebb"]
        for question, found in (
            ('Where is "Ebb" mentioned?', both),
            ('List every exact occurrence of "Ebb".', ["Ebb"]),
            ('Show me "Ebb" exactly as I typed it.', ["Ebb"]),
            ('Where does "Ebb" stand in capital letters?', ["Ebb"]),
            # This is about the number, not about the letters.
            ('How often exactly is "Ebb" mentioned?', both),
            # A sentence can begin with a name that has no capitals.
            ('List every exact occurrence of "ebb".', both),
            ('Where is "ebb" mentioned, case-sensitive?', ["ebb"]),
            ('Every exact mention of "ebb", case-sensitive.', ["ebb"]),
            ('Where is "ebb" mentioned, not case-sensitive?', both),
            ('Where is "Ebb" mentioned, case-insensitive?', both),
        ):
            with self.subTest(question=question):
                scan = self._collect(question).scan
                self.assertEqual([m.text for m in scan.mentions], found)
                self.assertEqual(scan.case_sensitive, len(found) == 1)

    def test_exact_in_an_earlier_question(self) -> None:
        self.context.chunks = [chunk("a", "MRI and mri")]
        bind_sources(self.context)
        found = self._collect(
            "Where are they?",
            "Where are they?\nCount every exact mention of MRI.",
        )
        self.assertEqual([m.text for m in found.scan.mentions], ["MRI"])

    def test_nothing_to_scan_for(self) -> None:
        for reply in ({"terms": ["CT"]}, {"terms": []}, "no JSON"):
            self.reply = reply
            with self.subTest(reply=reply):
                result = self._collect("List all mentions.")
                self.assertIsInstance(result, ToolResult)
                self.assertEqual(result.summary["terms"], [])
                self.assertEqual(result.evidence, ())
        self.context.ask_router = Mock(side_effect=RuntimeError("stopped"))
        self.context.trace.include_content = True
        result = self._collect("Where is MRI mentioned?")
        self.assertEqual(result.summary["terms"], [])
        self.assertEqual(
            self.context.trace.emit.call_args.kwargs["data"]["raw"],
            "failed: stopped",
        )

    def test_projects_without_text(self) -> None:
        self.context.chunks = []
        bind_sources(self.context, selected=[Path("scan.pdf")])
        result = self._collect("Where is MRI mentioned?")
        self.assertEqual(result.summary["unsearchable_files"], ["scan.pdf"])
        bind_sources(self.context, selected=[])
        result = self._collect("Where is MRI mentioned?")
        self.assertIsInstance(result, ToolResult)
        self.context.ask_router.reset_mock()
        result = self._collect("Where does missing.md mention MRI?")
        self.assertIn("missing.md", result.answer)
        self.context.ask_router.assert_not_called()


if __name__ == "__main__":
    unittest.main()
