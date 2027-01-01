"""Unit tests for checking one paragraph with the model.

The model is a stub. Check what the prompts tell it, how replies are
parsed, when a reply is asked for once more, which suggested changes are
dropped, and how failed calls are reported.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
import unittest
from unittest.mock import Mock

from kilin._model_completion import IncompleteModelResponse
from kilin.tools.writing_check._checks import (
    LEVEL_GRAMMAR,
    LEVEL_STYLE,
    Glossary,
    check_document,
)
from kilin.tools.writing_check._document import read_document
from kilin.tools.writing_check._review import (
    CONTEXT_QUOTED,
    brief_prompt,
    document_brief,
    document_context,
    locate,
    paragraph_prompt,
    parse_findings,
    rejection,
    repeat_prompt,
    review_paragraph,
    trim_change,
)

LATEX = r"""\begin{document}
\section{Introduction}
Single-particle tracking (SPT) reveals diffusion of molecules in cells.
\section{Methods}
We tracks 120 particles in order to estimate
the diffusion \cite{a}. It was not trivial.
\section{Results}
The MSD grew linearly.
\end{document}
"""
CARD = {"title": "Diffusion in cells", "venue": "Biophys J",
        "aim": "Measure diffusion with SPT.", "year": "2020"}
REPLY = """Some thinking first.
ORIGINAL: We tracks
SUGGESTION: We tracked
REASON: agreement; methods in the past tense
ORIGINAL: "in order to estimate"
SUGGESTION: "to estimate"
REASON: concise
ORIGINAL: 120 particles
SUGGESTION: 100 particles
REASON: invented number
ORIGINAL: It was not trivial
SUGGESTION: It was trivial
REASON: drops the negation
ORIGINAL: words not in the text
SUGGESTION: other words
REASON: invented
ORIGINAL: the diffusion [cite]
SUGGESTION: the diffusion
REASON: drops the citation
"""


class TestPrompts(unittest.TestCase):

    def setUp(self) -> None:
        self.document = read_document(Path("draft.tex"), LATEX)
        _, _, self.glossary = check_document(self.document)

    def test_context_from_card_or_brief(self) -> None:
        self.assertEqual(
            document_context(CARD, "unused", self.glossary),
            "Title: Diffusion in cells\nVenue: Biophys J\n"
            "Aim: Measure diffusion with SPT.\n"
            "Acronyms defined in the document: SPT = Single-particle "
            "tracking.",
        )
        self.assertEqual(
            document_context(None, "A biophysics article.", Glossary()),
            "About the document: A biophysics article.",
        )
        self.assertEqual(document_context(None, "", Glossary()), "")

    def test_grammar_prompt(self) -> None:
        context = document_context(CARD, "", self.glossary)
        system, user = paragraph_prompt(
            LEVEL_GRAMMAR, self.document, 1, context
        )
        self.assertIn("copy editor", system)
        for part in (
            "Title: Diffusion in cells",
            "Section: 2 Methods (methods: what was done, usually in the "
            "past tense)",
            "Context, for reference only (do not check or quote it):\n"
            "Sentence before the paragraph: Single-particle tracking (SPT) "
            "reveals diffusion of molecules in cells.",
            'Paragraph to check:\n"""\nWe tracks 120 particles in order '
            'to estimate the diffusion [cite]. It was not trivial.\n"""',
            "Check only the paragraph between the triple quotes.",
            "Sentence after the paragraph: The MSD grew linearly.",
            "Find the grammar errors",
            "ORIGINAL:", "Write NONE",
        ):
            with self.subTest(part=part):
                self.assertIn(part, user)

    def test_long_neighbour_is_abbreviated_not_the_paragraph(self) -> None:
        """Bound optional context without shortening the checked text.

        """

        content = ("First sentence. " + "Context " * 400
                   + "\n\nTarget paragraph.\n")
        document = read_document(Path("long.txt"), content)
        system, prompt = paragraph_prompt(
            LEVEL_GRAMMAR, document, 1, ""
        )
        self.assertIn("[context abbreviated]", prompt)
        self.assertIn('Paragraph to check:\n"""\nTarget paragraph.',
                      prompt)
        self.assertLess(len(system) + len(prompt), 3000)

    def test_caption_panel_letters_are_explained(self) -> None:
        document = read_document(Path("a.txt"), (
            "Fig. 2. The pipeline. a Custom steps.\n\n"
            "Fig. 2 shows the pipeline.\n"
        ))
        caption, body = (
            paragraph_prompt(LEVEL_GRAMMAR, document, index, "")[1]
            for index in (0, 1)
        )
        self.assertIn("figure or table caption", caption)
        self.assertNotIn("figure or table caption", body)

    def test_style_prompt_and_first_paragraph(self) -> None:
        _, user = paragraph_prompt(LEVEL_STYLE, self.document, 0, "")
        self.assertIn("Suggest at most 5 changes", user)
        self.assertNotIn("Sentence before", user)
        self.assertIn("introduction: background", user)

    def test_brief(self) -> None:
        _, user = brief_prompt(self.document)
        self.assertIn("Headings: 1 Introduction; 2 Methods; 3 Results", user)
        self.assertIn("We tracks 120 particles", user)
        self.assertEqual(
            document_brief(self.document, Mock(return_value=" An  article.")),
            "An article.",
        )
        broken = Mock(side_effect=RuntimeError("down"))
        self.assertEqual(document_brief(self.document, broken), "")


class TestReplies(unittest.TestCase):

    def test_parse(self) -> None:
        self.assertEqual(parse_findings("NONE"), ([], True))
        found, complete = parse_findings(REPLY)
        self.assertTrue(complete)
        self.assertEqual(len(found), 6)
        self.assertEqual(found[:2], [
            ("We tracks", "We tracked",
             "agreement; methods in the past tense"),
            ("in order to estimate", "to estimate", "concise"),
        ])
        # The reason is one line; a NONE after the last block is not in it.
        self.assertEqual(
            parse_findings("ORIGINAL: one\nSUGGESTION: a single\nREASON: "
                           "precise NONE\nmore\n\nNONE"),
            ([("one", "a single", "precise")], True),
        )

    def test_labels_in_a_slightly_different_form(self) -> None:
        """Small letters, bold type, numbers and other endings are read."""

        findings = [("Two cat sleeps", "Two cats sleep", "plural"),
                    ("the dog bark", "the dog barks", "verb")]
        for form in (
            "Original: {0}\nSuggestion: {1}\nReason: {2}",
            "**ORIGINAL:** {0}\n**SUGGESTION:** {1}\n**REASON:** {2}",
            "**Original**: {0}\n**Suggestion**: {1}\n**Reason**: {2}",
            "**ORIGINAL: {0}**\n**SUGGESTION: {1}**\n**REASON: {2}**",
            "*Original:* {0}\n*Suggestion:* {1}\n*Reason:* {2}",
            "1. ORIGINAL: {0}\n   SUGGESTION: {1}\n   REASON: {2}",
            "2) **Original:** {0}\n   **Suggestion:** {1}\n"
            "   **Reason:** {2}",
            "- ORIGINAL: {0}\n- SUGGESTION: {1}\n- REASON: {2}",
            "> ORIGINAL: {0}\n> SUGGESTION: {1}\n> REASON: {2}",
            "ORIGINAL 1: {0}\nSUGGESTION 1: {1}\nREASON 1: {2}",
            "ORIGINAL (#1): {0}\nSUGGESTION (#1): {1}\nREASON (#1): {2}",
            "ORIGINAL : {0}\nSUGGESTED : {1}\nREASONING : {2}",
            "ORIGINAL：{0}\nSUGGESTIONS：{1}\nREASONS：{2}",
            "### Change\nORIGINAL:\n{0}\n\nSUGGESTION:\n{1}\n\nREASON:\n{2}",
        ):
            with self.subTest(form=form):
                blocks = [form.format(*finding) for finding in findings]
                for reply in (
                    "\n\n".join(blocks), "\n".join(blocks),
                    "\r\n\r\n".join(blocks).replace("\r", ""),
                    "Suggested changes:\n\n" + "\n\n---\n\n".join(blocks)
                    + "\n\nThe rest is correct.",
                    "```\n" + "\n\n".join(blocks) + "\n```",
                ):
                    self.assertEqual(parse_findings(reply), (findings, True))

    def test_the_form_filled_in_with_none(self) -> None:
        """NONE in each place of the form asks for no change."""

        good = "ORIGINAL: the dog bark\nSUGGESTION: the dog barks\nREASON: v"
        read = [("the dog bark", "the dog barks", "v")]
        for none in ("NONE", "None.", "**none**", "\"NONE\""):
            form = f"ORIGINAL: {none}\nSUGGESTION: {none}\nREASON: No errors."
            with self.subTest(none=none):
                self.assertEqual(parse_findings(form), ([], True))
                self.assertEqual(
                    parse_findings(f"{good}\n\n{form}"), (read, True))
        for old, new in (("none", "no one"), ("not one", "none")):
            change = f"ORIGINAL: {old}\nSUGGESTION: {new}\nREASON: word"
            with self.subTest(change=change):
                self.assertEqual(
                    parse_findings(change), ([(old, new, "word")], True))

    def test_a_note_is_no_suggestion(self) -> None:
        """An arrow tells what to change; it is not the new wording."""

        good = "ORIGINAL: the dog bark\nSUGGESTION: the dog barks\nREASON: v"
        read = [("the dog bark", "the dog barks", "v")]
        for note in ("\"a owl\" → \"an owl\"", "a owl -> an owl"):
            form = (f"ORIGINAL: There sat a owl in the tree.\n"
                    f"SUGGESTION: {note}\nREASON: article")
            with self.subTest(note=note):
                self.assertEqual(parse_findings(form), ([], False))
                self.assertEqual(
                    parse_findings(f"{form}\n\n{good}"), (read, False))
        arrows = "ORIGINAL: A → B go\nSUGGESTION: A → B goes\nREASON: v"
        self.assertEqual(
            parse_findings(arrows), ([("A → B go", "A → B goes", "v")], True))

    def test_a_heading_with_the_word_of_a_label(self) -> None:
        """A label without words behind it has nothing that could be lost."""

        good = "ORIGINAL: the dog bark\nSUGGESTION: the dog barks\nREASON: v"
        read = [("the dog bark", "the dog barks", "v")]
        for reply in (
            f"**Suggestions:**\n\n{good}", f"Suggestions:\n---\n1. {good}",
            f"Original:\n\n{good}", f"{good}\n\nORIGINAL:",
        ):
            with self.subTest(reply=reply):
                self.assertEqual(parse_findings(reply), (read, True))
        for reply, found in (
            (f"Suggestions: \"a dog\" → \"dogs\"\n\n{good}", read),
            (f"Suggestions:\n- a dog → dogs\n\n{good}", read),
            ("Suggestions:", []), ("ORIGINAL:\nSUGGESTION:\nREASON:", []),
        ):
            with self.subTest(reply=reply):
                self.assertEqual(parse_findings(reply), (found, False))

    def test_signs_around_the_words(self) -> None:
        """Marks that the model puts around its words are not theirs."""

        for original in (
            '"the dog bark"', "“the dog bark”", "'the dog bark'",
            "‘the dog bark’", "„the dog bark“", "”the dog bark”",
            "«the dog bark»", "»the dog bark«",
            "`the dog bark`", "<the dog bark>", "**the dog bark**",
            "**“the dog bark”**", "the dog **bark**",
        ):
            with self.subTest(original=original):
                suggestion = original.replace("bark", "barks")
                self.assertEqual(
                    parse_findings(f"ORIGINAL: {original}\nSUGGESTION: "
                                   f"{suggestion}\nREASON: verb"),
                    ([("the dog bark", "the dog barks", "verb")], True),
                )

    def test_a_reason_keeps_the_marks_of_its_own_words(self) -> None:
        """Remove marks around a reason, not those of its first and last word.

        """

        for reason, shown in (
            ('"bark" does not agree with "dog"', None),
            ("“bark” does not agree with “dog”", None),
            ("'bark' does not agree with 'dog'", None),
            ("`bark` does not agree with `dog`", None),
            ('"bark" is plural', None),
            # Marks of two kinds around the first word, or the last.
            ("\"bark” does not agree with “dog”", None),
            ('“bark” does not agree with “dog"', None),
            ('"agreement"', "agreement"),
            ("“it's singular”", "it's singular"),
            ("<verb after “dog”>", "verb after “dog”"),
        ):
            with self.subTest(reason=reason):
                self.assertEqual(
                    parse_findings("ORIGINAL: the dog bark\nSUGGESTION: the "
                                   f"dog barks\nREASON: {reason}"),
                    ([("the dog bark", "the dog barks", shown or reason)],
                     True),
                )
        # Words of the text lose the marks around them also if they have
        # some inside: the paragraph decides whether they fit.
        self.assertEqual(
            parse_findings('ORIGINAL: "the "old" dog bark"\nSUGGESTION: "the '
                           '"old" dog barks"\nREASON: verb')[0],
            [('the "old" dog bark', 'the "old" dog barks', "verb")],
        )

    def test_bold_signs_of_the_paragraph_stay(self) -> None:
        reply = ("**ORIGINAL:** the value x**2 are\n**SUGGESTION:** the "
                 "value x**2 is\n**REASON:** verb")
        self.assertEqual(
            parse_findings(reply, "Here the value x**2 are large."),
            ([("the value x**2 are", "the value x**2 is", "verb")], True),
        )

    def test_nothing_to_change(self) -> None:
        """Only NONE says that a paragraph has no errors."""

        for reply in ("NONE", "None.", "**NONE**", '"NONE"', "- NONE",
                      "```\nNONE\n```", "NONE\n\nThe text is correct.",
                      "The text is correct, so:\n\nNONE",
                      "<think>\nORIGINAL: this?\n</think>\n\nNONE"):
            with self.subTest(reply=reply):
                self.assertEqual(parse_findings(reply), ([], True))
        for reply in ("The text is correct.", "Nonetheless, it is fine.",
                      "It is fine, with none of the usual errors.", ""):
            with self.subTest(reply=reply):
                self.assertEqual(parse_findings(reply), ([], False))

    def test_what_cannot_be_read_is_noticed(self) -> None:
        """Nothing is lost without a word, and no label becomes a text."""

        good = "ORIGINAL: the dog bark\nSUGGESTION: the dog barks\nREASON: v"
        read = [("the dog bark", "the dog barks", "v")]
        for reply, found in (
            # Other words for the labels, or none.
            (good.replace("SUGGESTION", "CORRECTION"), []),
            (good.replace("ORIGINAL", "BEFORE"), []),
            ('"the dog bark" → "the dog barks"', []),
            ("| Original | Suggestion |\n| the dog bark | barks |", []),
            ('{\n"ORIGINAL": "the dog bark",\n"SUGGESTION": "x",\n'
             '"REASON": "y"\n}', []),
            (good.replace("\n", " "), []),
            # A line is missing, in the last block, the first and between.
            ("ORIGINAL: a\nSUGGESTION: b\n", []),
            ("ORIGINAL: a\nSUGGESTION: b\n\n" + good, read),
            (good + "\n\nSUGGESTION: b\nREASON: c\n\n" + good, read * 2),
            (good + "\n\nORIGINAL: a\nREASON: c\nSUGGESTION: b", read),
            ("ORIGINAL:\nSUGGESTION: b\nREASON: c\n" + good, read),
        ):
            with self.subTest(reply=reply):
                self.assertEqual(parse_findings(reply), (found, False))

    def test_rejection(self) -> None:
        glossary = Glossary({"SPT": "single-particle tracking"},
                            {"data set": "dataset"}, "UK")
        paragraph = ("SPT of 12 cells did not use the dataset [cite], as "
                     "shown in (ref).")
        for original, suggestion, reason in (
            ("SPT of 12 cells", "Tracking of 12 cells", "it removes “SPT”"),
            ("of 12 cells", "of 13 cells", "it changes numbers"),
            ("did not use", "used", "it changes a negation"),
            ("the dataset [cite]", "the dataset", "it changes citations"),
            ("use the dataset", "use the data set", "it removes “dataset”"),
            ("did not use", "did not employ the data set",
             "it writes “data set”, which the document does not use"),
            ("other words", "new words", "the words are not in the "
             "paragraph"),
            ("did not use", "did  not use", "nothing changes"),
            ("as shown in (ref)", "as seen in (ref)", ""),
            ("did not use the", "would not use the",
             "it changes a hedge or modal verb"),
        ):
            with self.subTest(original=original):
                self.assertEqual(
                    rejection(LEVEL_GRAMMAR, original, suggestion, paragraph,
                              glossary),
                    reason,
                )

    def test_a_piece_does_not_replace_the_whole(self) -> None:
        """Tell the quoted error from a cut that an author can want."""

        nest = "The nest in the the oak were empty after the storm."
        for level, original, suggestion, dropped in (
            # The error, the right words, and the beginning.
            (LEVEL_GRAMMAR, nest, "the the", True),
            (LEVEL_GRAMMAR, nest, "the oak", True),
            (LEVEL_GRAMMAR, nest, "“The nest”", True),
            (LEVEL_STYLE, nest, "in the the oak", True),
            # A grammar check removes only what stands there twice, or the
            # small words of a sentence that was begun twice.
            (LEVEL_GRAMMAR, "in the old oak in the old oak",
             "in the old oak", False),
            (LEVEL_GRAMMAR, "They have built they built a nest.",
             "They built a nest.", False),
            (LEVEL_GRAMMAR, "What one sees here is that the nest is empty.",
             "The nest is empty.", True),
            # A style check may shorten at the beginning or at the end.
            (LEVEL_STYLE, "What one sees here is that the nest is empty.",
             "The nest is empty.", False),
            (LEVEL_STYLE, "the nest is empty at this moment in time",
             "the nest is empty", False),
            # Two words less, other words, and words that are to go.
            (LEVEL_GRAMMAR, "in the oak in", "the oak", False),
            (LEVEL_GRAMMAR, nest, nest.replace("the the oak were",
                                               "the oak was"), False),
            (LEVEL_GRAMMAR, "in the old oak", "", False),
            (LEVEL_GRAMMAR, "empty for the reason that a storm came",
             "empty because a storm came", False),
            (LEVEL_STYLE, "empty for the reason that a storm came",
             "empty because a storm came", False),
        ):
            with self.subTest(level=level, suggestion=suggestion):
                self.assertEqual(
                    rejection(level, original, suggestion, original,
                              Glossary()),
                    "it is only a piece of the original" if dropped else "",
                )
        # What a piece changes besides is the clearer reason.
        self.assertEqual(
            rejection(LEVEL_GRAMMAR, "The nest in the oak held 3 eggs.",
                      "the oak", "The nest in the oak held 3 eggs.",
                      Glossary()),
            "it changes numbers",
        )


class TestLocate(unittest.TestCase):

    def test_quotes_dashes_case_and_ends(self) -> None:
        paragraph = ("We used “single-particle” tracking – a method. It is "
                     "fast.")
        for quote, words in (
            ('we used "single-particle" tracking',
             "We used “single-particle” tracking"),
            ("tracking - a method.", "tracking – a method."),
            ("...It is fast.", "It is fast"),
            ("It is fast", "It is fast"),
        ):
            with self.subTest(quote=quote):
                found = locate(quote, paragraph)
                self.assertIsNotNone(found)
                assert found is not None
                self.assertEqual(found[0], words)
                self.assertEqual(paragraph[found[1]:].startswith(words),
                                 True)
        self.assertIsNone(locate("not here", paragraph))

    def test_a_quote_cut_inside_a_word_is_not_found(self) -> None:
        paragraph = "Graph analysis, statistical comparison and tests."
        self.assertIsNone(locate("analysis, statisti", paragraph))
        self.assertIsNone(locate("tatistical", paragraph))
        # The same words later in the paragraph as a whole word are found.
        self.assertEqual(
            locate("test", "Tests and a test."), ("test", 12),
        )

    def test_kept_finding_quotes_the_paragraph(self) -> None:
        document = read_document(
            Path("a.txt"), "We used “raw” data in the the analysis."
        )
        reply = ('ORIGINAL: we used "raw" data\nSUGGESTION: We used the '
                 'raw data\nREASON: article\n')
        kept, dropped, _ = review_paragraph(
            LEVEL_GRAMMAR, document, 0, "", Glossary(),
            Mock(return_value=reply),
        )
        self.assertEqual(dropped, [])
        self.assertEqual(kept[0].original, "We used “raw” data")


class TestTrim(unittest.TestCase):

    def test_cut_to_the_changed_words(self) -> None:
        for words, suggestion, expected in (
            ("the simulation and any network form one differentiable "
             "graph, so gradients reach",
             "the simulation and any network form a single differentiable "
             "graph, so gradients reach",
             ("network form one differentiable graph,",
              "network form a single differentiable graph,", 23)),
            ("We tracks", "We tracked", ("We tracks", "We tracked", 0)),
            ("the experiment itself the central object",
             "the experiment itself as the central object",
             ("experiment itself the central",
              "experiment itself as the central", 4)),
        ):
            with self.subTest(words=words):
                self.assertEqual(trim_change(words, suggestion), expected)


class TestReviewParagraph(unittest.TestCase):

    def setUp(self) -> None:
        self.document = read_document(Path("draft.tex"), LATEX)
        _, _, self.glossary = check_document(self.document)

    def test_kept_and_dropped(self) -> None:
        kept, dropped, failure = review_paragraph(
            LEVEL_GRAMMAR, self.document, 1, "", self.glossary,
            Mock(return_value=REPLY),
        )
        self.assertEqual(
            [(f.line, f.level, f.check, f.original, f.suggestion)
             for f in kept],
            [(5, LEVEL_GRAMMAR, "model", "We tracks", "We tracked"),
             (5, LEVEL_GRAMMAR, "model", "in order to estimate",
              "to estimate")],
        )
        self.assertEqual(failure, "")
        self.assertEqual(
            [item.why for item in dropped],
            ["it changes numbers", "it changes a negation",
             "the words are not in the paragraph", "it changes citations"],
        )

    def test_failed_calls(self) -> None:
        for error, start in (
            (RuntimeError("down"), "Model error: down"),
            (IncompleteModelResponse("cut", reason="token_limit"),
             "Not completed (token_limit)"),
        ):
            with self.subTest(error=error):
                kept, dropped, failure = review_paragraph(
                    LEVEL_STYLE, self.document, 1, "", self.glossary,
                    Mock(side_effect=error),
                )
                self.assertEqual((kept, dropped), ([], []))
                self.assertTrue(failure.startswith(start))

    def _review(self, *replies) -> tuple[list, list, str, Mock]:
        """Check a paragraph with one reply, or error, for each request."""

        model = Mock(side_effect=replies)
        kept, dropped, failure = review_paragraph(
            LEVEL_GRAMMAR, self.document, 1, "Title: Diffusion",
            self.glossary, model,
        )
        return ([(f.original, f.suggestion, f.reason) for f in kept],
                [item.why for item in dropped], failure, model)

    def test_a_reply_that_cannot_be_read_is_asked_for_once_more(self) -> None:
        reply = '"We tracks" should be "We tracked", because it is past.'
        kept, dropped, failure, model = self._review(
            reply, "ORIGINAL: We tracks\nSUGGESTION: We tracked\nREASON: past"
        )
        self.assertEqual(kept, [("We tracks", "We tracked", "past")])
        self.assertEqual((dropped, failure), ([], ""))
        first, second = (call.args for call in model.call_args_list)
        self.assertEqual(second[0], first[0])
        self.assertEqual(second[1], repeat_prompt(
            self.document.paragraphs[1].text, reply))
        for part in ("We tracks 120 particles in order to estimate", reply,
                     "ORIGINAL: <", "SUGGESTION: <", "REASON: <", "NONE"):
            with self.subTest(part=part):
                self.assertIn(part, second[1])
        # The two requests describe the form in the same words.
        form = first[1][first[1].index("ORIGINAL: <"):
                        first[1].index("\n\nWrite NONE")]
        self.assertIn(form, second[1])
        self.assertLess(len(second[1]), len(first[1]))

    def test_a_reply_that_can_be_read_is_not_asked_for_again(self) -> None:
        for reply in ("NONE", REPLY, REPLY.replace("SUGGESTION", "Suggested")):
            with self.subTest(reply=reply[:30]):
                self.assertEqual(self._review(reply)[3].call_count, 1)

    def test_findings_of_both_replies_are_kept_once(self) -> None:
        tracks = "ORIGINAL: We tracks\nSUGGESTION: We tracked\nREASON: {}"
        concise = ("ORIGINAL: in order to estimate\n{}: to estimate\n"
                   "REASON: concise")
        for again in (
            tracks.format("past") + "\n\n" + concise.format("SUGGESTION"),
            concise.format("SUGGESTION"),
        ):
            with self.subTest(again=again):
                kept, _, failure, _ = self._review(
                    tracks.format("agreement") + "\n\n"
                    + concise.format("BETTER"), again,
                )
                self.assertEqual(kept, [
                    ("We tracks", "We tracked", "agreement"),
                    ("in order to estimate", "to estimate", "concise"),
                ])
                self.assertEqual(failure, "")

    def test_a_reply_that_stays_unreadable_is_reported(self) -> None:
        """Keep what could be read, and say that something is missing."""

        half = ("ORIGINAL: We tracks\nSUGGESTION: We tracked\nREASON: past\n"
                "\nORIGINAL: It was not trivial")
        found = [("We tracks", "We tracked", "past")]
        incomplete = IncompleteModelResponse("cut", reason="token_limit")
        for replies, expected in (
            (("It is past.", "It is past."), []), ((half, half), found),
            ((half, "It is past."), found), (("It is past.", half), found),
            ((half, RuntimeError("down")), found),
            ((half, incomplete), found),
        ):
            with self.subTest(replies=replies):
                kept, _, failure, model = self._review(*replies)
                self.assertEqual(kept, expected)
                self.assertIn("could not be read", failure)
                self.assertEqual(model.call_count, 2)

    def test_no_changes_in_other_words(self) -> None:
        kept, dropped, failure, _ = self._review("It is correct.", "NONE")
        self.assertEqual((kept, dropped, failure), ([], [], ""))

    def test_quotes_from_the_context_are_dropped_as_such(self) -> None:
        reply = ("ORIGINAL: The MSD grew linearly\nSUGGESTION: The MSD "
                 "increased linearly\nREASON: clearer\n")
        kept, dropped, _ = review_paragraph(
            LEVEL_STYLE, self.document, 1, "", self.glossary,
            Mock(return_value=reply),
        )
        self.assertEqual(kept, [])
        self.assertEqual([item.why for item in dropped], [CONTEXT_QUOTED])

    def test_kept_findings_are_trimmed(self) -> None:
        reply = ("ORIGINAL: We tracks 120 particles in order to estimate\n"
                 "SUGGESTION: We tracks 120 particles to estimate\n"
                 "REASON: concise\n")
        kept, _, _ = review_paragraph(
            LEVEL_STYLE, self.document, 1, "", self.glossary,
            Mock(return_value=reply),
        )
        self.assertEqual((kept[0].original, kept[0].suggestion),
                         ("120 particles in order to estimate",
                          "120 particles to estimate"))

    def test_only_a_style_check_shortens_a_sentence(self) -> None:
        reply = ("ORIGINAL: We tracks 120 particles in order to estimate\n"
                 "SUGGESTION: We tracks 120 particles\nREASON: shorter")
        for level, dropped in ((LEVEL_GRAMMAR, 1), (LEVEL_STYLE, 0)):
            with self.subTest(level=level):
                found = review_paragraph(
                    level, self.document, 1, "", self.glossary,
                    Mock(return_value=reply),
                )
                self.assertEqual(len(found[1]), dropped)
                self.assertEqual(len(found[0]), 1 - dropped)

    def test_style_keeps_at_most_five(self) -> None:
        block = ("ORIGINAL: It was not trivial\nSUGGESTION: It was not "
                 "easy\nREASON: plainer\n")
        kept, _, _ = review_paragraph(
            LEVEL_STYLE, self.document, 1, "", self.glossary,
            Mock(return_value=block * 7),
        )
        self.assertEqual(len(kept), 5)


class TestScientificClaimSafety(unittest.TestCase):
    """Reject visible claim reversals without claiming semantic proof.

    """

    def test_model_findings_reject_claim_reversals(self) -> None:
        """Guard meaning-bearing scientific polarity and direction words.

        """

        from kilin.tools.writing_check._checks import Glossary
        from kilin.tools.writing_check._review import meaning_change

        for before, after in (
            ("improved survival", "reduced survival"),
            ("increased from baseline", "decreased from baseline"),
            ("correlation was positive", "correlation was negative"),
            ("treatment was effective", "treatment was ineffective"),
            ("samples were included", "samples were excluded"),
            ("significant results", "insignificant results"),
            ("not measured", "never measured"),
        ):
            with self.subTest(before=before, after=after):
                self.assertTrue(meaning_change(before, after, Glossary()))

    def test_author_year_citations_are_kept(self) -> None:
        """Drop changes to the works author-year citations cite."""

        from kilin.tools.writing_check._checks import Glossary
        from kilin.tools.writing_check._review import meaning_change

        for before, after, why in (
            ("as shown (Smith et al., 2020).",
             "as was shown (Smith et al., 2020).", ""),
            ("as shown (Smith et al., 2020).",
             "Smith et al. (2020) showed it.", ""),
            ("as shown (Smith et al., 2020).",
             "as shown (Smyth et al., 2020).", "it changes citations"),
            ("as shown (Smith and Lee, 2020a).",
             "as shown (Smith and Lee, 2020b).", "it changes citations"),
            ("as shown (Smith et al., 2020; Lee 2019).",
             "as shown (Lee 2019).", "it changes citations"),
            ("as shown (The pandas development team, 2020).",
             "as shown (The PyTorch development team, 2020).",
             "it changes citations"),
            ("The pandas development team (2020) reported results.",
             "The PyTorch development team (2020) reported results.",
             "it changes citations"),
            ("as shown (The pandas development team, 2020).",
             "The pandas development team (2020) showed this.", ""),
        ):
            with self.subTest(after=after):
                self.assertEqual(
                    meaning_change(before, after, Glossary()), why
                )

    def test_corporate_citations_are_not_interchangeable(self) -> None:
        """Two-word and linked organization names are citation identity.

        """

        from kilin.tools.writing_check._checks import Glossary
        from kilin.tools.writing_check._review import meaning_change

        for original, changed in (
            ("European Commission", "Federal Commission"),
            ("United Nations", "African Nations"),
            ("National Institutes of Health", "Department of Health"),
        ):
            for before, after in (
                (f"as shown ({original}, 2020).",
                 f"as shown ({changed}, 2020)."),
                (f"{original} (2020) reported this.",
                 f"{changed} (2020) reported this."),
            ):
                with self.subTest(before=before, after=after):
                    self.assertEqual(
                        meaning_change(before, after, Glossary()),
                        "it changes citations",
                    )
        self.assertEqual(
            meaning_change(
                "as shown (European Commission, 2020).",
                "European Commission (2020) showed this.", Glossary(),
            ),
            "",
        )

    def test_rewrite_options_share_the_same_safeguards(self) -> None:
        """Reject unsafe options in the paragraph rewrite path.

        """

        from kilin.tools.writing_check._checks import Glossary
        from kilin.tools.writing_check._followup import option_rejection

        before = "The treatment improved survival."
        after = "The treatment reduced survival."
        self.assertTrue(
            option_rejection(before, after, before, Glossary())
        )

    def test_relocated_claims_and_subjects_are_rejected(self) -> None:
        """Preserve not only protected words, but also their placement.

        """

        from kilin.tools.writing_check._checks import Glossary
        from kilin.tools.writing_check._review import meaning_change

        for before, after in (
            (
                "Treatment A was effective; treatment B was ineffective.",
                "Treatment B was effective; treatment A was ineffective.",
            ),
            (
                "Drug alpha improved, but drug beta declined.",
                "Drug beta improved, but drug alpha declined.",
            ),
            (
                "Treatment A was not effective; B was effective.",
                "Treatment A was effective; B was not effective.",
            ),
            (
                "Treatment A had positive results; B had negative ones.",
                "Treatment A had negative results; B had positive ones.",
            ),
            (
                "Treatment A was effective.",
                "Treatment B was effective.",
            ),
        ):
            with self.subTest(before=before):
                why = meaning_change(before, after, Glossary())
                self.assertTrue(why, (before, after))

    def test_a_claim_does_not_hold_other_sentences(self) -> None:
        """Compare each sentence with its new wording, not the whole text.

        """

        from kilin.tools.writing_check._checks import Glossary
        from kilin.tools.writing_check._review import meaning_change

        subject = "it changes a scientific subject identifier"
        swapped = "it moves claim-sensitive language between subjects"
        moved = "it relocates a negation, hedge or claim-sensitive term"
        for before, after, why in (
            # Another order in a sentence without a claim.
            ("In autumn, the geese fly south. Some may stay.",
             "The geese fly south in autumn. Some may stay.", ""),
            ("The pond is often frozen. With a net, the boys catches a pike.",
             "The pond is often frozen. The boys catch a pike with a net.",
             ""),
            ("Of the two mills, one burned down. It was not rebuilt. In 1890, "
             "the other closed.",
             "One of the two mills burned down. It was not rebuilt. The other "
             "closed in 1890.", ""),
            # The claim itself in another order, or in another sentence.
            ("In autumn, most geese fly south. Ducks stay.",
             "In autumn, geese fly most south. Ducks stay.", swapped),
            ("Some geese may stay. The ducks fly south.",
             "Some geese stay. The ducks may fly south.", moved),
            # The claim about the subject of another sentence.
            ("The geese are safe. The ducks were counted.",
             "The ducks are safe. The geese were counted.", swapped),
            ("Pond A is safe. Pond B froze.",
             "Pond B is safe. Pond A froze.", subject),
            ("Pond A1 is safe. Pond A2 froze.",
             "Pond A2 is safe. Pond A1 froze.", subject),
            # Another subject in a sentence without a claim.
            ("Pond A froze first. The pike may die.",
             "Pond B froze first. The pike may die.", subject),
            ("Pond A froze before pond B. The pike may die.",
             "Pond B froze before pond A. The pike may die.", subject),
            ("Pond A1 froze before pond A2, and the pike may die.",
             "Pond A2 froze before pond A1, and the pike may die.", subject),
            # As a whole: the same order, and another number of sentences.
            ("The ice melts. Then it may break.",
             "The ice melts then. It may break.", ""),
            ("In autumn, the geese fly south. Some may stay.",
             "The geese fly south. This is in autumn. Some may stay.",
             swapped),
        ):
            with self.subTest(after=after):
                self.assertEqual(
                    meaning_change(before, after, Glossary()), why
                )

    def test_an_article_is_no_subject(self) -> None:
        """Tell "A drake lost ..." from "A was effective".

        """

        from kilin.tools.writing_check._checks import Glossary
        from kilin.tools.writing_check._review import meaning_change

        for before, after, kept in (
            ("A drake lost its ring. Most ducks have one.",
             "Its ring was lost by a drake. Most ducks have one.", True),
            ("Each spring a pair build a nest. It may fall.",
             "A pair builds a nest each spring. It may fall.", True),
            ("A higher nests are safe.", "Higher nests are safe.", True),
            ("A a higher nest is safe.", "A higher nest is safe.", True),
            ("A was safe.", "B was safe.", False),
            ("A was safe.", "It was safe.", False),
            ("A and B are safe.", "C and B are safe.", False),
            ("A, B and C are safe.", "B and C are safe.", False),
            ("A grew faster than B. It is safe.",
             "B grew faster than A. It is safe.", False),
            ("Pond A froze. It is safe.", "A pond froze. It is safe.", False),
            # Other capitals at the beginning are names.
            ("B froze first. It is safe.", "C froze first. It is safe.",
             False),
            ("IT rooms closed. It is safe.", "OR rooms closed. It is safe.",
             False),
        ):
            with self.subTest(before=before, after=after):
                self.assertEqual(
                    not meaning_change(before, after, Glossary()), kept
                )

    def test_benign_grammar_edits_remain_possible(self) -> None:
        """Changing a function word need not move a scientific claim.

        """

        from kilin.tools.writing_check._checks import Glossary
        from kilin.tools.writing_check._review import meaning_change

        self.assertEqual(
            meaning_change(
                "Treatment A were effective.",
                "Treatment A was effective.", Glossary(),
            ),
            "",
        )

    def test_rewrite_rejects_subject_swap_with_unchanged_word_counts(
        self,
    ) -> None:
        """Rewrites use the same scientific claim-order safeguards.

        """

        from kilin.tools.writing_check._checks import Glossary
        from kilin.tools.writing_check._followup import option_rejection

        original = (
            "Treatment A was effective; treatment B was ineffective."
        )
        changed = (
            "Treatment B was effective; treatment A was ineffective."
        )
        self.assertTrue(
            option_rejection(original, changed, original, Glossary())
        )

if __name__ == "__main__":
    unittest.main()
