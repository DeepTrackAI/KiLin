"""Unit tests for reading a document into sections and paragraphs.

Check LaTeX, Markdown and plain text: section numbers and ranges, the
lines left out as not prose, paragraph boundaries and positions, and the
readable text given to the model.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
import unittest

from kilin.sources import SourceFile
from kilin.sources._extraction import PdfPageExtraction
from kilin.sources.pdf_marks import Mark, marks_text
from kilin.tools.writing_check._document import (
    _read_pdf_document,
    read_document,
)

LATEX = r"""\documentclass{article}
\usepackage{amsmath}
\begin{document}
\maketitle
\begin{abstract}
We present a toolbox \cite{a}. It is fast.
\end{abstract}
\section{Introduction}\label{sec:i}
Graph theory describes brains \citep{b,c}.
% a comment inside the paragraph
It has many uses, as \citeauthor{b} showed.

A second paragraph with math $x^2$ and a
reference to Fig.~\ref{f}.
\begin{figure}
\caption{A figure caption.}\label{fig:not-prose}
\end{figure}
\section{Methods}
\subsection{Data}
\begin{itemize}
\item First item text.
\item Second item
continues here.
\end{itemize}
\begin{equation}
E = mc^2
\end{equation}
After the equation.
\[
a = b
\]
Final words.
\end{document}
Notes after the end.
"""


class TestLatex(unittest.TestCase):

    def setUp(self) -> None:
        self.document = read_document(Path("draft.tex"), LATEX)

    def test_sections(self) -> None:
        self.assertEqual(
            [(s.title, s.number, s.level, s.start_line, s.end_line)
             for s in self.document.sections],
            [("Abstract", "", 1, 5, 7),
             ("Introduction", "1", 1, 8, 17),
             ("Methods", "2", 1, 18, 32),
             ("Data", "2.1", 2, 19, 32)],
        )

    def test_paragraphs(self) -> None:
        self.assertEqual(
            [(p.section, p.position, p.start_line, p.end_line, p.text)
             for p in self.document.paragraphs],
            [(0, 1, 6, 6, "We present a toolbox [cite]. It is fast."),
             (1, 1, 9, 11, "Graph theory describes brains [cite]. It has "
              "many uses, as [author] showed."),
             (1, 2, 13, 14, "A second paragraph with math x^2 and a "
              "reference to Fig. (ref)."),
             (1, 3, 16, 16, "A figure caption."),
             (3, 1, 21, 21, "First item text."),
             (3, 2, 22, 23, "Second item continues here."),
             (3, 3, 28, 28, "After the equation."),
             (3, 4, 32, 32, "Final words.")],
        )

    def test_only_the_caption_of_a_float_is_prose(self) -> None:
        self.assertEqual(
            [p.text for p in self.document.paragraphs if p.caption],
            ["A figure caption."],
        )
        document = read_document(Path("a.tex"), (
            "\\begin{table}\n\\caption[Short]{Values per\n"
            "\\textbf{group} \\cite{a}.}\\label{t}\n"
            "\\begin{tabular}{cc} 1 & 2 \\end{tabular}\n\\end{table}\n"
            "After.\n"
        ))
        self.assertEqual(
            [(p.caption, p.text) for p in document.paragraphs],
            [(True, "Values per group [cite]."), (False, "After.")],
        )
        # The caption's text may start on the line after "\\caption{".
        document = read_document(Path("a.tex"), (
            "\\begin{figure}\n\t\\caption{\n\t{\\bf Title.}\n\tText.\n"
            "\t}\n\\end{figure}\n"
        ))
        self.assertEqual(
            [(p.caption, p.text) for p in document.paragraphs],
            [(True, "Title. Text.")],
        )

    def test_keywords_are_marked_and_stay_as_they_are(self) -> None:
        # Journals have an environment or a command for them, which can go
        # over several lines and have commands of its own.
        for keywords, text in (
            ("\\begin{keyword}\n\nnets \\sep ROV\n\n\\end{keyword}",
             "nets ROV"),
            ("\\begin{IEEEkeywords}nets, ROV\\end{IEEEkeywords}",
             "nets, ROV"),
            ("\\keywords{\\emph{drift} nets\n\\and ROV}",
             "drift nets ROV"),
            ("\\textbf{Key words:} nets, ROV", "Key words: nets, ROV"),
        ):
            with self.subTest(keywords=keywords):
                document = read_document(Path("a.tex"), (
                    "\\begin{abstract}\nTwo nets.\n\\end{abstract}\n"
                    f"{keywords}\n\n\\section{{Nets}}\nThe ROV dived.\n"
                ))
                self.assertEqual(
                    [(p.text, p.keywords) for p in document.paragraphs],
                    [("Two nets.", False), (text, True),
                     ("The ROV dived.", False)])

    def test_source_lines_are_kept(self) -> None:
        paragraph = self.document.paragraphs[1]
        self.assertEqual(
            paragraph.source,
            "\n".join(LATEX.splitlines()[8:11]),
        )

    def test_what_is_not_prose(self) -> None:
        text = " ".join(p.text for p in self.document.paragraphs)
        for left_out in ("usepackage", "not-prose", "mc^2",
                         "a = b", "Notes after the end"):
            with self.subTest(left_out=left_out):
                self.assertNotIn(left_out, text)

    def test_commands_and_letters_of_the_author_are_words(self) -> None:
        document = read_document(Path("draft.tex"), (
            "\\newcommand{\\kilin}{K\\'{i}L\\'{i}n}\n\\begin{document}\n"
            "\\section{The \\kilin{} app}\n"
            "\\kilin{} reads files.\nS\\o{}ren asked \\kilin.\n"
            "\\begin{itemize}\n\\item \\kilin{} is local.\n\\end{itemize}\n"
            "\\begin{figure}\n\\caption{How \\kilin{} works.}\n"
            "\\end{figure}\n\\end{document}\n"
        ))
        self.assertEqual(
            [paragraph.text for paragraph in document.paragraphs],
            ["KíLín reads files. Søren asked KíLín.", "KíLín is local.",
             "How KíLín works."],
        )

    def test_single_line_display_math_is_not_prose(self) -> None:
        """Exclude even math blocks that open and close on one line.

        """

        document = read_document(
            Path("math.tex"),
            "Before.\n$$ E = mc^2 $$\nBetween.\n"
            "\\[ x=y \\]\nAfter.\n",
        )
        self.assertEqual(
            [paragraph.text for paragraph in document.paragraphs],
            ["Before.", "Between.", "After."],
        )

    def test_chapter_file_without_document_environment(self) -> None:
        document = read_document(
            Path("chapter.tex"),
            "\\chapter{Results}\nWe found it.\n\\section*{Extra}\nMore.\n",
        )
        self.assertEqual(
            [(s.title, s.number) for s in document.sections],
            [("Results", "1"), ("Extra", "")],
        )
        self.assertEqual(
            [p.text for p in document.paragraphs],
            ["We found it.", "More."],
        )


class TestMarkdownAndText(unittest.TestCase):

    def test_markdown(self) -> None:
        document = read_document(Path("notes.md"), (
            "# Title\n\nIntro with a [link](http://x) and *emphasis*.\n\n"
            "## 2.1 Data\n\n- item one\n- item two\n\n```\n# code\n```\n"
            "| a | b |\n\nLast paragraph.\n"
        ))
        self.assertEqual(
            [(s.title, s.number, s.start_line, s.end_line)
             for s in document.sections],
            [("Title", "", 1, 15), ("Data", "2.1", 5, 15)],
        )
        self.assertEqual(
            [(p.section, p.position, p.text) for p in document.paragraphs],
            [(0, 1, "Intro with a link and emphasis."),
             (1, 1, "item one"), (1, 2, "item two"),
             (1, 3, "Last paragraph.")],
        )

    def test_undersized_fence_does_not_end_code(self) -> None:
        """Ignore text until a closing fence matches opening length.

        """

        document = read_document(
            Path("notes.md"),
            "# Heading\n\n````python\nnot prose\n```\n"
            "still not prose\n# Not a heading\n````\n"
            "Actual prose.\n",
        )
        self.assertEqual(
            [(section.title, section.level) for section in
             document.sections],
            [("Heading", 1)],
        )
        self.assertEqual(
            [paragraph.text for paragraph in document.paragraphs],
            ["Actual prose."],
        )

    def test_keywords_have_their_label(self) -> None:
        for text, expected in (
            ("Keywords: nets, ROV", True), ("**KEYWORDS** nets, ROV", True),
            ("Key words nets; ROV", True), ("Index Terms—nets, ROV", True),
            ("Keywords were drawn from a hat.", False),
            ("Keywords in the log are short.", False),
            ("The keywords: nets, ROV.", False),
        ):
            with self.subTest(text=text):
                paragraph, = read_document(Path("a.md"), text).paragraphs
                self.assertIs(paragraph.keywords, expected)

    def test_plain_text(self) -> None:
        document = read_document(Path("a.txt"), "One.\nTwo.\n\nThree.\n")
        self.assertEqual(document.sections, ())
        self.assertEqual(
            [(p.section, p.position, p.start_line, p.end_line, p.text)
             for p in document.paragraphs],
            [(None, 1, 1, 2, "One. Two."), (None, 2, 4, 4, "Three.")],
        )

    def test_rows_of_a_table_are_not_prose(self) -> None:
        # KíLín writes the tables of PDFs and Word files so. The second one
        # is a further part of a long table.
        rows = "Age | Control\n20 | 1.2\n30 | 1.3\n"
        text = (f"One.\n\n{rows}\nTwo | three.\n\nTable 1. The age of …\n"
                f"{rows}\nFour.\n")
        for name in ("a.txt", "a.md"):
            with self.subTest(name=name):
                document = read_document(Path(name), text)
                self.assertEqual(
                    [(p.position, p.start_line, p.text)
                     for p in document.paragraphs],
                    [(1, 1, "One."), (2, 7, "Two | three."),
                     (3, 14, "Four.")],
                )


class TestPdf(unittest.TestCase):

    def test_caption_cut_by_the_layout_stays_one_caption(self) -> None:
        text = (
            "Body text.\n\n"
            "Fig. 1. A caption that the layout\n\ncuts in two.\n"
        )
        document = _read_pdf_document(SourceFile(
            Path("paper.pdf"), text, (PdfPageExtraction(1, "native"),),
        ))
        self.assertEqual(
            [(p.caption, p.text) for p in document.paragraphs],
            [(False, "Body text."),
             (True, "Fig. 1. A caption that the layout cuts in two.")],
        )

    def test_marks_of_the_publisher_are_no_paragraph(self) -> None:
        """Check what the authors wrote, and join it over the marks."""

        marks = marks_text([Mark("Loan copy of a library", (1, 2))])
        document = _read_pdf_document(SourceFile(
            Path("paper.pdf"), f"One.\n\n{marks}\fTwo.\n",
            (PdfPageExtraction(1, "native"), PdfPageExtraction(2, "native")),
        ))
        self.assertEqual([paragraph.text for paragraph in document.paragraphs],
                         ["One.", "Two."])

    def test_words_broken_at_line_ends_are_rejoined(self) -> None:
        text = (
            "The data analy-\nsis is a long-\nterm goal for each "
            "region-of-\ninterest.\n"
            "A long-term view.\n\n"
            "Code: https://example.org/sof\ntware/page\n"
            "https://example.com/arch\nive/1/v1\n"
            "See https://example.org\nThe next sentence.\n"
        )
        document = _read_pdf_document(SourceFile(
            Path("paper.pdf"), text, (PdfPageExtraction(1, "native"),),
        ))
        self.assertEqual(
            [paragraph.text for paragraph in document.paragraphs],
            [
                "The data analysis is a long-term goal for each "
                "region-of-interest. "
                "A long-term view.",
                "Code: https://example.org/software/page "
                "https://example.com/archive/1/v1 "
                "See https://example.org The next sentence.",
            ],
        )
        # The source lines are kept as extracted, for the evidence.
        self.assertIn("analy-\nsis", document.paragraphs[0].source)

    def test_sentences_cut_by_a_blank_line_are_joined(self) -> None:
        # Within a page only, and not after a page header's number.
        text = (
            "• Setup: makes the folder for the new\n\ndistribution.\n\n"
            "• Tests: keep it working.\n\nThe minimal setup is\f"
            "Journal 12 (2024) 1234\n\nrequired to build it.\n"
        )
        document = _read_pdf_document(SourceFile(
            Path("paper.pdf"), text,
            (PdfPageExtraction(1, "native"), PdfPageExtraction(2, "native")),
        ))
        self.assertEqual(
            [(p.start_line, p.end_line, p.text) for p in document.paragraphs],
            [
                (1, 3, "• Setup: makes the folder for the new distribution."),
                (5, 5, "• Tests: keep it working."),
                (7, 7, "The minimal setup is"),
                # The page break counts as one line.
                (9, 9, "Journal 12 (2024) 1234"),
                (11, 11, "required to build it."),
            ],
        )

    def test_headings_make_sections(self) -> None:
        # Numbered headings count when they follow in order; a figure's
        # "8 Signal" does not. Heading names may have spaced letters.
        text = (
            "A B S T R A C T\n\nKeywords: graphs\n\n1. Overview\n\n"
            "We present a tool.\n\n2. Methods\n\nWe used graphs.\n\n"
            "2.1. Data\n\nData text.\n\n8 Signal\n\nMore data.\n\n"
            "References\n\n[1] A. B. A paper.\n"
        )
        document = _read_pdf_document(SourceFile(
            Path("paper.pdf"), text, (PdfPageExtraction(1, "native"),),
        ))
        self.assertEqual(
            [(section.number, section.title, section.level)
             for section in document.sections],
            [("", "Abstract", 1), ("1", "Overview", 1),
             ("2", "Methods", 1), ("2.1", "Data", 2),
             ("", "References", 1)],
        )
        self.assertEqual(
            [(p.section, p.position, p.text) for p in document.paragraphs],
            [(0, 1, "Keywords: graphs"), (1, 1, "We present a tool."),
             (2, 1, "We used graphs."), (3, 1, "Data text."),
             (3, 2, "8 Signal"), (3, 3, "More data."),
             (4, 1, "[1] A. B. A paper.")],
        )


if __name__ == "__main__":
    unittest.main()
