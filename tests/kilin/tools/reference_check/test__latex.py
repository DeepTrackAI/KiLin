"""Unit tests for reading a LaTeX paper's citations and bibliography.

Check the BibTeX parser, references written from ``.bib`` fields, LaTeX
lines reduced to readable text with citations as numbers, the three
bibliography sources, and a full deterministic check of a LaTeX paper.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from kilin.chunking import Chunk
from kilin.tools.reference_check import tool
from kilin.tools.reference_check._latex import (
    _item_text,
    _readable_line,
    bib_entry_text,
    latex_references,
    parse_bib,
)

BIB = r"""@string{plos = "PLoS One"}
@comment{Exported from a reference manager.}
@article{rubinov10,
  author = {Rubinov, Mikail and Sporns, Olaf},
  title = {Complex network measures of brain connectivity: {U}ses},
  journal = {NeuroImage}, volume = 52, pages = {1059--1069},
  year = 2010, doi = {10.1016/j.neuroimage.2009.10.003}
}
@article{mij17, author = "Mijalkov, Mite and Kakaei, Ehsan",
  title = "{BRAPH}: A graph theory software", journal = plos,
  year = {2017}}
@misc{unused, author = {Nobody, A.}, title = {Never cited}, year = 2000}
"""

PAPER = r"""\documentclass{article}
\usepackage{natbib}
\begin{document}
\section{Introduction}
Graph theory describes brain networks well \cite{rubinov10}.
BRAPH implements these measures \citep[see][p.~3]{mij17, rubinov10}.
A missing work is cited here too \cite{ghost}. % \cite{commented}

\section{Methods}
We used the toolbox for all analyses \citet{mij17}.\nocite{unused}
\bibliography{refs}
\end{document}
"""

BIBLIOGRAPHY = r"""\begin{thebibliography}{9}
\bibitem{mij17} M. Mijalkov, \emph{BRAPH: A graph theory software},
\newblock PLoS One (2017).
\bibitem[Rubinov(2010)]{rubinov10} M. Rubinov and O. Sporns, NeuroImage
(2010).
\bibitem{spare} An entry never cited (2001).
\end{thebibliography}
"""


def _chunks(text: str, name: str = "draft.tex") -> list[Chunk]:
    """Return the text after ``\\begin{document}`` as two passages."""
    lines = text.split("\n")
    first = next(
        index for index, line in enumerate(lines) if "\\begin{document}"
        in line
    ) + 1
    middle = (first + len(lines)) // 2
    return [
        Chunk("c2", Path(name), "\n".join(lines[middle:]), middle + 1,
              len(lines), "latex_section", None, "Methods"),
        Chunk("c1", Path(name), "\n".join(lines[first:middle]), first + 1,
              middle, "latex_section", None, "Introduction"),
    ]


class TestBib(unittest.TestCase):

    def test_parse_bib(self) -> None:
        entries = parse_bib(BIB)
        self.assertEqual(list(entries), ["rubinov10", "mij17", "unused"])
        self.assertEqual(entries["rubinov10"]["volume"], "52")
        self.assertEqual(entries["rubinov10"]["type"], "article")
        self.assertEqual(
            entries["rubinov10"]["title"],
            "Complex network measures of brain connectivity: {U}ses",
        )
        # Abbreviations are expanded, "#" joins parts.
        self.assertEqual(entries["mij17"]["journal"], "PLoS One")
        self.assertEqual(
            parse_bib('@string{n = "Nature"}@misc{a, x = n # " Methods"}')
            ["a"]["x"], "Nature Methods",
        )
        # An entry that does not close is skipped.
        self.assertEqual(list(parse_bib("@article{a, title = {Open")), [])

    def test_entry_text(self) -> None:
        entries = parse_bib(BIB)
        self.assertEqual(
            bib_entry_text(entries["rubinov10"]),
            "Rubinov, Mikail; Sporns, Olaf (2010). Complex network "
            "measures of brain connectivity: Uses. NeuroImage, 52, "
            "1059–1069. doi:10.1016/j.neuroimage.2009.10.003",
        )
        many = " and ".join(f"Author{i}, A." for i in range(8))
        text = bib_entry_text(
            {"author": many, "title": "T", "eprint": "2101.00001"}
        )
        self.assertIn("Author5, A.; et al.", text)
        self.assertNotIn("Author6", text)
        self.assertTrue(text.endswith("arXiv:2101.00001"))
        self.assertEqual(bib_entry_text({}), "")

    def test_signs_in_fields(self) -> None:
        self.assertEqual(
            bib_entry_text({
                "author": "{\\'A}d{\\'a}m, T. and Ku{\\v c}era, J. and others",
                "title": "Kites at 50% and 60\\% wind", "year": "2019",
                "doi": "10.1000/wind\\_3%2815%29",
            }),
            "Ádám, T.; Kučera, J.; et al. (2019). Kites at 50% and 60% "
            "wind. doi:10.1000/wind_3%2815%29")


class TestReadableLines(unittest.TestCase):

    def test_lines(self) -> None:
        numbers = {"a": 1, "b": 2}
        for line, readable in (
            ("Known \\cite{a,b}.", "Known [1, 2]."),
            ("Notes \\citep[see][p.~2]{b}.", "Notes [2]."),
            ("Unknown \\parencite{zzz}.", "Unknown [?]."),
            ("Author \\citeauthor{a}.", "Author a."),
            ("Year \\citeyear{a}.", "Year a."),
            ("Listed\\nocite{a} only.", "Listed only."),
            ("Range $[0,1]$ here.", "Range (0,1) here."),
            ("Text 5\\% % \\cite{a} commented", "Text 5% "),
            ("Na\\\"{i}ve \\emph{bold} Fig.~\\ref{f}",
             "Naïve bold Fig. (ref)"),
            ("\\section{The \\emph{X} tool}\\label{s}", "The X tool."),
            ("\\textbf{Bold} \\v{c}a \\bibitem", "Bold ča "),
        ):
            with self.subTest(line=line):
                self.assertEqual(_readable_line(line, numbers), readable)


class TestLatexReferences(unittest.TestCase):

    def test_bib_file_numbered_by_first_citation(self) -> None:
        with TemporaryDirectory() as folder:
            file = Path(folder) / "draft.tex"
            file.write_text(PAPER, encoding="utf-8")
            (Path(folder) / "refs.bib").write_text(BIB, encoding="utf-8")
            found = latex_references(
                _chunks(PAPER), file,
                bibliography_files={
                    Path("refs.bib"): file.parent / "refs.bib",
                },
            )
        self.assertEqual(found.keys, {1: "rubinov10", 2: "mij17"})
        self.assertTrue(found.entries[1].text.startswith("Mijalkov, Mite"))
        self.assertTrue(all(entry.printed for entry in found.entries))
        self.assertEqual(found.source, "refs.bib")
        self.assertEqual(found.undefined, ("ghost",))
        self.assertIn("entries never cited are not listed", found.note)
        self.assertIn("`ghost`", found.note)
        # Passages in line order, line numbers kept, citations as numbers.
        self.assertEqual([chunk.identifier for chunk in found.body],
                         ["c1", "c2"])
        text = found.body[0].text
        self.assertIn("brain networks well [1].", text)
        self.assertIn("these measures [2, 1].", text)
        self.assertIn("cited here too [?].", text)
        self.assertNotIn("commented", text)
        self.assertEqual(text.count("\n"),
                         found.body[0].end_line - found.body[0].start_line)

    def test_thebibliography_keeps_printed_order(self) -> None:
        paper = PAPER.replace("\\bibliography{refs}", BIBLIOGRAPHY)
        with TemporaryDirectory() as folder:
            file = Path(folder) / "draft.tex"
            file.write_text(paper, encoding="utf-8")
            found = latex_references(_chunks(paper), file)
        self.assertEqual(found.keys,
                         {1: "mij17", 2: "rubinov10", 3: "spare"})
        self.assertEqual(
            found.entries[0].text,
            "M. Mijalkov, BRAPH: A graph theory software, PLoS One (2017).",
        )
        self.assertEqual(found.source, "thebibliography")
        body = "".join(chunk.text for chunk in found.body)
        self.assertIn("these measures [1, 2].", body)
        self.assertNotIn("never cited", body)

    def test_page_break_characters_do_not_shift_the_list(self) -> None:
        # Python and the reader of source files count a form feed as the
        # end of a line, so the numbers of the list have to do the same.
        paper = PAPER.replace(
            "\\begin{document}\n", "\\begin{document}\n\f\f\f"
        ).replace("\\end{document}", BIBLIOGRAPHY + "\\end{document}")
        lines = paper.splitlines(keepends=True)
        passages = [Chunk(
            str(start), Path("draft.tex"), "".join(lines[start:start + 9]),
            start + 1, min(start + 9, len(lines)), "latex_section", None,
            None,
        ) for start in range(0, len(lines), 9)]
        for file in (paper.encode(), None):
            with self.subTest(file=file is not None):
                found = latex_references(passages, file)
                self.assertEqual(len(found.entries), 3)
                body = "\n".join(chunk.text for chunk in found.body)
                self.assertIn("these measures [1, 2].", body)
                self.assertNotIn("never cited", body)
                self.assertNotIn("Mijalkov", body)

    def test_commands_and_letters_of_the_author(self) -> None:
        paper = (
            "\\newcommand{\\ours}{Our Toolbox}\n\\begin{document}\n"
            "\\ours{} extends the work of J{\\o}rgensen \\cite{a}.\n"
            "\\begin{thebibliography}{1}\n"
            "\\bibitem{a} J{\\o}rgensen A, \\AA str\\\"om K. "
            "\\ours{} in use.\n"
            "\\end{thebibliography}\n\\end{document}\n"
        )
        passage = Chunk("c", Path("draft.tex"), paper, 1,
                        len(paper.splitlines()), "latex_front", None, None)
        found = latex_references([passage], paper.encode())
        self.assertEqual(found.entries[0].text,
                         "Jørgensen A, Åström K. Our Toolbox in use.")
        self.assertEqual(
            found.body[0].text.strip(),
            "Our Toolbox extends the work of Jørgensen [1].",
        )

    def test_bbl_file_beside_the_paper(self) -> None:
        with TemporaryDirectory() as folder:
            file = Path(folder) / "draft.tex"
            file.write_text(PAPER, encoding="utf-8")
            (Path(folder) / "draft.bbl").write_text(
                BIBLIOGRAPHY, encoding="utf-8"
            )
            found = latex_references(
                _chunks(PAPER), file, bibliography_files={
                    Path("draft.bbl"): file.parent / "draft.bbl",
                },
            )
        self.assertEqual(found.source, "draft.bbl")
        self.assertEqual(found.keys[2], "rubinov10")

    def test_an_address_over_two_lines(self) -> None:
        """A bibliography style breaks it, and hides the break with a "%"."""

        bbl = (
            "\\begin{thebibliography}{1}\n\\bibitem{mij17}% one\n"
            "M. Mijalkov,\nBRAPH (2017), \\url{https://braph.example/a%20b%\n"
            "  /address}.\n\\end{thebibliography}\n")
        for paper, files in (
            (PAPER, {Path("draft.bbl"): bbl.encode()}),
            (PAPER.replace("\\bibliography{refs}", bbl), {}),
        ):
            with self.subTest(files=len(files)):
                found = latex_references(
                    _chunks(paper), paper.encode(), bibliography_files=files)
                self.assertEqual(
                    [entry.text for entry in found.entries],
                    ["M. Mijalkov, BRAPH (2017), "
                     "https://braph.example/a%20b/address."])

    def test_inline_compiled_database_consumption_precedence(self) -> None:
        # Semantic discovery may link both files; the checker still uses
        # exactly one bibliography strategy, in the established order.
        with TemporaryDirectory() as folder:
            root = Path(folder)
            paper = root / "draft.tex"
            database = root / "refs.bib"
            compiled = root / "draft.bbl"
            database.write_text(BIB, encoding="utf-8")
            compiled.write_text(BIBLIOGRAPHY, encoding="utf-8")
            available = {
                Path("refs.bib"): database,
                Path("draft.bbl"): compiled,
            }
            inline = PAPER.replace(r"\end{document}",
                                   BIBLIOGRAPHY + r"\end{document}")
            paper.write_text(inline, encoding="utf-8")
            result = latex_references(_chunks(inline), paper,
                                      bibliography_files=available)
            self.assertEqual(result.source, "thebibliography")
            self.assertEqual(result.keys[1], "mij17")
            paper.write_text(PAPER, encoding="utf-8")
            result = latex_references(_chunks(PAPER), paper,
                                      bibliography_files=available)
            self.assertEqual(result.source, "draft.bbl")
            self.assertEqual(result.keys[1], "mij17")
            del available[Path("draft.bbl")]
            result = latex_references(_chunks(PAPER), paper,
                                      bibliography_files=available)
            self.assertEqual(result.source, "refs.bib")
            self.assertEqual(result.keys[1], "rubinov10")

    def test_verbatim_citations_are_not_real_citations(self) -> None:
        paper = (
            "\\begin{document}\n"
            "\\begin{verbatim}\n"
            "\\cite{fake}\n"
            "\\end{verbatim}\n"
            "A real citation \\cite{real}.\n"
            "\\end{document}\n"
        )
        passages = [Chunk(
            "c", Path("draft.tex"), paper, 1,
            len(paper.splitlines()), "latex_front", None, None,
        )]
        with TemporaryDirectory() as folder:
            file = Path(folder) / "draft.tex"
            file.write_text(paper, encoding="utf-8")
            found = latex_references(passages, file)
        self.assertEqual(found.undefined, ("real",))
        self.assertNotIn("fake", "".join(c.text for c in found.body))

    def test_no_bibliography(self) -> None:
        found = latex_references(_chunks(PAPER), None)
        self.assertEqual(found.entries, ())
        self.assertEqual(found.source, "")
        self.assertEqual(found.undefined, ("rubinov10", "mij17", "ghost"))
        self.assertIn("No bibliography found", found.note)


# One work as the bibliography styles of publishers write it, and its text.
STYLES = {
    "American Physical Society": (r"""
\bibitem [{\citenamefont {Abel}\ \emph {et~al.}(2019)\citenamefont {Abel},
  \citenamefont {Brook},\ and\ \citenamefont {Cole}}]{abel19}%
  \BibitemOpen
  \bibfield  {author} {\bibinfo {author} {\bibfnamefont {R.}~\bibnamefont
  {Abel}}, \bibinfo {author} {\bibfnamefont {M.}~\bibnamefont {Brook}},\ and\
  \bibinfo {author} {\bibfnamefont {S.}~\bibnamefont {Cole}},\ }\bibfield
  {title} {\bibinfo {title} {Kites in spring},\ }\href {\doibase
  10.1000/wind.3} {\bibfield  {journal} {\bibinfo  {journal} {J. Wind}\
  }\textbf {\bibinfo {volume} {3}},\ \bibinfo {pages} {45} (\bibinfo {year}
  {2019})}\BibitemShut {NoStop}%
""", "R. Abel, M. Brook, and S. Cole, Kites in spring, J. Wind 3, 45 (2019) "
     "10.1000/wind.3"),
    "American Physical Society, a book": (r"""
\bibitem [{\citenamefont {Abel}(2019)}]{abel19}%
  \BibitemOpen
  \bibfield  {author} {\bibinfo {author} {\bibfnamefont {R.}~\bibnamefont
  {Abel}},\ }\href@noop {} {\emph {\bibinfo {title} {Kites in spring}}}\
  (\bibinfo  {publisher} {Sand Press},\ \bibinfo {address} {Skagen},\ \bibinfo
  {year} {2019})\ \Eprint {https://arxiv.org/abs/1901.00001} {arXiv:1901.00001}
  \BibitemShut {NoStop}%
""", "R. Abel, Kites in spring (Sand Press, Skagen, 2019) arXiv:1901.00001"),
    "Association for Computing Machinery": (r"""
\bibitem[Abel et~al\mbox{.}(2019)]%
        {abel19}
\bibfield{author}{\bibinfo{person}{Rita Abel}, \bibinfo{person}{M. Brook},
  {and} \bibinfo{person}{S. Cole}.} \bibinfo{year}{2019}\natexlab{}.
\newblock \showarticletitle{Kites in spring}.
\newblock \bibinfo{journal}{\emph{J. Wind}} \bibinfo{volume}{3},
  \bibinfo{number}{2} (\bibinfo{year}{2019}), \bibinfo{pages}{45--67}.
\newblock
\urldef\tempurl%
\url{https://doi.org/10.1000/wind.3}
\showDOI{\tempurl}
""", "Rita Abel, M. Brook, and S. Cole. 2019. Kites in spring. J. Wind 3, 2 "
     "(2019), 45–67. https://doi.org/10.1000/wind.3"),
    "American Chemical Society": (r"""
\bibitem[Abel \latin{et~al.}(2019)Abel, Brook, and Cole]{abel19}
Abel,~R.; Brook,~M.; Cole,~S. Kites in spring. \emph{J. Wind} \textbf{2019},
  \emph{3}, 45--67\relax
\mciteBstWouldAddEndPuncttrue
\mciteSetBstMidEndSepPunct{\mcitedefaultmidpunct}
{\mcitedefaultendpunct}{\mcitedefaultseppunct}\relax
\EndOfBibitem
""", "Abel, R.; Brook, M.; Cole, S. Kites in spring. J. Wind 2019, 3, 45–67"),
    "American Psychological Association": (r"""
\bibitem [\protect \citeauthoryear {%
Abel%
, Brook%
\BCBL {}\ \BBA {} Cole%
}{%
Abel%
\ \protect \BOthers {.}}{%
{\protect \APACyear {2019}}%
}]{%
abel19}
\APACinsertmetastar {%
abel19}%
\begin{APACrefauthors}%
Abel, R.%
, Brook, M.%
\BCBL {}\ \BBA {} Cole, S.%
\end{APACrefauthors}%
\unskip\
\newblock
\APACrefYearMonthDay{2019}{}{}.
\newblock
{\BBOQ}\APACrefatitle {Kites in Spring} {Kites in spring}.{\BBCQ}
\newblock
\APACjournalVolNumPages{J. Wind}{3}{2}{45--67}.
\newblock
\begin{APACrefDOI} \doi{10.1000/wind.3} \end{APACrefDOI}
\PrintBackRefs{\CurrentBib}
""", "Abel, R., Brook, M. Cole, S. 2019. Kites in Spring. J. Wind 3 2 45–67. "
     "10.1000/wind.3"),
    "Institute of Electrical and Electronics Engineers": (r"""
\bibitem{abel19}
\BIBentryALTinterwordspacing
R.~Abel, \emph{Kites in spring}, 2nd~ed.\hskip 1em plus 0.5em minus
  0.4em\relax Skagen: Sand Press, 2019. [Online]. Available:
  \url{https://kites.example/spring}\relax
\mciteBstWouldAddEndPunctfalse
\mciteSetBstMidEndSepPunct{~;\space}{}{\par\BIBentrySTDinterwordspacing}\relax
\EndOfBibitem
""", "R. Abel, Kites in spring, 2nd ed. Skagen: Sand Press, 2019. [Online]. "
     "Available: https://kites.example/spring"),
    "Royal Astronomical Society": (r"""
\bibitem[\protect\citeauthoryear{Abel, Brook  \& Cole}{Abel
  et~al.}{2019}]{abel19}
Abel R.,  Brook M.,   Cole S.,  2019, \mn@doi [J. Wind] {10.1000/wind.3}, 3, 45
""", "Abel R., Brook M., Cole S., 2019, J. Wind 10.1000/wind.3, 3, 45"),
    "the package natbib": (r"""
\bibitem[Abel et~al.(2019)Abel, Brook, and Cole]{abel19}
Rita Abel, M.~Brook, and S.~Cole.
\newblock Kites in spring.
\newblock \emph{J. Wind}, 3\penalty0 (2):\penalty0 45--67, 2019.
\newblock \doi{10.1000/wind.3}.
\newblock URL \url{https://kites.example/a-long-address-with-a%20sign-and%
  /more}.
""", "Rita Abel, M. Brook, and S. Cole. Kites in spring. J. Wind, 3(2):45–67, "
     "2019. 10.1000/wind.3. URL "
     "https://kites.example/a-long-address-with-a%20sign-and/more."),
    "Elsevier": (r"""
\bibitem{abel19}
\bibinfo{author}{R.~Abel}, \bibinfo{author}{M.~Brook},
  \bibinfo{title}{Kites in spring}, \bibinfo{journal}{J. Wind}
  \bibinfo{volume}{3}~(\bibinfo{number}{2}) (\bibinfo{year}{2019})
  \bibinfo{pages}{45--67}.
\newblock \href {https://doi.org/10.1000/wind.3}
  {\path{doi:10.1000/wind.3}}.
""", "R. Abel, M. Brook, Kites in spring, J. Wind 3 (2) (2019) 45–67. "
     "doi:10.1000/wind.3."),
}


class TestBibliographyStyles(unittest.TestCase):

    def test_a_work_in_the_styles_of_publishers(self) -> None:
        # A label can have brackets, and a key space around it.
        other = ("\\bibitem [{[Dunn](2018)}] { dunn18 }\n"
                 "I. Dunn, The book of tails (2018).\n")
        for name, (item, printed) in STYLES.items():
            # Chemistry has its own name for the environment.
            kind = "mcite" * ("Chemical" in name) + "thebibliography"
            bbl = (f"\\providecommand{{\\bibinfo}}[2]{{#2}}\n\\begin{{{kind}}}"
                   f"{{2}}\n{item}\n{other}\\end{{{kind}}}\n")
            paper = ("\\begin{document}\nKites fly \\cite{abel19, dunn18}.\n"
                     "\\bibliography{refs}\n\\end{document}\n")
            with self.subTest(style=name, file=True):
                found = latex_references(
                    _chunks(paper), paper.encode(),
                    bibliography_files={Path("draft.bbl"): bbl.encode()})
                self.assertEqual(
                    [entry.text for entry in found.entries],
                    [printed, "I. Dunn, The book of tails (2018)."])
                self.assertEqual(found.keys, {1: "abel19", 2: "dunn18"})
                self.assertEqual(found.undefined, ())
            with self.subTest(style=name, file=False):
                inside = paper.replace("\\bibliography{refs}", bbl + "An end.")
                found = latex_references(_chunks(inside), inside.encode())
                self.assertEqual(
                    [entry.text for entry in found.entries],
                    [printed, "I. Dunn, The book of tails (2018)."])
                body = "".join(chunk.text for chunk in found.body)
                self.assertIn("Kites fly [1, 2].", body)
                self.assertIn("An end.", body)
                self.assertNotIn("Dunn", body)

    def test_a_dash_for_the_same_authors(self) -> None:
        for dash in (
            "------", "---{}---{}---", "\\bysame", "\\textsc{\\bysame{}}",
            "\\leavevmode\\vrule height 2pt depth -1.6pt width 23pt",
        ):
            paper = (
                "\\begin{document}\nKites \\cite{abel19}.\n"
                "\\begin{thebibliography}{2}\n"
                "\\bibitem{abel18}\nR.~Abel, ``Kites,'' Sand Press, 2018.\n"
                f"\\bibitem{{abel19}}\n{dash}, ``Tails,'' Sand Press, 2019.\n"
                "\\end{thebibliography}\n\\end{document}\n")
            with self.subTest(dash=dash):
                found = latex_references(_chunks(paper), paper.encode())
                self.assertEqual(
                    [entry.text for entry in found.entries],
                    ["R. Abel, “Kites,” Sand Press, 2018.",
                     "R. Abel, “Tails,” Sand Press, 2019."])

    def test_arguments_and_braces_of_an_entry(self) -> None:
        for entry, printed in (
            # Arguments of a command stand apart, other braces do not.
            ("\\journal{J. Wind}{3}{45--67}.", "J. Wind 3 45–67."),
            ("{B}{B}C {K}{ite}s, Ku\\v{c}{e}ra, K\\emph{{it}}es",
             "BBC Kites, Kučera, Kites"),
            ("Work{s}{hop} {and} tail{s}", "Workshop and tails"),
            ("\\bibnamefont {{\\O}{\\'o}st{\\aa}{r}d} {Ek}", "Øóstård Ek"),
            # The title in two cases, and two numbers that are the same.
            ("\\title {Kites {A}bove} {{Kites {a}bove}}.", "Kites Above."),
            ("\\textbf{3}, \\emph{3}", "3, 3"),
            # A command of the style is no word.
            ("Kites \\windstop{} in \\ldots{} 2 days.", "Kites in … 2 days."),
            # A brace too many, and words with a full stop in front.
            ("M. Odd}, The .NET of ( kites ) .",
             "M. Odd, The .NET of (kites)."),
        ):
            with self.subTest(entry=entry):
                self.assertEqual(_item_text(entry, None), printed)


class TestLatexCheck(unittest.TestCase):

    def test_check_references_of_a_latex_paper(self) -> None:
        paper = PAPER.replace("\\bibliography{refs}", BIBLIOGRAPHY)
        with TemporaryDirectory() as folder:
            file = Path(folder) / "draft.tex"
            file.write_text(paper, encoding="utf-8")
            report = tool.check_references(
                Path("draft.tex"), _chunks(paper), file, []
            )
        self.assertEqual(len(report.entries), 3)
        self.assertEqual(report.scan.uncited, (3,))
        cited = {
            number: [sentence.text for sentence in sentences]
            for number, sentences in report.cited_by.items()
        }
        self.assertEqual(
            cited[1],
            ["BRAPH implements these measures [1, 2].",
             "We used the toolbox for all analyses [1]."],
        )
        # The section title is a sentence of its own.
        self.assertEqual(
            cited[2][0],
            "Graph theory describes brain networks well [2].",
        )
        self.assertIn("`ghost`", report.source_note)
        answer, _ = tool.chat_answer(report, 10, None)
        self.assertIn("References from thebibliography.", answer)

    def test_title_with_an_end_of_its_own(self) -> None:
        ended = (
            "Why do breads fail?", "Stop that draught!", "Rye, spelt, etc.",
            "Slow dough...", "Slower dough…",
        )
        open_titles = (
            "The third rise", "Wait... and bake", "Rises 1..3 of a dough")
        titles = ended + open_titles
        keys = [f"bread{number}" for number in range(len(titles))]
        paper = (
            f"\\begin{{document}}\nBread is old \\cite{{{','.join(keys)}}}.\n"
            "\\bibliography{refs}\n\\end{document}\n"
        )
        database = "".join(
            f"@article{{{key}, title={{{title}}}, author={{Lind, Eva}}, "
            "journal={Quarry}, volume=12, pages={3--9}, year=1999}\n"
            for key, title in zip(keys, titles)
        )
        report = tool.check_references(
            Path("draft.tex"), _chunks(paper), None, [],
            bibliography_files={Path("refs.bib"): database.encode()},
        )
        answer, _ = tool.chat_answer(report, 10, None)
        for text in (answer, tool.report_markdown(report)):
            for title in (*ended, *map("{}.".format, open_titles)):
                with self.subTest(title=title):
                    self.assertIn(
                        f"Lind, Eva (1999). {title} Quarry, 12, 3–9.", text)
                    # The report has each reference in more than one place.
                    self.assertNotIn(f"{title}.", text)
        # The links still search for the title alone.
        self.assertIn("scholar?q=Why%20do%20breads%20fail%3F)", answer)

    def test_latex_paper_without_bibliography(self) -> None:
        report = tool.check_references(
            Path("draft.tex"), _chunks(PAPER), None, []
        )
        answer, quoted = tool.chat_answer(report, 10, None)
        self.assertTrue(answer.startswith(
            "I found no references in draft.tex. No bibliography found"
        ))
        self.assertEqual(quoted, ())


if __name__ == "__main__":
    unittest.main()
