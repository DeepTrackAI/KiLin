"""Unit tests for reducing LaTeX lines to readable text.

Check comments, citations through the caller's function, math brackets,
cross-references, accents, formatting commands and section titles.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import unittest

from kilin.tools._shared.latex_text import (
    LATEX_CITE,
    NOT_CITING,
    own_commands,
    printed_marks,
    readable_latex,
    without_comment,
)


def _keys(match) -> str:
    """Write a citation as its keys, to see what the caller receives."""
    return f"<{match['name']}:{match['keys']}>"


class TestReadableLatex(unittest.TestCase):

    def test_lines(self) -> None:
        for line, readable in (
            ("As \\citep[see][p.~2]{a, b}.", "As <citep:a, b>."),
            ("Rate 5\\% % \\cite{x} commented", "Rate 5% "),
            ("Range $[0,1]$ here.", "Range (0,1) here."),
            ("Na\\\"{i}ve \\emph{bold} Fig.~\\ref{f}",
             "Naïve bold Fig. (ref)"),
            ("\\section{The \\emph{X} tool}\\label{s}", "The X tool."),
            ("\\textbf{Bold} \\v{c}a \\bibitem", "Bold ča "),
            ("vs.\\ 81 in ($15\\times15\\,\\mu$m) at 37$^\\circ$C",
             "vs. 81 in (15×15 µm) at 37°C"),
            ("one stage --- a change --- in Fig.~\\ref{f}b--g, $x^2$",
             "one stage — a change — in Fig. (ref)b–g, x^2"),
            ("``quoted''", "“quoted”"),
            ("The `long tail' of the loss, and a `second' one",
             "The ‘long tail’ of the loss, and a ‘second’ one"),
            ("``The `third rise' of a baker's dough''",
             "“The ‘third rise’ of a baker's dough”"),
            ("The `baker's dough' and `rye' in bakers' books",
             "The ‘baker's dough’ and ‘rye’ in bakers' books"),
            # An accent, apostrophes and primes are no quotation marks.
            ("P\\`ere Lang's bakers' yeast has 5' and 3' ends",
             "Père Lang's bakers' yeast has 5' and 3' ends"),
            # The quotation ends on the next line.
            ("They call it the `long", "They call it the ‘long"),
            ("Cells \\& mice", "Cells & mice"),
            ("One \\\\ two\\\\[2pt] three\\\\", "One   two  three "),
            ("Shown \\([1, 2]\\) and 3\\!4", "Shown (1, 2) and 34"),
            ("\\section{Does it work?}", "Does it work?"),
            ("\\input{part} \\label{a}Text", " Text"),
        ):
            with self.subTest(line=line):
                self.assertEqual(readable_latex(line, _keys), readable)

    def test_marks_as_printed_in_text_with_its_commands(self) -> None:
        for text, printed in (
            ("The ``long tail'' and\na `second' \\emph{one}~\\cite{a}",
             "The “long tail” and\na ‘second’ \\emph{one}~\\cite{a}"),
            ("``He said `no''' to P\\`ere Lang and Linn\\'{e}",
             "“He said ‘no’” to Père Lang and Linné"),
            # Another part of the text has the other end.
            ("They call it ``long", "They call it “long"),
            ("They call it `long", "They call it ‘long"),
            ("tail'' of bakers' books", None),
            # No quotation marks: a derivative, dashes of an option, primes.
            ("With $f''(x)$, use \\texttt{--fast} for 5' ends.", None),
        ):
            with self.subTest(text=text):
                self.assertEqual(printed_marks(text), printed or text)

    def test_letters_and_signs_written_as_commands(self) -> None:
        for line, readable in (
            ("J{\\o}rgensen and S\\o{}ren, S\\o ren",
             "Jørgensen and Søren, Søren"),
            ("{\\AA}str\\\"om, \\AA ngstr\\\"{o}m", "Åström, Ångström"),
            ("Stra{\\ss}e, Wa{\\l}\\k{e}sa, \\'{\\i}, \\OE uvre",
             "Straße, Wałęsa, í, Œuvre"),
            ("\\v{\\j}, \\={o}, \\u{g}, \\H o, \\r{a}", "ǰ, ō, ğ, o, å"),
            ("The function $\\psi$ and $\\Omega_{0}$, 1, \\ldots{}, 5",
             "The function ψ and Ω_0, 1, …, 5"),
            ("10\\,\\textmu{}m at 37\\,\\textdegree{}C", "10 µm at 37 °C"),
            ("Fran{\\c c}ois, Ku{\\v c}era, Erd{\\H o}s",
             "François, Kučera, Erdős"),
            # Two accents on one letter.
            ("Nguy{\\~{\\^e}}n, Nguy\\~{\\^e}n", "Nguyễn, Nguyễn"),
            ("{\\TH}{\\'o}r, Gu{\\dh}r{\\'u}n, {\\DJ}or{\\dj}e, \\NG",
             "Þór, Guðrún, Đorđe, Ŋ"),
            ("\\th, \\DH, \\ng", "þ, Ð, ŋ"),
            ("The {\\TeX}book, {\\LaTeX}, a{\\textendash}b{\\textemdash}c",
             "The TeXbook, LaTeX, a–b—c"),
            ("{\\textquoteleft}a\\textunderscore{}b{\\textquoteright}, "
             "{\\textasciitilde}5", "‘a_b’, ~5"),
            ("About $\\sim$5\\,km, Fig.~2", "About ~5 km, Fig. 2"),
            # Commands of an author with the name of an accent.
            ("The velocity \\u of $f(t) \\d t$", "The velocity of f(t) t"),
            # A letter that has no such accent.
            ("\\.q \\c{w}", "q w"),
        ):
            with self.subTest(line=line):
                self.assertEqual(readable_latex(line, _keys), readable)

    def test_signs_behind_a_backslash_and_in_addresses(self) -> None:
        for line, readable in (
            ("10.1000/978-3\\_28, \\#1, 5\\,\\$ and $\\{a, b\\}$",
             "10.1000/978-3_28, #1, 5 $ and {a, b}"),
            ("$5\\,\\$$ for $n$ kites, 2\\^{}10", "5 $ for n kites, 2^10"),
            ("\\url{https://kites.example/~abel/a%20b} here % note",
             "https://kites.example/~abel/a%20b here "),
            ("\\url{https://kites.example/\\~{}abel}",
             "https://kites.example/~abel"),
        ):
            with self.subTest(line=line):
                self.assertEqual(readable_latex(line, _keys), readable)

    def test_comments(self) -> None:
        for line, kept in (
            ("Kites % of 2019", "Kites "),
            ("50\\% of all % kites", "50\\% of all "),
            ("\\url{https://kites.example/a%20b}% note",
             "\\url{https://kites.example/a%20b}"),
            # A style breaks an address at the end of a line.
            ("\\url{https://kites.example/a%",
             "\\url{https://kites.example/a"),
        ):
            with self.subTest(line=line):
                self.assertEqual(without_comment(line), kept)

    def test_space_with_a_length(self) -> None:
        for line, readable in (
            ("\\emph{Wind\\/} 13\\penalty0 (2):\\penalty0 45",
             "Wind 13(2):45"),
            ("2nd ed.\\hskip 1em plus 0.5em minus 0.4em\\relax Skagen",
             "2nd ed.  Skagen"),
            ("“Kites”\\kern -.05em{}.", "“Kites”."),
            # The name of a command does not go on in the next word.
            ("\\emph{\\relax}Kites, \\relax\\emph{strings}", "Kites, strings"),
        ):
            with self.subTest(line=line):
                self.assertEqual(readable_latex(line, _keys), readable)

    def test_commands_of_the_author(self) -> None:
        commands = own_commands(
            "\\newcommand{\\kilin}{K\\'{i}L\\'{i}n\\xspace}\n"
            "\\newcommand*\\both{\\kilin{} and\n  \\textsc{Braph}~2}\n"
            "\\def\\ie{i.e.\\ }\n"
            "%\\newcommand{\\gone}{never}\n"
            "\\newcommand{\\vect}[1]{\\mathbf{#1}}\n"
            "\\newcommand{\\open}{never closed \\}"
        )
        self.assertEqual(set(commands), {"kilin", "both", "ie"})
        for line, readable in (
            ("\\kilin{} answers, and \\kilin, too.",
             "KíLín answers, and KíLín, too."),
            ("\\section{The \\kilin\\ app}", "The KíLín app."),
            ("We use \\both (\\ie all of it).",
             "We use KíLín and Braph 2 (i.e.  all of it)."),
            ("\\vect{x} stays", "x stays"),
            ("\\newcommand{\\kilin}{K\\'{i}L\\'{i}n\\xspace}", ""),
            ("\\renewenvironment{quote}{\\it}{}", ""),
        ):
            with self.subTest(line=line):
                self.assertEqual(
                    readable_latex(line, _keys, commands), readable
                )

    def test_definitions_that_use_themselves_end(self) -> None:
        commands = own_commands("\\def\\a{\\b x}\\def\\b{\\a}")
        readable = readable_latex("\\a", _keys, commands)
        self.assertEqual(set(readable.split()), {"x"})

    def test_unknown_commands_that_are_used_like_words(self) -> None:
        for line, readable in (
            ("\\ours{} is fast; \\ours{}-based and \\ours\\ methods.",
             "ours is fast; ours-based and ours methods."),
            ("\\LaTeX{} files", "LaTeX files"),
            # Without a sign that it is a word, or with another meaning.
            ("In \\ours, \\noindent{} text \\emph{} and \\item{} one",
             "In ,  text  and  one"),
            ("$a \\foo\\ b$", "a  b"),
        ):
            with self.subTest(line=line):
                self.assertEqual(readable_latex(line, _keys), readable)
        # In a bibliography, they are commands of its style.
        self.assertEqual(
            readable_latex("Abel \\AND{} Brook\\END\\ .", _keys, named=False),
            "Abel  Brook .")

    def test_citation_commands(self) -> None:
        names = [
            match["name"] for match in LATEX_CITE.finditer(
                "\\cite{a} \\parencite*{b} \\textcite[p.~1]{c} \\nocite{d}"
            )
        ]
        self.assertEqual(names, ["cite", "parencite", "textcite", "nocite"])
        self.assertIn("nocite", NOT_CITING)
        self.assertNotIn("cite", NOT_CITING)


if __name__ == "__main__":
    unittest.main()
