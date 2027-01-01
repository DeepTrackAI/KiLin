"""Unit tests for the checks writing_check does in code.

Check each finding kind, the glossary given to the model, the abstract
read on its own for acronyms, and the source line of each finding.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
import unittest

from kilin.tools.writing_check import _configuration
from kilin.tools.writing_check._checks import (
    LEVEL_CONSISTENCY,
    LEVEL_GRAMMAR,
    LEVEL_STYLE,
    Glossary,
    UndefinedAcronym,
    _initials_match,
    check_document,
)
from kilin.tools.writing_check._document import read_document

LATEX = r"""\begin{document}
\begin{abstract}
Single-particle tracking (SPT) reveals diffusion. A novel SPT toolbox.
\end{abstract}
\section{Introduction}
SPT is widely used to study the the motion of molecules \cite{a}.
Single-particle tracking (SPT) is a technique.
Again, single-particle tracking (SPT) is defined.
We use graph theory (GT) to analyse the data set and the DSA method.
\section{Methods}
We analyzed each dataset; the dataset was normalised in colour.
\end{document}
"""


def _summary(findings) -> list[tuple[int, str, str, str, str]]:
    """Return the line, level, check, words and suggestion of findings."""
    return [
        (f.line, f.level, f.check, f.original, f.suggestion)
        for f in findings
    ]


class TestChecks(unittest.TestCase):

    def setUp(self) -> None:
        self.findings, self.undefined, self.glossary = check_document(
            read_document(Path("draft.tex"), LATEX)
        )

    def test_findings(self) -> None:
        self.assertEqual(_summary(self.findings), [
            (3, LEVEL_STYLE, "promotional word", "novel", ""),
            (6, LEVEL_CONSISTENCY, "acronym", "SPT", ""),
            (6, LEVEL_GRAMMAR, "repeated word", "the the", "the"),
            (8, LEVEL_CONSISTENCY, "acronym",
             "single-particle tracking (SPT)", "SPT"),
            (9, LEVEL_CONSISTENCY, "term", "data set", "dataset"),
            (11, LEVEL_CONSISTENCY, "spelling", "analyzed", "analysed"),
        ])
        reasons = {f.original: f.reason for f in self.findings}
        self.assertEqual(
            reasons["SPT"],
            "SPT is used before its definition (line 7); define it here.",
        )
        self.assertIn("already defined (line 7)",
                      reasons["single-particle tracking (SPT)"])

    def test_acronym_without_a_definition_is_no_finding(self) -> None:
        # Code cannot tell an acronym from a name. So it gives the sentence
        # with the first use, and the reader judges.
        self.assertEqual(self.undefined, [UndefinedAcronym(
            "DSA", 1, 9, "We use graph theory (GT) to analyse the data set "
            "and the DSA method.", 12,
        )])

    def test_acronyms_without_a_definition_in_the_order_of_the_text(
        self,
    ) -> None:
        text = (
            "# Ice\n\nThe ZX probe is old. A UTC clock, a PDF and the ZX\n"
            "probe (from QRS, in Oslo) are on board.\n\n"
            "- an ABC list\n- the ZX again, with 3 GB\n"
        )
        findings, undefined, _ = check_document(
            read_document(Path("a.md"), text))
        self.assertEqual(findings, [])
        # One use of each, and none of a common acronym or unit.
        self.assertEqual(
            [(one.short, one.line, one.sentence.split()[one.word])
             for one in undefined],
            [("ZX", 3, "ZX"), ("UTC", 3, "UTC"), ("QRS", 4, "QRS,"),
             ("ABC", 6, "ABC")],
        )
        self.assertEqual(undefined[0].sentence, "The ZX probe is old.")

    def test_units_and_file_formats_need_no_definition(self) -> None:
        _, undefined, _ = check_document(read_document(Path("a.txt"), (
            "Of the 1 TB, 3 GB are TXT, DOC, DOCX and XML files in ASCII, "
            "and each file of 2 MB has a DOI."
        )))
        self.assertEqual(undefined, [])

    def test_glossary(self) -> None:
        self.assertEqual(self.glossary.acronyms, {
            "SPT": "Single-particle tracking", "GT": "graph theory",
        })
        self.assertEqual(self.glossary.terms, {"data set": "dataset"})
        self.assertEqual(self.glossary.spelling, "UK")
        self.assertEqual(self.glossary.describe(), (
            "Acronyms defined in the document: SPT = Single-particle "
            "tracking; GT = graph theory.\n"
            "Terms the document writes this way: “dataset”.\n"
            "Spelling: UK English."
        ))
        self.assertEqual(Glossary().describe(), "")

    def test_glossary_has_the_acronyms_in_the_order_of_the_text(self) -> None:
        # The model reads them in this order: another one changes prompts.
        _, _, glossary = check_document(read_document(Path("a.md"), (
            "# Nets\n\n## Abstract\n\nA towed array (TA) is long.\n\n"
            "## Methods\n\nA side-scan sonar (SSS) and the towed arrays "
            "(TA) were used.\n"
        )))
        self.assertEqual(list(glossary.acronyms.items()), [
            ("TA", "towed array"), ("SSS", "side-scan sonar")])

    def test_abstract_is_read_on_its_own(self) -> None:
        # The abstract defines SPT and uses it: nothing to report there,
        # and its definition does not count for the body.
        lines = [f.line for f in self.findings if f.check == "acronym"]
        self.assertNotIn(3, lines)
        self.assertIn(6, lines)

    def test_abstract_without_a_section_is_read_on_its_own(self) -> None:
        # The text has to define its acronyms again: only its second
        # definition is one too many.
        about = ("The side-scan sonar (SSS) found nine nets in the three bays "
                 "that the boat could visit before the storm came. The divers "
                 "found two more, which were too small for it. All of them "
                 "were lifted in a week, and the harbour keeps them for a "
                 "year.")
        text = ("The side-scan sonar (SSS) is towed.\n\n"
                "Nobody tows the side-scan sonar (SSS) in winter.\n")
        for name, whole in (
            ("bold.tex", "\\begin{document}\n\\textbf{Abstract}\n\n"
                         f"{about}\n\n\\section{{Introduction}}\n{text}"
                         "\\end{document}\n"),
            ("bold.md", f"**Abstract**\n\n{about}\n\n# Nets\n\n{text}"),
            ("plain.txt", f"Abstract: {about}\n\n{text}"),
        ):
            with self.subTest(name=name):
                findings, _, _ = check_document(
                    read_document(Path(name), whole))
                lines = whole.split("\n")
                self.assertEqual(
                    [(lines[f.line - 1][:6], f.original, f.suggestion)
                     for f in findings if f.check == "acronym"],
                    [("Nobody", "side-scan sonar (SSS)", "SSS")])

    def test_abstract_can_have_several_paragraphs(self) -> None:
        findings, _, _ = check_document(read_document(Path("a.md"), (
            "# Nets\n\n## Abstract\n\nAim. The ROV " + "looks for nets " * 15
            + "in a bay.\n\nResults. A remotely operated vehicle (ROV) found "
            "nine nets.\n\n## Nets\n\nA remotely operated vehicle (ROV) "
            "dives.\n"
        )))
        self.assertEqual(
            [(f.line, f.reason) for f in findings if f.check == "acronym"],
            [(5, "ROV is used before its definition (line 7); define it "
              "here.")])

    def test_abstract_does_not_go_on_into_the_text(self) -> None:
        # A PDF can lose the heading of the introduction. The section
        # "Abstract" then has all text up to the next heading.
        about = ("The side-scan sonar (SSS) found nine nets. " + "Nets " * 40)
        filler = "The boat went out again on the next day. " * 20
        text = (f"# Nets\n\n## Abstract\n\n{about}\n\nThe side-scan sonar "
                f"(SSS) is towed. {filler}\n\n{filler}\n\n{filler}\n")
        findings, _, _ = check_document(read_document(Path("a.md"), text))
        self.assertEqual([f for f in findings if f.check == "acronym"], [])

    def test_acronym_explained_only_in_another_part(self) -> None:
        # The abstract is read without the text, and a caption may not have
        # been seen yet. The finding names the line with the definition.
        findings, undefined, glossary = check_document(read_document(
            Path("a.md"), (
                "# Nets\n\n## Abstract\n\nThe ROV and the towed array "
                "(TA) found nets.\n\n## Methods\n\nA remotely operated "
                "vehicle (ROV) dived. The TA followed it.\n\nFigure 1. The "
                "catch per unit effort (CPUE), by towed array (TA).\n\n"
                "## Results\n\nThe CPUE fell in the bay that the ROV saw.\n"
            )))
        self.assertEqual(undefined, [])
        self.assertEqual([(f.line, f.original, f.reason) for f in findings], [
            (5, "ROV", "ROV is explained only in the text (line 9); spell it "
             "out here too."),
            (9, "TA", "TA is explained only in the abstract (line 5); define "
             "it here again."),
            (15, "CPUE", "CPUE is explained only in a caption (line 11); "
             "define it here."),
        ])
        # The model gets the definitions as before, none from a caption.
        self.assertEqual(glossary.acronyms, {
            "TA": "towed array", "ROV": "remotely operated vehicle"})

    def test_words_beside_an_acronym_explain_it(self) -> None:
        # They prove less than a definition, but the reader finds something.
        for text, listed in (
            ("Die MRT war neu. Die Kamera (MRT) stand im Keller.", []),
            ("It is a remotely operated\n\n[ROV] vehicle.", []),
            ("We used a remotely operated vehicle, ROV, twice.", []),
            ("The remotely operated vehicle (ROV 3) was lost.", []),
            ("SSS side-scan sonar, TA towed array.", []),
            ("The HAP is new. HAP: hazard analysis and prevention.", []),
            # With these signs, letters from inside the words count too.
            ("Some tetrodotoxin (TTX, from a fish) was lost.", []),
            ("Some tetrodotoxin (TTX; from a fish) was lost.", []),
            *((f"The TTX fell. Words: TTX{sign}tetrodotoxin, from a fish.",
               []) for sign in (", ", ": ", " = ", " (", " [", " – ", "—",
                                " - ")),
            ("The DNP fell. DNP = 2,4-dinitrophenol.", []),
            ("The KLD rose. KLD: Kullback–Leibler divergence.", []),
            ("The TTX fell. TTX, tetrodotoxin – from a fish.", []),
            # Places, names, other capitals, and words of other sentences.
            ("The crew came from Cadiz, CA.", ["CA"]),
            ("The crew came from Cadiz, CA, in May.", ["CA"]),
            ("It grew in the striatum (SI Table 2).", ["SI"]),
            ("The rope of a vessel ROV broke.", ["ROV"]),
            ("The ROI results in noise.", ["ROI"]),
            ("An old net (TA; tuna) is long.", ["TA"]),
            ("All the boats sailed home again in the cold (ABC, in red).",
             ["ABC"]),
            ("ABC, all the boats sailed home again in the cold.", ["ABC"]),
            ("Two firms (LXQ, TRW) built it.", ["LXQ", "TRW"]),
            ("LXQ, a firm from Oslo, built it.", ["LXQ"]),
            ("The PT1, PT2 and PT3 rose.", ["PT1", "PT2", "PT3"]),
            ("The NET (net-tools, version 2) held.", ["NET"]),
            ("The dive (e.g., TAX) was long.", ["TAX"]),
        ):
            with self.subTest(text=text):
                findings, undefined, glossary = check_document(
                    read_document(Path("a.txt"), text))
                self.assertEqual([one.short for one in undefined], listed)
                self.assertEqual((findings, glossary.acronyms), ([], {}))

    def test_an_explanation_outside_the_prose_counts(self) -> None:
        # A table of abbreviations, or commands that print long forms.
        for name, text in (
            ("a.md", "The ROV and the TTX sank.\n\n| Short | Long form |\n"
             "| --- | --- |\n| **ROV** | remotely operated vehicle |\n"
             "| TTX | tetrodotoxin |"),
            ("a.md", "The TTX fell.\n\n| Poison | Fish |\n| --- | --- |\n"
             "| Tetrodotoxin (TTX) | 3 |"),
            ("a.tex", "\\newacronym{t}{TTX}{tetrodotoxin}\n"
             "\\begin{document}\nThe TTX fell.\n\\end{document}"),
            ("a.tex", "The TTX fell.\n\n\\begin{tabular}{ll}\n"
             "TTX & tetrodotoxin \\\\\n\\end{tabular}"),
        ):
            with self.subTest(text=text):
                self.assertEqual(check_document(
                    read_document(Path(name), text))[:2], ([], []))
        # Not a comment, a cell with a number, or a title in a reference.
        for name, text in (
            ("a.tex", "The ROV dived.\n% ROV = remotely operated vehicle"),
            ("a.md", "The ROV dived.\n\n| Boat | Depth |\n| --- | --- |\n"
             "| ROV | 20 m |\n| Barge | 3 m (ROV) |"),
            ("a.md", "The ROV dived.\n\n# References\n\n[1] K. Lind. ROV, "
             "remotely operated vehicle. Ice 3, 1-9 (2020).\n[2] P. Moe. The "
             "bay. Ice 4, 2-8 (2021)."),
        ):
            with self.subTest(text=text):
                _, undefined, _ = check_document(
                    read_document(Path(name), text))
                self.assertEqual([one.short for one in undefined], ["ROV"])

    def test_an_explanation_anywhere_is_enough(self) -> None:
        text = ("# Nets\n\n{front}\n\n## Abstract\n\n{abstract}\n\n"
                "## Methods\n\n{methods}\n")
        for front, abstract, methods in (
            ("Abbreviations: SSS, side-scan sonar.", "The SSS found nets.",
             "It is towed."),
            ("Abbreviations: side-scan sonar (SSS).", "The SSS found nets.",
             "It is towed."),
            ("", "A side-scan sonar, SSS, found nets.", "The SSS is towed."),
            ("", "The SSS found nets.",
             "It is a side-scan sonar, SSS, on a rope."),
            ("", "It found nets.",
             "The SSS is towed.\n\nFigure 1. SSS, side-scan sonar."),
            # "Explained only in the text" would not be true here.
            ("", "A side-scan sonar [SSS] found nets.",
             "A side-scan sonar (SSS) is towed."),
            ("", "The SSS found nets. A side-scan sonar, SSS, is towed.",
             "A side-scan sonar (SSS) is long."),
        ):
            with self.subTest(front=front, abstract=abstract):
                findings, undefined, _ = check_document(read_document(
                    Path("a.md"), text.format(
                        front=front, abstract=abstract, methods=methods)))
                self.assertEqual((findings, undefined), ([], []))

    def test_an_acronym_explained_first_is_not_used_too_early(self) -> None:
        late = ["ASV is used before its definition (line 3); define it here."]
        for first, reasons in (
            ("Abbreviations: ASV, autonomous surface vehicle. The ASV left.",
             []),
            ("The small boat (ASV) left at dawn. The ASV came back.", []),
            ("The ASV left at dawn. The small boat (ASV) came back.", late),
        ):
            with self.subTest(first=first):
                findings, undefined, _ = check_document(read_document(
                    Path("a.txt"), first + "\n\nAn autonomous surface vehicle "
                    "(ASV) needs no lunch."))
                self.assertEqual([f.reason for f in findings], reasons)
                self.assertEqual(undefined, [])

    def test_initials(self) -> None:
        for words, short, expected in (
            ("rate of change", "ROC", True),
            ("signal-to-noise ratio", "SNR", True),
            ("the magnetic resonance", "MR", True),
            ("graph theory", "GTX", False),
            ("magnetic resonance imaging", "fMRI", False),
            # A hyphenated word's later parts may give no letter.
            ("non-negative matrix factorization", "NMF", True),
            ("Findable, Accessible, Interoperable, and Re-usable", "FAIR",
             True),
            # Letters from inside a word, in order.
            ("multilayer perceptron", "MLP", True),
            ("deoxyribonucleic acid", "DNA", True),
            ("perceptron", "MLP", False),
            ("the model classifier", "MLP", False),
        ):
            with self.subTest(words=words):
                self.assertEqual(_initials_match(words, short), expected)

    def test_known_acronyms_and_reversed_definitions(self) -> None:
        findings, undefined, glossary = check_document(read_document(
            Path("a.txt"),
            "We used MRI and DNA. MSD (mean squared displacement) was low."
            " The MSD grew.",
        ))
        self.assertEqual((findings, undefined), ([], []))
        self.assertEqual(glossary.acronyms,
                         {"MSD": "mean squared displacement"})

    def test_ties_and_allowed_repeats_are_not_reported(self) -> None:
        findings, _, glossary = check_document(read_document(
            Path("a.txt"),
            "The data set and the dataset. We said that that was fine. "
            "The color and the colour.",
        ))
        self.assertEqual(findings, [])
        self.assertEqual((glossary.terms, glossary.spelling), ({}, ""))

    def test_plural_analyses_is_not_uk_spelling(self) -> None:
        # "analyses" is also the plural noun in US English; "analysed"
        # is still reported in a US document.
        findings, _, glossary = check_document(read_document(
            Path("a.txt"),
            "We analyzed the color. The analyses were analysed again.",
        ))
        self.assertEqual(glossary.spelling, "US")
        self.assertEqual(
            [(f.original, f.suggestion) for f in findings
             if f.check == "spelling"],
            [("analysed", "analyzed")],
        )

    def test_code_names_and_urls_are_not_terms(self) -> None:
        findings, _, glossary = check_document(read_document(
            Path("a.txt"),
            "The loadData file load_data.m will load data. "
            "See https://example.org/loadData and loaddata.org.",
        ))
        self.assertEqual(glossary.terms, {})
        self.assertNotIn("term", [finding.check for finding in findings])

    def test_long_sentences(self) -> None:
        limit = _configuration.LONG_SENTENCE_WORDS
        words = [("alpha", "beta", "gamma")[i % 3] for i in range(limit + 1)]
        words[0] = "Alpha"  # A sentence starts with a capital.
        text = "Short one. " + " ".join(words) + "."
        findings, _, _ = check_document(read_document(Path("a.txt"), text))
        self.assertEqual(
            _summary(findings),
            [(1, LEVEL_STYLE, "long sentence", " ".join(words[:8]), "")],
        )
        self.assertEqual(findings[0].reason,
                         f"{limit + 1} words; consider splitting it.")

    def test_a_citation_is_no_word_of_a_long_sentence(self) -> None:
        # "\cite{...}" is read as "[cite]", which the document never prints.
        limit = _configuration.LONG_SENTENCE_WORDS
        for count, reasons in (
            (limit, []),
            (limit + 1, [f"{limit + 1} words; consider splitting it."]),
        ):
            with self.subTest(count=count):
                words = [("alpha", "beta", "gamma")[i % 3]
                         for i in range(count)]
                text = ("Alpha \\cite{a}, " + " ".join(words[1:-1])
                        + r" \cite{b} omega~\cite{c}.")
                findings, _, _ = check_document(
                    read_document(Path("a.tex"), text))
                self.assertEqual([f.reason for f in findings], reasons)
                for found in findings:
                    self.assertTrue(found.original.startswith(
                        "Alpha [cite], beta gamma"))

    def test_caption_parts_are_counted_apart(self) -> None:
        # A caption's panels or phrases, between ".", ";" and ":", are
        # each counted; the same text outside a caption is one sentence.
        panel = " ".join(["word"] * (_configuration.LONG_SENTENCE_WORDS // 2))
        text = f"Steps: a {panel}; b {panel}; c {panel}.\n"
        for prefix, flagged in (("", 1), ("Figure 1. ", 0)):
            with self.subTest(prefix=prefix):
                findings, _, _ = check_document(
                    read_document(Path("a.txt"), prefix + text)
                )
                self.assertEqual(
                    [f.check for f in findings].count("long sentence"),
                    flagged,
                )

    def test_captions_are_not_read_for_acronyms(self) -> None:
        # A caption may define an acronym again, and where it is printed
        # is not where it is read; its acronyms count nowhere.
        document = read_document(Path("a.md"), (
            "Figure 1. Mean squared displacement (MSD) per cell.\n\n"
            "The mean squared displacement (MSD) grew.\n\n"
            "Figure 2: The MSD again.\n"
        ))
        findings, _, _ = check_document(document)
        self.assertEqual(
            [f for f in findings if f.check.startswith("acronym")], [],
        )

    def test_lists_of_references_are_not_read_for_acronyms(self) -> None:
        # The initials of authors look like acronyms, and a title can
        # define one.
        entries = "".join(
            f"{number}. Lind KT, Moe PB. Side-scan sonar (SSS) at night. "
            f"Synthetic Nets {number}, 14-19 (2014).\n\n"
            for number in range(1, 7))
        text = "We used side-scan sonar (SSS) and the QV knot.\n\n"
        for name, whole in (
            ("heading.md", f"# Nets\n\n{text}## References\n\n{entries}"),
            ("heading.txt", f"{text}REFERENCES\n{entries}"),
            ("no_heading.txt", f"{text}We thank the crew.\n\n{entries}"),
            ("typed.tex", f"\\section{{Nets}}\n{text}"
                          f"\\section*{{References}}\n{entries}"),
        ):
            with self.subTest(name=name):
                findings, undefined, glossary = check_document(
                    read_document(Path(name), whole))
                self.assertEqual(
                    [f for f in findings if f.check == "acronym"], [])
                self.assertEqual([one.short for one in undefined], ["QV"])
                self.assertEqual(glossary.acronyms,
                                 {"SSS": "side-scan sonar"})

    def test_title_addresses_and_keywords_are_not_read_for_acronyms(
        self,
    ) -> None:
        # Nobody defines an acronym there, and addresses look like one.
        about = "The remotely operated vehicle (ROV) found nine nets."
        text = "A remotely operated vehicle (ROV) is quiet. The QV knot holds."
        for name, whole in (
            ("command.tex", "\\title{Nine ROV dives}\n\\author{A. Lind}\n"
             "\\affiliation{KTH, Oslo, NO}\n\n\\begin{abstract}\n"
             f"{about}\n\\end{{abstract}}\n\\keywords{{nets, ROV, SOS}}\n\n"
             f"\\section{{Introduction}}\n{text}\n"),
            ("headings.md", "# Nine ROV dives\n\nA. Lind, KTH, Oslo, NO\n\n"
             f"## Abstract\n\n{about}\n\nKeywords: nets, ROV, SOS\n\n"
             f"## Introduction\n\n{text}\n"),
        ):
            with self.subTest(name=name):
                findings, undefined, _ = check_document(
                    read_document(Path(name), whole))
                self.assertEqual(findings, [])
                self.assertEqual([one.short for one in undefined], ["QV"])

    def test_text_before_a_late_abstract_is_read(self) -> None:
        # Some journals print an abstract in English at the end.
        _, undefined, _ = check_document(read_document(Path("a.md"), (
            "# Garn\n\nVon der KTH.\n\n## Einleitung\n\nDer QV-Knoten und "
            "der LX halten.\n\n## Abstract\n\nThe LX holds.\n"
        )))
        self.assertEqual([(one.short, one.line) for one in undefined],
                         [("LX", 7), ("LX", 11)])

    def test_text_after_a_list_of_references_is_read(self) -> None:
        # The list ends with its section, its own subsections included.
        _, undefined, _ = check_document(read_document(Path("a.md"), (
            "# Nets\n\n## References\n\n### Books\n\nLind KT (2014) Nets."
            "\n\n### Articles\n\nMoe PB (2018) Knots.\n\n"
            "## How to mend a net\n\nThe QV knot holds.\n"
        )))
        self.assertEqual([one.short for one in undefined], ["QV"])

    def test_caption_labels(self) -> None:
        document = read_document(Path("a.txt"), (
            "Figure 1. A.\n\nSupplementary Fig. 2b: B.\n\nTable 3 | C.\n\n"
            "Box 4. D.\n\nFig. 1 shows E.\n\nStep 1. F.\n"
        ))
        self.assertEqual(
            [p.caption for p in document.paragraphs],
            [True, True, True, True, False, False],
        )


class TestConfiguration(unittest.TestCase):

    def test_spelling_pairs_are_us_then_uk(self) -> None:
        pairs = dict(_configuration.SPELLING_PAIRS)
        self.assertEqual(pairs["color"], "colour")
        self.assertEqual(pairs["analyze"], "analyse")
        self.assertIn("mri", _configuration.KNOWN_ACRONYMS)

    def test_bad_pairs_are_rejected(self) -> None:
        for entry in ("color", "color:color", "a:b:c", ":colour"):
            with self.subTest(entry=entry):
                with self.assertRaisesRegex(ValueError, "us:uk"):
                    _configuration._spelling_pairs(
                        "example", {"PAIRS": [entry]}, "PAIRS"
                    )


if __name__ == "__main__":
    unittest.main()
