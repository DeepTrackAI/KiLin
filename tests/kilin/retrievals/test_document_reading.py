"""Verify complete-document selection from indexed retrieval evidence.

Selection is deterministic and uses estimated evidence budgets, without
loading external source files or embedding models.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import FrozenInstanceError
import math
from pathlib import Path
from typing import get_args
import unicodedata
import unittest

from kilin.defaults import load_defaults_section
from kilin.retrievals import document_reading as dr
from kilin.retrievals.code_graph import CodeEntity, CodeGraph
from tests.kilin.retrievals._support import chunk, ranked


class TestDocumentPathMatching(unittest.TestCase):
    """Verify filename, stem, author, and dominant-file heuristics."""

    def setUp(self) -> None:
        """Create a varied collection of literature source paths.

        """
        self.paths = [
            Path("papers/smith2020.pdf"),
            Path("papers/lee25networks.pdf"),
            Path("code/train.py"),
            Path("papers/smith2024.pdf"),
        ]

    def test_token_estimation_rounds_up(self) -> None:
        """Estimate tokens using the configured characters-per-token rule.

        """

        width = load_defaults_section("RETRIEVAL")[
            "DOCUMENT_CHARACTERS_PER_TOKEN"
        ]
        for value in ("", "a", "abcd", "abcde", "a" * 25):
            self.assertEqual(
                dr.estimate_tokens(value), math.ceil(len(value) / width)
            )

    def test_full_path_preferred_to_basename(self) -> None:
        """An explicit repository path takes precedence over stem matching.

        """
        found = dr.named_paths("Read code/train.py", self.paths)
        self.assertEqual(found, [Path("code/train.py")])

    def test_backslash_path_matches(self) -> None:
        """Normalize Windows-style path separators in user questions.

        """
        found = dr.named_paths("inspect CODE\\TRAIN.PY", self.paths)
        self.assertEqual(found, [Path("code/train.py")])

    def test_basename_and_stem_matching(self) -> None:
        """Match exact filenames and sufficiently long bounded stems.

        """
        self.assertEqual(
            dr.named_paths("smith2020.pdf", self.paths),
            [Path("papers/smith2020.pdf")],
        )
        self.assertEqual(
            dr.named_paths("smith2020 study", self.paths),
            [Path("papers/smith2020.pdf")],
        )
        self.assertEqual(
            dr.named_paths("smith20201", self.paths), [],
        )

    def test_optional_author_year_recognition(self) -> None:
        """Author-name heuristics are opt-in and require safe boundaries.

        """
        self.assertEqual(dr.named_paths("Smith's paper", self.paths), [])
        self.assertEqual(
            dr.named_paths("Smith's paper", self.paths, authors=True),
            [Path("papers/smith2020.pdf"), Path("papers/smith2024.pdf")],
        )
        self.assertEqual(
            dr.named_paths("Summarize lee25.", self.paths, authors=True),
            [Path("papers/lee25networks.pdf")],
        )

    def test_author_names_without_year_need_author_use(self) -> None:
        """Ordinary words do not select a file whose stem has no year.

        """
        paths = [
            Path("docs/build_steps.md"),
            Path("papers/smith_review.pdf"),
            Path("papers/smith2020.pdf"),
        ]
        for question in (
            "Which build options are supported?",
            "How does the smith method work?",
        ):
            with self.subTest(question=question):
                self.assertEqual(
                    dr.named_paths(question, paths[:2], authors=True), []
                )
        for question in (
            "Summarize Smith's paper",
            "summarize smith\u2019s review",
            "what does the smith et al. paper say?",
        ):
            with self.subTest(question=question):
                self.assertEqual(
                    dr.named_paths(question, paths[:2], authors=True),
                    [Path("papers/smith_review.pdf")],
                )
        self.assertEqual(
            dr.named_paths("How does the Smith method work?", paths,
                           authors=True),
            [Path("papers/smith2020.pdf")],
        )

    def test_ordinary_words_are_no_authors(self) -> None:
        """A file name can begin with a word of the question."""
        paths = [Path(name) for name in (
            "memory_2019.pdf", "results2.md", "paper1.pdf", "paper2.pdf",
            "document_a.pdf", "figure1.md", "review1.docx", "study_a.txt",
        )]
        for question, names in (
            ("How does memory decay?", ()),
            ("How does memory decay in Paris?", ()),
            ("Memory decays with time. Why?", ()),
            ("Memory decays. How does memory recover?", ()),
            ("What are the results?", ()),
            ("Which paper measures the diffusion coefficient?", ()),
            ("What does the paper report about noise?", ()),
            ("What does the Paper report about noise?", ()),
            ("Which document reports the noise?", ()),
            ("What does Figure 3 show?", ()),
            ("Study A enrolled 40 patients.", ()),
            ("In our study, Study A comes first.", ()),
            ("Review the abstract.", ()),
            ("What does the memory paper say?", ("memory_2019.pdf",)),
            ("What does Memory say about noise?", ("memory_2019.pdf",)),
            ("Compare paper1 with paper2.", ("paper1.pdf", "paper2.pdf")),
        ):
            with self.subTest(question=question):
                self.assertEqual(
                    dr.named_paths(question, paths, authors=True),
                    [Path(name) for name in names])

    def test_words_that_name_nobody(self) -> None:
        """No determiner is an author, and "a review" is no known file."""
        paths = [Path(name) for name in (
            "the_role_of_noise.pdf", "our_model.pdf", "in_vivo.pdf",
            "one_shot2020.pdf", "review.docx", "noise2021.pdf",
        )]
        for question, names in (
            ("Summarize the paper.", ()),
            ("Improve our paper.", ()),
            ("What is shown in paper 3?", ()),
            ("Is there one paper about lasers?", ()),
            ("Write a review article about lasers.", ()),
            ("Write a short review article about lasers.", ()),
            ("Is there a noise paper?", ()),
            ("Summarize the review article.", ("review.docx",)),
            ("Compare a draft with the review article.", ("review.docx",)),
            ("Write a summary of review article.", ("review.docx",)),
            ("Summarize the noise paper.", ("noise2021.pdf",)),
        ):
            with self.subTest(question=question):
                self.assertEqual(
                    dr.named_paths(question, paths, authors=True),
                    [Path(name) for name in names])

    def test_short_names_and_names_with_accents(self) -> None:
        paths = [Path(name) for name in (
            "li2019.pdf", "he2016.pdf", "m\u00fcller_2020.pdf",
            unicodedata.normalize("NFD", "bj\u00f6rk21.pdf"))]
        for question, position in (
            ("Summarize the Li paper.", 0), ("What does Li say?", 0),
            ("What does He say about residual networks?", 1),
            ("Summarize the He et al. paper.", 1),
            ("What does he say about residual networks?", None),
            ("Summarize the M\u00fcller paper.", 2),
            ("Does M\u00fcller agree?", 2), ("Does Bj\u00f6rk agree?", 3),
        ):
            with self.subTest(question=question):
                self.assertEqual(
                    dr.named_paths(question, paths, authors=True),
                    [] if position is None else [paths[position]])

    def test_authors_written_as_names(self) -> None:
        paths = [Path(name) for name in (
            "smith2020.pdf", "lee21.pdf", "park_review.pdf", "dna_2019.pdf")]
        for question, names in (
            ("What does Smith say about dyes?", ("smith2020.pdf",)),
            ("Compare Smith with Lee.", ("smith2020.pdf", "lee21.pdf")),
            ('Is "Smith" right?', ("smith2020.pdf",)),
            ("According to Lee, what limits the force?", ("lee21.pdf",)),
            ("Smith et al. use a dye. Which one?", ("smith2020.pdf",)),
            ("Smith (2020) uses a dye. Which one?", ("smith2020.pdf",)),
            ("Summarize Smith 2020.", ("smith2020.pdf",)),
            ("Compare the models \u2013 Smith and Lee.",
             ("smith2020.pdf", "lee21.pdf")),
            ("Compare:\n- Smith 2020\n- Lee et al.",
             ("smith2020.pdf", "lee21.pdf")),
            # Any first word has a capital letter.
            ("Smith uses a dye. Which one?", ()),
            ("Check this:\n- Smith uses a dye\n  - Lee uses none", ()),
            ("Check this\nSmith uses a dye\n2) Lee uses none", ()),
            # An abbreviation needs the noun.
            ("How does DNA bind?", ()),
            ("What does the DNA paper say?", ("dna_2019.pdf",)),
            ("What does smith say about dyes?", ()),
            # Without a year, the noun is needed.
            ("What does Park say?", ()),
            ("What does the park paper say?", ("park_review.pdf",)),
        ):
            with self.subTest(question=question):
                self.assertEqual(
                    dr.named_paths(question, paths, authors=True),
                    [Path(name) for name in names])

    def test_author_names_never_select_code_files(self) -> None:
        """Words read as author names do not limit the search to code.

        Reproduced in issue 222: "a tool's output" selected the
        ``tool_*`` modules and "the downloaded model files" the
        ``model_*`` modules, leaving out the functions asked about.

        """
        code = [
            Path("mini_app/__init__.py"),
            Path("mini_app/tool_registry.py"),
            Path("mini_app/tool_runner.py"),
            Path("mini_app/tool_settings.py"),
            Path("mini_app/outputs.py"),
            Path("mini_app/model_catalog.py"),
            Path("mini_app/model_loader.py"),
            Path("mini_app/hub.py"),
            Path("notebooks/smith2020_analysis.ipynb"),
            Path("scripts/lee25_fit.py"),
        ]
        for question in (
            "Explain how save_output_file writes a tool's output into the "
            "project without overwriting an existing file.",
            "Explain how download_model reports download progress to its "
            "caller, and where the downloaded model files are stored.",
            "Explain how save_output_file writes an output file into the "
            "project without overwriting an existing file.",
            "What does Smith's analysis compute?",
            "Run the lee25 fit.",
        ):
            with self.subTest(question=question[:40]):
                self.assertEqual(
                    dr.named_paths(question, code, authors=True), []
                )
        # Code is still named by its file name or a marked stem.
        self.assertEqual(
            dr.named_paths("What does tool_runner.py do?", code,
                           authors=True),
            [code[2]],
        )
        # Documentation named after what it covers is not selected by
        # ordinary words either: these are the questions of the paper's
        # code example, in KíLín's own repository.
        docs = [Path("docs/tool_packages.md"),
                Path("docs/model_management.md"), Path("kilin/rag.py")]
        for question in (
            "Explain how save_output_file writes a tool's output into the "
            "project without overwriting an existing file.",
            "Explain how download_model reports download progress to its "
            "caller, and where the downloaded model files are stored.",
        ):
            with self.subTest(question=question[:40]):
                self.assertEqual(
                    dr.named_paths(question, docs, authors=True), []
                )
        # In a mixed project, the author name selects only the document.
        mixed = code + [Path("papers/smith2020.pdf")]
        self.assertEqual(
            dr.named_paths("Summarize Smith's paper", mixed, authors=True),
            [Path("papers/smith2020.pdf")],
        )

    def test_plain_word_stems_need_a_file_marker(self) -> None:
        """A plain-word stem names its file only when marked as one.

        """
        paths = [Path("kilin/project.py"), Path("papers/hinton.pdf")]
        for question, expected in (
            ("How does the project type affect the query?", []),
            ("What does the project module define?", [paths[0]]),
            ("Explain `project` briefly.", [paths[0]]),
            ("What does the hinton paper claim?", [paths[1]]),
            ("Is project.py imported?", [paths[0]]),
        ):
            with self.subTest(question=question):
                self.assertEqual(dr.named_paths(question, paths), expected)
        self.assertTrue(
            dr._names_stem("see data_loader now", Path("data_loader.py"))
        )

    def test_generic_file_words_name_no_file(self) -> None:
        """A noun for any file does not name a file with a plain-word stem.

        """
        docs = [
            Path("docs/architecture.md"),
            Path("docs/configuration.md"),
            Path("docs/module_map.md"),
        ]
        code = [
            Path("kilin/chat.py"),
            Path("kilin/config.py"),
            Path("kilin/router.py"),
            Path("kilin/settings.py"),
            Path("kilin/indexing/pipeline.py"),
            Path("notebooks/training.ipynb"),
        ]
        pasted = (
            "Revise this paragraph.\n\n\\subsection{Software "
            "architecture}\nUsers edit the configuration file "
            "(\\texttt{profile.ini}); the chat window and the router "
            "file are described in the module map.\n"
        )
        for paths, question, expected in (
            # Reproduced in issue 156.
            (docs, "Revise this section about the configuration file "
                   "(\\texttt{profile.ini}) and the architecture.", []),
            (docs, "Explain the configuration file used by the "
                   "application.", []),
            (docs, "How should I configure this experiment?", []),
            (docs, pasted, []),
            (docs, "Summarize docs/configuration.md.", [docs[1]]),
            (docs, "Explain configuration.md.", [docs[1]]),
            (docs, "Explain `configuration`.", [docs[1]]),
            (docs, "What does the architecture document say?", [docs[0]]),
            (docs, "Compare architecture.md and module_map.md.",
             [docs[0], docs[2]]),
            # A noun for another kind of file does not mark the stem.
            (docs, "What does the configuration module do?", []),
            (code, "Which config file does the app read?", []),
            (code, "How does the settings file get parsed?", []),
            (code, "Where is the router file loaded?", []),
            (code, "How does the chat window scroll?", []),
            (code, pasted, []),
            (code, "What does the chat module do?", [code[0]]),
            (code, "Explain the indexing pipeline script.", [code[4]]),
            (code, "Explain the training notebook.", [code[5]]),
            (code, "Is router.py imported?", [code[2]]),
        ):
            with self.subTest(question=question[:50]):
                self.assertEqual(
                    dr.named_paths(question, paths, authors=True), expected
                )

    def test_paper_names_and_authors_keep_matching(self) -> None:
        """Paper file names, author-year citations, and paper nouns match.

        """
        papers = [
            Path("papers/smith2024.pdf"),
            Path("papers/paper_a.pdf"),
            Path("papers/paper_b.pdf"),
            Path("papers/hinton.pdf"),
        ]
        for question, expected in (
            ("According to Smith et al. (2024), what changed?",
             [papers[0]]),
            ("Compare paper_a.pdf and paper_b.pdf.", papers[1:3]),
            ("What does the hinton paper claim?", [papers[3]]),
            ("Compare the configuration methods described across the "
             "papers.", []),
        ):
            with self.subTest(question=question):
                self.assertEqual(
                    dr.named_paths(question, papers, authors=True), expected
                )

    def test_author_use_needs_a_name_or_a_document_noun(self) -> None:
        """Possessives and identifiers are read as names only when apt.

        """
        papers = [Path("papers/smith_review.pdf"),
                  Path("papers/model_survey.pdf")]
        for question, expected in (
            ("Summarize Smith's findings.", [papers[0]]),
            ("summarize smith\u2019s review", [papers[0]]),
            ("What does the smith paper report?", [papers[0]]),
            ("How does the smith model handle noise?", []),
            ("How is a model's output checked?", []),
            ("Why does load_model report errors?", []),
        ):
            with self.subTest(question=question):
                self.assertEqual(
                    dr.named_paths(question, papers, authors=True), expected
                )

    def test_author_boundary_cases(self) -> None:
        """Do not match author prefixes inside unrelated words.

        """
        for stem, named in (
            ("smithsonian", False), ("smith_data", True), ("smith-data", True),
            ("smith2025", True), ("smith", True), ("other25", False),
        ):
            with self.subTest(stem=stem):
                paths = [Path(f"{stem}.pdf")]
                self.assertEqual(
                    dr.named_paths("the smith paper", paths, authors=True),
                    paths if named else [])

    def test_named_paths_keeps_input_order(self) -> None:
        """Multiple file-name matches preserve the candidate path ordering.

        """
        paths = [Path("b/train.py"), Path("a/train.py")]
        self.assertEqual(dr.named_paths("train.py", paths), paths)

    def test_overlapping_extensions_and_independent_mentions(self) -> None:
        """A longer name does not also request the shorter historical one.

        """

        old = Path("Hum_Castro.pdf")
        current = Path("Hum_Castro.pdf.pdf")
        summary = Path("Hum_Castro.pdf_summary.pdf")
        criteria = Path("Review instructions, VR-BUL-call3.docx")
        paths = [old, criteria, current, summary]
        for question, expected in (
            ("Read Hum_Castro.pdf.pdf.", [current]),
            ("Read Hum_Castro.pdf_summary.pdf.", [summary]),
            ("Read Hum_Castro.pdf.", [old]),
            ("Compare Hum_Castro.pdf.pdf with Hum_Castro.pdf.",
             [old, current]),
            ("Compare Hum_Castro.pdf.pdf using the criteria in "
             "Review instructions, VR-BUL-call3.docx.", [criteria, current]),
            ("Read Hum_Castro.pdf.pdf and Hum_Castro.pdf_summary.pdf.",
             [current, summary]),
        ):
            with self.subTest(question=question):
                self.assertEqual(dr.named_paths(question, paths), expected)
                self.assertEqual(
                    dr.named_paths(question, paths[::-1]), expected[::-1],
                )

    def test_explicit_aliases_are_resolved_at_each_mention(self) -> None:
        """Qualified paths disambiguate only the mentions they overlap.

        """

        root = Path("train.py")
        first = Path("code/train.py")
        second = Path("examples/train.py")
        other = Path("papers/other.pdf")
        paths = [root, first, second, other]
        for question, expected in (
            ("Read code/train.py.", [first]),
            ("Read CODE\\TRAIN.PY.", [first]),
            ("Read ./train.py and examples/train.py.", [root, second]),
            ("Read code/train.py and other.pdf.", [first, other]),
            ("Read /workspace/code/train.py.", [first]),
            ("Read code/train.py and train.py.", [root, first]),
            ("Read examples/train.py and code/train.py.", [first, second]),
        ):
            with self.subTest(question=question):
                self.assertEqual(dr.named_paths(question, paths), expected)
        # Without a root-level file, the bare name remains ambiguous.
        self.assertEqual(
            dr.named_paths("Read train.py and other.pdf.", paths[1:]),
            paths[1:],
        )
        self.assertEqual(
            dr.named_paths("Read code/train.py and train.py.", paths[1:]),
            [first, second],
        )

    def test_filename_boundaries_include_hyphens_and_paths(self) -> None:
        """Words inside a different filename are not explicit operands.

        """

        old = Path("data_loader.pdf")
        nested = Path("papers/model2024.pdf")
        paths = [old, nested]
        for question in (
            "Read unrelateddata_loader.pdf.",
            "Read data_loader.pdf.pdf.",
            "Read data_loader.pdf-summary.pdf.",
            "Read pre-data_loader.pdf.",
            "Read pre-data_loader.",
            "Read data_loader-old.pdf.",
            "Read data_loader.pdf/child.md.",
            "Read unrelated-papers/model2024.pdf.",
            "Read other/model2024.pdf.",
            "Read model2024-analysis.pdf.",
        ):
            with self.subTest(question=question):
                self.assertEqual(
                    dr.named_paths(question, paths, authors=True), [],
                )
        for question in (
            "Read (data_loader.pdf).",
            "Read `data_loader.pdf`!",
            "Read data_loader.pdf, please.",
            "Read data_loader.pdf...",
        ):
            with self.subTest(question=question):
                self.assertEqual(dr.named_paths(question, paths), [old])

    def test_competing_names_with_spaces_and_unicode(self) -> None:
        """Choose the longest named span and preserve original paths.

        """

        short = Path("Doe.pdf")
        long = Path("John Doe.pdf")
        unicode = Path("papers/Analys omgång 1.pdf")
        paths = [short, long, unicode]
        self.assertEqual(dr.named_paths("Read John Doe.pdf.", paths), [long])
        self.assertEqual(
            dr.named_paths("Read John Doe.pdf and Doe.pdf.", paths),
            [short, long],
        )
        self.assertEqual(
            dr.named_paths("Read «ANALYS OMGA\u030ang 1.PDF».", paths),
            [unicode],
        )

    def test_dominant_path_scores_and_restriction(self) -> None:
        """Sum fusion scores per file, respecting explicit candidate paths.

        """
        first = chunk("a", path="a.py")
        second = chunk("b", path="b.py")
        hits = [ranked(first, 0.3), ranked(second, 0.5),
                ranked(first, 0.4)]
        self.assertEqual(dr.dominant_path(hits), Path("a.py"))
        self.assertEqual(
            dr.dominant_path(hits, [Path("b.py")]), Path("b.py")
        )
        self.assertIsNone(dr.dominant_path([], None))
        self.assertIsNone(dr.dominant_path(hits, [Path("missing.py")]))


class TestReadDocument(unittest.TestCase):
    """Verify target priority, token budgets, and evidence ordering."""

    def setUp(self) -> None:
        """Create two files and a recognized function within one file.

        """
        self.a = chunk("a", "aaaabbbb", path="a.py", start=1,
                       symbol="run")
        self.b = chunk("b", "ccccdddd", path="a.py", start=5,
                       symbol="helper")
        self.c = chunk("c", "eeefff", path="b.py", start=1)
        self.chunks = [self.a, self.b, self.c]
        self.graph = CodeGraph(
            entities=(
                CodeEntity("a.run", "python_function", Path("a.py")),
                CodeEntity("a.helper", "python_function", Path("a.py")),
            ),
            relations=(),
        )

    def test_no_chunks_or_ranking(self) -> None:
        """No evidence gives no selected document.

        """
        self.assertIsNone(dr.read_document("question", [], self.graph, [],
                                           max_tokens=100))
        self.assertIsNone(dr.read_document("question", self.chunks,
                                           self.graph, [], max_tokens=100))

    def test_named_function_wins_over_dominant_file(self) -> None:
        """A named function receives priority over unrelated ranked files.

        """
        selection = dr.read_document(
            "Explain helper", self.chunks, self.graph,
            [ranked(self.c, 1.0)], max_tokens=100,
        )
        self.assertEqual(selection.functions, ("a.helper",))
        self.assertEqual(selection.path, Path("a.py"))
        self.assertEqual([c.identifier for c in selection.chunks], ["b"])
        self.assertEqual(selection.reason, dr.DOCUMENT_REASON_NAMED_FUNCTION)
        self.assertTrue(selection.complete)
        with self.assertRaises(FrozenInstanceError):
            selection.complete = False


    def test_named_function_without_matching_chunk_falls_back(self) -> None:
        """If a named graph function lacks chunks, choose a file instead.

        """
        missing = CodeGraph(
            (CodeEntity("lost", "python_function", Path("none.py")),),
            (),
        )
        selected = dr.read_document(
            "Explain lost", self.chunks, missing,
            [ranked(self.c, 1.0)], max_tokens=100,
        )
        self.assertEqual(selected.path, Path("b.py"))
        self.assertEqual(selected.reason, dr.DOCUMENT_REASON_SEARCH)


    def test_named_file_wins_over_search(self) -> None:
        """An explicit filename narrows the document selection.

        """
        selection = dr.read_document(
            "Explain a.py", self.chunks, self.graph,
            [ranked(self.c, 1.0)], max_tokens=100,
        )
        self.assertEqual(selection.path, Path("a.py"))
        self.assertEqual(selection.reason, dr.DOCUMENT_REASON_NAMED_FILE)
        self.assertEqual(selection.total_chunks, 2)
        self.assertEqual([c.identifier for c in selection.chunks], ["a", "b"])

    def test_dominant_search_result_selects_file(self) -> None:
        """Choose the highest-scoring file when none is explicitly named.

        """
        selection = dr.read_document(
            "Explain the model", self.chunks, self.graph,
            [ranked(self.c, 0.8), ranked(self.a, 0.1)],
            max_tokens=100,
        )
        self.assertEqual(selection.path, Path("b.py"))
        self.assertEqual(selection.reason, dr.DOCUMENT_REASON_SEARCH)

    def test_explicit_path_override_when_ranked_has_other_file(self) -> None:
        """Caller-selected path is respected independently of rankings.

        """
        selection = dr.read_document(
            "question", self.chunks, self.graph,
            [ranked(self.c, 1.0)], max_tokens=100,
            path=Path("a.py"),
        )
        self.assertEqual(selection.path, Path("a.py"))
        self.assertEqual(selection.reason, dr.DOCUMENT_REASON_NAMED_FILE)

    def test_explicit_path_without_ranked_results(self) -> None:
        """An explicitly selected file needs no search hit to be read.

        """
        selection = dr.read_document(
            "question", self.chunks, self.graph, [],
            max_tokens=100, path=Path("a.py"),
        )
        self.assertEqual([c.identifier for c in selection.chunks], ["a", "b"])

    def test_budget_keeps_relevance_and_source_order(self) -> None:
        """Select relevant chunks first but return them in source order.

        """
        chunks = [
            chunk("a", "a" * 8, path="a.py", start=1),
            chunk("b", "b" * 8, path="a.py", start=2),
            chunk("c", "c" * 8, path="a.py", start=3),
        ]
        selection = dr.read_document(
            "Inspect a.py", chunks, CodeGraph((), ()),
            [ranked(chunks[2], 0.8), ranked(chunks[0], 0.3)],
            max_tokens=4,
        )
        self.assertEqual(
            [c.identifier for c in selection.chunks], ["a", "c"]
        )
        self.assertEqual(selection.estimated_tokens, 4)
        self.assertEqual(selection.total_chunks, 3)
        self.assertFalse(selection.complete)

    def test_no_chunk_fits_budget(self) -> None:
        """Return an incomplete empty selection for an undersized budget.

        """
        selection = dr.read_document(
            "a.py", self.chunks, self.graph, [], max_tokens=0
        )
        self.assertEqual(selection.chunks, ())
        self.assertFalse(selection.complete)
        self.assertEqual(selection.estimated_tokens, 0)

    def test_top_limits_dominant_file_evidence(self) -> None:
        """Only the leading ranked records influence unnamed file choice.

        """
        selection = dr.read_document(
            "question", self.chunks, self.graph,
            [ranked(self.a, 0.1), ranked(self.c, 9.0)],
            max_tokens=100, top=1,
        )
        self.assertEqual(selection.path, Path("a.py"))

    def test_target_selection_uses_identifier_deduplication(self) -> None:
        """Identical duplicate records count as one source chunk.

        """
        target = [self.a, self.a]
        selection = dr._fit(
            target, [], 100, path=Path("a.py"), functions=(),
            reason=dr.DOCUMENT_REASON_NAMED_FILE,
        )
        self.assertEqual(selection.estimated_tokens,
                         dr.estimate_tokens(self.a.text))
        self.assertEqual(selection.total_chunks, 1)
        self.assertEqual(selection.chunks, (self.a,))
        self.assertTrue(selection.complete)

    def test_named_functions_remain_in_one_file(self) -> None:
        """A selection cannot combine functions from different files.

        """
        chunks = [
            chunk("one", "hello", path="a.py", symbol="foo"),
            chunk("two", "hello", path="b.py", symbol="bar"),
        ]
        graph = CodeGraph(
            (
                CodeEntity("a.foo", "python_function", Path("a.py")),
                CodeEntity("b.bar", "python_function", Path("b.py")),
            ),
            (),
        )
        selected = dr.read_document(
            "Explain foo and bar", chunks, graph, [], max_tokens=100
        )
        self.assertEqual(selected.path, Path("a.py"))
        self.assertEqual(selected.functions, ("a.foo",))
        self.assertEqual([value.identifier for value in selected.chunks],
                         ["one"])
        self.assertTrue(all(value.path == selected.path
                            for value in selected.chunks))

    def test_document_reasons_are_canonical(self) -> None:
        """Keep the public selection reasons stable across the package.

        """
        reasons = (
            dr.DOCUMENT_REASON_NAMED_FUNCTION, dr.DOCUMENT_REASON_NAMED_FILE,
            dr.DOCUMENT_REASON_SEARCH,
        )
        self.assertEqual(reasons, ("named_function", "named_file", "search"))
        self.assertEqual(reasons, get_args(dr.DocumentReason))


class TestDocumentProvenance(unittest.TestCase):
    """Enforce source identity and reproducibility of document evidence."""

    def setUp(self) -> None:
        """Build two function-bearing files and one unrelated source.

        """
        self.foo = chunk(
            "foo", "a" * 8, path="a.py", start=2, symbol="foo"
        )
        self.half = chunk(
            "half", "b" * 8, path="a.py", start=12, symbol="half"
        )
        self.bar = chunk(
            "bar", "c" * 8, path="b.py", start=4, symbol="bar"
        )
        self.baz = chunk(
            "baz", "d" * 8, path="b.py", start=8, symbol="baz"
        )
        self.extra = chunk("extra", "e" * 8, path="c.py")
        self.chunks = [
            self.half, self.bar, self.foo, self.extra, self.baz
        ]
        self.graph = CodeGraph(
            (
                CodeEntity("a.foo", "python_function", Path("a.py")),
                CodeEntity("a.half", "python_function", Path("a.py")),
                CodeEntity("b.bar", "python_function", Path("b.py")),
                CodeEntity("b.baz", "python_function", Path("b.py")),
                CodeEntity("b.missing", "python_function", Path("b.py")),
            ),
            (),
        )

    def test_ranked_function_path_wins_over_lexical_fallback(self) -> None:
        """Choose one named-function file using restricted rank scores.

        """
        selection = dr.read_document(
            "Explain foo and bar", self.chunks, self.graph,
            [ranked(self.bar, 2.0), ranked(self.foo, 0.2)],
            max_tokens=100,
        )
        self.assertEqual(selection.path, Path("b.py"))
        self.assertEqual(selection.functions, ("b.bar",))
        self.assertEqual(selection.chunks, (self.bar,))
        self.assertEqual(selection.total_chunks, 1)
        self.assertEqual(selection.reason,
                         dr.DOCUMENT_REASON_NAMED_FUNCTION)

    def test_unrelated_ranked_files_do_not_choose_function_path(self) -> None:
        """An unrelated search hit cannot override function candidates.

        """
        selection = dr.read_document(
            "Explain foo and bar", self.chunks, self.graph,
            [ranked(self.extra, 100.0)], max_tokens=100,
        )
        self.assertEqual(selection.path, Path("a.py"))
        self.assertEqual(selection.functions, ("a.foo",))
        self.assertEqual(selection.chunks, (self.foo,))

    def test_named_functions_same_file_keep_source_order(self) -> None:
        """Sort selected function chunks by source line, not name.

        """
        selection = dr.read_document(
            "Explain half and foo", self.chunks, self.graph, [],
            max_tokens=100,
        )
        self.assertEqual(selection.path, Path("a.py"))
        self.assertEqual(selection.functions, ("a.foo", "a.half"))
        self.assertEqual(selection.chunks, (self.foo, self.half))
        self.assertEqual(selection.total_chunks, 2)
        self.assertTrue(selection.complete)

    def test_missing_function_chunks_are_not_reported_as_read(self) -> None:
        """Only functions with actual chunks appear in the selection.

        """
        selection = dr.read_document(
            "Explain bar and missing", self.chunks, self.graph, [],
            max_tokens=100,
        )
        self.assertEqual(selection.path, Path("b.py"))
        self.assertEqual(selection.functions, ("b.bar",))
        self.assertEqual(selection.chunks, (self.bar,))

    def test_rank_top_limits_function_path_choice(self) -> None:
        """Respect the configured ranking slice for function selection.

        """
        selection = dr.read_document(
            "Explain foo and bar", self.chunks, self.graph,
            [ranked(self.foo, 0.1), ranked(self.bar, 10.0)],
            max_tokens=100, top=1,
        )
        self.assertEqual(selection.path, Path("a.py"))
        self.assertEqual(selection.functions, ("a.foo",))

    def test_explicit_path_overrides_named_function_and_ranked(self) -> None:
        """A caller-selected file wins over text and ranking signals.

        """
        selection = dr.read_document(
            "Explain foo in a.py", self.chunks, self.graph,
            [ranked(self.foo, 50.0)], max_tokens=100,
            path=Path("b.py"),
        )
        self.assertEqual(selection.path, Path("b.py"))
        self.assertEqual(selection.functions, ())
        self.assertEqual(selection.chunks, (self.bar, self.baz))
        self.assertEqual(selection.reason,
                         dr.DOCUMENT_REASON_NAMED_FILE)

    def test_explicit_missing_file_returns_none(self) -> None:
        """Unknown caller-supplied paths must not fabricate evidence.

        """
        selection = dr.read_document(
            "Explain foo", self.chunks, self.graph,
            [ranked(self.foo, 50.0)], max_tokens=100,
            path=Path("missing.py"),
        )
        self.assertIsNone(selection)

    def test_explicit_path_returns_source_order_despite_index_order(
        self,
    ) -> None:
        """Restore source order for unsorted caller-provided chunks.

        """
        selection = dr.read_document(
            "question", self.chunks, self.graph, [],
            max_tokens=100, path=Path("a.py"),
        )
        self.assertEqual(selection.chunks, (self.foo, self.half))
        self.assertEqual(selection.total_chunks, 2)

    def test_function_selection_preserves_budget_and_single_source(
        self,
    ) -> None:
        """A truncated function selection is restricted to one file.

        """
        selection = dr.read_document(
            "Explain foo and half and bar", self.chunks, self.graph,
            [ranked(self.foo, 5.0), ranked(self.half, 4.0),
             ranked(self.bar, 1.0)], max_tokens=2,
        )
        self.assertEqual(selection.path, Path("a.py"))
        self.assertEqual(selection.total_chunks, 2)
        self.assertEqual(selection.estimated_tokens, 2)
        self.assertEqual(selection.chunks, (self.foo,))
        self.assertFalse(selection.complete)

    def test_repeated_identical_chunks_are_counted_once(self) -> None:
        """Duplicate raw records must not inflate the evidence budget.

        """
        selection = dr.read_document(
            "question", [self.foo, self.foo], self.graph, [],
            max_tokens=2, path=Path("a.py"),
        )
        self.assertEqual(selection.chunks, (self.foo,))
        self.assertEqual(selection.total_chunks, 1)
        self.assertEqual(selection.estimated_tokens, 2)
        self.assertTrue(selection.complete)

    def test_conflicting_duplicate_identifiers_are_rejected(self) -> None:
        """Do not silently lose conflicting evidence sharing one ID.

        """
        conflict = chunk(
            self.foo.identifier, "different", path="a.py", start=9
        )
        with self.assertRaisesRegex(ValueError, "Conflicting chunks"):
            dr.read_document(
                "question", [self.foo, conflict], self.graph, [],
                max_tokens=100, path=Path("a.py"),
            )

    def test_internal_fit_rejects_mixed_source_paths(self) -> None:
        """Enforce single-source provenance at the fitting boundary.

        """
        with self.assertRaisesRegex(ValueError, "one file"):
            dr._fit(
                [self.foo, self.bar], [], 100,
                path=Path("a.py"), functions=(),
                reason=dr.DOCUMENT_REASON_NAMED_FILE,
            )

    def test_source_order_preserves_input_for_same_line_spans(self) -> None:
        """Keep tie order for chunks split from a single long line.

        """
        split_one = chunk("z", "part one", path="a.py", start=2)
        split_two = chunk("a", "part two", path="a.py", start=2)
        selection = dr.read_document(
            "question", [split_one, split_two], self.graph, [],
            max_tokens=100, path=Path("a.py"),
        )
        self.assertEqual(selection.chunks, (split_one, split_two))


if __name__ == "__main__":
    unittest.main()
