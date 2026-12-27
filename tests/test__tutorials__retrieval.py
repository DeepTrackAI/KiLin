"""Run the tutorials on files, chunks and retrieval, and check what they show.

Every code cell runs in a small checkout, with vectors that count words in
place of the embedding model. The tests also check facts that the text of a
tutorial states about the code.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import inspect
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import kilin
from kilin.sources.extensions import _pdf_ocr

from tests._tutorial_support import TutorialRun, run_tutorial, tutorial_root


class TestRetrievalTutorials(unittest.TestCase):
    def _root(self, *sources: str) -> Path:
        """Make a small checkout that is deleted after the test."""

        directory = self.enterContext(TemporaryDirectory())
        return tutorial_root(directory, *sources)

    def _run(self, number: int, root: Path) -> TutorialRun:
        """Run a tutorial that must not print whole lists or vectors."""

        run = run_tutorial(number, root)
        self.assertLess(len(run.output), 20_000)
        return run

    def test_repository_files(self) -> None:
        root = self._root(
            ".github/workflows/docs.yml", ".gitignore",
            "docs/README.md", "kilin/repository.py", "setup/notebook.py",
        )
        for name, content in {
            "sandbox/project/notes.md": "A project of another tutorial.",
            ".venv/lib/module.py": "value = 1",
            "kilin/build/copy.py": "value = 1",
            "kilin/.env": "KEY=secret",
            "kilin/server.key": "secret",
            "kilin/model.safetensors": "weights",
            "kilin/empty.py": "",
            "kilin/large.py": "#" * (2**20 + 1),
        }.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")

        run = self._run(50, root)

        first, second = run.output.split("candidate files:")[1:]
        second = second.split("The largest selected files:")[0]
        for name in (".github/workflows/docs.yml", ".gitignore"):
            self.assertIn(name, first)
            self.assertNotIn(name, second)
        self.assertNotIn("sandbox/project", run.output)
        self.assertEqual(run.names["report"]["selected_files"], [
            "docs/README.md", "kilin/repository.py",
        ])
        skipped = {
            path: reason
            for reason, paths in run.names["skipped"].items()
            for path in paths
        }
        for name, reason in {
            ".venv": "environment, cache, or generated folder",
            "kilin/build": "environment, cache, or generated folder",
            "kilin/.env": "potentially secret or generated file",
            "kilin/server.key": "model weights or potentially secret file",
            "kilin/model.safetensors":
                "model weights or potentially secret file",
            "kilin/empty.py": "empty file",
            "kilin/large.py": "larger than the file-size limit",
            "sandbox": "excluded by your selection",
            "setup": "excluded by your selection",
        }.items():
            with self.subTest(name=name):
                self.assertEqual(skipped[name], reason)
        scan = inspect.signature(kilin.scan_repository)
        self.assertEqual(scan.parameters["max_entries"].default, 10_000)

    def test_source_structure(self) -> None:
        run = self._run(60, self._root(
            "kilin/repository.py",
            "tests/kilin/sources/extensions/fixtures/ocr_mixed.pdf",
        ))

        self.assertEqual(
            {unit.symbol for unit in run.names["function_units"]},
            {
                name for name, _ in inspect.getmembers(
                    kilin.repository, inspect.isfunction,
                )
                if getattr(kilin.repository, name).__module__
                == "kilin.repository"
            },
        )
        if _pdf_ocr._ocr_available():
            self.assertEqual(
                [page.method for page in run.names["pdf_file"].pdf_pages],
                ["native", "empty", "ocr", "ocr", "native"],
            )
            # The blank page has a record of its own, but no chunk.
            self.assertEqual(
                {
                    chunk.pdf_extraction.page
                    for chunk in run.names["pdf_chunks"]
                },
                {1, 3, 4, 5},
            )

    def test_embeddings(self) -> None:
        run = self._run(70, self._root("kilin/repository.py"))

        chunks = run.names["selected_chunks"]
        symbols = [chunk.symbol for chunk in chunks]
        self.assertIn("scan_repository", symbols)
        self.assertEqual(len(symbols), len(set(symbols)))
        for chunk in chunks:
            self.assertIn(f"def {chunk.symbol}(", chunk.text)
        ranking = run.names["ranked_chunks"]
        self.assertEqual(
            {chunk.symbol for _, chunk in ranking}, set(symbols),
        )
        scores = [score for score, _ in ranking]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_semantic_retrieval(self) -> None:
        run = self._run(80, self._root(
            "kilin/runtime.py", "kilin/chat.py",
            "kilin/retrievals/strategies/retrieval_semantic.py",
        ))

        found = {result.chunk.symbol for result in run.names["results"]}
        self.assertIn("choose_backend", found)
        self.assertEqual(run.names["loop_ids"], run.names["numpy_ids"])
        # The text says that a project compares with the default, the loop.
        search = inspect.signature(kilin.semantic_search)
        self.assertEqual(search.parameters["backend"].default, "loop")

    def test_lexical_retrieval(self) -> None:
        run = self._run(90, self._root("kilin/retrievals"))

        self.assertEqual(
            run.names["results"][0].chunk.symbol, "lexical_terms",
        )
        self.assertIn("build_lexical_index", {
            result.chunk.symbol
            for result in run.names["identifier_results"]
        })


if __name__ == "__main__":
    unittest.main()
