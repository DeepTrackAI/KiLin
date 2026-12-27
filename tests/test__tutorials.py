"""Check the form of the tutorial notebooks: series, cells and links.

These tests read the notebooks as data. The files ``test__tutorials__*.py``,
``test__trace_tutorial.py`` and ``test__llm_plugin_tutorials.py`` run their
code cells.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import unittest

from tests._tutorial_support import ROOT, TUTORIALS, notebook_cells


LINK_PATTERN = re.compile(r"\]\(([^)]+)\)")
FENCE_PATTERN = re.compile(r"(?ms)^ {0,3}```.*?^ {0,3}```\s*$")


def notebooks() -> list[Path]:
    """Return the current numbered tutorial notebooks in order.

    Returns
    -------
    list[pathlib.Path]
        Tutorial notebooks ordered by their numeric prefixes.

    """

    return sorted(
        TUTORIALS.glob("[0-9]*_*.ipynb"),
        key=lambda path: int(path.name.split("_", 1)[0]),
    )


def markdown(path: Path) -> str:
    """Return the text of a Markdown file, or of a notebook's text cells.

    Parameters
    ----------
    path: pathlib.Path
        Markdown file or notebook.

    Returns
    -------
    str
        Its text without code blocks.

    """

    text = path.read_text(encoding="utf-8")
    if path.suffix == ".ipynb":
        text = "\n\n".join(
            "".join(cell["source"])
            for cell in json.loads(text)["cells"]
            if cell["cell_type"] == "markdown"
        )
    return FENCE_PATTERN.sub("", text)


def anchors(text: str) -> set[str]:
    """Return the names under which GitHub finds the headings of a text.

    Parameters
    ----------
    text: str
        Markdown without code blocks.

    Returns
    -------
    set[str]
        Names of the headings; the second one with the same words ends in
        ``-1``.

    """

    found: set[str] = set()
    for title in re.findall(r"(?m)^#{1,6} +(.+?) *$", text):
        title = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", title).lower()
        name = re.sub(r"\s", "-", re.sub(r"[^\w\s-]", "", title))
        number = sum(
            re.fullmatch(rf"{re.escape(name)}(-\d+)?", other) is not None
            for other in found
        )
        found.add(f"{name}-{number}" if number else name)
    return found


class TestTutorials(unittest.TestCase):
    """Detect broken notebook structure and stale source references."""

    def test_numbered_series_and_guide(self) -> None:
        items = notebooks()
        self.assertEqual(
            [int(item.name.split("_", 1)[0]) for item in items],
            list(range(10, 240, 10)),
        )
        self.assertTrue((TUTORIALS / "README.md").is_file())
        for file in items:
            with self.subTest(file=file.name):
                document = json.loads(file.read_text(encoding="utf-8"))
                introduction = "".join(document["cells"][0]["source"])
                self.assertIn("[tutorial guide](./README.md)", introduction)

    def test_numbered_notebook_cell_ids_are_unique(self) -> None:
        """Require valid, unique IDs in all numbered notebook cells."""

        for file in notebooks():
            document = json.loads(file.read_text(encoding="utf-8"))
            identifiers = []
            for index, cell in enumerate(document["cells"]):
                with self.subTest(file=file.name, cell=index):
                    identifier = cell.get("id")
                    self.assertIsInstance(identifier, str)
                    self.assertRegex(identifier, r"^[A-Za-z0-9_-]{1,64}$")
                    identifiers.append(identifier)
            self.assertEqual(len(identifiers), len(set(identifiers)))

    def test_guide_and_notebook_navigation_match_series(self) -> None:
        """Keep tutorial titles, index links, and navigation synchronized."""

        items = notebooks()
        guide = (TUTORIALS / "README.md").read_text(
            encoding="utf-8"
        )
        for index, path in enumerate(items):
            with self.subTest(file=path.name):
                number = int(path.name.split("_", 1)[0])
                notebook = json.loads(path.read_text(encoding="utf-8"))
                first = "".join(notebook["cells"][0]["source"])
                last = "".join(notebook["cells"][-1]["source"])
                self.assertTrue(first.startswith(f"# Tutorial {number} "))
                self.assertIn(f"./{path.name}", guide)
                self.assertRegex(
                    guide,
                    rf"\[{number} · [^\]]+\]\(\./{re.escape(path.name)}\)",
                )
                if index:
                    self.assertIn(f"./{items[index - 1].name}", last)
                    previous = int(items[index - 1].name.split("_", 1)[0])
                    self.assertIn(f"**Previous:** [Tutorial {previous} ", last)
                else:
                    self.assertNotIn("**Previous:**", last)
                if index < len(items) - 1:
                    self.assertIn(f"./{items[index + 1].name}", last)
                    following = int(items[index + 1].name.split("_", 1)[0])
                    self.assertIn(f"**Next:** [Tutorial {following} ", last)
                else:
                    self.assertNotIn("**Next:**", last)

    def test_code_cells_compile_and_outputs_are_empty(self) -> None:
        for file in notebooks():
            document = json.loads(file.read_text(encoding="utf-8"))
            for index, cell in enumerate(document["cells"]):
                with self.subTest(file=file.name, cell=index):
                    if cell["cell_type"] != "code":
                        continue
                    code = "".join(cell["source"])
                    compile(code, f"{file.name}:cell{index}", "exec")
                    self.assertIsNone(cell.get("execution_count"))
                    self.assertFalse(cell.get("outputs"))

    def test_local_links_lead_to_a_file_and_a_heading(self) -> None:
        for file in [*notebooks(), TUTORIALS / "README.md"]:
            text = markdown(file)
            for link in LINK_PATTERN.findall(text):
                if link.startswith(("http:", "https:", "../sandbox/")):
                    continue
                path, _, heading = link.partition("#")
                target = file.parent / path if path else file
                with self.subTest(file=file.name, link=link):
                    self.assertTrue(target.exists())
                    if heading:
                        self.assertIn(heading, anchors(markdown(target)))

    def test_the_check_of_all_tutorials_knows_their_switches(self) -> None:
        check = json.loads(
            (ROOT / "assets/check_tutorials.ipynb").read_text(encoding="utf-8")
        )
        source, = (
            "".join(cell["source"]) for cell in check["cells"]
            if cell["id"] == "optional-parts"
        )
        table = ast.literal_eval(source.split("\nOPTIONAL_PARTS = ")[1])
        self.assertEqual(table, {
            number: switches
            for number in (
                int(path.name.split("_", 1)[0]) for path in notebooks()
            )
            if (switches := re.findall(
                r"(?m)^((?:RUN|START)_\w+) = False$",
                "\n".join(notebook_cells(number).values()),
            ))
        })


if __name__ == "__main__":
    unittest.main()
