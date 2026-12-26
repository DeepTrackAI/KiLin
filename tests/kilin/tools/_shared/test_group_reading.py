"""Test how a document is read together with the files that belong to it.

A reading keeps the passages of each file together, and says afterwards how
much of every file was read.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from kilin.source_views import SourcePolicy
from kilin.tools import ToolRequest
from kilin.tools._shared.group_reading import (
    GroupReading,
    bind_group,
    choose_group,
    reading_policy,
    role_fields,
)
from tests.kilin.tools._shared._support import (
    bind_sources,
    chunk,
    tool_context,
)

RELATED = ("supplement_to",)


def _context(**values):
    """Return a project with a paper, its supplement and a reference file.

    Parameters
    ----------
    **values
        Other fields of the context.

    Returns
    -------
    types.SimpleNamespace
        A context with bound sources.

    """

    context = tool_context(
        chunks=[
            *(chunk(f"x{n}", "word " * 40, path="extra.md", line=n)
              for n in (1, 2)),
            *(chunk(f"p{n}", "word " * 40, path="paper.md", line=n)
              for n in (1, 2, 3)),
            chunk("b", "@article{a}", path="refs.bib"),
        ],
        ask_router=Mock(return_value="ALL"), rank=Mock(return_value=[]),
        retrieval_count=5, record_source_resolution=Mock(), **values,
    )
    bind_sources(
        context,
        selected=[Path(name) for name in (
            "paper.md", "extra.md", "refs.bib", "scan.pdf"
        )],
        links=(("extra.md", "paper.md", "supplement_to"),
               ("scan.pdf", "paper.md", "supplement_to")),
        roles={"extra.md": "supplementary", "scan.pdf": "supplementary",
               "refs.bib": "bibliography"},
    )
    return context


class TestReading(unittest.TestCase):
    """Read a paper with its supplements."""

    def setUp(self) -> None:
        self.reading = bind_group(
            _context(), reading_policy((), (), RELATED), Path("paper.md"),
            "named",
        )

    def test_paper_first(self) -> None:
        self.assertEqual([c.identifier for c in self.reading.chunks],
                         ["p1", "p2", "p3", "x1", "x2"])
        self.assertEqual([path.name for path in self.reading.members],
                         ["paper.md", "extra.md", "scan.pdf"])
        self.reading.validate()

    def test_parts_do_not_mix_files(self) -> None:
        self.assertEqual(self.reading.parts(10_000), [[0, 1, 2], [3, 4]])
        self.assertEqual(self.reading.parts(1), [[0], [1], [2], [3], [4]])
        self.assertEqual(self.reading.parts(10_000, [4, 2, 2]), [[2], [4]])

    def test_coverage(self) -> None:
        paper, extra, scan = self.reading.coverage([0, 1, 2, 3])
        self.assertEqual(
            (paper["anchor"], paper["read"], paper["passages"],
             paper["complete"]), (True, 3, 3, True),
        )
        self.assertEqual(
            (extra["anchor"], extra["read"], extra["passages"],
             extra["complete"]), (False, 1, 2, False),
        )
        self.assertEqual((scan["passages"], scan["complete"]), (0, False))
        notice = self.reading.notice([0, 1, 2, 3])
        for name in ("paper.md", "extra.md", "scan.pdf"):
            self.assertIn(name, notice)

    def test_one_file_that_was_read(self) -> None:
        paper = bind_group(
            _context(), SourcePolicy(), Path("paper.md"), "named"
        )
        self.assertEqual(paper.notice([0, 1, 2]), "")
        self.assertIn("paper.md", paper.notice([0]))
        self.assertEqual(paper.part_sources([[0, 1, 2]], [(1, ["a"])]), "")

    def test_files_of_the_notes(self) -> None:
        text = self.reading.part_sources(
            [[0, 1, 2], [3], [4]], [(1, ["a"]), (3, ["b"])]
        )
        self.assertEqual(text.splitlines()[-2:],
                         ["Part 1: paper.md", "Part 3: extra.md"])

    def test_saved_file_has_no_source_to_check(self) -> None:
        saved = GroupReading(Path("a.md"), (), (Path("a.md"),), (), "saved")
        saved.validate()
        self.assertFalse(saved.coverage(())[0]["complete"])


class TestChoice(unittest.TestCase):
    """Choose the document that a question names."""

    def _choose(self, question, policy=reading_policy((), (), RELATED),
                **options):
        """Choose for a question in the project of these tests.

        Parameters
        ----------
        question: str
            The question.
        policy: SourcePolicy, optional
            Policy of the tool. Defaults to papers with supplements.
        **options
            Options of ``choose_group``.

        Returns
        -------
        GroupReading | str
            The reading, or what to tell the user.

        """

        return choose_group(
            ToolRequest(question, question), _context(), policy,
            question="Which paper?", example="read a.md", **options,
        )

    def test_named_paper(self) -> None:
        reading = self._choose("Read paper.md")
        self.assertEqual(reading.anchor, Path("paper.md"))
        self.assertEqual(len(reading.members), 3)

    def test_named_supplement_is_read_alone(self) -> None:
        reading = self._choose("Read extra.md")
        self.assertEqual(reading.members, (Path("extra.md"),))
        self.assertEqual(reading.reason, "named physical file")

    def test_reference_file_is_no_paper(self) -> None:
        self.assertEqual(self._choose("Read refs.bib").anchor,
                         Path("refs.bib"))
        self.assertIsInstance(
            self._choose("Read refs.bib", paper_only=True), str
        )

    def test_role_that_the_tool_does_not_read(self) -> None:
        answer = self._choose(
            "Read extra.md", reading_policy(("document",), (), ())
        )
        self.assertIsInstance(answer, str)

    def test_file_that_is_not_there(self) -> None:
        self.assertIn("missing.md", self._choose("Read missing.md"))

    def test_only_paper_of_the_project(self) -> None:
        reading = self._choose("Read one of the papers")
        self.assertEqual(reading.anchor, Path("paper.md"))


class TestSettings(unittest.TestCase):
    """Check the settings that name roles and links."""

    def test_fields(self) -> None:
        defaults = SimpleNamespace(target_roles=("paper",),
                                   related_evidence=())
        names = ("target_roles", "related_evidence")
        self.assertEqual(role_fields({}, "test", defaults, *names),
                         vars(defaults))
        self.assertEqual(
            role_fields({"related_evidence": ["attached_to"]}, "test",
                        defaults, *names),
            {"target_roles": ("paper",),
             "related_evidence": ("attached_to",)},
        )
        with self.assertRaisesRegex(ValueError, "test.target_roles"):
            role_fields({"target_roles": "paper"}, "test", defaults, *names)

    def test_empty_roles_do_not_restrict(self) -> None:
        self.assertEqual(reading_policy((), (), ()), SourcePolicy())
        policy = reading_policy(("paper",), ("supplementary",), RELATED)
        self.assertEqual(
            (policy.target_roles, policy.evidence_roles,
             policy.related_evidence, policy.related_lookup),
            (("paper",), ("supplementary",), RELATED, ()),
        )


if __name__ == "__main__":
    unittest.main()
