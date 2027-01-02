"""Test which files belong to a search, before any passage is read.

A question on papers searches documents of their own; a question on files
searches every file. Files that are linked to a named document are read with
it only when the tool permits the kind of link. A question that names a
document and needs others too searches them all, the named one first.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
import unittest
from unittest.mock import Mock

from kilin._document_resolution import DocumentResolution
from kilin.retrievals.strategies.retrieval_hybrid import HybridResult
from kilin.source_views import SourcePolicy
from kilin.tools import EarlierTurn, ToolRequest, require_source_services
from kilin.tools._shared.search_sources import (
    discover_documents,
    linked_parents,
    record_resolution,
    resolve_tool_documents,
    resolved_search_sources,
    search_policies,
    searched_files,
    unindexed_sources,
)
from tests.kilin.tools._shared._support import (
    bind_sources,
    chunk,
    tool_context,
)

RELATED = ("supplement_to",)


class TestSearchSources(unittest.TestCase):

    def setUp(self) -> None:
        """Prepare two papers, a supplement, a reference file and a scan."""

        names = ("a.md", "b.md", "extra.md", "refs.bib")
        self.context = tool_context(
            chunks=[chunk(name, f"Text of {name}", path=name)
                    for name in names],
            card=lambda path: {"title": "A"} if path.name == "a.md" else None,
            ask_router=Mock(return_value="ALL"),
            record_source_resolution=Mock(), progress=Mock(),
        )
        bind_sources(
            self.context,
            selected=[Path(name) for name in (*names, "scan.pdf")],
            links=(("extra.md", "a.md", "supplement_to"),),
            roles={"extra.md": "supplementary", "refs.bib": "bibliography"},
        )

    def _read(self, question, **options):
        """Return the names of the files that a question searches.

        Parameters
        ----------
        question: str
            The question.
        **options
            Options of ``resolved_search_sources``.

        Returns
        -------
        list[str]
            Files with passages, in index order.

        """

        services, decision = resolved_search_sources(
            ToolRequest(question, question), self.context, **options
        )
        self.context.record_source_resolution.assert_called_with(decision)
        return [item.path.name for item in services.chunks]

    def test_papers_or_files(self) -> None:
        self.assertEqual(self._read("List papers about mice"),
                         ["a.md", "b.md"])
        self.assertEqual(self._read("List files about mice"),
                         ["a.md", "b.md", "extra.md", "refs.bib"])

    def test_linked_files_of_named_documents(self) -> None:
        for question, related, files in (
            ("What does a.md say?", (), ["a.md"]),
            ("What does a.md say?", RELATED, ["a.md", "extra.md"]),
            ("What does b.md say?", RELATED, ["b.md"]),
            ("What does extra.md say?", RELATED, ["extra.md"]),
            ("What does refs.bib say?", RELATED, ["refs.bib"]),
            ("List papers about mice", RELATED,
             ["a.md", "b.md", "extra.md"]),
        ):
            with self.subTest(question=question, related=related):
                self.assertEqual(self._read(question, related=related),
                                 files)

    def test_question_that_needs_others_too(self) -> None:
        for question, files in (
            ("Which papers have more mice than b.md?", ["b.md", "a.md"]),
            ("What does b.md say, and what did the original experiment show?",
             ["b.md", "a.md", "extra.md", "refs.bib"]),
            ("Do extra.md and b.md agree with our results?",
             ["b.md", "extra.md", "a.md", "refs.bib"]),
            ("Which papers are cited in b.md?", ["b.md"]),
        ):
            with self.subTest(question=question):
                self.assertEqual(self._read(question), files)
        # A tool that sets its own policy reads the named document alone.
        self.assertEqual(
            self._read("Which papers have more mice than b.md?",
                       policy=SourcePolicy(purpose="lookup")), ["b.md"])

    def test_documents_named_by_their_kind(self) -> None:
        question = "Does the letter agree with a.md?"
        discover = self.context.source_discovery
        self.context.source_discovery = lambda policy: (
            *discover(policy)[:2], {
                Path("a.md"): {"title": "A"},
                Path("b.md"): {"no_paper": "It is a letter, not a paper."}})
        self.assertEqual(self._read(question), ["a.md", "b.md"])
        # A tool that sets its own policy reads the named document alone.
        self.assertEqual(
            self._read(question, policy=SourcePolicy(purpose="lookup")),
            ["a.md"])

    def test_ranking_has_named_documents_and_others_in_turns(self) -> None:
        names = ("c1", "a1", "a2", "b1", "a3", "a4", "b2", "c2")
        passages = {
            name: chunk(name, name, path=f"{name[0]}.md") for name in names}
        self.context.chunks = sorted(
            passages.values(), key=lambda item: item.identifier)
        self.context.rank = lambda text: [
            HybridResult(1 / place, passages[name], ("semantic",))
            for place, name in enumerate(names, start=1)]
        bind_sources(self.context)
        for question, order in (
            ("Which files have more mice than a.md?",
             "a1 c1 a2 b1 a3 b2 a4 c2"),
            # The best passage of each named document stands at the top.
            ("Which files have more mice than a.md and b.md?",
             "a1 b1 c1 a2 c2 a3 a4 b2"),
            ("How many mice are in a.md?", "a1 a2 a3 a4"),
            ("How many mice are there?", " ".join(names)),
        ):
            with self.subTest(question=question):
                services, _ = resolved_search_sources(
                    ToolRequest(question, question), self.context)
                self.assertEqual(
                    [item.chunk.identifier
                     for item in services.rank("mice")], order.split())

    def test_files_of_a_search_in_its_plan(self) -> None:
        for question, text in (
            ("How many mice are there?", "All 4 indexed files"),
            ("Do extra.md and b.md agree with our results?",
             "All 4 indexed files, extra.md, b.md first"),
        ):
            with self.subTest(question=question):
                services, decision = resolved_search_sources(
                    ToolRequest(question, question), self.context)
                self.assertEqual(
                    searched_files(len(services.chunks), decision), text)

    def test_files_that_the_last_answer_cites_come_first(self) -> None:
        """Begin "Do they agree?" with them, and read the others too."""

        names = ("a.md", "b.md", "c.md")
        context = tool_context(
            chunks=[chunk(name, f"Text of {name}", path=name)
                    for name in names])
        bind_sources(context)
        earlier = EarlierTurn(
            1, "How many mice are there?", paths=tuple(map(Path, names)),
            citations=(1, 2, 3), answer="Ten [2] or twelve [3].",
            source_resolution=DocumentResolution("project").record())
        for question, order, text in (
            ("Do they agree?", ["b.md", "c.md", "a.md"],
             "All 3 indexed files, b.md, c.md first"),
            ("How many rats are there?", ["a.md", "b.md", "c.md"],
             "All 3 indexed files"),
        ):
            with self.subTest(question=question):
                services, decision = resolved_search_sources(
                    ToolRequest(question, question, earlier=(earlier,)),
                    context)
                self.assertEqual(
                    [item.path.name for item in services.chunks], order)
                self.assertEqual(searched_files(3, decision), text)

    def test_document_of_the_last_answer_is_tried_alone(self) -> None:
        """Only for a tool that answers a question, and only if it does."""

        request = ToolRequest(
            "Who paid for it?", "Who paid for it? How many mice are there?",
            earlier=(EarlierTurn(
                1, "How many mice are there?", paths=(Path("a.md"),),
                source_resolution=DocumentResolution("project").record()),))
        everything = ["a.md", "b.md", "extra.md", "refs.bib"]
        self.context.rank = lambda text: [
            HybridResult(1.0, item, ("semantic",))
            for item in self.context.chunks]
        for answers, reply, files, mode in (
            (True, "Yes.", ["a.md", "extra.md"], "restricted"),
            (True, "no", everything, "preferred"),
            (True, "perhaps", everything, "preferred"),
            (False, "yes", everything, "preferred"),
        ):
            with self.subTest(answers=answers, reply=reply):
                self.context.ask_judge = ask = Mock(return_value=reply)
                self.context.record_source_resolution.reset_mock()
                services, decision = resolved_search_sources(
                    request, self.context, related=RELATED, answers=answers)
                self.assertEqual(
                    [item.path.name for item in services.chunks], files)
                self.assertEqual(decision.scope().mode, mode)
                (recorded,), _ = (
                    self.context.record_source_resolution.call_args)
                self.assertEqual(recorded.status, "preferred")
                self.assertIs(recorded.enough, {
                    "Yes.": True, "no": False}.get(reply) if answers
                    else None)
                self.assertEqual(ask.call_count, int(answers))
                if answers:
                    _, prompt, _ = ask.call_args.args
                    self.assertIn("Text of a.md", prompt)
                    self.assertIn("Text of extra.md", prompt)
                    self.assertNotIn("Text of b.md", prompt)
                    self.assertIn("Question: Who paid for it?\n", prompt)
                    self.context.progress.assert_called_with(
                        "Looking in a.md first")

    def test_question_names_another_study_by_its_subject(self) -> None:
        self.context = tool_context(
            chunks=[chunk("a", "Mice in summer", path="a.md"),
                    chunk("b", "Mice in winter", path="b.md")],
            ask_router=Mock(return_value="ALL"), ask_judge=Mock(),
            record_source_resolution=Mock(), progress=Mock(), card=None,
        )
        bind_sources(self.context)
        question = "What are the limits of the study on winter?"
        services, decision = resolved_search_sources(
            ToolRequest(question, question, earlier=(EarlierTurn(
                1, "How many mice are there?", paths=(Path("a.md"),),
                source_resolution=DocumentResolution("project").record()),)),
            self.context, answers=True)
        self.assertEqual(decision.status, "project")
        self.assertEqual(len(services.chunks), 2)
        self.context.ask_judge.assert_not_called()

    def test_user_wants_another_answer(self) -> None:
        """The document alone has not given the right one."""

        self.context.ask_judge = Mock(return_value="yes")
        question = "Who paid for it?"
        services, _ = resolved_search_sources(
            ToolRequest(question, question, earlier=(EarlierTurn(
                1, "How many mice are there?", paths=(Path("a.md"),),
                source_resolution=DocumentResolution("project").record()),),
                another_way=True), self.context, answers=True)
        self.assertEqual(len(services.chunks), 4)
        self.context.ask_judge.assert_not_called()

    def test_larger_model_is_asked_if_the_host_has_it(self) -> None:
        question = "Who paid for it?"
        request = ToolRequest(question, question, earlier=(EarlierTurn(
            1, "How many mice are there?", paths=(Path("a.md"),),
            source_resolution=DocumentResolution("project").record()),))
        self.context.rank = lambda text: [
            HybridResult(1.0, item, ("semantic",))
            for item in self.context.chunks]
        models = ("ask_judge", "ask_check", "ask_router")
        for number, name in enumerate(models):
            with self.subTest(asked=name):
                for other in models[:number]:
                    setattr(self.context, other, None)
                for other in models[number:]:
                    setattr(self.context, other, Mock(return_value="no"))
                resolved_search_sources(request, self.context, answers=True)
                getattr(self.context, name).assert_called_once()
                for other in models[number + 1:]:
                    getattr(self.context, other).assert_not_called()

    def test_nothing_is_asked_about_a_named_document(self) -> None:
        self.context.ask_judge = Mock()
        for question in ("What does b.md say?", "How many mice are there?",
                         "Which papers have more mice than b.md?"):
            with self.subTest(question=question):
                self._read(question, answers=True)
        self.context.ask_judge.assert_not_called()

    def test_policy_of_the_tool(self) -> None:
        policy = SourcePolicy(purpose="lookup")
        self.assertEqual(self._read("List papers about mice", policy=policy),
                         ["a.md", "b.md", "extra.md", "refs.bib"])

    def test_policies(self) -> None:
        documents, lookup = search_policies(RELATED)
        self.assertEqual((documents.purpose, documents.related_evidence),
                         ("document", RELATED))
        self.assertEqual((lookup.purpose, lookup.related_lookup),
                         ("lookup", RELATED))

    def test_files_that_are_linked_or_not_indexed(self) -> None:
        services = require_source_services(
            self.context, search_policies(RELATED)[0]
        )
        self.assertEqual(linked_parents(services),
                         {Path("extra.md"): (Path("a.md"),)})
        self.assertEqual(unindexed_sources(services), (Path("scan.pdf"),))
        services = require_source_services(self.context)
        self.assertEqual(linked_parents(services), {})

    def test_host_without_discovery(self) -> None:
        view, known, _ = discover_documents(self.context, SourcePolicy())
        self.context.source_discovery = None
        other, names, cards = discover_documents(
            self.context, SourcePolicy()
        )
        self.assertEqual((other.targets, names), (view.targets, known))
        self.assertEqual(cards, {Path("a.md"): {"title": "A"}})
        self.context.card = None
        self.assertEqual(
            discover_documents(self.context, SourcePolicy())[2], {}
        )

    def test_decision_without_a_record(self) -> None:
        decision = resolve_tool_documents(
            ToolRequest("What does b.md say?", "What does b.md say?"),
            self.context, SourcePolicy(),
        )
        self.assertEqual((decision.status, decision.paths),
                         ("restricted", (Path("b.md"),)))
        self.context.record_source_resolution = None
        record_resolution(self.context, decision)


if __name__ == "__main__":
    unittest.main()
