"""Verify the checks of source files with small traces, without models.

The rules here are those of invented experiments. A file that was not
permitted has to be found, and a restriction that the routing model missed
must not look like a verified one.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from kilin.chunking import chunk_source_units
from kilin.retrievals import (
    SemanticIndex, _scope, build_code_graph, build_lexical_index,
)
from kilin.sources import SourceFile, extract_source_units
from kilin.system_testing.source_contracts import (
    SourceRules, _check_group_coverage, _check_question,
    check_code_projection, check_replay_sources, check_source_operations,
)

CODE = Path(__file__).resolve().parents[2] / "fixtures" / "code_repo"
A = "nested/paper_a.md"
S = "nested/supplement_a.md"
B = "nested/paper_b.md"
L = "late_note.md"
RULES = SourceRules(
    questions=1,
    scopes={3: ("paper_a.md", "supplement_a.md"),
            4: ("paper_a.md", "supplement_a.md", "late_note.md")},
    bibliographies={2: ("control.tex", "control_refs.bib")},
    dependents=frozenset({"supplement_a.md"}),
)


def _event(kind, **details):
    """Create the relevant part of a trace event."""
    return SimpleNamespace(event_type=kind, details=details)


def _operation(kind, *events):
    """Offer events in their order, like a recorded command."""
    return SimpleNamespace(kind=kind, events=events, matching=lambda name: [
        event for event in events if event.event_type == name])


def _view(anchor, evidence, *, lookup=(), purpose="document",
          related_lookup=()):
    """Describe the files that a restricted tool was given."""
    return _event(
        "tool.source_view.resolved", scope_mode="restricted",
        scope_operands=[anchor], targets=[anchor],
        candidates=[anchor] if purpose == "document" else [],
        evidence=list(evidence), lookup=list(lookup),
        policy={"purpose": purpose, "related_lookup": list(related_lookup)},
        groups=[{"anchor": anchor, "evidence": list(evidence),
                 "lookup": list(lookup), "unavailable": []}])


def _turn(paths, tool="find_fact", **summary):
    """Describe a saved answer with its evidence."""
    return {"evidence": [{"path": path} for path in paths],
            "parameters": {"tool": {"name": tool, **summary}}}


class TestSourceRules(unittest.TestCase):

    def _check(self, number, op, turn, selected=(A, S, B, L)):
        return _check_question(RULES, number, op, turn, set(selected))

    def test_restricted_answer_must_not_use_another_paper(self):
        op = _operation("ask", _view(A, (A, S, L)))
        self.assertTrue(any("restriction verified" in note for note in
                            self._check(4, op, _turn((S, L)))))
        with self.assertRaisesRegex(RuntimeError, "unauthorized paths"):
            self._check(4, op, _turn((A, B)))

    def test_missing_restriction_is_something_to_review(self):
        notes = self._check(4, _operation("ask"), _turn((B,)))
        self.assertEqual(len(notes), 2)
        self.assertTrue(all(note.startswith("REVIEW:") for note in notes))
        self.assertIn(B, notes[1])

    def test_wrong_restriction_is_binding_as_well(self):
        op = _operation("ask", _view(B, (B,)))
        self.assertTrue(self._check(
            4, op, _turn((B,)))[0].startswith("REVIEW:"))
        with self.assertRaisesRegex(RuntimeError, "unauthorized paths"):
            self._check(4, op, _turn((A,)))

    def test_file_does_not_count_before_its_import(self):
        selected = _operation("create_project", _event(
            "gui.source_organization.observed", selected=[A, S]))
        question = _operation(
            "ask", _event("retrieval.semantic.ranked", results=[
                {"chunk": {"path": L}}]),
            _event("gui.question.saved", conversation_turn_uuid="q1"))
        later = _operation("add_sources", _event(
            "gui.source_organization.observed", selected=[A, S, L]))
        with self.assertRaisesRegex(RuntimeError, "late_note"):
            check_source_operations(
                RULES, [selected, question, later], {"q1": _turn((A,))})

    def test_number_of_questions(self):
        selected = _operation("create_project", _event(
            "gui.source_organization.observed", selected=[A]))
        question = _operation("ask", _event(
            "gui.question.saved", conversation_turn_uuid="q1"))
        turns, rules = {"q1": _turn((A,))}, SourceRules(questions=1)
        self.assertEqual(
            check_source_operations(rules, [selected, question], turns),
            ["Chronological physical source membership checked for "
             "1 questions."])
        with self.assertRaisesRegex(RuntimeError, "count 2, expected 1"):
            check_source_operations(
                rules, [selected, question, question], turns)
        with self.assertRaisesRegex(RuntimeError, "lacks chronological"):
            check_source_operations(rules, [question], turns)

    def test_same_name_in_another_folder_is_another_file(self):
        with self.assertRaisesRegex(RuntimeError, "unauthorized paths"):
            self._check(1, _operation("ask"), _turn(("other/paper_a.md",)),
                        {A})
        with self.assertRaisesRegex(RuntimeError, "one selected fixture"):
            self._check(3, _operation("ask"), _turn((A,)),
                        {A, S, "other/paper_a.md"})

    def test_bibliography_is_looked_up_and_not_cited(self):
        paper, bib, support = "control.tex", "control_refs.bib", "study.md"
        selected = {paper, bib, support, "other.bib"}

        def citing(name):
            return _view(paper, (), purpose="raw", lookup=(paper, name),
                         related_lookup=("bibliography_for",))

        op = _operation("ask", citing(bib), _view(support, (support,)))
        self.assertTrue(any(
            "bibliography lookup separated" in note for note in self._check(
                2, op, _turn((support,), "reference_check"), selected)))
        with self.assertRaisesRegex(RuntimeError, "bibliography cited"):
            self._check(2, op, _turn((bib,), "reference_check"), selected)
        with self.assertRaisesRegex(RuntimeError, "wrong linked"):
            self._check(2, _operation("ask", citing("other.bib")),
                        _turn((), "reference_check"), selected)
        self.assertEqual(
            self._check(2, op, _turn((support,), "find_fact"), selected),
            ["REVIEW: Q02: linked bibliography check not exercised."])

    def test_document_is_not_covered_by_its_supplement(self):
        group = {"anchor": A, "evidence_members": [A, S],
                 "lookup_members": [], "represented_members": [S],
                 "represented_evidence_members": [S],
                 "anchor_represented": False}
        data = {"grouped": True, "groups": [group], "represented_groups": 1,
                "represented_anchors": 0, "unselected_group_details": [],
                "complete": False, "physical_complete": False,
                "missing_anchors": [A]}
        _check_group_coverage(data, {A, S}, "test")
        group["anchor_represented"] = True
        with self.assertRaisesRegex(RuntimeError, "anchor representation"):
            _check_group_coverage(data, {A, S}, "test")

    def test_contradictions_in_the_files_of_a_tool(self):
        group = {"anchor": A, "evidence": [A, S], "lookup": []}
        for changes, reason in (
            ({"scope_operands": [B]}, "restricted targets changed"),
            ({"candidates": [A, B]}, "unauthorized paths"),
            ({"groups": [group, group]}, "invalid logical group anchors"),
            ({"groups": [{**group, "anchor": B}]},
             "invalid logical group anchors"),
            ({"evidence": [A]}, "view/group membership disagrees"),
            ({"lookup": [S]}, "view/group membership disagrees"),
            ({"evidence": [A, "refs.bib"],
              "groups": [{**group, "evidence": [A, "refs.bib"]}]},
             "bibliography used as document evidence"),
            ({"policy": {"purpose": "raw", "related_lookup": []}},
             "lookup/raw view has document candidates"),
        ):
            with self.subTest(changes=changes):
                view = _view(A, (A, S))
                view.details.update(changes)
                with self.assertRaisesRegex(RuntimeError, reason):
                    self._check(1, _operation("ask", view), _turn(()),
                                (A, S, B, "refs.bib"))

    def test_contradictions_in_the_documents_of_a_search(self):
        group = {"anchor": A, "evidence_members": [A, S],
                 "lookup_members": [], "represented_members": [A],
                 "represented_evidence_members": [A],
                 "anchor_represented": True}
        data = {"grouped": True, "groups": [group], "represented_groups": 1,
                "represented_anchors": 1, "unselected_group_details": [],
                "complete": True, "physical_complete": True,
                "missing_anchors": []}
        _check_group_coverage(data, {A, S}, "test")
        # Without groups there is nothing to compare.
        _check_group_coverage({"grouped": False}, set(), "test")
        for changes, reason in (
            ({"groups": [group, group]}, "duplicate selected logical anchors"),
            ({"groups": [{**group, "represented_evidence_members": []}]},
             "incorrect documentary coverage"),
            ({"represented_anchors": 2}, "logical coverage counts disagree"),
            ({"represented_groups": 0}, "logical coverage counts disagree"),
            ({"missing_anchors": [A]}, "completeness disagrees"),
        ):
            with self.subTest(changes=changes):
                with self.assertRaisesRegex(RuntimeError, reason):
                    _check_group_coverage({**data, **changes}, {A, S}, "test")

    def test_evidence_comes_from_the_documents_that_were_found(self):
        def group(anchor, *represented):
            return {"anchor": anchor, "evidence_members": [anchor],
                    "lookup_members": [],
                    "represented_members": list(represented),
                    "represented_evidence_members": list(represented),
                    "anchor_represented": bool(represented)}

        restricted = {"scope_mode": "restricted", "scope_operands": [A, B]}

        def check(cited, ranked, *, chosen=(A,), left=()):
            coverage = _event(
                "retrieval.coverage", grouped=True,
                groups=[group(A, *chosen)],
                unselected_group_details=[group(B, *left)],
                represented_groups=int(bool(chosen)),
                represented_anchors=int(bool(chosen)), complete=True,
                physical_complete=True, missing_anchors=[],
                source_operation=restricted)
            return self._check(1, _operation(
                "ask", _event("retrieval.semantic.ranked", results=[
                    {"chunk": {"path": path}} for path in ranked]),
                _event("retrieval.sources.ranked", grouped=True,
                       source_operation=restricted), coverage), _turn(cited))

        self.assertEqual(check((A,), (A, B)), [])
        for arguments, options, reason in (
            (((), (A,)), {}, "saved evidence/coverage mismatch"),
            # A document that was found, but not taken.
            (((A, B), (A, B)), {"left": (B,)}, "unauthorized paths"),
            (((A,), (A, L)), {}, "unauthorized paths"),
        ):
            with self.subTest(arguments=arguments):
                with self.assertRaisesRegex(RuntimeError, reason):
                    check(*arguments, **options)

    def test_reading_is_compared_with_its_numbers(self):
        row = {"path": A, "anchor": True, "read": 1, "passages": 2,
               "complete": False, "unavailable": []}
        op = _operation("ask", _view(A, (A,)))

        def check():
            return self._check(3, op, _turn(
                (A,), "batch_review", member_coverage=[row]), {A, S})

        self.assertTrue(any("incomplete reading" in note
                            for note in check()))
        row["read"] = 3
        with self.assertRaisesRegex(RuntimeError, "invalid passage counts"):
            check()
        row.update(read=2, complete=False)
        with self.assertRaisesRegex(RuntimeError, "reading completeness"):
            check()
        row["complete"] = True
        self.assertFalse(any("reading" in note for note in check()))
        # A file that is not in the view was read, or is only listed.
        row["path"] = B
        with self.assertRaisesRegex(RuntimeError, "lacks an authorized"):
            check()

    def test_contradictions_in_a_report(self):
        view = _view(A, (A,))
        view.details["groups"][0]["unavailable"] = [{"path": S}]
        read = {"path": A, "anchor": True, "read_passages": 1,
                "indexed_passages": 2, "selected_passages": 2,
                "unavailable": []}
        listed = {**read, "path": S, "anchor": False, "read_passages": 0,
                  "indexed_passages": 0, "selected_passages": 0}

        def check(*members, documents=1, copies=1):
            return self._check(1, _operation("ask", view), _turn(
                (A,), "project_summary", documents=documents,
                member_coverage=copies * [
                    {"anchor": A, "members": list(members)}]))

        self.assertEqual(check({**read, "read_passages": 2}), [])
        self.assertEqual(check(read, listed), [
            f"REVIEW: Q01: incomplete reading of {A}",
            f"REVIEW: Q01: incomplete reading of {S}"])
        for members, options, reason in (
            ((read,), {"copies": 2}, "duplicate logical report anchors"),
            ((read,), {"documents": 2}, "document count disagrees"),
            ((read, read), {}, "invalid physical coverage rows"),
            ((listed,), {}, "invalid physical coverage rows"),
            (({**read, "selected_passages": 3},), {},
             "invalid selected passage count"),
            ((read, {**listed, "read_passages": 1, "indexed_passages": 1,
                     "selected_passages": 1}), {}, "unauthorized reading"),
            ((read, {**listed, "path": B}), {}, "unauthorized reading"),
        ):
            with self.subTest(reason=reason, options=options):
                with self.assertRaisesRegex(RuntimeError, reason):
                    check(*members, **options)

    def test_supplement_is_no_document_of_its_own_in_a_report(self):
        view = _view(S, (S,))
        with self.assertRaisesRegex(RuntimeError, "dependent counted"):
            self._check(1, _operation("ask", view), _turn(
                (S,), "project_summary"))
        self.assertEqual(self._check(1, _operation("ask", _view(A, (A,))),
                                     _turn((A,), "project_summary")), [])


class TestReplays(unittest.TestCase):

    def test_older_replay_does_not_stand_for_a_failed_one(self):
        with TemporaryDirectory() as folder:
            workspaces = Path(folder)
            (workspaces / "160_sources_replay").mkdir()
            rules = {"160_sources": RULES, "170_missing": RULES}
            checks = check_replay_sources(rules, workspaces, [
                {"experiment": "160_sources_original",
                 "replay_status": "error", "snapshot": "current"},
                {"experiment": "170_missing_original",
                 "replay_status": "completed"},
                {"experiment": "010_hello_original",
                 "replay_status": "completed"}])
        self.assertEqual([(row["experiment"], row["status"])
                          for row in checks],
                         [("160_sources", "not_run"),
                          ("170_missing", "failed")])
        self.assertIn("Invalid replay directory", checks[1]["error"])


class TestCodeProjection(unittest.TestCase):

    def _check(self, **changes):
        """Build real indexes of a small repository, without a model."""
        files = [SourceFile(path.relative_to(CODE), path.read_text("utf-8"))
                 for path in sorted(CODE.rglob("*")) if path.is_file()
                 and path.suffix.lower() in {".py", ".m", ".r", ".js",
                                             ".html", ".json", ".md"}]
        units = extract_source_units(files, as_code=True)
        chunks = chunk_source_units(
            units, count_tokens=lambda text: len(text.split()))
        indexes = SimpleNamespace(
            semantic=SemanticIndex(tuple(chunks),
                                   tuple((1.0,) for _ in chunks)),
            lexical=build_lexical_index(chunks),
            code_graph=build_code_graph(files, units))
        check_code_projection(
            SimpleNamespace(chunks=chunks, indexes=indexes), **{
                "kept": ("calculator_py.py", "m_function_A.m",
                         "m_function_B.m"),
                "left_out": "m_function_C.m", "entity": "m_function_C",
                "start": "m_function_A", "behind": "calculator_py.py",
                **changes})

    def test_file_that_is_left_out_leads_nowhere(self):
        self._check()

    def test_restriction_that_leaves_something_is_noticed(self):
        scoped = _scope.scoped_indexes

        def leaking(*names):
            def project(chunks, semantic, lexical, graph, allowed):
                left = scoped(chunks, semantic, lexical, graph, allowed)
                whole = SimpleNamespace(chunks=chunks, semantic=semantic,
                                        lexical=lexical, code_graph=graph)
                return SimpleNamespace(**{
                    name: getattr(whole if name in names else left, name)
                    for name in vars(whole)})
            return project

        for name, reason in (
            ("chunks", "passage projection changed"),
            ("semantic", "passage projection changed"),
            ("lexical", "passage projection changed"),
            ("code_graph", "graph endpoint survived"),
        ):
            with self.subTest(name=name):
                with patch.object(_scope, "scoped_indexes", leaking(name)):
                    with self.assertRaisesRegex(RuntimeError, reason):
                        self._check()

    def test_code_without_this_structure_proves_nothing(self):
        with self.assertRaisesRegex(RuntimeError, "excluded seed"):
            self._check(entity="nothing_like_this")
        with self.assertRaisesRegex(RuntimeError, "graph bridge"):
            self._check(behind="settings_json.json")


if __name__ == "__main__":
    unittest.main()
