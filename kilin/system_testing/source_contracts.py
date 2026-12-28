"""Check in a recording which source files its answers were allowed to use.

A question about one paper must not be answered from another one, and
a bibliography is no document. What an answer says does not show whether that
was so. The trace does: it has the files that were selected, the groups that
were searched, the ranked passages and the evidence that was saved.

Key Features
------------
- A passage from a file that was not permitted is an error. If the routing
  model did not restrict the search as intended, that is a note to review.
- Files count from the moment of their import.
- Documents, their supplements and their bibliographies are told apart.
- References and replays are checked in the same way, without a model.

Module Structure
----------------
- ``SourceRules``

    What a suite expects of one of its experiments.

- ``check_source_recording``, ``check_source_operations``

    Check a validated recording, or its operations and saved turns.

- ``check_replay_sources``

    Check the replays of a run.

- ``check_code_projection``

    Check in a prepared session that a restricted code search does not find
    its way around a file that is left out.

Examples
--------
>>> from kilin.system_testing.source_contracts import SourceRules
>>> SourceRules(questions=3, scopes={2: ("paper.md",)}).scopes[2]
('paper.md',)

"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Final, TYPE_CHECKING

from kilin._paths import is_linked

from ._experiment_files import ExperimentFiles, experiment_name
from .traces import read_recording

if TYPE_CHECKING:
    from kilin.rag import RAGSession

    from .timeline import TimelineOperation
    from .validation import ValidationReport

__all__ = [
    "SourceRules", "check_code_projection", "check_replay_sources",
    "check_source_operations", "check_source_recording",
]

# These tools read or search in one place at the end. The reference check has
# one for the citing text and one for the literature, so it is checked apart.
_SINGLE_SCOPE_TOOLS: Final[frozenset[str]] = frozenset((
    "find_fact", "paper_overview", "batch_review", "generate_paper_summary",
    "scan_and_list", "writing_check",
))
_RANKINGS: Final[frozenset[str]] = frozenset((
    "retrieval.semantic.ranked", "retrieval.lexical.ranked",
    "retrieval.code.ranked", "retrieval.hybrid.ranked",
))


@dataclass(frozen=True, slots=True)
class SourceRules:
    """Which files the answers of one experiment may use.

    Files are named without their folder. Each name must belong to exactly
    one of the files that are selected when the question is asked.

    Attributes
    ----------
    questions: int
        Number of questions in the recording.
    scopes: Mapping[int, tuple[str, ...]]
        For the number of a question, all files that its answer may use. It
        need not use all of them.
    bibliographies: Mapping[int, tuple[str, str]]
        For the number of a question that checks references, the citing text
        and its bibliography.
    dependents: frozenset[str]
        Files that belong to another document, so a report about the project
        must not count them as documents of their own.

    """

    questions: int
    scopes: Mapping[int, tuple[str, ...]] = field(default_factory=dict)
    bibliographies: Mapping[int, tuple[str, str]] = field(
        default_factory=dict)
    dependents: frozenset[str] = frozenset()


def _require_subset(
    actual: Iterable[str], allowed: Iterable[str], label: str,
) -> None:
    """Refuse files that are not permitted.

    Parameters
    ----------
    actual: Iterable[str]
        Paths that were used. The whole path counts, not only its name.
    allowed: Iterable[str]
        Paths that may be used.
    label: str
        Question, for the message.

    Raises
    ------
    RuntimeError
        If one of the files is not permitted.

    """

    unexpected = set(actual) - set(allowed)
    if unexpected:
        raise RuntimeError(f"{label}: unauthorized paths {sorted(unexpected)}")


def _paths(values: object) -> set[str]:
    """Read paths from a trace.

    Parameters
    ----------
    values: object
        Recorded list of paths, possibly with Windows separators.

    Returns
    -------
    set[str]
        The paths with forward slashes.

    Raises
    ------
    RuntimeError
        If this is no list of paths.

    """

    if not isinstance(values, (tuple, list)) or any(
            not isinstance(path, str) or not path for path in values):
        raise RuntimeError("Missing or invalid recorded source paths.")
    return {path.replace("\\", "/") for path in values}


def _named(selected: Iterable[str], names: Iterable[str]) -> set[str]:
    """Find the selected files with these names.

    Parameters
    ----------
    selected: Iterable[str]
        Paths that are selected at this moment.
    names: Iterable[str]
        File names without a folder.

    Returns
    -------
    set[str]
        One path for each name.

    Raises
    ------
    RuntimeError
        If a name belongs to no file, or to several.

    """

    paths = set()
    for name in names:
        matches = {path for path in selected
                   if PurePosixPath(path).name == name}
        if len(matches) != 1:
            raise RuntimeError(f"Expected one selected fixture: {name}")
        paths.update(matches)
    return paths


def _bibliographies(paths: Iterable[str]) -> set[str]:
    """Pick the BibTeX files.

    Parameters
    ----------
    paths: Iterable[str]
        Paths of any files.

    Returns
    -------
    set[str]
        Those that end in ``.bib``.

    """

    return {path for path in paths
            if PurePosixPath(path).suffix.lower() == ".bib"}


def _check_view(
    view: Mapping, selected: Collection[str], label: str,
) -> None:
    """Check the files that a tool was given.

    Parameters
    ----------
    view: Mapping
        Recorded ``tool.source_view.resolved``.
    selected: Collection[str]
        Paths that are selected at this moment.
    label: str
        Question, for the message.

    Raises
    ------
    RuntimeError
        If the view has files that are not selected or beyond its own
        restriction, or if its groups do not add up to it.

    """

    targets = _paths(view["targets"])
    candidates = _paths(view["candidates"])
    evidence = _paths(view["evidence"])
    lookup = _paths(view["lookup"])
    operands = _paths(view["scope_operands"])
    _require_subset(targets | candidates | evidence | lookup | operands,
                    selected, label)
    if view["scope_mode"] == "restricted":
        if targets != operands:
            raise RuntimeError(f"{label}: restricted targets changed")
        _require_subset(candidates, operands, label)
    groups = view["groups"]
    anchors = [group["anchor"].replace("\\", "/") for group in groups]
    if (len(anchors) != len(set(anchors))
            or set(anchors) != targets | candidates):
        raise RuntimeError(f"{label}: invalid logical group anchors")
    if (evidence != set().union(*(_paths(group["evidence"])
                                  for group in groups))
            or lookup != set().union(*(_paths(group["lookup"])
                                       for group in groups))):
        raise RuntimeError(f"{label}: view/group membership disagrees")
    if _bibliographies(evidence | candidates):
        raise RuntimeError(f"{label}: bibliography used as document evidence")
    if view["policy"]["purpose"] != "document" and candidates:
        raise RuntimeError(f"{label}: lookup/raw view has document candidates")


def _check_members(
    summary: Mapping, views: Sequence[Mapping], label: str,
) -> list[str]:
    """Check which files a tool says that it has read.

    Parameters
    ----------
    summary: Mapping
        Saved result of the tool.
    views: Sequence[Mapping]
        Files that it was given, in the order of the trace.
    label: str
        Question, for the messages.

    Returns
    -------
    list[str]
        A note for every file that was not read completely.

    Raises
    ------
    RuntimeError
        If the tool read a file that it was not given, or if its numbers
        contradict each other. A file that was not available may be listed,
        but nothing of it can have been read.

    """

    rows = summary.get("member_coverage")
    if not rows:
        return []
    report = summary.get("name") == "project_summary"
    groups = rows if report else [{"members": rows, "anchor": next(
        (row["path"] for row in rows if row["anchor"]), None)}]
    anchors = [group["anchor"] for group in groups]
    if len(set(anchors)) != len(anchors):
        raise RuntimeError(f"{label}: duplicate logical report anchors")
    if report and len(groups) != summary["documents"]:
        raise RuntimeError(f"{label}: report document count disagrees")
    notes = []
    for group in groups:
        anchor = group["anchor"]
        matched = [
            (view, bound) for view in views for bound in view["groups"]
            if bound["anchor"].replace("\\", "/") == anchor
            and (not report or view["policy"]["purpose"] == "document")]
        # A tool can look around first. What counts is the last group with
        # this document, not all files of the first view.
        if not matched:
            raise RuntimeError(f"{label}: coverage lacks an authorized group")
        view, bound = matched[-1]
        authorized = _paths(
            bound["evidence"] if view["policy"]["purpose"] == "document"
            else bound["lookup"])
        members = group["members"]
        paths = [row["path"] for row in members]
        if (len(paths) != len(set(paths)) or
                [row["path"] for row in members if row["anchor"]] != [anchor]):
            raise RuntimeError(f"{label}: invalid physical coverage rows")
        for row in members:
            notes += _check_member(row, bound, authorized, report, label)
    return notes


def _check_member(
    row: Mapping, bound: Mapping, authorized: Collection[str], report: bool,
    label: str,
) -> list[str]:
    """Check what a tool says about one file.

    Parameters
    ----------
    row: Mapping
        Its line in the result of the tool.
    bound: Mapping
        Group of files that the tool was given.
    authorized: Collection[str]
        Files of the group that it may read.
    report: bool
        Whether the tool writes a report about the project, whose lines have
        other names.
    label: str
        Question, for the messages.

    Returns
    -------
    list[str]
        A note if the file was not read completely.

    Raises
    ------
    RuntimeError
        If the numbers contradict each other, or if the file was read
        without being permitted.

    """

    path = row["path"]
    count = row["read_passages"] if report else row["read"]
    total = row["indexed_passages"] if report else row["passages"]
    if (type(count) is not int or type(total) is not int
            or not 0 <= count <= total):
        raise RuntimeError(f"{label}: invalid passage counts")
    if report and not count <= row["selected_passages"] <= total:
        raise RuntimeError(f"{label}: invalid selected passage count")
    if path not in authorized:
        unavailable = _paths([item["path"] for item in bound["unavailable"]])
        if count or total or path not in unavailable:
            raise RuntimeError(f"{label}: unauthorized reading {path}")
    if not report and row["complete"] != (
            bool(total) and count == total and not row["unavailable"]):
        raise RuntimeError(f"{label}: incorrect reading completeness")
    if count < total or row["unavailable"] or not total:
        return [f"REVIEW: {label}: incomplete reading of {path}"]
    return []


def _check_group_coverage(
    data: Mapping, selected: Collection[str], label: str,
) -> None:
    """Check the documents that a search says it has covered.

    Parameters
    ----------
    data: Mapping
        Recorded ``retrieval.coverage``. Nothing is checked unless it is
        about groups of files.
    selected: Collection[str]
        Paths that are selected at this moment.
    label: str
        Question, for the message.

    Raises
    ------
    RuntimeError
        If a document counts as covered without a passage of its own, or if
        the numbers contradict each other.

    """

    if not data.get("grouped"):
        return
    rows = data["groups"]
    anchors = [row["anchor"] for row in rows]
    if len(anchors) != len(set(anchors)):
        raise RuntimeError(f"{label}: duplicate selected logical anchors")
    for row in (*rows, *data["unselected_group_details"]):
        evidence = _paths(row["evidence_members"])
        lookup = _paths(row["lookup_members"])
        represented = _paths(row["represented_members"])
        _require_subset(evidence | lookup, selected, label)
        _require_subset(represented, evidence | lookup, label)
        if (_paths(row["represented_evidence_members"]) !=
                represented & evidence or _bibliographies(evidence)):
            raise RuntimeError(f"{label}: incorrect documentary coverage")
        if row["anchor_represented"] != (row["anchor"] in represented):
            raise RuntimeError(f"{label}: incorrect anchor representation")
    if (data["represented_anchors"] != sum(row["anchor_represented"]
                                           for row in rows)
            or data["represented_groups"] != sum(
                bool(row["represented_evidence_members"]) for row in rows)):
        raise RuntimeError(f"{label}: logical coverage counts disagree")
    if data["complete"] != (data["physical_complete"] and
                            not data["missing_anchors"]):
        raise RuntimeError(f"{label}: physical/logical completeness disagrees")


def _check_search(
    coverages: Sequence[Mapping], grouped: Sequence[Mapping],
    ranked: Collection[str], evidence: Collection[str], label: str,
) -> None:
    """Compare the evidence of a direct answer with its search.

    Parameters
    ----------
    coverages: Sequence[Mapping]
        Recorded coverage of groups. The last one is the final one; it lists
        the documents that were taken and those that were left out.
    grouped: Sequence[Mapping]
        Restrictions with which groups were ranked.
    ranked: Collection[str]
        Files of all ranked passages.
    evidence: Collection[str]
        Files of the saved evidence.
    label: str
        Question, for the message.

    Raises
    ------
    RuntimeError
        If they contradict each other.

    """

    final = coverages[-1]
    rows = final["groups"] + final["unselected_group_details"]
    for row in rows:
        members = _paths(row["evidence_members"]) | _paths(
            row["lookup_members"])
        if _paths(row["represented_members"]) != evidence & members:
            raise RuntimeError(f"{label}: saved evidence/coverage mismatch")
    _require_subset(evidence, set().union(*(_paths(
        row["evidence_members"]) for row in final["groups"])), label)
    operation = final["source_operation"]
    if (operation["scope_mode"] == "restricted" and
            {row["anchor"] for row in rows} ==
            _paths(operation["scope_operands"]) and
            all(other == operation for other in grouped)):
        _require_subset(ranked, set().union(*(
            _paths(row["evidence_members"]) for row in rows)), label)


def _check_scope(
    names: Iterable[str], selected: Collection[str],
    policies: Sequence[Mapping], views: Sequence[Mapping],
    ranked: Collection[str], evidence: Collection[str], label: str,
) -> list[str]:
    """Check the files that the suite expects for a question.

    Parameters
    ----------
    names: Iterable[str]
        File names from the rules of the experiment.
    selected: Collection[str]
        Paths that are selected at this moment.
    policies: Sequence[Mapping]
        Restrictions that were in force for the answer.
    views: Sequence[Mapping]
        Files that a tool was given; empty for a direct answer.
    ranked: Collection[str]
        Files of all ranked passages.
    evidence: Collection[str]
        Files of the saved evidence.
    label: str
        Question, for the notes.

    Returns
    -------
    list[str]
        That the restriction was verified, or notes to review if the answer
        was not restricted as intended.

    Raises
    ------
    RuntimeError
        If the answer was restricted, but used another file.

    """

    allowed = _named(selected, names)
    confirmed = bool(policies) and all(
        policy["scope_mode"] == "restricted"
        and bool(_paths(policy["scope_operands"]))
        and _paths(policy["scope_operands"]) <= allowed
        for policy in policies)
    if confirmed:
        _require_subset(evidence, allowed, label)
        if not views:
            _require_subset(ranked, allowed, label)
        else:
            for bound in policies:
                _require_subset(_paths(bound["evidence"]) |
                                _paths(bound["lookup"]), allowed, label)
        return [f"{label}: recorded restriction verified."]
    notes = [f"REVIEW: {label}: intended restriction not established by the "
             "recorded policy."]
    outside = evidence - allowed
    if outside:
        notes.append(f"REVIEW: {label}: evidence outside intended scope: "
                     f"{sorted(outside)}")
    return notes


def _check_bibliography(
    names: Sequence[str], selected: Collection[str], tool: str | None,
    restricted: Sequence[Mapping], evidence: Collection[str], label: str,
) -> list[str]:
    """Check that a bibliography was looked up, and not used as a document.

    Parameters
    ----------
    names: Sequence[str]
        Citing text and its bibliography, from the rules of the experiment.
    selected: Collection[str]
        Paths that are selected at this moment.
    tool: str | None
        Tool that answered.
    restricted: Sequence[Mapping]
        Restricted views of the tool.
    evidence: Collection[str]
        Files of the saved evidence.
    label: str
        Question, for the notes.

    Returns
    -------
    list[str]
        That this was so, or a note that no reference check was made.

    Raises
    ------
    RuntimeError
        If another bibliography was used, or if it is part of the evidence.

    """

    paper, bibliography = (_named(selected, (name,)) for name in names)
    citing = [view for view in restricted if view["scope_operands"]
              and _paths(view["scope_operands"]) == paper
              and "bibliography_for" in view["policy"]["related_lookup"]]
    if tool != "reference_check" or not citing:
        return [f"REVIEW: {label}: linked bibliography check not exercised."]
    if _bibliographies(_paths(citing[-1]["lookup"])) != bibliography:
        raise RuntimeError(f"{label}: wrong linked bibliography")
    if _bibliographies(evidence):
        raise RuntimeError(f"{label}: bibliography cited as evidence")
    supporting = [view for view in restricted
                  if not view["policy"]["related_lookup"]]
    if supporting:
        _require_subset(evidence, _paths(supporting[-1]["evidence"]), label)
    elif evidence:
        raise RuntimeError(f"{label}: missing supporting source view")
    return [f"{label}: bibliography lookup separated from documentary "
            "evidence."]


def _check_dependents(
    dependents: Collection[str], summary: Mapping, views: Sequence[Mapping],
    label: str,
) -> None:
    """Check that a report counts no supplement as a document of its own.

    Parameters
    ----------
    dependents: Collection[str]
        Names of files that belong to another document.
    summary: Mapping
        Saved result of the tool.
    views: Sequence[Mapping]
        Files that it was given.
    label: str
        Question, for the message.

    Raises
    ------
    RuntimeError
        If one of them stands as a document. A document may be missing.

    """

    documents = [path for view in views for path in
                 _paths(view["targets"]) | _paths(view["candidates"])]
    documents += [group["anchor"]
                  for group in summary.get("member_coverage", [])]
    if any(PurePosixPath(path).name in dependents for path in documents):
        raise RuntimeError(f"{label}: dependent counted as a paper")


def _check_question(
    rules: SourceRules, number: int, op: TimelineOperation, turn: Mapping,
    selected: Collection[str],
) -> list[str]:
    """Check one question.

    Parameters
    ----------
    rules: SourceRules
        Rules of the experiment.
    number: int
        Number of the question.
    op: TimelineOperation
        Its recorded operation.
    turn: Mapping
        Saved turn.
    selected: Collection[str]
        Paths that are selected at this moment.

    Returns
    -------
    list[str]
        Notes, also about what was not exercised.

    Raises
    ------
    RuntimeError
        If the answer used a file that it was not allowed to use.

    """

    label = f"Q{number:02d}"
    evidence = _paths([row["path"] for row in turn["evidence"]])
    _require_subset(evidence, selected, label)
    summary = turn["parameters"].get("tool") or {}
    tool = summary.get("name")
    views = [event.details
             for event in op.matching("tool.source_view.resolved")]
    for view in views:
        _check_view(view, selected, label)
    ranked, grouped, coverages = set(), [], []
    for event in op.events:
        if event.event_type in _RANKINGS:
            paths = _paths([row["chunk"]["path"]
                            for row in event.details["results"]])
            _require_subset(paths, selected, label)
            ranked.update(paths)
        if event.event_type == "retrieval.coverage":
            _check_group_coverage(event.details, selected, label)
            if event.details.get("grouped"):
                coverages.append(event.details)
        if (event.event_type == "retrieval.sources.ranked"
                and event.details.get("grouped")):
            grouped.append(event.details["source_operation"])
    if not views and coverages:
        _check_search(coverages, grouped, ranked, evidence, label)
    notes = _check_members(summary, views, label)
    restricted = [view for view in views
                  if view["scope_mode"] == "restricted"]
    if tool in _SINGLE_SCOPE_TOOLS and restricted:
        # A restriction binds even if the routing model chose the wrong file,
        # and looking around before does not widen it.
        _require_subset(evidence, set().union(*(
            _paths(view["evidence"]
                   if view["policy"]["purpose"] == "document"
                   else view["lookup"]) for view in restricted)), label)
    if number in rules.scopes:
        policies = (restricted if tool in _SINGLE_SCOPE_TOOLS and restricted
                    else grouped if not views else [])
        notes += _check_scope(rules.scopes[number], selected, policies,
                              views, ranked, evidence, label)
    if number in rules.bibliographies:
        notes += _check_bibliography(rules.bibliographies[number], selected,
                                     tool, restricted, evidence, label)
    if tool == "project_summary":
        _check_dependents(rules.dependents, summary, views, label)
    return notes


def check_source_operations(
    rules: SourceRules, operations: Iterable[TimelineOperation],
    turns: Mapping[str, Mapping],
) -> list[str]:
    """Check the questions of a recording in their order.

    Parameters
    ----------
    rules: SourceRules
        Rules of the experiment.
    operations: Iterable[TimelineOperation]
        Validated operations in chronological order.
    turns: Mapping[str, Mapping]
        Saved turns by their identity.

    Returns
    -------
    list[str]
        What was verified, and notes that begin with ``REVIEW:``.

    Raises
    ------
    RuntimeError
        If an answer used a file that it was not allowed to use, or if the
        recording has another number of questions.

    """

    selected, notes, number = None, [], 0
    for op in operations:
        for event in op.matching("gui.source_organization.observed"):
            selected = _paths(event.details["selected"])
        if op.kind != "ask":
            continue
        number += 1
        if selected is None:
            raise RuntimeError("Question lacks chronological source selection")
        saved, = op.matching("gui.question.saved")
        turn = turns[saved.details["conversation_turn_uuid"]]
        notes += _check_question(rules, number, op, turn, selected)
    if number != rules.questions:
        raise RuntimeError(f"Unexpected question count {number}, expected "
                           f"{rules.questions}")
    notes.append("Chronological physical source membership checked for "
                 f"{number} questions.")
    return notes


def check_source_recording(
    rules: SourceRules, report: ValidationReport,
) -> list[str]:
    """Check a reference or a replay.

    Parameters
    ----------
    rules: SourceRules
        Rules of the experiment.
    report: ValidationReport
        Validation of the closed workspace.

    Returns
    -------
    list[str]
        See ``check_source_operations``. Nothing is changed.

    Raises
    ------
    InvalidRecordingError
        If the recording is not valid.
    RuntimeError
        See ``check_source_operations``.

    """

    report.raise_for_errors()
    recording = read_recording(report.workspace)
    if recording.issues:
        raise RuntimeError(f"Cannot read saved turns: {recording.issues}")
    turns = {turn["conversation_turn_uuid"]: turn
             for state in recording.states.values()
             for turn in state.get("turns", [])}
    return check_source_operations(rules, report.operations, turns)


def check_replay_sources(
    rules: Mapping[str, SourceRules], workspaces: Path,
    results: Iterable[Mapping],
) -> list[dict]:
    """Check the replays of a run.

    Parameters
    ----------
    rules: Mapping[str, SourceRules]
        Rules by experiment. The others are not checked.
    workspaces: pathlib.Path
        Folder with the replays.
    results: Iterable[Mapping]
        Result rows of ``batch.run_batch``. An older replay does not count
        for one that failed now.

    Returns
    -------
    list[dict]
        ``experiment``, ``status`` (``verified``, ``review``, ``failed`` or
        ``not_run``), ``notes`` and ``error`` for each experiment with rules.

    """

    from .experiment import Experiment

    checks = []
    for result in results:
        stem = experiment_name(result["experiment"])
        if stem not in rules:
            continue
        row = {"experiment": stem, "status": "not_run", "notes": [],
               "error": None}
        checks.append(row)
        if not (result["replay_status"] in ("completed", "retained") or
                (result["replay_status"] == "not requested" and
                 result.get("snapshot") == "current")):
            continue
        try:
            path = ExperimentFiles(workspaces, stem).replay
            if is_linked(path) or not path.is_dir():
                raise RuntimeError(f"Invalid replay directory: {path}")
            notes = check_source_recording(rules[stem],
                                           Experiment(path).validate())
            row.update(status="review" if any(
                note.startswith("REVIEW:") for note in notes)
                else "verified", notes=notes)
        except Exception as error:
            row.update(status="failed", error=str(error))
    return checks


def check_code_projection(
    session: RAGSession, *, kept: Iterable[str], left_out: str, entity: str,
    start: str, behind: str,
) -> None:
    """Check that a restricted code search does not get around a file.

    One file calls functions in two others. If it is left out, nothing of it
    may be found, and it must not lead from one of the others to the other
    one. This looks at the prepared indexes; it does not prove that the
    routing model restricted a certain question.

    Parameters
    ----------
    session: RAGSession
        Open session with the code of the experiment.
    kept: Iterable[str]
        Names of the files that remain, among them ``behind``.
    left_out: str
        Name of the file that is left out.
    entity: str
        Something that is defined there.
    start: str
        Something in one of the other files.
    behind: str
        Name of the file that a search from ``start`` reaches only through
        the file that is left out.

    Raises
    ------
    RuntimeError
        If the restricted search finds more than it may, or if the code does
        not have this structure.

    """

    from kilin.retrievals import code_search, resolve_code_entities
    from kilin.retrievals._scope import scoped_indexes

    indexes = session.indexes
    graph = indexes.code_graph
    names = {found.path.as_posix() for found in graph.entities}
    allowed = frozenset(Path(path) for path in _named(names, kept))
    bridge, = (Path(path) for path in _named(names, (left_out,)))
    if not any(found.path == bridge
               for found in resolve_code_entities(graph, entity)):
        raise RuntimeError("Code fixture did not expose the excluded seed")
    projected = scoped_indexes(session.chunks, indexes.semantic,
                               indexes.lexical, graph, allowed)
    for chunks, original in (
        (projected.chunks, session.chunks),
        (projected.semantic.chunks, indexes.semantic.chunks),
        (projected.lexical.chunks, indexes.lexical.chunks),
    ):
        if tuple(chunks) != tuple(
                chunk for chunk in original if chunk.path in allowed):
            raise RuntimeError("Restricted passage projection changed")
    left = projected.code_graph
    entities = {found.name for found in left.entities}
    if (tuple(left.entities) != tuple(
            found for found in graph.entities if found.path in allowed)
            or any(relation.source not in entities
                   or relation.target not in entities
                   for relation in left.relations)):
        raise RuntimeError("Excluded graph endpoint survived projection")
    if resolve_code_entities(left, entity) or code_search(
            left, projected.chunks, entity, max_distance=3):
        raise RuntimeError("Excluded graph entity seeded a restricted search")
    # The two ends are connected before the restriction, and not after it.
    results = code_search(graph, list(session.chunks), start,
                          count=len(session.chunks), max_distance=3)
    if not any(result.chunk.path.name == behind for result in results):
        raise RuntimeError("Code fixture did not exercise a graph bridge")
    results = code_search(left, projected.chunks, start,
                          count=len(projected.chunks), max_distance=3)
    if not results or any(result.chunk.path.name == behind
                          for result in results):
        raise RuntimeError("Excluded caller bridged restricted code search")
