"""Check in a recording what holds for its answers whatever a model writes.

A model may miss a fact or choose another tool, and that is for people to
judge. Some things must hold anyway: a chat without documents has no
evidence, the conversation memory does not bring back an excluded message,
and a report that is called complete exists and passed its checks. These are
checked here in closed recordings, without a model.

Key Features
------------
- A suite names the experiments and questions; the checks are the same for
  all of them.
- What a model did not do is a note to review, not a success.
- A suite can add a check of its own for each answer.

Module Structure
----------------
- ``AnswerRules``

    What a suite expects of the answers of one experiment.

- ``check_recorded_contracts``, ``check_replays``

    Check a validated recording, or the replays of a run.

- ``check_memory``, ``check_report_result``

    The single checks.

Examples
--------
>>> from kilin.system_testing.recorded_contracts import AnswerRules
>>> AnswerRules(reports=frozenset({4})).evidence
True

"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from kilin._paths import is_linked

from ._experiment_files import ExperimentFiles, experiment_name
from .recipe_support import _check_warning_report, _output_file
from .traces import read_recording

if TYPE_CHECKING:
    from .validation import ValidationReport

__all__ = [
    "AnswerRules", "check_memory", "check_recorded_contracts",
    "check_replays", "check_report_result",
]

# Role and turn of a message.
_Message = tuple[str, str]


@dataclass(frozen=True, slots=True)
class AnswerRules:
    """What must hold for the answers of one experiment.

    Attributes
    ----------
    evidence: bool
        Whether answers may have evidence. False for an experiment without
        documents.
    memory: bool
        Whether the messages from the conversation memory are checked: none
        of them is excluded or comes with a disliked answer.
    reports: frozenset[int]
        Numbers of the questions that ask for a report.
    warnings: frozenset[int]
        Those of them whose report is saved in spite of warnings.
    check: Callable[[int, Mapping], Iterable[str]] | None
        A check of the suite for every answer. It gets the number of the
        question and the saved turn, returns notes, those to review with
        ``REVIEW:`` at their beginning, and raises an error if something is
        wrong.

    """

    evidence: bool = True
    memory: bool = False
    reports: frozenset[int] = frozenset()
    warnings: frozenset[int] = frozenset()
    check: Callable[[int, Mapping], Iterable[str]] | None = None


def check_memory(
    data: Mapping, excluded: Collection[_Message],
    disliked: Collection[_Message], limit: int = 4,
) -> bool:
    """Check the messages that an answer got from the conversation memory.

    Parameters
    ----------
    data: Mapping
        Recorded ``conversation_memory.retrieved``.
    excluded: Collection[tuple[str, str]]
        Turn and role of the messages that the user excluded before.
    disliked: Collection[tuple[str, str]]
        Turn and role of the answers that the user disliked before.
    limit: int, optional
        Most turns from which messages may come. Defaults to 4.

    Returns
    -------
    bool
        Whether there were any messages. False also for a trace without
        this information.

    Raises
    ------
    RuntimeError
        If a message must not be there, or if the numbers contradict each
        other.

    """

    hits = data.get("selected_memories")
    if hits is None or "memory_turn_count" not in data:
        return False
    identities = [(hit["turn_uuid"], hit["role"]) for hit in hits]
    if (len(identities) != len(set(identities))
            or len(hits) != data["memory_hit_count"]
            or len({turn for turn, _ in identities})
            != data["memory_turn_count"]
            or data["memory_turn_count"] > limit
            or any(role not in ("user", "assistant")
                   for _, role in identities)
            or any(not hit["origins"] or not hit["label"] for hit in hits)
            or set(identities) & (set(excluded) | set(disliked))):
        raise RuntimeError("Invalid selected conversation memory.")
    return bool(hits)


def check_report_result(
    summary: object, workspace: Path, label: str, seen: set[str], *,
    expect_warning: bool = False,
) -> list[str]:
    """Check the result of a tool that writes a report, and its files.

    Parameters
    ----------
    summary: object
        Saved result of the tool.
    workspace: pathlib.Path
        Workspace with the files.
    label: str
        Question, for the notes.
    seen: set[str]
        Files of earlier reports. Those of this one are added.
    expect_warning: bool, optional
        Whether this report should be saved in spite of warnings. Defaults
        to False.

    Returns
    -------
    list[str]
        What was found, and notes that begin with ``REVIEW:``.

    Raises
    ------
    RuntimeError
        If a report is called complete but did not pass its checks, if
        a file is missing or belongs to an earlier report, or if warnings
        were kept back.

    """

    notes = []
    if not isinstance(summary, Mapping) or summary.get("name") not in (
            "generate_paper_summary", "project_summary"):
        return [f"REVIEW: {label}: report route not exercised."]
    saved = summary.get("report" if summary["name"] == "project_summary"
                        else "saved")
    status = summary.get("status")
    if summary.get("validation_override") is True:
        _check_warning_report(summary, workspace, label)
        notes.append(f"{label}: approved warnings preserved in "
                     "partial report.")
    elif expect_warning:
        notes.append(f"REVIEW: {label}: approval route not exercised.")
    if status == "complete" and summary.get("valid") is not True:
        raise RuntimeError(f"{label}: invalid report marked complete.")
    for relative in (saved, summary.get("saved_pdf")):
        if relative is None:
            continue
        file = _output_file(workspace, relative)
        if file is None or file.stat().st_size == 0:
            raise RuntimeError(f"{label}: missing/unsafe report: {relative}")
        if relative in seen:
            raise RuntimeError(f"{label}: reused report path: {relative}")
        seen.add(relative)
    if (status in ("partial", "incomplete", "failed", "error")
            or summary.get("valid") is not True or not saved):
        notes.insert(0, f"REVIEW: {label}: report not fully validated "
                        "and saved.")
    else:
        notes.append(f"{label}: validated report artifact present.")
    return notes


def _check_answers(
    rules: AnswerRules, report: ValidationReport, workspace: Path,
) -> list[str]:
    """Check all answers of a recording.

    Parameters
    ----------
    rules: AnswerRules
        Rules of the experiment.
    report: ValidationReport
        Validation of the closed workspace.
    workspace: pathlib.Path
        The workspace.

    Returns
    -------
    list[str]
        Notes.

    Raises
    ------
    RuntimeError
        If something does not hold.

    """

    recording = read_recording(workspace)
    if recording.issues:
        raise RuntimeError(str(recording.issues))
    turns = {turn["conversation_turn_uuid"]: turn
             for state in recording.states.values()
             for turn in state.get("turns", [])}
    notes, seen = [], set()
    marked = {"memory_exclusion": set(), "feedback": set()}
    number, memory_observed = 0, False
    for op in report.operations:
        if op.kind in marked:
            request = op.request
            message = request["turn_uuid"], request["role"]
            if (request["excluded"] if op.kind == "memory_exclusion"
                    else request["reaction"] == "disliked"):
                marked[op.kind].add(message)
            else:
                marked[op.kind].discard(message)
        if op.kind != "ask":
            continue
        number += 1
        label = f"Q{number:02d}"
        saved, = op.matching("gui.question.saved")
        turn = turns[saved.details["conversation_turn_uuid"]]
        if not rules.evidence and turn.get("evidence"):
            raise RuntimeError(f"{label}: source-free evidence returned.")
        if rules.memory:
            for event in op.matching("conversation_memory.retrieved"):
                memory_observed |= check_memory(
                    event.details, marked["memory_exclusion"],
                    marked["feedback"])
        if number in rules.reports:
            notes += check_report_result(
                turn.get("parameters", {}).get("tool"), workspace, label,
                seen, expect_warning=number in rules.warnings)
        if rules.check is not None:
            notes += rules.check(number, turn)
    if rules.memory and not memory_observed:
        notes.append("REVIEW: No message from the conversation memory was "
                     "observed.")
    missing = rules.reports - set(range(1, number + 1))
    if missing:
        notes.append(f"REVIEW: Missing report questions: {sorted(missing)}")
    return notes


def check_recorded_contracts(
    stem: str, rules: AnswerRules | None, report: ValidationReport,
    workspace: Path, *, strict: bool = True,
) -> dict:
    """Check a reference or a replay.

    Parameters
    ----------
    stem: str
        Name of the experiment.
    rules: AnswerRules | None
        Its rules. None checks nothing.
    report: ValidationReport
        Validation of the closed workspace.
    workspace: pathlib.Path
        The workspace.
    strict: bool, optional
        Whether an error counts as failed. False, for a recording by another
        KíLín, makes it something to review: its traces can lack what is
        checked here. Defaults to True.

    Returns
    -------
    dict
        ``experiment``, ``status`` (``verified``, ``review``, ``failed`` or
        ``not_run``), ``notes`` and ``error``.

    """

    row = {"experiment": stem, "status": "not_run", "notes": [],
           "error": None}
    if rules is None:
        return row
    try:
        report.raise_for_errors()
        if not any(op.kind == "ask" for op in report.operations):
            row.update(status="review", notes=["REVIEW: No recorded asks."])
            return row
        notes = _check_answers(rules, report, workspace)
        row.update(status="review" if any(
            note.startswith("REVIEW:") for note in notes) else "verified",
            notes=notes)
    except Exception as error:
        row.update(status="failed" if strict else "review", error=str(error))
    return row


def check_replays(
    rules: Mapping[str, AnswerRules], workspaces: Path,
    results: Iterable[Mapping], *, strict: bool = True,
) -> list[dict]:
    """Check the replays of a run.

    Parameters
    ----------
    rules: Mapping[str, AnswerRules]
        Rules by experiment. The others are not checked.
    workspaces: pathlib.Path
        Folder with the replays.
    results: Iterable[Mapping]
        Result rows of ``batch.run_batch``. An older replay does not count
        for one that failed now.
    strict: bool, optional
        See ``check_recorded_contracts``. Defaults to True.

    Returns
    -------
    list[dict]
        A result of ``check_recorded_contracts`` for each experiment with
        rules. An error stands in its result.

    """

    from .experiment import Experiment

    rows = []
    for result in results:
        stem = experiment_name(result["experiment"])
        if stem not in rules:
            continue
        if result["replay_status"] not in ("completed", "retained"):
            rows.append({"experiment": stem, "status": "not_run",
                         "notes": [], "error": None})
            continue
        path = ExperimentFiles(workspaces, stem).replay
        try:
            if is_linked(path) or not path.is_dir():
                raise RuntimeError("Missing or linked replay directory.")
            rows.append(check_recorded_contracts(
                stem, rules[stem], Experiment(path).validate(), path,
                strict=strict))
        except Exception as error:
            rows.append({"experiment": stem, "status": "failed",
                         "notes": [], "error": str(error)})
    return rows
