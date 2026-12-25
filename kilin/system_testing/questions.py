"""Ask single recorded questions again, each with the state it had then.

A replay repeats a whole experiment. That is the test that decides, but it
takes long, and after the first changed answer every later question of the
chat has another history. Here each question is asked by itself: does this
change of the code affect it, and where does the difference begin?

The question runs for real, in a temporary copy of the recorded workspace.
The copy is first put back to the moment before the question: the chats with
the turns that existed then, the ratings of messages, the settings and the
generated files. The models, the seed, the approved plans and the choices
are those of the recording. No recorded reply is reused.

Key Features
------------
- One question, or all questions of a recording. A regenerated answer is a
  question of its own.
- Each one is reported as the same, different, refused or failed, with the
  first observed difference, also when the answer is the same.
- The recording is only read. It does not matter what happened after the
  question: later turns, ratings, renamed or deleted chats and changed
  settings are undone in the copy.

Module Structure
----------------
- ``repeat_questions``, ``repeat_question``

    Ask some or all questions, or one.

- ``QuestionRepeat``

    The outcome of one question.

- ``repeat_report``

    The outcomes as a Markdown table.

Notes
-----
The sources are not put back. A question is refused if files were imported,
the organization of the sources was changed or other source cards were made
after it; only a replay can test it. A difference in one answer says nothing
about what it would do to the questions after it. A replay shows that, too.

Examples
--------
>>> from kilin.system_testing import Experiment
>>> from kilin.system_testing.questions import repeat_report
>>> experiment = Experiment("workspaces/260_long_chat_original")
>>> # print(repeat_report(experiment.repeat_questions()))

"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import TYPE_CHECKING

from kilin._trace_configuration import CONFIGURATION_EVENT
from kilin.atomic_writes import atomic_write_text
from kilin.chat import USER_ROLE
from kilin.conversation_format import (
    CONVERSATION_SESSION_KEY, new_conversation_session,
    validate_conversation_state,
)
from kilin.conversation_memory.feedback import FeedbackStore
from kilin.conversation_memory.remembered import (
    RememberedEntry, RememberedSnapshot, RememberedStore,
)
from kilin.llm import read_llm_overrides, write_llm_overrides
from kilin.llm._preferences import override_revision
from kilin.project import configure_project, open_project
from kilin.remember_message import words_to_remember
from kilin.source_manifest import read_source_manifest

from ._comparison_metrics import EmbeddingEvaluator, model_calls
from ._remembered import EntryMark, RememberedHistory
from ._replay_interactions import validate_interaction_policy
from .comparison import _operation, _saved_turns
from .replay import _Runner
from .timeline import (
    QUESTION_KINDS, TimelineOperation, build_timeline, one,
)
from .traces import Recording, read_recording
from .validation import validate_recording

if TYPE_CHECKING:
    from .experiment import Experiment

__all__ = [
    "QuestionRepeat", "repeat_question", "repeat_questions", "repeat_report",
]

_TRACES = "logs/traces"
_PROFILES = {CONFIGURATION_EVENT: "profile",
             "project.configuration.saved": "effective"}
_NAMES = ("gui.conversation.catalog.opened", "gui.conversation.create.result",
          "gui.conversation.reset.result", "gui.conversation.renamed",
          "conversation.title.generated")
_RATINGS = ("gui.conversation.feedback.saved",
            "gui.conversation.memory_exclusion.saved")


@dataclass(frozen=True, slots=True)
class QuestionRepeat:
    """What happened when one recorded question was asked again.

    Attributes
    ----------
    number: int
        Chronological number of the question, as in the transcripts and
        analysis reports.
    question: str
        Its recorded text.
    status: str
        ``same`` or ``different`` compares the exact answers. ``refused``
        means that the question cannot be asked by itself, and ``failed``
        that it did not get an answer.
    reason: str | None
        Why it was refused or failed.
    original: str
        Recorded answer.
    repeated: str | None
        New answer, if there is one.
    first_difference: dict | None
        Earliest recorded difference between both executions with its
        ``category``, ``stage`` and ``detail``, or None. It can exist
        although the answers are the same.
    comparison: dict | None
        All observations, in the form of one operation of a comparison
        report.

    """

    number: int
    question: str
    status: str
    reason: str | None
    original: str
    repeated: str | None = None
    first_difference: dict | None = None
    comparison: dict | None = None


@dataclass(frozen=True, slots=True)
class _Reference:
    """One validated recording, read once for all of its questions.

    Attributes
    ----------
    root: pathlib.Path
        Original workspace.
    recording: Recording
        Its decoded traces and saved conversations.
    operations: tuple[TimelineOperation, ...]
        Recorded commands in chronological order.
    questions: tuple[TimelineOperation, ...]
        The questions among them.
    turns: dict[str, dict]
        Saved turns by identity, including those of deleted chats.
    saved: dict[str, int]
        When each turn was saved, as an event number.

    """

    root: Path
    recording: Recording
    operations: tuple[TimelineOperation, ...]
    questions: tuple[TimelineOperation, ...]
    turns: dict[str, dict]
    saved: dict[str, int]


def _read(root: Path) -> _Reference:
    """Read and validate a recording.

    Parameters
    ----------
    root: pathlib.Path
        Closed original workspace.

    Returns
    -------
    _Reference
        What the questions need to know about it.

    Raises
    ------
    InvalidRecordingError
        If the recording is incomplete or inconsistent.

    """

    recording = read_recording(root)
    report = validate_recording(recording)
    report.raise_for_errors()
    questions = tuple(op for op in report.operations
                      if op.kind in QUESTION_KINDS)
    saved = {}
    for op in questions:
        event = one(op.events, "gui.question.saved")
        saved[event.details["conversation_turn_uuid"]] = event.sequence
    return _Reference(root, recording, report.operations, questions,
                      _saved_turns(recording), saved)


def _created(operations: Iterable[TimelineOperation]) -> dict[str, int]:
    """Tell when each chat of a recording was created.

    Parameters
    ----------
    operations: Iterable[TimelineOperation]
        Recorded commands.

    Returns
    -------
    dict[str, int]
        Conversation identity to an event number.

    """

    created = {}
    for op in operations:
        identity = None
        if op.kind == "create_project":
            identity = op.request["open"]["conversation_id"]
        elif op.kind in ("create_conversation", "reset_conversation"):
            word = op.kind.split("_", maxsplit=1)[0]
            identity = one(op.events, f"gui.conversation.{word}.result"
                           ).details["conversation_id"]
        elif op.kind == "delete_conversation":
            identity = one(op.events, "gui.conversation.deleted"
                           ).details["replacement"]["conversation_id"]
        if identity is not None:
            # An empty chat can be used again later.
            created.setdefault(identity, op.start_sequence)
    return created


def _chats_before(reference: _Reference, op: TimelineOperation
                  ) -> dict[str, dict]:
    """Rebuild the chats as they were when a question was asked.

    Parameters
    ----------
    reference: _Reference
        The recording.
    op: TimelineOperation
        The question.

    Returns
    -------
    dict[str, dict]
        Complete states by file name: every chat that existed and was not
        deleted, with its name and turns of that moment.

    """

    now = op.start_sequence
    created = _created(reference.operations)
    deleted = {
        other.request["conversation_id"] for other in reference.operations
        if other.kind == "delete_conversation" and other.start_sequence < now}
    names = {
        item["conversation_id"]: item["name"]
        for event in reference.recording.events
        if event.event_type in _NAMES and event.sequence < now
        for item in (event.details, *event.details.get("conversations", ()))
        if "name" in item}
    chats = {}
    for path, state in reference.recording.states.items():
        identity = state["conversation_id"]
        if identity in deleted or not created.get(identity, now) < now:
            continue
        # A checkpoint describes the complete chat, not a part of it.
        chat = {key: value for key, value in state.items()
                if key not in ("checkpoint", "checkpoint_id")}
        chat["name"] = names.get(identity, state["name"])
        # A chat that was never used has no turns at all.
        if "turns" in chat:
            chat["turns"] = [
                turn for turn in chat["turns"]
                if reference.saved[turn["conversation_turn_uuid"]] < now]
        chats[Path(path).name] = chat
    return chats


def _refusal(reference: _Reference, op: TimelineOperation) -> str | None:
    """Explain why a question cannot be asked by itself.

    Parameters
    ----------
    reference: _Reference
        The recording.
    op: TimelineOperation
        The question.

    Returns
    -------
    str | None
        The reason, or None if the sources are still those of the question.

    """

    later = [other for other in reference.operations
             if other.start_sequence > op.end_sequence]
    if any(other.matching("workspace.source.copied", "workspace.sync.file")
           for other in later):
        return "Files were imported after this question."
    organization = op.request.get("source_organization_sha256")
    if organization is not None and organization != read_source_manifest(
            open_project(reference.root)).sha256:
        return "The organization of the sources changed after this question."
    cards = {row.get("answer") for other in later
             if other.kind == "regenerate_source_cards"
             for row in model_calls(other)}
    if cards and not cards <= {
            row.get("answer") for other in reference.operations
            if other.start_sequence < op.start_sequence
            for row in model_calls(other)}:
        return "Other source cards were made after this question."
    return None


def _restore_settings(reference: _Reference, op: TimelineOperation,
                      copy: Path) -> None:
    """Give the copy the project and model settings of that moment.

    Parameters
    ----------
    reference: _Reference
        The recording.
    op: TimelineOperation
        The question.
    copy: pathlib.Path
        Copy of the workspace.

    """

    now = op.start_sequence
    last = next(event for event in reversed(reference.recording.events)
                if event.sequence < now and event.event_type in _PROFILES)
    current = json.loads(json.dumps(asdict(open_project(copy).profile)))
    changed = {key: value for key, value in
               last.details[_PROFILES[last.event_type]].items()
               if key in current and current[key] != value}
    if changed:
        configure_project(copy, changed)
    # The first later change of a model's settings tells what they were.
    restored = set()
    for later in reference.operations:
        if later.kind != "save_llm_settings" or later.start_sequence < now:
            continue
        identity = (later.request["model_id"], later.request["backend"],
                    later.request["mode"] == "thinking")
        if identity not in restored:
            restored.add(identity)
            write_llm_overrides(
                copy, *identity, later.request["before"],
                expected_revision=override_revision(
                    read_llm_overrides(copy, *identity)))


def _restore_outputs(reference: _Reference, op: TimelineOperation,
                     copy: Path) -> None:
    """Remove the generated files that did not exist yet.

    A tool never replaces a file. With its own earlier result in place, a
    repeated report would get another name.

    Parameters
    ----------
    reference: _Reference
        The recording.
    op: TimelineOperation
        The question.
    copy: pathlib.Path
        Copy of the workspace.

    """

    earlier = "\n".join(
        json.dumps([turn["answer"], turn["parameters"]], ensure_ascii=False)
        for uuid, turn in reference.turns.items()
        if reference.saved[uuid] < op.start_sequence)
    for path in sorted((copy / "outputs").rglob("*")):
        # The turn that made a file names it.
        if path.is_file() and path.relative_to(copy).as_posix() not in earlier:
            path.unlink()


def _restore_remembered(reference: _Reference, op: TimelineOperation,
                        copy: Path) -> None:
    """Give KíLín back what it remembered at that time.

    Parameters
    ----------
    reference: _Reference
        The recording.
    op: TimelineOperation
        The question.
    copy: pathlib.Path
        Copy of the workspace.

    Raises
    ------
    ValueError
        If the words of an entry cannot be found again.

    """

    history = RememberedHistory()
    made = {uuid: (turn["parameters"].get("remembered") or {}).get("made")
            for uuid, turn in reference.turns.items()}
    for earlier in reference.operations:
        if earlier.start_sequence >= op.start_sequence:
            break
        if earlier.kind == "remembered":
            history.changed(earlier.request, one(
                earlier.events, "gui.conversation.remembered.saved").details)
        for event in earlier.matching("turn.to_remember.saved"):
            uuid = one(earlier.events, "gui.question.saved").details[
                "conversation_turn_uuid"]
            history.said(event.details, uuid, made[uuid])
    # An entry that was removed later is no longer in the final file.
    final = {entry.key: entry.text for entry in
             RememberedStore(reference.root).load().entries}

    def words(mark: EntryMark) -> str:
        """Find the words of an entry.

        Parameters
        ----------
        mark: EntryMark
            Entry without its words.

        Returns
        -------
        str
            The saved ones, or those that its message gives.

        """

        key = mark.turn_uuid, mark.role, mark.number
        if key in final:
            return final[key]
        said = made[mark.turn_uuid] if mark.role == USER_ROLE else None
        text = said[mark.number - 1]["text"] if said else words_to_remember(
            SimpleNamespace(**reference.turns[mark.turn_uuid]), mark.role,
        )[mark.number - 1].text
        return " ".join(text.split())

    if not (history.marks or history.kept_out):
        return
    saved = RememberedStore(copy).restore(RememberedSnapshot(
        kept_out=history.kept_out, entries=tuple(RememberedEntry(
            mark.turn_uuid, mark.role, mark.number, words(mark), mark.project)
            for mark in history.marks)))
    # The revision is a hash of the file, so it also stands for the words.
    if saved.revision != history.revision:
        raise ValueError("What KíLín remembered then cannot be found again.")


def _restore(reference: _Reference, op: TimelineOperation, copy: Path) -> None:
    """Copy the workspace and put it back to the moment before a question.

    Parameters
    ----------
    reference: _Reference
        The recording.
    op: TimelineOperation
        The question.
    copy: pathlib.Path
        New directory for the copy.

    """

    def skipped(folder: str, names: list[str]) -> list[str]:
        """Leave out traces, ratings and lock companions.

        Parameters
        ----------
        folder: str
            Directory that is being copied.
        names: list[str]
            Its entries.

        Returns
        -------
        list[str]
            Entries that are not copied.

        """

        top = Path(folder) == reference.root
        return [name for name in names
                if name.endswith(".lock") or top and name in ("logs",
                                                              "memory")]

    copytree(reference.root, copy, ignore=skipped)
    traces = copy / _TRACES
    traces.mkdir(parents=True)
    chats = _chats_before(reference, op)
    owners = {}
    for name, state in chats.items():
        validate_conversation_state(state)
        atomic_write_text(traces / name, json.dumps(
            {"sessions": {CONVERSATION_SESSION_KEY:
                          new_conversation_session(state)}},
            ensure_ascii=False, indent=2) + "\n")
        for turn in state.get("turns", ()):
            owners[turn["conversation_turn_uuid"]] = state["conversation_id"]
    (copy / "memory").mkdir()
    ratings = {}
    for event in reference.recording.events:
        details = event.details
        if event.sequence > op.start_sequence:
            continue
        if event.event_type in _RATINGS:
            ratings[details["turn_uuid"], details["role"]] = details["rating"]
        elif event.event_type == "turn.regeneration.completed":
            # The new turn took over the marks of its question.
            ratings[details["conversation_turn_uuid"], USER_ROLE] = details[
                "question_marks"]
    store = FeedbackStore(copy)
    for (uuid, role), rating in ratings.items():
        # Ratings in a deleted chat have no effect.
        if uuid in owners:
            store.update(owners[uuid], uuid, role, **rating)
    _restore_remembered(reference, op, copy)
    _restore_settings(reference, op, copy)
    _restore_outputs(reference, op, copy)


def _repeat(reference: _Reference, number: int, copy: Path,
            interaction_policy: str) -> QuestionRepeat:
    """Ask one question in a copy of the workspace.

    Parameters
    ----------
    reference: _Reference
        The recording.
    number: int
        Chronological number of the question.
    copy: pathlib.Path
        New directory for the copy.
    interaction_policy: str
        Policy for plans and choices that differ from the recording.

    Returns
    -------
    QuestionRepeat
        The outcome.

    """

    op = reference.questions[number - 1]
    old = one(op.events, "gui.question.saved").details[
        "conversation_turn_uuid"]
    question = op.request["question"]
    original = reference.turns[old]["answer"]
    refusal = _refusal(reference, op)
    if refusal is not None:
        return QuestionRepeat(number, question, "refused", refusal, original)
    try:
        _restore(reference, op, copy)
        new = _Runner(copy, (op,), None, interaction_policy).repeat(op)
    except Exception as error:
        return QuestionRepeat(number, question, "failed", str(error),
                              original)
    recording = read_recording(copy)
    repeated = next(other for other in reversed(build_timeline(recording))
                    if other.kind == op.kind)
    turns = _saved_turns(recording)
    # All other identities are those of the recording.
    maps = ({state["conversation_id"]: state["conversation_id"]
             for state in reference.recording.states.values()},
            {**{uuid: uuid for uuid in turns if uuid != new}, old: new})
    row = _operation(
        op, repeated, reference.turns, turns,
        EmbeddingEvaluator(None, "auto", None),
        tuple({state["conversation_id"]:
               [t["conversation_turn_uuid"] for t in state.get("turns", ())]
               for state in r.states.values()}
              for r in (reference.recording, recording)), maps)
    answer = turns[new]["answer"]
    return QuestionRepeat(
        number, question, "same" if answer == original else "different", None,
        original, answer, row["divergence"]["first"], row)


def repeat_questions(
    experiment: Experiment, numbers: Iterable[int] | None = None, *,
    interaction_policy: str = "diagnostic",
    progress: Callable[[QuestionRepeat], None] | None = None,
) -> tuple[QuestionRepeat, ...]:
    """Ask recorded questions again, each by itself.

    Parameters
    ----------
    experiment: Experiment
        Closed reference recording. It is only read.
    numbers: Iterable[int] | None, optional
        Chronological numbers of the questions, from 1. Defaults to None, for
        all of them.
    interaction_policy: str, optional
        ``diagnostic`` (default) goes on when a tool shows another plan than
        in the recording, and reports it as a difference; ``strict`` lets the
        question fail. See ``Experiment.replay``.
    progress: Callable[[QuestionRepeat], None] | None, optional
        Called with each outcome as soon as it is known. Defaults to None.

    Returns
    -------
    tuple[QuestionRepeat, ...]
        One outcome for each question, in the requested order. A question
        that is refused or fails does not stop the others.

    Raises
    ------
    InvalidRecordingError
        If the recording cannot be validated.
    ValueError
        If there is no question with one of the numbers, or no such policy.

    """

    validate_interaction_policy(interaction_policy)
    reference = _read(experiment.workspace)
    count = len(reference.questions)
    numbers = (range(1, count + 1) if numbers is None else tuple(numbers))
    unknown = [n for n in numbers if type(n) is not int or not 1 <= n <= count]
    if unknown:
        raise ValueError(f"No such question: {unknown[0]}. The recording has "
                         f"{count} questions.")
    outcomes = []
    for number in numbers:
        with TemporaryDirectory(prefix="kilin-question-") as folder:
            copy = Path(folder).resolve() / experiment.workspace.name
            outcome = _repeat(reference, number, copy, interaction_policy)
        outcomes.append(outcome)
        if progress is not None:
            progress(outcome)
    return tuple(outcomes)


def repeat_question(experiment: Experiment, number: int, *,
                    interaction_policy: str = "diagnostic"
                    ) -> QuestionRepeat:
    """Ask one recorded question again.

    Parameters
    ----------
    experiment: Experiment
        Closed reference recording. It is only read.
    number: int
        Chronological number of the question, from 1.
    interaction_policy: str, optional
        See ``repeat_questions``. Defaults to ``diagnostic``.

    Returns
    -------
    QuestionRepeat
        The outcome.

    Raises
    ------
    InvalidRecordingError
        If the recording cannot be validated.
    ValueError
        If there is no question with this number.

    """

    return repeat_questions(experiment, (number,),
                            interaction_policy=interaction_policy)[0]


def _cell(text: str, limit: int) -> str:
    """Fit text into one cell of a Markdown table.

    Parameters
    ----------
    text: str
        Question or explanation.
    limit: int
        Largest number of characters.

    Returns
    -------
    str
        One line, shortened with an ellipsis if necessary.

    """

    text = " ".join(text.split())
    if len(text) > limit:
        text = text[:limit - 1].rstrip() + "…"
    return text.replace("|", "\\|")


def repeat_report(outcomes: Iterable[QuestionRepeat]) -> str:
    """Write the outcomes as a Markdown table.

    Parameters
    ----------
    outcomes: Iterable[QuestionRepeat]
        Outcomes of one recording.

    Returns
    -------
    str
        A line with the counts and a table with one row for each question.

    """

    outcomes = tuple(outcomes)
    counts = ", ".join(
        f"{sum(o.status == status for o in outcomes)} {status}"
        for status in ("same", "different", "refused", "failed"))
    lines = [f"{len(outcomes)} questions: {counts}", "",
             "| Question | Outcome | First difference or reason | Text |",
             "| --- | --- | --- | --- |"]
    for outcome in outcomes:
        note, first = outcome.reason or "", outcome.first_difference
        if first is not None:
            note = first["category"].replace("_", " ")
            if first["detail"] is not None:
                note += f" ({first['detail']})"
            note += f" in {first['stage']}"
        lines.append(f"| Q{outcome.number:02d} | {outcome.status} "
                     f"| {_cell(note, 200)} | {_cell(outcome.question, 80)} |")
    return "\n".join(lines) + "\n"
