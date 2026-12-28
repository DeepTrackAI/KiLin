"""Inspect, reproduce and compare a recorded system-testing workspace.

Key Features
------------
- Inspect reference recordings without loading a model or starting the GUI.
- Validate on demand and reconstruct supported chronological commands.
- Never modify, repair, or migrate the reference workspace.
- Reproduce its validated operations in a separate new workspace.
- Independently compare the original and reproduced recordings.
- Ask single recorded questions again, each with the state it had then.

Module Structure
----------------
- ``Experiment`` provides the public entry point for reference inspection.

Examples
--------
>>> from pathlib import Path
>>> from kilin.system_testing import Experiment
>>> experiment = Experiment(Path("workspaces/010_original"))
>>> # report = experiment.validate()
>>> # if report.valid:
>>> #     operations = experiment.timeline()

"""

from collections.abc import Callable, Iterable
from pathlib import Path

from .comparison import Comparison, compare
from .questions import QuestionRepeat, repeat_question, repeat_questions
from .replay import ProgressCallback, ReplayResult, replay
from .replay_management import ManagedReplay, run_replay
from .timeline import TimelineOperation
from .traces import read_recording
from .validation import ValidationReport, validate_recording

__all__ = ["Experiment"]


class Experiment:
    """Read-only reference inspection and independent workspace replay.

    Parameters
    ----------
    workspace: str | pathlib.Path
        Reference project directory. The path is resolved without creating
        missing files. Validation is explicit, not performed on construction.

    Attributes
    ----------
    workspace: pathlib.Path
        Resolved reference workspace path.

    Notes
    -----
    Each inspection reads a fresh snapshot. Close the original project and
    keep its files unchanged during inspection. No writer lock is acquired;
    acquiring one could modify the reference. Replay creates an independent
    sibling workspace; comparison of answers is separate.

    """

    def __init__(self, workspace: str | Path) -> None:
        """Store the original workspace location without opening it.

        Parameters
        ----------
        workspace: str | pathlib.Path
            Reference project directory.

        """
        self.workspace = Path(workspace).expanduser().resolve()

    def validate(self) -> ValidationReport:
        """Inspect the current reference and collect detectable issues.

        Returns
        -------
        ValidationReport
            Complete inspection result with blocking issues and limitations.

        """
        return validate_recording(read_recording(self.workspace))

    def timeline(self) -> tuple[TimelineOperation, ...]:
        """Return chronological operations only for a valid reference.

        Returns
        -------
        tuple[TimelineOperation, ...]
            Chronologically ordered supported commands with diagnostics.

        Raises
        ------
        InvalidRecordingError
            If validation detects a missing or inconsistent recording.

        """
        report = self.validate()
        report.raise_for_errors()
        return report.operations

    def replay(
        self, destination: str | Path | None = None, *,
        progress: ProgressCallback | None = None,
        interaction_policy: str = "strict",
    ) -> ReplayResult:
        """Execute the validated reference in a new sibling workspace.

        Parameters
        ----------
        destination: str | pathlib.Path | None, optional
            New sibling directory, which must not exist. Defaults to a
            sibling with the suffix ``_replay``.
        progress: ProgressCallback | None, optional
            Called before each operation with index, total, and the
            original TimelineOperation. Defaults to None.
        interaction_policy: str, optional
            Strict or diagnostic local-model interaction policy. Use run_replay
            for a durable diagnostic execution receipt. Defaults to
            ``"strict"``.

        Returns
        -------
        ReplayResult
            Reproduced workspace, identity mappings and observed differences.

        Notes
        -----
        Runs ordinary KíLín operations and models. Current inherited
        defaults are not replaced with historical values. Divergence raises
        ReplayError and leaves the partial workspace available for inspection.

        """
        return replay(self, destination, progress=progress,
                      interaction_policy=interaction_policy)

    def run_replay(
        self, destination: str | Path | None = None, *,
        existing_replay: str = "retain",
        archive_directory: str | Path | None = None,
        progress: ProgressCallback | None = None,
        interaction_policy: str = "strict",
    ) -> ManagedReplay:
        """Manage a fresh or retained replay with explicit provenance.

        Parameters
        ----------
        destination: str | pathlib.Path | None, optional
            Separate sibling replay workspace; defaults to the usual name.
        existing_replay: str, optional
            Retain (default), archive, or reject an existing replay using
            the corresponding lowercase policy string.
        archive_directory: str | pathlib.Path | None, optional
            Separate archive root outside workspace discovery. Defaults to
            ``_replay_archive`` beside the discovery directory.
        progress: ProgressCallback | None, optional
            Progress callback for a new replay. Defaults to None.
        interaction_policy: str, optional
            Strict (default), or diagnostic local-model plan continuation
            and renamed-option matching. Diagnostic runs are not strict
            regression passes.

        Returns
        -------
        ManagedReplay
            Actual action outcome including archived workspace and receipt.

        """
        return run_replay(self, destination, existing_replay=existing_replay,
                          archive_directory=archive_directory,
                          progress=progress,
                          interaction_policy=interaction_policy)

    def repeat_question(
        self, number: int, *, interaction_policy: str = "diagnostic",
    ) -> QuestionRepeat:
        """Ask one recorded question again, with the state it had then.

        Parameters
        ----------
        number: int
            Chronological number of the question, from 1.
        interaction_policy: str, optional
            Diagnostic by default, so that a changed plan of a tool is
            reported as a difference. See ``replay``.

        Returns
        -------
        QuestionRepeat
            Both answers and the first difference, or why the question
            cannot be asked by itself.

        """
        return repeat_question(self, number,
                               interaction_policy=interaction_policy)

    def repeat_questions(
        self, numbers: Iterable[int] | None = None, *,
        interaction_policy: str = "diagnostic",
        progress: Callable[[QuestionRepeat], None] | None = None,
    ) -> tuple[QuestionRepeat, ...]:
        """Ask some or all recorded questions again, each by itself.

        Parameters
        ----------
        numbers: Iterable[int] | None, optional
            Chronological numbers of the questions, from 1. Defaults to
            None, for all of them.
        interaction_policy: str, optional
            Diagnostic by default. See ``repeat_question``.
        progress: Callable[[QuestionRepeat], None] | None, optional
            Called with each outcome as soon as it is known. Defaults to
            None.

        Returns
        -------
        tuple[QuestionRepeat, ...]
            One outcome for each question.

        Notes
        -----
        Runs ordinary KíLín operations and models in temporary copies. A
        question whose sources changed later is refused. The complete
        replay remains the test that decides, because only it shows what
        a changed answer does to the questions after it.

        """
        return repeat_questions(self, numbers,
                                interaction_policy=interaction_policy,
                                progress=progress)

    def compare(
        self, destination: str | Path | None = None, *,
        embedding_model: str | None = None,
        embedding_backend: str = "auto",
        embedding_revision: str | None = None,
    ) -> Comparison:
        """Compare an existing replay without re-executing either workspace.

        Parameters
        ----------
        destination: str | pathlib.Path | None, optional
            Existing sibling replay workspace, defaulting to the usual name.
        embedding_model: str | None, optional
            Explicit local or cached evaluation embedding model. Defaults to
            None, so deterministic metrics do not require model inference.
        embedding_backend: str, optional
            Evaluation backend preference. Defaults to ``"auto"``.
        embedding_revision: str | None, optional
            Evaluation model revision. Defaults to None.

        Returns
        -------
        Comparison
            Fresh validation, alignment and quantitative comparison snapshot.

        Notes
        -----
        Both closed recordings are read independently. No in-memory replay
        result or previous report is required. Optional embedding evaluation
        uses the same model instance on both sides without downloads.

        """
        return compare(self, destination, embedding_model=embedding_model,
                       embedding_backend=embedding_backend,
                       embedding_revision=embedding_revision)
