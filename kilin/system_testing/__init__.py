"""Expose the KíLín system-testing inspection, replay and comparison API.

Key Features
------------
- Reference workspace validation and chronological operation inspection.
- Model-independent, read-only checks of current-format recordings.
- Independent reproduction of validated workspace histories.
- Repetition of single recorded questions with the state they had then.
- Independent quantitative comparison of original and replayed workspaces.
- Recipe-driven reference generation and reproducible batch reporting.
- Readable transcripts and self-contained bundles of test runs.

Module Structure
----------------
- ``Experiment``: reference experiment entry point.
- ``TraceEvent``, ``TimelineOperation``: decoded history records.
- ``ValidationIssue``, ``ValidationReport``, ``InvalidRecordingError``:
  structured diagnostics and rejection of invalid reference recordings.
- ``ReplayResult``, ``ReplayDifference``, ``ReplayError``: replay outcomes.
- ``QuestionRepeat``: outcome of one question that was asked again.
- ``Comparison``: structured observations and saved reports.
- ``ManagedReplay``: retained or fresh replay outcome and provenance.
- ``receipt_path``, ``publish_receipt``, ``inspect_receipt``: the receipt that
  tells whether a reference is as it was published.
- ``execution_provenance``: the receipt that a managed replay leaves.
- ``generation``, ``batch``, ``analysis``, ``sweep``: optional system-testing
  workflows, imported explicitly when needed.
- ``transcripts``, ``transcript_comments``, ``source_identity``,
  ``run_bundle``: what a test suite needs to show, discuss and archive its
  runs, also imported explicitly.
- ``suite``, ``suite_run``, ``isolation``, ``check``, ``clearing``,
  ``transcript_review``: a whole suite, as its notebooks use it.
- ``recipes``, ``recipe_support``, ``source_contracts``,
  ``recorded_contracts``, ``baseline``: how references are recorded and what
  must hold for them.

Examples
--------
>>> from kilin.system_testing import Experiment
>>> # Experiment("workspaces/010_original").validate()

"""

from .comparison import Comparison
from .experiment import Experiment
from .questions import QuestionRepeat
from .replay import ReplayDifference, ReplayError, ReplayResult
from .reference import inspect_receipt, publish_receipt, receipt_path
from .replay_management import ManagedReplay, execution_provenance
from .timeline import TimelineOperation
from .traces import TraceEvent, ValidationIssue
from .validation import InvalidRecordingError, ValidationReport

__all__ = [
    "Experiment",
    "Comparison",
    "TraceEvent",
    "TimelineOperation",
    "ValidationIssue",
    "ValidationReport",
    "InvalidRecordingError",
    "ReplayDifference",
    "ReplayError",
    "ReplayResult",
    "QuestionRepeat",
    "ManagedReplay",
    "receipt_path",
    "publish_receipt",
    "inspect_receipt",
    "execution_provenance",
]
