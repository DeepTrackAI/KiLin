"""What must hold in this suite, whatever a model writes."""

from pathlib import Path

from kilin.system_testing.recorded_contracts import AnswerRules
from kilin.system_testing.source_contracts import SourceRules
from kilin.system_testing.suite import Suite

SUITE = Suite(
    Path(__file__).parent,
    # Files that the answer to a question may use, by its number.
    sources={"020_lab_notes": SourceRules(
        questions=2, scopes={1: ("note_april.md",)})},
    # There are no documents, so no answer may cite one.
    answers={"010_first_chat": AnswerRules(evidence=False)},
)
