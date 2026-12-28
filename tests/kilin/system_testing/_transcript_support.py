"""Build small recorded projects for the tests of the transcripts.

Conversations are written with KíLín's own store and trace logger, so the
tests read the same file format as real workspaces. No model is used.

"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from kilin.conversations import ConversationInfo, ConversationStore
from kilin.rag import ConversationTurn
from kilin.trace_logging import TraceConfig, TraceLogger


STEM = "900_demo"
PROFILE = """[project]
type_id = literature
source = sources

[models]
backend = mlx
chat_mlx = Qwen/Qwen3-8B-MLX-4bit

[metadata]
created_with_kilin = 0.1.0b2
"""


def evidence(citation: int, path: str, start: int, end: int,
             **values: object) -> dict:
    """Build one saved evidence record of a passage in a text file.

    Parameters
    ----------
    citation: int
        Citation number shown in the answer.
    path: str
        Path inside the sources.
    start: int
        First line of the passage.
    end: int
        Last line of the passage.
    **values: object
        Further or other fields of the record.

    Returns
    -------
    dict
        Record in the saved conversation format.

    """

    return {"citation": citation, "path": path, "start_line": start,
            "end_line": end, "symbol": None, "text": "Passage.",
            "cell": None, "context_role": None, **values}


def turn(minute: int, question: str, answer: str,
         passages: tuple | list = (), **parameters: object
         ) -> ConversationTurn:
    """Build one completed turn.

    Parameters
    ----------
    minute: int
        Minute of the fixed time stamp, which orders the turns.
    question: str
        Saved question.
    answer: str
        Saved answer.
    passages: tuple | list, optional
        Evidence records. Defaults to none.
    **parameters: object
        Saved parameters; the intent defaults to ``question_answering``.

    Returns
    -------
    ConversationTurn
        Turn that ``save`` can write.

    """

    parameters.setdefault("intent", "question_answering")
    return ConversationTurn(
        timestamp=f"2026-12-01T10:{minute:02d}:00+00:00",
        question=question, answer=answer, evidence=tuple(passages),
        parameters=parameters,
    )


def save(store: ConversationStore, conversation: ConversationInfo,
         turns: list[ConversationTurn]) -> None:
    """Write complete turns into a conversation file.

    Parameters
    ----------
    store: ConversationStore
        Store of the project.
    conversation: ConversationInfo
        Conversation to write.
    turns: list[ConversationTurn]
        Its turns in order.

    """

    path = store.state_path(conversation)
    logger = TraceLogger(TraceConfig(enabled=True, output_path=path),
                         default_directory=path.parent)
    try:
        logger.update_conversation({
            "system_prompt": "Test prompt.",
            "turns": [{**asdict(t), "evidence": list(t.evidence)}
                      for t in turns],
        })
    finally:
        logger.close()


class TranscriptRepository(unittest.TestCase):
    """A test repository with one recorded experiment and its recipe.

    The reference has four turns: two in the main chat, one in a branch of it
    and one in a deleted chat.

    """

    def setUp(self) -> None:
        """Create the repository in a temporary folder."""

        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.workspaces = self.root / "workspaces"
        self.original = self.workspaces / f"{STEM}_original"
        self.replay = self.workspaces / f"{STEM}_replay"
        self.recipe = self.workspaces / f"{STEM}_generator.ipynb"
        self.page = self.root / "transcripts" / f"{STEM}.md"
        self.index = self.page.with_name("README.md")
        self.overview = self.page.with_name("COMMENTS.md")
        (self.original / "indexes").mkdir(parents=True)
        (self.original / "profile.ini").write_text(PROFILE, encoding="utf-8")
        store = ConversationStore(self.original)
        main = store.create()
        store.rename(main.conversation_id, "Main chat")
        self.first = self.cited_turn()
        second = turn(1, "Generated question 1", "Uncited answer.",
                      [evidence(1, "notes.md", 1, 4)],
                      tool={"name": "find_fact"})
        save(store, main, [self.first, second])
        branch = store.create(branch_from=main.conversation_id, turn_count=1)
        store.rename(branch.conversation_id, "Branch")
        third = turn(2, "And the alternative?", "## Heading\n\nMethod B.")
        save(store, branch, [self.first, third])
        scratch = store.create()
        save(store, scratch, [turn(3, "Discarded?", "Yes.")])
        store.archive(scratch.conversation_id)
        self.write_recipe(
            'r.ask("Q01", "Which method "\n',
            '      "is used?")\n',
            'for i in range(1):\n',
            '    r.ask(f"Q0{i + 2}", f"Generated question {i + 1}")\n',
            'r.ask("Q03", "And the alternative?")\n',
        )

    @staticmethod
    def cited_turn() -> ConversationTurn:
        """Build the first turn, which cites one of two passages.

        Returns
        -------
        ConversationTurn
            A new turn with the same content each time.

        """

        return turn(
            0, "Which method is used?", "Method A [1].",
            [evidence(1, "paper.pdf", 3, 9), evidence(1, "paper.pdf", 3, 9),
             evidence(2, "notes.md", 1, 1)],
            model_summary="Model: test (T=0.0)", finish_reason="stop",
        )

    def write_recipe(self, *lines: str) -> None:
        """Write the recipe notebook with one code cell.

        Parameters
        ----------
        *lines: str
            Source lines of the cell.

        """

        self.recipe.write_text(json.dumps({"cells": [
            {"cell_type": "markdown", "source": ["# Recipe"]},
            {"cell_type": "code", "source": list(lines)},
        ]}), encoding="utf-8")

    def add_replay(self, *turns: ConversationTurn) -> None:
        """Create a replay whose turns partly differ from the reference.

        Parameters
        ----------
        *turns: ConversationTurn
            Turns of its only chat. Without any, the first turn is the same
            and the second has another answer and tool.

        """

        (self.replay / "indexes").mkdir(parents=True)
        store = ConversationStore(self.replay)
        main = store.create()
        store.rename(main.conversation_id, "Main chat")
        save(store, main, list(turns) or [
            self.cited_turn(),
            turn(1, "Generated question 1", "Uncited answer, revised.",
                 [evidence(1, "notes.md", 1, 4)],
                 tool={"name": "show_source"}),
        ])

    def write_report(self, name: str, data: object) -> None:
        """Write one JSON report beside the workspaces.

        Parameters
        ----------
        name: str
            File name.
        data: object
            JSON content.

        """

        (self.workspaces / name).write_text(json.dumps(data),
                                            encoding="utf-8")
