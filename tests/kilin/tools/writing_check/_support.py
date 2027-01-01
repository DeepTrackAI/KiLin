"""Prepare a LaTeX draft and a stand-in model for writing checks.

The tests of the full runs share the draft, the replies and the run.

"""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from kilin.tools import writing_check as tool
from kilin.tools._contract import ToolRequest
from tests.kilin.tools._shared._support import bind_sources, chunk


DRAFT = r"""\documentclass{article}
\begin{document}
\section{Introduction}
Single-particle tracking (SPT) reveals the the diffusion of molecules.
\section{Methods}
We tracks particles in order to estimate diffusion \cite{a}.

The SPT data set was analysed with a novel pipeline.
\section{Results}
The dataset showed that the dataset is large.
\end{document}
"""


def _model(system: str, prompt: str, tokens: int | None) -> str:
    """Answer like a model: a brief, rewrites, or a paragraph's changes."""
    if "rewrite text" in system:
        return (
            "OPTION: We tracked particles to estimate diffusion [cite].\n"
            "OPTION: We tracked particles in order to...\n"
            "OPTION: We tracked particles with remarkable new hardware to "
            "estimate diffusion [cite].\n"
        )
    if "describe documents" in system:
        return "A biophysics article on particle tracking."
    checked = '"""\nWe tracks' in prompt  # The paragraph, not context.
    if checked and "Find the grammar errors" in prompt:
        return ("ORIGINAL: We tracks\nSUGGESTION: We tracked\n"
                "REASON: agreement\n")
    if checked:
        return ("ORIGINAL: in order to estimate\nSUGGESTION: to estimate\n"
                "REASON: concise\nORIGINAL: particles\nSUGGESTION: 12 "
                "particles\nREASON: invented\n")
    return "NONE"


class WritingCheckFixture(unittest.TestCase):
    """Prepare a project with one LaTeX draft."""

    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "sources").mkdir()
        (self.root / "sources" / "draft.tex").write_text(
            DRAFT, encoding="utf-8"
        )

    def _context(self, choice: str = "continue", **extra) -> SimpleNamespace:
        values = dict(
            instruct=lambda system: system,
            project_root=self.root,
            source_root=self.root / "sources",
            chunks=[chunk("d1", DRAFT, path="draft.tex")],
            source_files=lambda: {Path("draft.tex"): len(DRAFT)},
            rank=lambda text: [],
            retrieval_count=5,
            progress=Mock(), done=Mock(),
            ask_model=Mock(side_effect=_model),
            ask_router=Mock(return_value="NONE"),
            confirm=Mock(return_value=choice),
            choose=None,
            trace=SimpleNamespace(emit=Mock()), trace_turn_id=None,
            card=None,
        )
        values.update(extra)
        context = SimpleNamespace(**values)
        bind_sources(context, selected=context.source_files())
        return context

    def _run(self, question: str, context=None, earlier=(), **settings):
        context = context or self._context()
        request = ToolRequest(question, question, earlier=earlier)
        return tool.run(
            tool.WritingCheckSettings(**settings), request, context
        ), context

    def _check_file(self, name: str, text: str, question: str = "{name}",
                    **settings):
        """Check the grammar of another file, or of a part of it."""
        (self.root / "sources" / name).write_text(text, encoding="utf-8")
        context = self._context(
            chunks=[chunk("f1", text, path=name)],
            source_files=lambda: {Path(name): len(text)},
            card=Mock(return_value={"title": "A text"}),
        )
        result, _ = self._run(
            f"Check the grammar of {question.format(name=name)}", context,
            level="grammar", **settings)
        report = self.root / "outputs" / f"{Path(name).stem}_writing_check.md"
        return result, (
            report.read_text(encoding="utf-8") if report.exists() else "")
