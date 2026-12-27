"""Prepare a small project and a stand-in model for project reports.

The tests of the reports share the template, the documents, the replies
and the run. Those of the documents and of their notes share the way in
which passages become numbered documents.

"""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from kilin._instructions import InstructionContext
from kilin.source_views import SourceScope
from kilin.tools._contract import ToolRequest, require_source_services
from kilin.tools.project_summary import (
    ProjectSummarySettings,
    run,
    source_policies,
)
from kilin.tools.project_summary._documents import group_documents
from tests.kilin.tools._shared._support import bind_sources, chunk


LAB = """---
title: Lab Overview
description: What our papers say together.
max_words: 200
scope: project
---

# Headline (max 80 characters)

**Documents:** {documents}

## Themes (3-40 words)

The themes the documents share.

## Models (per document)

When: the document trains a deep-learning model.
Do: name the architecture (max 6 words).

## Datasets (per document, table)

When: the document uses a public dataset.
Do: | Dataset | Size |

## Start Here (1-2 items)

The best first reads, chosen from {key_documents}.
"""


PAPERS = {
    "a.md": "Paper A. We trained a U-Net on the public BBBC dataset of 40 "
            "images.",
    "b.md": "Paper B. A review of microscopy segmentation methods.",
    "c.md": "Paper C. We trained a ResNet classifier on private data.",
}


def _model(system: str, prompt: str, tokens: int | None) -> str:
    """Answer like a model, by the kind of prompt.

    Parameters
    ----------
    system: str
        The system prompt.
    prompt: str
        The user prompt.
    tokens: int | None
        Unused.

    Returns
    -------
    str
        Notes and checks for a document, a section, chosen numbers or a
        headline.

    """

    if "Document [1]" in prompt:
        return (
            "NOTE 1: Segments nuclei with deep learning.\n"
            "CHECK A: YES\nQUOTE A: trained a U-Net\nENTRY A: U-Net\n"
            "CHECK B: YES\nQUOTE B: the public BBBC dataset\n"
            "ENTRY B: BBBC | 40 images\n"
        )
    if "Document [2]" in prompt:
        return (
            "NOTE 1: Reviews segmentation methods.\n"
            "CHECK A: NO\nQUOTE A: A review\nCHECK B: NO\nQUOTE B: x\n"
        )
    if "Document [3]" in prompt:
        return (
            "NOTE 1: Classifies cells.\n"
            "CHECK A: YES\nQUOTE A: we trained a transformer\n"
            "ENTRY A: Transformer\nCHECK B: NO\nQUOTE B: private data\n"
        )
    if "Condense" in prompt:
        return "Deep learning for nuclei [1, 3]. Reviews [2]."
    if "NUMBERS" in prompt:
        return "NUMBERS: 2"
    if "Write the headline" in prompt:
        return "Deep learning dominates our microscopy papers."
    return "## Themes\n\nDeep learning for nuclei and cells [1, 3], " \
        "reviewed in [2]."


def _documents(chunks, card=None, scope=SourceScope()):
    """Bind the current report policy to model-free source fixtures."""

    context = SimpleNamespace(chunks=chunks, card=card)
    bind_sources(context)
    policy = source_policies(ProjectSummarySettings())[0]
    services = require_source_services(context, policy, scope)
    return group_documents(services, card_limit=len(chunks))


class ProjectReportFixture(unittest.TestCase):
    """Prepare a project with three documents and one template."""

    def setUp(self) -> None:
        self.folder = TemporaryDirectory()
        self.root = Path(self.folder.name)
        self.templates = self.root / "templates/project_summary"
        self.templates.mkdir(parents=True)
        (self.templates / "lab_overview.md").write_text(LAB)
        self.chunks = [
            chunk(name[0], text, path=name) for name, text in PAPERS.items()
        ]

    def tearDown(self) -> None:
        self.folder.cleanup()

    def _run(self, question="write a lab overview of the project",
             model=_model, confirm=None, choose=None, links=(),
             roles=None, selected=None, instructions=None, **settings):
        context = SimpleNamespace(
            instruct=(instructions or InstructionContext()).compose,
            project_root=self.root, chunks=self.chunks, progress=Mock(),
            done=Mock(), trace=SimpleNamespace(emit=Mock()),
            trace_turn_id=None, ask_model=Mock(side_effect=model),
            confirm=confirm, choose=choose,
            card=lambda path: {"title": "Study A"} if path.name == "a.md"
            else None,
        )
        bind_sources(context, links=links, roles=roles, selected=selected)
        values = {"confirmation": "never", **settings}
        result = run(ProjectSummarySettings(**values),
                     ToolRequest(question, question), context)
        return result, context
