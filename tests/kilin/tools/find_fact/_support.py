"""Prepare a run of the fact search without a model.

The tests choose the quick answer, which reads the passages that contain
a term of the question or are ranked best for it.

"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import Mock

from kilin.retrievals.strategies.retrieval_hybrid import HybridResult
from kilin.tools._shared.planning import PLAN_CHOICE_QUICK
from tests.kilin.tools._shared._support import bind_sources


def _quick_context(passages, terms, links=(), selected=None):
    """Return tool services that choose the quick answer."""

    reply = json.dumps({"terms": list(terms)})
    context = SimpleNamespace(
        instruct=lambda system, **kwargs: system,
        chunks=passages,
        ask_router=Mock(return_value=reply),
        ask_check=None,
        rank=Mock(return_value=[
            HybridResult(1.0, passage, ("semantic",))
            for passage in reversed(passages)
        ]),
        retrieval_count=2,
        confirm=Mock(return_value=PLAN_CHOICE_QUICK),
        write=Mock(return_value=(
            'It is "implemented in MATLAB with C++" [1].'
        )),
        progress=Mock(),
        done=Mock(),
        trace=SimpleNamespace(emit=Mock(), include_content=True),
        trace_turn_id="test",
        model_id="fake",
    )
    bind_sources(context, links=links, selected=selected)
    return context
