"""Provide a synthetic paper, its references and runs of the tool.

The full runs of the reference check, and the tests of recovery after
failed calls, use the same citation and bibliography examples.

"""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from kilin.tools import reference_check as tool
from kilin.tools._contract import ToolRequest
from tests.kilin.tools._shared._support import bind_sources, chunk


PAPER = """Introduction
Brain networks can be analysed with graph theory [1]. Software such as
BRAPH implements these measures [2, 3]. Deep learning helps too [4].
Methods
We followed the protocol of [2].
References
1. Sporns, O. The human connectome: a structural description. PLoS
Comput. Biol. 1, e42 (2005).
2. Mijalkov, M. et al. BRAPH: A graph theory software for the analysis of
brain connectivity. PLoS ONE 12, e0178798 (2017).
3. Chang, Y.-W. et al. BRAPH 2: a flexible, open-source framework for
network analyses in neurosciences. bioRxiv (2025).
4. LeCun, Y., Bengio, Y. & Hinton, G. Deep learning. Nature 521,
436–444 (2015).
5. Never, C. A reference the text does not cite at all. Cell 1, 2 (2020).
"""


BRAPH = """BRAPH: A graph theory software for the analysis of brain
connectivity
Mite Mijalkov, Ehsan Kakaei, Joana B. Pereira
Abstract. Graph theory ...
"""


# Another version of the cited preprint: same title and server, another
# first author, so it is only probable.
BRAPH2 = """bioRxiv preprint
BRAPH 2: A flexible, open-source framework for network analyses
in neurosciences
Iok-ui Tiunn, Blanca Zufiria-Gerboles
"""


class ReferenceCheckFixture(unittest.TestCase):
    """Run the tool on a small Markdown project with a stand-in model."""

    def setUp(self) -> None:
        self.folder = TemporaryDirectory()
        self.root = Path(self.folder.name)
        self.chunks = [
            chunk("p1", PAPER, path="paper.md"),
            chunk("b1", BRAPH, path="braph.md"),
            chunk("c1", BRAPH2, path="braph2.md"),
        ]

    def tearDown(self) -> None:
        self.folder.cleanup()

    def _run(
        self, chosen: object, choice: str = "continue",
        question: str = "check the references of paper.md",
        interactive: bool = True, choose: object = None,
        ask: object = None, model_attempt_count: object = None,
        **settings: object
    ) -> tuple[object, SimpleNamespace]:
        def ask_model(system: str, prompt: str, tokens: int) -> str:
            # Reference [2] is quoted from its file; [3] is called
            # contradicted without a quote.
            if "reference [2]" in prompt:
                return (
                    "VERDICT: partly supported\nQUOTE: Mite Mijalkov, Ehsan "
                    "Kakaei, Joana B. Pereira\nCOMMENT: Names the authors."
                )
            return "VERDICT: contradicted\nQUOTE: NONE\nCOMMENT: Disagrees."

        context = SimpleNamespace(
            project_root=self.root, chunks=self.chunks,
            progress=Mock(), done=Mock(), choose=choose,
            rank=Mock(side_effect=lambda text: [
                SimpleNamespace(chunk=c) for c in self.chunks
            ]),
            ask_model=Mock(side_effect=ask or ask_model),
            model_attempt_count=model_attempt_count,
            confirm=Mock(return_value=choice),
            trace=SimpleNamespace(emit=Mock()), trace_turn_id=None,
        )
        bind_sources(context)
        request = ToolRequest(question, question)
        if not interactive:
            context.confirm = None
        values = {"max_listed": 1, "confirmation": "always", **settings}
        with patch(
            "kilin.tools.reference_check.tool.choose_document",
            return_value=chosen,
        ):
            return tool.run(
                tool.ReferenceCheckSettings(**values), request, context
            ), context

    def _run_with_choice(
        self, choose: object, question: str, **settings: object
    ) -> tuple[object, SimpleNamespace]:
        """Run with a ``choose`` callback for the reference-list choice."""

        return self._run(
            (Path("paper.md"), "named", False), question=question,
            choose=choose, **settings,
        )

    def _run_model(
        self, ask_model: object, **settings: object
    ) -> tuple[object, SimpleNamespace]:
        """Run on paper.md with another fake answering model."""

        return self._run(
            (Path("paper.md"), "named", False), ask=ask_model, **settings
        )
