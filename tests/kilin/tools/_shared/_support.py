"""Small source objects and contexts for model-free tool tests.

Construct immutable in-memory source fragments with realistic provenance,
and light stand-ins for the context of a tool.

"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import MISSING, fields, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from kilin.chunking import Chunk
from kilin.retrievals.strategies.retrieval_hybrid import HybridResult
from kilin.sources.pdf_marks import MARKS_KIND, Mark, marks_text
from kilin.tools import ToolContext

__all__ = [
    "bind_sources", "chunk", "marks_chunk", "run_context", "tool_context",
]


def chunk(
    identifier: str, text: str, *, path: str = "paper.md",
    line: int = 1,
) -> Chunk:
    """Construct a minimal indexed source fragment.

    Parameters
    ----------
    identifier: str
        Identifier unique within the test.
    text: str
        Exact indexed text.
    path: str, optional
        Relative file path. Defaults to ``"paper.md"``.
    line: int, optional
        First source line. Defaults to ``1``.

    Returns
    -------
    Chunk
        Immutable source fragment.

    """

    return Chunk(
        identifier=identifier,
        path=Path(path),
        text=text,
        start_line=line,
        end_line=line + text.count("\n"),
        kind="markdown",
        symbol=None,
        section=None,
    )


def marks_chunk(identifier: str, text: str, *, path: str = "paper.md",
                line: int = 1) -> Chunk:
    """Construct the passage with what a publisher prints around a text.

    Parameters
    ----------
    identifier: str
        Identifier unique within the test.
    text: str
        What stands there.
    path: str, optional
        Relative file path. Defaults to ``"paper.md"``.
    line: int, optional
        Its line. Defaults to ``1``.

    Returns
    -------
    Chunk
        The passage with its label.

    """

    return replace(
        chunk(identifier, marks_text([Mark(text, (1, 2))]), path=path,
              line=line),
        kind=MARKS_KIND, section="Page 1",
    )


def tool_context(**values):
    """Return a light stand-in for a ``ToolContext``.

    Parameters
    ----------
    **values
        Fields that the test needs. Every other optional field has the
        default of ``ToolContext``; a required one is missing.

    Returns
    -------
    types.SimpleNamespace
        The context, whose fields the test may change.

    """
    defaults = {field.name: field.default for field in fields(ToolContext)
                if field.default is not MISSING}
    return SimpleNamespace(**defaults | values)


def run_context(chunks: Sequence[Chunk], **values):
    """Return a context in which a tool can run without a model.

    Messages and events go to mocks. The router model names nothing, a
    ranking has the order of the chunks, and nobody can be asked. The other
    models are missing: a test that expects their calls gives them.

    Parameters
    ----------
    chunks: Sequence[Chunk]
        The indexed passages, which are also the selected sources.
    **values
        Fields that the test needs otherwise.

    Returns
    -------
    types.SimpleNamespace
        The context with bound sources; see ``bind_sources`` for others.

    """
    context = tool_context(**{
        "chunks": list(chunks),
        "graph": SimpleNamespace(entities={}),
        "rank": lambda text: [
            HybridResult(1 / (60 + place), item, ("semantic",))
            for place, item in enumerate(chunks)
        ],
        "retrieval_count": 5,
        "ask_router": Mock(return_value="NONE"),
        "model_id": "model",
        "progress": Mock(),
        "done": Mock(),
        "confirm": None,
        "trace": SimpleNamespace(
            emit=Mock(), include_content=False,
            span=lambda *_, **__: nullcontext(),
        ),
        "trace_turn_id": None,
        "instruct": lambda system, **_: system,
        **values,
    })
    bind_sources(context)
    return context


def bind_sources(context, *, selected=None, links=(), roles=None):
    """Attach a model-free scoped service to a lightweight test context.

    Optional fields of ``ToolContext`` that the context does not have are
    added with their defaults.

    Parameters
    ----------
    context: object
        A context with ``chunks`` and ``rank``.
    selected: Iterable[pathlib.Path] | None, optional
        The selected files. Defaults to those of the chunks.
    links: Iterable[tuple[str, str, str]], optional
        Links between files: file, target and relation. Defaults to none.
    roles: Mapping[str, str] | None, optional
        Roles of files. Defaults to those of the literature type.

    Notes
    -----
    The views are those of the real resolver, for invented contents of the
    files. Tests that read files use a workspace on the disk.

    """
    from hashlib import sha256
    from kilin._source_manifest import (
        AcceptedOrganization, OrganizationIdentity, RelationKey,
        SourceManifest, SourceRelation, SourceRole,
    )
    from kilin._source_access import selected_source_file
    from kilin.project_type import project_type
    from kilin.source_manifest import (
        SourceManifestInspection, SourceManifestSnapshot,
    )
    from kilin.source_views import (
        SourceFileState, SourceInventory, resolve_source_view,
        read_source_bytes,
    )
    from kilin.retrievals._scope import rank_members
    from kilin.tools import ToolSourceServices

    paths = tuple(sorted(
        set(selected if selected is not None else
            (chunk.path for chunk in context.chunks)), key=Path.as_posix,
    ))
    indexed = {chunk.path for chunk in context.chunks}
    root = Path(getattr(context, "project_root", "/missing"))
    source = Path(getattr(context, "source_root", None) or root / "sources")
    states = []
    for path in paths:
        file = selected_source_file(root, source, path, paths)
        digest = sha256(file.read_bytes()).hexdigest() if file else None
        if digest is None and path in indexed:
            digest = "a" * 64
        states.append(SourceFileState(path, digest, path in indexed))
    inventory = SourceInventory(tuple(states), "b" * 64)
    declaration = project_type("literature").source_organization
    assignments = tuple(SourceRole(
        p.as_posix(), (roles or {}).get(p.as_posix(),
                                       declaration.default_role), "user",
    ) for p in paths)
    edges = tuple(SourceRelation(RelationKey(*link), "user") for link in links)
    manifest = SourceManifest(0, AcceptedOrganization(
        OrganizationIdentity("literature", "0.1.0", 1, "distribution",
                             "c" * 64), declaration, (),
    ), assignments, edges)
    inspection = SourceManifestInspection(
        SourceManifestSnapshot(manifest, "d" * 64),
        tuple(p.as_posix() for p in paths), assignments, edges, (), (), (),
    )

    def bind(policy, scope):
        view = resolve_source_view(inspection, inventory, policy, scope)
        names = set(rank_members(view)) if policy.purpose != "raw" else set()
        chunks = tuple(c for c in context.chunks if c.path in names)

        def rank(text):
            return [r for r in context.rank(text) if r.chunk.path in names]

        def retrieve(request):
            callback = getattr(context, "retrieve", None)
            if callback is None:
                raise RuntimeError("Scoped retrieval requires ToolContext.")
            return callback(request)

        def read(path):
            return read_source_bytes(root, source, view, path)

        card = getattr(context, "card", None)
        return ToolSourceServices(view, chunks, rank, retrieve,
                                  card or (lambda path: None), read,
                                  lambda: None)

    for name, value in vars(
        tool_context(ask_router=lambda *args: "ALL")
    ).items():
        if not hasattr(context, name):
            setattr(context, name, value)
    context.source_view = bind
    context.source_discovery = lambda policy: (
        resolve_source_view(inspection, inventory, policy), paths, {},
    )
