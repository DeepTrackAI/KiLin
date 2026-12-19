"""Bind trusted tool services to a single accepted source generation.

A tool can use several policies, for example one citing document and a
separate set of candidate publications. Resolve every view against one
frozen semantic and physical state. Reuse query embeddings across views,
without scoring excluded passages, and return verified bytes rather than
paths that could be reopened after their content changed.

Key Features
------------
- Lazy operation capture only for tools requesting scoped services.
- Exact membership and generation validation for every bound service.
- Independent policy views and shared query vectors within one tool run.

Module Structure
----------------
- ``ToolSourceHost``: capture and bind source services for one tool run.

Examples
--------
>>> from kilin._tool_sources import ToolSourceHost
>>> callable(ToolSourceHost.bind)
True

"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING

from kilin.retrievals._scope import rank_members
from kilin.retrievals.requests import RetrievalRequest, RetrievalResult
from kilin.source_views import (
    SourcePolicy, SourceScope, SourceView, SourceViewConflict,
    read_source_bytes, resolve_source_view,
)
from kilin.tools._contract import ToolSourceServices
from kilin.trace_logging import NullTraceLogger

if TYPE_CHECKING:
    from kilin._document_resolution import DocumentResolution
    from kilin.rag import RAGSession
    from kilin.sources import SourceFile

__all__ = []


class ToolSourceHost:
    """Capture and serve source views for one trusted tool operation.

    Parameters
    ----------
    session: RAGSession
        Prepared session owning the physical indexes and accepted project.
    turn_id: str | None
        Active turn identifier for retrieval and view diagnostics.

    """

    def __init__(self, session: RAGSession, turn_id: str | None) -> None:
        """Defer inspection until the first scoped service is requested.

        Parameters
        ----------
        session: RAGSession
            Prepared session owning accepted metadata and indexes.
        turn_id: str | None
            Active trace turn identifier.

        """
        self._session = session
        self._turn_id = turn_id
        self._state = None
        self.resolution = None
        self._services = {}
        self._vectors: dict[str, list[float]] = {}

    @property
    def bound(self) -> bool:
        """Whether the tool has captured a scoped source operation."""
        return self._state is not None

    def validate(self) -> None:
        """Reject any change to a captured operation before using results.

        Raises
        ------
        SourceViewConflict
            If the accepted semantic or physical state no longer agrees.

        """
        if getattr(self._session, "_source_snapshot", None) is not None:
            self._session._validate_frozen_sources()
        if self._state is not None:
            current = self._session._source_operation_state()
            if current != self._state:
                raise SourceViewConflict(
                    "Tool source operation changed; restart it."
                )

    def discover(
        self, policy: SourcePolicy,
    ) -> tuple[SourceView, tuple[Path, ...],
               Mapping[Path, Mapping[str, str]]]:
        """Expose identifying metadata without binding passage services.

        Parameters
        ----------
        policy: SourcePolicy
            Accepted purpose and role restrictions for target discovery.

        Returns
        -------
        tuple
            The policy view, selected and known inactive path identities,
            and accepted identifying metadata. No ranked passages or raw
            source bytes are opened by this discovery call.

        """
        if self._state is None:
            self._state = self._session._source_operation_state()
        else:
            self.validate()
        inspection, inventory = self._state
        view = resolve_source_view(inspection, inventory, policy)
        known = tuple(dict.fromkeys((*inventory.selected, *(
            Path(item.path) for item in inspection.inactive_files
        ))))
        metadata_view = resolve_source_view(
            inspection, inventory, SourcePolicy(),
        )
        return view, known, self._session._card_metadata(view=metadata_view)

    def record_resolution(self, decision: DocumentResolution) -> None:
        """Record operands, not authority to reuse historical evidence.

        Parameters
        ----------
        decision: DocumentResolution
            Documentary interpretation, including negative outcomes.

        """
        if self._state is None:
            self.discover(SourcePolicy())
        inspection, inventory = self._state
        view = resolve_source_view(inspection, inventory, SourcePolicy())
        self.resolution = decision.record(
            revision=view.operation.revision,
            index_generation=inventory.index_generation,
        )
        getattr(self._session, "trace", NullTraceLogger()).emit(
            "tool.document_resolution", component="tool",
            data=self.resolution, turn_id=self._turn_id,
        )

    def bind(
        self, policy: SourcePolicy, scope: SourceScope,
    ) -> ToolSourceServices:
        """Resolve and bind a policy against the operation's frozen state.

        Parameters
        ----------
        policy: SourcePolicy
            Requested role, relation and purpose constraints.
        scope: SourceScope
            Explicit scope and canonical operands.

        Returns
        -------
        ToolSourceServices
            Immutable view and original physical services for its members.

        """
        if self._state is None:
            self._state = self._session._source_operation_state()
        else:
            self.validate()
        inspection, inventory = self._state
        if not inspection.binding_matches:
            raise SourceViewConflict(
                "Source root does not match the project sources directory."
            )
        # Resolve before caching: native Path equality must not authorize
        # differently spelled operands on Windows.
        view = resolve_source_view(inspection, inventory, policy, scope)
        key = (policy, scope.mode, tuple(p.as_posix() for p in scope.paths))
        if key not in self._services:
            self._services[key] = self._bind_view(view)
            getattr(self._session, "trace", NullTraceLogger()).emit(
                "tool.source_view.resolved", component="tool",
                data={
                    "revision": view.operation.revision,
                    "manifest_sha256": view.operation.manifest_sha256,
                    "index_generation": inventory.index_generation,
                    "policy": asdict(policy),
                    "scope_mode": scope.mode,
                    "scope_operands": list(scope.paths),
                    "targets": list(view.targets),
                    "candidates": list(view.candidates),
                    "evidence": list(view.evidence),
                    "lookup": list(view.lookup),
                    "groups": [asdict(group) for group in view.groups],
                }, turn_id=self._turn_id,
            )
        return self._services[key]

    def _bind_view(self, view: SourceView) -> ToolSourceServices:
        """Construct callbacks that cannot widen the captured membership.

        Parameters
        ----------
        view: SourceView
            Validated immutable view of the captured state.

        Returns
        -------
        ToolSourceServices
            Bound original passage, file, ranking and retrieval services.

        """
        session = self._session
        raw = view.operation.policy.purpose == "raw"
        allowed = frozenset() if raw else frozenset(rank_members(view))
        names = {path.as_posix() for path in allowed}
        chunks = tuple(chunk for chunk in session.chunks
                       if chunk.path.as_posix() in names)
        if getattr(session, "_source_snapshot", None) is not None:
            session._verify_source_paths(chunk.path for chunk in chunks)
        candidates = {path.as_posix() for path in view.candidates}
        scope = view.operation.scope

        def rank(text: str) -> list:
            """Rank authorized passages using this operation's query cache.

            Parameters
            ----------
            text: str
                Query to rank.

            """
            self.validate()
            if raw:
                raise ValueError("Raw-file views cannot rank passages.")
            result = session._rank_everything(
                text, self._turn_id, allowed=allowed,
                _query_vectors=self._vectors,
            )
            self.validate()
            return result

        def retrieve(request: RetrievalRequest) -> RetrievalResult:
            """Require the exact bound view and scope for bounded retrieval.

            Parameters
            ----------
            request: RetrievalRequest
                Bounded retrieval request for this view.

            """
            self.validate()
            if not isinstance(request, RetrievalRequest):
                raise TypeError("Expected a RetrievalRequest.")
            if raw:
                raise ValueError("Raw-file views cannot retrieve passages.")
            if (request.scope_mode != scope.mode
                    or tuple(p.as_posix() for p in request.scope)
                    != tuple(p.as_posix() for p in scope.paths)
                    or (request.view is not None and request.view != view)):
                raise ValueError("Request differs from the bound source view.")
            result = session._retrieve_for_tool(
                replace(request, view=view), self._turn_id,
                _query_vectors=self._vectors,
            )
            self.validate()
            return result

        def card(path: Path) -> dict[str, str] | None:
            """Expose cards only for eligible independent candidates.

            Parameters
            ----------
            path: pathlib.Path
                Exact independent candidate.

            """
            self.validate()
            if path.as_posix() not in candidates:
                raise SourceViewConflict("Card is outside the source view.")
            fields = session._card_fields(path)
            if (fields is not None
                    and getattr(session, "_source_snapshot", None)
                    is not None):
                session._verify_source_paths((path,))
            return fields

        def read_bytes(path: Path) -> bytes:
            """Return verified bytes of an authorized physical member.

            Parameters
            ----------
            path: pathlib.Path
                Exact authorized physical member.

            """
            self.validate()
            data = read_source_bytes(
                session.project.root, session.project.source, view, path,
            )
            self.validate()
            return data

        def read_pdf_text(path: Path) -> SourceFile | None:
            """Read compatible cached extraction from an authorized PDF.

            Parameters
            ----------
            path: pathlib.Path
                Exact authorized physical PDF member.

            Returns
            -------
            SourceFile | None
                Indexed PDF text with provenance, or None for native-only
                extraction.

            """

            if path.suffix.lower() != ".pdf":
                raise ValueError("Cached PDF reads require a PDF source.")
            data = read_bytes(path)
            result = session._cached_pdf_source(
                path, sha256(data).hexdigest(),
            )
            self.validate()
            return result

        return ToolSourceServices(
            view, chunks, rank, retrieve, card, read_bytes, self.validate,
            read_pdf_text,
        )
