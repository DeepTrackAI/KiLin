"""Plan source-ordered reading of one authorized logical document.

A document can consist of several files, such as a paper with its
supplement. The host knows these relations; this module chooses the main
file, the anchor, and puts the passages of all files in reading order.

Key Features
------------

- One aggregate reading plan and explicit per-member coverage.
- Separate physical-file lookup for an explicitly named dependent file.
- No directory scans, graph traversal or independent index construction.

Module Structure
----------------

- ``GroupReading``: chosen anchor, physical passages and member coverage.
- ``choose_group`` and ``bind_group``: choose a document with the linked
  files that belong to it, or read them for a document already chosen.
- ``group_passages``: the passages of every document with its linked files.
- ``why_unavailable``: words for the reason that a file cannot be read.
- ``role_fields`` and ``reading_policy``: check the settings that name roles
  and relations of files, and build the policy for reading from them.

Examples
--------
>>> from kilin.tools._shared.group_reading import reading_policy
>>> reading_policy((), (), ()).related_evidence
()

"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from kilin._document_resolution import DocumentResolution, resolve_documents
from kilin.chunking import Chunk
from kilin.languages import MESSAGES
from kilin.source_eligibility import document_candidate
from kilin.source_views import SourcePolicy, SourceScope, UnavailableMember
from kilin.sources.pdf_marks import authors_passages
from kilin.tools import (
    ToolContext, ToolRequest, ToolSourceServices, check_source_ids,
    require_source_services,
)
from .choose_document import choose_document
from .document_notes import plan_parts
from .planning import number_of
from .search_sources import discover_documents, record_resolution

__all__ = [
    "GroupReading", "bind_group", "choose_group", "group_passages",
    "reading_policy", "role_fields", "why_unavailable",
]

_TEXTS: Final = MESSAGES.incomplete_answers


def role_fields(
    data: dict, where: str, defaults: object, *names: str,
) -> dict[str, tuple[str, ...]]:
    """Check the settings of a tool that name roles and relations of files.

    Parameters
    ----------
    data: dict
        Tool settings.
    where: str
        Location for errors.
    defaults: object
        The settings of the tool with their defaults.
    *names: str
        The settings to check, such as ``"target_roles"``.

    Returns
    -------
    dict[str, tuple[str, ...]]
        The value of each setting by its name.

    Raises
    ------
    ValueError
        If a setting is not a list of different identifiers.

    """

    return {
        name: check_source_ids(where, data, name, getattr(defaults, name))
        for name in names
    }


def reading_policy(
    target_roles: tuple[str, ...], evidence_roles: tuple[str, ...],
    related_evidence: tuple[str, ...],
) -> SourcePolicy:
    """Construct the effective policy without enabling lookup expansion.

    Parameters
    ----------
    target_roles: tuple[str, ...]
        Accepted roles eligible as document anchors.
    evidence_roles: tuple[str, ...]
        Accepted roles eligible as supporting evidence.
    related_evidence: tuple[str, ...]
        Permitted direct evidence relationships.

    Returns
    -------
    SourcePolicy
        The policy; an empty tuple of roles does not restrict them.

    """

    return SourcePolicy(
        target_roles=target_roles or None,
        evidence_roles=evidence_roles or None,
        related_evidence=related_evidence,
    )


@dataclass(frozen=True, slots=True)
class GroupReading:
    """One selected anchor, with original passages ordered by member.

    Attributes
    ----------
    anchor: Path
        The chosen source or explicit output operand.
    chunks: tuple[Chunk, ...]
        Original passages, anchor first and other members in path order.
    members: tuple[Path, ...]
        Selected reading members, including those without indexed text.
    unavailable: tuple[UnavailableMember, ...]
        Missing or unresolved members reported by the host.
    reason: str
        How the anchor was selected.
    services: ToolSourceServices | None
        Bound generation; None only for the separate output operand.
    functions: tuple[str, ...]
        Explicit code-function selection within a physical file.

    """

    anchor: Path
    chunks: tuple[Chunk, ...]
    members: tuple[Path, ...]
    unavailable: tuple[UnavailableMember, ...]
    reason: str
    services: ToolSourceServices | None = None
    functions: tuple[str, ...] = ()

    def parts(self, limit: int, indices: Sequence[int] | None = None
              ) -> list[list[int]]:
        """Pack consecutive passages of each member without mixing files.

        Parameters
        ----------
        limit: int
            Estimated token target for each physical reading part.
        indices: Sequence[int] | None, optional
            Indices of the passages to include. Defaults to all.

        Returns
        -------
        list[list[int]]
            Passage indices of each part, file by file.

        """

        selected = list(range(len(self.chunks))) if indices is None else (
            sorted(set(indices))
        )
        parts = []
        for path in self.members:
            local = [i for i in selected if self.chunks[i].path == path]
            parts.extend([[local[i] for i in part] for part in plan_parts(
                [self.chunks[i] for i in local], limit
            )])
        return parts

    def coverage(self, read: Iterable[int]) -> list[dict[str, object]]:
        """Describe actual processed passages, not planned or ranked ones.

        Parameters
        ----------
        read: Iterable[int]
            Global indices of successfully processed passages.

        Returns
        -------
        list[dict[str, object]]
            Per file its path, whether it is the anchor, its passages, how
            many of them were read, why it is unavailable, and whether it
            was read completely.

        """

        indices = set(read)
        paths = tuple(dict.fromkeys((*self.members, *(
            item.path for item in self.unavailable
            if item.reason != "raw_unavailable"
        ))))
        result = []
        for path in paths:
            available = {i for i, c in enumerate(self.chunks)
                         if c.path == path}
            count = len(indices & available)
            reasons = [item.reason for item in self.unavailable
                       if item.path == path
                       and item.reason != "raw_unavailable"]
            result.append({
                "path": path.as_posix(), "anchor": path == self.anchor,
                "passages": len(available), "read": count,
                "unavailable": reasons,
                "complete": bool(available) and count == len(available)
                and not reasons,
            })
        return result

    def notice(self, read: Iterable[int]) -> str:
        """Say in an answer how much was read of each file.

        Parameters
        ----------
        read: Iterable[int]
            Global indices of successfully processed passages.

        Returns
        -------
        str
            How much of each file, and what that means if only a part was
            read; empty for a single file that was read completely.

        """

        rows = self.coverage(read)
        complete = all(row["complete"] for row in rows)
        if len(rows) == 1 and complete:
            return ""
        details = []
        for row in rows:
            path = row["path"]
            if not row["anchor"]:
                path = _TEXTS.LINKED_FILE.format(path=path)
            if row["unavailable"]:
                details.append(_TEXTS.FILE_UNAVAILABLE.format(
                    path=path, why=why_unavailable(row["unavailable"])))
            else:
                details.append(_TEXTS.PASSAGES_READ.format(
                    path=path, read=row["read"], passages=row["passages"]))
        text = _TEXTS.READING_COVERAGE.format(details="; ".join(details))
        if complete or not any(row["read"] for row in rows):
            return text
        return f"{text} {_TEXTS.PARTS_UNREAD}"

    def prompt_notice(self, read: Iterable[int]) -> str:
        """Say the same as ``notice`` in a prompt.

        Parameters
        ----------
        read: Iterable[int]
            Global indices of successfully processed passages.

        Returns
        -------
        str
            Two sentences; empty for a single file that was read completely.

        """

        rows = self.coverage(read)
        if len(rows) == 1 and rows[0]["complete"]:
            return ""
        details = "; ".join(
            f"{row['path']} "
            f"({'anchor' if row['anchor'] else 'related source'}): "
            f"{row['read']}/{row['passages']} indexed passages read"
            + (f"; {', '.join(row['unavailable'])}"
               if row["unavailable"] else "")
            for row in rows
        )
        return (f"Reading coverage: {details}. Unread or unavailable material "
                "is not negative evidence.")

    def files(self) -> str:
        """Name the files of the document in a plan.

        Returns
        -------
        str
            Each file with its number of passages, or why it cannot be read;
            empty for a document of one file, which the plan names anyway.

        """

        rows = self.coverage(())
        if len(rows) == 1:
            return ""
        return "Files: " + ", ".join(
            row["path"] + " (" + (
                why_unavailable(row["unavailable"])
                or number_of(row["passages"], "passage")
            ) + ")" for row in rows
        )

    def part_sources(
        self, parts: Sequence[Sequence[int]],
        notes: Sequence[tuple[int, list[str]]],
    ) -> str:
        """Label completed note blocks by their original physical source.

        Parameters
        ----------
        parts: Sequence[Sequence[int]]
            Planned passage indices in each reading part.
        notes: Sequence[tuple[int, list[str]]]
            Successfully processed part numbers and their notes.

        Returns
        -------
        str
            Lines for the prompt that writes the answer; empty for a
            document of one file.

        """

        if len(self.members) == 1:
            return ""
        lines = [f"Part {n}: {self.chunks[parts[n - 1][0]].path.as_posix()}"
                 for n, _ in notes]
        return "\n\nPhysical sources of notes:\n" + "\n".join(lines)

    def validate(self) -> None:
        """Reject stale source operations before publishing their results."""
        if self.services is not None:
            self.services.validate()


def why_unavailable(reasons: Iterable[str]) -> str:
    """Say why nothing of a file could be read.

    Parameters
    ----------
    reasons: Iterable[str]
        The reasons that ``UnavailableMember`` knows.

    Returns
    -------
    str
        For example "no searchable text"; empty without any reason.

    """

    return ", ".join(_TEXTS.WHY_UNAVAILABLE[reason] for reason in reasons)


def group_passages(services: ToolSourceServices) -> dict[Path, list[Chunk]]:
    """Return the passages of every document with its linked files.

    Parameters
    ----------
    services: ToolSourceServices
        The files that the request may read.

    Returns
    -------
    dict[Path, list[Chunk]]
        By main file, its passages and those of the linked files that the
        policy permits as evidence, in index order. A file that belongs to
        several documents is in each of them. What a publisher prints around
        the text is not among them.

    """

    passages: dict[Path, list[Chunk]] = {}
    documents: dict[Path, list[list[Chunk]]] = defaultdict(list)
    for group in services.view.groups:
        own = passages[group.anchor] = []
        for path in set(group.evidence):
            documents[path].append(own)
    for chunk in authors_passages(services.chunks):
        for own in documents.get(chunk.path, ()):
            own.append(chunk)
    return passages


def bind_group(
    context: ToolContext, policy: SourcePolicy, anchor: Path, reason: str,
) -> GroupReading:
    """Bind a single target and order its original indexed members.

    Parameters
    ----------
    context: ToolContext
        Host services for the current tool operation.
    policy: SourcePolicy
        Effective source membership policy.
    anchor: Path
        Selected physical document identity.
    reason: str
        Description of how the document was selected.

    Returns
    -------
    GroupReading
        The file with the members that the policy permits. What a publisher
        prints around the text is not among the passages.

    """

    service = require_source_services(
        context, policy, SourceScope("restricted", (anchor,)),
    )
    group = service.view.groups[0]
    paths = group.evidence if policy.purpose == "document" else group.lookup
    members = (anchor, *sorted((p for p in paths if p != anchor),
                               key=Path.as_posix))
    own = authors_passages(service.chunks)
    chunks = tuple(chunk for path in members for chunk in own
                   if chunk.path.as_posix() == path.as_posix())
    return GroupReading(anchor, chunks, members, group.unavailable,
                        reason, service)


def choose_group(
    request: ToolRequest, context: ToolContext, policy: SourcePolicy,
    *, question: str, example: str, prefer: tuple[str, ...] = (),
    paper_only: bool = False,
) -> GroupReading | str:
    """Choose an eligible anchor or an explicitly named physical file.

    A supplement or another dependent file that the question names is read
    on its own. A tool that restricts the roles, or reads only papers, does
    not accept it. A document without indexed text can be chosen, because
    its other files may have text.

    Parameters
    ----------
    request: ToolRequest
        Question and earlier-turn context.
    context: ToolContext
        Host services for the current tool operation.
    policy: SourcePolicy
        Effective source membership policy.
    question: str
        Prompt for choosing an ambiguous document.
    example: str
        Example of an explicitly named request.
    prefer: tuple[str, ...], optional
        Preferred filename suffixes for selection. Defaults to none.
    paper_only: bool, optional
        Whether bibliography files are excluded. Defaults to ``False``.

    Returns
    -------
    GroupReading | str
        The document, or the answer when none could be chosen.

    """

    discovery = SourcePolicy(target_roles=policy.target_roles)
    # Discover names and roles without opening all candidate passages.
    view, known, cards = discover_documents(context, discovery)
    selected = view.operation.inventory.selected
    decision = resolve_documents(
        request, context.ask_router, known, selected=selected,
        cards=cards, documents=view.targets, allow_revision=False,
    )
    if not decision.resolved and decision.status != "ambiguous":
        record_resolution(context, decision)
        return decision.message()
    if decision.status == "restricted" and len(decision.paths) == 1:
        path = decision.paths[0]
        if path not in view.targets:
            if paper_only and not document_candidate(path):
                record_resolution(context, DocumentResolution(
                    "unavailable", (path,), "Not an independent paper.",
                ))
                return _TEXTS.NO_PAPER
            if policy.target_roles is not None:
                record_resolution(context, DocumentResolution(
                    "unavailable", (path,), "Not an eligible document.",
                ))
                return _TEXTS.NOT_A_CHOICE
            record_resolution(context, decision)
            return bind_group(context, SourcePolicy(purpose="lookup"),
                              path, "named physical file")
        record_resolution(context, decision)
        return bind_group(context, policy, path, decision.reason)
    chosen = choose_document(
        request, context, question=question, example=example,
        prefer=prefer, paper_only=paper_only, policy=discovery,
        allow_unindexed=True, decision=decision,
    )
    if isinstance(chosen, str):
        return chosen
    return bind_group(context, policy, *chosen)
