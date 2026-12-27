"""Manage named conversation records in a project's trace directory.

``ConversationStore`` maintains a registry of ``conversation_*.json`` files
under ``logs/traces``. It discovers saved metadata, chooses an active record,
creates empty conversations, and branches by copying a saved resumable state,
or only its first turns. A branch records its parent's identifier, checkpoint
reference, and the number of turns it kept; it does not duplicate the
parent's complete trace-event history.

Files use only the canonical grouped conversation-session record through
the shared internal conversation-format contract. Writes use unique
atomically replaced temporary files. A stable companion-file lock excludes
concurrent KíLín writers across processes. The in-memory registry and
filesystem are not updated as one transaction.
Conversation files can contain full questions, answers, and source excerpts.

Key Features
------------

- **Named conversations**

    Create, select, rename, and timestamp conversations independently of loaded
    models.

- **Branch metadata**

    Record parent identity, the saved checkpoint from which a branch was
    created, and how many of its turns the branch kept.

- **Canonical storage**

    Read validated grouped conversation records without starting inference.

Module Structure
----------------

- ``ConversationInfo``

    Immutable metadata identifying one named conversation.

- ``ConversationStore``

    Manage named JSON conversation records for one project.

Examples
--------
>>> import kilin.conversations
>>> store = kilin.conversations.ConversationStore("/path/to/workspace")
>>> active = store.ensure()
>>> path = store.state_path(active)

``ensure()`` creates storage and an initial record when none exists.

"""

from __future__ import annotations

from collections.abc import (
    Callable, Container, Iterator, Mapping, Sequence,
)
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
from uuid import uuid4

from kilin.atomic_writes import atomic_write_text
from kilin._paths import is_linked, linked_folder_message
from kilin.conversation_memory.models import require_saved_turn_ids
from kilin.conversation_ownership import (
    ConversationFileLock,
    ConversationLockedError,
    conversation_write_ownership,
)
from kilin.conversation_format import (
    CONVERSATION_SESSION_KEY,
    _parse_utc_timestamp,
    conversation_state,
    decode_conversation_json,
    new_conversation_session,
    validate_conversation_metadata,
    validate_conversation_payload,
    validate_conversation_state,
)

__all__ = ["ConversationInfo", "ConversationStore"]

_LOGGER = logging.getLogger(__name__)

# A branch's name, "Branch: <name>" or "Branch 2: <name>", starts with this.
_BRANCH_PREFIX_PATTERN = re.compile(r"Branch(?: \d+)?: ")


@dataclass(frozen=True, slots=True)
class ConversationInfo:
    """Immutable metadata identifying one named conversation.

    The store serializes these fields alongside resumable state. Dataclass
    construction requires every field but ``number``, including nullable
    branch metadata, but does not independently validate timestamp syntax or
    identifier uniqueness.

    Attributes
    ----------
    conversation_id: str
        Identifier of a conversation already discovered or created by this
        store.
    name: str
        Display name. Renaming collapses whitespace after string conversion and
        requires 1 to 80 characters.
    parent_conversation_id: str | None
        Parent conversation identifier for a branch, or None for a new
        independent conversation.
    origin_checkpoint_id: str | None
        Saved parent checkpoint identifier, or None when no checkpoint was
        available.
    created_at_utc: str
        Creation timestamp as an ISO 8601 UTC string.
    updated_at_utc: str
        Last metadata-update timestamp as an ISO 8601 UTC string.
    origin_turn_count: int | None
        Number of the parent's turns a branch kept, or None for a new
        independent conversation. The field is always persisted explicitly.
    number: int | None
        Number of the conversation in its project, from 1 in the order of
        creation. It is given once and never changes, whatever happens to the
        file. A conversation from before they were numbered has none. Defaults
        to ``None``.

    """

    conversation_id: str
    name: str
    parent_conversation_id: str | None
    origin_checkpoint_id: str | None
    created_at_utc: str
    updated_at_utc: str
    origin_turn_count: int | None
    number: int | None = None


class ConversationStore:
    """Manage named JSON conversation records for one project.

    The constructor establishes paths and an empty registry. Call ensure to
    discover records and select an initial conversation, or create to write a
    new record.

    Parameters
    ----------
    project_directory: str | pathlib.Path
        Project directory whose logs/traces folder stores conversation JSON
        files. Construction resolves the path without creating files.

    Attributes
    ----------
    project_directory: pathlib.Path
        Resolved project directory.
    root: pathlib.Path
        Conversation storage directory under logs/traces.

    Methods
    -------
    ensure()
        Scan conversation files and select the most recently updated one.
    active()
        Return the active conversation metadata without reading its file.
    conversations()
        Return the registered conversations in creation order.
    select(conversation_id)
        Select a registered conversation without loading model history.
    select_free()
        Select the most recently updated one that no session has open.
    create(*, branch_from=None, turn_count=None)
        Create an empty conversation or a resumable copy of a parent.
    rename(conversation_id, name)
        Normalize and persist a conversation display name.
    touch(conversation_id)
        Update and persist the last-modified timestamp of a conversation.
    is_empty(conversation_id)
        Return whether a conversation has no saved turns.
    archive(conversation_id)
        Move a conversation's file aside and select another conversation.
    state_path(conversation)
        Resolve the registered file path of a conversation.
    contains_turn(conversation_id, turn_uuid)
        Check whether an active saved conversation contains a turn.
    saved_turns()
        Read every conversation of the project with its saved turns.
    discovery_errors()
        Return rejected paths and their validation errors from the last scan.

    Notes
    -----
    Metadata and saved state are local JSON, not an encrypted store.
    File mutations borrow a caller-held ownership token or acquire a
    short-lived cross-process lock. Registry updates are not transactional.
    The store does not load language models.

    """

    def __init__(self, project_directory: str | Path) -> None:
        """Resolve storage paths and initialize an empty in-memory registry.

        Parameters
        ----------
        project_directory: str | pathlib.Path
            Project directory whose logs/traces folder stores conversation JSON
            files. Construction resolves the path without creating files.

        """

        self.project_directory = Path(project_directory).expanduser().resolve()
        self.root = self.project_directory / "logs" / "traces"
        self._items: dict[str, ConversationInfo] = {}
        self._paths: dict[str, Path] = {}
        self._active_id: str | None = None
        self._discovery_errors: dict[Path, str] = {}
        # Highest number of a deleted conversation; None until it is needed.
        self._highest_deleted: int | None = None

    def ensure(self) -> ConversationInfo:
        """Scan conversation files and select the most recently updated one.

        Returns
        -------
        ConversationInfo
            Most recently updated discovered record, or a newly created record
            when storage has none.

        Raises
        ------
        ValueError
            If the traces folder is a link or a junction, or existing invalid
            records leave no valid registered conversation to select.
        OSError
            If storage cannot be created, scanned, or written.

        Notes
        -----
        Discovery skips invalid records and duplicate identifiers after their
        first discovered path, retaining their errors for inspection. Invalid
        files never trigger an automatic empty replacement. Valid core-only
        files do not register a name and remain independent of this catalog.
        Existing records are ordered by updated timestamp and identifier
        when selecting the active one.

        """

        self.root.mkdir(parents=True, exist_ok=True)
        if is_linked(self.root):
            raise ValueError(linked_folder_message(self.root))
        previous_items = dict(self._items)
        previous_paths = dict(self._paths)
        self._scan()
        if not self._items:
            if self._discovery_errors:
                self._items = previous_items
                self._paths = previous_paths
                raise ValueError(
                    "Existing saved conversations are invalid; no empty "
                    "conversation was created."
                )
            return self.create()
        return self._activate_newest()

    def active(self) -> ConversationInfo:
        """Return the active conversation metadata without reading its file.

        Returns
        -------
        ConversationInfo
            The currently registered active record.

        Raises
        ------
        RuntimeError
            If no active identifier is registered.

        """

        if self._active_id not in self._items:
            raise RuntimeError("No active conversation is available.")
        return self._items[self._active_id]

    def conversations(self) -> list[ConversationInfo]:
        """Return the registered conversations in creation order.

        Returns
        -------
        list[ConversationInfo]
            A newly allocated list ordered by creation timestamp, then
            identifier.

        """

        return sorted(
            self._items.values(),
            key=lambda item: (
                _parse_utc_timestamp(item.created_at_utc),
                item.conversation_id,
            ),
        )

    def select(self, conversation_id: str) -> ConversationInfo:
        """Select a registered conversation without loading model history.

        Parameters
        ----------
        conversation_id: str
            Identifier of a conversation already discovered or created by this
            store.

        Returns
        -------
        ConversationInfo
            The selected metadata record.

        Raises
        ------
        ValueError
            If the identifier is not registered.

        """

        item = self._require(conversation_id)
        self._registered_state(item)
        self._active_id = item.conversation_id
        return item

    def select_free(self) -> ConversationInfo:
        """Select the most recently updated one that no session has open.

        Returns
        -------
        ConversationInfo
            Its metadata record, or that of a new conversation if all others
            are in use.

        Raises
        ------
        OSError
            If a lock file cannot be opened, or a new record not be written.

        Notes
        -----
        A session holds its conversation until it is closed. In a notebook,
        that can be as long as the kernel runs. The result is not reserved:
        whoever opens it acquires the ownership.

        """

        for item in sorted(self._items.values(), key=_last_update,
                           reverse=True):
            try:
                with conversation_write_ownership(
                    self._paths[item.conversation_id]
                ):
                    self._active_id = item.conversation_id
                    return item
            except ConversationLockedError:
                continue
        return self.create()

    def create(
        self,
        *,
        branch_from: str | None = None,
        turn_count: int | None = None,
        ownership: ConversationFileLock | None = None,
    ) -> ConversationInfo:
        """Create an empty conversation or a resumable copy of a parent.

        Parameters
        ----------
        branch_from: str | None, optional
            Identifier of a registered parent to copy resumable state from, or
            None to create an empty independent conversation. Defaults to
            ``None``.
        turn_count: int | None, optional
            Number of the parent's first turns to keep, from 0 to all of
            them. None keeps every turn. Requires ``branch_from``. Defaults
            to ``None``.
        ownership: ConversationFileLock | None, optional
            Borrowed lock for the parent conversation when branching. The new
            destination always acquires its own short-lived lock. Defaults to
            ``None``.

        Returns
        -------
        ConversationInfo
            Newly written and registered record, also made active.

        Raises
        ------
        ValueError
            If a requested parent is unknown, its saved JSON/state is
            invalid, or ``turn_count`` is outside its saved turns.
        OSError
            If the new conversation cannot be written.
        FileExistsError
            If another program takes the chosen file name in the meantime.

        Notes
        -----
        A branch copies non-metadata fields from the parent resume state and
        records parent/checkpoint identity and the number of turns kept. A
        branch that keeps fewer turns omits the parent's checkpoint fields,
        which describe all of its turns. Trace operations are not copied. Every
        new conversation, a branch included, gets a free name and the next free
        number of the project. The new filename avoids existing paths and
        retained lock companions at the moment it is chosen; each candidate is
        locked and checked before creation. A collision detected after
        selection raises rather than overwriting.

        """

        if turn_count is not None and branch_from is None:
            raise ValueError("Only a branch can keep a number of turns.")
        parent = (
            self._require(branch_from) if branch_from is not None else None
        )
        item = self._new_item(parent)
        path = self._new_path()
        copied_state: dict[str, object] = {}
        if parent is not None:
            parent_path = self.state_path(parent)
            with conversation_write_ownership(
                parent_path, ownership=ownership
            ):
                saved = self._registered_state(parent)
                checkpoint = saved.get("checkpoint_id")
                turns = saved.get("turns", [])
                kept = len(turns) if turn_count is None else turn_count
                if (
                    isinstance(kept, bool)
                    or not isinstance(kept, int)
                    or not 0 <= kept <= len(turns)
                ):
                    raise ValueError(
                        f"turn_count must be from 0 to {len(turns)}."
                    )
                metadata = ConversationInfo.__dataclass_fields__
                copied_state = {
                    key: value
                    for key, value in saved.items()
                    if key not in metadata
                }
                if kept < len(turns):
                    # The parent's checkpoint describes all of its turns,
                    # not the ones this branch keeps.
                    copied_state["turns"] = turns[:kept]
                    copied_state.pop("checkpoint_id", None)
                    copied_state.pop("checkpoint", None)
            item = replace(
                item, origin_checkpoint_id=checkpoint, origin_turn_count=kept
            )
        candidate = {**asdict(item), **copied_state}
        validate_conversation_state(candidate)
        with conversation_write_ownership(path):
            if path.exists():
                raise FileExistsError(
                    f"Conversation path already exists: {path}"
                )
            _write_json(
                path,
                {
                    "sessions": {
                        CONVERSATION_SESSION_KEY: new_conversation_session(
                            candidate
                        )
                    }
                },
            )
        self._items[item.conversation_id] = item
        self._paths[item.conversation_id] = path
        self._active_id = item.conversation_id
        return item

    def rename(
        self,
        conversation_id: str,
        name: str,
        *,
        ownership: ConversationFileLock | None = None,
        state_writer: Callable[[Mapping[str, object]], None] | None = None,
    ) -> ConversationInfo:
        """Normalize and persist a conversation display name.

        Parameters
        ----------
        conversation_id: str
            Identifier of a conversation already discovered or created by this
            store.
        name: str
            Display name. Renaming collapses whitespace after string conversion
            and requires 1 to 80 characters.
        ownership: ConversationFileLock | None, optional
            Borrowed lock held by an active session for this file. Without one,
            the store acquires and releases its own exclusive lock. Defaults to
            ``None``.
        state_writer: Callable[[Mapping[str, object]], None] | None, optional
            Writer for the same JSON file, such as an active trace logger's
            ``update_conversation``. Requires borrowed ownership and replaces
            the store's own file write. Defaults to ``None``.

        Returns
        -------
        ConversationInfo
            Updated immutable metadata record.

        Raises
        ------
        ValueError
            If the identifier is unknown, the normalized name is empty or over
            80 characters, or saved state is invalid.
        OSError
            If updated JSON cannot be written.

        """

        item = self._require(conversation_id)
        clean = " ".join(str(name).split())
        if not clean:
            raise ValueError("Conversation name cannot be empty.")
        if len(clean) > 80:
            raise ValueError(
                "Conversation name must be 80 characters or less."
            )
        renamed = replace(item, name=clean, updated_at_utc=_utc_timestamp())
        self._update_metadata(
            renamed, ownership=ownership, state_writer=state_writer
        )
        return renamed

    def touch(
        self,
        conversation_id: str,
        *,
        ownership: ConversationFileLock | None = None,
        state_writer: Callable[[Mapping[str, object]], None] | None = None,
    ) -> ConversationInfo:
        """Update and persist the last-modified timestamp of a conversation.

        Parameters
        ----------
        conversation_id: str
            Identifier of a conversation already discovered or created by this
            store.
        ownership: ConversationFileLock | None, optional
            Borrowed lock held by an active session for this file. Without one,
            the store acquires and releases its own exclusive lock. Defaults to
            ``None``.
        state_writer: Callable[[Mapping[str, object]], None] | None, optional
            Writer for the same JSON file, such as an active trace logger's
            ``update_conversation``. Requires borrowed ownership and replaces
            the store's own file write. Defaults to ``None``.

        Returns
        -------
        ConversationInfo
            Updated immutable metadata record.

        Raises
        ------
        ValueError
            If the identifier or saved state is invalid.
        OSError
            If updated JSON cannot be written.

        """

        item = self._require(conversation_id)
        updated = replace(item, updated_at_utc=_utc_timestamp())
        self._update_metadata(
            updated, ownership=ownership, state_writer=state_writer
        )
        return updated

    def is_empty(self, conversation_id: str) -> bool:
        """Return whether a conversation has no saved turns.

        Parameters
        ----------
        conversation_id: str
            Identifier of a conversation already discovered or created by this
            store.

        Returns
        -------
        bool
            True when the saved resume state has no turns.

        Raises
        ------
        ValueError
            If the identifier, the saved file, or its turn list is invalid.

        """

        item = self._require(conversation_id)
        record = self._registered_state(item)
        return not record.get("turns", [])

    def archive(
        self,
        conversation_id: str,
        *,
        ownership: ConversationFileLock | None = None,
    ) -> tuple[ConversationInfo, Path]:
        """Remove a conversation from the catalog and retain its JSON.

        The record is moved into ``logs/traces/.deleted`` so deletion remains
        recoverable; an existing file of the same name there is kept, and
        the moved file gets a ``_2``, ``_3``, ... suffix. The hidden lock
        companion remains at the original source path. When the last
        conversation is archived, a new empty conversation is created
        automatically. When the active conversation is archived, the most
        recently updated remaining one becomes active.

        Parameters
        ----------
        conversation_id: str
            Identifier of a conversation already discovered or created by this
            store.
        ownership: ConversationFileLock | None, optional
            Borrowed lock for archiving the currently owned conversation. Other
            files are locked independently before moving. Defaults to ``None``.

        Returns
        -------
        tuple[ConversationInfo, pathlib.Path]
            The active conversation afterwards, and the archived file path.

        Raises
        ------
        ValueError
            If the identifier is invalid, or the folder of the deleted
            conversations is a link or a junction.
        OSError
            If the folder cannot be created or the file cannot be moved.

        Notes
        -----
        The source path remains exclusively owned through the rename; the
        registry update is not part of a filesystem transaction. Never move
        or remove the companion: other owners must continue opening the
        same lock inode, even while a borrowed writer still holds it. Its
        presence alone does not mean the conversation is being written.

        """

        item = self._require(conversation_id)
        source = self.state_path(item)
        deleted = self.root / ".deleted"
        if is_linked(deleted):
            raise ValueError(linked_folder_message(deleted))

        with conversation_write_ownership(
            source, ownership=ownership
        ):
            source.stat()
            self._registered_state(item)
            deleted.mkdir(parents=True, exist_ok=True)
            destination = deleted / source.name
            number = 2
            while destination.exists():
                destination = (
                    deleted / f"{source.stem}_{number}{source.suffix}"
                )
                number += 1
            source.rename(destination)
        self._items.pop(conversation_id)
        self._paths.pop(conversation_id)
        if self._highest_deleted is not None:
            self._highest_deleted = max(
                self._highest_deleted, item.number or 0
            )

        if not self._items:
            return self.create(), destination
        if self._active_id == conversation_id:
            return self._activate_newest(), destination
        return self.active(), destination

    def contains_turn(self, conversation_id: str, turn_uuid: str) -> bool:
        """Check active conversation ownership of one committed turn UUID.

        Parameters
        ----------
        conversation_id: str
            ID of an active conversation within this project.
        turn_uuid: str
            Canonical UUID of a saved completed turn.

        Returns
        -------
        bool
            True only if an active conversation contains this exact turn.

        Raises
        ------
        ValueError
            If the saved file of the conversation is invalid.

        Notes
        -----
        Discovery and JSON reading are read-only. Archived records are not
        scanned; another active branch may still own an inherited turn.

        """

        known_path = self._paths.get(conversation_id)
        if known_path is None or not known_path.exists():
            self._scan()
            if conversation_id not in self._items:
                if known_path in self._discovery_errors:
                    raise ValueError(self._discovery_errors[known_path])
                return False
        saved = self._registered_state(self._items[conversation_id])
        return turn_uuid in require_saved_turn_ids(saved.get("turns", []))

    def saved_turns(
        self,
    ) -> Iterator[tuple[ConversationInfo, list[dict[str, object]]]]:
        """Read the saved turns of every conversation, one after the other.

        Yields
        ------
        tuple[ConversationInfo, list[dict[str, object]]]
            Metadata and turn records, in the order of the file names.

        Raises
        ------
        ValueError
            If the traces folder is a link or a junction.

        Notes
        -----
        Each file is read once and nothing is written, so this also works
        next to another process that saves a conversation. The registry and
        its selection stay as they are. Invalid files are left out, as in a
        scan, and so are deleted conversations.

        """

        if is_linked(self.root):
            raise ValueError(linked_folder_message(self.root))
        for _, item, record in self._saved_files({}):
            yield item, record.get("turns", [])

    def discovery_errors(self) -> dict[Path, str]:
        """Return validation errors for paths excluded by the last scan.

        Returns
        -------
        dict[pathlib.Path, str]
            Independent mapping of rejected regular files and duplicate IDs
            to their error messages. Valid unregistered core records are not
            errors. Calling this method performs no filesystem access.

        """

        return dict(self._discovery_errors)

    def state_path(self, conversation: ConversationInfo | str) -> Path:
        """Resolve the registered file path of a conversation.

        Parameters
        ----------
        conversation: ConversationInfo | str
            A known ConversationInfo record or its registered identifier.

        Returns
        -------
        pathlib.Path
            The path remembered by this store, without rereading or verifying
            the file.

        Raises
        ------
        ValueError
            If the identifier is unknown.

        """

        identifier = (
            conversation.conversation_id
            if isinstance(conversation, ConversationInfo)
            else conversation
        )
        self._require(identifier)
        return self._paths[identifier]

    def _scan(self) -> None:
        """Rebuild the registry from recognizable conversation files.

        Symbolic links, non-files, and valid core-only records are ignored.
        Invalid saved state and duplicate identifiers after the first are
        reported and skipped. Whole records are validated before registration.

        """

        previous_errors = self._discovery_errors
        self._items.clear()
        self._paths.clear()
        self._discovery_errors = {}
        for path, item, _ in self._saved_files(self._discovery_errors):
            self._items[item.conversation_id] = item
            self._paths[item.conversation_id] = path
        for path, message in self._discovery_errors.items():
            if previous_errors.get(path) != message:
                _LOGGER.warning("Skipping conversation %s: %s",
                                path.name, message)

    def _saved_files(
        self, errors: dict[Path, str], skipped: Container[Path] = (),
    ) -> Iterator[tuple[Path, ConversationInfo, dict[str, object]]]:
        """Read and validate the conversation files, one after the other.

        Parameters
        ----------
        errors: dict[pathlib.Path, str]
            Gets the files that are left out because they are invalid, with
            the reasons.
        skipped: Container[pathlib.Path], optional
            Files that are not read. Defaults to none.

        Yields
        ------
        tuple[pathlib.Path, ConversationInfo, dict[str, object]]
            Path, metadata and complete saved state.

        """

        seen: set[str] = set()
        for path in sorted(self.root.glob("conversation_*.json")):
            if (path in skipped or path.is_symlink()
                    or not path.is_file()):
                continue
            try:
                record = validate_conversation_payload(_read_json(path))
                if "conversation_id" not in record:
                    # A valid core-only record has no named registration.
                    continue
                item = _validated_metadata(record)
                if item.conversation_id in seen:
                    raise ValueError(
                        "The saved conversation ID duplicates another file."
                    )
            except (KeyError, TypeError, ValueError) as error:
                errors[path] = str(error)
                continue
            seen.add(item.conversation_id)
            yield path, item, record

    def _registered_state(
        self, item: ConversationInfo,
    ) -> dict[str, object]:
        """Validate a registered file before selection or mutation.

        Parameters
        ----------
        item: ConversationInfo
            Cached metadata identifying the intended file.

        Returns
        -------
        dict[str, object]
            Complete validated saved state for this registration.

        Raises
        ------
        ValueError
            If the file is invalid or its identity changed after discovery.

        """

        return self._registered_file(item)[1]

    def _registered_file(
        self, item: ConversationInfo,
    ) -> tuple[dict[str, object], dict[str, object]]:
        """Read the file of a chat and check that it is still this chat's.

        Parameters
        ----------
        item: ConversationInfo
            Chat that this store has found or made.

        Returns
        -------
        tuple[dict[str, object], dict[str, object]]
            Content of the file, and the resumable state inside it.

        Raises
        ------
        ValueError
            If the file is missing, damaged, or belongs to another chat.

        """

        payload = _read_json(self._paths[item.conversation_id])
        state = validate_conversation_payload(payload)
        saved = _validated_metadata(state)
        if saved.conversation_id != item.conversation_id:
            raise ValueError("The saved conversation registration is invalid.")
        return payload, state

    def _activate_newest(self) -> ConversationInfo:
        """Make the chat that was used last the active one.

        Returns
        -------
        ConversationInfo
            This chat. There must be at least one.

        """

        newest = max(self._items.values(), key=_last_update)
        self._active_id = newest.conversation_id
        return newest

    def _update_metadata(
        self,
        item: ConversationInfo,
        *,
        ownership: ConversationFileLock | None = None,
        state_writer: Callable[[Mapping[str, object]], None] | None = None,
    ) -> None:
        """Replace saved metadata, then update the in-memory record.

        Parameters
        ----------
        item: ConversationInfo
            Updated metadata record for a conversation already registered in
            the store.
        ownership: ConversationFileLock | None, optional
            Borrowed exclusive write lock for this record, when already held.
            Defaults to ``None``.
        state_writer: Callable[[Mapping[str, object]], None] | None, optional
            Coordinated writer for the same conversation file. Requires an
            active borrowed owner; the store updates its registry only after
            the writer succeeds. Defaults to ``None``.

        Raises
        ------
        ValueError
            If existing JSON/state is invalid.
        OSError
            If the updated record cannot be written.

        Notes
        -----
        A successful coordinated write updates the trace and store metadata
        together, without a second JSON replacement from the store. Callers
        must supply a writer targeting the borrowed conversation path.

        """

        path = self._paths[item.conversation_id]
        if state_writer is not None and ownership is None:
            raise ValueError(
                "A coordinated state writer requires held ownership."
            )
        with conversation_write_ownership(path, ownership=ownership):
            payload, conversation = self._registered_file(item)
            changes = asdict(item)
            validate_conversation_state({**conversation, **changes})
            if state_writer is None:
                conversation.update(changes)
                _write_json(path, payload)
            else:
                # The active trace is the sole JSON writer. A second
                # store replacement would leave its snapshot stale.
                state_writer(changes)
            self._items[item.conversation_id] = item

    def _new_item(
        self, parent: ConversationInfo | None = None,
    ) -> ConversationInfo:
        """Describe a new conversation, without writing it.

        Parameters
        ----------
        parent: ConversationInfo | None, optional
            Conversation that it branches from. Defaults to ``None``, for an
            independent one.

        Returns
        -------
        ConversationInfo
            Metadata with a new identifier, and with a name and a number that
            no conversation of the project has.

        Notes
        -----
        Conversations that are not in the registry count too: another session
        can have saved them after the last scan, or there was none yet. Only
        their files are read.

        """

        chats = [*self._items.values(), *(
            item for _, item, _ in self._saved_files(
                {}, frozenset(self._paths.values())))]
        now = _utc_timestamp()
        return ConversationInfo(
            conversation_id=f"conversation_{uuid4().hex[:12]}",
            name=(self._new_name(chats) if parent is None
                  else self._branch_name(parent.name, chats)),
            parent_conversation_id=(
                None if parent is None else parent.conversation_id),
            origin_checkpoint_id=None,
            created_at_utc=now,
            updated_at_utc=now,
            origin_turn_count=None,
            number=self._next_number(chats),
        )

    def _next_number(self, chats: Sequence[ConversationInfo]) -> int:
        """Return the number for a new conversation.

        Parameters
        ----------
        chats: Sequence[ConversationInfo]
            Conversations of the project.

        Returns
        -------
        int
            One more than the highest number given in this project so far.
            Deleted conversations count too, so a new one never repeats the
            number of one that the user has just deleted.

        """

        if self._highest_deleted is None:
            self._highest_deleted = max((
                _saved_number(path) for path in
                (self.root / ".deleted").glob("conversation_*.json")
            ), default=0)
        return 1 + max((
            self._highest_deleted,
            *(item.number or 0 for item in chats),
        ))

    def _new_path(self) -> Path:
        """Choose a filename not present or reserved by a lock companion.

        Returns
        -------
        pathlib.Path
            Candidate JSON path with a numeric suffix added on collisions. The
            file is not created here.

        Notes
        -----
        Retained sidecars reserve deleted filenames. This prevents a new
        conversation from colliding with the still-owned path of an archived
        conversation, especially when deletion creates an immediate new chat.

        """

        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%S")
        candidate = self.root / f"conversation_{timestamp}.json"
        number = 2
        while (
            candidate.exists()
            or ConversationFileLock(candidate).lock_path.exists()
        ):
            candidate = self.root / f"conversation_{timestamp}_{number}.json"
            number += 1
        return candidate

    @staticmethod
    def _new_name(chats: Sequence[ConversationInfo]) -> str:
        """Choose a name for an independent conversation.

        Parameters
        ----------
        chats: Sequence[ConversationInfo]
            Conversations of the project.

        Returns
        -------
        str
            ``Conversation <number>``, from the number of conversations that
            there are. After a deletion this name can still be in use; then
            it is the next one that is free.

        """

        used = {item.name for item in chats}
        number = len(chats) + 1
        while f"Conversation {number}" in used:
            number += 1
        return f"Conversation {number}"

    @staticmethod
    def _branch_name(
        parent_name: str, chats: Sequence[ConversationInfo],
    ) -> str:
        """Choose a name for a branch.

        Parameters
        ----------
        parent_name: str
            Display name of the parent conversation.
        chats: Sequence[ConversationInfo]
            Conversations of the project.

        Returns
        -------
        str
            ``Branch: <name>``, or ``Branch 2: <name>``, ``Branch 3:
            <name>``, ... when taken. A branch of a branch is named after
            the original conversation. Names are cut to fit 80 characters.

        """

        name = _BRANCH_PREFIX_PATTERN.sub("", parent_name, count=1)
        used = {item.name for item in chats}
        number = 1
        while True:
            label = "Branch" if number == 1 else f"Branch {number}"
            candidate = f"{label}: {name}"[:80]
            if candidate not in used:
                return candidate
            number += 1

    def _require(self, conversation_id: str | None) -> ConversationInfo:
        """Find a registered conversation or reject the identifier.

        Parameters
        ----------
        conversation_id: str | None
            Identifier of a conversation already discovered or created by this
            store.

        Returns
        -------
        ConversationInfo
            Metadata associated with the registered string identifier.

        Raises
        ------
        ValueError
            If the identifier is non-string or absent from the registry.

        """

        if not isinstance(conversation_id, str):
            raise ValueError("Conversation not found.")
        try:
            return self._items[conversation_id]
        except KeyError as error:
            raise ValueError("Conversation not found.") from error


def _last_update(item: ConversationInfo) -> tuple[datetime, str]:
    """Return what tells which of two conversations was used last.

    Parameters
    ----------
    item: ConversationInfo
        Metadata of a conversation.

    Returns
    -------
    tuple[datetime.datetime, str]
        Time of the last update, and the identifier for equal times.

    """

    return _parse_utc_timestamp(item.updated_at_utc), item.conversation_id


def _validated_metadata(record: dict[str, object]) -> ConversationInfo:
    """Validate metadata before registering a persisted conversation.

    Parameters
    ----------
    record: dict[str, object]
        Saved resumable conversation state containing metadata fields.

    Returns
    -------
    ConversationInfo
        Metadata with validated identifiers, text, and UTC timestamps.

    Raises
    ------
    ValueError
        If any required field is missing or has an invalid value.

    Notes
    -----
    Extra fields belong to saved RAG state and are retained in the JSON.
    Every registration field, including nullable branch identity, is required.
    Validation never rewrites, repairs, or deletes an invalid file. Discovery
    skips invalid records so other conversations remain accessible.

    """

    return ConversationInfo(**validate_conversation_metadata(record))


def _saved_number(path: Path) -> int:
    """Return the number of a deleted conversation.

    Parameters
    ----------
    path: pathlib.Path
        File in the folder of deleted conversations.

    Returns
    -------
    int
        Its number, or 0 for a file without one or that cannot be read. A
        deleted file must not prevent a new conversation.

    """

    try:
        state = conversation_state(json.loads(path.read_text("utf-8")))
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return 0
    number = state.get("number")
    return number if type(number) is int else 0


def _read_json(path: Path) -> dict[str, object]:
    """Read a conversation JSON object as UTF-8.

    Parameters
    ----------
    path: pathlib.Path
        Conversation JSON file.

    Returns
    -------
    dict[str, object]
        Decoded dictionary.

    Raises
    ------
    ValueError
        If reading fails, JSON is invalid, or the decoded root is not a
        dictionary.

    """

    try:
        return decode_conversation_json(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise ValueError("The saved conversation is invalid.") from error


def _write_json(path: Path, payload: object) -> None:
    """Write formatted UTF-8 JSON through a temporary replacement file.

    Parameters
    ----------
    path: pathlib.Path
        Conversation JSON file to create or replace.
    payload: object
        Decoded or serializable JSON document containing conversation data.

    Raises
    ------
    OSError
        If the parent, temporary file, or replacement cannot be written.
    TypeError
        If the payload contains unsupported JSON values.

    Notes
    -----
    Parent directories are created. An exclusive, unpredictably named temporary
    file in the destination directory prevents following a pre-existing
    temporary-file symlink. Temporary files are removed on any write or replace
    failure. Replacement is atomic for one file, not a transaction with the
    in-memory registry or other writers.

    """

    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        path, json.dumps(
            payload, indent=2, ensure_ascii=False, allow_nan=False,
        ) + "\n"
    )


def _utc_timestamp() -> str:
    """Format the current UTC time for conversation metadata.

    Returns
    -------
    str
        ISO 8601 timestamp at millisecond precision ending in Z.

    """

    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )
