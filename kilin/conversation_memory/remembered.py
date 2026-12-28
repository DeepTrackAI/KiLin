"""Keep what the user asked KíLín to remember, and the chats kept out.

``memory/remembered.json`` is user data like ``memory/feedback.json``, and is
written in the same way: only on request, under a lock of its own, and as a
whole. The conversation files do not change.

Key Features
------------

- **Entries**

    What KíLín remembers, word for word. An entry belongs to the turn in which
    it was said and holds in every chat that has this turn, so a branch keeps
    it if it keeps the turn. An entry for the whole project holds in all its
    chats, also after its own chat is deleted.

- **Order**

    The order of the entries is the one in which they count. If two of them
    contradict each other, the later one is valid.

- **Kept out**

    Chats that the user leaves out of the project overview.

- **Safe persistence**

    The complete file is validated when it is read, and a revision tells
    whether it changed since then.

Module Structure
----------------

- ``RememberedEntry``

    One entry and where it comes from.

- ``RememberedSnapshot``

    Everything that is saved, and its revision.

- ``RememberedStore``

    Read and change it.

- ``RememberedConflictError``, ``RememberedLimitError``

    The file changed since it was read, or a chat has too many entries.

Examples
--------
>>> from kilin.conversation_memory.remembered import RememberedStore
>>> RememberedStore("/path/to/project").path.name
'remembered.json'

"""

from __future__ import annotations

from collections.abc import Collection, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields, replace
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic, sleep
from typing import Final

from kilin.atomic_writes import atomic_write_text
from kilin._paths import is_linked, linked_folder_message
from kilin.conversation_memory.models import (
    FeedbackRole, require_feedback_role, require_turn_uuid,
)
from kilin.conversation_ownership import (
    ConversationFileLock, ConversationLockedError,
)
from kilin.conversations import ConversationStore
from kilin.languages import MESSAGES

__all__ = [
    "LONGEST_ENTRY",
    "MOST_ENTRIES",
    "RememberedConflictError",
    "RememberedEntry",
    "RememberedLimitError",
    "RememberedSnapshot",
    "RememberedStore",
]

_TEXTS: Final = MESSAGES.chat_answers

# Entries of one chat, those of the project included, and characters of one.
MOST_ENTRIES: Final[int] = 40
LONGEST_ENTRY: Final[int] = 500

_FORMAT: Final[str] = "conversation-memory-remembered"
_FILE: Final[str] = "remembered.json"
_MAX_BYTES: Final[int] = 4_194_304
# Seconds to wait for another writer, which only replaces the small file.
_PATIENCE: Final[float] = 2.0
_INVALID: Final[str] = "The saved decisions about the chats are invalid."


class RememberedConflictError(RuntimeError):
    """Report that the file changed since the caller read it."""


class RememberedLimitError(ValueError):
    """Report that a chat cannot have more entries."""

    def __init__(self) -> None:
        """Tell the limit and what the user can do."""

        super().__init__(
            _TEXTS.TOO_MANY.format(number=MOST_ENTRIES))


@dataclass(frozen=True, slots=True)
class RememberedEntry:
    """Something that the user asked KíLín to remember.

    Attributes
    ----------
    turn_uuid: str
        Turn in which it was said or chosen. A branch keeps its identity.
    role: FeedbackRole
        ``user`` if it is the user's message or a part of it, ``assistant``
        for a sentence saved with an answer.
    number: int
        Position among the entries of this message, from one.
    text: str
        The words, on one line, at most ``LONGEST_ENTRY`` characters.
    project: bool
        Whether it holds in all chats of the project. Defaults to False.

    """

    turn_uuid: str
    role: FeedbackRole
    number: int
    text: str
    project: bool = False

    def __post_init__(self) -> None:
        """Check the values, which can come from a file.

        Raises
        ------
        ValueError
            If one of them is not valid.

        """

        require_turn_uuid(self.turn_uuid)
        require_feedback_role(self.role)
        if (
            type(self.number) is not int or self.number < 1
            or type(self.project) is not bool
            or not isinstance(self.text, str)
            or not self.text.strip()
        ):
            raise ValueError("An entry to remember is invalid.")
        if len(self.text) > LONGEST_ENTRY:
            raise ValueError(
                f"KíLín can remember up to {LONGEST_ENTRY} "
                "characters at once. Say it in a shorter message."
            )

    @property
    def key(self) -> tuple[str, str, int]:
        """Identify the entry in its project.

        Returns
        -------
        tuple[str, str, int]
            Turn, role and position.

        """

        return self.turn_uuid, self.role, self.number


@dataclass(frozen=True, slots=True)
class RememberedSnapshot:
    """What the user asked to remember, and decided about the chats.

    Attributes
    ----------
    revision: str
        SHA-256 of the file, or of nothing if there is none.
    kept_out: frozenset[str]
        Identifiers of the chats that the project overview leaves out.
    entries: tuple[RememberedEntry, ...]
        All entries of the project, in the order in which they count.

    """

    revision: str = sha256(b"").hexdigest()
    kept_out: frozenset[str] = frozenset()
    entries: tuple[RememberedEntry, ...] = ()

    def for_chat(
        self, turn_uuids: Collection[str],
    ) -> tuple[RememberedEntry, ...]:
        """List the entries that hold in one chat.

        Parameters
        ----------
        turn_uuids: Collection[str]
            Identities of all its turns.

        Returns
        -------
        tuple[RememberedEntry, ...]
            Those of its turns and those for the whole project.

        """

        return tuple(entry for entry in self.entries
                     if entry.project or entry.turn_uuid in turn_uuids)


class RememberedStore:
    """Read and change what the user asked to remember in one project.

    Parameters
    ----------
    project_directory: str | pathlib.Path
        Root of the KíLín workspace.

    Attributes
    ----------
    project_directory: pathlib.Path
        Canonical root of the workspace.
    path: pathlib.Path
        File with the entries and the chats kept out. It exists from the
        first change on.

    """

    def __init__(self, project_directory: str | Path) -> None:
        """Record the path without creating any files.

        Parameters
        ----------
        project_directory: str | pathlib.Path
            Root of the KíLín workspace.

        """

        self.project_directory = Path(project_directory).expanduser().resolve()
        self.path = self.project_directory / "memory" / _FILE

    def load(self) -> RememberedSnapshot:
        """Read everything without writing anything.

        Returns
        -------
        RememberedSnapshot
            Validated content; empty if there is no file.

        Raises
        ------
        ValueError
            If the folder or the file is a link, or the content is invalid.
        OSError
            If the file cannot be read.

        """

        directory = self.path.parent
        if is_linked(directory):
            raise ValueError(linked_folder_message(directory))
        if directory.exists() and not directory.is_dir():
            raise ValueError("The project memory folder is invalid.")
        if self.path.is_symlink():
            raise ValueError(_INVALID)
        if not self.path.exists():
            return RememberedSnapshot()
        if not self.path.is_file() or self.path.stat().st_size > _MAX_BYTES:
            raise ValueError(_INVALID)
        content = self.path.read_bytes()
        try:
            payload = json.loads(content)
        except ValueError as error:
            raise ValueError(_INVALID) from error
        if (
            not isinstance(payload, dict)
            or set(payload) - {"entries"} != {"format", "kept_out"}
            or payload["format"] != _FORMAT
            or not isinstance(payload["kept_out"], list)
            or not all(isinstance(item, str) and item
                       for item in payload["kept_out"])
            or not isinstance(payload.get("entries", []), list)
        ):
            raise ValueError(_INVALID)
        names = {field.name for field in fields(RememberedEntry)}
        entries = []
        for item in payload.get("entries", []):
            if not isinstance(item, dict) or set(item) != names:
                raise ValueError(_INVALID)
            try:
                entries.append(RememberedEntry(**item))
            except ValueError as error:
                raise ValueError(_INVALID) from error
        if len({entry.key for entry in entries}) != len(entries):
            raise ValueError(_INVALID)
        return RememberedSnapshot(
            sha256(content).hexdigest(), frozenset(payload["kept_out"]),
            tuple(entries))

    def keep_out(
        self,
        conversation_id: str,
        kept_out: bool = True,
        *,
        expected_revision: str | None = None,
    ) -> RememberedSnapshot:
        """Leave a chat out of the project overview, or take it back in.

        Parameters
        ----------
        conversation_id: str
            Chat of the project that is not deleted.
        kept_out: bool, optional
            Whether the overview leaves it out. Defaults to True.
        expected_revision: str | None, optional
            Revision that the caller read. None, the default, changes the
            latest state.

        Returns
        -------
        RememberedSnapshot
            Everything after the change.

        Raises
        ------
        ValueError
            If the chat does not belong to the project, or ``kept_out`` is
            not a bool.
        RememberedConflictError
            If the file is not the one that the caller read.
        ConversationLockedError
            If another writer does not finish in time.
        OSError
            If the file cannot be written.

        """

        if not isinstance(kept_out, bool):
            raise ValueError("Keeping a chat out needs True or False.")
        store = ConversationStore(self.project_directory)
        if not any(item.conversation_id == conversation_id
                   for item, _ in store.saved_turns()):
            raise ValueError("The chat does not belong to the project.")
        with self._changing(expected_revision) as current:
            return self._write(replace(
                current,
                kept_out=current.kept_out | {conversation_id} if kept_out
                else current.kept_out - {conversation_id},
            ))

    def remember(
        self,
        conversation_id: str,
        turn_uuid: str,
        role: FeedbackRole,
        texts: Sequence[tuple[str, bool]],
        *,
        expected_revision: str | None = None,
    ) -> RememberedSnapshot:
        """Remember what a message says.

        Parameters
        ----------
        conversation_id: str
            Chat of the project that has the turn.
        turn_uuid: str
            Saved turn of the message.
        role: FeedbackRole
            ``user`` for the user's message, ``assistant`` for the answer.
        texts: Sequence[tuple[str, bool]]
            The words of each entry, and whether it holds in the whole
            project.
        expected_revision: str | None, optional
            Revision that the caller read. None, the default, changes the
            latest state.

        Returns
        -------
        RememberedSnapshot
            Everything after the change. Unchanged if this message already
            has entries.

        Raises
        ------
        ValueError
            If the turn does not belong to the chat, or a text is too long.
        RememberedLimitError
            If the chat would have too many entries.
        RememberedConflictError
            If the file is not the one that the caller read.
        ConversationLockedError
            If another writer does not finish in time.
        OSError
            If the file cannot be written.

        """

        added = tuple(
            RememberedEntry(turn_uuid, role, number, " ".join(text.split()),
                            project)
            for number, (text, project) in enumerate(texts, 1))
        chat = self._turns(conversation_id)
        if turn_uuid not in chat:
            raise ValueError("The message does not belong to the chat.")
        with self._changing(expected_revision) as current:
            if any(entry.key[:2] == (turn_uuid, role)
                   for entry in current.entries):
                return current
            if len(current.for_chat(chat)) + len(added) > MOST_ENTRIES:
                raise RememberedLimitError()
            return self._write(replace(
                current, entries=current.entries + added))

    def for_project(
        self, turn_uuid: str, role: FeedbackRole, number: int | None = None,
        *, expected_revision: str | None = None,
    ) -> RememberedSnapshot:
        """Let an entry, or all of a message, hold in the whole project.

        This counts as saying it again: the entry becomes the latest one.

        Parameters
        ----------
        turn_uuid: str
            Turn of the entry.
        role: FeedbackRole
            Its role.
        number: int | None, optional
            Its position among the entries of the message. None, the default,
            chooses all of them.
        expected_revision: str | None, optional
            Revision that the caller read. None, the default, changes the
            latest state.

        Returns
        -------
        RememberedSnapshot
            Everything after the change.

        Raises
        ------
        ValueError
            If there is no such entry.
        RememberedConflictError
            If the file is not the one that the caller read.
        ConversationLockedError
            If another writer does not finish in time.
        OSError
            If the file cannot be written.

        """

        key = turn_uuid, role, number
        with self._changing(expected_revision) as current:
            chosen = tuple(entry for entry in self._named(current, key)
                           if not entry.project)
            if not chosen:
                return current
            return self._write(replace(current, entries=(
                *(entry for entry in current.entries if entry not in chosen),
                *(replace(entry, project=True) for entry in chosen),
            )))

    def forget(
        self, turn_uuid: str, role: FeedbackRole, number: int | None = None,
        *, expected_revision: str | None = None,
    ) -> RememberedSnapshot:
        """Remove an entry, or all entries of a message.

        Parameters
        ----------
        turn_uuid: str
            Turn of the entry.
        role: FeedbackRole
            Its role.
        number: int | None, optional
            Its position among the entries of the message. None, the default,
            removes all of them.
        expected_revision: str | None, optional
            Revision that the caller read. None, the default, changes the
            latest state.

        Returns
        -------
        RememberedSnapshot
            Everything after the change.

        Raises
        ------
        ValueError
            If there is no such entry.
        RememberedConflictError
            If the file is not the one that the caller read.
        ConversationLockedError
            If another writer does not finish in time.
        OSError
            If the file cannot be written.

        """

        key = turn_uuid, role, number
        with self._changing(expected_revision) as current:
            chosen = self._named(current, key)
            return self._write(replace(current, entries=tuple(
                entry for entry in current.entries if entry not in chosen)))

    def restore(self, saved: RememberedSnapshot) -> RememberedSnapshot:
        """Write a complete earlier state, for example in a copy of a project.

        Parameters
        ----------
        saved: RememberedSnapshot
            Entries and chats kept out. They are not compared with the chats,
            and the revision does not matter.

        Returns
        -------
        RememberedSnapshot
            What is saved now.

        Raises
        ------
        ValueError
            If the content is invalid.
        ConversationLockedError
            If another writer does not finish in time.
        OSError
            If the file cannot be written.

        """

        with self._changing(None):
            return self._write(saved)

    def _turns(self, conversation_id: str) -> frozenset[str]:
        """Read the identities of the turns of one chat.

        Parameters
        ----------
        conversation_id: str
            Chat of the project.

        Returns
        -------
        frozenset[str]
            Identities; empty for a chat that is not in the project.

        """

        return frozenset(
            str(turn["conversation_turn_uuid"])
            for info, turns in ConversationStore(
                self.project_directory).saved_turns()
            if info.conversation_id == conversation_id for turn in turns)

    @staticmethod
    def _named(
        current: RememberedSnapshot, key: tuple[str, str, int | None],
    ) -> tuple[RememberedEntry, ...]:
        """Find an entry, or all entries of a message.

        Parameters
        ----------
        current: RememberedSnapshot
            What is saved.
        key: tuple[str, str, int | None]
            Turn, role and position; None for every position.

        Returns
        -------
        tuple[RememberedEntry, ...]
            At least one entry.

        Raises
        ------
        ValueError
            If there is none.

        """

        found = tuple(
            entry for entry in current.entries
            if entry.key[:2] == key[:2] and key[2] in (None, entry.number))
        if not found:
            raise ValueError("KíLín does not remember this any more.")
        return found

    @contextmanager
    def _changing(
        self, expected_revision: str | None,
    ) -> Iterator[RememberedSnapshot]:
        """Hold the lock while the file is changed.

        Parameters
        ----------
        expected_revision: str | None
            Revision that the caller read, or None.

        Yields
        ------
        RememberedSnapshot
            What is saved.

        Raises
        ------
        RememberedConflictError
            If the file is not the one that the caller read.
        ConversationLockedError
            If another writer does not finish in time.

        """

        # Also refuses a linked folder, before the lock is made in it.
        self.load()
        self.path.parent.mkdir(exist_ok=True)
        lock, begin = ConversationFileLock(self.path), monotonic()
        while not lock.holds(self.path):
            try:
                lock.acquire()
            except ConversationLockedError:
                if monotonic() - begin > _PATIENCE:
                    raise
                sleep(0.02)
        try:
            current = self.load()
            if expected_revision not in (None, current.revision):
                raise RememberedConflictError(
                    "What KíLín remembers changed since it was read."
                )
            yield current
        finally:
            lock.release()

    def _write(self, chosen: RememberedSnapshot) -> RememberedSnapshot:
        """Replace the file. The caller holds the lock.

        Parameters
        ----------
        chosen: RememberedSnapshot
            What to save. Its revision does not matter.

        Returns
        -------
        RememberedSnapshot
            What is saved now.

        Raises
        ------
        ValueError
            If it is too large.
        OSError
            If the file cannot be written.

        """

        content = json.dumps({
            "format": _FORMAT, "kept_out": sorted(chosen.kept_out),
            **({"entries": [asdict(entry) for entry in chosen.entries]}
               if chosen.entries else {}),
        }, indent=2, ensure_ascii=False) + "\n"
        if len(content.encode("utf-8")) > _MAX_BYTES:
            raise ValueError("KíLín remembers too much.")
        atomic_write_text(self.path, content)
        return self.load()
