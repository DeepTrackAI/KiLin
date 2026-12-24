"""Keep what the user decided about the chats of a project.

``memory/remembered.json`` is user data like ``memory/feedback.json``, and is
written in the same way: only on request, under a lock of its own, and as a
whole. The conversation files do not change.

Key Features
------------

- **Kept out**

    Chats that the user leaves out of the project overview.

- **Safe persistence**

    The complete file is validated when it is read, and a revision tells
    whether it changed since then.

Module Structure
----------------

- ``RememberedSnapshot``

    The saved decisions and their revision.

- ``RememberedStore``

    Read and change them.

- ``RememberedConflictError``

    The file changed since it was read.

Examples
--------
>>> from kilin.conversation_memory.remembered import RememberedStore
>>> RememberedStore("/path/to/project").path.name
'remembered.json'

"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Final

from kilin.atomic_writes import atomic_write_text
from kilin.conversation_ownership import conversation_write_ownership
from kilin.conversations import ConversationStore

__all__ = [
    "RememberedConflictError",
    "RememberedSnapshot",
    "RememberedStore",
]

_FORMAT: Final[str] = "conversation-memory-remembered"
_FILE: Final[str] = "remembered.json"
_MAX_BYTES: Final[int] = 1_048_576
_INVALID: Final[str] = "The saved decisions about the chats are invalid."


class RememberedConflictError(RuntimeError):
    """Report that the file changed since the caller read it."""


@dataclass(frozen=True, slots=True)
class RememberedSnapshot:
    """What the user decided about the chats of a project.

    Attributes
    ----------
    revision: str
        SHA-256 of the file, or of nothing if there is none.
    kept_out: frozenset[str]
        Identifiers of the chats that the project overview leaves out.

    """

    revision: str = sha256(b"").hexdigest()
    kept_out: frozenset[str] = frozenset()


class RememberedStore:
    """Read and change the decisions about the chats of one project.

    Parameters
    ----------
    project_directory: str | pathlib.Path
        Root of the KíLín workspace.

    Attributes
    ----------
    project_directory: pathlib.Path
        Canonical root of the workspace.
    path: pathlib.Path
        File with the decisions. It exists from the first one on.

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
        """Read the decisions without writing anything.

        Returns
        -------
        RememberedSnapshot
            Validated decisions; empty if there is no file.

        Raises
        ------
        ValueError
            If the folder or the file is a link, or the content is invalid.
        OSError
            If the file cannot be read.

        """

        directory = self.path.parent
        if directory.is_symlink() or (
            directory.exists() and not directory.is_dir()
        ):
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
            or set(payload) != {"format", "kept_out"}
            or payload["format"] != _FORMAT
            or not isinstance(payload["kept_out"], list)
            or not all(isinstance(item, str) and item
                       for item in payload["kept_out"])
        ):
            raise ValueError(_INVALID)
        return RememberedSnapshot(
            sha256(content).hexdigest(), frozenset(payload["kept_out"]))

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
            All decisions after the change.

        Raises
        ------
        ValueError
            If the chat does not belong to the project.
        RememberedConflictError
            If the file is not the one that the caller read.
        OSError
            If the file cannot be written.

        """

        if not isinstance(kept_out, bool):
            raise ValueError("Keeping a chat out needs True or False.")
        store = ConversationStore(self.project_directory)
        if not any(item.conversation_id == conversation_id
                   for item, _ in store.saved_turns()):
            raise ValueError("The chat does not belong to the project.")
        # Also refuses a linked folder, before the lock is made in it.
        self.load()
        self.path.parent.mkdir(exist_ok=True)
        with conversation_write_ownership(self.path):
            current = self.load()
            if expected_revision not in (None, current.revision):
                raise RememberedConflictError(
                    "The decisions about the chats changed since they were "
                    "read."
                )
            chosen = {*current.kept_out, conversation_id} if kept_out else (
                current.kept_out - {conversation_id})
            atomic_write_text(self.path, json.dumps({
                "format": _FORMAT, "kept_out": sorted(chosen),
            }, indent=2, ensure_ascii=False) + "\n")
            return self.load()
