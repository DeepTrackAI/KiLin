"""Provide a store of conversations with real files for tests.

The fixture creates the store in a temporary folder and reads, changes, and
writes its files directly. ``_conversation_support`` builds the saved turns.

"""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from kilin import conversations as module
from kilin.conversation_format import (
    CONVERSATION_SESSION_KEY, conversation_state, new_conversation_session,
)

from tests.kilin._conversation_support import saved_turn


def _identified(turns: list[dict]) -> list[dict]:
    """Build complete turns with explicit fields and independent identities."""

    return [
        {**saved_turn(), **item}
        for item in turns
    ]


class ConversationStoreFixture(unittest.TestCase):
    """Supply disposable conversation files and store instances.

    """

    def setUp(self) -> None:
        """Create independent paths without implicit project creation.

        """

        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.project = self.base / "project"
        self.store = module.ConversationStore(self.project)

    def _saved(self, path: Path) -> dict[str, object]:
        """Read one JSON conversation file.

        Parameters
        ----------
        path: pathlib.Path
            File containing a serialized conversation record.

        Returns
        -------
        dict[str, object]
            Decoded JSON root object.

        """

        return json.loads(path.read_text(encoding="utf-8"))

    def _state(self, item: module.ConversationInfo | str) -> dict:
        """Read resumable state for an existing registered conversation.

        Parameters
        ----------
        item: ConversationInfo | str
            Registered conversation or its identifier.

        Returns
        -------
        dict
            Saved resume state.

        """

        return conversation_state(self._saved(self.store.state_path(item)))

    def _persist(
        self,
        item: module.ConversationInfo,
        updates: dict[str, object],
    ) -> None:
        """Update persisted resume state without touching stored metadata.

        Parameters
        ----------
        item: ConversationInfo
            Previously created record.
        updates: dict[str, object]
            Resume-state fields to add or replace.

        """

        path = self.store.state_path(item)
        data = self._saved(path)
        conversation_state(data, create=True).update(updates)
        path.write_text(json.dumps(data), encoding="utf-8")

    def _candidate(
        self,
        filename: str,
        **metadata: object,
    ) -> Path:
        """Write one independently discoverable fixture conversation.

        Parameters
        ----------
        filename: str
            JSON file basename under logs/traces.
        **metadata: object
            Metadata overrides, including invalid values for negative tests.

        Returns
        -------
        pathlib.Path
            Written fixture path.

        """

        state: dict[str, object] = {
            "conversation_id": filename.removesuffix(".json"),
            "name": "Saved conversation",
            "parent_conversation_id": None,
            "origin_checkpoint_id": None,
            "origin_turn_count": None,
            "created_at_utc": "2026-10-10T09:00:00.000Z",
            "updated_at_utc": "2026-10-10T10:00:00.000Z",
        }
        state.update(metadata)
        path = self.store.root / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "sessions": {
                CONVERSATION_SESSION_KEY: new_conversation_session(state)
            }
        }
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path
