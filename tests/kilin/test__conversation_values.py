"""Verify that a value is read again exactly when its file has changed.

The times of the files are set by the tests, because a file that was just
written is always read again.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kilin import _conversation_values
from kilin._conversation_values import ConversationValues
from kilin.conversation_format import (
    CONVERSATION_SESSION_KEY, new_conversation_session,
)
from tests.kilin._conversation_support import resumable_state, saved_turn

_CHANGED = 1_800_000_000_000_000_000


class TestConversationValues(unittest.TestCase):

    def setUp(self) -> None:
        """Count what is taken from the files, a minute after they changed."""
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.path = self.root / "conversation_a.json"
        self.taken: list[str] = []
        self.values = ConversationValues(self._questions)
        self._write("First")
        clock = patch.object(_conversation_values, "time_ns",
                             return_value=_CHANGED + 60 * 10**9)
        self.clock = clock.start()
        self.addCleanup(clock.stop)

    def _questions(self, path: Path, state: dict[str, object]) -> list[str]:
        """Take the questions of a conversation, and note the file."""
        self.taken.append(path.name)
        return [turn["question"] for turn in state["turns"]]

    def _write(self, question: str, path: Path | None = None) -> None:
        """Replace a conversation, with a time that stays the same."""
        path = path or self.path
        temporary = path.with_name("new")
        temporary.write_text(json.dumps({"sessions": {
            CONVERSATION_SESSION_KEY: new_conversation_session(
                resumable_state([saved_turn(question)])
            ),
        }}), encoding="utf-8")
        os.utime(temporary, ns=(_CHANGED, _CHANGED))
        temporary.replace(path)

    def test_unchanged_file_is_read_once(self) -> None:
        first = self.values.read(self.path)
        self.assertEqual(first, ["First"])
        self.assertIs(self.values.read(self.path), first)
        self.assertEqual(self.taken, ["conversation_a.json"])

    def test_every_change_is_seen(self) -> None:
        self.values.read(self.path)
        # Another file with the same size and time takes the place.
        self._write("Other")
        self.assertEqual(self.values.read(self.path), ["Other"])
        with self.path.open("a", encoding="utf-8") as file:
            file.write("\n")
        os.utime(self.path, ns=(_CHANGED, _CHANGED))
        self.values.read(self.path)
        os.utime(self.path, ns=(_CHANGED, _CHANGED + 10**9))
        self.values.read(self.path)
        self.assertEqual(len(self.taken), 4)
        self.values.read(self.path)
        self.assertEqual(len(self.taken), 4)

    def test_file_that_just_changed_is_read_again(self) -> None:
        for seconds, kept in ((-5, False), (0, False), (2, False), (3, True)):
            with self.subTest(seconds=seconds):
                self.values.keep(())
                self.taken.clear()
                self.clock.return_value = _CHANGED + seconds * 10**9
                self.values.read(self.path)
                self.values.read(self.path)
                self.assertEqual(len(self.taken), 1 if kept else 2)

    def test_change_during_the_reading_is_seen_afterwards(self) -> None:
        def take(path: Path, state: dict[str, object]) -> list[str]:
            """Replace the file after it was read, as another writer could."""
            questions = self._questions(path, state)
            if len(self.taken) == 1:
                self._write("Changed")
            return questions

        values = ConversationValues(take)
        self.assertEqual(values.read(self.path), ["First"])
        self.assertEqual(values.read(self.path), ["Changed"])

    def test_errors_are_raised_each_time(self) -> None:
        self.values.read(self.path)
        self.path.write_text("{", encoding="utf-8")
        for _ in range(2):
            with self.assertRaises(ValueError):
                self.values.read(self.path)
        self.path.unlink()
        for _ in range(2):
            with self.assertRaises(FileNotFoundError):
                self.values.read(self.path)

    def test_only_existing_files_are_kept(self) -> None:
        other = self.root / "conversation_b.json"
        self._write("Second", other)
        for path in (self.path, other):
            self.values.read(path)
        self.values.keep([other, self.root / "conversation_c.json"])
        self.taken.clear()
        self.assertEqual(self.values.read(other), ["Second"])
        self.assertEqual(self.taken, [])
        self.assertEqual(self.values.read(self.path), ["First"])
        self.assertEqual(self.taken, ["conversation_a.json"])


if __name__ == "__main__":
    unittest.main()
