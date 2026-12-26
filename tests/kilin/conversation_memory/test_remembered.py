"""Test what the user asked to remember, and decided about the chats.

The files are real; no model and no index is needed.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Timer
import unittest
from unittest.mock import patch

from kilin.conversation_memory import remembered
from kilin.conversation_memory.remembered import (
    LONGEST_ENTRY, MOST_ENTRIES, RememberedConflictError, RememberedEntry,
    RememberedLimitError, RememberedSnapshot, RememberedStore,
)
from kilin.conversation_ownership import (
    ConversationFileLock, ConversationLockedError,
)
from kilin.conversations import ConversationStore
from tests.kilin._conversation_support import save_turns, saved_turn


def _uuid(number):
    """Return a valid turn identity that shows its number."""
    return f"{number:012x}40008000000000000000"


class RememberedFixture(unittest.TestCase):

    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.chats = ConversationStore(self.root)
        self.one = self.chats.create().conversation_id
        self.two = self.chats.create().conversation_id
        self.store = RememberedStore(self.root)


class TestChatsKeptOut(RememberedFixture):

    def test_reading_creates_nothing(self) -> None:
        self.assertEqual(self.store.load(), RememberedSnapshot())
        self.assertEqual(len(self.store.load().revision), 64)
        self.assertFalse((self.root / "memory").exists())

    def test_chat_is_kept_out_and_taken_back_in(self) -> None:
        self.assertEqual(self.store.path,
                         self.root / "memory" / "remembered.json")
        first = self.store.keep_out(self.one)
        self.assertEqual(first.kept_out, {self.one})
        self.assertEqual(self.store.load(), first)
        self.assertEqual(json.loads(self.store.path.read_text("utf-8")), {
            "format": "conversation-memory-remembered",
            "kept_out": [self.one]})
        both = self.store.keep_out(
            self.two, expected_revision=first.revision)
        self.assertEqual(both.kept_out, {self.one, self.two})
        # The same decision again changes nothing.
        self.assertEqual(self.store.keep_out(self.two), both)
        back = self.store.keep_out(self.one, False)
        self.assertEqual(back.kept_out, {self.two})
        self.assertEqual(
            self.store.keep_out(self.two, False).kept_out, frozenset())

    def test_only_chats_of_the_project(self) -> None:
        with self.assertRaisesRegex(ValueError, "belong to the project"):
            self.store.keep_out("conversation_other")
        self.chats.archive(self.one)
        with self.assertRaisesRegex(ValueError, "belong to the project"):
            self.store.keep_out(self.one)
        with self.assertRaisesRegex(ValueError, "True or False"):
            self.store.keep_out(self.two, 1)
        self.assertFalse(self.store.path.exists())

    def test_decision_about_a_deleted_chat_stays(self) -> None:
        """Its file can be moved back by hand."""

        self.store.keep_out(self.one)
        self.chats.archive(self.one)
        self.assertEqual(
            self.store.keep_out(self.two).kept_out, {self.one, self.two})

    def test_stale_and_parallel_changes(self) -> None:
        first = self.store.keep_out(self.one)
        self.store.keep_out(self.two)
        with self.assertRaises(RememberedConflictError):
            self.store.keep_out(
                self.one, False, expected_revision=first.revision)
        with ConversationFileLock(self.store.path), patch.object(
                remembered, "_PATIENCE", 0.05):
            with self.assertRaises(ConversationLockedError):
                self.store.keep_out(self.one, False)
        self.assertEqual(
            self.store.load().kept_out, {self.one, self.two})

    def test_invalid_files_are_refused(self) -> None:
        self.store.path.parent.mkdir()
        valid = {"format": "conversation-memory-remembered", "kept_out": []}
        for content in (
            b"{", b"\xff", b"[]", json.dumps({**valid, "more": 1}).encode(),
            json.dumps({**valid, "format": "other"}).encode(),
            json.dumps({**valid, "kept_out": {}}).encode(),
            json.dumps({**valid, "kept_out": [1]}).encode(),
            json.dumps({**valid, "kept_out": [""]}).encode(),
            json.dumps({**valid, "entries": {}}).encode(),
            json.dumps({**valid, "entries": [1]}).encode(),
        ):
            with self.subTest(content=content):
                self.store.path.write_bytes(content)
                with self.assertRaisesRegex(ValueError, "are invalid"):
                    self.store.load()
                with self.assertRaisesRegex(ValueError, "are invalid"):
                    self.store.keep_out(self.one)
                self.assertEqual(self.store.path.read_bytes(), content)
        self.store.path.write_text(json.dumps(valid), encoding="utf-8")
        self.assertEqual(self.store.load().kept_out, frozenset())
        with patch.object(remembered, "_MAX_BYTES", 10):
            with self.assertRaisesRegex(ValueError, "are invalid"):
                self.store.load()

    def test_too_much_is_not_written(self) -> None:
        self.store.keep_out(self.one)
        saved = self.store.path.read_bytes()
        with patch.object(remembered, "_MAX_BYTES", len(saved)):
            with self.assertRaisesRegex(ValueError, "too much"):
                self.store.keep_out(self.two)
        self.assertEqual(self.store.path.read_bytes(), saved)

    def test_links_are_refused(self) -> None:
        elsewhere = self.root / "elsewhere"
        elsewhere.mkdir()
        memory = self.root / "memory"
        try:
            memory.symlink_to(elsewhere, target_is_directory=True)
        except (NotImplementedError, OSError) as error:
            self.skipTest(f"Symbolic links are not available: {error}")
        with self.assertRaisesRegex(ValueError, "memory folder is invalid"):
            self.store.keep_out(self.one)
        memory.unlink()
        memory.mkdir()
        self.store.path.symlink_to(elsewhere / "target.json")
        with self.assertRaisesRegex(ValueError, "are invalid"):
            self.store.load()
        self.assertEqual(list(elsewhere.iterdir()), [])


class TestEntries(RememberedFixture):

    BOAT = "Remember that the boat is in Vadstena."
    METRES = "In this project, all depths are in metres."

    def setUp(self) -> None:
        super().setUp()
        # The turns 1 to 3 are in the first chat. The second is a branch
        # that keeps the first of them, and has the turn 4.
        self.turns = {self.one: (1, 2, 3), self.two: (1, 4)}
        self.read_turns = RememberedStore._turns
        patcher = patch.object(
            RememberedStore, "_turns", autospec=True,
            side_effect=lambda _, chat: frozenset(
                map(_uuid, self.turns.get(chat, ()))))
        patcher.start()
        self.addCleanup(patcher.stop)

    def _remember(self, turn, *texts, chat=None, role="user", **options):
        return self.store.remember(
            chat or self.one, _uuid(turn), role, texts, **options)

    @staticmethod
    def _keys(entries):
        """Return the turns and positions of entries."""
        return [(int(entry.turn_uuid[:12], 16), entry.number)
                for entry in entries]

    def test_words_are_saved_with_their_turn(self) -> None:
        saved = self._remember(1, (self.BOAT, False), (self.METRES, True))
        self.assertEqual(saved.entries, (
            RememberedEntry(_uuid(1), "user", 1, self.BOAT),
            RememberedEntry(_uuid(1), "user", 2, self.METRES, True)))
        self.assertEqual(self.store.load(), saved)
        self.assertEqual(json.loads(self.store.path.read_text("utf-8")), {
            "format": "conversation-memory-remembered", "kept_out": [],
            "entries": [
                {"turn_uuid": _uuid(1), "role": "user", "number": 1,
                 "text": self.BOAT, "project": False},
                {"turn_uuid": _uuid(1), "role": "user", "number": 2,
                 "text": self.METRES, "project": True}]})
        # Without entries the file is as it was before there were any.
        self.store.forget(_uuid(1), "user")
        self.assertEqual(
            json.loads(self.store.path.read_text("utf-8")),
            {"format": "conversation-memory-remembered", "kept_out": []})

    def test_message_is_remembered_once(self) -> None:
        saved = self._remember(1, (self.BOAT, False))
        self.assertEqual(self._remember(1, ("Something else.", True)), saved)
        # Its answer is another message.
        both = self._remember(1, ("It is in Vadstena.", False),
                              role="assistant")
        self.assertEqual([entry.role for entry in both.entries],
                         ["user", "assistant"])

    def test_where_an_entry_holds(self) -> None:
        self._remember(1, (self.BOAT, False))
        self._remember(2, (self.METRES, True))
        self._remember(3, ("Always answer in German.", False))
        saved = self._remember(4, ("Never use lists.", False), chat=self.two)
        for chat, expected in ((self.one, [(1, 1), (2, 1), (3, 1)]),
                               (self.two, [(1, 1), (2, 1), (4, 1)]),
                               ("new", [(2, 1)])):
            with self.subTest(chat=chat):
                self.assertEqual(self._keys(saved.for_chat(
                    {_uuid(n) for n in self.turns.get(chat, ())})), expected)

    def test_for_the_project_counts_as_said_again(self) -> None:
        self._remember(1, (self.BOAT, False))
        self._remember(2, (self.METRES, True))
        saved = self.store.for_project(_uuid(1), "user", 1)
        self.assertEqual(self._keys(saved.entries), [(2, 1), (1, 1)])
        self.assertTrue(saved.entries[1].project)
        self.assertEqual(self.store.for_project(_uuid(2), "user", 1), saved)

    def test_whole_message_for_the_project(self) -> None:
        self._remember(1, (self.BOAT, False), (self.METRES, True),
                       ("Never use lists.", False))
        self._remember(2, ("Two lasers.", False))
        saved = self.store.for_project(_uuid(1), "user")
        self.assertEqual(self._keys(saved.entries),
                         [(1, 2), (2, 1), (1, 1), (1, 3)])
        self.assertEqual([entry.project for entry in saved.entries],
                         [True, False, True, True])
        self.assertEqual(self.store.for_project(_uuid(1), "user"), saved)

    def test_forget_one_or_all_of_a_message(self) -> None:
        self._remember(1, (self.BOAT, False), (self.METRES, True))
        self._remember(2, ("Never use lists.", False))
        saved = self.store.forget(_uuid(1), "user", 1)
        self.assertEqual(self._keys(saved.entries), [(1, 2), (2, 1)])
        for change in (self.store.forget, self.store.for_project):
            with self.assertRaisesRegex(ValueError, "not remember this"):
                change(_uuid(1), "user", 1)
        self.assertEqual(
            self._keys(self.store.forget(_uuid(1), "user").entries),
            [(2, 1)])
        with self.assertRaisesRegex(ValueError, "not remember this"):
            self.store.forget(_uuid(2), "assistant")

    def test_chats_kept_out_stay_kept_out(self) -> None:
        self.store.keep_out(self.two)
        saved = self._remember(1, (self.BOAT, False))
        self.assertEqual(saved.kept_out, {self.two})
        saved = self.store.keep_out(self.two, False)
        self.assertEqual(self._keys(saved.entries), [(1, 1)])

    def test_limits(self) -> None:
        self.turns[self.one] = range(1, 90)
        self.turns[self.two] = range(100, 190)
        for number in range(1, MOST_ENTRIES):
            self._remember(number, (f"Remark {number}.", number < 3))
        # Two more do not fit, one does.
        with self.assertRaisesRegex(RememberedLimitError, "40 things"):
            self._remember(80, ("One.", False), ("Two.", False))
        self._remember(80, ("One.", False))
        with self.assertRaises(RememberedLimitError):
            self._remember(81, ("Two.", False))
        self.assertEqual(len(self.store.load().entries), MOST_ENTRIES)
        # The other chat has only the two for the project.
        self._remember(100, ("Two.", False), chat=self.two)
        with self.assertRaisesRegex(ValueError, "up to 500 characters"):
            self._remember(101, ("x" * (LONGEST_ENTRY + 1), False),
                           chat=self.two)
        self._remember(101, ("x" * LONGEST_ENTRY, False), chat=self.two)

    def test_only_turns_of_the_chat(self) -> None:
        for turn, chat in ((4, self.one), (1, "conversation_other")):
            with self.assertRaisesRegex(ValueError, "belong to the chat"):
                self._remember(turn, (self.BOAT, False), chat=chat)
        self.assertFalse(self.store.path.exists())

    def test_turns_are_those_of_the_saved_chat(self) -> None:
        save_turns(self.chats, self.one, [
            saved_turn("Asked", turn_uuid=_uuid(7)),
        ])
        with patch.object(RememberedStore, "_turns", self.read_turns):
            self._remember(7, (self.BOAT, False))
            for chat in (self.two, "conversation_other"):
                with self.assertRaisesRegex(ValueError, "belong to the chat"):
                    self._remember(7, (self.METRES, False), chat=chat)

    def test_state_is_restored_in_a_copy_of_the_project(self) -> None:
        self._remember(1, (self.BOAT, False), (self.METRES, True))
        saved = self.store.keep_out(self.two)
        copy = RememberedStore(self.root / "copy")
        copy.project_directory.mkdir()
        self.assertEqual(copy.restore(saved), saved)
        self.assertEqual(copy.path.read_bytes(),
                         self.store.path.read_bytes())

    def test_invalid_entries_are_refused(self) -> None:
        entry = {"turn_uuid": _uuid(1), "role": "user", "number": 1,
                 "text": self.BOAT, "project": False}
        self.store.path.parent.mkdir()
        for entries in (
            [{**entry, "turn_uuid": "1"}], [{**entry, "role": "system"}],
            [{**entry, "number": 0}], [{**entry, "number": True}],
            [{**entry, "text": " "}], [{**entry, "project": 1}],
            [{**entry, "text": "x" * 501}], [{**entry, "more": 1}],
            [entry, entry],
        ):
            with self.subTest(entries=entries):
                self.store.path.write_text(json.dumps({
                    "format": "conversation-memory-remembered",
                    "kept_out": [], "entries": entries}), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "are invalid"):
                    self.store.load()

    def test_stale_and_parallel_changes(self) -> None:
        first = self._remember(1, (self.BOAT, False))
        self._remember(2, (self.METRES, True))
        stale = {"expected_revision": first.revision}
        for change in (
            lambda: self._remember(3, ("Never use lists.", False), **stale),
            lambda: self.store.forget(_uuid(1), "user", **stale),
            lambda: self.store.for_project(_uuid(1), "user", 1, **stale),
        ):
            with self.assertRaises(RememberedConflictError):
                change()
        # Another writer who is done soon is waited for.
        lock = ConversationFileLock(self.store.path)
        lock.acquire()
        timer = Timer(0.1, lock.release)
        timer.start()
        self.addCleanup(timer.join)
        self.assertEqual(
            self._keys(self.store.forget(_uuid(1), "user").entries),
            [(2, 1)])


if __name__ == "__main__":
    unittest.main()
