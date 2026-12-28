"""Test independent, incremental conversation-memory indexing and origins.

The tests use real project-owned checkpoints and feedback without models.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kilin import _conversation_values
from kilin.conversation_format import (
    conversation_state, read_conversation_json,
)
from kilin.conversation_memory import index as memory_index
from kilin.conversation_memory.feedback import FeedbackStore
from kilin.conversation_memory.index import (
    MemoryOrigin, memory_fingerprint, synchronize_memory,
)
from kilin.conversation_memory.persistence import (
    memory_index_path, read_memory_index, write_memory_index,
)
from kilin.conversations import ConversationStore
from kilin.project_type import project_type
from kilin.regeneration import REPLACES_FIELD
from tests.kilin._rag_support import _turn
from tests.kilin._conversation_support import FakeEmbedding, save_turns


class TestConversationMemoryIndex(unittest.TestCase):
    def setUp(self):
        holder = TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.root = Path(holder.name).resolve()
        (self.root / "indexes").mkdir()
        self.store = ConversationStore(self.root)
        self.main = self.store.create()
        self.embedding = FakeEmbedding()
        # What other tests have read must not count here.
        observed = patch.dict(memory_index._OBSERVED_MANIFESTS, clear=True)
        observed.start()
        self.addCleanup(observed.stop)
        original = project_type("code")
        self.config = replace(
            original,
            conversation_memory=replace(
                original.conversation_memory, enabled=True,
            ),
        )
        self.turns = [
            _turn("What is a foldon?", "A foldon is a candidate unit.",
                  parameters={"intent": "code_explanation"}),
            _turn("Give a file overview", "This is a file overview.",
                  parameters={"intent": "project_inventory"}),
            _turn("Good morning", "Hello!",
                  parameters={"intent": "small_talk"}),
        ]
        save_turns(self.store, self.main, self.turns)

    def _sync(self, model="model-A"):
        return synchronize_memory(
            self.root, self.config, self.embedding,
            model_identity=model,
        )

    def test_defaults_intents_questions_and_selected_answers(self):
        index = self._sync()
        self.assertTrue(index.changed)
        self.assertEqual(index.embedded_count, 1)
        self.assertEqual(
            {(entry.role, entry.text) for entry in index.records},
            {("user", "What is a foldon?")},
        )
        self.assertEqual(len(self.embedding.embedded), 1)
        self.assertTrue(memory_index_path(self.root).is_file())
        second = self._sync()
        self.assertFalse(second.changed)
        self.assertEqual(second.embedded_count, 0)
        self.assertEqual(len(self.embedding.embedded), 1)

    def test_replaced_answer_stays_only_where_it_is_in_use(self):
        self.config = replace(self.config, conversation_memory=replace(
            self.config.conversation_memory, answers="all"))
        old = self.turns[0]
        new = _turn(old.question, "A foldon folds as one unit.", parameters={
            "intent": "code_explanation",
            REPLACES_FIELD: old.conversation_turn_uuid})
        branch = self.store.create(
            branch_from=self.main.conversation_id, turn_count=1)
        save_turns(self.store, self.main, [old, new])
        found = {(entry.role, entry.text): [
            (origin.conversation_id, origin.turn_number)
            for origin in entry.origins] for entry in self._sync().records
            if entry.turn_uuid == new.conversation_turn_uuid}
        here = [(self.main.conversation_id, 2)]
        self.assertEqual(found, {("user", old.question): here,
                                 ("assistant", new.answer): here})
        replaced = [entry for entry in self._sync().records
                    if entry.turn_uuid == old.conversation_turn_uuid]
        self.assertEqual({entry.role for entry in replaced},
                         {"user", "assistant"})
        self.assertEqual({entry.origins for entry in replaced}, {
            (MemoryOrigin(branch.conversation_id, 1),)})
        self.store.archive(branch.conversation_id)
        self.assertEqual({entry.turn_uuid for entry in self._sync().records},
                         {new.conversation_turn_uuid})

    def test_explicit_intent_and_hard_never(self):
        feedback = FeedbackStore(self.root)
        feedback.update(
            self.main.conversation_id,
            self.turns[1].conversation_turn_uuid,
            "user", saved=True, reaction="neutral",
        )
        feedback.update(
            self.main.conversation_id,
            self.turns[2].conversation_turn_uuid,
            "user", saved=True, reaction="liked",
        )
        index = self._sync()
        self.assertEqual(
            {(entry.role, entry.text) for entry in index.records},
            {("user", "What is a foldon?"),
             ("user", "Give a file overview")},
        )
        self.assertNotIn("Good morning", self.embedding.embedded)

    def test_feedback_roles_dislikes_and_reversal(self):
        feedback = FeedbackStore(self.root)
        uuid = self.turns[0].conversation_turn_uuid
        feedback.update(
            self.main.conversation_id, uuid,
            "assistant", saved=True, reaction="liked",
        )
        first = self._sync()
        answers = [entry for entry in first.records
                   if entry.role == "assistant"]
        self.assertEqual(len(answers), 1)
        self.assertEqual(answers[0].priority, 2)
        self.assertEqual(first.embedded_count, 2)
        feedback.update(
            self.main.conversation_id, uuid,
            "assistant", saved=True, reaction="disliked",
        )
        removed = self._sync()
        self.assertFalse(any(
            entry.role == "assistant" for entry in removed.records
        ))
        self.assertTrue(any(
            entry.role == "user" for entry in removed.records
        ))
        feedback.update(
            self.main.conversation_id, uuid,
            "assistant", saved=True, reaction="neutral",
        )
        restored = self._sync()
        self.assertEqual(len(restored.records), 2)
        # An excluded vector can be rebuilt, but never changes its identity.
        self.assertEqual(
            restored.records[0].fingerprint,
            memory_fingerprint(
                restored.records[0].role, restored.records[0].text
            ),
        )

    def test_rejected_thinking_is_never_indexed(self):
        """Keep diagnostics out of memory even after a successful retry."""

        first = self.turns[0]
        first.parameters["incomplete_thinking"] = "Rejected reasoning"
        first.parameters["incomplete_answer"] = "Rejected draft"
        save_turns(self.store, self.main, self.turns)
        FeedbackStore(self.root).update(
            self.main.conversation_id, first.conversation_turn_uuid,
            "assistant", saved=True, reaction="liked",
        )
        recovered = self._sync()
        self.assertIn(
            first.answer, [entry.text for entry in recovered.records]
        )
        self.assertNotIn("Rejected reasoning", self.embedding.embedded)
        self.assertNotIn("Rejected draft", self.embedding.embedded)
        for answer, completion in (
            (first.answer, {"status": "incomplete"}),
            ("<think>Rejected reasoning</think>", None),
        ):
            save_turns(self.store, self.main, [replace(
                first, answer=answer,
                parameters={**first.parameters, "completion": completion},
            )])
            self.assertEqual(
                [entry.role for entry in self._sync().records], ["user"],
            )

    def test_long_messages_are_cut_and_many_are_embedded_in_parts(self):
        save_turns(self.store, self.main, [_turn(
            f"{number}. " + "x" * 12_000,
            parameters={"intent": "code_explanation"},
        ) for number in range(10, 35)])
        with patch.object(self.embedding, "embed_documents",
                          wraps=self.embedding.embed_documents) as embed:
            index = self._sync()
        self.assertEqual([len(call.args[0]) for call in embed.call_args_list],
                         [24, 1])
        self.assertEqual({len(entry.text) for entry in index.records},
                         {12_000})
        self.assertEqual(len(index.vectors), 25)

    def test_equal_words_of_one_role_share_a_fingerprint(self):
        first = memory_fingerprint("user", " What is\n a  foldon? ")
        self.assertEqual(first, memory_fingerprint("user",
                                                   "What is a foldon?"))
        self.assertNotEqual(first, memory_fingerprint("user",
                                                      "What isa foldon?"))
        self.assertNotEqual(first, memory_fingerprint("assistant",
                                                      "What is a foldon?"))
        self.assertNotIn("Rejected reasoning", self.embedding.embedded)
        self.assertNotIn("Rejected draft", self.embedding.embedded)

    def test_branch_reuses_identity_and_duplicate_vectors(self):
        other = self.store.create(branch_from=self.main.conversation_id)
        shared = self.turns[0]
        duplicate = _turn(
            "What is a foldon?", "A different answer to that question.",
            parameters={"intent": "code_explanation"},
        )
        save_turns(self.store, other, [*self.turns, duplicate])
        index = self._sync()
        question_entries = [
            entry for entry in index.records
            if entry.text == "What is a foldon?"
        ]
        self.assertEqual(len(question_entries), 2)
        self.assertEqual(
            question_entries[0].fingerprint,
            question_entries[1].fingerprint,
        )
        shared_entry = next(
            entry for entry in index.records
            if entry.turn_uuid == shared.conversation_turn_uuid
        )
        self.assertEqual(len(shared_entry.origins), 2)
        self.assertEqual(index.embedded_count, 1)
        self.assertEqual(len(index.vectors), 1)
        self.assertIn(
            duplicate.conversation_turn_uuid,
            [entry.turn_uuid for entry in question_entries],
        )

    def test_archives_and_deleted_files_are_not_memory_origins(self):
        other = self.store.create(branch_from=self.main.conversation_id)
        self._sync()
        archive_path = self.store.archive(self.main.conversation_id)[1]
        self.assertTrue(archive_path.is_file())
        with_branch = self._sync()
        self.assertEqual(len(with_branch.records), 1)
        self.assertEqual(
            with_branch.records[0].origins[0].conversation_id,
            other.conversation_id,
        )
        self.store.archive(other.conversation_id)
        removed = self._sync()
        self.assertEqual(removed.records, ())
        self.assertEqual(removed.vectors, {})

    def test_diagnostics_are_read_once_and_change_nothing(self):
        self._sync()
        path = memory_index_path(self.root)
        saved = path.read_bytes()
        chat = self.store.state_path(self.main)
        data = json.loads(chat.read_text(encoding="utf-8"))
        data["diagnostic_only"] = {"progress": "retrieving"}
        chat.write_text(json.dumps(data), encoding="utf-8")
        with patch.object(
            memory_index, "_read_records", wraps=memory_index._read_records,
        ) as reading:
            for _ in range(2):
                repeated = self._sync()
                self.assertFalse(repeated.changed)
                self.assertEqual(repeated.embedded_count, 0)
        reading.assert_called_once()
        self.assertEqual(path.read_bytes(), saved)
        self.assertEqual(len(self.embedding.embedded), 1)

    def test_each_project_is_read_once_until_it_changes(self):
        other = self.root / "other"
        copytree(self.root / "logs", other / "logs")
        with patch.object(
            memory_index, "_read_records", wraps=memory_index._read_records,
        ) as reading:
            for root, reads in ((self.root, 1), (other, 2), (self.root, 2),
                                (other, 2)):
                synchronize_memory(root, self.config, self.embedding,
                                   model_identity="model-A")
                self.assertEqual(reading.call_count, reads)
            save_turns(self.store, self.main, self.turns[:1])
            self._sync()
        self.assertEqual(reading.call_count, 3)

    def test_kept_messages_give_the_same_records(self):
        """Read only chats that changed, and find everything as before."""
        other = self.store.create()
        third = self.store.create()
        save_turns(self.store, other, [_turn(
            "What is a trap?", "A trap holds a bead.",
            parameters={"intent": "code_explanation"})])
        kept = memory_index.SavedMessages()
        read = []

        def note(text):
            read.append(text)
            return read_conversation_json(text)

        def records(messages):
            """Read as a process does that has not read anything yet."""
            with patch.dict(memory_index._OBSERVED_MANIFESTS, clear=True):
                return synchronize_memory(
                    self.root, self.config, self.embedding,
                    model_identity="model-A", messages=messages,
                ).records

        def change(turns):
            """Give the third chat other turns, a long time ago."""
            save_turns(self.store, third, turns)
            for chat in self.store.conversations():
                os.utime(self.store.state_path(chat), ns=(0, 0))

        steps = (
            # The first time, all chats are read, then only the third.
            (lambda: change([]), 3),
            (lambda: change([self.turns[0]]), 1),
            (lambda: change([_turn(
                "What is a lens?", "Glass.",
                parameters={"intent": "code_explanation"})]), 1),
            (lambda: self.store.archive(third.conversation_id), 0),
            (lambda: self.store.archive(other.conversation_id), 0),
        )
        with patch.object(_conversation_values, "read_conversation_json",
                          side_effect=note):
            for number, (step, reads) in enumerate(steps):
                with self.subTest(step=number):
                    step()
                    read.clear()
                    found = records(kept)
                    self.assertEqual(len(read), reads)
                    self.assertEqual(found, records(None))
        self.assertEqual([entry.text for entry in found],
                         ["What is a foldon?"])
        # Nothing is kept of a chat that is gone.
        self.assertEqual(len(kept._values), 1)

    def test_answers_none_removes_even_a_liked_answer(self):
        feedback = FeedbackStore(self.root)
        feedback.update(
            self.main.conversation_id,
            self.turns[0].conversation_turn_uuid,
            "assistant", saved=False, reaction="liked",
        )
        old = self._sync()
        self.assertEqual(len(old.records), 2)
        self.config = replace(
            self.config,
            conversation_memory=replace(
                self.config.conversation_memory, answers="none",
            ),
        )
        changed = self._sync()
        self.assertEqual([entry.role for entry in changed.records], ["user"])
        self.assertTrue(changed.changed)
        self.assertEqual(changed.embedded_count, 0)

    def test_wrong_embeddings_preserve_the_previous_index(self):
        self._sync()
        previous = memory_index_path(self.root).read_bytes()
        self.turns.append(_turn(
            "What is a candidate mechanism?", "A new question.",
            parameters={"intent": "code_explanation"},
        ))
        save_turns(self.store, self.main, self.turns)
        for vectors, message in (
            ([[1.0, 0.0]], "dimensions"), ([], "count"),
            ([[1.0, 0.0, 0.0]] * 2, "count"), ([[]], "invalid"),
            (["abc"], "invalid"), ([[1.0, 0.0, True]], "invalid"),
            ([[1.0, 0.0, float("nan")]], "invalid"),
        ):
            with self.subTest(vectors=vectors), patch.object(
                self.embedding, "embed_documents", return_value=vectors,
            ), self.assertRaisesRegex(ValueError, message):
                self._sync()
        self.assertEqual(memory_index_path(self.root).read_bytes(),
                         previous)
        self.assertEqual(self._sync().embedded_count, 1)

    def test_other_model_or_damaged_index_is_embedded_again(self):
        expected = self._sync()
        path = memory_index_path(self.root)
        saved = {key: value for key, value in read_memory_index(path).items()
                 if key != "format"}
        [record], [(key, vector)] = saved["records"], saved["vectors"].items()
        for change in (
            {"model_identity": "model-B"}, {"vectors": []}, {"records": {}},
            {"vectors": {"other": vector}}, {"vectors": {key: []}},
            {"vectors": {key: vector, "a" * 64: [1.0]}}, {"vectors": {}},
            *({"records": [record | wrong]} for wrong in (
                {"role": "system"}, {"text": 1}, {"text": "Changed"},
                {"priority": 3}, {"origins": [{}]}, {"origins": 1},
                {"more": 1},
            )),
        ):
            with self.subTest(change=change):
                write_memory_index(path, saved | change)
                rebuilt = self._sync()
                self.assertTrue(rebuilt.changed)
                self.assertEqual(rebuilt.embedded_count, 1)
                self.assertEqual(rebuilt.records, expected.records)
                self.assertEqual(rebuilt.vectors, expected.vectors)
                self.assertFalse(self._sync().changed)

    def test_only_files_of_chats_in_their_folder_are_read(self):
        folder = self.root / "logs/traces"
        chat = self.store.state_path(self.main)
        (folder / "conversation_folder.json").mkdir()
        (folder / "notes.json").write_text("{", encoding="utf-8")
        self.assertEqual(len(self._sync().records), 1)
        size = chat.stat().st_size
        with patch.object(memory_index, "_MAX_CONVERSATION_BYTES", size - 1):
            with self.assertRaisesRegex(ValueError, "exceeds the memory"):
                self._sync()
        elsewhere = self.root / "elsewhere"
        for link, message in ((chat, "linked files"),
                              (folder, "must not be a link")):
            link.rename(elsewhere)
            try:
                link.symlink_to(elsewhere, target_is_directory=link == folder)
            except (NotImplementedError, OSError) as error:
                self.skipTest(f"Symbolic links are not available: {error}")
            with self.assertRaisesRegex(ValueError, message):
                self._sync()
            link.unlink()
            elsewhere.rename(link)
        folder.rename(elsewhere)
        self.assertEqual(self._sync().records, ())
        folder.write_text("", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "folder is invalid"):
            self._sync()

    def test_branches_cannot_disagree_on_a_turn(self):
        branch = self.store.create(branch_from=self.main.conversation_id)
        self._sync()
        save_turns(self.store, branch, [
            replace(self.turns[0], question="What is a fold?"),
        ])
        with self.assertRaisesRegex(ValueError, "Branches disagree"):
            self._sync()

    def test_disabled_has_no_io_or_embedding_operations(self):
        self.config = replace(
            self.config,
            conversation_memory=replace(
                self.config.conversation_memory, enabled=False,
            ),
        )
        result = self._sync()
        self.assertFalse(result.changed)
        self.assertFalse(memory_index_path(self.root).exists())
        self.assertEqual(self.embedding.embedded, [])

    def test_exclusion_survives_save_like_and_index_rebuild(self):
        uuid = self.turns[0].conversation_turn_uuid
        feedback = FeedbackStore(self.root)
        current = feedback.update(
            self.main.conversation_id, uuid, "assistant",
            saved=True, reaction="liked",
        )
        self.assertEqual(len(self._sync().records), 2)
        after = feedback.update(
            self.main.conversation_id, uuid, "assistant",
            saved=None, reaction=None, excluded=True,
            expected_revision=current.revision,
        )
        self.assertTrue(after.get(uuid, "assistant").excluded)
        self.assertTrue(after.get(uuid, "assistant").saved)
        indexed = self._sync()
        self.assertEqual([r.role for r in indexed.records], ["user"])
        feedback.update(
            self.main.conversation_id, uuid, "assistant",
            saved=True, reaction="liked",
        )
        self.assertEqual([r.role for r in self._sync().records], ["user"])
        restored = feedback.update(
            self.main.conversation_id, uuid, "assistant",
            saved=None, reaction=None, excluded=False,
        )
        self.assertFalse(restored.get(uuid, "assistant").excluded)
        self.assertEqual(len(self._sync().records), 2)

    def test_branch_exclusion_is_shared_by_turn_identity(self):
        branch = self.store.create(
            branch_from=self.main.conversation_id, turn_count=1
        )
        feedback = FeedbackStore(self.root)
        feedback.update(
            branch.conversation_id, self.turns[0].conversation_turn_uuid,
            "user", saved=None, reaction=None, excluded=True,
        )
        self.assertEqual(self._sync().records, ())
        self.store.archive(branch.conversation_id)
        self.assertEqual(self._sync().records, ())

    def test_checkpoint_edit_invalidates_diagnostic_stat_cache(self):
        self._sync()
        path = self.store.state_path(self.main)
        data = json.loads(path.read_text())
        data["diagnostics"] = {"progress": 1}
        path.write_text(json.dumps(data), encoding="utf-8")
        self._sync()
        data = json.loads(path.read_text())
        conversation_state(data)["turns"][0]["question"] = (
            "Could optical tweezers measure protein kinetics?"
        )
        path.write_text(json.dumps(data), encoding="utf-8")
        index = self._sync()
        self.assertTrue(index.changed)
        self.assertIn("protein kinetics", index.records[0].text)
        self.assertTrue(memory_index_path(self.root).exists())


if __name__ == "__main__":
    unittest.main()
