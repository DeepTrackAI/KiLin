"""Verify the lookup of earlier messages for a question about them.

The fixtures are deterministic: they exercise relevance and provenance
independently of a particular local embedding model.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import unittest

from kilin import rag
from kilin.conversation_memory.index import (
    MemoryIndex, MemoryOrigin, MemoryRecord, memory_fingerprint,
)
from kilin.conversation_memory.models import new_turn_uuid
from kilin.conversation_memory.recall import recall_topic
from kilin.conversation_memory.retrieval import search_memory
from tests.kilin._conversation_support import FakeEmbedding


class TestConversationMemoryRecall(unittest.TestCase):
    def setUp(self):
        self.embedding = FakeEmbedding()
        self.records = tuple(self._record(text, role) for text, role in (
            ("Did we consider optical tweezers for embryo experiments?",
             "user"),
            ("We could use a force clamp instrument.", "assistant"),
            ("Brainstorm a holographic microscopy project.", "user"),
            ("Consider high-throughput calibration.", "assistant"),
        ))
        self.index = MemoryIndex("model-A", self.records, {
            record.fingerprint: tuple(FakeEmbedding._vector(record.text))
            for record in self.records
        })

    @staticmethod
    def _record(text, role):
        return MemoryRecord(
            new_turn_uuid(), role, text, "2026-11-15T10:00:00+00:00",
            memory_fingerprint(role, text), 0,
            (MemoryOrigin("conversation_1", 1),),
        )

    def test_only_explicit_first_person_history_questions_match(self):
        fixtures = {
            "Did we discuss optical tweezers?": "optical tweezers",
            "Have we talked about embryo tracking?": "embryo tracking",
            "Do you remember if we discussed optical tweezers?":
                "optical tweezers",
            "What did we conclude about sample drift?": "sample drift",
            "Explain optical tweezers": None,
            "What does the article discuss about optical tweezers?": None,
            "Can we discuss optical tweezers?": None,
            "Did we?": None,
            "Did we discuss AI?": None,
            "Did we discuss 'drift'?": "drift",
            "Did we discuss\noptical tweezers?": None,
            " ": None,
        }
        for question, expected in fixtures.items():
            with self.subTest(question=question):
                self.assertEqual(recall_topic(question), expected)
        with self.assertRaisesRegex(ValueError, "must be text"):
            recall_topic(None)

    def test_unrelated_history_is_not_proof_of_prior_discussion(self):
        hits = search_memory(
            "Did we discuss free energy landscapes?", self.index,
            self.embedding, recall_topic="free energy landscapes",
            max_hits=4, max_tokens=1500,
        )
        self.assertEqual(hits, ())
        self.assertEqual(self.embedding.queries, [])
        prompt = rag._answer_prompt(
            "Did we discuss free energy landscapes?", (),
            memory_recall_checked=True,
        )
        self.assertIn("cannot verify", prompt)
        self.assertIn("No matching eligible", prompt)
        self.assertNotIn("never discussed", prompt.split(
            "HISTORICAL LOOKUP:")[0])

    def test_user_question_is_not_an_accepted_conclusion(self):
        hits = search_memory(
            "Did we discuss optical tweezers?", self.index,
            self.embedding, recall_topic="optical tweezers",
            max_hits=4, max_tokens=1500,
        )
        prompt = rag._answer_prompt(
            "Did we discuss optical tweezers?", (),
            memory_hits=hits, memory_recall_checked=True,
        )
        self.assertIn("researcher raised a topic", prompt)
        self.assertIn("not an accepted decision", prompt)
        self.assertNotIn(
            "PROJECT SOURCE EVIDENCE (numbered", prompt
        )


if __name__ == "__main__":
    unittest.main()
