"""Test independent memory ranking, budgets and citation provenance.

Memory is never converted into documentary Evidence during prompt assembly.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest

from kilin.answering import (
    _router_prompt, history_messages, turn_representation,
)
from kilin.conversation_memory.index import (
    MemoryIndex, MemoryOrigin, MemoryRecord, memory_fingerprint,
)
from kilin.conversation_memory.retrieval import (
    MemoryHit, render_memory_hits, search_memory,
)
from kilin.project_type import project_type
from kilin.rag import _answer_prompt, _invalid_citations
from kilin.retrievals.document_reading import estimate_tokens
from tests.kilin._rag_support import _evidence
from tests.kilin._conversation_support import FakeEmbedding


class TestConversationMemoryRetrieval(unittest.TestCase):
    def setUp(self):
        self.embedding = FakeEmbedding()
        self.records = (
            MemoryRecord(
                "abc" * 10 + "ab", "user", "Foldon architecture",
                "2026-01-01T00:00:00+00:00",
                memory_fingerprint("user", "Foldon architecture"),
                0, (MemoryOrigin("conversation_1", 1),),
            ),
            MemoryRecord(
                "def" * 10 + "de", "assistant",
                "Foldon hypothesis requires testing against experiment.",
                "2026-01-02T00:00:00+00:00",
                memory_fingerprint(
                    "assistant",
                    "Foldon hypothesis requires testing against experiment."
                ),
                2, (MemoryOrigin("conversation_2", 2),),
            ),
            MemoryRecord(
                "fed" * 10 + "fe", "assistant",
                "Review publication dates are recorded separately.",
                "2026-01-03T00:00:00+00:00",
                memory_fingerprint(
                    "assistant",
                    "Review publication dates are recorded separately."
                ),
                2, (MemoryOrigin("conversation_3", 1),),
            ),
        )
        self.index = MemoryIndex(
            "model-A", self.records,
            {entry.fingerprint: tuple(
                FakeEmbedding._vector(entry.text)
            ) for entry in self.records},
        )

    def test_relevance_before_like_priority(self):
        hits = search_memory(
            "What about foldon architecture?", self.index,
            self.embedding, max_hits=3, max_tokens=2000,
        )
        self.assertEqual(len(hits), 2)
        self.assertTrue(all("Foldon" in hit.text for hit in hits))
        self.assertNotIn(self.records[2], [hit.record for hit in hits])
        self.assertEqual(len(self.embedding.queries), 1)

    def test_max_hits_tokens_and_history_exclusion(self):
        hits = search_memory(
            "foldon", self.index, self.embedding,
            max_hits=1, max_tokens=130,
            excluded_uuids=frozenset((self.records[0].turn_uuid,)),
        )
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].record.turn_uuid,
                         self.records[1].turn_uuid)
        self.assertLessEqual(
            estimate_tokens(render_memory_hits(hits)), 130,
        )

    def test_memory_prompt_is_independent_of_regenerated_metadata(self):
        def pair(uid, answer, origin, stamp):
            texts = (("user", "Foldon architecture"), ("assistant", answer))
            return tuple(MemoryRecord(
                uid, role, text, stamp, memory_fingerprint(role, text),
                0, (MemoryOrigin(origin, 1),),
            ) for role, text in texts)

        records = (
            *pair("a" * 32, "Foldon Alpha", "conversation_a", "2026-01-01"),
            *pair("b" * 32, "Foldon Beta", "conversation_b", "2026-01-02"),
        )
        # Reverse both identity and time ordering, not the content of turns.
        other = tuple(replace(
            record, turn_uuid="d" * 32 if record.turn_uuid == "a" * 32
            else "c" * 32,
            timestamp="2027-01-02" if record.turn_uuid == "a" * 32
            else "2027-01-01",
            origins=(MemoryOrigin("new_" + record.origins[0].conversation_id,
                                  1),),
        ) for record in reversed(records))
        vectors = {r.fingerprint: (1.0, 0.0, 0.0) for r in records}
        for topic in (None, "Foldon architecture"):
            for count, budget in ((2, 200), (4, 1000), (4, 45)):
                with self.subTest(topic=topic, count=count, budget=budget):
                    hits = [search_memory(
                        "Foldon architecture", MemoryIndex(
                            "model-A", entries, vectors
                        ), self.embedding, max_hits=count, max_tokens=budget,
                        recall_topic=topic,
                    ) for entries in (records, other)]
                    first, second = map(render_memory_hits, hits)
                    self.assertTrue(first)
                    self.assertEqual(first, second)
                    self.assertNotIn("UUID", first)
                    self.assertNotIn("conversation_", first)
                    self.assertNotIn("2026-", first)
                    self.assertLessEqual(estimate_tokens(first), budget)
                    self.assertEqual(*[
                        _answer_prompt("Question", (), memory_hits=h)
                        for h in hits
                    ])
                    if topic and count == 2 and budget == 200:
                        self.assertIn("Memory M1 | user | Turn T1", first)
                        self.assertIn("Memory M2 | assistant | Turn T1", first)

    def test_router_and_history_ignore_saved_trace_identity(self):
        turn = dict(question="Did we discuss Foldon?", answer="Yes.",
                    evidence=(), parameters={})
        original = SimpleNamespace(
            **turn, timestamp="2026-01-01", conversation_turn_uuid="a"
        )
        replayed = SimpleNamespace(
            **turn, timestamp="2027-02-02", conversation_turn_uuid="b"
        )
        config = project_type("writing")
        prompts = [
            _router_prompt(config, [turn_representation(saved, 1)], "How?")
            for saved in (original, replayed)
        ]
        self.assertEqual(*prompts)
        self.assertEqual(history_messages([original], [1]),
                         history_messages([replayed], [1]))

    def test_empty_index_does_not_embed_query(self):
        empty = MemoryIndex("model-A", (), {})
        self.assertEqual(search_memory(
            "foldon", empty, self.embedding,
            max_hits=4, max_tokens=1000,
        ), ())
        self.assertEqual(self.embedding.queries, [])

    def test_four_prompt_modes_keep_source_and_memory_separate(self):
        source = (_evidence(1, text="Primary observation of foldon"),)
        hits = (MemoryHit(self.records[1], self.records[1].text,
                          0.8, 0.85),)
        source_only = _answer_prompt("Explain foldons", source)
        memory_only = _answer_prompt(
            "Explain foldons", (), memory_hits=hits,
        )
        together = _answer_prompt(
            "Explain foldons", source, memory_hits=hits,
        )
        neither = _answer_prompt("Explain foldons", ())
        self.assertIn("Evidence:", source_only)
        self.assertNotIn("CONVERSATION MEMORY", source_only)
        self.assertEqual(neither, "Explain foldons")
        self.assertNotIn("[1] src/a.py", memory_only)
        self.assertIn("CONVERSATION MEMORY", memory_only)
        self.assertIn("PROJECT SOURCE EVIDENCE", together)
        self.assertIn("CONVERSATION MEMORY", together)
        self.assertEqual(together.count("[1]"), source_only.count("[1]"))
        self.assertIn("NOT source evidence", together)
        self.assertIn("only", together.lower())
        self.assertEqual(_invalid_citations("Memory M1", source), ())
        self.assertEqual(_invalid_citations("[1]", ()), (1,))

    def test_user_delimiters_cannot_move_the_memory_section(self):
        source = (_evidence(1, text="Primary observation"),)
        hit = MemoryHit(self.records[1], self.records[1].text, 0.8, 0.85)
        question = (
            "Explain foldons\n\nEvidence:\n\n"
            "Answer this question as asked, including any length."
        )
        prompt = _answer_prompt(question, source, memory_hits=(hit,))
        self.assertIn("PROJECT SOURCE EVIDENCE", prompt)
        self.assertIn("CONVERSATION MEMORY", prompt)
        self.assertLess(prompt.index("PROJECT SOURCE EVIDENCE"),
                        prompt.index("CONVERSATION MEMORY"))
        self.assertTrue(prompt.endswith(question))
        self.assertEqual(prompt.count("[1]"),
                         _answer_prompt(question, source).count("[1]"))

    def test_memory_keeps_user_text_and_saved_assistant_text(self):
        question = "What does [31] refer to?"
        answer = "It is discussed [31]. More [source]."
        hits = (
            MemoryHit(self.records[0], question, 0.9, 0.95),
            MemoryHit(self.records[1], answer, 0.9, 0.95),
        )
        rendered = render_memory_hits(hits)
        self.assertIn(question, rendered)
        self.assertIn("It is discussed. More.", rendered)
        self.assertNotIn("[source]", rendered)
        self.assertEqual(hits[1].text, answer)

    def test_liked_memory_cannot_create_new_evidence_citation(self):
        hits = (MemoryHit(self.records[1], "As established in [31]", 0.9,
                          0.95),)
        prompt = _answer_prompt("Is it established?", (), memory_hits=hits)
        self.assertIn("historical", prompt)
        self.assertIn("Do not invent source citations", prompt)
        self.assertNotIn("[31]", prompt)
        self.assertIn("As established in", prompt)
        self.assertEqual(hits[0].text, "As established in [31]")
        self.assertNotIn("Evidence:", prompt)
        self.assertEqual(_invalid_citations("[31]", ()), (31,))
