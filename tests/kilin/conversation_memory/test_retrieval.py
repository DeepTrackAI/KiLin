"""Test turn-based memory retrieval and feedback-aware context allocation.

The fixtures control query and record embeddings independently. They test
retrieval contracts without requiring a language model or a project index.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import replace
from math import sqrt
import unittest

from kilin.conversation_memory.index import (
    MemoryIndex, MemoryOrigin, MemoryRecord, memory_fingerprint,
)
from kilin.conversation_memory.retrieval import (
    MemoryHit, render_memory_hits, search_memory,
)
from kilin.retrievals.document_reading import estimate_tokens


class _Embedding:
    """Count queries and return a fixed vector for controlled fixtures."""

    def __init__(self):
        self.queries = []

    def embed_query(self, text):
        self.queries.append(text)
        return [1.0, 0.0]


class TestTurnMemoryRetrieval(unittest.TestCase):
    def setUp(self):
        self.embedding = _Embedding()

    @staticmethod
    def _record(number, role, text, priority=0):
        return MemoryRecord(
            f"00000000000040008000{number:012x}", role, text,
            "2026-01-01T00:00:00+00:00", memory_fingerprint(role, text),
            priority, (MemoryOrigin("conversation_1", number),),
        )

    def _search(self, entries, *, count=4, budget=2000, topic=None,
                excluded=frozenset(), query="optical tweezers"):
        records = tuple(record for record, _ in entries)
        index = MemoryIndex("synthetic", records, {
            record.fingerprint: (cosine, sqrt(1 - cosine ** 2))
            for record, cosine in entries
        })
        return search_memory(
            query, index, self.embedding, max_hits=count, max_tokens=budget,
            excluded_uuids=excluded, recall_topic=topic,
        )

    def _pair(self, number, *, priority=0, question=None, answer=None):
        return (
            self._record(number, "user", question or (
                f"Optical tweezers experiment {number}?"
            )),
            self._record(number, "assistant", answer or (
                f"We proposed calibration option {number}."
            ), priority),
        )

    def test_question_and_answer_driven_turns(self):
        question, answer = self._pair(1)
        for anchor in ("user", "assistant"):
            with self.subTest(anchor=anchor):
                if anchor == "assistant":
                    question, answer = self._pair(
                        1, question="What was the conclusion?",
                        answer="Optical tweezers calibration is needed.",
                    )
                entries = tuple((item, float(item.role == anchor))
                                for item in (question, answer))
                hits = self._search(entries, count=1)
                self.assertEqual([hit.record for hit in hits],
                                 [question, answer])
                self.assertEqual([hit.matched for hit in hits],
                                 [anchor == "user", anchor == "assistant"])
                self.assertEqual(hits[0].turn_score, hits[1].turn_score)
                self.assertEqual(hits[0].record.turn_uuid,
                                 hits[1].record.turn_uuid)
        self.assertEqual(len(self.embedding.queries), 2)

    def test_independent_matches_count_once_and_keep_roles(self):
        question, answer = self._pair(
            1, answer="Optical tweezers calibration was suggested."
        )
        hits = self._search(((answer, 1.0), (question, 1.0)), count=1)
        self.assertEqual([hit.record for hit in hits], [question, answer])
        self.assertTrue(all(hit.matched for hit in hits))
        self.assertIn("Memory M2 | assistant | Turn T1",
                      render_memory_hits(hits))

    def test_paired_reply_strips_historical_citations(self):
        question, answer = self._pair(
            1, question="Optical tweezers [1]?",
            answer="Calibration was suggested [2].", priority=2,
        )
        for topic in (None, "optical tweezers"):
            with self.subTest(topic=topic):
                hits = self._search(
                    ((question, 1.0), (answer, 0.0)), topic=topic,
                )
                self.assertEqual(hits[1].text, "Calibration was suggested.")
                self.assertEqual(hits[1].record.text, answer.text)
                rendered = render_memory_hits(hits)
                self.assertIn("[1]", rendered)
                self.assertNotIn("[2]", rendered)

    def test_feedback_on_nonmatching_reply_prioritizes_its_turn(self):
        neutral = self._pair(1)
        saved = self._pair(2, priority=1)
        liked = self._pair(3, priority=2)
        unrelated = self._pair(
            4, priority=2, question="Grant administration?",
            answer="The reimbursement form is required.",
        )
        entries = []
        for pair, cosine in ((neutral, 1.0), (saved, 0.94), (liked, 0.8),
                             (unrelated, 0.0)):
            entries.extend(((pair[0], cosine), (pair[1], 0.0)))
        hits = self._search(entries, count=3)
        self.assertEqual([hit.record for hit in hits],
                         [*liked, *saved, *neutral])
        self.assertFalse(hits[1].matched)
        self.assertAlmostEqual(hits[0].turn_score, 1.10)
        self.assertNotIn(unrelated[0], [hit.record for hit in hits])
        self.assertEqual(len(self.embedding.queries), 1)

    def test_only_eligible_counterparts_and_no_history_duplicates(self):
        question, answer = self._pair(1, priority=2)
        # An ineligible reply is not present in the synchronized index.
        hits = self._search(((question, 1.0),), count=1)
        self.assertEqual([hit.record for hit in hits], [question])
        self.assertEqual(self._search(
            ((question, 1.0), (answer, 1.0)),
            excluded=frozenset((question.turn_uuid,)),
        ), ())
        hits = self._search(((answer, 1.0),), query="calibration option")
        self.assertEqual([hit.record for hit in hits], [answer])

    def test_feedback_cannot_rescue_lexically_suppressed_turn(self):
        target = self._pair(1)
        other = self._pair(
            2, priority=2, question="Cell segmentation pipeline?",
            answer="Use a convolutional network.",
        )
        hits = self._search(tuple((item, 1.0) for item in (*target, *other)))
        self.assertEqual([hit.record for hit in hits], list(target))
        self.assertFalse(hits[1].matched)

    def test_shared_question_different_answers_and_duplicate_turns(self):
        first = self._pair(1, question="Optical tweezers?", answer="Alpha.")
        second = self._pair(2, question="Optical tweezers?", answer="Beta.")
        duplicate = self._pair(
            3, priority=2, question="Optical tweezers?", answer="Alpha."
        )
        hits = self._search(tuple(
            (item, float(item.role == "user"))
            for item in (*first, *second, *duplicate)
        ))
        self.assertEqual([hit.record for hit in hits],
                         [*duplicate, *second])
        self.assertEqual(len({hit.record.turn_uuid for hit in hits}), 2)
        self.assertEqual(hits[0].record.fingerprint,
                         hits[2].record.fingerprint)

    def test_like_reserves_more_reply_text_without_starving_other_turn(self):
        answer = "Proposed calibration. " + "details\n" * 500
        neutral = self._pair(1, answer=answer)
        liked = self._pair(2, priority=2, answer=answer + "Final note.")
        hits = self._search(tuple(
            (item, float(item.role == "user"))
            for item in (*neutral, *liked)
        ), count=2, budget=300)
        self.assertEqual([hit.record for hit in hits], [*liked, *neutral])
        self.assertEqual(hits[0].text, liked[0].text)
        self.assertEqual(hits[2].text, neutral[0].text)
        self.assertGreater(len(hits[1].text), len(hits[3].text))
        self.assertGreater(len(hits[3].text), 24)
        self.assertTrue(hits[1].text.endswith("..."))
        self.assertTrue(hits[3].text.endswith("..."))
        self.assertLessEqual(estimate_tokens(render_memory_hits(hits)), 300)

    def test_short_turn_releases_unused_budget(self):
        short = self._pair(1, priority=2, answer="A small adjustment.")
        long = self._pair(2, answer="Calibration. " + "details " * 1000)
        hits = self._search(tuple(
            (item, float(item.role == "user")) for item in (*short, *long)
        ), count=2, budget=500)
        self.assertEqual([hit.record for hit in hits], [*short, *long])
        self.assertEqual(hits[1].text, short[1].text)
        self.assertGreater(len(hits[3].text), 1000)
        self.assertLessEqual(estimate_tokens(render_memory_hits(hits)), 500)

    def test_count_turns_and_bound_multiline_context(self):
        entries = tuple(
            (item, float(item.role == "user"))
            for number in range(1, 21)
            for item in self._pair(
                number, answer=("\nCalibration.\n" + "detail\n" * 200
                                + str(number))
            )
        )
        for count, budget in ((1, 128), (4, 2000), (20, 128), (20, 2000)):
            with self.subTest(count=count, budget=budget):
                hits = self._search(entries, count=count, budget=budget)
                self.assertTrue(hits)
                self.assertLessEqual(len({hit.record.turn_uuid
                                          for hit in hits}), count)
                self.assertLessEqual(
                    estimate_tokens(render_memory_hits(hits)), budget,
                )
                self.assertEqual(len(hits) % 2, 0)
                for question, answer in zip(hits[::2], hits[1::2]):
                    self.assertEqual(question.record.turn_uuid,
                                     answer.record.turn_uuid)
                    self.assertEqual((question.record.role,
                                      answer.record.role),
                                     ("user", "assistant"))
                if count == 4:
                    self.assertEqual(len(hits), 8)

    def test_historical_answer_match_can_attach_eligible_question(self):
        question, answer = self._pair(
            1, question="What did we propose?",
            answer="Optical tweezers calibration.",
        )
        hits = self._search(((question, 0.0), (answer, 0.0)), count=1,
                            topic="optical tweezers")
        self.assertEqual([hit.record for hit in hits], [question, answer])
        self.assertEqual([hit.matched for hit in hits], [False, True])
        self.assertEqual(self.embedding.queries, [])

    def test_tiny_budget_keeps_only_matching_anchor_or_nothing(self):
        question, answer = self._pair(1)
        hits = self._search(((question, 1.0), (answer, 0.0)),
                            count=1, budget=36)
        self.assertEqual([hit.record for hit in hits], [question])
        self.assertTrue(hits[0].matched)
        self.assertLessEqual(estimate_tokens(render_memory_hits(hits)), 36)
        self.assertEqual(self._search(
            ((question, 1.0), (answer, 0.0)), count=1, budget=10,
        ), ())

    def test_determinism_under_recreated_identities_and_origins(self):
        entries = tuple((item, float(item.role == "user"))
                        for n in (1, 2) for item in self._pair(n))
        regenerated = tuple((replace(
            item, turn_uuid=f"{3 - int(item.turn_uuid[-1]):032x}",
            timestamp="2027-01-01T00:00:00+00:00",
            origins=(MemoryOrigin("new_origin", item.origins[0].turn_number),),
        ), cosine) for item, cosine in reversed(entries))
        self.assertEqual(
            render_memory_hits(self._search(entries)),
            render_memory_hits(self._search(regenerated)),
        )


class _QueryEmbedding:
    """Return the same fixed query direction for every fixture."""

    def __init__(self):
        self.calls = 0

    def embed_query(self, text):
        self.calls += 1
        return [1.0, 0.0]


class TestConversationMemoryBenchmark(unittest.TestCase):
    def setUp(self):
        self.embedding = _QueryEmbedding()

    @staticmethod
    def _record(number, text, *, role="user", priority=0, turn=None):
        identifier = (
            f"00000000-0000-4000-8000-{turn or number:012x}"
        ).replace("-", "")
        return MemoryRecord(
            identifier, role, text, "2026-11-15T12:00:00+00:00",
            memory_fingerprint(role, text), priority,
            (MemoryOrigin("conversation_1", number),),
        )

    def _search(self, question, items, *, topic=None):
        records = tuple(item[0] for item in items)
        index = MemoryIndex("synthetic", records, {
            item.fingerprint: vector for item, vector in items
        })
        return search_memory(
            question, index, self.embedding, max_hits=5,
            max_tokens=2200, recall_topic=topic,
        )

    def test_keyword_anchor_rejects_equal_cosine_distractors(self):
        target = self._record(1, "Optical tweezers calibration")
        irrelevant = self._record(2, "Brainstorm art exhibition")
        another = self._record(3, "Cell segmentation pipeline")
        results = self._search("optical tweezers", (
            (target, (1.0, 0.0)),
            (irrelevant, (1.0, 0.0)),
            (another, (1.0, 0.0)),
        ))
        self.assertEqual([item.record for item in results], [target])

    def test_semantic_retrieval_remains_when_lexical_anchor_absent(self):
        relevant = self._record(1, "Particle tracking methods")
        irrelevant = self._record(2, "Grant formatting rules")
        results = self._search("analyse cell migration", (
            (relevant, (1.0, 0.0)),
            (irrelevant, (0.0, 1.0)),
        ))
        self.assertEqual([item.record for item in results], [relevant])

    def test_like_cannot_revive_irrelevant_memory(self):
        liked = self._record(
            1, "Financial reimbursement forms", priority=2
        )
        results = self._search("optical tweezers", (
            (liked, (0.0, 1.0)),
        ))
        self.assertEqual(results, ())

    def test_historical_question_includes_eligible_paired_answer(self):
        question = self._record(
            1, "Did we consider optical tweezers?", turn=7
        )
        response = self._record(
            1, "We did not establish a conclusion.",
            role="assistant", turn=7,
        )
        unrelated = self._record(2, "A grant proposal for microscopy")
        results = self._search(
            "Did we discuss optical tweezers?", (
                (question, (0.0, 1.0)),
                (response, (0.0, 1.0)),
                (unrelated, (1.0, 0.0)),
            ), topic="optical tweezers",
        )
        self.assertEqual(
            [item.record for item in results], [question, response]
        )
        self.assertEqual(self.embedding.calls, 0)

    def test_partial_topic_overlap_does_not_verify_full_history(self):
        weak = self._record(1, "Optical tweezers were mentioned.")
        results = self._search(
            "Did we discuss optical tweezers force calibration?",
            ((weak, (1.0, 0.0)),),
            topic="optical tweezers force calibration",
        )
        self.assertEqual(results, ())
        self.assertEqual(self.embedding.calls, 0)

    def test_four_matching_questions_return_four_complete_turns(self):
        """Count four turns rather than filling four message slots."""

        items = []
        for number in range(1, 5):
            question = self._record(
                number, f"Did we plan optical tweezers experiment {number}?"
            )
            answer = self._record(
                number, f"The proposed option was plan {number}.",
                role="assistant",
            )
            items.extend(((question, (0.0, 1.0)),
                          (answer, (0.0, 1.0))))
        records = tuple(item[0] for item in items)
        index = MemoryIndex("synthetic", records, {
            record.fingerprint: vector for record, vector in items
        })
        hits = search_memory(
            "What did we decide about optical tweezers?", index,
            self.embedding, max_hits=4, max_tokens=2200,
            recall_topic="optical tweezers",
        )
        self.assertEqual([hit.record.role for hit in hits],
                         ["user", "assistant"] * 4)
        self.assertEqual(len({hit.record.turn_uuid for hit in hits}), 4)
        for question, answer in zip(hits[::2], hits[1::2]):
            self.assertEqual(question.record.turn_uuid,
                             answer.record.turn_uuid)
        self.assertEqual(self.embedding.calls, 0)

    def test_unavailable_replies_do_not_appear_as_decisions(self):
        """Represent excluded and never-indexed replies as absent."""

        question = self._record(
            1, "Did we consider optical tweezers?"
        )
        # The reply exists in the source conversation but was omitted
        # from the eligible memory index by the feedback/index policy.
        unrelated = self._record(
            2, "A different microscope discussion", role="assistant"
        )
        hits = self._search(
            "What did we decide about optical tweezers?", (
                (question, (1.0, 0.0)),
                (unrelated, (1.0, 0.0)),
            ), topic="optical tweezers",
        )
        self.assertEqual([hit.record for hit in hits], [question])

    def test_historical_pairs_fit_the_hit_and_token_limits(self):
        """Truncate lengthy content without losing the paired reply."""

        question = self._record(
            1, "Did we consider optical tweezers? " + "context " * 350
        )
        answer = self._record(
            1, "We proposed calibration first. " + "details " * 350,
            role="assistant",
        )
        items = ((question, (1.0, 0.0)), (answer, (1.0, 0.0)))
        records = tuple(item[0] for item in items)
        index = MemoryIndex("synthetic", records, {
            record.fingerprint: vector for record, vector in items
        })
        hits = search_memory(
            "What did we decide about optical tweezers?", index,
            self.embedding, max_hits=2, max_tokens=160,
            recall_topic="optical tweezers",
        )
        self.assertEqual([hit.record for hit in hits], [question, answer])
        self.assertLessEqual(
            estimate_tokens(render_memory_hits(hits)), 160,
        )
        self.assertIn("calibration", hits[1].text)
        self.assertTrue(hits[0].text.endswith("..."))
        self.assertTrue(hits[1].text.endswith("..."))
        self.assertEqual(search_memory(
            "Did we discuss optical tweezers?", index,
            self.embedding, max_hits=2, max_tokens=10,
            recall_topic="optical tweezers",
        ), ())

    def test_one_turn_policy_keeps_reply_only_when_eligible(self):
        """A one-turn limit keeps its eligible pair, never a missing reply."""

        question = self._record(1, "Optical tweezers test proposal")
        answer = self._record(
            1, "The team did not approve it.", role="assistant"
        )
        index = MemoryIndex("synthetic", (question, answer), {})
        hits = search_memory(
            "Did we discuss optical tweezers?", index, self.embedding,
            max_hits=1, max_tokens=700, recall_topic="optical tweezers",
        )
        self.assertEqual([hit.record for hit in hits], [question, answer])
        hits = search_memory(
            "Did we discuss optical tweezers?",
            MemoryIndex("synthetic", (question,), {}), self.embedding,
            max_hits=1, max_tokens=700, recall_topic="optical tweezers",
        )
        self.assertEqual([hit.record for hit in hits], [question])
        self.assertEqual(self.embedding.calls, 0)

    def test_tight_token_budget_still_verifies_matching_question(self):
        """A pair too large for the prompt budget must not mean no match."""

        question = self._record(1, "Optical tweezers test proposal")
        answer = self._record(
            1, "We suggested a controlled calibration.", role="assistant"
        )
        index = MemoryIndex("synthetic", (question, answer), {})
        # Budget for one complete question, independent of stored metadata.
        question_hit = MemoryHit(question, question.text, 1.0, 1.0)
        budget = estimate_tokens(render_memory_hits((question_hit,)))
        hits = search_memory(
            "Did we discuss optical tweezers?", index, self.embedding,
            max_hits=2, max_tokens=budget,
            recall_topic="optical tweezers",
        )
        self.assertEqual([hit.record for hit in hits], [question])
        self.assertEqual(hits[0].text, question.text)
        self.assertLessEqual(
            estimate_tokens(render_memory_hits(hits)), budget,
        )
        self.assertEqual(self.embedding.calls, 0)

    def test_origin_length_does_not_consume_memory_budget(self):
        """Keep provenance without spending model-context tokens on it."""

        question = self._record(1, "Optical tweezers test proposal")
        answer = self._record(
            1, "We suggested a controlled calibration.", role="assistant"
        )
        records = (question, answer)
        long_origin = MemoryOrigin("conversation_" + "a" * 120, 1)
        long_records = tuple(
            replace(record, origins=(long_origin,)) for record in records
        )
        prompts = []
        for entries in (records, long_records):
            with self.subTest(origins=entries[0].origins):
                index = MemoryIndex("synthetic", entries, {})
                hits = search_memory(
                    "Did we discuss optical tweezers?", index,
                    self.embedding, max_hits=2, max_tokens=128,
                    recall_topic="optical tweezers",
                )
                self.assertEqual(tuple(hit.record for hit in hits), entries)
                self.assertEqual(tuple(hit.text for hit in hits),
                                 (question.text, answer.text))
                prompt = render_memory_hits(hits)
                self.assertLessEqual(estimate_tokens(prompt), 128)
                self.assertNotIn(entries[0].origins[0].conversation_id,
                                 prompt)
                prompts.append(prompt)
        self.assertEqual(prompts[0], prompts[1])
        self.assertEqual(self.embedding.calls, 0)

    def test_relevant_answer_without_matching_question_is_standalone(self):
        """Do not attach a reply to a different turn's question."""

        question = self._record(1, "Did we discuss optical tweezers?")
        answer = self._record(
            2, "Optical tweezers could help.", role="assistant"
        )
        hits = self._search(
            "Did we discuss optical tweezers?", (
                (question, (1.0, 0.0)), (answer, (1.0, 0.0)),
            ), topic="optical tweezers",
        )
        self.assertEqual([hit.record for hit in hits], [question, answer])
        self.assertNotEqual(
            hits[0].record.turn_uuid, hits[1].record.turn_uuid,
        )


if __name__ == "__main__":
    unittest.main()
