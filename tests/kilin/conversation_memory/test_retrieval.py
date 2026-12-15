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
    render_memory_hits, search_memory,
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


if __name__ == "__main__":
    unittest.main()
