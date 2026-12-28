"""Test turn-based memory retrieval and feedback-aware context allocation.

The fixtures control query and record embeddings independently. They test
retrieval contracts without requiring a language model or a project index.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from itertools import product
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


class _MemorySearch(unittest.TestCase):
    """Search messages whose similarity to the query is given."""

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


class TestTurnMemoryRetrieval(_MemorySearch):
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

    def test_similar_or_shared_words_qualify_a_message(self):
        message = self._record(1, "user", "Force clamp calibration, drift")
        for query, cosine, found in (
            ("analyse cell migration", 0.49, True),
            ("analyse cell migration", 0.47, False),
            ("Which drift?", 0.0, True),
            ("clamp migration", 0.0, True),
            ("clamp migration analysis", 0.0, False),
            ("force clamp drift among migrating cells today", 0.0, False),
        ):
            with self.subTest(query=query, cosine=cosine):
                hits = self._search(((message, cosine),), query=query)
                self.assertEqual([hit.record for hit in hits],
                                 [message] * found)

    def test_short_and_common_words_do_not_count(self):
        for text in ("pH", "What is it about?"):
            with self.subTest(text=text):
                message = self._record(1, "user", text)
                for topic in (None, text):
                    self.assertEqual(self._search(
                        ((message, 0.0),), query=text, topic=topic,
                    ), ())

    def test_rare_words_count_more_than_frequent_ones(self):
        frequent = [self._record(number, "user", f"Tweezers {number}")
                    for number in range(1, 9)]
        rare = self._record(9, "user", "Calibration")
        hits = self._search(
            [(item, 0.0) for item in (*frequent, rare)],
            query="tweezers calibration",
        )
        self.assertEqual([hit.record for hit in hits], [rare])

    def test_vectors_that_do_not_fit_are_not_similar(self):
        question, _ = self._pair(1)
        for vector, relevance in (
            ((1.0, 0.0), 1.0), ((1.0,), 0.25), ((0.0, 0.0), 0.25), (None, 0),
        ):
            with self.subTest(vector=vector):
                vectors = {} if vector is None else {
                    question.fingerprint: vector,
                }
                hits = search_memory(
                    "optical tweezers",
                    MemoryIndex("synthetic", (question,), vectors),
                    self.embedding, max_hits=1, max_tokens=100,
                )
                self.assertEqual([hit.relevance for hit in hits],
                                 [relevance] if relevance else [])

    def test_nothing_is_embedded_without_a_question_or_a_limit(self):
        entries = tuple((item, 1.0) for item in self._pair(1))
        for changes in ({"query": " "}, {"count": 0}, {"budget": 0}):
            with self.subTest(changes=changes):
                self.assertEqual(self._search(entries, **changes), ())
        self.assertEqual(self.embedding.queries, [])

    def test_independent_matches_count_once_and_keep_roles(self):
        question, answer = self._pair(
            1, answer="Optical tweezers calibration was suggested."
        )
        hits = self._search(((answer, 1.0), (question, 1.0)), count=1)
        self.assertEqual([hit.record for hit in hits], [question, answer])
        self.assertTrue(all(hit.matched for hit in hits))

    def test_prompt_labels_and_indents_the_messages(self):
        turns = (*self._pair(1, answer="First,\nthen second [3]."),
                 *self._pair(2, answer="Nothing."))
        self.assertEqual(render_memory_hits(()), "")
        self.assertEqual(render_memory_hits(tuple(
            MemoryHit(item, item.text, 1.0, 1.0) for item in turns
        )), """\
CONVERSATION MEMORY (previous discussion, NOT source evidence):

Memory M1 | user | Turn T1
    Optical tweezers experiment 1?

Memory M2 | assistant | Turn T1
    First,
    then second.

Memory M3 | user | Turn T2
    Optical tweezers experiment 2?

Memory M4 | assistant | Turn T2
    Nothing.""")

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
        self.assertEqual([hit.matched for hit in hits], [True, False] * 3)
        for hit, turn_score, score in zip(
            hits, (1.10, 1.10, 1.055, 1.055, 1.0, 1.0),
            (0.85, 0, 0.955, 0, 1.0, 0),
        ):
            self.assertAlmostEqual(hit.turn_score, turn_score)
            self.assertAlmostEqual(hit.score, score)
            self.assertAlmostEqual(hit.relevance, score)
        self.assertNotIn(unrelated[0], [hit.record for hit in hits])
        self.assertEqual(len(self.embedding.queries), 1)

    def test_only_eligible_counterparts_and_no_history_duplicates(self):
        question, answer = self._pair(1, priority=2)
        # An ineligible reply is not present in the synchronized index.
        hits = self._search(((question, 1.0),), count=1)
        self.assertEqual([hit.record for hit in hits], [question])
        for topic in (None, "optical tweezers"):
            self.assertEqual(self._search(
                ((question, 1.0), (answer, 1.0)), topic=topic,
                excluded=frozenset((question.turn_uuid,)),
            ), ())
        hits = self._search(((answer, 1.0),), query="calibration option")
        self.assertEqual([hit.record for hit in hits], [answer])

    def test_shared_words_beat_equal_cosines_even_of_liked_turns(self):
        target = self._pair(1)
        other = self._pair(
            2, priority=2, question="Cell segmentation pipeline?",
            answer="Use a convolutional network.",
        )
        hits = self._search(tuple((item, 1.0) for item in (*target, *other)))
        self.assertEqual([hit.record for hit in hits], list(target))
        self.assertFalse(hits[1].matched)

    def test_a_clearly_closer_message_needs_no_shared_words(self):
        """The message with all words is the measure for the others."""
        measure = self._record(1, "user", "Optical tweezers")
        some = self._record(2, "user", "Tweezers for hair")
        other = self._record(3, "user", "Cell segmentation")
        for cosine, found in ((0.69, False), (0.71, True)):
            with self.subTest(cosine=cosine):
                hits = self._search(((measure, 0.6), (some, 0.5),
                                     (other, cosine)))
                self.assertEqual({hit.record.text for hit in hits}, {
                    measure.text, some.text, *([other.text] * found),
                })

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

    def test_saved_and_liked_replies_get_two_and_three_shares(self):
        turns = [self._pair(number, priority=priority,
                            answer=f"{number}. " + "x" * 5000)
                 for number, priority in ((1, 2), (2, 1), (3, 0))]
        hits = self._search([(item, float(item.role == "user"))
                             for turn in turns for item in turn], count=3)
        shares = [len(hit.text) for hit in hits[1::2]]
        self.assertEqual([round(3 * share / shares[0], 1)
                          for share in shares], [3, 2, 1])
        self.assertGreater(estimate_tokens(render_memory_hits(hits)), 1990)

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

    def test_limit_counts_turns_and_bounds_multiline_context(self):
        entries = tuple(
            (item, float(item.role == "user"))
            for number in range(1, 21)
            for item in self._pair(
                number, answer=("\nCalibration.\n" + "detail\n" * 200
                                + str(number))
            )
        )
        for topic, count, budget in product(
            (None, "optical tweezers"), (1, 4, 20), (128, 2000),
        ):
            with self.subTest(topic=topic, count=count, budget=budget):
                hits = self._search(entries, count=count, budget=budget,
                                    topic=topic)
                turns = len({hit.record.turn_uuid for hit in hits})
                self.assertEqual([hit.record.role for hit in hits],
                                 ["user", "assistant"] * turns)
                for question, answer in zip(hits[::2], hits[1::2]):
                    self.assertEqual(question.record.turn_uuid,
                                     answer.record.turn_uuid)
                self.assertLessEqual(
                    estimate_tokens(render_memory_hits(hits)), budget,
                )
                if budget == 2000:
                    self.assertEqual(turns, count)
                else:
                    self.assertIn(turns, range(1, count + 1))

    def test_budget_keeps_the_turn_its_matching_message_or_nothing(self):
        question, answer = self._pair(
            1, question="Optical tweezers?", answer="We plan to calibrate.",
        )
        entries = ((question, 1.0), (answer, 0.0))
        turn, message = (
            estimate_tokens(render_memory_hits(tuple(
                MemoryHit(item, item.text, 1.0, 1.0) for item in items
            ))) for items in ((question, answer), (question,))
        )
        for topic in (None, "optical tweezers"):
            for budget, expected in (
                (turn, [question, answer]), (turn - 1, [question]),
                (message, [question]), (message - 1, []),
            ):
                with self.subTest(topic=topic, budget=budget):
                    hits = self._search(entries, count=1, budget=budget,
                                        topic=topic)
                    self.assertEqual([hit.record for hit in hits], expected)
                    self.assertEqual([hit.text for hit in hits],
                                     [item.text for item in expected])

    def test_link_that_looks_like_a_citation_when_cut_keeps_the_limit(self):
        minimum = "Optical tweezers: [1]..."
        answer = self._record(1, "assistant", minimum.replace(
            "...", "(https://example.org) " + "force " * 90
        ))
        hits = self._search(((answer, 1.0),), budget=60)
        self.assertEqual([hit.text for hit in hits], [minimum])
        self.assertNotIn("[1]", render_memory_hits(hits))
        self.assertLessEqual(estimate_tokens(render_memory_hits(hits)), 60)

    def test_long_questions_and_answers_are_visibly_shortened(self):
        question, answer = self._pair(
            1, question="Consider optical tweezers? " + "context " * 350,
            answer="We proposed calibration first. " + "details " * 350,
        )
        for topic in (None, "optical tweezers"):
            with self.subTest(topic=topic):
                hits = self._search(((question, 1.0), (answer, 0.0)),
                                    count=1, budget=160, topic=topic)
                self.assertEqual([hit.record for hit in hits],
                                 [question, answer])
                self.assertIn("calibration", hits[1].text)
                self.assertTrue(all(hit.text.endswith("...") for hit in hits))
                self.assertEqual(
                    estimate_tokens(render_memory_hits(hits)), 160,
                )


class TestHistoricalLookup(_MemorySearch):
    """Search for a topic by its words, without the embedding model."""

    def tearDown(self):
        self.assertEqual(self.embedding.queries, [])

    def test_question_brings_its_answer_without_similarity(self):
        question, answer = self._pair(
            1, question="Did we consider optical tweezers?",
            answer="We did not establish a conclusion.",
        )
        unrelated = self._record(2, "user", "A proposal for microscopy")
        hits = self._search(
            ((question, 0.0), (answer, 0.0), (unrelated, 1.0)),
            topic="optical tweezers",
        )
        self.assertEqual([hit.record for hit in hits], [question, answer])

    def test_historical_answer_match_can_attach_eligible_question(self):
        question, answer = self._pair(
            1, question="What did we propose?",
            answer="Optical tweezers calibration.",
        )
        hits = self._search(((question, 0.0), (answer, 0.0)), count=1,
                            topic="optical tweezers")
        self.assertEqual([hit.record for hit in hits], [question, answer])
        self.assertEqual([hit.matched for hit in hits], [False, True])

    def test_three_quarters_of_the_words_verify_a_discussion(self):
        message = self._record(1, "user", "Optical tweezers and their force.")
        for topic, relevance in (
            ("optical tweezers", 1.0), ("OPTICAL FORCE", 1.0),
            ("the force of optical tweezers", 1.0),
            ("optical tweezers force drift", 0.75),
            ("optical tweezers drift", None), ("optical drift", None),
            ("optical tweezers force drift calibration", None), ("it", None),
        ):
            with self.subTest(topic=topic):
                hits = self._search(((message, 1.0),), topic=topic)
                self.assertEqual([hit.relevance for hit in hits],
                                 [] if relevance is None else [relevance])

    def test_complete_turns_come_first(self):
        alone = self._record(1, "user", "Optical tweezers force drift", 2)
        turn = self._pair(2, question="Optical tweezers force?")
        entries = tuple((item, 0.0) for item in (alone, *turn))
        hits = self._search(entries, topic="optical tweezers force drift")
        self.assertEqual([hit.record for hit in hits], [*turn, alone])

    def test_reply_that_is_not_in_the_index_is_never_replaced(self):
        question, answer = self._pair(1)
        other = self._record(2, "assistant", "A different discussion.")
        for expected in ([question, answer], [question]):
            with self.subTest(messages=len(expected)):
                hits = self._search(
                    [(item, 1.0) for item in (*expected, other)],
                    count=1, topic="optical tweezers",
                )
                self.assertEqual([hit.record for hit in hits], expected)

    def test_question_and_answer_of_different_turns_stay_apart(self):
        question = self._record(1, "user", "Did we discuss optical tweezers?")
        answer = self._record(2, "assistant", "Optical tweezers could help.")
        hits = self._search(((question, 1.0), (answer, 1.0)),
                            topic="optical tweezers")
        self.assertEqual([hit.record for hit in hits], [question, answer])
        rendered = render_memory_hits(hits)
        self.assertIn("Memory M1 | user | Turn T1", rendered)
        self.assertIn("Memory M2 | assistant | Turn T2", rendered)


if __name__ == "__main__":
    unittest.main()
