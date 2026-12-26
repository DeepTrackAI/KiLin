"""Measure known numerical, ranking, citation, and trace boundaries."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kilin.system_testing._comparison_metrics import (
    cosine, evidence_metrics, file_changes, inventory, model_calls,
    inference_comparison, inference_summary, overlap, passage_identity,
    performance_summary, ranking_metrics, stage_metrics, text_metrics,
)
from kilin.system_testing.timeline import TimelineOperation
from tests.kilin.system_testing._analysis_support import _event


def _passage(path, text="text", *, cell=None, citation=1):
    return {"path": path, "text": text, "start_line": 1, "end_line": 2,
            "symbol": None, "cell": cell, "citation": citation}


def _op(*events):
    return TimelineOperation("ask", 1, len(events), "completed", {}, events)


class TestComparisonMetrics(unittest.TestCase):
    def test_text_normalization_is_not_case_or_punctuation_folding(self):
        values = text_metrics("<think>hidden</think>cafe\u0301\n  value [1]",
                              "caf\u00e9 value [1]")
        self.assertTrue(values["normalized_equal"])
        self.assertFalse(values["exact_equal"])
        self.assertEqual(values["token_f1"], 1.)
        self.assertEqual(text_metrics("a a b", "a b b")["token_f1"], 2/3)
        self.assertEqual(text_metrics("A!", "a?")["token_f1"], 0.)
        self.assertIsNone(text_metrics("", "")["token_f1"])

    def test_exact_and_source_overlap_and_rank_displacement(self):
        a, b, c = [passage_identity(_passage(name))
                   for name in ("a", "b", "c")]
        result = overlap([a, b, c], [b, a])
        self.assertEqual(result["jaccard"], 2/3)
        self.assertEqual(result["prefix_overlap"], 1.)
        self.assertEqual(result["mean_absolute_rank_shift"], 1.)
        self.assertIsNone(overlap([], [])["jaccard"])
        self.assertEqual(overlap([a], [])["jaccard"], 0.)
        changed = passage_identity(_passage("a", "changed"))
        self.assertEqual(overlap([a], [changed])["source_jaccard"], 1.)
        self.assertEqual(overlap([a], [changed])["jaccard"], 0.)

    def test_citations_match_passage_not_number_or_notebook_cell(self):
        original = {"answer": "Claim [1, 8]", "evidence": [
            _passage("note.ipynb", cell=1),
            _passage("note.ipynb", cell=2, citation=2),
        ]}
        replayed = {"answer": "<think>[9]</think>Claim [2]", "evidence": [
            _passage("note.ipynb", cell=2),
            _passage("note.ipynb", cell=1, citation=2),
        ]}
        result = evidence_metrics(original, replayed)
        self.assertEqual(result["overlap"]["jaccard"], 1.)
        self.assertEqual(result["citations"]["overlap"]["jaccard"], 1.)
        self.assertEqual(result["citations"]["original_unresolved"], ["8"])
        self.assertEqual(result["citations"]["replayed_unresolved"], [])

    def test_missing_ranking_is_not_empty_and_source_ranking_supported(self):
        rows = [{"rank": 1, "chunk": passage_identity(_passage("a"))}]
        ranked = _event(1, "retrieval.semantic.ranked", {
            "count": 1, "results": rows,
        })
        source = _event(2, "retrieval.sources.ranked", {
            "sources": [{"path": "a"}, {"path": "b"}],
        })
        other = _event(1, "retrieval.sources.ranked", {
            "sources": [{"path": "b"}, {"path": "a"}],
        })
        first, second = ranking_metrics(_op(ranked, source), _op(other))
        self.assertIsNone(first["replayed"])
        self.assertIsNone(first["overlap"])
        self.assertEqual(second["identity"], "source_path")
        self.assertEqual(second["overlap"]["mean_absolute_rank_shift"], 1.)

    def test_model_calls_correlate_outputs_and_leave_unknown_counts(self):
        first = _event(1, "llm.call.input", {
            "call_id": "a", "input_token_count": 7,
        }, exact={"02_rendered_prompt": {"value": "prompt"}})
        second = _event(2, "llm.call.input", {
            "call_id": "b", "input_token_count": 4,
        })
        output = _event(3, "llm.call.output", {
            "call_id": "b", "output_token_count": 5,
        }, exact={"02_raw_generated_text": {"value": "answer"}})
        a, b = model_calls(_op(first, second, output))
        self.assertIsNone(a["output_tokens"])
        self.assertEqual(a["prompt"], "prompt")
        self.assertEqual(b["output_tokens"], 5)
        self.assertEqual(b["answer"], "answer")

    def test_legacy_normalized_text_is_not_exact_raw_text(self):
        first = _event(1, "llm.call.input", {"call_id": "a"})
        legacy = _event(2, "llm.call.output", {"call_id": "a"},
                        exact={"01_generated_answer": {"value": "answer"}})
        row = model_calls(_op(first, legacy))[0]
        self.assertTrue(row["output_available"])
        self.assertIsNone(row["answer"])
        output = _event(2, "llm.call.output", {
            "call_id": "a", "outcome": "returned",
        }, exact={"01_generated_answer": {"value": "answer"},
                  "02_raw_generated_text": {"value": "  answer\n"}})
        row = model_calls(_op(first, output))[0]
        self.assertEqual(row["answer"], "  answer\n")
        self.assertFalse(text_metrics(row["answer"], "answer")["exact_equal"])
        self.assertTrue(text_metrics(row["answer"], "answer")[
            "normalized_equal"])

    def test_stage_totals_require_every_duration(self):
        a = _op(_event(1, "stage", {}, duration=1.5),
                _event(2, "stage", {}))
        b = _op(_event(1, "stage", {}, duration=0))
        result = stage_metrics(a, b)[0]
        self.assertIsNone(result["original"]["total_duration_ms"])
        self.assertEqual(result["replayed"]["total_duration_ms"], 0)

    def test_cosine_validates_dimensions_and_norm(self):
        self.assertAlmostEqual(cosine([1., 0.], [1., 1.]), 2**-0.5)
        self.assertEqual(cosine([1., 0.], [-1., 0.]), -1.)
        for first, second in (([0.], [1.]), ([1.], [1., 2.]),
                              ([float("nan")], [1.])):
            with self.subTest(first=first), self.assertRaises(ValueError):
                cosine(first, second)

    def test_inventory_refuses_links_and_partial_equality(self):
        with TemporaryDirectory() as name:
            root = Path(name).resolve()
            folder = root / "outputs"
            folder.mkdir()
            (folder / "file").write_bytes(b"content")
            first = inventory(root, "outputs")
            self.assertEqual(first["files"]["outputs/file"]["sha256"],
                             sha256(b"content").hexdigest())
            try:
                (folder / "link").symlink_to(folder / "file")
            except OSError as error:
                self.skipTest(f"Symbolic links unavailable: {error}")
            second = inventory(root, "outputs")
            self.assertTrue(second["issues"])
            self.assertIsNone(file_changes(first, second)["changes"])

    def test_inventory_prunes_junction_before_descent(self):
        with TemporaryDirectory() as name:
            root = Path(name).resolve()
            linked = root / "outputs/linked"
            linked.mkdir(parents=True)
            (linked / "private.txt").write_bytes(b"private")
            with patch.object(Path, "is_junction", autospec=True,
                              side_effect=lambda path: path == linked):
                result = inventory(root, "outputs")
            self.assertTrue(result["issues"])
            self.assertEqual(result["files"], {})

    def test_inventory_excludes_only_unrecorded_regular_metadata(self):
        with TemporaryDirectory() as name:
            root = Path(name).resolve()
            folder = root / "sources" / "nested"
            folder.mkdir(parents=True)
            relative = "sources/nested/.DS_Store"
            (root / relative).write_bytes(b"Finder")
            (folder / ".hidden").write_bytes(b"Other")
            result = inventory(root, "sources")
            self.assertEqual(set(result["files"]), {"sources/nested/.hidden"})
            result = inventory(root, "sources", recorded={relative})
            self.assertIn(relative, result["files"])
            (root / relative).unlink()
            try:
                (root / relative).symlink_to(folder / ".hidden")
            except OSError as error:
                self.skipTest(f"Symbolic links unavailable: {error}")
            self.assertTrue(inventory(root, "sources")["issues"])


class TestInferenceAndPerformance(unittest.TestCase):
    def setUp(self):
        self.input = {
            "model_id": "org/model", "backend": "mlx", "device": "metal",
            "model_source": "/cache/models--org--model/snapshots/" + "a" * 40,
            "thinking": False, "input_token_count": 20,
            "generation": {"temperature": 0., "sampling": False,
                           "max_new_tokens": 30,
                           "cjk_blocking_requested": False,
                           "cjk_tokens_blocked": False,
                           "cjk_suppressed_token_count": 0},
            "chat_template": {"add_generation_prompt": True,
                              "enable_thinking": False},
            "call_id": "call",
        }
        self.output = {"call_id": "call", "output_token_count": 10,
                       "output_token_count_source": "generated_tokens",
                       "reply_duration_ms": 600, "finish_reason": "stop"}
        self.text = {"prompt": {"exact_equal": True},
                     "answer": {"exact_equal": True},
                     "structured_normalized_equal": True}

    def _row(self, data=None, result=None):
        return model_calls(_op(
            _event(1, "llm.call.input", data or self.input,
                   exact={"02_rendered_prompt": {"value": "prompt"}}),
            _event(2, "llm.call.output", result or self.output,
                   duration=500,
                   exact={"02_raw_generated_text": {"value": "answer"}})
        ))[0]

    def test_equal_recorded_inputs_across_cache_roots(self):
        a = self._row()
        b = self._row({**self.input, "model_source":
                       "C:\\cache\\models--org--model\\snapshots\\"
                       + "a" * 40})
        self.assertEqual(a["resolved_revision"], "a" * 40)
        self.assertEqual(b["resolved_revision"], "a" * 40)
        self.assertEqual(a["generation_duration_ms"], 500)
        value = inference_comparison(a, b, self.text)
        self.assertTrue(value["model_equal"])
        self.assertTrue(value["settings_equal"])
        self.assertEqual(value["conditional_category"], "zero_temperature")
        self.assertTrue(value["finish_reason_equal"])
        b["finish_reason"] = "length"
        self.assertFalse(inference_comparison(a, b, self.text)[
            "finish_reason_equal"])

    def test_explicit_partial_outcome_does_not_qualify_for_repeatability(self):
        original = self._row()
        for outcome in ("failed", "cancelled", "incomplete"):
            with self.subTest(outcome=outcome):
                replay = dict(original, outcome=outcome)
                result = inference_comparison(original, replay, self.text)
                self.assertIsNone(result["conditional_category"])

    def test_partial_counts_remain_observable_but_not_throughput_samples(self):
        first = _event(1, "llm.call.input", self.input)
        output = _event(2, "llm.call.output", {
            **self.output, "outcome": "failed",
            "output_token_count_complete": False,
        }, duration=500)
        row = model_calls(_op(first, output))[0]
        self.assertEqual(row["outcome"], "failed")
        self.assertIs(row["output_token_count_complete"], False)
        self.assertEqual(row["output_tokens"], 10)
        summary = performance_summary((first, output))
        self.assertEqual(summary["output_tokens"]["recorded_total"], 10)
        self.assertEqual(summary["throughput"]["generation"]["available"], 0)
        self.assertIsNone(summary["throughput"]["generation"][
            "tokens_per_second"])

    def test_inactive_sampling_values_do_not_change_effective_comparison(self):
        a = self._row({**self.input, "resolved_generation": {"top_p": 0.8}})
        b = self._row({**self.input, "resolved_generation": {"top_p": 0.9}})
        self.assertTrue(inference_comparison(a, b, self.text)[
            "settings_equal"])
        b["generation"] = {**b["generation"], "repetition_penalty": 1.2}
        self.assertFalse(inference_comparison(a, b, self.text)[
            "settings_equal"])

    def test_other_or_missing_seed_is_a_changed_setting(self):
        def row(**seed):
            generation = {**self.input["generation"], "temperature": .7,
                          "sampling": True, **seed}
            return self._row({**self.input, "generation": generation})

        result = inference_comparison(row(seed=5), row(seed=5), self.text)
        self.assertTrue(result["settings_equal"])
        self.assertEqual(result["conditional_category"],
                         "nonzero_temperature")
        for other in (row(seed=6), row()):
            result = inference_comparison(row(seed=5), other, self.text)
            self.assertFalse(result["settings_equal"])
            self.assertIsNone(result["conditional_category"])

    def test_missing_revision_settings_and_prompt_never_qualify(self):
        a = self._row()
        for field in ("device", "resolved_revision", "thinking",
                      "generation", "chat_template", "input_tokens"):
            with self.subTest(field=field):
                b = deepcopy(a)
                b.pop(field)
                self.assertIsNone(inference_comparison(a, b, self.text)[
                    "conditional_category"])
        b = self._row({**self.input, "model_source": "/unversioned/local"})
        self.assertIsNone(b["resolved_revision"])
        self.assertIsNone(inference_comparison(a, b, self.text)["model_equal"])
        b = deepcopy(a)
        b["generation"]["cjk_suppressed_token_count"] = 1
        self.assertFalse(inference_comparison(a, b, self.text)[
            "settings_equal"])
        b["generation"]["temperature"] = float("nan")
        self.assertIsNone(inference_comparison(a, b, self.text)[
            "settings_equal"])
        text = {**self.text, "prompt": {"exact_equal": False}}
        self.assertIsNone(inference_comparison(a, a, text)[
            "conditional_category"])

    def test_output_denominators_and_nonzero_temperature(self):
        a = self._row()
        b = deepcopy(a)
        flags = inference_comparison(a, b, self.text)
        absent = inference_comparison(a, b, {**self.text, "answer": None})
        b["generation"].update(temperature=.3, sampling=True)
        stochastic = inference_comparison(b, b, {
            **self.text, "answer": {"exact_equal": False}})
        rows = [{"original": a, "replayed": a, "inference": flags},
                {"original": a, "replayed": a, "inference": absent},
                {"original": b, "replayed": b, "inference": stochastic},
                {"original": None, "replayed": b,
                 "inference": inference_comparison(None, b, {})}]
        summary = inference_summary([{"model_calls": rows},
                                     {"model_calls": None}])
        self.assertEqual(summary["paired_calls"], 3)
        self.assertEqual(summary["unpaired_inputs"],
                         {"original": 0, "replayed": 1})
        self.assertEqual(summary["unavailable_operations"], 1)
        self.assertEqual(summary["conditional"]["zero_temperature"],
                         dict(identical_inputs=2, available_outputs=1,
                              equal_outputs=1))
        self.assertEqual(summary["conditional"]["nonzero_temperature"],
                         dict(identical_inputs=1, available_outputs=1,
                              equal_outputs=0))

    def _span(self, seq, kind, span, start, duration=None, trace="run"):
        event = _event(seq, kind + (".started" if duration is None else
                                    ".completed"), {}, duration=duration)
        event.metadata.update(trace_id=trace, span_id=span,
                              started_elapsed_ms=start)
        return event

    def test_timing_merges_nested_spans_and_reports_missing_samples(self):
        events = (
            self._span(1, "retrieval.semantic", "a", 100),
            self._span(2, "embedding.calculate", "b", 110),
            self._span(3, "embedding.calculate", "b", 110, 30),
            self._span(4, "retrieval.semantic", "a", 100, 100),
            self._span(5, "embedding.calculate", "c", 250),
            self._span(6, "embedding.calculate", "d", 10, trace="other"),
            self._span(7, "embedding.calculate", "d", 10, 15, "other"),
        )
        timing = performance_summary(events)["spans"]
        self.assertEqual(timing["retrieval_and_embeddings"],
                         dict(duration_ms=115., available=3, total=4))
        self.assertIsNone(timing["indexing"]["duration_ms"])

    def test_throughput_uses_measured_tokens_and_positive_durations(self):
        second = {**self.input, "call_id": "other"}
        events = (_event(1, "llm.call.input", self.input),
                  _event(2, "llm.call.output", self.output, duration=500),
                  _event(3, "llm.call.input", second),
                  _event(4, "llm.call.output", {**self.output,
                         "call_id": "other", "output_token_count_source":
                         "retokenized_decoded_text"}, duration=500))
        result = performance_summary(events)
        self.assertEqual(result["output_tokens"]["recorded_total"], 20)
        self.assertEqual(result["throughput"]["generation"],
                         dict(tokens=10, duration_ms=500.,
                              tokens_per_second=20., available=1, total=2))
        self.assertAlmostEqual(result["throughput"]["reply"][
            "tokens_per_second"], 1000 * 10 / 600)


    def test_throughput_includes_pytorch_generated_token_ids(self):
        events = (
            _event(1, "llm.call.input", {**self.input, "backend": "torch",
                                        "device": "cpu"}),
            _event(2, "llm.call.output", {
                **self.output, "output_token_count_source":
                "generated_token_ids", "output_token_count": 50,
                "reply_duration_ms": 2500,
            }, duration=2000),
        )
        result = performance_summary(events)
        self.assertEqual(result["output_tokens"], dict(
            recorded_total=50, available=1, total=1))
        self.assertEqual(result["throughput"]["generation"], dict(
            tokens=50, duration_ms=2000., tokens_per_second=25.,
            available=1, total=1))
        self.assertEqual(result["throughput"]["reply"], dict(
            tokens=50, duration_ms=2500., tokens_per_second=20.,
            available=1, total=1))

    def test_throughput_aggregates_measured_counts_across_backends(self):
        events = []
        observations = (
            ("mlx", "generated_tokens", 10, 500, 600),
            ("torch", "generated_token_ids", 50, 2000, 2400),
            ("torch", "retokenized_decoded_text", 100, 100, 150),
            ("mlx", "unknown", 200, 100, 150),
            ("mlx", None, 300, 100, 150),
        )
        for index, (backend, source, tokens, generation, reply) in enumerate(
                observations):
            call_id = f"call-{index}"
            events.extend((
                _event(2 * index + 1, "llm.call.input", {
                    **self.input, "call_id": call_id, "backend": backend,
                }),
                _event(2 * index + 2, "llm.call.output", {
                    **self.output, "call_id": call_id,
                    "output_token_count_source": source,
                    "output_token_count": tokens, "reply_duration_ms": reply,
                }, duration=generation),
            ))
        result = performance_summary(tuple(events))
        self.assertEqual(result["output_tokens"], dict(
            recorded_total=660, available=5, total=5))
        self.assertEqual(result["throughput"]["generation"], dict(
            tokens=60, duration_ms=2500., tokens_per_second=24.,
            available=2, total=5))
        self.assertEqual(result["throughput"]["reply"], dict(
            tokens=60, duration_ms=3000., tokens_per_second=20.,
            available=2, total=5))

    def test_throughput_preserves_unavailable_measurements(self):
        for source in ("generated_tokens", "generated_token_ids"):
            for tokens, generation, reply in (
                    (None, 500, 600), (10, None, None), (10, 0, 0)):
                with self.subTest(source=source, tokens=tokens,
                                  generation=generation, reply=reply):
                    events = (
                        _event(1, "llm.call.input", self.input),
                        _event(2, "llm.call.output", {
                            **self.output, "output_token_count": tokens,
                            "output_token_count_source": source,
                            "reply_duration_ms": reply,
                        }, duration=generation),
                    )
                    result = performance_summary(events)
                    for kind in ("generation", "reply"):
                        self.assertEqual(result["throughput"][kind], dict(
                            tokens=None, duration_ms=None,
                            tokens_per_second=None, available=0, total=1))

            # A genuine zero-token observation is measured, not missing.
            with self.subTest(source=source, tokens=0):
                events = (
                    _event(1, "llm.call.input", self.input),
                    _event(2, "llm.call.output", {
                        **self.output, "output_token_count": 0,
                        "output_token_count_source": source,
                    }, duration=500),
                )
                result = performance_summary(events)
                for kind, duration in (("generation", 500.), ("reply", 600.)):
                    self.assertEqual(result["throughput"][kind], dict(
                        tokens=0, duration_ms=duration, tokens_per_second=0.,
                        available=1, total=1))


if __name__ == "__main__":
    unittest.main()
