"""Exercise planned LLM sweeps with real call boundaries and fake weights.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from kilin._model_completion import GenerationCancelled
from kilin.llm._backends import BackendResult
from kilin.system_testing.sweep import (
    run_generation_sweep, summarize_generation_sweep,
)
from kilin.trace_logging import TraceLogger
from tests.kilin._llm_fakes import fake_llm


_MODELS = {"test": {"model_id": "group/model", "backend": "torch"}}
_QUESTIONS = {"arithmetic": "What is 2 + 2?"}
_CONFIGS = {"think": {"thinking": True, "temperature": 1.0,
                      "max_new_tokens": 100, "top_p": 0.9}}


def _rows(path):
    """Read the persisted independent JSON records.

    Parameters
    ----------
    path: pathlib.Path
        Journal file to inspect.

    """
    return [json.loads(line) for line in path.read_text().splitlines()]


def _model(*outputs):
    """Use actual LLM configuration with deterministic backend results.

    Parameters
    ----------
    *outputs: object
        Backend results or exceptions, consumed once per generation.

    """
    llm = fake_llm(block_unrequested_cjk=False)
    runtime = llm._runtime
    runtime.tokenizer.apply_chat_template.side_effect = (
        lambda messages, tokenize, **kwargs: (
            [4, 5, 6] if tokenize else "Prompt"
        )
    )
    runtime.tokenizer.get_added_vocab.return_value = {}
    runtime.tokenizer.encode.side_effect = (
        lambda text, **kwargs: list(range(len(text.split())))
    )
    iterator = iter(outputs)

    def generate(tokens, settings, call):
        """Return the next declared backend observation.

        Parameters
        ----------
        tokens: list
            Formatted prompt tokens.
        settings: GenerationSettings
            Resolved call configuration.
        call: CallState
            Actual tracing and usage services.

        """
        output = next(iterator)
        if isinstance(output, BaseException):
            raise output
        call.count(0, output.output_token_count or 0)
        return output

    runtime.generate = Mock(side_effect=generate)
    return llm


class TestGenerationSweep(unittest.TestCase):
    def test_complete_repetition_length_error_and_manual_assessment(self):
        llm = _model(
            BackendResult("<think>Reason carefully</think>4", "stop", 9,
                          "generated_token_ids"),
            BackendResult("<think>Repeating", "repetition", 640,
                          "generated_token_ids"),
            BackendResult("Partial", "length", 100,
                          "generated_token_ids"),
            RuntimeError("Native failure"),
        )
        initial = llm.settings
        evaluator = Mock(return_value=1.0)
        with TemporaryDirectory() as root:
            path = Path(root) / "sweep"
            with patch("kilin.system_testing.sweep.create_llm",
                       return_value=llm) as loader:
                summary = run_generation_sweep(
                    path, models=_MODELS, questions=_QUESTIONS,
                    configurations=_CONFIGS, seeds=(4, 5, 6, 7),
                    system_prompt="Return only the integer.",
                    evaluator=evaluator,
                )
            self.assertEqual(loader.call_count, 1)
            self.assertFalse(loader.call_args.kwargs["allow_download"])
            self.assertEqual(llm._runtime.generate.call_count, 4)
            self.assertTrue(llm.closed)
            self.assertEqual(llm.settings, initial)
            rows = _rows(path / "runs.jsonl")
            self.assertEqual([r["status"] for r in rows],
                             ["complete", "incomplete", "incomplete", "error"])
            self.assertEqual([r["seed"] for r in rows], [4, 5, 6, 7])
            first = rows[0]["result"]
            self.assertEqual(first["requested_settings"]["seed"], 4)
            self.assertEqual(first["resolved_settings"]["top_p"], 0.9)
            self.assertEqual(first["thinking_text"], "Reason carefully")
            self.assertEqual(first["final_text"], "4")
            self.assertEqual(first["thinking_tokens_retokenized"], 2)
            self.assertEqual(first["answer_tokens_retokenized"], 1)
            self.assertEqual(first["output_token_count"], 9)
            self.assertTrue(rows[0]["usage_complete"])
            self.assertFalse(rows[-1]["usage_complete"])
            self.assertEqual(rows[1]["reason"], "repetition")
            self.assertEqual(rows[1]["result"]["raw_text"],
                             "<think>Repeating")
            self.assertEqual(rows[2]["reason"], "token_limit")
            evaluator.assert_called_once_with(
                "arithmetic", _QUESTIONS["arithmetic"], "4"
            )
            for row in rows:
                trace_path = path / "traces" / row["trace_name"]
                self.assertTrue(trace_path.is_file())
            group = summary["groups"][0]
            self.assertEqual(group["completion_rate"], 0.25)
            self.assertEqual(group["repetition"], 1)
            self.assertEqual(group["token_limit"], 1)
            self.assertEqual(group["score"]["count"], 1)
            self.assertEqual(group["output_token_count"]["count"], 3)
            self.assertEqual(summary, summarize_generation_sweep(path))
            before = (path / "runs.jsonl").read_bytes()
            manual = summarize_generation_sweep(path, manual_scores={1: 0.5})
            self.assertEqual(manual["groups"][0]["manual_score"]["mean"],
                             0.5)
            self.assertEqual(manual["groups"][0]["score"]["mean"], 1.0)
            self.assertEqual((path / "runs.jsonl").read_bytes(), before)
            with self.assertRaises(ValueError):
                summarize_generation_sweep(path, manual_scores={2: 1.0})
            with self.assertRaises(FileExistsError):
                run_generation_sweep(
                    path, models=_MODELS, questions=_QUESTIONS,
                    configurations=_CONFIGS,
                )

    def test_cross_product_auto_budget_and_seed_variability(self):
        models = {**_MODELS, "second": {**_MODELS["test"],
                                      "model_id": "group/second"}}
        questions = {**_QUESTIONS, "other": "Return six."}
        configs = {**_CONFIGS, "greedy": {
            "temperature": 0, "thinking": False, "max_new_tokens": None,
        }}
        outputs = [BackendResult("4", "stop", count, "generated_token_ids")
                   for count in (2, 4)] * 4
        first, second = _model(*outputs), _model(*outputs)

        def load(**kwargs):
            """Verify sequential ownership before loading the next model."""
            if kwargs["model_id"] == "group/second":
                self.assertTrue(first.closed)
                return second
            return first

        with TemporaryDirectory() as root:
            path = Path(root) / "sweep"
            with patch("kilin.system_testing.sweep.create_llm",
                       side_effect=load) as loader:
                result = run_generation_sweep(
                    path, models=models, questions=questions,
                    configurations=configs, seeds=(4, 5),
                )
            self.assertEqual(loader.call_count, 2)
            self.assertTrue(first.closed and second.closed)
            self.assertEqual(result["planned"], 16)
            self.assertEqual(result["recorded"], 16)
            self.assertEqual(result["execution_status"], "finished")
            self.assertEqual(len(result["groups"]), 4)
            self.assertEqual(len(result["per_question"]), 8)
            self.assertEqual(result["per_question"][0][
                "output_token_count"], {"count": 2, "mean": 3, "std": 1})
            rows = _rows(path / "runs.jsonl")
            for row in rows:
                if row["configuration"] == "greedy":
                    settings = row["result"]["resolved_settings"]
                    self.assertIsNone(row["settings"]["max_new_tokens"])
                    self.assertEqual(settings["max_new_tokens"], 29)
                    self.assertEqual(settings["temperature"], 0)
                    self.assertNotIn("seed", row["result"]["applied_settings"])

    def test_stop_before_loading_preserves_plan_without_attempts(self):
        with TemporaryDirectory() as root, patch(
            "kilin.system_testing.sweep.create_llm"
        ) as loader:
            result = run_generation_sweep(
                Path(root) / "sweep", models=_MODELS, questions=_QUESTIONS,
                configurations=_CONFIGS, stop_requested=lambda: True,
            )
            loader.assert_not_called()
            self.assertEqual(result["execution_status"], "cancelled")
            self.assertEqual(result["recorded"], 0)
            self.assertEqual(result["not_run"], 1)

    def test_failed_load_is_not_retried_and_preserves_case_numbering(self):
        llm = _model(BackendResult("4", "stop", 1, "generated_token_ids"))
        models = {"missing": {"model_id": "missing", "backend": "mlx"},
                  **_MODELS}
        with TemporaryDirectory() as root:
            path = Path(root) / "sweep"
            with patch("kilin.system_testing.sweep.create_llm",
                       side_effect=[FileNotFoundError("missing"), llm]):
                result = run_generation_sweep(
                    path, models=models, questions=_QUESTIONS,
                    configurations=_CONFIGS,
                )
            self.assertEqual(result["planned"], 2)
            self.assertEqual(result["recorded"], 1)
            self.assertEqual(result["not_run"], 1)
            self.assertEqual(result["model_loads"][0]["status"], "error")
            self.assertIsNone(result["groups"][0]["completion_rate"])
            self.assertEqual(_rows(path / "runs.jsonl")[0]["attempt"], 2)

    def test_cancellation_stops_without_retrying_or_loading_next_model(self):
        llm = _model(GenerationCancelled())
        with TemporaryDirectory() as root:
            path = Path(root) / "sweep"
            with patch("kilin.system_testing.sweep.create_llm",
                       return_value=llm) as loader:
                result = run_generation_sweep(
                    path, models={**_MODELS, "second": _MODELS["test"]},
                    questions=_QUESTIONS, configurations=_CONFIGS,
                    seeds=(1, 2),
                )
            self.assertEqual(loader.call_count, 1)
            self.assertEqual(result["recorded"], 1)
            self.assertEqual(result["execution_status"], "cancelled")
            self.assertEqual(result["not_run"], 3)
            self.assertEqual(result["groups"][0]["cancelled"], 1)
            self.assertTrue(llm.closed)

    def test_preflight_validates_all_backends_before_any_side_effect(self):
        with TemporaryDirectory() as root, patch(
            "kilin.system_testing.sweep.create_llm"
        ) as loader:
            path = Path(root) / "sweep"
            for extra, seeds in (({"presence_penalty": 0.5}, (1,)),
                                 ({"top_p": 1.5}, (1,)),
                                 ({}, (1, 1)), ({"seed": 2}, (1,)),
                                 ({"temperature": True}, (1,))):
                with self.subTest(extra=extra, seeds=seeds):
                    with self.assertRaises(ValueError):
                        run_generation_sweep(
                            path, models=_MODELS, questions=_QUESTIONS,
                            configurations={"bad": {
                                **_CONFIGS["think"], **extra}}, seeds=seeds,
                        )
                    self.assertFalse(path.exists())
            loader.assert_not_called()

    def test_wrong_plans_are_refused_before_anything_is_written(self):
        model = _MODELS["test"]
        for changes, reason in (
            ({"models": {}}, "Expected nonempty named models"),
            ({"questions": {" ": "Why?"}}, "Expected nonempty named quest"),
            ({"models": {"a": {**model, "backend": "cloud"}}},
             "Invalid model specification: a"),
            ({"models": {"a": {**model, "revision": ""}}},
             "Invalid model specification: a"),
            ({"models": {"a": {**model, "size": 1}}},
             "Invalid model specification: a"),
            ({"questions": {"a": " "}}, "Questions must be nonempty text"),
            ({"system_prompt": ""}, "System prompt must be nonempty text"),
            ({"allow_download": 1}, "allow_download must be a bool"),
            ({"seeds": ()}, "nonempty sequence of seeds"),
            ({"seeds": "12"}, "nonempty sequence of seeds"),
            ({"configurations": {"a": {"thinking": True}}},
             "a: require temperature, thinking and max_new_tokens"),
            ({"evaluator": "yes"}, "callable evaluator/stop predicate"),
        ):
            with (self.subTest(changes=changes), TemporaryDirectory() as root,
                  patch("kilin.system_testing.sweep.create_llm") as loader):
                with self.assertRaisesRegex(ValueError, reason):
                    run_generation_sweep(Path(root) / "sweep", **{
                        "models": _MODELS, "questions": _QUESTIONS,
                        "configurations": _CONFIGS, **changes})
                loader.assert_not_called()
                self.assertEqual(list(Path(root).iterdir()), [])

    def test_score_failure_is_distinct_from_generation_failure(self):
        llm = _model(BackendResult("4", "stop", 1, "generated_token_ids"))
        with TemporaryDirectory() as root:
            path = Path(root) / "sweep"
            with patch("kilin.system_testing.sweep.create_llm",
                       return_value=llm):
                result = run_generation_sweep(
                    path, models=_MODELS, questions=_QUESTIONS,
                    configurations=_CONFIGS, evaluator=Mock(return_value=2),
                )
            row = _rows(path / "runs.jsonl")[0]
            self.assertEqual(row["status"], "complete")
            self.assertIn("assessment_error", row)
            self.assertEqual(result["groups"][0]["score"]["count"], 0)

    def test_offline_summary_rejects_duplicate_and_mismatched_attempts(self):
        llm = _model(BackendResult("4", "stop", 1, "generated_token_ids"))
        with TemporaryDirectory() as root:
            path = Path(root) / "sweep"
            with patch("kilin.system_testing.sweep.create_llm",
                       return_value=llm):
                run_generation_sweep(
                    path, models=_MODELS, questions=_QUESTIONS,
                    configurations=_CONFIGS,
                )
            journal = path / "runs.jsonl"
            record = journal.read_text()
            journal.write_text(record * 2)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                summarize_generation_sweep(path)
            row = json.loads(record)
            row["settings"]["temperature"] = 0.4
            journal.write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "planned settings"):
                summarize_generation_sweep(path)

    def test_trace_io_failure_aborts_instead_of_running_more_cases(self):
        llm = _model(BackendResult("4", "stop", 1, "generated_token_ids"))
        # Fail an actual event write after loading, inside generate().
        original = TraceLogger._write_event

        def fail(logger, event, **kwargs):
            """Simulate a full disk on the inference input event.

            Parameters
            ----------
            logger: TraceLogger
                Logger being exercised.
            event: dict
                Event about to be persisted.
            **kwargs: object
                Existing publisher arguments.

            """
            if event.get("event_type") == "llm.call.input":
                raise OSError("disk full")
            return original(logger, event, **kwargs)

        with TemporaryDirectory() as root, patch(
            "kilin.system_testing.sweep.create_llm", return_value=llm
        ), patch.object(TraceLogger, "_write_event", fail):
            path = Path(root) / "sweep"
            with self.assertRaisesRegex(RuntimeError, "Could not write"):
                run_generation_sweep(
                    path, models=_MODELS, questions=_QUESTIONS,
                    configurations=_CONFIGS, seeds=(1, 2),
                )
            self.assertTrue(llm.closed)
            self.assertEqual(llm._runtime.generate.call_count, 0)
            self.assertTrue((path / "plan.json").exists())
            result = summarize_generation_sweep(path)
            self.assertEqual(result["execution_status"], "interrupted")
            self.assertEqual(result["not_run"], 2)

    def test_retokenization_requires_loaded_model_and_text(self):
        llm = _model()
        self.assertEqual(llm.count_text_tokens("two words"), 2)
        with self.assertRaises(ValueError):
            llm.count_text_tokens(42)
        llm.close()
        with self.assertRaises(RuntimeError):
            llm.count_text_tokens("closed")
