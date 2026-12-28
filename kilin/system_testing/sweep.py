"""Run explicitly planned independent LLM generation experiments.

Unlike workspace replay, a sweep varies declared generation settings while
holding each question and optional system message fixed. It reuses one
loaded LLM per model, saves every attempt, and never modifies a profile.

Key Features
------------
- Preflight a finite model/configuration/question/seed product.
- Retain native traces, effective settings, failure reasons and usage.
- Summarize completion, quality and cost without calling another model.

Module Structure
----------------
- ``run_generation_sweep`` records a new experiment in an exclusive directory.
- ``summarize_generation_sweep`` reads its plan and completed records offline.
- Private helpers validate the plan, serialize one result and aggregate
  metrics.

Examples
--------
>>> from kilin.system_testing.sweep import summarize_generation_sweep
>>> callable(summarize_generation_sweep)
True

"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from itertools import product
import json
from math import isfinite
import os
from pathlib import Path
import platform
from statistics import mean, pstdev
from time import perf_counter

import kilin
from kilin._model_completion import (
    GenerationCancelled, IncompleteModelResponse, extract_thinking,
    require_complete_reply, strip_thinking,
)
from kilin.atomic_writes import atomic_create_text
from kilin.llm import LLM, GenerationResult, GenerationSettings, create_llm
from kilin.llm._sampling import normalize
from kilin.trace_logging import TraceConfig, TraceLogger

__all__ = ["run_generation_sweep", "summarize_generation_sweep"]

_FORMAT = 1
_REQUIRED = {"temperature", "thinking", "max_new_tokens"}


def _named(values: Mapping, name: str) -> dict:
    """Copy a nonempty collection keyed by explicit descriptive labels.

    Parameters
    ----------
    values: Mapping
        User-supplied labeled collection.
    name: str
        Collection name for validation errors.

    Returns
    -------
    dict
        Input entries in declared execution order.

    Raises
    ------
    ValueError
        If this is no mapping with at least one entry and named keys.

    """
    if (not isinstance(values, Mapping) or not values or
            not all(isinstance(k, str) and k.strip() for k in values)):
        raise ValueError(f"Expected nonempty named {name}.")
    return dict(values)


def _plan(models: Mapping, questions: Mapping, configurations: Mapping,
          seeds: Sequence, system_prompt: str | None,
          allow_download: bool) -> dict:
    """Validate the entire cross product before any model or file operation.

    Parameters
    ----------
    models: Mapping
        Named model specifications with explicit backend and optional revision.
    questions: Mapping
        Named nonempty user questions.
    configurations: Mapping
        Named settings with explicit native temperature, thinking and limit.
    seeds: Sequence
        Unique optional seeds, supplied independently of the configurations.
    system_prompt: str | None
        Optional constant system instruction.
    allow_download: bool
        Explicit permission for missing model files.

    Returns
    -------
    dict
        JSON-compatible immutable-by-convention experiment plan.

    Raises
    ------
    ValueError
        If a model, question, configuration, seed or the system message is not
        usable.

    """
    models = _named(models, "models")
    questions = _named(questions, "questions")
    configurations = _named(configurations, "configurations")
    for key, spec in models.items():
        if (not isinstance(spec, Mapping) or
                spec.keys() - {"model_id", "backend", "revision"} or
                not isinstance(spec.get("model_id"), str) or
                not spec["model_id"].strip() or
                spec.get("backend") not in ("mlx", "torch") or
                (spec.get("revision") is not None and
                 (not isinstance(spec["revision"], str) or
                  not spec["revision"].strip()))):
            raise ValueError(f"Invalid model specification: {key}")
        models[key] = dict(spec)
    if not all(isinstance(q, str) and q.strip() for q in questions.values()):
        raise ValueError("Questions must be nonempty text.")
    if system_prompt is not None and (
            not isinstance(system_prompt, str) or not system_prompt.strip()):
        raise ValueError("System prompt must be nonempty text or None.")
    if type(allow_download) is not bool:
        raise ValueError("allow_download must be a bool.")
    if (not isinstance(seeds, Sequence) or isinstance(seeds, (str, bytes))
            or not seeds):
        raise ValueError("Provide a nonempty sequence of seeds.")
    seeds = [normalize({"seed": seed})["seed"] for seed in seeds]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Seeds must be unique within a sweep.")
    for name, config in configurations.items():
        if (not isinstance(config, Mapping) or
                not _REQUIRED <= config.keys() or "seed" in config):
            raise ValueError(
                f"{name}: require temperature, thinking and max_new_tokens; "
                "provide seed through the seeds axis."
            )
        settings = GenerationSettings().updated(config)
        for model in models.values():
            normalize(dict(settings.sampling), model["backend"])
        configurations[name] = settings.to_dict()
    return {
        "format_version": _FORMAT, "models": models, "questions": questions,
        "configurations": configurations, "seeds": seeds,
        "system_prompt": system_prompt, "allow_download": allow_download,
        "planned_attempts": (len(models) * len(questions)
                             * len(configurations) * len(seeds)),
    }


def _environment() -> dict:
    """Capture the execution environment without importing native backends.

    Returns
    -------
    dict
        KíLín and installed dependency versions, platform and Python version.

    """
    dependencies = {}
    for name in ("mlx", "mlx-lm", "torch", "transformers", "huggingface_hub"):
        try:
            dependencies[name] = version(name)
        except PackageNotFoundError:
            dependencies[name] = None
    return {"kilin": kilin.__version__, "python": platform.python_version(),
            "platform": platform.platform(),
            "working_directory": str(Path.cwd()),
            "dependencies": dependencies}


def _write_json(path: Path, value: dict) -> None:
    """Publish one new JSON document, refusing existing files.

    Parameters
    ----------
    path: pathlib.Path
        New experiment document.
    value: dict
        JSON-compatible content.

    Raises
    ------
    FileExistsError
        If the file exists.

    """
    atomic_create_text(path, json.dumps(
        value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def _append(path: Path, value: dict) -> None:
    """Flush one independent attempt record before another inference starts.

    Parameters
    ----------
    path: pathlib.Path
        JSON-lines journal inside the newly reserved directory.
    value: dict
        Completed attempt or model-loading observation.

    """
    line = json.dumps(value, ensure_ascii=False, allow_nan=False)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _trace(directory: Path, name: str) -> TraceLogger:
    """Create a strict, caller-owned trace for an experiment operation.

    Parameters
    ----------
    directory: pathlib.Path
        Reserved experiment directory.
    name: str
        Internally numbered filename, independent of user labels.

    Returns
    -------
    TraceLogger
        Trace including the normal model inputs, outputs and artifacts.

    """
    return TraceLogger(
        TraceConfig(enabled=True, output_path=directory / "traces" / name,
                    failure_policy="raise"),
        default_directory=directory,
    )


def _result_record(llm: LLM, result: GenerationResult) -> dict:
    """Separate completion from correctness and retain the original output.

    Parameters
    ----------
    llm: LLM
        Loaded runtime, used only for retokenizing the decoded segments.
    result: GenerationResult
        Structured outcome from the one requested inference call.

    Returns
    -------
    dict
        Complete observations, including separately labeled retokenized counts.

    """
    record = asdict(result)
    record["requested_settings"] = result.requested_settings.to_dict()
    record["resolved_settings"] = result.resolved_settings.to_dict()
    for key in ("settings_sources", "applied_settings", "template_arguments"):
        record[key] = dict(getattr(result, key))
    record["project_configuration"] = result.project_configuration_record()
    repetition = record["repetition"] = result.repetition_record()
    phase = repetition.get("phase")
    text = result.raw_text
    if (result.prompt_opens_thinking or
            (result.finish_reason == "repetition" and phase == "thinking")):
        if "<think>" not in text and "</think>" not in text:
            text = "<think>" + text
    try:
        require_complete_reply(
            result.text, result.finish_reason,
            prompt_opens_thinking=result.prompt_opens_thinking,
            repetition_phase=phase,
        )
    except IncompleteModelResponse as error:
        completion = error.to_dict()
    else:
        completion = {"status": "complete"}
    thought, final = extract_thinking(text), strip_thinking(text)
    record.update(completion=completion, thinking_text=thought,
                  final_text=final)
    for key, segment in (("thinking_tokens_retokenized", thought),
                         ("answer_tokens_retokenized", final)):
        try:
            record[key] = llm.count_text_tokens(segment) if segment else 0
        except Exception as error:
            # Auxiliary metrics cannot invalidate a completed inference.
            record[key] = None
            record[key + "_error"] = type(error).__name__
    return record


def _attempt(llm: LLM, directory: Path, row: dict, messages: list[dict],
             settings: dict, evaluator: Callable | None,
             stop_requested: Callable | None) -> dict:
    """Record one generation with no retry and a closed diagnostic trace.

    Parameters
    ----------
    llm: LLM
        Model borrowed for this case.
    directory: pathlib.Path
        Newly reserved experiment directory.
    row: dict
        Immutable-by-convention case identity and trace location.
    messages: list[dict]
        Fresh messages, with no inherited conversation history.
    settings: dict
        Explicit settings and seed for this case.
    evaluator: Callable | None
        Optional trusted local evaluator, called only on complete answers.
    stop_requested: Callable | None
        Explicit cancellation predicate for this run.

    Returns
    -------
    dict
        Attempt result, including incomplete and failed outcomes.

    """
    trace = _trace(directory, row["trace_name"])
    usage = [0, 0]

    def count(input_tokens: int, output_tokens: int) -> None:
        """Accumulate available deltas, including partial streaming usage.

        Parameters
        ----------
        input_tokens: int
            Newly observed input tokens.
        output_tokens: int
            Newly observed output tokens.

        """
        usage[0] += input_tokens
        usage[1] += output_tokens

    started = perf_counter()
    try:
        try:
            result = llm.generate(
                messages, settings=settings, trace=trace,
                stop_requested=stop_requested, usage_callback=count,
            )
        except GenerationCancelled:
            row.update(status="cancelled", reason="user_stop")
        except IncompleteModelResponse as error:
            row.update(status="incomplete", reason=error.reason,
                       finish_reason=error.finish_reason,
                       raw_text=error.raw_text, completion=error.to_dict())
        except Exception as error:
            if trace.failed:
                raise
            # Keep failures as observations. The next planned case is not a
            # retry, and no alternate configuration is inferred from errors.
            row.update(status="error", error_type=type(error).__name__,
                       message=str(error))
        else:
            record = _result_record(llm, result)
            row.update(status=record["completion"]["status"], result=record,
                       reason=record["completion"].get("reason"),
                       finish_reason=result.finish_reason)
    finally:
        trace.close()
    row["elapsed_ms"] = (perf_counter() - started) * 1000
    row["observed_usage"] = dict(input_tokens=usage[0], output_tokens=usage[1])
    row["usage_complete"] = ("result" in row and
                             row["result"]["output_token_count"] is not None
                             and row["result"]["output_token_count_source"]
                             not in (None, "retokenized_decoded_text",
                                     "unavailable")
                             and usage[1] ==
                             row["result"]["output_token_count"])
    row["score"] = None
    if row["status"] == "complete" and evaluator is not None:
        try:
            score = evaluator(row["question"], messages[-1]["content"],
                              row["result"]["final_text"])
            if score is not None and (type(score) not in (bool, float, int)
                                      or not 0 <= score <= 1):
                raise ValueError("Evaluator must return None or a score 0–1.")
            row["score"] = float(score) if score is not None else None
        except Exception as error:
            row["assessment_error"] = f"{type(error).__name__}: {error}"
    return row


def run_generation_sweep(
    directory: str | Path, *, models: Mapping, questions: Mapping,
    configurations: Mapping, seeds: Sequence[int | None] = (None,),
    system_prompt: str | None = None, allow_download: bool = False,
    evaluator: Callable[[str, str, str], float | bool | None] | None = None,
    stop_requested: Callable[[], bool] | None = None,
) -> dict:
    """Execute a declared finite sweep of independent LLM generations.

    Parameters
    ----------
    directory: str | pathlib.Path
        New experiment directory; an existing destination is never reused.
    models: Mapping
        Labels to model_id, explicit mlx/torch backend and optional revision.
    questions: Mapping
        Labels to fixed nonempty user questions.
    configurations: Mapping
        Labels to explicit native temperature, thinking and max_new_tokens
        plus optional supported advanced settings. Seed is a separate axis.
    seeds: Sequence[int | None], optional
        Unique per-call seeds. Defaults to a single unseeded run.
    system_prompt: str | None, optional
        Constant system instruction for all questions. Defaults to None.
    allow_download: bool, optional
        Explicit permission to download missing model files. Defaults to False.
    evaluator: Callable[[str, str, str], float | bool | None] | None, optional
        Trusted local function (question label, question, complete final text)
        returning a score in [0, 1], or None for manual assessment. An
        evaluator is not a model judge supplied by this module. Defaults to
        None.
    stop_requested: Callable[[], bool] | None, optional
        Predicate to stop between cases or during backend generation. Defaults
        to None.

    Returns
    -------
    dict
        Offline summary of the saved records, also written to summary.json.

    Raises
    ------
    ValueError
        If the plan is not usable. No model is loaded and nothing is written
        then.
    FileExistsError
        If the directory exists.

    Notes
    -----
    The product is executed once, sequentially, with one loaded model at a
    time and independent messages. Failed loads and generation attempts are
    recorded, not retried. Cancellation stops the experiment. An unexpected
    interruption leaves the plan, completed journal rows and trace artifacts
    inspectable. Traces and results contain unredacted input/output text.
    No user project, model profile, or packaged default is edited.

    """
    plan = _plan(models, questions, configurations, seeds, system_prompt,
                 allow_download)
    for callback in (evaluator, stop_requested):
        if callback is not None and not callable(callback):
            raise ValueError("Expected callable evaluator/stop predicate.")
    plan["environment"] = _environment()
    plan["evaluator"] = (None if evaluator is None else
                         getattr(evaluator, "__qualname__",
                                 type(evaluator).__qualname__))
    directory = Path(directory).expanduser().absolute()
    directory.mkdir(mode=0o700, parents=False, exist_ok=False)
    _write_json(directory / "plan.json", plan)
    cases = product(plan["configurations"], plan["questions"], plan["seeds"])
    cases = tuple(cases)
    number = 0
    cancelled = False
    for model_number, (label, spec) in enumerate(plan["models"].items(), 1):
        if stop_requested is not None and stop_requested():
            cancelled = True
            break
        filename = f"model-{model_number:04d}-load.json"
        trace = _trace(directory, filename)
        llm = None
        load = {"model": label, "trace_name": filename}
        started = perf_counter()
        try:
            try:
                llm = create_llm(**spec, allow_download=allow_download,
                                 trace=trace)
            except GenerationCancelled:
                load["status"] = "cancelled"
                cancelled = True
            except Exception as error:
                if trace.failed:
                    raise
                load.update(status="error", error_type=type(error).__name__,
                            message=str(error))
            else:
                load.update(status="loaded", signature=asdict(llm.signature),
                            implementation=llm.descriptor.implementation,
                            device=llm.device, model_source=llm.model_source)
            finally:
                trace.close()
            load["elapsed_ms"] = (perf_counter() - started) * 1000
            _append(directory / "loads.jsonl", load)
            if cancelled:
                break
            if llm is None:
                # Preserve planned case numbering even if the model failed.
                number += len(cases)
                continue
            for config, question, seed in cases:
                if stop_requested is not None and stop_requested():
                    cancelled = True
                    break
                number += 1
                row = {"attempt": number, "model": label,
                       "configuration": config, "question": question,
                       "seed": seed, "trace_name": f"run-{number:06d}.json"}
                messages = ([] if plan["system_prompt"] is None else
                            [{"role": "system", "content": system_prompt}])
                messages.append({"role": "user",
                                 "content": plan["questions"][question]})
                settings = {**plan["configurations"][config], "seed": seed}
                row["settings"] = settings
                row = _attempt(llm, directory, row, messages, settings,
                               evaluator, stop_requested)
                _append(directory / "runs.jsonl", row)
                if row["status"] == "cancelled":
                    cancelled = True
                    break
        finally:
            if llm is not None:
                llm.close()
        if cancelled:
            break
    _write_json(directory / "status.json", {
        "status": "cancelled" if cancelled else "finished",
    })
    summary = summarize_generation_sweep(directory)
    _write_json(directory / "summary.json", summary)
    return summary


def _read_rows(path: Path) -> list[dict]:
    """Read an attempt journal, rejecting malformed completed records.

    Parameters
    ----------
    path: pathlib.Path
        Journal path; absence represents no recorded attempts.

    Returns
    -------
    list[dict]
        Recorded rows in execution order.

    Raises
    ------
    ValueError
        If a line is no complete record.

    """
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError("Invalid experiment journal.")
    return rows


def _measure(rows: list[dict], planned: int) -> dict:
    """Summarize reliability and observed numeric metrics for one group.

    Parameters
    ----------
    rows: list[dict]
        Recorded attempts, including failed and incomplete results.
    planned: int
        Number of planned cases, including those never reached.

    Returns
    -------
    dict
        Explicit denominators, counts, means and population deviations.

    """
    counts = Counter(row["status"] for row in rows)
    measured = {"planned": planned, "recorded": len(rows),
                "not_run": planned - len(rows),
                "complete": counts["complete"],
                "incomplete": counts["incomplete"], "error": counts["error"],
                "cancelled": counts["cancelled"],
                "completion_rate": (counts["complete"] / len(rows)
                                    if rows else None),
                "repetition": sum(r.get("finish_reason") == "repetition"
                                  for r in rows),
                "token_limit": sum(r.get("finish_reason") == "length"
                                   for r in rows)}
    measured["failure_reasons"] = dict(Counter(
        r.get("reason") or r.get("error_type") or r["status"]
        for r in rows if r["status"] != "complete"
    ))
    metrics = {"score": [row.get("score") for row in rows],
               "manual_score": [row.get("manual_score") for row in rows],
               "elapsed_ms": [row.get("elapsed_ms") for row in rows]}
    for key in ("generation_duration_ms", "input_token_count",
                "output_token_count", "thinking_tokens_retokenized",
                "answer_tokens_retokenized"):
        metrics[key] = [row.get("result", {}).get(key) for row in rows]
    for key, values in metrics.items():
        values = [value for value in values
                  if type(value) in (int, float) and isfinite(value)]
        measured[key] = {"count": len(values),
                         "mean": mean(values) if values else None,
                         "std": pstdev(values) if len(values) > 1 else None}
    return measured


def summarize_generation_sweep(
    directory: str | Path, *,
    manual_scores: Mapping[int, float | bool | None] | None = None,
) -> dict:
    """Inspect an existing sweep without loading a model or writing files.

    Parameters
    ----------
    directory: str | pathlib.Path
        Directory containing the saved sweep plan and optional journals.
    manual_scores: Mapping[int, float | bool | None] | None, optional
        Explicit human scores keyed by completed attempt number, in [0, 1] or
        None. Reported separately from evaluator scores, without altering
        recorded attempts or writing any files. Defaults to None.

    Returns
    -------
    dict
        Per-model/configuration and per-question/seed-group observations.
        Missing attempts are not silently treated as completed or scored.

    Raises
    ------
    ValueError
        If the plan, a record or a manual score is not usable.

    """
    directory = Path(directory)
    plan = json.loads((directory / "plan.json").read_text(encoding="utf-8"))
    if (not isinstance(plan, dict) or
            type(plan.get("format_version")) is not int or
            plan["format_version"] != _FORMAT):
        raise ValueError("Unsupported generation sweep format.")
    checked = _plan(plan["models"], plan["questions"],
                    plan["configurations"], plan["seeds"],
                    plan["system_prompt"], plan["allow_download"])
    if checked["planned_attempts"] != plan["planned_attempts"]:
        raise ValueError("Invalid planned attempt count.")
    rows = _read_rows(directory / "runs.jsonl")
    loads = _read_rows(directory / "loads.jsonl")
    cases = tuple(product(plan["models"], plan["configurations"],
                          plan["questions"], plan["seeds"]))
    seen = set()
    for row in rows:
        index = row.get("attempt")
        key = tuple(row.get(field) for field in
                    ("model", "configuration", "question", "seed"))
        if (type(index) is not int or not 1 <= index <= len(cases)
                or index in seen or key != cases[index - 1]
                or row.get("status") not in
                ("complete", "incomplete", "error", "cancelled")):
            raise ValueError("Unexpected or duplicate sweep attempt.")
        expected = {**plan["configurations"][key[1]], "seed": key[3]}
        if row.get("settings") != expected:
            raise ValueError("Sweep attempt does not match planned settings.")
        seen.add(index)
    if manual_scores is not None:
        if not isinstance(manual_scores, Mapping):
            raise ValueError("Manual scores must be a mapping.")
        completed = {r["attempt"]: r for r in rows
                     if r["status"] == "complete"}
        for index, value in manual_scores.items():
            if (type(index) is not int or index not in completed or
                    (value is not None and
                     (type(value) not in (bool, float, int) or
                      not 0 <= value <= 1))):
                raise ValueError("Invalid manual assessment.")
            completed[index]["manual_score"] = (
                None if value is None else float(value)
            )
    groups, per_question = [], []
    for model, config in product(plan["models"], plan["configurations"]):
        selected = [r for r in rows if r["model"] == model
                    and r["configuration"] == config]
        seed_count = len(plan["seeds"])
        groups.append({"model": model, "configuration": config,
                       **_measure(selected, len(plan["questions"])
                                  * seed_count)})
        for question in plan["questions"]:
            subset = [r for r in selected if r["question"] == question]
            per_question.append({"model": model, "configuration": config,
                                 "question": question,
                                 **_measure(subset, seed_count)})
    status_path = directory / "status.json"
    status = "interrupted"
    if status_path.exists():
        status = json.loads(status_path.read_text(encoding="utf-8"))["status"]
        if status not in ("finished", "cancelled"):
            raise ValueError("Invalid execution status.")
    return {"format_version": _FORMAT, "execution_status": status,
            "planned": len(cases), "recorded": len(rows),
            "not_run": len(cases) - len(rows),
            "model_loads": loads, "groups": groups,
            "per_question": per_question}
