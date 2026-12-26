"""Run the experiments of a suite, one after the other.

This is what a run notebook does. For each experiment it records the
reference if it is missing, replays it with the KíLín that is running,
compares both, checks the rules of the suite and writes the transcript. Then
the next one starts. At the end there is an overview, a summary of the run,
and one zip with everything that is needed to look at it elsewhere.

Key Features
------------
- Wrong settings, unknown names and damaged recipes stop a run before the
  first model is loaded.
- An error of one experiment does not stop the others.
- A finished experiment is complete, also if the run is interrupted later.
- No experiment starts with code that has changed since the run began.
- What failed is always told apart from what somebody has to review.

Module Structure
----------------
- ``RunSettings``

    What a run should do.

- ``SuiteRun``

    One run and its results.

Notes
-----
``isolation.configure_environment`` has to be called first, so that nothing
depends on the settings and plugins of the person who starts the run.

Examples
--------
>>> from kilin.system_testing.suite_run import RunSettings
>>> RunSettings(backend="torch").run_replay
True

"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path

from . import batch, recipes
from .analysis import batch_overview
from .baseline import (
    certified_sources, identify_runtime, verify_replay_rows,
)
from .check import check_suite
from .isolation import runtime_inventory
from .recorded_contracts import check_replays
from .run_bundle import save_run_bundle
from .source_contracts import check_replay_sources
from .source_identity import git_source, kilin_source, source_label
from .suite import Suite
from .transcripts import export_transcripts

__all__ = ["RunSettings", "SuiteRun"]


@dataclass(frozen=True, slots=True)
class RunSettings:
    """What a run should do.

    Attributes
    ----------
    backend: str
        ``mlx`` or ``torch``, for the recipes and the evaluation.
    experiments: Sequence[str] | None
        Names of the experiments. None runs all of them.
    baseline_version: str | None
        Version of the suite's baseline. All references then have to be
        recorded and certified by it, and the replays have to run it. None
        compares any two versions.
    run_generators: bool
        Whether to record missing references.
    existing_original: str
        ``skip`` keeps an existing reference, ``error`` reports it.
    generator_timeout: int
        Seconds for each cell of a recipe; -1 for no limit.
    run_replay: bool
        Whether to replay. Otherwise saved results are analysed.
    existing_replay: str
        ``archive`` moves an earlier replay away, ``retain`` keeps it, and
        ``error`` reports it.
    interaction_policy: str
        ``strict``, or ``diagnostic`` to go on after a changed plan.
    run_comparison: bool
        Whether to compare.
    save_reports: bool
        Whether to save the comparisons and the summaries.
    overwrite_reports: bool
        Whether they may replace earlier ones.
    save_analysis: bool
        Whether to save the analyses.
    run_notebooks: bool
        Whether to execute the notebooks that present an experiment.
    refresh_notebooks: bool
        Whether to write them again before.
    notebook_timeout: int
        Seconds for each of their cells.
    evaluation_model: str | None
        Embedding model that also compares the meaning of the answers. None
        does not do that.
    evaluation_backend: str | None
        Its backend. None uses that of the run.
    evaluation_revision: str | None
        Its revision.

    """

    backend: str = "mlx"
    experiments: Sequence[str] | None = None
    baseline_version: str | None = None
    run_generators: bool = False
    existing_original: str = "skip"
    generator_timeout: int = -1
    run_replay: bool = True
    existing_replay: str = "archive"
    interaction_policy: str = "strict"
    run_comparison: bool = True
    save_reports: bool = True
    overwrite_reports: bool = True
    save_analysis: bool = True
    run_notebooks: bool = True
    refresh_notebooks: bool = True
    notebook_timeout: int = 180
    evaluation_model: str | None = None
    evaluation_backend: str | None = None
    evaluation_revision: str | None = None

    @property
    def mode(self) -> str:
        """Name what the run does.

        Returns
        -------
        str
            ``replay``, ``generation_only`` or ``analysis_only``.

        """

        return ("replay" if self.run_replay else
                "generation_only" if self.run_generators else
                "analysis_only")

    @property
    def evaluation(self) -> dict[str, str | None]:
        """Return the settings of the evaluation.

        Returns
        -------
        dict[str, str | None]
            As ``batch.run_batch`` needs them.

        """

        return {"embedding_model": self.evaluation_model,
                "embedding_backend": self.evaluation_backend or self.backend,
                "embedding_revision": self.evaluation_revision}


class SuiteRun:
    """One run of a suite, and its results.

    Creating it checks everything that can be checked without a model.
    Afterwards ``run``, ``review``, ``save_summary`` and ``save_bundle`` are
    called in this order.

    Parameters
    ----------
    suite: Suite
        The suite.
    settings: RunSettings
        What to do.

    Attributes
    ----------
    suite: Suite
        The suite.
    settings: RunSettings
        What to do.
    selected: list[str]
        Names of the experiments, in the order of the run.
    runtime: dict | None
        The KíLín of the baseline, in a run with it.
    generation: list[dict]
        What happened to each reference, from ``recipes.run_recipes``.
    originals: list[pathlib.Path]
        References that could be replayed.
    results: list[dict]
        Results of the replays and comparisons, from ``batch.run_batch``.
    reports: dict[str, dict]
        Comparisons of this run by experiment.
    source_replays: list[dict]
        Checks of the source files in the replays.
    recorded_replays: list[dict]
        Checks of the answers in the replays.
    errors: list[dict]
        ``experiment`` and ``error``, for errors that nothing expected.
    transcripts: dict
        ``status``, ``error``, number of files ``updated``, and
        ``experiments_failed``.
    source_error: str | None
        How the code of KíLín changed during the run, or None.

    Raises
    ------
    ValueError
        If a setting or a name is wrong, or if a recipe or an input file is
        damaged.
    RuntimeError
        If the environment is not private, if the code of KíLín has changed
        since, or if it is not the one of the baseline.

    """

    def __init__(self, suite: Suite, settings: RunSettings) -> None:
        """Say what is running, and check the selection and the settings.

        Parameters
        ----------
        suite: Suite
            The suite.
        settings: RunSettings
            What to do.

        """

        self.suite, self.settings = suite, settings
        self._started = datetime.now(timezone.utc).isoformat()
        # An error if the code has changed since configure_environment.
        self._source = kilin_source()
        self._inventory = runtime_inventory(suite.root)
        self.generation: list[dict] = []
        self.originals: list[Path] = []
        self.results: list[dict] = []
        self.reports: dict[str, dict] = {}
        self.source_replays: list[dict] = []
        self.recorded_replays: list[dict] = []
        self.errors: list[dict] = []
        self.source_error: str | None = None
        self.transcripts: dict = {"status": "not_run", "error": None,
                                  "updated": 0, "experiments_failed": []}
        self._summary_errors: list[str] = []
        print("KíLín:", self._version, f"({source_label(self._source)})")
        print("System tests:", source_label(self._inventory["suite_source"]))
        self.runtime = self._baseline_runtime()
        self.selected = self._select()
        found = check_suite(suite, self.selected)
        for text in found.notes:
            print(f"Note: {text}")
        if found.errors:
            raise ValueError("The suite is damaged:\n"
                             + "\n".join(f"- {text}"
                                         for text in found.errors))
        # Without experiments, both only check their settings.
        recipes.run_recipes(suite, [], **self._recipe_options)
        batch.run_batch([], suite.root, **self._replay_options)
        print(f"Selected experiments: {len(self.selected)}")

    @property
    def _version(self) -> str:
        """Return the version of the KíLín that runs.

        Returns
        -------
        str
            Its version.

        """

        return self._inventory["versions"]["application"]["version"]

    def _baseline_runtime(self) -> dict | None:
        """Identify the KíLín of the baseline, if the run uses it.

        Returns
        -------
        dict | None
            Result of ``baseline.identify_runtime``.

        Raises
        ------
        ValueError
            If the suite has no baseline.
        RuntimeError
            If another KíLín runs.

        """

        version = self.settings.baseline_version
        if version is None:
            return None
        if self.suite.baseline is None:
            raise ValueError("The suite.py of this suite names no baseline.")
        return identify_runtime(self.suite.baseline, version)

    def _select(self) -> list[str]:
        """Choose the experiments.

        Returns
        -------
        list[str]
            Their names in alphabetical order.

        Raises
        ------
        ValueError
            If one of the names does not exist.

        """

        available = set(self.suite.recipes()) | {
            path.name.removesuffix("_original")
            for path in self.suite.workspaces.glob("*_original")}
        if self.runtime is not None:
            available = set(self.suite.baseline.experiments)
        names = self.settings.experiments
        selected = sorted(available if names is None else set(names))
        unknown = set(selected) - available
        if unknown:
            raise ValueError(f"Unknown experiments: {sorted(unknown)}")
        return selected

    @property
    def _recipe_options(self) -> dict:
        """Collect the options of ``recipes.run_recipes``.

        Returns
        -------
        dict
            Keyword arguments.

        """

        return {"enabled": self.settings.run_generators,
                "existing": self.settings.existing_original,
                "timeout": self.settings.generator_timeout,
                "backend": self.settings.backend, "runtime": self.runtime}

    @property
    def _replay_options(self) -> dict:
        """Collect the options of ``batch.run_batch``.

        Returns
        -------
        dict
            Keyword arguments.

        """

        settings = self.settings
        return {
            "run_replay": settings.run_replay,
            "existing_replay": settings.existing_replay,
            "interaction_policy": settings.interaction_policy,
            "run_comparison": settings.run_comparison,
            "save_reports": settings.save_reports,
            "overwrite_reports": settings.overwrite_reports,
            "save_visual_analysis": settings.save_analysis,
            "run_notebooks": settings.run_notebooks,
            "refresh_notebooks": settings.refresh_notebooks,
            "notebook_timeout": settings.notebook_timeout,
            "evaluation": settings.evaluation,
        }

    def _source_unchanged(self) -> bool:
        """Compare the code of KíLín on disk with the one that runs.

        Returns
        -------
        bool
            Whether it is the same. Otherwise ``source_error`` says why.

        """

        if self.source_error is None:
            try:
                kilin_source()
            except RuntimeError as error:
                self.source_error = str(error)
                print(f"CRITICAL: {error}")
        return self.source_error is None

    def run(self) -> None:
        """Run the experiments, and finish each one before the next.

        An error is kept with the name of its experiment. If the code of
        KíLín has changed on disk, no further experiment starts: it would
        not be the one that the summary names.

        """

        updated, failed = set(), []
        done = 0
        for number, stem in enumerate(self.selected, 1):
            if not self._source_unchanged():
                break
            print(f"\n[{number}/{len(self.selected)}] {stem}", flush=True)
            rows, reports = self._run_experiment(stem)
            # The page shows what the experiment reached, also with an error.
            try:
                updated.update(export_transcripts(
                    self.suite.workspaces, stems=[stem], results=rows,
                    comparisons=reports,
                    errors=self.transcripts["experiments_failed"]))
            except Exception as error:
                failed.append(f"{stem}: {error}")
                print(f"REVIEW: Transcript not updated: {error}")
            done += 1
        if failed:
            self.transcripts.update(status="failed", error="; ".join(failed))
        elif self.transcripts["experiments_failed"] or (
                self.source_error and done):
            self.transcripts.update(status="partial")
        elif not self.source_error:
            self.transcripts.update(status="completed")
        self.transcripts.update(updated=len(updated))
        print(f"\nEligible original workspaces: {len(self.originals)}")
        print(f"Transcripts updated: {len(updated)}")

    def _run_experiment(self, stem: str) -> tuple[list[dict], dict]:
        """Record, replay, compare and check one experiment.

        Parameters
        ----------
        stem: str
            Its name.

        Returns
        -------
        tuple[list[dict], dict]
            Results and comparisons of this experiment.

        """

        rows, reports = [], {}
        try:
            _, generated, eligible = recipes.run_recipes(
                self.suite, [stem], **self._recipe_options)
            self.generation += generated
            self.originals += eligible
            if eligible and (self.settings.run_replay
                             or not self.settings.run_generators):
                reports, rows = batch.run_batch(
                    eligible, self.suite.root, **self._replay_options)
                self.reports.update(reports)
                self.results += rows
                self.source_replays += check_replay_sources(
                    self.suite.sources, self.suite.workspaces, rows)
                self.recorded_replays += check_replays(
                    self.suite.answers, self.suite.workspaces, rows,
                    strict=self.runtime is not None)
        except Exception as error:
            # The other experiments do not depend on this one.
            self.errors.append({"experiment": stem, "error": str(error)})
            print(f"CRITICAL: {stem}: {error}")
        return rows, reports

    def _with(self, field: str, value: str) -> list[dict]:
        """Pick the replays with a certain result.

        Parameters
        ----------
        field: str
            Name in the results.
        value: str
            Its value.

        Returns
        -------
        list[dict]
            Results that have it.

        """

        return [row for row in self.results if row[field] == value]

    @property
    def _needing_review(self) -> list[dict]:
        """List the replays that somebody has to look at.

        Returns
        -------
        list[dict]
            Their results.

        """

        return [row for row in self.results if row["issue_counts"]["review"]]

    @property
    def _foreign_replays(self) -> list[str]:
        """List the replays that were not made by the baseline.

        Returns
        -------
        list[str]
            Their names; none in a run without the baseline.

        """

        return [] if self.runtime is None else verify_replay_rows(
            self.results, self.runtime)

    @property
    def status(self) -> str:
        """Tell in one word how the run ended.

        Returns
        -------
        str
            ``blocked`` if something failed, ``diagnostic`` if changed plans
            were accepted, ``incomplete`` if a run with the baseline has not
            replayed everything, ``not_run`` without any result, otherwise
            ``completed``. Differences to review do not count here.

        """

        failed = any(row["status"] == "failed" for row in (
            *self.generation, *self.source_replays, *self.recorded_replays))
        if (failed or self.errors or self.source_error
                or self._foreign_replays
                or self._with("execution_status", "blocked")):
            return "blocked"
        if self._with("execution_status", "diagnostic") or (
                self.results and self.settings.run_replay
                and self.settings.interaction_policy == "diagnostic"):
            return "diagnostic"
        if (self.runtime is not None and self.settings.run_replay
                and self.results and len(self._with(
                    "replay_status", "completed")) != len(self.selected)):
            return "incomplete"
        return "completed" if self.results else "not_run"

    def review(self) -> str:
        """Print what has to be looked at.

        Returns
        -------
        str
            The overview of all comparisons as HTML.

        """

        for text in self._counts():
            print(text)
        for row in self.generation:
            for finding in row["coverage_review"]:
                print(row["experiment"], finding)
        for kind, rows in (
                ("reference source contracts", [
                    {"experiment": row["experiment"],
                     **row["source_contracts"]} for row in self.generation]),
                ("replay source contracts", self.source_replays),
                ("recorded contracts", self._recorded_checks)):
            for row in rows:
                if row["status"] != "not_run" or row["error"]:
                    print(row["experiment"], f"{kind}:", row["status"])
                    for note in row["notes"]:
                        print(note)
                    if row["error"]:
                        print("CRITICAL:", row["error"])
        for row in self.errors:
            print("CRITICAL:", row["experiment"], row["error"])
        for row in self.results:
            if (row["execution_status"] == "blocked"
                    or row["issue_counts"]["review"]):
                print(row["execution_status"], row["experiment"],
                      row["issue_counts"])
        for name in self._foreign_replays:
            print("CRITICAL: Replay baseline identity differs:", name)
        return batch_overview(self.reports, runs=self.results)

    @property
    def _recorded_checks(self) -> list[dict]:
        """List the checks of the answers, in references and replays.

        Returns
        -------
        list[dict]
            Results of ``recorded_contracts.check_recorded_contracts``.

        """

        return [row["recorded_contracts"] for row in self.generation
                if "recorded_contracts" in row] + self.recorded_replays

    @property
    def _coverage(self) -> dict[str, int]:
        """Count what the recipes have noted about the references.

        Returns
        -------
        dict[str, int]
            References to review, their notes, and references whose notes do
            not describe them any more.

        """

        noted = [row for row in self.generation if row["coverage_review"]]
        return {
            "references_needing_review": len(noted),
            "findings": sum(len(row["coverage_review"]) for row in noted),
            "unavailable": sum(row["coverage_status"] not in (
                "available", "not_run") for row in self.generation)}

    def _counts(self) -> list[str]:
        """Write the numbers of the run.

        Returns
        -------
        list[str]
            One line for each.

        """

        total, coverage = len(self.results), self._coverage
        failed = sum(row["status"] == "failed" for row in self.generation)
        return [
            f"Generation failures: {failed}",
            "References with coverage findings: "
            f"{coverage['references_needing_review']}",
            "References with unavailable coverage: "
            f"{coverage['unavailable']}",
            "Fresh completed replays: "
            f"{len(self._with('replay_status', 'completed'))}/{total}",
            "Current complete comparisons: "
            f"{len(self._with('execution_status', 'complete'))}/{total}",
            "Diagnostic comparisons (not strict): "
            f"{len(self._with('execution_status', 'diagnostic'))}",
            "Blocked experiments: "
            f"{len(self._with('execution_status', 'blocked'))}",
            f"Experiments needing review: {len(self._needing_review)}"]

    def save_summary(self) -> list[Path]:
        """Save ``_batch_summary`` and ``_suite_summary`` in ``workspaces``.

        They describe this run and its selection only. An error is printed
        and, as far as possible, stands in the summary.

        Returns
        -------
        list[pathlib.Path]
            The files. None if reports are not saved.

        """

        settings, saved = self.settings, []
        # The code may have changed during the last experiment.
        self._source_unchanged()
        if not settings.save_reports:
            return saved
        folder = self.suite.workspaces
        if self.results and (settings.run_replay or settings.run_comparison
                             or settings.run_notebooks):
            try:
                saved += batch.save_batch_summary(
                    folder, self.results,
                    overwrite=settings.overwrite_reports)
            except Exception as error:
                self._summary_errors.append(str(error))
                print(f"CRITICAL: Batch summary not saved: {error}")
        targets = [folder / f"_suite_summary.{suffix}"
                   for suffix in ("json", "md")]
        try:
            if not settings.overwrite_reports and any(
                    path.exists() for path in targets):
                raise FileExistsError("Suite summary already exists.")
            summary = self._summary()
            targets[0].write_text(json.dumps(
                summary, ensure_ascii=False, indent=2, allow_nan=False,
            ) + "\n", encoding="utf-8")
            targets[1].write_text("\n".join(self._summary_lines(
                summary["accounting"])) + "\n", encoding="utf-8")
            saved += targets
        except Exception as error:
            print(f"CRITICAL: Suite summary not saved: {error}")
        for path in saved:
            print("Saved:", path)
        return saved

    def _summary(self) -> dict:
        """Collect the summary of the run.

        Returns
        -------
        dict
            JSON-compatible values.

        """

        settings = self.settings
        return {
            "baseline": self.runtime,
            "accounting": {
                "selected": len(self.selected),
                "eligible": len(self.originals),
                "batch_rows": len(self.results),
                "fresh_replays": len(self._with(
                    "replay_status", "completed")),
                "not_processed": sorted(set(self.selected) - {
                    row["experiment"].removesuffix("_original")
                    for row in self.results}),
            },
            "transcripts": self.transcripts,
            "started_at_utc": self._started,
            "backend": settings.backend,
            "runtime": self._inventory,
            "kilin_source_error": self.source_error,
            "evaluation": settings.evaluation,
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "mode": settings.mode,
            "interaction_policy": (settings.interaction_policy
                                   if settings.run_replay else None),
            "selected_experiments": self.selected,
            "generation": self.generation,
            "reference_coverage": self._coverage,
            "ordinary_batch": {
                "status": self.status, "errors": self.errors,
                "results": self.results,
                "source_contracts": self.source_replays,
                "recorded_contracts": self.recorded_replays,
                "baseline_identity_failures": self._foreign_replays,
            },
            "summary_errors": self._summary_errors,
        }

    def _summary_lines(self, accounting: dict) -> list[str]:
        """Write the summary for people.

        Parameters
        ----------
        accounting: dict
            Numbers of the run.

        Returns
        -------
        list[str]
            Lines of a Markdown file.

        """

        settings = self.settings
        lines = [
            "# Current system-test run", "",
            f"Mode: {settings.mode}",
            f"Backend: {settings.backend}",
            f"KíLín: {self._version} ({source_label(self._source)})",
            "System tests: "
            f"{source_label(self._inventory['suite_source'])}",
            f"Status: {self.status}",
            "Interaction policy: "
            f"{settings.interaction_policy if settings.run_replay else None}",
            f"Selected: {accounting['selected']}; eligible: "
            f"{accounting['eligible']}",
            f"Transcripts: {self.transcripts['status']}",
            *self._counts(), "",
        ]
        for row in self.generation:
            lines += self._generation_lines(row)
        for row in self.source_replays:
            lines.append(f"{row['experiment']} replay source contracts: "
                         f"{row['status']}")
            lines += [f"  - {note}" for note in row["notes"]]
            if row["error"]:
                lines.append(f"  - CRITICAL: {row['error']}")
        lines += [f"{name}: no batch result."
                  for name in accounting["not_processed"]]
        for row in self._recorded_checks:
            if row["status"] != "not_run":
                lines.append(f"{row['experiment']} recorded contracts: "
                             f"{row['status']}")
                lines += [f"  - {note}" for note in row["notes"]]
                if row["error"]:
                    lines.append(f"  - {row['error']}")
        lines += [f"{name}: replay baseline identity differs."
                  for name in self._foreign_replays]
        lines += [f"{entry['experiment']} transcript: {entry['error']}"
                  for entry in self.transcripts["experiments_failed"]]
        if self.transcripts["error"]:
            lines.append("Transcript error: " + self.transcripts["error"])
        lines += [f"{row['experiment']} batch error: {row['error']}"
                  for row in self.errors]
        if self.source_error:
            lines.append(f"CRITICAL: {self.source_error}")
        lines += [f"Summary error: {text}" for text in self._summary_errors]
        return lines

    @staticmethod
    def _generation_lines(row: dict) -> list[str]:
        """Write what happened to one reference.

        Parameters
        ----------
        row: dict
            Its result.

        Returns
        -------
        list[str]
            Lines of a Markdown file.

        """

        check = row["source_contracts"]
        lines = [
            f"{row['experiment']} generation: {row['status']} "
            f"{row['error'] or row['reason'] or ''}",
            f"  - Reference coverage: {row['coverage_status']}",
            f"  - Recording validation: {row['reference_validation']}",
            *(f"  - {finding}" for finding in row["coverage_review"]),
            f"  - Source contracts: {check['status']}",
            *(f"  - {note}" for note in check["notes"])]
        if check["error"]:
            lines.append(f"  - CRITICAL: {check['error']}")
        return lines

    def save_bundle(self, *, traces: bool = True) -> Path | None:
        """Save one zip with the files that are needed to assess the run.

        Besides what ``run_bundle.save_run_bundle`` collects, it has the
        summary of the run, and for each experiment the recipe, the
        certificate and the reviewers' comments.

        Parameters
        ----------
        traces: bool, optional
            Whether to include the traces and outputs of both workspaces of
            each experiment. Defaults to True.

        Returns
        -------
        pathlib.Path | None
            The zip in ``_run_bundles``. None if it could not be saved; the
            reason is printed.

        """

        root, workspaces = self.suite.root, self.suite.workspaces
        extra = [workspaces / f"_suite_summary.{suffix}"
                 for suffix in ("json", "md")]
        for stem in self.selected:
            extra += [workspaces / f"{stem}_baseline.json",
                      workspaces / f"{stem}_generator.ipynb",
                      *sorted((root / "comments").glob(f"{stem}_*.json"))]
        try:
            path = save_run_bundle(
                root, self.selected, self._source, extra=extra,
                traces=traces, suite=git_source(root),
                recorded=certified_sources(workspaces, self.selected))
        except Exception as error:
            print(f"REVIEW: Run bundle not saved: {error}")
            return None
        print(f"Run bundle: {path} ({path.stat().st_size / 1e6:.1f} MB)")
        return path
