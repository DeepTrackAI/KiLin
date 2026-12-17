"""Run the paper's reference example: checking and suggesting references.

The script builds one literature project, ``reference_papers``, from a
committed revision of the article corpus, as a user would in the desktop
app: the article, the copy of the article with planted miscitations, and
the works the article cites. It then organizes the sources by role, as in
the app's source panel: the cited works (and the uncited distractor) get
the role ``paper``, while the article and its copy keep the default role
``document``. ``suggest_reference`` is set to suggest only sources with the
role ``paper``. The article and its copy contain every test sentence word
for word; with the roles, they are not suggested for their own sentences.

KíLín is asked, through the ordinary answering pipeline (router, tool,
saved conversation and trace):

- check the references of the article (run ``check``), and of the copy
  (run ``planted``). A check reads only the named paper and the files its
  references match, so the other copy does not take part; the roles do
  not affect it;
- one request per test sentence for a reference to cite (run
  ``suggest``).

Each request is asked in a new conversation; the same requests typed in
the app on the same folders give the same answers.

The project generates at the default temperature of the literature type,
as in the app, so a rerun can give slightly different verdicts. Apart from
the roles and the candidate roles of ``suggest_reference``, all settings
are the defaults. Confirmation prompts are answered "continue": every
claim is checked. The workspace is kept under
``sandbox/reference_example/`` with a fixed name, so it can be opened in
the desktop app afterwards and the saved conversations used for the
figures.

Scoring uses the hand annotations in ``reference_annotations.json``:

- reference matching: the file matched to each reference entry, against
  the expected file when the annotations give one;
- citation detection: detected (sentence, reference) pairs against the
  pairs identified by hand (precision and recall);
- claim checking: the verdict of each planted miscitation (flagged when
  "not supported", "contradicted" or "no matching passage") and of every unmodified citation of
  the original article (flagged ones are possible false alarms, listed for
  reading);
- suggestion: for sentences that one work states (tools, uses, results),
  the rank of that work among the papers the tool suggested, in the order
  of its answer; for background sentences, the rank of the best of the
  acceptable works and how many of them were suggested. Papers with the
  same verdict and score share a rank, reported as a tie.

Matching and citation detection are rule-based: the script recomputes them
with the tool's own functions on the indexed passages and checks that the
counts agree with those the tool reported. Verdicts and suggestions are
read from the session trace.

Results are written to ``_si_article_/reference_analysis/results/`` as
JSON, with a Markdown worksheet for reading the verdicts.

Usage, from the repository root::

    uv run --no-sync python \\
        _si_article_/reference_analysis/reference_example.py
    uv run --no-sync python \\
        _si_article_/reference_analysis/reference_example.py \\
        --ref v0.1.0 --planted path/to/article_planted.pdf
    uv run --no-sync python \\
        _si_article_/reference_analysis/reference_example.py --only check

Models must already be in the local Hugging Face cache unless
``--allow-download`` is given.

"""

from __future__ import annotations

from argparse import ArgumentParser
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory, gettempdir
from time import perf_counter

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from _si_article_.code_analysis.paper_numbers import (  # noqa: E402
    default_temperature,
    describe_environment,
    routed_intent,
    set_router_model,
    show_progress,
)

ANALYSIS_DIRECTORY = Path(__file__).resolve().parent
ANNOTATIONS_FILE = ANALYSIS_DIRECTORY / "reference_annotations.json"
OUTPUT_DIRECTORY = ANALYSIS_DIRECTORY / "results"
WORKSPACE_DIRECTORY = REPOSITORY_ROOT / "sandbox" / "reference_example"

# Every run generates at the literature type's default temperature.
TEMPERATURE = default_temperature("literature")

# Role given to the works that may be suggested; the article and its copy
# keep the literature type's default role.
SUGGESTION_ROLE = "paper"

# Verdicts that flag a citation as a problem, as in the paper: not
# supported, contradicted, or no matching passage (verdict "not found").
FLAGGED = ("not supported", "contradicted", "not found")

RUNS = ("check", "planted", "suggest")


# -------------------------------------------------------------------------
# Small helpers
# -------------------------------------------------------------------------


def normalized(text: str) -> str:
    """Return text reduced to lowercase letters and digits.

    Parameters
    ----------
    text: str
        Text from a PDF or from the annotations.

    Returns
    -------
    str
        The text without spaces, punctuation or line-break hyphens, so a
        sentence extracted from a PDF matches the annotation of it.

    """

    return re.sub(r"[^a-z0-9]", "", text.lower())


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of a file.

    Parameters
    ----------
    path: pathlib.Path
        File to hash.

    Returns
    -------
    str
        Hexadecimal digest.

    """

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git(*arguments: str) -> str:
    """Run a git command in the repository and return its output.

    Parameters
    ----------
    *arguments: str
        Arguments after ``git -C <repository>``.

    Returns
    -------
    str
        Stripped standard output.

    Raises
    ------
    RuntimeError
        If git fails.

    """

    completed = subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), *arguments],
        capture_output=True, text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(arguments)} failed: {completed.stderr.strip()}"
        )
    return completed.stdout.strip()


def code_version() -> dict[str, object]:
    """Describe the KíLín code that runs the example.

    Returns
    -------
    dict[str, object]
        The checked-out commit, the installed package version, and whether
        ``kilin/`` has uncommitted changes (results of a modified checkout
        do not correspond to any commit).

    """

    import kilin

    changes = git("status", "--porcelain", "--", "kilin")
    return {
        "commit": git("rev-parse", "HEAD"),
        "describe": git("describe", "--tags", "--always", "--dirty"),
        "package_version": getattr(kilin, "__version__", None),
        "uncommitted_kilin_changes": bool(changes),
    }


def trace_details(trace_path: Path, operation: str) -> list[dict]:
    """Return the details of every traced operation with a given name.

    Parameters
    ----------
    trace_path: pathlib.Path
        Conversation trace of one session.
    operation: str
        Operation name without its sequence prefix, such as
        ``tool_reference_check_claim``.

    Returns
    -------
    list[dict]
        The ``details`` of each matching operation, in trace order.

    """

    found: list[tuple[int, dict]] = []

    def walk(node: object) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if (
                    isinstance(value, dict)
                    and re.fullmatch(rf"\d+_{operation}", key)
                ):
                    sequence = value.get("event", {}).get("sequence", 0)
                    found.append((sequence, value.get("details", {})))
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(json.loads(trace_path.read_text(encoding="utf-8")))
    return [details for _, details in sorted(found, key=lambda x: x[0])]


# -------------------------------------------------------------------------
# Corpus and projects
# -------------------------------------------------------------------------


def export_corpus(ref: str, folder: str, destination: Path) -> dict:
    """Export the corpus folder of one committed revision.

    Parameters
    ----------
    ref: str
        Git revision, tag or branch.
    folder: str
        Corpus folder, relative to the repository root.
    destination: pathlib.Path
        Empty directory that receives the files of the folder.

    Returns
    -------
    dict
        The requested reference and the resolved commit.

    Raises
    ------
    RuntimeError
        If the revision or the folder cannot be exported.

    """

    commit = git("rev-parse", ref)
    archive = subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), "archive", "--format=tar",
         commit, "--", folder],
        capture_output=True,
    )
    if archive.returncode != 0:
        raise RuntimeError(
            f"Cannot export {folder} at {ref}: "
            f"{archive.stderr.decode(errors='replace').strip()}"
        )
    with TemporaryDirectory() as unpacked:
        subprocess.run(
            ["tar", "-x", "-C", unpacked], input=archive.stdout, check=True
        )
        source = Path(unpacked) / folder
        for path in sorted(source.rglob("*")):
            if path.is_file():
                target = destination / path.relative_to(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
    return {"ref": ref, "commit": commit, "folder": folder}


def stage_sources(
    corpus: Path,
    planted: Path | None,
    planted_name: str,
    staging: Path,
) -> Path:
    """Prepare the source folder of the project.

    Parameters
    ----------
    corpus: pathlib.Path
        The exported corpus: the article and the works it cites.
    planted: pathlib.Path | None
        The copy of the article with planted miscitations, or None.
    planted_name: str
        File name of the copy in the project.
    staging: pathlib.Path
        Empty directory for the source folder.

    Returns
    -------
    pathlib.Path
        The whole corpus and the copy. The folder name fixes the workspace
        name (``project_reference_papers``).

    """

    folder = staging / "reference_papers"
    folder.mkdir(parents=True)
    for path in sorted(corpus.rglob("*")):
        if path.is_file():
            target = folder / path.relative_to(corpus)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    if planted is not None:
        shutil.copy2(planted, folder / planted_name)
    return folder


def organize_sources(
    project: object, documents: Sequence[str]
) -> dict[str, object]:
    """Give the cited works a role and limit suggestions to it.

    Parameters
    ----------
    project: kilin.QAProject
        The workspace.
    documents: Sequence[str]
        Source paths (relative to ``sources/``) that keep the default role:
        the article and its copy.

    Returns
    -------
    dict[str, object]
        The role of every source and the candidate roles of
        ``suggest_reference``, as saved in the workspace.

    Notes
    -----
    Uses the same calls as the app's source panel and tool settings:
    ``preview_source_manifest`` and ``apply_source_manifest`` for the
    roles, and ``save_tool_settings`` for ``[tool.suggest_reference]`` in
    ``profile.ini``. Repeating them on a reused workspace changes nothing.

    """

    import kilin
    from kilin.tool_settings import save_tool_settings

    try:
        inspection = kilin.inspect_source_manifest(project)
    except FileNotFoundError:
        # A workspace created before source organization existed.
        kilin.initialize_source_manifest(project)
        inspection = kilin.inspect_source_manifest(project)
    paths = [item.path for item in inspection.snapshot.manifest.files]
    missing = sorted(set(documents) - set(paths))
    if missing:
        raise RuntimeError(f"Not among the project's sources: {missing}")
    edits = tuple(
        kilin.RoleEdit(path, SUGGESTION_ROLE)
        for path in paths if path not in documents
    )
    kilin.apply_source_manifest(
        project, kilin.preview_source_manifest(project, edits)
    )
    tools = save_tool_settings(
        project.root, "suggest_reference",
        {"candidate_roles": [SUGGESTION_ROLE]},
    )
    roles = {
        item.path: item.role
        for item in kilin.inspect_source_manifest(project).snapshot
        .manifest.files
    }
    candidate_roles = next(
        tool["settings"].get("candidate_roles")
        for tool in tools if tool["name"] == "suggest_reference"
    )
    if candidate_roles != [SUGGESTION_ROLE]:
        raise RuntimeError(
            f"suggest_reference candidate roles: {candidate_roles}"
        )
    return {"roles": roles, "suggest_candidate_roles": candidate_roles}


def open_project(source: Path, allow_download: bool) -> object:
    """Create or synchronize a literature workspace for one run.

    Parameters
    ----------
    source: pathlib.Path
        Source folder of the run.
    allow_download: bool
        Keep model downloads enabled.

    Returns
    -------
    kilin.QAProject
        The workspace ``sandbox/reference_example/project_<source name>``,
        set to the literature type's default temperature (also in a
        workspace saved with another value).

    """

    import kilin
    from kilin.project import configure_project

    WORKSPACE_DIRECTORY.mkdir(parents=True, exist_ok=True)
    workspace = WORKSPACE_DIRECTORY / f"project_{source.name}"
    project = None
    if workspace.exists():
        try:
            project = kilin.synchronize_project_workspace(source, workspace)
        except (OSError, ValueError) as error:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            retired = workspace.with_name(f"{workspace.name}_old_{stamp}")
            print(f"Cannot reuse {workspace.name} ({error}); "
                  f"renamed it to {retired.name}.")
            workspace.rename(retired)
    if project is None:
        project = kilin.prepare_project_workspace(
            source, "literature", WORKSPACE_DIRECTORY
        )
        if project.root != workspace:
            raise RuntimeError(
                f"Expected the workspace {workspace}, got {project.root}."
            )
    return configure_project(
        project.root,
        {"temperature": TEMPERATURE, "allow_download": allow_download},
    )


def open_session(project_root: Path) -> object:
    """Open a traced session on a workspace.

    Parameters
    ----------
    project_root: pathlib.Path
        Workspace to open.

    Returns
    -------
    kilin.RAGSession
        The open session.

    """

    import kilin

    session = kilin.RAGSession(
        project_root,
        progress_callback=show_progress,
        trace=kilin.TraceConfig(enabled=True),
    )
    print()
    return session


def ask(session: object, question: str) -> dict[str, object]:
    """Ask one question as a user would, and record what happened.

    Parameters
    ----------
    session: kilin.RAGSession
        Open session.
    question: str
        The question.

    Returns
    -------
    dict[str, object]
        The answer, the routed intent, the tool's summary, the trace file
        and the time. Every confirmation is answered "continue"; a request
        to choose between options is recorded and cancelled, since the
        questions name the paper.

    """

    choices: list[dict[str, object]] = []

    def choose(question_text: str, options: Sequence[str]) -> None:
        choices.append({"question": question_text, "options": list(options)})
        return None

    started = perf_counter()
    answer = session.ask(
        question,
        confirm_callback=lambda plan: "continue",
        choice_callback=choose,
    )
    elapsed = perf_counter() - started
    trace_path = Path(session.conversation_path)
    turn = session.turns[-1]
    return {
        "question": question,
        "answer": answer,
        "intent": routed_intent(trace_path),
        "tool_summary": dict(turn.parameters.get("tool") or {}),
        "choices_requested": choices,
        "trace_file": str(trace_path.relative_to(REPOSITORY_ROOT)),
        "wall_s": round(elapsed, 1),
    }


# -------------------------------------------------------------------------
# Rule-based stage: reference matching and citation detection
# -------------------------------------------------------------------------


def rule_based_report(session: object, article: str) -> object:
    """Recompute the tool's rule-based check of the article.

    Parameters
    ----------
    session: kilin.RAGSession
        Session on a project containing the article.
    article: str
        The article's file name, as indexed.

    Returns
    -------
    kilin.tools.reference_check.ReferenceReport
        Reference entries, the file matched to each, and the in-text
        citations, without verdicts (no model is called).

    Notes
    -----
    This calls the same functions as the tool, in the same way, so its
    results equal those behind the tool's answer; ``score_check`` verifies
    the counts against the tool's summary. When the article has several
    reference lists, the last one is used, as the tool does by default.

    """

    from collections import defaultdict

    from kilin.tools._shared.references import reference_lists
    from kilin.tools.reference_check import _configuration as config
    from kilin.tools.reference_check import check_references
    from kilin.tools.reference_check._matching import paper_identity
    from kilin.tools.reference_check._resolution import linkable_entry

    source_root = Path(session.project.source)
    by_file: dict[Path, list] = defaultdict(list)
    for chunk in session.chunks:
        by_file[Path(chunk.path)].append(chunk)
    paper = Path(article)
    if paper not in by_file:
        raise RuntimeError(f"{article} has no indexed passages.")

    def on_disk(path: Path) -> Path | None:
        file = source_root / path
        return file if file.is_file() else None

    others = [
        paper_identity(path, passages, on_disk(path), config.MATCH_RULES)
        for path, passages in by_file.items()
        if path != paper and path.suffix.lower() not in {".bib", ".bbl"}
    ]
    lists = reference_lists(
        by_file[paper], config.REFERENCE_LAYOUT, on_disk(paper),
        accept_short=linkable_entry,
    )
    if len(lists) > 1:
        print(f"Note: {article} has {len(lists)} reference lists; "
              "scoring the last one.")
    return check_references(
        paper, by_file[paper], on_disk(paper), others, -1
    )


def detected_pairs(report: object) -> list[dict[str, object]]:
    """List the (sentence, reference) pairs the tool detected.

    Parameters
    ----------
    report: ReferenceReport
        Rule-based report of the article.

    Returns
    -------
    list[dict[str, object]]
        One entry per reference number cited in each sentence: the number,
        the marker as printed, the sentence's line and text.

    """

    pairs: dict[tuple[int, int, str], dict[str, object]] = {}
    for citation in report.scan.citations:
        sentence = citation.sentence
        for number in citation.numbers:
            key = (number, sentence.line, sentence.text)
            pairs.setdefault(key, {
                "reference": number,
                "marker": citation.marker,
                "line": sentence.line,
                "sentence": sentence.text,
            })
    return list(pairs.values())


def score_check(
    report: object,
    tool_summary: dict[str, object],
    annotations: dict[str, object],
) -> dict[str, object]:
    """Score reference matching and citation detection.

    Parameters
    ----------
    report: ReferenceReport
        Rule-based report of the original article.
    tool_summary: dict[str, object]
        Summary returned by the tool for the same article.
    annotations: dict[str, object]
        The hand annotations.

    Returns
    -------
    dict[str, object]
        Matching counts and, when annotated, matches against the expected
        files; citation detection precision and recall against the pairs
        identified by hand; and whether the recomputed counts agree with
        the tool's.

    """

    entries = [
        {
            "reference": entry.number,
            "entry": entry.text,
            "status": match.status,
            "file": match.path.as_posix() if match.path else None,
            "reason": match.reason,
        }
        for entry, match in zip(report.entries, report.matches)
    ]
    counts = {
        status: sum(e["status"] == status for e in entries)
        for status in ("found", "probable", "missing", "unreadable")
    }

    expected = {
        int(number): file
        for number, file in (annotations.get("references") or {}).items()
        if not str(number).startswith("_")
    }
    matching: dict[str, object] = {"counts": counts}
    if expected:
        correct = wrong = missed = 0
        for entry in entries:
            want = expected.get(entry["reference"], "unannotated")
            if want == "unannotated":
                continue
            got = entry["file"] if entry["status"] in (
                "found", "probable") else None
            if want is None and got is None:
                correct += 1
            elif want is not None and got == want:
                correct += 1
            elif got is None:
                missed += 1
            else:
                wrong += 1
        matching.update(
            {"annotated": len(expected), "correct": correct,
             "wrong_file": wrong, "missed": missed}
        )

    detected = detected_pairs(report)
    manual = [
        {"reference": number, "text": item["text"]}
        for item in annotations.get("citations", [])
        for number in item["references"]
    ]
    detection: dict[str, object] = {
        "detected": len(detected),
        "uncited": list(report.scan.uncited),
        "beyond_list": list(report.scan.beyond_list),
        "style": report.scan.style,
    }
    if manual:
        def same(pair: dict, item: dict) -> bool:
            return (
                pair["reference"] == item["reference"]
                and normalized(item["text"]) in normalized(pair["sentence"])
            )

        true_detected = [
            p for p in detected if any(same(p, m) for m in manual)
        ]
        found_manual = [m for m in manual if any(same(p, m) for p in detected)]
        detection.update({
            "manual": len(manual),
            "true_detected": len(true_detected),
            "precision": round(len(true_detected) / len(detected), 3)
            if detected else None,
            "recall": round(len(found_manual) / len(manual), 3),
            "missed": [m for m in manual if m not in found_manual],
            "extra": [p for p in detected if p not in true_detected],
        })

    agreement = {
        key: (counts[key], tool_summary.get(key))
        for key in ("found", "probable", "missing", "unreadable")
    }
    agreement["references"] = (len(entries), tool_summary.get("references"))
    agreement["citations"] = (
        len(report.scan.citations), tool_summary.get("citations")
    )
    return {
        "entries": entries,
        "matching": matching,
        "detection": detection,
        "agrees_with_tool": all(a == b for a, b in agreement.values()),
        "agreement": {k: list(v) for k, v in agreement.items()},
    }


# -------------------------------------------------------------------------
# Model stage: verdicts and suggestions
# -------------------------------------------------------------------------


def claims_of(trace_path: Path) -> list[dict[str, object]]:
    """Return every checked claim of a reference check, from its trace.

    Parameters
    ----------
    trace_path: pathlib.Path
        Trace of the session that ran the check.

    Returns
    -------
    list[dict[str, object]]
        Reference number, cited file, line, citing sentence, verdict,
        quotation status and reading stage of each claim.

    """

    keep = (
        "reference", "cited", "line", "citation_sentence", "cited_for",
        "verdict", "evidence_status", "quote_found", "quote_lines",
        "match_status", "verdict_stage", "suitability",
    )
    return [
        {key: details.get(key) for key in keep}
        for details in trace_details(trace_path, "tool_reference_check_claim")
    ]


def score_planted(
    claims: list[dict[str, object]], planted: list[dict[str, object]]
) -> dict[str, object]:
    """Score the verdicts of the planted miscitations.

    Parameters
    ----------
    claims: list[dict[str, object]]
        Checked claims of the copy with planted miscitations.
    planted: list[dict[str, object]]
        Annotated miscitations: ``text`` (distinctive words of the citing
        sentence), ``original`` and ``planted`` reference numbers.

    Returns
    -------
    dict[str, object]
        Per planted citation, the claim found for it and its verdict; the
        number flagged ("not supported" or "contradicted").

    """

    rows = []
    for item in planted:
        match = next(
            (
                claim for claim in claims
                if claim["reference"] == item["planted"]
                and normalized(item["text"])
                in normalized(claim["citation_sentence"] or "")
            ),
            None,
        )
        rows.append({
            **item,
            "checked": match is not None,
            "verdict": match["verdict"] if match else None,
            "flagged": bool(match and match["verdict"] in FLAGGED),
            "claim": match,
        })
    return {
        "planted": len(planted),
        "checked": sum(row["checked"] for row in rows),
        "flagged": sum(row["flagged"] for row in rows),
        "rows": rows,
    }


def score_unmodified(claims: list[dict[str, object]]) -> dict[str, object]:
    """Count the verdicts on the original article's citations.

    Parameters
    ----------
    claims: list[dict[str, object]]
        Checked claims of the original article.

    Returns
    -------
    dict[str, object]
        Claims checked, the count of each verdict, and the flagged claims
        (possible false alarms, to be read: some may be real problems of
        the published article).

    """

    verdicts: dict[str, int] = {}
    for claim in claims:
        verdicts[claim["verdict"]] = verdicts.get(claim["verdict"], 0) + 1
    flagged = [claim for claim in claims if claim["verdict"] in FLAGGED]
    return {
        "checked": len(claims),
        "verdicts": verdicts,
        "flagged": len(flagged),
        "flagged_claims": flagged,
    }


def suggestion_rank(
    trace_path: Path, expected: Sequence[str]
) -> dict[str, object]:
    """Rank the expected works among the papers the tool suggested.

    Parameters
    ----------
    trace_path: pathlib.Path
        Trace of the session that ran the suggestion.
    expected: Sequence[str]
        File names of the works that answer the sentence: the cited work
        for a specific sentence, every acceptable work for a background one.

    Returns
    -------
    dict[str, object]
        The papers in the order of the tool's answer (best verdict first,
        then the suitability score); ``rank``, the best position of an
        expected work among those suggested (1 = first; papers with the same
        verdict and score share a position), or None when none was
        suggested; ``tied``, whether another paper shares that position;
        and ``expected_suggested``, how many expected works were suggested.
        A paper the trace marks ``unconfirmed`` (support without a found
        quotation, listed as to check after the others) is not suggested;
        traces recorded before that flag existed have none.

    """

    from kilin.tools.suggest_reference.tool import _ORDER, _SUGGESTED

    def key(paper: dict) -> tuple[int, int]:
        return (
            _ORDER.get(paper.get("verdict"), 99),
            -(paper.get("suitability_score") or 0),
        )

    papers = trace_details(trace_path, "tool_suggest_reference_paper")
    ordered = sorted(papers, key=key)
    suggested = [
        p for p in ordered
        if p.get("verdict") in _SUGGESTED and not p.get("unconfirmed")
    ]
    wanted = set(expected)
    hits = [p for p in suggested if Path(p["paper"]).name in wanted]
    rank = tied = None
    if hits:
        best = key(hits[0])
        rank = 1 + sum(key(p) < best for p in suggested)
        tied = any(
            key(p) == best and Path(p["paper"]).name not in wanted
            for p in suggested
        )
    return {
        "papers": [
            {"paper": p["paper"], "verdict": p.get("verdict"),
             "score": p.get("suitability_score"),
             "evidence_status": p.get("evidence_status"),
             "unconfirmed": bool(p.get("unconfirmed"))}
            for p in ordered
        ],
        "expected_checked": sum(
            Path(p["paper"]).name in wanted for p in papers
        ),
        "expected_suggested": len(hits),
        "rank": rank,
        "tied": tied,
    }


def suggestion_scores(
    suggest: Sequence[dict[str, object]],
) -> dict[str, dict[str, object]]:
    """Count the suggestion results of each group of sentences.

    Parameters
    ----------
    suggest: Sequence[dict[str, object]]
        Per sentence, the recorded result with ``group``, ``rank`` and
        ``tied``.

    Returns
    -------
    dict[str, dict[str, object]]
        Per group: sentences, expected work first (alone or tied), first
        with a tie, in the top three, and suggested at all.

    """

    groups: dict[str, dict[str, object]] = {}
    for item in suggest:
        counts = groups.setdefault(item.get("group", "ungrouped"), {
            "sentences": 0, "first": 0, "first_tied": 0, "top3": 0,
            "suggested": 0,
        })
        rank = item.get("rank")
        counts["sentences"] += 1
        counts["first"] += rank == 1
        counts["first_tied"] += rank == 1 and bool(item.get("tied"))
        counts["top3"] += rank is not None and rank <= 3
        counts["suggested"] += rank is not None
    return groups


# -------------------------------------------------------------------------
# Runs
# -------------------------------------------------------------------------


def run_check(
    run: str,
    project: object,
    question: str,
    article: str,
) -> tuple[dict[str, object], object]:
    """Ask for a reference check and collect the results.

    Parameters
    ----------
    run: str
        ``check`` or ``planted``.
    project: kilin.QAProject
        Workspace of the run.
    question: str
        The request, naming the article.
    article: str
        The article's file name.

    Returns
    -------
    tuple[dict[str, object], ReferenceReport]
        The recorded answer with its claims, and the rule-based report.

    """

    session = open_session(project.root)
    try:
        record = ask(session, question)
        report = rule_based_report(session, article)
        record["index_status"] = session.index_status
        record["chunks"] = len(session.chunks)
    finally:
        session.close()
    record["claims"] = claims_of(REPOSITORY_ROOT / record["trace_file"])
    if record["intent"] != "reference_check":
        print(f"WARNING: {run} was routed to {record['intent']}.")
    return record, report


def run_suggest(
    project: object, sentences: list[dict[str, object]], template: str
) -> list[dict[str, object]]:
    """Ask for a reference for each test sentence, each in a new session.

    Parameters
    ----------
    project: kilin.QAProject
        The workspace, with suggestions limited to the cited works.
    sentences: list[dict[str, object]]
        Annotated sentences: ``group``, ``text`` and ``expected`` (file
        names of the works that answer it).
    template: str
        Request with a ``{sentence}`` placeholder.

    Returns
    -------
    list[dict[str, object]]
        Per sentence, the recorded answer and the rank of the expected
        works.

    """

    results = []
    for index, item in enumerate(sentences, start=1):
        print(f"Suggestion {index} of {len(sentences)}")
        session = open_session(project.root)
        try:
            record = ask(session, template.format(sentence=item["text"]))
        finally:
            session.close()
        record["workspace"] = str(project.root)
        record.update(item)
        record.update(suggestion_rank(
            REPOSITORY_ROOT / record["trace_file"], item["expected"]
        ))
        if record["intent"] != "suggest_reference":
            print(f"WARNING: sentence {index} was routed to "
                  f"{record['intent']}.")
        results.append(record)
    return results


def summarize(results: dict[str, object]) -> dict[str, object]:
    """Collect the numbers of the article's table.

    Parameters
    ----------
    results: dict[str, object]
        Everything recorded by the runs.

    Returns
    -------
    dict[str, object]
        One value per row of the table, None where a run was skipped.

    """

    check = results.get("check") or {}
    scores = check.get("scores", {})
    matching = scores.get("matching", {})
    detection = scores.get("detection", {})
    planted = (results.get("planted") or {}).get("planted_scores", {})
    unmodified = check.get("unmodified_scores", {})
    suggest = results.get("suggest") or []
    specific = [item for item in suggest if item.get("group") != "background"]
    ranks = [item["rank"] for item in specific]
    return {
        "references": len(scores.get("entries", [])) or None,
        "references_matched": (
            matching.get("counts", {}).get("found", 0)
            + matching.get("counts", {}).get("probable", 0)
        ) if matching else None,
        "citations_detected": detection.get("detected"),
        "citations_manual": detection.get("manual"),
        "detection_precision": detection.get("precision"),
        "detection_recall": detection.get("recall"),
        "planted_flagged": planted.get("flagged"),
        "planted": planted.get("planted"),
        "unmodified_flagged": unmodified.get("flagged"),
        "unmodified_checked": unmodified.get("checked"),
        "suggestion_first": sum(r == 1 for r in ranks) if specific else None,
        "suggestion_top3": (
            sum(r is not None and r <= 3 for r in ranks) if specific else None
        ),
        "suggestion_sentences": len(specific) or None,
        "suggestion_groups": suggestion_scores(suggest) if suggest else None,
        "time_check_min": round(check["wall_s"] / 60, 1) if check else None,
        "time_suggest_min": (
            round(sum(item["wall_s"] for item in suggest) / 60, 1)
            if suggest else None
        ),
    }


def worksheet(results: dict[str, object]) -> str:
    """Write a Markdown worksheet for reading the verdicts.

    Parameters
    ----------
    results: dict[str, object]
        Everything recorded by the runs.

    Returns
    -------
    str
        The worksheet: summary, flagged unmodified citations, planted
        miscitations, and suggestions, each with the sentence and verdict.
        The quotations and comments are in the reports in each workspace's
        ``outputs`` folder.

    """

    lines = ["# Reference example: worksheet", ""]
    lines += [f"- {key}: {value}" for key, value in results["summary"].items()]
    check = results.get("check")
    if check:
        lines += ["", "## Unmodified citations flagged", "",
                  "Read each: a false alarm, or a real problem of the "
                  "article?", ""]
        for claim in check["unmodified_scores"]["flagged_claims"]:
            lines += [
                f"- **[{claim['reference']}] {claim['cited']}**, line "
                f"{claim['line']}: {claim['verdict']} "
                f"({claim['evidence_status']})",
                f"  > {claim['citation_sentence']}",
            ]
        lines += ["", "## All verdicts on the original article", ""]
        for claim in check["claims"]:
            lines.append(
                f"- [{claim['reference']}] line {claim['line']}: "
                f"{claim['verdict']} ({claim['evidence_status']})"
            )
    planted = results.get("planted")
    if planted:
        lines += ["", "## Planted miscitations", ""]
        for row in planted["planted_scores"]["rows"]:
            lines += [
                f"- [{row['original']}→{row['planted']}] "
                f"{'flagged' if row['flagged'] else 'not flagged'}: "
                f"{row['verdict']}",
                f"  > {row['text']}",
            ]
    if results.get("suggest"):
        lines += ["", "## Suggestions", ""]
        for item in results["suggest"]:
            tie = " (tied)" if item.get("tied") else ""
            lines.append(
                f"- {item.get('group', '')}: expected "
                f"{', '.join(item['expected'])}: rank {item['rank']}{tie}"
            )
            lines.append(f"  > {item['text']}")
            for paper in item["papers"]:
                lines.append(
                    f"  - {paper['paper']}: {paper['verdict']} "
                    f"({paper['score']})"
                )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Run the reference example and save its results.

    Parameters
    ----------
    argv: Sequence[str] | None, optional
        Command-line arguments. Defaults to ``None``, which reads
        ``sys.argv``.

    Returns
    -------
    int
        Exit status, 0 on success.

    """

    parser = ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--ref", default="HEAD",
        help="git revision of the corpus to export (default: HEAD)",
    )
    parser.add_argument(
        "--annotations", type=Path, default=ANNOTATIONS_FILE,
        help="annotation file (default: reference_annotations.json)",
    )
    parser.add_argument(
        "--planted", type=Path,
        help="copy of the article with planted miscitations "
             "(default: the annotation file's 'planted_file')",
    )
    parser.add_argument(
        "--only", choices=RUNS, action="append",
        help="run only this part; repeat for several",
    )
    parser.add_argument(
        "--router-model", default=None,
        help="intent (router) model of the project, a Hugging Face ID such "
             "as Qwen/Qwen3-8B-MLX-4bit (default: the packaged default)",
    )
    parser.add_argument(
        "--allow-download", action="store_true",
        help="download models missing from the local cache",
    )
    args = parser.parse_args(argv)

    if not args.allow_download:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

    annotations = json.loads(args.annotations.read_text(encoding="utf-8"))
    article = annotations["article"]
    runs = args.only or list(RUNS)
    planted_file = args.planted or (
        (args.annotations.parent / annotations["planted_file"]).resolve()
        if annotations.get("planted_file") else None
    )
    if planted_file is not None and not Path(planted_file).is_file():
        print(f"No planted copy at {planted_file}.")
        planted_file = None
    if "planted" in runs and planted_file is None:
        print("No planted copy found; skipping the planted run.")
        runs = [run for run in runs if run != "planted"]

    results: dict[str, object] = {
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": describe_environment(),
        "code": code_version(),
        "temperature": TEMPERATURE,
        "runs": runs,
    }
    if results["code"]["uncommitted_kilin_changes"]:
        print("WARNING: kilin/ has uncommitted changes; the results do not "
              "correspond to a commit.")

    # A fixed staging folder: a workspace is synchronized from the same
    # source path on every run, as in paper_numbers.prepare_code_project.
    staging = Path(gettempdir()) / "kilin_reference_example"
    if staging.exists():
        shutil.rmtree(staging)
    corpus = staging / "corpus"
    corpus.mkdir(parents=True)
    results["corpus"] = export_corpus(
        args.ref, annotations["corpus_folder"], corpus
    )
    if not (corpus / article).is_file():
        raise SystemExit(f"{article} is not in the exported corpus.")
    results["corpus"]["files"] = {
        path.relative_to(corpus).as_posix(): sha256(path)
        for path in sorted(corpus.rglob("*")) if path.is_file()
    }
    if planted_file is not None:
        # The copy is part of the papers project whenever it exists, so the
        # project holds the same files whichever runs are selected.
        results["planted_file"] = {
            "path": str(planted_file), "sha256": sha256(Path(planted_file))
        }
    planted_name = Path(planted_file).name if planted_file else ""
    if planted_name == article:
        raise SystemExit(
            "The planted copy needs a file name different from the "
            f"article's ({article})."
        )
    source = stage_sources(
        corpus,
        Path(planted_file) if planted_file is not None else None,
        planted_name, staging / "sources",
    )
    project = open_project(source, args.allow_download)
    results["source_organization"] = organize_sources(
        project, [name for name in (article, planted_name) if name]
    )
    projects = {"papers": project}
    results["router_model"] = set_router_model(project, args.router_model)

    question = annotations["check_question"]
    if "check" in runs:
        record, report = run_check(
            "check", projects["papers"], question.format(article=article),
            article,
        )
        record["scores"] = score_check(
            report, record["tool_summary"], annotations
        )
        record["unmodified_scores"] = score_unmodified(record["claims"])
        if not record["scores"]["agrees_with_tool"]:
            print("WARNING: recomputed counts differ from the tool's: "
                  f"{record['scores']['agreement']}")
        record["workspace"] = str(projects["papers"].root)
        results["check"] = record
    if "planted" in runs:
        record, _ = run_check(
            "planted", projects["papers"],
            question.format(article=planted_name), planted_name,
        )
        record["planted_scores"] = score_planted(
            record["claims"], annotations.get("planted", [])
        )
        record["workspace"] = str(projects["papers"].root)
        results["planted"] = record
    if "suggest" in runs:
        results["suggest"] = run_suggest(
            projects["papers"], annotations.get("suggestions", []),
            annotations["suggest_question"],
        )

    results["summary"] = summarize(results)
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = OUTPUT_DIRECTORY / f"reference_example_{stamp}.json"
    output.write_text(
        json.dumps(results, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    sheet = OUTPUT_DIRECTORY / f"reference_example_{stamp}_worksheet.md"
    sheet.write_text(worksheet(results), encoding="utf-8")

    print("\nSummary")
    for key, value in results["summary"].items():
        print(f"  {key}: {value}")
    print(f"\nResults: {output.relative_to(REPOSITORY_ROOT)}")
    print(f"Worksheet: {sheet.relative_to(REPOSITORY_ROOT)}")
    print("Workspaces to open in the app: "
          f"{WORKSPACE_DIRECTORY.relative_to(REPOSITORY_ROOT)}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
