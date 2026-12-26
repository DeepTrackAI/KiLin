"""Present KíLín comparison snapshots without rerunning an experiment.

Key Features
------------
- Read-only report discovery and visual, coverage-aware summaries.
- Side-by-side saved answers and expandable execution diagnostics.
- Optional exact model texts verified against recorded SHA-256 digests.
- Shared reference decoding for local diagnostics, with explicit read issues.
- Independent visual Markdown exports alongside native reports.

Module Structure
----------------
- ``load_report``, ``discover_reports``: read saved comparisons.
- ``overview``, ``question_explorer``, ``operation_explorer``: HTML views of
  one comparison.
- ``batch_overview``: one HTML view of several comparisons.
- ``event_inventory``, ``event_inventory_html``: recorded events by their type.
- ``analysis_markdown``, ``save_analysis``: the overview as Markdown.
- Private functions format values, build tables, and look up local traces.

Examples
--------
>>> from pathlib import Path
>>> from kilin.system_testing import analysis
>>> report = Path('workspaces/020_hello_world_comparison.json')
>>> data = analysis.load_report(report)  # doctest: +SKIP
>>> analysis.overview(data)  # doctest: +SKIP

No model calls or network access are required. HTML is
escaped, and optional Markdown rendering disables active links and images.
The JSON snapshot is authoritative for the displayed metrics; inspecting
it does not revalidate the workspaces.

"""

from __future__ import annotations

from collections import Counter
from difflib import unified_diff
from hashlib import sha256
from html import escape
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

from kilin._paths import is_linked

from .comparison import COMPARISON_FORMAT_VERSION
from .traces import read_recording

__all__ = [
    "load_report", "discover_reports", "overview", "batch_overview",
    "question_explorer", "operation_explorer", "analysis_markdown",
    "save_analysis", "event_inventory", "event_inventory_html",
]

SIDES = ("original", "replayed")
METRICS = (
    ("token_f1", "Token F1"), ("embedding_cosine", "Embedding cosine"),
    ("evidence_jaccard", "Evidence Jaccard"),
    ("citation_jaccard", "Citation Jaccard"),
)
PROVENANCE_METRICS = (
    ("evidence_structural_jaccard", "Evidence structural Jaccard"),
    ("evidence_content_jaccard", "Evidence content Jaccard"),
    ("evidence_source_jaccard", "Evidence source Jaccard"),
    ("citation_structural_jaccard", "Citation structural Jaccard"),
    ("citation_content_jaccard", "Citation content Jaccard"),
    ("citation_source_jaccard", "Citation source Jaccard"),
)
SUFFIX = "_comparison.json"

# Scope every selector to the report. Jupyter's theme variables allow the
# same HTML output to be legible in light and dark themes.
STYLE = """<style>
.ks-review {font-family:var(--jp-ui-font-family,system-ui,sans-serif);
 color:var(--jp-ui-font-color1,#1e293b); line-height:1.5; font-size:13px;
 --ks-bg:var(--jp-layout-color1,#fff);
 --ks-muted:var(--jp-ui-font-color2,#526276);
 --ks-border:var(--jp-border-color2,#d6dce4);
 --ks-soft:var(--jp-layout-color2,#f4f6f9);}
.ks-review h2,.ks-review h3,.ks-review h4 {margin:18px 0 8px;}
.ks-review .ks-caption {color:var(--ks-muted);font-size:12px;}
.ks-review .ks-cards {display:grid;grid-template-columns:
 repeat(4,minmax(0,1fr));gap:10px;margin:12px 0;}
.ks-review .ks-card {padding:12px;border:1px solid var(--ks-border);
 border-radius:8px;background:var(--ks-bg);min-width:0;}
.ks-review .ks-value {font-size:21px;font-weight:650;overflow-wrap:anywhere;}
.ks-review .ks-ok {color:#16804a;} .ks-review .ks-warn {color:#bc7710;}
.ks-review .ks-bad {color:#c43d42;}
.ks-review .ks-muted {color:var(--ks-muted);}
.ks-review .ks-scroll {overflow-x:auto;}
.ks-review table {border-collapse:collapse;width:100%;margin:8px 0 14px;}
.ks-review th,.ks-review td {padding:6px 9px;vertical-align:top;
 border-bottom:1px solid var(--ks-border);text-align:left;
 overflow-wrap:anywhere;}
.ks-review th {background:var(--ks-soft);font-weight:600;}
.ks-review .ks-pair {display:grid;grid-template-columns:
 repeat(2,minmax(0,1fr));gap:12px;margin:10px 0;}
.ks-review .ks-pane {min-width:0;overflow-x:auto;padding:10px 12px;
 border:1px solid var(--ks-border);border-radius:6px;}
.ks-review .ks-original {border-top:3px solid #8493a7;}
.ks-review .ks-replayed {border-top:3px solid #3476b8;}
.ks-review .ks-pane h4 {margin:0 0 10px;}
.ks-review pre {white-space:pre-wrap;overflow-wrap:anywhere;
 text-align:left;margin:5px 0;padding:7px;background:var(--ks-soft);}
.ks-review .ks-text {white-space:pre-wrap;overflow-wrap:anywhere;}
.ks-review details {border:1px solid var(--ks-border);border-radius:6px;
 padding:9px 12px;margin:8px 0;}
.ks-review summary {cursor:pointer;font-weight:600;overflow-wrap:anywhere;}
.ks-review summary + div {margin-top:10px;}
.ks-review .ks-bar {height:7px;background:var(--ks-soft);border-radius:4px;
 min-width:75px;width:100%;overflow:hidden;margin:4px 0;}
.ks-review .ks-fill {height:100%;border-radius:4px;background:#3476b8;}
.ks-review .ks-fill-original {background:#8493a7;}
.ks-review .ks-diff-add {color:#16804a;}
.ks-review .ks-diff-remove {color:#c43d42;}
@media(max-width:760px) {.ks-review .ks-pair {grid-template-columns:1fr;}
 .ks-review .ks-cards {grid-template-columns:repeat(2,minmax(0,1fr));}}
@media(max-width:420px) {.ks-review .ks-cards {grid-template-columns:1fr;}}
</style>"""


def _dict(value):
    """Return a mapping or an empty mapping for unavailable sections.

    Parameters
    ----------
    value: object
        Recorded value to inspect or format.

    Returns
    -------
    dict
        Original mapping or an empty dictionary.

    """
    return value if isinstance(value, dict) else {}


def _list(value):
    """Return a list or an empty list for unavailable inventories.

    Parameters
    ----------
    value: object
        Recorded value to inspect or format.

    Returns
    -------
    list
        Original list or an empty list.

    """
    return value if isinstance(value, list) else []


def _at(value, *keys):
    """Retrieve nested report fields without substituting missing values.

    Parameters
    ----------
    value: object
        Recorded value to inspect or format.
    *keys: str
        Nested dictionary keys, in traversal order.

    Returns
    -------
    object
        Nested value, or None when unavailable.

    """
    for key in keys:
        value = _dict(value).get(key)
    return value


def _number(value):
    """Retain finite numeric measurements, excluding Boolean flags.

    Parameters
    ----------
    value: object
        Recorded value to inspect or format.

    Returns
    -------
    int | float | None
        Finite number, or None.

    """
    return (value if type(value) in (int, float) and math.isfinite(value)
            else None)


def _format(value):
    """Format measurements while distinguishing null, zero and false.

    Parameters
    ----------
    value: object
        Recorded value to inspect or format.

    Returns
    -------
    str
        Text of the value, ``n/a`` for None and for numbers that are not
        finite.

    """
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, float):
        return f"{value:.4g}" if math.isfinite(value) else "n/a"
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def _seconds(value):
    """Convert a recorded millisecond value to a labeled duration.

    Parameters
    ----------
    value: object
        Recorded value to inspect or format.

    Returns
    -------
    str
        Seconds with three decimals, or ``n/a``.

    """
    value = _number(value)
    return "n/a" if value is None else f"{value / 1000:.3f} s"


def _e(value):
    """Escape every data-derived value before insertion into HTML.

    Parameters
    ----------
    value: object
        Recorded value to inspect or format.

    Returns
    -------
    str
        Text that is safe in HTML, also inside of an attribute.

    """
    return escape(_format(value), quote=True)


def _table(headers, rows):
    """Create a scrollable HTML table with escaped cells.

    Parameters
    ----------
    headers: sequence[str]
        Column headings in display order.
    rows: iterable
        Rows of values, one sequence per table row.

    Returns
    -------
    str
        HTML table that can be scrolled sideways.

    """
    head = "".join(f"<th>{_e(x)}</th>" for x in headers)
    body = "".join("<tr>" + "".join(f"<td>{_e(x)}</td>" for x in row)
                   + "</tr>" for row in rows)
    return (f'<div class="ks-scroll"><table><thead><tr>{head}</tr></thead>'
            f"<tbody>{body}</tbody></table></div>")


def _section(title, body, *, expanded=False):
    """Create a native collapsible panel, without JavaScript.

    Parameters
    ----------
    title: str
        Panel heading, escaped before insertion.
    body: str
        Trusted, already rendered HTML fragment.
    expanded: bool
        Whether the collapsible panel starts open.

    Returns
    -------
    str
        HTML ``details`` element.

    """
    state = " open" if expanded else ""
    return (f'<details{state}><summary>{_e(title)}</summary>'
            f"<div>{body}</div></details>")


def _wrap(body):
    """Wrap an HTML fragment in scoped Jupyter-compatible styling.

    Parameters
    ----------
    body: str
        Trusted, already rendered HTML fragment.

    Returns
    -------
    str
        The styles and the fragment, as one block.

    """
    return STYLE + f'<div class="ks-review">{body}</div>'


def _raw(value):
    """Present complete escaped JSON for detailed diagnostic inspection.

    Parameters
    ----------
    value: object
        Recorded value to inspect or format.

    Returns
    -------
    str
        HTML ``pre`` element with indented JSON.

    """
    return "<pre>" + _e(json.dumps(value, indent=2, ensure_ascii=False)) + (
        "</pre>"
    )


def _pair(left, right):
    """Place trusted rendered fragments in labeled side-by-side panes.

    Parameters
    ----------
    left: str
        Original-side text or rendered content.
    right: str
        Replay-side text or rendered content.

    Returns
    -------
    str
        HTML with both fragments side by side.

    """
    return ('<div class="ks-pair">'
            '<div class="ks-pane ks-original"><h4>Original</h4>'
            f'{left}</div><div class="ks-pane ks-replayed">'
            f'<h4>Replay</h4>{right}</div></div>')


def _card(label, value, detail="", tone="muted"):
    """Create a compact metric tile with an optional status tone.

    Parameters
    ----------
    label: str
        Human-readable label.
    value: object
        Recorded value to inspect or format.
    detail: str
        Optional supplementary text.
    tone: str
        Trusted CSS status class suffix.

    Returns
    -------
    str
        HTML of one tile.

    """
    return (f'<div class="ks-card"><div class="ks-caption">{_e(label)}'
            f'</div><div class="ks-value ks-{tone}">{_e(value)}</div>'
            f'<div class="ks-caption">{_e(detail)}</div></div>')


def _bar(value, maximum=1, *, original=False):
    """Scale a nonnegative finite number; missing has no bar.

    Parameters
    ----------
    value: object
        Recorded value to inspect or format.
    maximum: float
        Positive reference scale for the bar.
    original: bool
        Use the original-side bar style.

    Returns
    -------
    str
        HTML bar, or an empty text without a usable value.

    """
    value = _number(value)
    if value is None or maximum <= 0 or value < 0:
        return ""
    width = min(value / maximum, 1) * 100
    cls = "ks-fill ks-fill-original" if original else "ks-fill"
    return (f'<div class="ks-bar"><div class="{cls}" '
            f'style="width:{width:.4f}%"></div></div>')


def _metric_value(value):
    """Format a similarity on its native scale, including negatives.

    Parameters
    ----------
    value: object
        Recorded value to inspect or format.

    Returns
    -------
    str
        Number with four decimals, or ``n/a``.

    """
    value = _number(value)
    return "n/a" if value is None else f"{value:.4f}"


def _questions(data):
    """Return aligned committed questions in report order.

    Parameters
    ----------
    data: dict
        Saved comparison snapshot; never modified.

    Returns
    -------
    list[dict]
        Aligned question operations in chronological order.

    """
    return [op for op in data["operations"]
            if isinstance(op.get("question"), dict)]


def _question_metrics(op):
    """Extract the four similarity measurements from one question pair.

    Parameters
    ----------
    op: dict
        One aligned operation from the comparison.

    Returns
    -------
    tuple
        Token F1, embedding cosine, evidence and citation overlap.

    """
    q = op["question"]
    return (
        _at(q, "answer", "token_f1"),
        _at(q, "answer", "embedding", "cosine"),
        _at(q, "evidence", "overlap", "jaccard"),
        _at(q, "evidence", "citations", "overlap", "jaccard"),
    )


def _agreement(data):
    """Count observed equality separately from measurement coverage.

    Parameters
    ----------
    data: dict
        Saved comparison snapshot; never modified.

    Returns
    -------
    list[tuple]
        Agreement counts with measured and total coverage.

    """
    questions = _questions(data)
    rows = []
    for field, label in (("intent", "Intent"),
                         ("retrieval_mode", "Retrieval mode"),
                         ("tool", "Functional tool result")):
        if field == "tool":
            values = []
            for op in questions:
                q = op["question"]
                if "tool_comparison" in q:
                    values.append(_at(q, "tool_comparison",
                                      "functional_equal"))
                else:
                    pair = _dict(q.get("tool"))
                    if all(side in pair for side in SIDES):
                        values.append(pair["original"] == pair["replayed"])
            measured = [v for v in values if type(v) is bool]
            rows.append((label, sum(measured), len(measured),
                         len(questions)))
            continue
        pairs = [_dict(op["question"].get(field)) for op in questions]
        available = [pair for pair in pairs if all(
            side in pair and (field == "tool" or pair[side] is not None)
            for side in SIDES)]
        rows.append((label, sum(pair["original"] == pair["replayed"]
                                for pair in available),
                     len(available), len(questions)))
    return rows


def _mapped_state(data):
    """Count recorded final-state equality only for available flags.

    Parameters
    ----------
    data: dict
        Saved comparison snapshot; never modified.

    Returns
    -------
    list[tuple]
        Mapped-state agreement counts and coverage.

    """
    state = data["final_state"]
    rows = []
    for key, label in (("name_equal", "Conversation name"),
                       ("archival_equal", "Archival state"),
                       ("lineage_equal", "Lineage"),
                       ("turn_prefix_equal", "Mapped turn prefix"),
                       ("kept_out_equal", "Kept out of the overview"),
                       ("remembered_equal", "What KíLín remembers"),
                       ("feedback_equal", "Feedback")):
        items = (_list(state.get("feedback")) if key == "feedback_equal"
                 else _list(state.get("conversations")))
        flag = "equal" if key == "feedback_equal" else key
        observed = [item[flag] for item in items
                    if type(item.get(flag)) is bool]
        rows.append((label, sum(observed), len(observed), len(items)))
    return rows


def _alignment_label(data):
    """Describe strict alignment with an optional inspection note.

    Parameters
    ----------
    data: dict
        Saved comparison snapshot; never modified.

    Returns
    -------
    str
        Alignment label, including inspection-only annotation.

    """
    if data.get("inspection", data.get("batch_inspection")):
        return "diverged (inspection only)"
    return data["alignment"].get("status")


def _status(data):
    """Translate only structural alignment status into a display tone.

    Parameters
    ----------
    data: dict
        Saved comparison snapshot; never modified.

    Returns
    -------
    str
        CSS status tone.

    """
    status = data["alignment"].get("status")
    return {"complete": "ok", "invalid_recording": "bad",
            "diverged": "warn", "diagnostic": "warn"}.get(status, "muted")


def load_report(path: str | Path) -> dict:
    """Read one native comparison snapshot of the supported format.

    Parameters
    ----------
    path: str | pathlib.Path
        Local regular JSON comparison report. Symlinks are rejected.

    Returns
    -------
    dict
        Saved report, with its original measurements unchanged.

    Raises
    ------
    ValueError
        Unsupported schema, malformed sections or invalid event inventory.
    OSError
        Report cannot be read.

    """
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular comparison report: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if type(_at(data, "format_version")) is not int or (
            data["format_version"] != COMPARISON_FORMAT_VERSION):
        raise ValueError("Unsupported comparison report format version; "
                         "regenerate the comparison report.")
    for key in ("alignment", "summary", "original", "replayed", "files",
                "final_state", "embedding_evaluation"):
        if not isinstance(data.get(key), dict):
            raise ValueError(f"Invalid report section: {key}")
    for key in ("operations", "report_issues"):
        if not isinstance(data.get(key), list):
            raise ValueError(f"Invalid report section: {key}")
    if any(not isinstance(op, dict) for op in data["operations"]):
        raise ValueError("Invalid operation record.")
    if data["alignment"].get("status") not in (
            "complete", "diagnostic", "diverged", "invalid_recording"):
        raise ValueError("Unknown alignment status.")
    if not event_inventory(data)["complete"]:
        raise ValueError("Missing or invalid independent event counts; "
                         "regenerate the comparison report.")
    return data


def discover_reports(directory: str | Path) -> tuple[dict, dict]:
    """Discover direct native report files, isolating unreadable reports.

    Parameters
    ----------
    directory: str | pathlib.Path
        Real workspace parent directory.

    Returns
    -------
    tuple[dict, dict]
        Snapshots and error messages keyed by experiment stem. Discovery
        does not use absolute paths embedded in the recorded reports.

    Raises
    ------
    ValueError
        If the directory is missing or a link.

    """
    directory = Path(directory)
    if is_linked(directory) or not directory.is_dir():
        raise ValueError(f"Expected a real directory: {directory}")
    reports, errors = {}, {}
    for path in sorted(directory.glob(f"*{SUFFIX}")):
        stem = path.name.removesuffix(SUFFIX)
        try:
            reports[stem] = load_report(path)
        except (OSError, ValueError, TypeError) as error:
            errors[stem] = str(error)
    return reports, errors


def _diagnostics(data):
    """Show validation, unmatched operations, and report-level issues.

    Parameters
    ----------
    data: dict
        Saved comparison snapshot; never modified.

    Returns
    -------
    str
        HTML of both sides, of the alignment, and of the receipts.

    """
    blocks = []
    for side in SIDES:
        value = data[side]
        rows = []
        for key, label in (("validation_issues", "Issue"),
                           ("validation_warnings", "Warning")):
            for issue in _list(value.get(key)):
                rows.append((label, issue.get("code"), issue.get("sequence"),
                             issue.get("path"), issue.get("message")))
        body = _table(("Level", "Code", "Sequence", "Path", "Message"), rows)
        blocks.append(body if rows else "<p>No recorded diagnostics.</p>")
    alignment = data["alignment"]
    body = _pair(*blocks)
    if alignment.get("reason") is not None:
        body += f'<p>{_e(alignment["reason"])}</p>'
    if data.get("inspection", data.get("batch_inspection")):
        note = data.get("inspection", data.get("batch_inspection"))
        body += "<p>" + _e(note["message"]) + "</p>"
    if data.get("reference_publication"):
        body += _section("Reference publication", _raw(
            data["reference_publication"]))
    if data.get("replay_execution"):
        body += _section("Replay execution provenance", _raw(
            data["replay_execution"]))
    for key in ("original_unmatched", "replayed_unmatched"):
        rows = _list(alignment.get(key))
        if rows:
            body += _section(key.replace("_", " ").title(), _raw(rows))
    if data["report_issues"]:
        body += _section("Report issues", _raw(data["report_issues"]),
                         expanded=True)
    return body


def _timings(data):
    """Plot paired outer command durations on one shared scale.

    Parameters
    ----------
    data: dict
        Saved comparison snapshot; never modified.

    Returns
    -------
    str
        HTML with two bars for each operation.

    """
    ops = data["operations"]
    times = [_number(_at(op, "duration", side, "ms"))
             for op in ops for side in SIDES]
    maximum = max([x for x in times if x is not None] + [1])
    body = ('<p class="ks-caption">Original: slate · Replay: blue. '
            'One common scale; missing durations have no bar.</p>')
    for op in ops:
        title = f'{op.get("original_sequence")} · {op.get("kind")}'
        q = _at(op, "question", "question")
        if q is not None:
            title += " · " + str(q)
        body += f'<p><b>{_e(title)}</b></p><div class="ks-pair">'
        for side in SIDES:
            value = _at(op, "duration", side, "ms")
            body += (f'<div>{_e(side.title())}: {_e(_seconds(value))}'
                     + _bar(value, maximum, original=side == "original")
                     + "</div>")
        body += "</div>"
    return body if ops else "<p>No paired operations.</p>"


def _state(data):
    """Summarize workspace-level settings, tokens and final inventories.

    Parameters
    ----------
    data: dict
        Saved comparison snapshot; never modified.

    Returns
    -------
    str
        HTML tables, and panels with the complete records.

    """
    rows = []
    for key, label in (("usage", "Saved turn"),
                       ("traced_chat_usage", "Traced call")):
        for kind in ("input_tokens", "output_tokens"):
            cells = [f"{label} · {kind}"]
            for side in SIDES:
                entry = _dict(_at(data, side, key, kind))
                coverage = ("available_turns", "total_turns") if key == (
                    "usage") else ("available_records", "total_records")
                cells.extend((_format(entry.get("recorded_total")),
                              f'{_format(entry.get(coverage[0]))}/'
                              f'{_format(entry.get(coverage[1]))}'))
            rows.append(cells)
    body = ("<h3>Token usage and coverage</h3>"
            '<p class="ks-caption">Saved-turn and traced-call counters '
            'overlap; do not add them.</p>' + _table(
                ("Boundary", "Original", "Coverage", "Replay", "Coverage"),
                rows))
    diffs = [(op.get("original_sequence"), item)
             for op in data["operations"]
             for item in _list(op.get("settings_differences"))]
    body += "<h3>Recorded settings differences</h3>"
    body += (_table(("Sequence", "Difference"), diffs) if diffs else
             "<p>No differences reported for the matched operations.</p>")
    rows = []
    for kind, inventory in data["files"].items():
        changes = _dict(_at(inventory, "changes"))
        rows.append([kind] + [len(changes[k]) if isinstance(
            changes.get(k), list) else None for k in
            ("added", "removed", "changed", "unchanged")])
    body += "<h3>Final file inventories</h3>" + _table(
        ("Directory", "Added", "Removed", "Changed", "Unchanged"), rows)
    body += _section("Complete file identities and inventory issues",
                     _raw(data["files"]))
    body += "<h3>Final mapped state</h3>" + _table(
        ("Observation", "Equal", "Available", "Mapped"), _mapped_state(data))
    body += _section("Final mapped conversation and feedback state",
                     _raw(data["final_state"]))
    body += _section("Recorded environments and model identities", _pair(
        *[_raw({k: data[s].get(k) for k in ("environments", "models")})
          for s in SIDES]))
    if any("plugin_provenance" in data[s] for s in SIDES):
        body += _section("Recorded plugin identities", _pair(
            *[_raw(data[s].get("plugin_provenance")) for s in SIDES]))
        changes = [(op.get("original_sequence"), pair)
                   for op in data["operations"]
                   for pair in _list(op.get("plugin_provenance"))
                   if pair.get("status") != "equal"]
        body += _section("Plugin identity differences and unknowns",
                         _table(("Sequence", "Observation"), changes))
    if any(data[s].get("source_organization") for s in SIDES):
        body += _section("Recorded semantic source organization", _pair(
            *[_raw(data[s].get("source_organization")) for s in SIDES]))
        changes = [(op.get("original_sequence"), pair)
                   for op in data["operations"]
                   for pair in _list(op.get("source_organization"))
                   if pair.get("equal") is not True]
        body += _section("Semantic source differences and unknowns",
                         _table(("Sequence", "Observation"), changes))
    return body


def overview(data: dict) -> str:
    """Render a visual overview of a comparison snapshot.

    Parameters
    ----------
    data: dict
        Native version-1 comparison report.

    Returns
    -------
    str
        HTML containing alignment, coverage, per-question similarities,
        paired timings, validation and workspace-state diagnostics.

    """
    a, s = data["alignment"], data["summary"]
    ops, questions = data["operations"], _questions(data)
    diffs = sum(len(_list(op.get("settings_differences"))) for op in ops)
    matched = a.get("matched_operations")
    body = ("<h2>Workspace comparison</h2>"
            '<p class="ks-caption">Saved measurement snapshot. '
            'Similarity is not a correctness or quality verdict.</p>')
    body += '<div class="ks-cards">' + _card(
        "Alignment", _alignment_label(data), a.get("reason") or "",
        _status(data))
    body += _card("Matched operations", matched,
                  "Original / replay: " + " / ".join(_format(len(
                      _list(data[k].get("operations")))) for k in SIDES))
    body += _card("Matched questions", s.get("questions"),
                  f'{_format(s.get("exact_answers"))} exact saved answers')
    body += _card("Settings differences", diffs, "Matched operations")
    for key, label in (*METRICS, *PROVENANCE_METRICS):
        metric = _dict(s.get(key))
        body += _card(label, _metric_value(metric.get("mean")),
                      f'{_format(metric.get("available"))}/'
                      f'{_format(metric.get("total"))} available')
    body += "</div>"
    body += _table(("Workspace", "Valid", "Events", "Commands"), [
        (side.title(), data[side].get("valid"), data[side].get("event_count"),
         len(_list(data[side].get("operations")))) for side in SIDES])
    body += _section("Validation and alignment diagnostics", _diagnostics(
        data), expanded=a.get("status") != "complete")
    if "first_divergence" in data:
        body += _section("First observed divergence (not causal)",
                         _raw(data["first_divergence"]), expanded=True)
    body += "<h3>Question agreement</h3>"
    if not questions:
        body += "<p>No aligned committed question pairs.</p>"
    else:
        body += _table(("Question", "Exact", "Normalized", "Token F1",
                        "Cosine", "Evidence", "Citation",
                            "Intent O / R"), [
            (f'Q{i} · {op["question"].get("question")}',
             _at(op, "question", "answer", "exact_equal"),
             _at(op, "question", "answer", "normalized_equal"),
             *(_metric_value(x) for x in _question_metrics(op)),
             " / ".join(_format(_at(op, "question", "intent", side))
                        for side in SIDES))
            for i, op in enumerate(questions, 1)])
        for i, op in enumerate(questions, 1):
            value = _question_metrics(op)[0]
            body += (f'<div>Q{i} · Token F1: {_e(_metric_value(value))}</div>'
                     + _bar(value))
    body += "<h3>Recorded behavior agreement</h3>" + _table(
        ("Observation", "Equal", "Available", "Question pairs"),
        _agreement(data))
    body += ('<p class="ks-caption">Two null tool summaries are equal '
             'recorded absences, not proof that no tool ran.</p>')
    body += "<h3>Effective model-call reproducibility</h3>" + (
        _model_reproducibility_html(data))
    body += "<h3>Recorded tool outcomes</h3>" + _tool_outcomes_html(data)
    body += _section("Stage-specific performance", _performance_html(data),
                     expanded=True)
    body += "<h3>Recorded operation durations</h3>" + _timings(data)
    duration = _dict(s.get("paired_command_duration_ms"))
    body += ('<p><b>Paired measured total:</b> '
             f'{_e(_seconds(duration.get("original")))} / '
             f'{_e(_seconds(duration.get("replayed")))} · '
             f'{_e(duration.get("available"))}/{_e(duration.get("total"))} '
             'operations. Nested diagnostics are not summed.</p>')
    body += _state(data)
    body += _section("Embedding evaluation", _raw(
        data["embedding_evaluation"]))
    return _wrap(body)


def event_inventory(data: dict) -> dict:
    """Check the independent event inventories recorded for both sides.

    Counts must reconcile with each recording's total independently of
    alignment. Missing or malformed inventories cannot establish event
    differences and are never reconstructed from aligned operations.

    Parameters
    ----------
    data: dict
        Saved comparison snapshot; never modified.

    Returns
    -------
    dict
        Count coverage, per-side inventories and event-type differences.

    """
    counts = {side: Counter() for side in SIDES}
    expected = {side: _at(data, side, "event_count") for side in SIDES}
    complete = True
    for side in SIDES:
        raw = _at(data, side, "event_counts")
        if not isinstance(raw, dict) or not all(
                isinstance(k, str) and type(v) is int and v >= 0
                for k, v in raw.items()):
            complete = False
            continue
        counts[side].update(raw)
        if (type(expected[side]) is not int or
                sum(counts[side].values()) != expected[side]):
            complete = False
    differences = []
    if complete:
        for name in sorted(counts["original"].keys() |
                           counts["replayed"].keys()):
            old, new = (counts[side][name] for side in SIDES)
            if old != new:
                differences.append({"event_type": name, "original": old,
                                    "replayed": new, "delta": new - old})
    return {"complete": complete, "expected": expected,
            "counts": {side: dict(counts[side]) for side in SIDES},
            "differences": differences}


def _local_trace_data(root):
    """Decode local diagnostics through the authoritative recording reader.

    Parameters
    ----------
    root: pathlib.Path | None
        Explicit local workspace directory.

    Returns
    -------
    dict
        Decoded events, readable issues and event-specific decoding failures.
        Partial recordings remain inspectable, with all issues retained.

    """
    empty = {"events": [], "errors": [], "invalid": set()}
    if root is None:
        empty["errors"].append("Local workspace unavailable.")
        return empty
    try:
        root = Path(root)
        trace_dir = root / "logs" / "traces"
        if (is_linked(root) or is_linked(root / "logs")
                or is_linked(trace_dir) or not trace_dir.is_dir()):
            raise ValueError("Local trace directory unavailable.")
        recording = read_recording(root)
    except (OSError, ValueError, TypeError, RecursionError) as error:
        empty["errors"].append(str(error))
        return empty
    errors = []
    invalid = set()
    for issue in recording.issues:
        location = issue.path or "workspace"
        if issue.sequence is not None:
            location += f" (sequence {issue.sequence})"
            invalid.add((issue.path, issue.sequence))
        errors.append(f"{location}: {issue.code}: {issue.message}")
    return {"events": recording.events, "errors": errors,
            "invalid": invalid}


def _local_events(root, kinds):
    """Read resolved local events of selected types, including merged ends.

    Parameters
    ----------
    root: pathlib.Path
        Explicit local repository or workspace directory.
    kinds: set[str]
        Recorded event types to include.

    Returns
    -------
    dict | None
        Local events and decoding issues, or None for an omitted root.
        Failed payloads remain labelled as unverified details. Other decoder
        passes may have expanded independent fields, so these are not
        claimed to be the raw stored payload or a verified observation.

    """
    if root is None:
        return None
    local = _local_trace_data(root)
    records = []
    for event in local["events"]:
        if event.event_type not in kinds:
            continue
        record = {"path": event.path, "location": event.location,
                  "metadata": event.metadata,
                  "exact_content": event.exact_content}
        if (event.path, event.sequence) in local["invalid"]:
            record.update(details=None, unverified_details=event.details)
        else:
            record["details"] = event.details
        records.append(record)
    return {"events": records, "errors": local["errors"]}


def event_inventory_html(data: dict, *, original=None, replayed=None,
                         include_details: bool = False) -> str:
    """Render reconciled event counts and optional local trace details.

    Local references are verified and expanded by the recording reader.
    Event text is not verified against the saved report and never changes
    its metrics. Events of a changed type are listed on both sides without
    claiming individual event pairing. Decoding issues remain visible.

    Parameters
    ----------
    data: dict
        Saved comparison snapshot; never modified.
    original: str | pathlib.Path | None
        Explicit local reference directory, if available.
    replayed: str | pathlib.Path | None
        Explicit local replay directory, if available.
    include_details: bool, optional
        Include locally read event details, not verified against the report.
        Defaults to False.

    Returns
    -------
    str
        HTML, also if the counts of a side are incomplete.

    """
    result = event_inventory(data)
    body = "<h2>Event inventory</h2>"
    body += _table(("Side", "Reported total", "Counted in report"), [
        (side, result["expected"][side],
         sum(result["counts"][side].values())) for side in SIDES])
    if not result["complete"]:
        return _wrap(body + "<p>Complete event inventory unavailable; "
                     "do not interpret partial counts as differences. "
                     "Regenerate the comparison report.</p>")
    differences = result["differences"]
    if differences:
        body += _table(("Event type", "Original", "Replay", "Delta"), [
            (r["event_type"], r["original"], r["replayed"], r["delta"])
            for r in differences])
        if include_details:
            kinds = {item["event_type"] for item in differences}
            body += _section("Local events of changed types", _pair(
                *[_raw(_local_events(root, kinds))
                  for root in (original, replayed)]))
            body += ("<p>Local trace details may differ from the saved "
                     "snapshot if the workspace was changed.</p>")
    else:
        body += "<p>Every recorded event-type count agrees.</p>"
    names = sorted(set(result["counts"]["original"]) |
                   set(result["counts"]["replayed"]))
    body += _section("Full event inventory", _table(
        ("Event type", "Original", "Replay"), [
            (name, *(result["counts"][side].get(name, 0) for side in SIDES))
            for name in names]))
    body += ("<p>Count differences are descriptive; they are not alone "
             "evidence of a replay defect.</p>")
    return _wrap(body)


def _flag_counts(values):
    """Count measured Boolean observations without imputing missing values.

    Parameters
    ----------
    values: iterable
        Boolean flags or unavailable observations.

    Returns
    -------
    dict
        Equal, available and total counts.

    """
    values = list(values)
    observed = [v for v in values if type(v) is bool]
    return {"equal": sum(observed), "available": len(observed),
            "total": len(values)}


def _release_measurements(data: dict) -> dict:
    """Collect a compact set of measurements for one point comparison.

    Parameters
    ----------
    data: dict
        Native comparison snapshot, possibly from an incomplete recording.

    Returns
    -------
    dict
        Independent recording coverage and paired behavioral observations.

    """
    questions = _questions(data)
    summary = data["summary"]
    agreement = {label: dict(equal=equal, available=available, total=total)
                 for label, equal, available, total in _agreement(data)}
    agreement["Exact saved answers"] = _flag_counts(
        _at(op, "question", "answer", "exact_equal") for op in questions)
    context = [row for op in data["operations"]
               for row in _list(op.get("context"))]
    for label, kinds, field in (
        ("Final history selection", ("history.selection.result",),
         "final_turn_ids"),
        ("Memory inventory identities", ("memory.sync.result",
                                         "project.memory.sync.result"), None),
        ("Retrieved memory identities", ("conversation_memory.retrieved",),
         None),
    ):
        if not all("context" in op for op in data["operations"]):
            continue
        agreement[label] = _flag_counts(
            _at(row, "selection_equal", field) if field else
            row.get("identity_equal") for row in context
            if row.get("event_type") in kinds)
    for name, label in (("evidence_jaccard", "Exact evidence agreement"),
                        ("citation_jaccard", "Resolved citation agreement")):
        index = 2 if name == "evidence_jaccard" else 3
        values = [_question_metrics(op)[index] for op in questions]
        agreement[label] = _flag_counts(
            v == 1 if _number(v) is not None else None for v in values)
    for key, label in PROVENANCE_METRICS:
        if key not in summary:
            continue
        category, metric = key.split("_", 1)
        path = ("question", "evidence")
        if category == "citation":
            path += ("citations",)
        values = [_at(op, *path, "overlap", metric) for op in questions]
        agreement[label] = _flag_counts(
            v == 1 if _number(v) is not None else None for v in values)
    model = _dict(summary.get("model_reproducibility"))
    for label, category in (("Comparable T=0 model outputs",
                             "zero_temperature"),
                            ("Comparable T>0 model outputs",
                             "nonzero_temperature")):
        metric = _at(model, "conditional", category)
        if isinstance(metric, dict):
            agreement[label] = {
                "equal": metric.get("equal_outputs"),
                "available": metric.get("available_outputs"),
                "total": metric.get("identical_inputs"),
            }
    coverage = {}
    for name, field, matched in (
        ("operations", "operations", data["alignment"].get(
            "matched_operations")),
        ("questions", "saved_questions", summary.get("questions")),
    ):
        coverage[name] = {"matched": matched, **{
            side: len(data[side][field]) if isinstance(data[side].get(field),
                                                       list) else None
            for side in SIDES}}
    return {"coverage": coverage, "agreement": agreement,
            "token_f1": summary.get("token_f1"),
            "tool_transitions": summary.get("tool_transitions"),
            "model_reproducibility": model or None}


def _coverage_text(numerator, denominator):
    """Format explicit counts; missing coverage is not a successful zero.

    Parameters
    ----------
    numerator: int | None
        Measured or equal count.
    denominator: int | None
        Relevant recorded population.

    Returns
    -------
    str
        ``<numerator>/<denominator>``, or ``n/a`` if one of them is missing.

    """
    if type(numerator) is not int or type(denominator) is not int:
        return "n/a"
    return f"{numerator}/{denominator}"


def _release_rows(rows):
    """Build the compact experiment table shared by HTML and Markdown.

    Parameters
    ----------
    rows: list[dict]
        Batch action rows containing the current or explicitly saved metrics.

    Returns
    -------
    list[tuple]
        Execution status and paired coverage, without a composite score.

    """
    result = []
    for row in rows:
        metrics = _dict(row.get("release_measurements"))
        cover = _dict(metrics.get("coverage"))
        exact = _at(metrics, "agreement", "Exact saved answers") or {}
        counts = []
        for name in ("operations", "questions"):
            record = _dict(cover.get(name))
            counts.append(_coverage_text(record.get("matched"),
                                         record.get("original")))
        result.append((row.get("experiment"), row.get("execution_status"),
                       row.get("replay_status"), *counts,
                       _coverage_text(exact.get("equal"),
                                      exact.get("available")),
                       _metric_value(_at(metrics, "token_f1", "mean")),
                       _at(row, "issue_counts", "review")))
    return result


def _release_totals(rows, *, include_saved=False):
    """Summarize one invocation, keeping saved snapshots separate.

    Parameters
    ----------
    rows: list[dict]
        Batch action rows with compact measurement snapshots.
    include_saved: bool, optional
        Include saved snapshots for explicitly report-only displays.

    Returns
    -------
    dict
        Execution counters, measured coverage and tool outcome counts.

    """
    execution = Counter(row.get("execution_status") for row in rows)
    eligible = [row["release_measurements"] for row in rows
                if isinstance(row.get("release_measurements"), dict) and
                (include_saved or row.get("snapshot") == "current")]
    transitions = Counter()
    coverage = {name: Counter() for name in ("operations", "questions")}
    for item in eligible:
        transitions.update(_dict(item.get("tool_transitions")))
        for name in coverage:
            record = _dict(_at(item, "coverage", name))
            for key, value in record.items():
                if type(value) is int:
                    coverage[name][key] += value
                    coverage[name][key + "_snapshots"] += 1
    return {"complete": execution["complete"],
            "blocked": execution["blocked"],
            "inspection": execution["inspection only"],
            "diagnostic": execution["diagnostic"],
            "saved": execution["saved snapshot"],
            "fresh": sum(r.get("replay_status") == "completed" for r in rows),
            "review_experiments": sum(bool(_at(r, "issue_counts", "review"))
                                      for r in rows),
            "snapshots": len(eligible), "coverage": coverage,
            "tool_transitions": dict(transitions)}


def _release_agreement_rows(rows, *, include_saved=False):
    """Aggregate counts, not averages of per-experiment percentages.

    Parameters
    ----------
    rows: list[dict]
        Batch action rows with compact measurement snapshots.
    include_saved: bool, optional
        Include saved reports for an explicitly historical display.

    Returns
    -------
    list[tuple]
        Metric label, equal count, available count, population and snapshot
        coverage. A metric that a snapshot does not have is not imputed.

    """
    sums = {}
    snapshots = 0
    for row in rows:
        if not include_saved and row.get("snapshot") != "current":
            continue
        metrics = row.get("release_measurements")
        if not isinstance(metrics, dict):
            continue
        snapshots += 1
        for label, value in _dict(metrics.get("agreement")).items():
            if all(type(value.get(k)) is int
                   for k in ("equal", "available", "total")):
                sums.setdefault(label, Counter()).update(value)
                sums[label]["snapshots"] += 1
    return [(label, value["equal"], value["available"], value["total"],
             f'{value["snapshots"]}/{snapshots}')
            for label, value in sums.items()]


def _model_reproducibility_html(data):
    """Show actual-input comparisons and conditional output coverage.

    Parameters
    ----------
    data: dict
        Saved comparison snapshot.

    Returns
    -------
    str
        Escaped HTML tables with explicit measurement boundaries.

    """
    model = _at(data, "summary", "model_reproducibility")
    if not isinstance(model, dict):
        return "<p>Effective model-call measurements unavailable.</p>"
    body = (f'<p>Paired calls: {_e(model.get("paired_calls"))}; '
            f'unpaired inputs: {_e(model.get("unpaired_inputs"))}.</p>')
    body += _table(("Observation", "Equal", "Available", "Paired calls"), [
        (key, value.get("equal"), value.get("available"), value.get("total"))
        for key, value in _dict(model.get("agreement")).items()])
    body += _table(("Conditional category", "Equal outputs",
                    "Available outputs", "Identical recorded inputs"), [
        (key, value.get("equal_outputs"), value.get("available_outputs"),
         value.get("identical_inputs")) for key, value in
        _dict(model.get("conditional")).items()])
    body += ("<p>Conditional agreement uses equal recorded model revision, "
             "backend, device, effective settings, rendered prompt and token "
             "count. Normalized prompts are diagnostic only. This does not "
             "establish identical unrecorded runtime state.</p>")
    return body


def _performance_html(data):
    """Show category timing and throughput without summing nested spans.

    Parameters
    ----------
    data: dict
        Comparison snapshot with independent full-workspace performance.

    Returns
    -------
    str
        Escaped timing observations and coverage, or unavailable note.

    """
    performance = data.get("performance")
    if not isinstance(performance, dict):
        return "<p>Stage-specific performance unavailable.</p>"
    names = dict.fromkeys(name for side in SIDES for name in
                          _dict(_at(performance, side, "spans")))
    rows = []
    for name in names:
        metrics = [_dict(_at(performance, side, "spans", name))
                   for side in SIDES]
        rows.append((name, *[value for metric in metrics for value in (
            _seconds(metric.get("duration_ms")),
            _coverage_text(metric.get("available"), metric.get("total")))]))
    body = _table(("Category", "Original", "Coverage", "Replay", "Coverage"),
                  rows)
    body += _table(("Rate", "Original tokens/s", "Coverage",
                    "Replay tokens/s", "Coverage"), [
        (name, *[value for side in SIDES for value in (
            _at(performance, side, "throughput", name, "tokens_per_second"),
            _coverage_text(_at(performance, side, "throughput", name,
                               "available"), _at(performance, side,
                                                 "throughput", name,
                                                 "total")))])
        for name in ("generation", "reply")])
    body += ("<p>Whole valid recordings, not only matched operations. "
             "Nested intervals within a category and clock domain are merged; "
             "categories overlap and are not additive. Rates use recorded "
             "generated-token counts and include prompt processing; reply "
             "timing includes additional overhead. Conditions are not "
             "controlled, so no performance-regression verdict is "
             "implied.</p>")
    return body


def _tool_outcomes_html(data):
    """Display paired tool transitions and their saved reasons and outputs.

    Parameters
    ----------
    data: dict
        Saved comparison snapshot.

    Returns
    -------
    str
        Concise transition table with expandable full outcome records.

    """
    rows, detail = [], ""
    for i, op in enumerate(_questions(data), 1):
        tools = _dict(_at(op, "question", "tool_comparison"))
        transition = tools.get("transition")
        if transition in (None, "not_applicable"):
            continue
        outcomes = _dict(tools.get("outcomes"))
        rows.append((f"Q{i}", *(_at(outcomes, side, "status")
                                for side in SIDES), transition,
                     *(_at(outcomes, side, "tool") for side in SIDES)))
        detail += _section(f"Q{i} · {transition}", _raw(outcomes))
    if not rows:
        return "<p>No paired applicable tool outcomes measured.</p>"
    return (_table(("Question", "Original", "Replay", "Transition",
                    "Original tool", "Replay tool"), rows) +
            "<p>Unknown completion is not proof of success. Historical "
            "generator coverage is separate.</p>" + detail)


def batch_overview(reports: dict, errors: dict | None = None,
                   *, runs: list | None = None) -> str:
    """Render cross-experiment measurements without a composite score.

    Parameters
    ----------
    reports: dict
        Comparison snapshots keyed by experiment stem.
    errors: dict | None, optional
        Report discovery errors keyed by stem.
    runs: list | None, optional
        Current batch execution rows. These remain separate from saved
        report measurements so an old report cannot imply a new run passed.

    Returns
    -------
    str
        Visual dashboard and isolated run or report errors.

    """
    # Associate only the current invocation's rows with their snapshots.
    # A report-only display is explicitly saved data, never a new test pass.
    if runs is None:
        rows = [{"experiment": name, "execution_status": "saved snapshot",
                 "snapshot": "saved", "release_measurements":
                 _release_measurements(data)}
                for name, data in reports.items()]
    else:
        rows = [dict(row) for row in runs]
        for row in rows:
            name = str(row.get("experiment", "")).removesuffix("_original")
            if "release_measurements" not in row and name in reports:
                row["release_measurements"] = _release_measurements(
                    reports[name])
    ordered = sorted(rows, key=lambda row: row.get("experiment", ""))
    totals = _release_totals(rows, include_saved=runs is None)
    body = "<h2>Release verification</h2>"
    if runs is not None:
        body += '<div class="ks-cards">' + "".join((
            _card("Current complete comparisons",
                  f'{totals["complete"]}/{len(rows)}', tone="ok" if
                  totals["complete"] == len(rows) and rows else "muted"),
            _card("Blocking experiments", totals["blocked"], tone="bad" if
                  totals["blocked"] else "muted"),
            _card("Fresh completed replays", totals["fresh"]),
            _card("Experiments with review findings",
                  totals["review_experiments"], tone="warn" if
                  totals["review_experiments"] else "muted"))) + "</div>"
        body += (f'<p>Inspection-only comparisons: '
                 f'{_e(totals["inspection"])}; '
                 f'diagnostic: {_e(totals["diagnostic"])}; '
                 f'saved snapshots: {_e(totals["saved"])}. A comparison-only '
                 'run does not count as a fresh replay.</p>')
    else:
        body += "<p>Saved reports only; no current execution verified.</p>"
    body += ("<p>Critical: blocking recording, replay or report failures. "
             "Review: differences or explicit incomplete outcomes requiring "
             "inspection. Information: descriptive observations. Neither "
             "complete execution nor exact text proves answer "
             "correctness.</p>")
    body += _table(("Experiment", "Execution", "Replay", "Operations M/O",
                    "Questions M/O", "Exact answers", "Token F1",
                    "Review groups"), _release_rows(ordered))
    body += '<p class="ks-caption">M/O = matched / recorded original; '
    body += 'invalid recordings may contain unverified observations. '
    body += ('Replay counts and unmatched operations are in detailed '
             'reports.</p>')
    if totals["snapshots"]:
        body += "<h3>Measurement coverage</h3>"
        body += _table(("Boundary", "Matched", "Original", "Replay"), [
            (name, *(value.get(key) if value.get(key + "_snapshots") ==
                     totals["snapshots"] else None for key in
                     ("matched", "original", "replayed")))
            for name, value in totals["coverage"].items()])
        body += "<h3>Behavioral agreement</h3>" + _table(
            ("Observation", "Equal", "Available", "Total", "Snapshots"),
            _release_agreement_rows(rows, include_saved=runs is None))
        body += ('<p class="ks-caption">Counts use available observations '
                 'from current comparisons (or explicitly saved reports in '
                 'report-only view). Unavailable metrics are not failures or '
                 'successes. Context metrics count occurrences, not '
                 'questions. Snapshots counts reports containing each '
                 'metric. No similarity threshold or composite score.</p>')
        body += "<h3>Recorded tool outcomes</h3>" + _table(
            ("Transition", "Questions"), sorted(totals[
                "tool_transitions"].items()))
        body += "<p>Unknown tool completion is not proof of success.</p>"
    else:
        body += "<p>No current comparison measurements available.</p>"
    if runs is not None:
        body += "<h3>Findings requiring attention</h3>"
        findings = [(row, group) for row in ordered
                    for group in _list(row.get("issue_groups"))
                    if group.get("severity") != "info"]
        for row, group in sorted(findings, key=lambda pair: (
                pair[1].get("severity") != "critical",
                pair[0].get("experiment", ""))):
            number = group.get("question_number")
            where = f" · Q{number}" if number is not None else ""
            title = (f'{row.get("experiment")}{where} · '
                     f'{group.get("severity")} · {group.get("code")} '
                     f'({len(group.get("issues", []))} observations)')
            body += _section(title, _table(
                ("Code", "Sequence", "Observation"), [
                    (i.get("code"), i.get("sequence"), i.get("message"))
                    for i in _list(group.get("issues"))]),
                expanded=group.get("severity") == "critical")
        if not findings:
            body += "<p>No critical or review groups recorded.</p>"
        body += _section("Artifact and snapshot status", _table(
            ("Experiment", "Snapshot", "Comparison notebook",
             "Answer notebook"),
            [(r.get("experiment"), r.get("snapshot"),
              _at(r, "notebooks", "comparison", "status"),
              _at(r, "notebooks", "answers", "status")) for r in ordered]))
        for row in ordered:
            info = [i for i in _list(row.get("issues"))
                    if i.get("severity") == "info"]
            if info:
                body += _section(f'{row.get("experiment")} · information',
                                 _table(("Code", "Sequence", "Observation"), [
                                     (i.get("code"), i.get("sequence"),
                                      i.get("message")) for i in info]))
    if reports:
        body += "<h3>Detailed experiment measurements</h3>"
        for name, data in sorted(reports.items()):
            summary = data["summary"]
            table = _table(("Metric", "Mean", "Available", "Total"), [
                (label, _metric_value(_at(summary, key, "mean")),
                 _at(summary, key, "available"), _at(summary, key, "total"))
                for key, label in (*METRICS, *PROVENANCE_METRICS)])
            duration = _dict(summary.get("paired_command_duration_ms"))
            table += (f'<p>Paired command duration: '
                      f'{_e(_seconds(duration.get("original")))} / '
                      f'{_e(_seconds(duration.get("replayed")))}.</p>')
            table += _section("Effective model-call measurements",
                              _model_reproducibility_html(data))
            table += _section("Tool outcome transitions",
                              _tool_outcomes_html(data))
            table += _section("Recorded performance", _performance_html(data))
            body += _section(name + " · " + str(_alignment_label(data)),
                             table)
    if errors:
        body += "<h3>Report discovery errors</h3>" + _table(
            ("Experiment", "Error"), sorted(errors.items()))
    if runs is not None:
        body += _section("Full batch action log", _raw(runs))
    return _wrap(body)


def _answer_html(value):
    """Render saved Markdown as inert text and formatting, not active HTML.

    Parameters
    ----------
    value: object
        Recorded value to inspect or format.

    Returns
    -------
    str
        HTML. Links and images appear as text. Without ``mistune``, the text as
        it is.

    """
    if not isinstance(value, str):
        return "<p>Unavailable.</p>"
    try:
        import mistune
    except ImportError:
        return f'<div class="ks-text">{_e(value)}</div>'

    class SafeRenderer(mistune.HTMLRenderer):
        """Suppress navigable links and externally loaded images."""

        def link(self, text, url, title=None):
            """Keep the formatted label and display the escaped URL.

            Parameters
            ----------
            text: str
                Already rendered link label.
            url: str
                Recorded URL; displayed as text, never fetched.
            title: str | None
                Optional link title.

            Returns
            -------
            str
                Label and address, both as text.

            """
            return f"{text} <code>{escape(url)}</code>"

        def image(self, text, url, title=None):
            """Represent images as inert descriptions without loading.

            Parameters
            ----------
            text: str
                Image description to display as text.
            url: str
                Recorded URL; displayed as text, never fetched.
            title: str | None
                Optional image title.

            Returns
            -------
            str
                Description and address, both as text.

            """
            return f"[Image: {escape(text)} — {escape(url)}]"

    markdown = mistune.create_markdown(renderer=SafeRenderer(escape=True),
                                       plugins=["table", "strikethrough"])
    return markdown(value)


def _diff(left, right):
    """Render a literal line diff of saved answers, not a semantic verdict.

    Parameters
    ----------
    left: str
        Original-side text or rendered content.
    right: str
        Replay-side text or rendered content.

    Returns
    -------
    str
        HTML with the changed lines, or a sentence in place of them.

    """
    if not isinstance(left, str) or not isinstance(right, str):
        return "<p>Both texts are required.</p>"
    if left == right:
        return "<p>Saved answer strings are identical.</p>"
    lines = []
    for line in unified_diff(left.splitlines(keepends=True),
                             right.splitlines(keepends=True),
                             fromfile="Original", tofile="Replay"):
        tone = ("add" if line.startswith("+") else "remove" if
                line.startswith("-") else None)
        text = _e(line.rstrip("\n")) + "\n"
        lines.append(f'<span class="ks-diff-{tone}">{text}</span>'
                     if tone else text)
    if not lines:
        return "<p>Only line-ending or whitespace representation differs.</p>"
    return "<pre>" + "".join(lines) + "</pre>"


def _paired_fields(q):
    """Show user-facing routing, completion, and saved-turn token fields.

    Parameters
    ----------
    q: dict
        Question-pair observations from an aligned operation.

    Returns
    -------
    str
        HTML table with both sides.

    """
    rows = []
    for field, label in (("intent", "Intent"),
                         ("retrieval_mode", "Retrieval mode"),
                         ("tool", "Tool summary"),
                         ("completion", "Completion"),
                         ("finish_reason", "Finish reason")):
        rows.append((label, *(_at(q, field, side) for side in SIDES)))
    for key in ("input_tokens", "output_tokens"):
        rows.append((key, *(_at(q, "usage", side, key) for side in SIDES)))
    rows.append(("Saved turn UUID", q.get("original_turn_uuid"),
                 q.get("replayed_turn_uuid")))
    rows.append(("Trace", q.get("original_trace"), q.get("replayed_trace")))
    return _table(("Observation", "Original", "Replay"), rows)


def _passages(items):
    """Render ranked passage identities without pretending hashes are text.

    Parameters
    ----------
    items: list
        Recorded items in display order.

    Returns
    -------
    str
        HTML table, or a sentence if there is none.

    """
    if items is None:
        return "<p>Unavailable.</p>"
    if not items:
        return "<p>No recorded passages.</p>"
    return _table(("Rank", "Source", "Start", "End",
                   "Section / symbol / cell / page / kind", "Text SHA-256"), [
        (i, x.get("path"), x.get("start_line"), x.get("end_line"),
         " / ".join(f"{k}: {_format(x[k])}" for k in
                    ("section", "symbol", "cell", "page", "kind")
                    if x.get(k) is not None), x.get("text_sha256"))
        for i, x in enumerate(items, 1)])


def _evidence(q):
    """Display evidence, citation overlap, and unresolved citation numbers.

    Parameters
    ----------
    q: dict
        Question-pair observations from an aligned operation.

    Returns
    -------
    str
        HTML with the passages of both sides and their overlap.

    """
    evidence = q.get("evidence")
    if not isinstance(evidence, dict):
        return "<p>Evidence comparison unavailable.</p>"
    citations = _dict(evidence.get("citations"))
    body = "<h4>Retrieved evidence identities</h4>" + _pair(
        *[_passages(evidence.get(side)) for side in SIDES])
    body += "<h4>Cited passage identities</h4>" + _pair(
        *[_passages(citations.get(side)) for side in SIDES])
    body += _table(("Observation", "Original", "Replay"), [
        ("Unresolved citation numbers", citations.get("original_unresolved"),
         citations.get("replayed_unresolved"))])
    body += ('<p class="ks-caption">Citation resolution is syntactic, not '
             'verification of scientific support. Empty evidence unions '
             'have unavailable overlap.</p>')
    body += _table(("Jaccard level", "Evidence", "Resolved citations"), [
        (level.capitalize(), _at(evidence, "overlap", f"{level}_jaccard"),
         _at(citations, "overlap", f"{level}_jaccard"))
        for level in ("structural", "content", "source")
    ])
    body += _section("Evidence and citation overlap details", _raw({
        "evidence": evidence.get("overlap"),
        "citations": citations.get("overlap")}))
    return body


def _rankings(op):
    """Display ranked identities, overlap and per-channel coverage.

    Parameters
    ----------
    op: dict
        One aligned operation from the comparison.

    Returns
    -------
    str
        HTML with one panel for each search.

    """
    body = ""
    for row in _list(op.get("rankings")):
        title = (f'{row.get("event_type")} · '
                 f'occurrence {row.get("occurrence")}')
        panels = []
        for side in SIDES:
            items = row.get(side)
            if items is None:
                panels.append("<p>Unavailable.</p>")
            elif not items:
                panels.append("<p>No ranked entries.</p>")
            else:
                panels.append(_table(("Rank", "Identity"),
                                     enumerate(items, 1)))
        body += _section(title, _pair(*panels) + _section(
            "Overlap and issues", _raw({"overlap": row.get("overlap"),
                                        "issues": row.get("issues")})))
    return body or "<p>No aligned ranking records.</p>"


def _stages(op):
    """Show all stage counts, statuses and recorded durations.

    Parameters
    ----------
    op: dict
        One aligned operation from the comparison.

    Returns
    -------
    str
        HTML table with one row for each kind of event.

    """
    return _table(("Component", "Event", "Original count", "Original time",
                   "Replay count", "Replay time", "Original statuses",
                   "Replay statuses"), [
        (x.get("component"), x.get("event_type"),
         _at(x, "original", "count"),
         _seconds(_at(x, "original", "total_duration_ms")),
         _at(x, "replayed", "count"),
         _seconds(_at(x, "replayed", "total_duration_ms")),
         _at(x, "original", "statuses"), _at(x, "replayed", "statuses"))
        for x in _list(op.get("stages"))])


def _trace_index(root, relative, cache):
    """Index verified events from the requested and shared project traces.

    Parameters
    ----------
    root: pathlib.Path
        Explicit local repository or workspace directory.
    relative: str
        Workspace-relative recorded trace or artifact path.
    cache: dict
        Per-render local recording and trace index cache.

    Returns
    -------
    dict
        Event nodes indexed by sequence and all local decoding issues.
        A render reads each workspace once, across conversation lookups.

    """
    relative = relative if isinstance(relative, str) else None
    key = ("index", str(root), relative)
    if key in cache:
        return cache[key]
    recording_key = ("recording", str(root))
    if recording_key not in cache:
        cache[recording_key] = _local_trace_data(root)
    local = cache[recording_key]
    index = {}
    paths = {relative, "logs/traces/project.json"}
    sequences = {event.sequence for event in local["events"]
                 if event.path in paths}
    # Keep competing allocations even in another conversation: a project
    # sequence must identify one event, not merely one event in this pane.
    for event in local["events"]:
        if event.sequence not in sequences:
            continue
        node = {"event": event.metadata, "details": event.details,
                "exact_content": event.exact_content}
        if (event.path, event.sequence) in local["invalid"]:
            node["invalid"] = True
        index.setdefault(event.sequence, []).append(node)
    result = {"events": index, "errors": local["errors"]}
    cache[key] = result
    return result


def _exact_model_text(row, field, index):
    """Recover only a unique model artifact matching the report digest.

    Parameters
    ----------
    row: dict
        Current record or batch action row.
    field: str
        Recorded field to inspect.
    index: dict
        Trace nodes keyed by project event sequence and local read issues.

    Returns
    -------
    tuple
        Verified text or None, and an explanatory observation.

    """
    key = "input" if field == "prompt" else "output"
    artifact = "02_rendered_prompt" if key == "input" else (
        "02_raw_generated_text")
    sequence = _at(row, key + "_sequence")
    digest = _at(row, field + "_sha256")
    if type(sequence) is not int or not isinstance(digest, str):
        return None, "No exact artifact recorded in the report."
    events = index["events"].get(sequence, [])
    if len(events) != 1:
        return None, "Local trace event missing or ambiguous."
    node = events[0]
    if node.get("invalid"):
        return None, "Local trace event failed decoding or verification."
    if _at(node, "event", "event_type") != "llm.call." + key:
        return None, "Local event type does not match the report."
    value = _at(node, "exact_content", artifact, "value")
    if not isinstance(value, str):
        return None, "Inline exact text unavailable."
    if sha256(value.encode("utf-8")).hexdigest() != digest:
        return None, "Local trace content differs from the report hash."
    return value, "Verified against report SHA-256."


def _model_calls(op, roots, cache, include_text):
    """Display aligned call metadata and optional verified local texts.

    Parameters
    ----------
    op: dict
        One aligned operation from the comparison.
    roots: dict
        Explicit workspace paths keyed by comparison side.
    cache: dict
        Per-render local trace index cache.
    include_text: bool
        Include verified exact local model texts.

    Returns
    -------
    str
        HTML with one panel for each call.

    """
    q = _dict(op.get("question"))
    body = ""
    for row in _list(op.get("model_calls")):
        title = f'{row.get("stage")} · occurrence {row.get("occurrence")}'
        pairs = []
        for field in ("model_id", "resolved_revision", "backend", "device",
                      "thinking", "generation", "chat_template",
                      "input_sequence",
                      "output_sequence", "input_tokens", "output_tokens",
                      "finish_reason", "outcome",
                      "output_token_count_complete", "reply_duration_ms",
                      "generation_duration_ms", "output_available"):
            pairs.append((field, *(_at(row, side, field) for side in SIDES)))
        panel = _table(("Call field", "Original", "Replay"), pairs)
        panel += _section("Prompt and response similarity / hashes", _raw({
            "similarities": row.get("text"),
            "effective_inference": row.get("inference"),
            **{side: {key: _at(row, side, key) for key in
                       ("prompt_sha256", "answer_sha256", "model_source")}
               for side in SIDES}}))
        if include_text:
            for field in ("prompt", "answer"):
                panes = []
                for side in SIDES:
                    index = _trace_index(roots.get(side),
                                         q.get(side + "_trace"), cache)
                    value, note = _exact_model_text(row.get(side), field,
                                                    index)
                    pane = f'<p class="ks-caption">{_e(note)}</p>'
                    if index["errors"]:
                        pane += _section("Local trace decoding issues",
                                         _raw(index["errors"]))
                    pane += (f'<pre>{_e(value)}</pre>'
                             if value is not None else "")
                    panes.append(pane)
                panel += _section("Exact " + field, _pair(*panes))
        body += _section(title, panel)
    return body or "<p>No aligned model-call records.</p>"


def _question_panel(op, ordinal, roots, cache, include_text, expanded):
    """Build one expandable case with answers and diagnostic layers.

    Parameters
    ----------
    op: dict
        One aligned operation from the comparison.
    ordinal: int
        One-based aligned question index.
    roots: dict
        Explicit workspace paths keyed by comparison side.
    cache: dict
        Per-render local trace index cache.
    include_text: bool
        Include verified exact local model texts.
    expanded: bool
        Whether the collapsible panel starts open.

    Returns
    -------
    str
        HTML panel, closed or open.

    """
    q = op["question"]
    a = _dict(q.get("answer"))
    metrics = _question_metrics(op)
    title = (f'Q{ordinal} · {q.get("question")} · '
             f'F1 {_metric_value(metrics[0])} · '
             + ("exact" if a.get("exact_equal") is True else
                "different" if a.get("exact_equal") is False else
                "equality unavailable"))
    body = '<div class="ks-cards">' + "".join(
        _card(label, _metric_value(value)) for (_, label), value in
        zip(METRICS, metrics, strict=True)) + "</div>"
    body += _table(("Sequence", "Original", "Replay"), [
        ("Command start", op.get("original_sequence"),
         op.get("replayed_sequence")),
        ("Duration", *(_seconds(_at(op, "duration", side, "ms"))
                       for side in SIDES)),
        ("Answer characters", a.get("original_characters"),
         a.get("replayed_characters")),
        ("Exact saved answer equality", a.get("exact_equal"), ""),
        ("Normalized visible equality", a.get("normalized_equal"), "")])
    body += "<h3>Complete saved answers</h3>" + _pair(
        *[_answer_html(a.get(side)) for side in SIDES])
    body += _section(
        "Exact saved text (including any recorded reasoning)",
        _pair(*[f'<pre>{_e(a.get(side))}</pre>' for side in SIDES]))
    body += _section("Literal line-by-line difference", _diff(
        a.get("original"), a.get("replayed")))
    body += _section("Routing, tool, token use and saved turn identity",
                     _paired_fields(q), expanded=True)
    if "tool_comparison" in q:
        body += _section("Functional tool result and completion", _raw(
            q["tool_comparison"]), expanded=True)
    if "context" in op:
        body += _section("Mapped history and memory selections", _raw(
            op["context"]))
    body += _section("Evidence and citations", _evidence(q))
    body += _section("Ranked retrieval comparisons", _rankings(op))
    body += _section("Execution stages (nested; not additive)", _stages(op))
    body += _section("Individual model calls", _model_calls(
        op, roots, cache, include_text))
    for key, label in (("observations", "History, routing and retrieval"),
                       ("settings_provenance", "Settings provenance")):
        body += _section(label, _pair(*[_raw(_at(op, key, s)) for s in SIDES]))
    body += _section("Recorded interactions", _pair(*[_raw(
        _at(q, "interactions", s)) for s in SIDES]))
    body += _section("Settings differences and diagnostic issues", _raw({
        "settings_differences": op.get("settings_differences"),
        "operation_issues": op.get("issues"),
        "question_issues": q.get("issues")}))
    return _section(title, body, expanded=expanded)


def question_explorer(data: dict, *, question: int | None = None,
                      differences_only: bool = False,
                      original: str | Path | None = None,
                      replayed: str | Path | None = None,
                      include_model_text: bool = False) -> str:
    """Explore matched saved answers and expandable execution diagnostics.

    Parameters
    ----------
    data: dict
        Native version-1 comparison report.
    question: int | None, optional
        One-based aligned question index; None shows all pairs.
    differences_only: bool, optional
        Include pairs with differing answers, routing, retrieval, tools,
        recorded settings, or reported issues. Not a quality filter.
    original: str | pathlib.Path | None, optional
        Explicit local original path, never a path taken from the report.
        Defaults to None.
    replayed: str | pathlib.Path | None, optional
        Explicit local replay path, never a path taken from the report.
        Defaults to None.
    include_model_text: bool, optional
        Inspect inline local prompt/response artifacts only when their
        sequences, event types and SHA-256 digests match the report.

    Returns
    -------
    str
        Standalone HTML with collapsible cases; no widgets or model calls.

    Raises
    ------
    ValueError
        If there is no question with this number.

    """
    questions = _questions(data)
    if question is not None and (type(question) is not int or
                                 not 1 <= question <= len(questions)):
        raise ValueError(
            "Question must be a one-based matched question index.")
    roots = {"original": original, "replayed": replayed}
    cache = {}
    body = ('<h2>Answer explorer</h2><p class="ks-caption">Expand any '
            'question to compare complete saved answers and diagnostics. '
            'Different answers are not automatically regressions. '
            'These are aligned pairs, not all historical turns.</p>')
    shown = 0
    for i, op in enumerate(questions, 1):
        if question is not None and question != i:
            continue
        q = op["question"]
        changed = (_at(q, "answer", "exact_equal") is not True or
                   any(_at(q, key, "original") != _at(q, key, "replayed")
                       for key in ("intent", "retrieval_mode")) or
                   (_at(q, "tool_comparison", "functional_equal") is False
                    if "tool_comparison" in q else
                    _at(q, "tool", "original") != _at(q, "tool", "replayed"))
                   or any(outcome.get("status") == "incomplete" for outcome
                          in _dict(_at(q, "tool_comparison", "outcomes")
                                   ).values()) or
                   bool(op.get("settings_differences") or op.get("issues")
                        or q.get("issues")) or
                   any(row.get("identity_equal") is False or row.get("issues")
                       for row in _list(op.get("context"))) or
                   any(_at(call, "inference", key) is False for call in
                       _list(op.get("model_calls")) for key in (
                           "model_equal", "settings_equal", "output_equal",
                           "finish_reason_equal")) or
                   any((call.get("original") is None) !=
                       (call.get("replayed") is None) for call in
                       _list(op.get("model_calls"))) or
                   any(_at(q, "evidence", "citations", side + "_unresolved")
                       for side in SIDES) or
                   any(_at(q, field, "original") != _at(q, field, "replayed")
                       for field in ("completion", "finish_reason",
                                     "interactions")) or
                   any(_at(q, "completion", side, "status") in (
                       "partial", "incomplete", "failed", "error") or
                       _at(q, "finish_reason", side) == "length"
                       for side in SIDES) or
                   any(row.get("issues") or (
                       _number(_at(row, "overlap", "jaccard")) is not None
                       and _at(row, "overlap", "jaccard") < 1)
                       for row in _list(op.get("rankings"))) or
                   any(row.get("event_type") != "runtime.output" and
                       _at(row, "original", "count") !=
                       _at(row, "replayed", "count")
                       for row in _list(op.get("stages"))) or
                   any(_number(value) is not None and value < 1
                       for value in _question_metrics(op)[2:]))
        if differences_only and not changed:
            continue
        body += _question_panel(op, i, roots, cache, include_model_text,
                                expanded=question is not None)
        shown += 1
    body += f"<p>Showing {shown} of {len(questions)} matched questions.</p>"
    if question is None:
        for side in SIDES:
            paired = {op["question"].get(side + "_turn_uuid")
                      for op in questions}
            unmatched = [q for q in _list(_at(data, side, "saved_questions"))
                         if q.get("turn_uuid") not in paired]
            if unmatched:
                panel = ""
                for q in unmatched:
                    trust = ("validated" if q.get("validated") else
                             "unverified recording")
                    title = (f'{q.get("sequence")} · {q.get("question")}'
                             f" · {trust}")
                    panel += _section(
                        title,
                        _answer_html(q.get("answer")) + _raw({
                            "intent": q.get("intent"),
                            "tool_outcome": q.get("tool_outcome"),
                            "completion": q.get("completion"),
                            "finish_reason": q.get("finish_reason"),
                            "validated": q.get("validated")}), expanded=True)
                body += _section(f"{side.title()} — independently saved "
                                 "questions (not paired)", panel,
                                 expanded=True)
    if not questions:
        body += _diagnostics(data)
    return _wrap(body)


def operation_explorer(data: dict) -> str:
    """Render all aligned operation records, including non-question commands.

    Parameters
    ----------
    data: dict
        Native version-1 comparison snapshot.

    Returns
    -------
    str
        Collapsible operations with durations, settings, manifests, stage
        diagnostics and observations. Question answers are reviewed in the
        separate answer explorer.

    """
    body = "<h2>Operation explorer</h2>"
    for op in data["operations"]:
        label = (f'{op.get("kind")} · '
                 f'original #{op.get("original_sequence")} '
                 f'→ replay #{op.get("replayed_sequence")}')
        fields = {key: value for key, value in op.items()
                  if key not in ("question", "stages")}
        body += _section(label, _stages(op) + _section(
            "Complete operation metadata", _raw(fields)))
    if not data["operations"]:
        body += "<p>No aligned operations.</p>"
    return _wrap(body)


def _md(value):
    """Escape data used in Markdown cells, including raw HTML and pipes.

    Parameters
    ----------
    value: object
        Recorded value to inspect or format.

    Returns
    -------
    str
        Text for one cell of a Markdown table.

    """
    value = _format(value).replace("\n", " ").replace("\r", " ")
    value = escape(value, quote=False).replace("\\", "\\\\")
    for char in "|`*_[]!~":
        value = value.replace(char, "\\" + char)
    return value


def _md_table(headers, rows):
    """Build a Markdown table with escaped report values.

    Parameters
    ----------
    headers: sequence[str]
        Column headings in display order.
    rows: iterable
        Rows of values, one sequence per table row.

    Returns
    -------
    list[str]
        Markdown table lines.

    """
    lines = (headers, ["---"] * len(headers), *rows)
    return [*("| " + " | ".join(map(_md, line)) + " |" for line in lines), ""]


def _md_bar(value, maximum=1, width=12):
    """Produce a portable text bar with a labeled scale or missing value.

    Parameters
    ----------
    value: object
        Recorded value to inspect or format.
    maximum: float
        Positive reference scale for the bar.
    width: int
        Number of characters in the portable bar.

    Returns
    -------
    str
        Bar of ``width`` characters, ``n/a`` without a value, or the number if
        no bar can show it.

    """
    value = _number(value)
    if value is None or maximum <= 0 or value < 0:
        return "n/a" if value is None else _format(value)
    filled = round(min(value / maximum, 1) * width)
    if value > 0:
        filled = max(1, filled)
    return "█" * filled + "░" * (width - filled)


def analysis_markdown(data: dict, name: str = "Workspace") -> str:
    """Create a portable visual summary of a saved comparison snapshot.

    Parameters
    ----------
    data: dict
        Native version-1 comparison snapshot.
    name: str, optional
        Experiment stem used in the heading.

    Returns
    -------
    str
        Markdown with portable text bars, coverage, per-question routing,
        paired durations and diagnostic summaries. The native reports
        remain the authoritative detailed exports.

    """
    summary, align = data["summary"], data["alignment"]
    questions = _questions(data)
    lines = [f"# {_md(name)} — visual analysis", "",
             "Saved comparison snapshot; not a correctness verdict.", "",
             f'**Alignment:** {_md(align.get("status"))}  ',
             f'**Matched operations:** {_md(align.get("matched_operations"))}'
             f' · **Questions:** {_md(summary.get("questions"))}  ',
             f'**Exact answers:** {_md(summary.get("exact_answers"))}', ""]
    if align.get("reason") is not None:
        lines.extend([_md(align["reason"]), ""])
    if data.get("inspection", data.get("batch_inspection")):
        note = data.get("inspection", data.get("batch_inspection"))
        lines += [_md(note["message"]), ""]
    receipt = data.get("reference_publication", {})
    if receipt:
        lines += ["**Reference publication:** " +
                  _md(receipt.get("status")), ""]
        if receipt.get("message"):
            lines += [_md(receipt["message"]), ""]
        lines += [f"- {_md(hint)}" for hint in receipt.get("coverage", [])]
        lines += [""]
    lines += ["## Validity and coverage", ""] + _md_table(
        ("Workspace", "Valid", "Events", "Commands", "Issues"), [
            (side.title(), data[side].get("valid"),
             data[side].get("event_count"),
             len(_list(data[side].get("operations"))),
             len(_list(data[side].get("validation_issues"))))
            for side in SIDES])
    lines += ["## Agreement", ""] + _md_table(
        ("Metric", "Mean", "Coverage", "0–1 scale"), [
            (label, _metric_value(_at(summary, key, "mean")),
             f'{_format(_at(summary, key, "available"))}/'
             f'{_format(_at(summary, key, "total"))}',
             _md_bar(_at(summary, key, "mean")))
            for key, label in (*METRICS, *PROVENANCE_METRICS)])
    lines += ["Missing values are not zeros. Negative cosine values are "
              "shown numerically without a nonnegative bar.", "",
              "## Questions", ""]
    if not questions:
        lines += ["No aligned committed question pairs.", ""]
    else:
        lines += _md_table(("Question", "Exact", "Token F1", "Overlap bar",
                            "Cosine", "Evidence", "Citation",
                            "Intent O / R"), [
            (f'Q{i} · {op["question"].get("question")}',
             _at(op, "question", "answer", "exact_equal"),
             _metric_value(_question_metrics(op)[0]),
             _md_bar(_question_metrics(op)[0]),
             *(_metric_value(x) for x in _question_metrics(op)[1:]),
             " / ".join(_format(_at(op, "question", "intent", side))
                        for side in SIDES))
            for i, op in enumerate(questions, 1)])
    lines += ["## Recorded behavior agreement", ""] + _md_table(
        ("Observation", "Equal", "Available", "Question pairs"),
        _agreement(data))
    lines += ["Equal null tool summaries mean equal recorded absences, "
              "not proof that no tool ran.", ""]
    model = _at(data, "summary", "model_reproducibility")
    if isinstance(model, dict):
        lines += ["## Effective model-call reproducibility", ""] + _md_table(
            ("Observation", "Equal", "Available", "Paired calls"), [
                (key, value.get("equal"), value.get("available"),
                 value.get("total")) for key, value in
                _dict(model.get("agreement")).items()])
        lines += _md_table(("Conditional category", "Equal outputs",
                            "Available outputs", "Identical inputs"), [
            (key, value.get("equal_outputs"), value.get("available_outputs"),
             value.get("identical_inputs")) for key, value in
            _dict(model.get("conditional")).items()])
        lines += ["Conditional equality uses exact recorded inputs, not "
                  "metadata-normalized prompts.", ""]
    lines += ["## Recorded tool outcomes", ""] + _md_table(
        ("Question", "Original", "Replay", "Transition"), [
            (f"Q{i}", *(_at(op, "question", "tool_comparison", "outcomes",
                             side, "status") for side in SIDES),
             _at(op, "question", "tool_comparison", "transition"))
            for i, op in enumerate(questions, 1) if _at(
                op, "question", "tool_comparison", "transition") not in (
                    None, "not_applicable")])
    lines += ["Unknown tool completion is not proof of success.", ""]
    performance = data.get("performance")
    if isinstance(performance, dict):
        names = dict.fromkeys(name for side in SIDES for name in
                              _dict(_at(performance, side, "spans")))
        lines += ["## Recorded performance categories", ""] + _md_table(
            ("Category", "Original", "Coverage", "Replay", "Coverage"), [
                (name, *[value for side in SIDES for value in (
                    _seconds(_at(performance, side, "spans", name,
                                 "duration_ms")),
                    _coverage_text(_at(performance, side, "spans", name,
                                       "available"), _at(performance, side,
                                                         "spans", name,
                                                         "total")))])
                for name in names])
        lines += _md_table(("Rate", "Original tokens/s", "Coverage",
                            "Replay tokens/s", "Coverage"), [
            (name, *[value for side in SIDES for value in (
                _at(performance, side, "throughput", name,
                    "tokens_per_second"),
                _coverage_text(_at(performance, side, "throughput", name,
                                   "available"), _at(performance, side,
                                                     "throughput", name,
                                                     "total")))])
            for name in ("generation", "reply")])
        lines += ["Categories overlap and are not additive. Rates are not "
                  "necessarily decoding-only throughput.", ""]
    lines += ["## Performance", "",
              "All operation bars share the same duration scale (rounded; "
              "positive values get at least one block). Nested "
              "stage times must not be added to these totals.", ""]
    maximum = max([_number(_at(op, "duration", side, "ms")) or 0
                   for op in data["operations"] for side in SIDES] + [1])
    lines += _md_table(("Operation", "Original", "Replay", "Original bar",
                        "Replay bar"), [
        (f'{op.get("original_sequence")} · {op.get("kind")}',
         *(_seconds(_at(op, "duration", side, "ms")) for side in SIDES),
         *(_md_bar(_at(op, "duration", side, "ms"), maximum)
           for side in SIDES)) for op in data["operations"]])
    duration = _dict(summary.get("paired_command_duration_ms"))
    lines += [f'**Paired measured total:** '
              f'{_seconds(duration.get("original"))} / '
              f'{_seconds(duration.get("replayed"))} · '
              f'{_format(duration.get("available"))}/'
              f'{_format(duration.get("total"))} operations.', ""]
    lines += _md_table(("Token boundary", "Original", "Replay"), [
        (f"{key}.{field}", *(_at(data, side, key, field, "recorded_total")
                             for side in SIDES)) for key in
        ("usage", "traced_chat_usage") for field in
        ("input_tokens", "output_tokens")])
    lines += ["Saved-turn and traced-call tokens overlap; do not sum them. "
              "See the native report for token coverage.", "",
              "## Configuration and final state", ""]
    diffs = [(op.get("original_sequence"), difference)
             for op in data["operations"] for difference in
             _list(op.get("settings_differences"))]
    lines += [f"Recorded settings differences: **{len(diffs)}** "
              "across matched operations.", ""]
    if diffs:
        lines += _md_table(("Sequence", "Difference"), diffs)
    lines += _md_table(("Directory", "Added", "Removed", "Changed",
                        "Unchanged"), [
        (directory, *(len(_at(entry, "changes", key)) if isinstance(
            _at(entry, "changes", key), list) else None for key in
            ("added", "removed", "changed", "unchanged")))
        for directory, entry in data["files"].items()])
    lines += _md_table(("Final state", "Equal", "Available", "Mapped"),
                       _mapped_state(data))
    events = event_inventory(data)
    lines += ["## Event inventory", ""]
    lines += _md_table(("Side", "Reported events", "Counted events"), [
        (side, events["expected"][side],
         sum(events["counts"][side].values())) for side in SIDES])
    if not events["complete"]:
        lines += ["Complete inventory unavailable; partial counts are not "
                  "interpreted as differences. Regenerate the comparison "
                  "report.", ""]
    elif events["differences"]:
        lines += _md_table(("Event type", "Original", "Replay", "Delta"), [
            (r["event_type"], r["original"], r["replayed"], r["delta"])
            for r in events["differences"]])
    else:
        lines += ["Every recorded event-type count agrees.", ""]
    lines += ["## Diagnostics", ""]
    for side in SIDES:
        lines += [f"### {side.title()}", ""]
        for key in ("validation_issues", "validation_warnings"):
            for issue in _list(data[side].get(key)):
                lines.append(f'- {_md(key)} · {_md(issue.get("code"))} · '
                             f'{_md(issue.get("sequence"))}: '
                             f'{_md(issue.get("message"))}')
        lines.append("")
    for issue in data["report_issues"]:
        lines.append(f'- Report: {_md(issue)}')
    lines += ["", "## Detailed inspection", "",
              f"Open `{_md(name)}_answers.ipynb` in `workspaces/` "
              "to compare full answers, "
              "evidence identities, citations, model calls and stages.", "",
              "The native `_comparison.json` and `_comparison.md` files "
              "contain the complete underlying comparison measurements. "
              "All reports may contain private information.", ""]
    return "\n".join(lines)


def save_analysis(report_path: str | Path, *, overwrite: bool = False
                  ) -> Path:
    """Write a visual Markdown companion to an existing native JSON report.

    Parameters
    ----------
    report_path: str | pathlib.Path
        Saved native ``*_comparison.json`` report, not an in-memory result.
    overwrite: bool, optional
        Replace an existing regular companion only when explicitly enabled.
        The native Markdown and JSON files are never modified.

    Returns
    -------
    pathlib.Path
        Path of the ``*_analysis.md`` companion.

    Raises
    ------
    ValueError
        If this is no comparison report, if the folder is a link, or if the
        destination is no regular file.
    FileExistsError
        If the file exists and ``overwrite`` is False.

    """
    report_path = Path(report_path)
    if not report_path.name.endswith(SUFFIX):
        raise ValueError("Expected a *_comparison.json report.")
    if is_linked(report_path.parent):
        raise ValueError("Linked report directory rejected.")
    data = load_report(report_path)
    stem = report_path.name.removesuffix(SUFFIX)
    path = report_path.with_name(stem + "_analysis.md")
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError(f"Nonregular analysis destination: {path}")
    text = analysis_markdown(data, stem)
    if not overwrite:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(text)
    else:
        temp_path = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8",
                                    dir=path.parent, delete=False) as stream:
                temp_path = Path(stream.name)
                stream.write(text)
            temp_path.replace(path)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
    return path
