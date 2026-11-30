"""Compute deterministic statistics from one named workspace CSV output.

The tool accepts only a direct basename in the current workspace's outputs
folder. It does not retrieve sources, invoke models, access the network, or
write files. The file hash records which bytes were analyzed; workspace
outputs are not indexed source evidence.

"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re

from kilin.tools import (
    Tool, ToolContext, ToolRequest, ToolResult, check_int, reject_unknown,
)

from ._statistics import MAX_BYTES, MAX_ROWS, compute_csv

__all__ = ["PLUGIN", "CsvSettings", "parse_settings", "run"]

_DEFAULT_MAX_ROWS = 1000
_REQUEST = re.compile(
    r"summarize csv ([A-Za-z0-9][A-Za-z0-9_-]{0,63}\.csv)",
    re.IGNORECASE | re.ASCII,
)


@dataclass(frozen=True, slots=True)
class CsvSettings:
    """Limit the number of measurements processed by one request.

    Attributes
    ----------
    max_rows: int
        Maximum number of data rows, from one to MAX_ROWS. Defaults to
        1000. Exceeding the bound rejects the file rather than truncating it.

    """

    max_rows: int = _DEFAULT_MAX_ROWS


def parse_settings(data: dict, where: str) -> CsvSettings:
    """Validate intent or workspace settings.

    Parameters
    ----------
    data: dict
        Raw tool settings, excluding the registered name.
    where: str
        Diagnostic location of the configuration.

    Returns
    -------
    CsvSettings
        Validated settings.

    Raises
    ------
    ValueError
        If any setting is unknown or outside the documented bounds.

    """
    reject_unknown(where, data, ("max_rows",))
    return CsvSettings(
        max_rows=check_int(
            where, data, "max_rows", _DEFAULT_MAX_ROWS, 1, MAX_ROWS
        )
    )


def _read_output(project_root: Path, name: str) -> bytes:
    """Read a bounded regular CSV directly inside workspace outputs.

    Parameters
    ----------
    project_root: pathlib.Path
        Root of the current KíLín workspace.
    name: str
        Direct CSV basename already checked against the request pattern.

    Returns
    -------
    bytes
        Complete file content, not a truncated sample.

    Raises
    ------
    ValueError
        If the location is unsafe, the file is unavailable or too large.
    OSError
        If the file cannot be opened or read.

    Notes
    -----
    These checks provide best-effort containment, not race-free isolation.

    """
    folder = project_root / "outputs"
    path = folder / name
    # Reject redirected output directories and files before reading them.
    if (
        folder.is_symlink() or folder.is_junction()
        or path.is_symlink() or path.is_junction() or not path.is_file()
        or folder.resolve().parent != project_root.resolve()
        or path.resolve().parent != folder.resolve()
    ):
        raise ValueError("That CSV output is unavailable.")
    with path.open("rb") as stream:
        data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("CSV exceeds the 1 MiB limit.")
    return data


def run(
    settings: CsvSettings, request: ToolRequest, context: ToolContext,
) -> ToolResult:
    """Summarize the explicitly named CSV without changing any files.

    Parameters
    ----------
    settings: CsvSettings
        Validated row bound.
    request: ToolRequest
        A question of the form ``summarize csv measurements.csv``.
    context: ToolContext
        Workspace root and progress-reporting service.

    Returns
    -------
    ToolResult
        Markdown statistics and a JSON-compatible summary including the
        basename and file hash, or an incomplete diagnostic. No citations
        are created for the non-source workspace output.

    """
    match = _REQUEST.fullmatch(request.question.strip())
    if match is None:
        return ToolResult(
            "Use: summarize csv measurements.csv (a direct CSV basename).",
            (), {"status": "incomplete"},
        )
    name = match.group(1)
    try:
        data = _read_output(context.project_root, name)
        result = compute_csv(data, settings.max_rows)
    except OSError:
        return ToolResult("Could not read the CSV output.", (),
                          {"status": "incomplete"})
    except ValueError as error:
        return ToolResult(str(error), (), {"status": "incomplete"})

    deviation = result["sample_std"]
    std_text = (
        "undefined (one value)" if deviation is None else f"{deviation:.6g}"
    )
    answer = (
        f"Statistics for `{name}`\n\n"
        f"- Count: {result['count']}\n"
        f"- Mean: {result['mean']:.6g}\n"
        f"- Minimum: {result['minimum']:.6g}\n"
        f"- Maximum: {result['maximum']:.6g}\n"
        f"- Sample standard deviation: {std_text}"
    )
    context.done(f"Analyzed {result['count']} measurements")
    summary = {"filename": name, "sha256": sha256(data).hexdigest(), **result}
    return ToolResult(answer, (), summary)


PLUGIN = Tool(
    name="tutorial_csv_stats",
    summary="Compute descriptive statistics of a numerical CSV output.",
    version="0.1.0",
    api_version=1,
    parse_settings=parse_settings,
    run=run,
)
