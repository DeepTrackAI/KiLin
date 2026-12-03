"""Validate and summarize a small, single-column numerical CSV.

The computation is independent of KíLín and of the filesystem. Keeping it
separate from the tool adapter makes the numerical contract testable without
model services or plugin activation.

"""

from __future__ import annotations

import csv
import io
import math
import re
import statistics

__all__ = ["MAX_BYTES", "MAX_ROWS", "compute_csv"]

MAX_BYTES = 1024 * 1024
MAX_ROWS = 10000
_MAX_MAGNITUDE = 1e100
_NUMBER = re.compile(
    r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
)


def compute_csv(data: bytes, max_rows: int) -> dict[str, int | float | None]:
    """Return descriptive statistics for a bounded UTF-8 CSV.

    Parameters
    ----------
    data: bytes
        UTF-8 CSV with exactly one column named ``value``.
    max_rows: int
        Maximum number of numerical rows, between one and MAX_ROWS.

    Returns
    -------
    dict[str, int | float | None]
        Count, arithmetic mean, minimum, maximum, and sample standard
        deviation (None for a singleton). All numbers are finite.

    Raises
    ------
    ValueError
        If the input exceeds a bound, contains invalid text or CSV, has
        an incorrect header, or contains an invalid or missing value.

    """
    if type(max_rows) is not int or not 1 <= max_rows <= MAX_ROWS:
        raise ValueError("Invalid row limit.")
    if len(data) > MAX_BYTES:
        raise ValueError("CSV exceeds the 1 MiB limit.")

    values: list[float] = []
    try:
        reader = csv.reader(io.StringIO(data.decode("utf-8"), newline=""),
                            strict=True)
        if next(reader, None) != ["value"]:
            raise ValueError("CSV must have exactly one column named value.")
        for row in reader:
            if len(values) >= max_rows:
                raise ValueError("CSV exceeds the configured row limit.")
            if len(row) != 1 or not _NUMBER.fullmatch(row[0].strip()):
                raise ValueError("Each row must contain one decimal number.")
            value = float(row[0])
            # Bound magnitudes so intermediate arithmetic remains finite.
            if not math.isfinite(value) or abs(value) > _MAX_MAGNITUDE:
                raise ValueError(
                    "Values must be finite with |value| <= 1e100."
                )
            values.append(value)
    except (UnicodeError, csv.Error) as error:
        raise ValueError("CSV is not valid UTF-8 or CSV text.") from error
    if not values:
        raise ValueError("CSV contains no measurements.")

    return {
        "count": len(values),
        "mean": statistics.fmean(values),
        "minimum": min(values),
        "maximum": max(values),
        "sample_std": statistics.stdev(values) if len(values) > 1 else None,
    }
