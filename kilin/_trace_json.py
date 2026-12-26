"""Format diagnostic JSON without expanding every token onto its own line.

The standard JSON encoder remains responsible for every value, escape and
validation rule. A formatting pass groups long integer arrays into rows of
sixteen values while retaining the ordinary two-space layout elsewhere.
Only whitespace differs, so readers and the digests of events are not affected.

Key Features
------------
- Preserve standard JSON serialization, including scalar types and ordering.
- Share one readable format between project and conversation trace writers.

Module Structure
----------------
- ``trace_json_dumps`` serializes and formats a complete diagnostic payload.

Examples
--------
>>> import json
>>> from kilin._trace_json import trace_json_dumps
>>> payload = {"token_ids": list(range(32))}
>>> json.loads(trace_json_dumps(payload)) == payload
True

"""

import json
import re
from typing import Final

__all__ = ["trace_json_dumps"]

_INTEGERS_PER_LINE: Final[int] = 16
_INTEGER_ARRAY: Final[re.Pattern[str]] = re.compile(
    r"\[\n(?P<indent> +)"
    r"(?P<integers>-?[0-9]+(?:,\n +-?[0-9]+){15,})\n *\]"
)


def _compact_integer_array(match: re.Match[str]) -> str:
    """Replace only the inter-value whitespace of one encoded integer array.

    Parameters
    ----------
    match: re.Match[str]
        An array produced by the two-space standard JSON encoder.

    Returns
    -------
    str
        The same bracketed integer lexemes and commas, in rows of sixteen.

    """

    indentation = match["indent"]
    values = match["integers"].split()
    rows = [
        " ".join(values[start:start + _INTEGERS_PER_LINE])
        for start in range(0, len(values), _INTEGERS_PER_LINE)
    ]
    return ("[\n" + indentation
            + ("\n" + indentation).join(rows)
            + "\n" + indentation[:-2] + "]")


def trace_json_dumps(payload: object) -> str:
    """Serialize a trace with compact rows for arrays of at least 16 integers.

    Parameters
    ----------
    payload: object
        JSON-ready diagnostic payload accepted by ``json.dumps``.

    Returns
    -------
    str
        Two-space JSON with unescaped Unicode and no trailing newline.
        Integer arrays use sixteen values per line. All other formatting
        and the standard encoder's validation behavior are preserved.

    Raises
    ------
    TypeError
        If the standard encoder cannot serialize a payload value or key.
    ValueError
        If the standard encoder detects a circular reference or an integer
        exceeds Python's configured conversion limit.

    """

    encoded = json.dumps(payload, indent=2, ensure_ascii=False)
    # Literal ASCII newlines cannot occur inside JSON strings: the standard
    # encoder escapes them. Requiring those newlines keeps this whitespace
    # pass outside strings without interpreting user text or JSON escapes.
    return _INTEGER_ARRAY.sub(_compact_integer_array, encoded)
