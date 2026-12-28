"""Format diagnostic JSON without expanding every token onto its own line.

The standard JSON encoder remains responsible for every value, escape and
validation rule. A formatting pass groups long integer arrays into rows of
sixteen values while retaining the ordinary two-space layout elsewhere.
Only whitespace differs, so readers and the digests of events are not affected.

Formatting takes most of the time of a write. A value that does not change any
more can therefore be formatted once, as a ``JSONText``, and stand in any
number of later payloads.

Key Features
------------
- Preserve standard JSON serialization, including scalar types and ordering.
- Share one readable format between project and conversation trace writers.
- Use the text of unchanged values again, without any difference in the result.

Module Structure
----------------
- ``JSONText`` is the text of a value for a certain depth of a payload.
- ``trace_json_dumps`` serializes and formats a complete diagnostic payload.

Examples
--------
>>> import json
>>> from kilin._trace_json import JSONText, trace_json_dumps
>>> payload = {"token_ids": list(range(32))}
>>> json.loads(trace_json_dumps(payload)) == payload
True
>>> text = JSONText(payload["token_ids"], depth=1)
>>> trace_json_dumps({"token_ids": text}) == trace_json_dumps(payload)
True

"""

from __future__ import annotations

from itertools import chain, zip_longest
import json
import re
from typing import Final
from uuid import uuid4

__all__ = ["JSONText", "trace_json_dumps"]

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


class JSONText:
    """The formatted text of a value that does not change any more.

    Parameters
    ----------
    value: object
        JSON-ready mapping or array. It is formatted now, and not kept.
    depth: int
        How many mappings and arrays of the payload the value stands in.

    Attributes
    ----------
    text: str
        The text of the value as it stands in the payload.

    """

    __slots__ = ("text",)

    def __init__(self, value: object, depth: int) -> None:
        """Format a value for its place in a payload.

        Parameters
        ----------
        value: object
            JSON-ready mapping or array.
        depth: int
            How many mappings and arrays of the payload the value stands in.

        Raises
        ------
        TypeError
            If the value cannot be serialized.
        ValueError
            If the value has a circular reference.

        """

        # A newline is never part of a string: the encoder escapes it.
        self.text = trace_json_dumps(value).replace("\n", "\n" + "  " * depth)

    def __deepcopy__(self, memo: dict[int, object]) -> JSONText:
        """Return the same text, because it never changes.

        Parameters
        ----------
        memo: dict[int, object]
            Copies made so far; not needed.

        Returns
        -------
        JSONText
            This text.

        """

        return self


def trace_json_dumps(payload: object) -> str:
    """Serialize a trace with compact rows for arrays of at least 16 integers.

    Parameters
    ----------
    payload: object
        JSON-ready diagnostic payload accepted by ``json.dumps``. A
        ``JSONText`` can stand for any mapping or array in it, at the depth
        for which it was made.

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

    texts: list[str] = []
    mark = uuid4().hex

    def hold_place(value: object) -> str:
        """Mark where a finished text belongs.

        Parameters
        ----------
        value: object
            Value that the standard encoder does not know.

        Returns
        -------
        str
            Mark that no other string of the payload can have.

        Raises
        ------
        TypeError
            If the value is not a ``JSONText``.

        """

        if not isinstance(value, JSONText):
            return json.JSONEncoder().default(value)
        texts.append(value.text)
        return mark

    encoded = json.dumps(
        payload, indent=2, ensure_ascii=False, default=hold_place
    )
    # Literal ASCII newlines cannot occur inside JSON strings: the standard
    # encoder escapes them. Requiring those newlines keeps this whitespace
    # pass outside strings without interpreting user text or JSON escapes.
    encoded = _INTEGER_ARRAY.sub(_compact_integer_array, encoded)
    return "".join(chain.from_iterable(
        zip_longest(encoded.split(f'"{mark}"'), texts, fillvalue="")
    ))
