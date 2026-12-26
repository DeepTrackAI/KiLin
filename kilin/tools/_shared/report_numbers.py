"""Find numbers in a report that its source document does not contain.

A model that has to fill a section can invent results: a study plan has
none, but its template asks for findings. Sentences cannot be checked
without a model. Numbers can: a measured value that is nowhere in the
document was not measured there.

Key Features
------------

- **Compared by value**

    A number is known if the document has it, also written as a word, with
    another separator, rounded, as a share or a percentage, or in a unit
    that is 1,000 times larger or smaller.

- **Few false alarms**

    Whole numbers up to ten count parts of the text itself ("three
    solutions") and are left alone, unless they are percentages. So are
    passage citations, list numbers and digits inside a name.

Module Structure
----------------

- ``DocumentNumbers``

    The numbers of a document, collected once for all sections.

- ``DocumentNumbers.missing``

    The numbers of a text that the document does not contain.

Notes
-----
A value that a model calculated correctly, such as a difference of two
results, is not in the document either. So these numbers are something to
look at, not proof of an error. An invented statement without a number is
not found.

Examples
--------
>>> from kilin.tools._shared.report_numbers import DocumentNumbers
>>> plan = DocumentNumbers(["Twelve samples of 200 nm; about 45.2 %."])
>>> plan.missing("In 12 samples, 0.2 mm wide, 45 % moved 1.7 m [3].")
('1.7',)

"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
import re
from typing import Final

__all__ = ["DocumentNumbers"]

# "37" in "37 ms", "37ms" and "37-ms", but not in "H37".
_NUMBER: Final[re.Pattern[str]] = re.compile(r"(?<![\w.,])\d+(?:[.,]\d+)*")
# "34 003" with an ordinary, a non-breaking or a thin space.
_SPACED: Final[re.Pattern[str]] = re.compile(
    r"(?<![\w.,])\d{1,3}(?:[ \u00a0\u2009\u202f]\d{3})+(?![\d.,]?\d)"
)
_PERCENT: Final[re.Pattern[str]] = re.compile(r"\s*(?:%|per ?cent\b)", re.I)
# Numbers that say where something stands, and exponents: the text of a PDF
# often has 1021 for ten to the power of 21.
_NOT_COMPARED: Final[re.Pattern[str]] = re.compile(
    r"\[\s*\d+(?:\s*[,;\u2013\u2014-]\s*\d+)*\s*\]"
    r"|\^\{?\s*[+\u2212-]?\s*\d+\}?|<sup>[^<]*</sup>"
    r"|\b(?:passages?|citations?|notes?|parts?)\s+\d+"
    r"(?:\s*(?:,|and|to|[\u2013-])\s*\d+)*"
    r"|^[ \t]*(?:[-*\u2022][ \t]+)?\d+[.)](?=[ \t])",
    re.I | re.M,
)
_RAISED: Final[re.Pattern[str]] = re.compile(
    "[\u207a\u207b]?[\u2070\u00b9\u00b2\u00b3\u2074-\u2079]+"
)
_LOWERED: Final[re.Pattern[str]] = re.compile("[\u2080-\u2089]+")
_PLAIN: Final[dict[int, str]] = str.maketrans(
    "\u207a\u207b\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079"
    "\u2080\u2081\u2082\u2083\u2084\u2085\u2086\u2087\u2088\u2089",
    "+-01234567890123456789",
)
_UNITS: Final[dict[str, int]] = {
    word: value for value, word in enumerate((
        "zero one two three four five six seven eight nine ten eleven "
        "twelve thirteen fourteen fifteen sixteen seventeen eighteen "
        "nineteen"
    ).split())
}
_TENS: Final[dict[str, int]] = {
    word: value for value, word in zip(range(20, 100, 10), (
        "twenty thirty forty fifty sixty seventy eighty ninety"
    ).split())
}
_WORD: Final[re.Pattern[str]] = re.compile(
    rf"\b(?:(?P<tens>{'|'.join(_TENS)})(?:[- ](?P<ones>"
    rf"{'|'.join(list(_UNITS)[1:10])}))?|(?P<unit>{'|'.join(_UNITS)}))\b",
    re.I,
)
# Whole numbers up to this one often count parts of the text itself.
_COUNTED: Final[int] = 10
# Units such as nm, \u00b5m and mm differ by these factors.
_FACTORS: Final[tuple[float, ...]] = tuple(
    1000.0 ** power for power in (0, 1, -1, 2, -2, 3, -3)
)


@dataclass(frozen=True, slots=True)
class _Number:
    """One reading of a written number.

    Attributes
    ----------
    value: float
        Its value.
    tolerance: float
        How far the unrounded value can be from it: half of the last
        digit, or nothing for a number with a single significant digit.

    """

    value: float
    tolerance: float


def _plain(text: str) -> str:
    """Write raised, lowered and centred signs as ordinary ones.

    Parameters
    ----------
    text: str
        Text of a document or a report.

    Returns
    -------
    str
        ``10^-9`` for a raised exponent, ``CO_2`` for a lowered number, and
        ``0.75`` for a number with a centred point.

    """

    text = re.sub("(?<=\\d)\u00b7(?=\\d)", ".", text)
    text = _RAISED.sub(lambda m: "^" + m[0].translate(_PLAIN), text)
    return _LOWERED.sub(lambda m: "_" + m[0].translate(_PLAIN), text)


def _readings(written: str) -> Iterator[_Number]:
    """Give the values that a written number can have.

    Parameters
    ----------
    written: str
        Digits with full stops and commas between them.

    Yields
    ------
    _Number
        ``1,024`` can be 1024 or, with a decimal comma, 1.024. A version
        such as ``0.1.0`` has no value.

    """

    for thousands, point in ((",", "."), (".", ",")):
        number = written.replace(thousands, "").replace(point, ".")
        if number.count(".") > 1 or (
            thousands == "." and "," not in written
            and written.count(".") < 2
        ):
            continue
        whole, _, decimals = number.partition(".")
        digits = (whole + decimals).lstrip("0")
        place = -len(decimals)
        if not decimals:
            place = len(whole) - len(whole.rstrip("0"))
            digits = digits.rstrip("0")
        yield _Number(
            float(number), 0.5 * 10.0 ** place if len(digits) > 1 else 0.0
        )


def _written(text: str) -> Iterator[tuple[str, bool]]:
    """Find the numbers of a text.

    Parameters
    ----------
    text: str
        Text with ordinary signs, from ``_plain``.

    Yields
    ------
    tuple[str, bool]
        A number as it is written, and whether a percent sign follows.

    """

    for match in _NUMBER.finditer(text):
        yield match[0], bool(_PERCENT.match(text, match.end()))


@dataclass(slots=True)
class DocumentNumbers:
    """The numbers of a source document.

    Attributes
    ----------
    texts: dataclasses.InitVar[Iterable[str]]
        The document's passages, and other text that a report may take
        numbers from, such as its file name.

    """

    texts: Iterable[str]
    _written: set[str] = field(init=False, default_factory=set)
    _values: list[float] = field(init=False, default_factory=list)

    def __post_init__(self) -> None:
        """Collect the numbers once.

        """

        values: set[float] = set()
        for source in self.texts:
            text = _plain(source)
            found = [number for number, _ in _written(text)]
            # A line of a PDF can end inside a number.
            joined = re.sub(r"(?<=\d)\s*([.,])\s*(?=\d)", r"\1", text)
            found += [number for number, _ in _written(joined)]
            found += [re.sub(r"\s", "", m[0]) for m in _SPACED.finditer(text)]
            self._written.update(found)
            values.update(r.value for n in found for r in _readings(n))
            for match in _WORD.finditer(text):
                values.add(float(
                    _UNITS[match["unit"].lower()] if match["unit"]
                    else _TENS[match["tens"].lower()]
                    + _UNITS.get((match["ones"] or "").lower(), 0)
                ))
        self.texts = ()
        self._values = sorted(values)

    def missing(self, text: str) -> tuple[str, ...]:
        """Return the numbers of a text that the document does not have.

        Parameters
        ----------
        text: str
            A section or a headline of a report.

        Returns
        -------
        tuple[str, ...]
            Each of them once, as written, in the order of the text.

        """

        text = _NOT_COMPARED.sub(" ", _plain(text))
        text = _SPACED.sub(
            lambda m: (
                joined if self._knows(joined := re.sub(r"\s", "", m[0]), False)
                else m[0]
            ), text,
        )
        return tuple(dict.fromkeys(
            number for number, percent in _written(text)
            if not self._knows(number, percent)
        ))

    def _knows(self, written: str, percent: bool) -> bool:
        """Tell whether the document has a number, or whether to ignore it.

        Parameters
        ----------
        written: str
            The number as the report writes it.
        percent: bool
            Whether a percent sign follows.

        Returns
        -------
        bool
            Whether the number is not to be reported.

        """

        if written in self._written:
            return True
        if written.isdigit() and int(written) <= _COUNTED and not percent:
            return True
        for number in _readings(written):
            factors = _FACTORS
            if percent:
                factors += (100.0,)
            elif number.value < 1:
                factors += (0.01,)
            for factor in factors:
                # Differences of the binary fractions themselves are allowed.
                room = (number.tolerance + 1e-9 * number.value) / factor
                low = number.value / factor - room
                at = bisect_left(self._values, low)
                if at < len(self._values) and (
                    self._values[at] <= number.value / factor + room
                ):
                    return True
        return False
