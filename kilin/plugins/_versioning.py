"""Validate independent tool and project-type implementation versions.

The plugin contracts use strict Semantic Versioning 2.0.0, independent of
KíLín's PEP 440 application release and integer compatibility generations.
Validation never infers a missing version or normalizes its spelling.

Key Features
------------
- Exactly three ASCII numeric components without leading zeroes.
- Optional SemVer prerelease and build identifiers.
- Shared validation without loading a runtime catalog.

Module Structure
----------------
- ``_is_semver`` checks a candidate declaration without raising.
- ``_require_semver`` reports an invalid declaration at its owning field.

Examples
--------
>>> from kilin.plugins._versioning import _is_semver
>>> _is_semver("0.1.0-beta.2+build.5")
True
>>> _is_semver("0.1.0b2")
False

"""

from __future__ import annotations

import re

__all__ = []

_NUMBER = r"(?:0|[1-9][0-9]*)"
# Numeric prerelease identifiers cannot have leading zeroes. Identifiers
# containing a letter or hyphen are nonnumeric and may start with zero.
_PRERELEASE = rf"(?:{_NUMBER}|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD = r"[0-9A-Za-z-]+"
_SEMVER = re.compile(
    rf"{_NUMBER}\.{_NUMBER}\.{_NUMBER}"
    rf"(?:-{_PRERELEASE}(?:\.{_PRERELEASE})*)?"
    rf"(?:\+{_BUILD}(?:\.{_BUILD})*)?"
)


def _is_semver(value: object) -> bool:
    """Check a declaration against Semantic Versioning 2.0.0.

    Parameters
    ----------
    value: object
        Untrusted declaration, without coercion or whitespace stripping.

    Returns
    -------
    bool
        Whether the value is a valid SemVer string.

    """

    return isinstance(value, str) and _SEMVER.fullmatch(value) is not None


def _require_semver(value: object, where: str) -> str:
    """Return a valid declared implementation version or report failure.

    Parameters
    ----------
    value: object
        Candidate version string.
    where: str
        Component and field location for the validation diagnostic.

    Returns
    -------
    str
        The original version string, unchanged.

    Raises
    ------
    ValueError
        If the declaration is missing or is not a valid SemVer string.

    """

    if not _is_semver(value):
        raise ValueError(
            f"{where} requires an explicit Semantic Versioning 2.0.0 "
            f"version; got {value!r}."
        )
    return value
